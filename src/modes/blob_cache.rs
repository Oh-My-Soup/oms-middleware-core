//! Bounded in-memory contribution blob store for [`super::ModeGateMiddleware`] (`CS-37`).
//!
//! Retains the exact UTF-8 payload bytes for every `blob:mode:*` and approved-plan
//! `blob:sha256:*` contribution emitted by [`oms_sdk::Middleware::contribute_prompt`],
//! verifying SHA-256 integrity on every [`ContributionBlobCache::load`].

use std::collections::{BTreeMap, VecDeque};

use oms_contracts::{BlobRef, ContentDigest};
use oms_sdk::SdkError;

/// Maximum number of distinct contribution blobs cached in a [`super::ModeGateMiddleware`].
const MAX_CACHED_CONTRIBUTION_BLOBS: usize = 64;

/// Maximum total byte footprint cached for contribution blobs (2 MiB, `CS-37`).
const MAX_CACHED_CONTRIBUTION_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Default)]
pub(super) struct ContributionBlobCache {
    entries: BTreeMap<String, (ContentDigest, Vec<u8>)>,
    order: VecDeque<String>,
    total_bytes: usize,
}

impl ContributionBlobCache {
    /// Record `bytes` under `blob_ref`, evicting oldest entries if bounded limits would be
    /// exceeded.
    pub(super) fn record(&mut self, blob_ref: &BlobRef, bytes: Vec<u8>) {
        if bytes.len() > MAX_CACHED_CONTRIBUTION_BYTES {
            return;
        }
        let key = blob_ref.as_str().to_owned();
        if self.entries.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|existing| existing == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            return;
        }

        while self.entries.len() >= MAX_CACHED_CONTRIBUTION_BLOBS
            || (!self.entries.is_empty()
                && self.total_bytes.saturating_add(bytes.len()) > MAX_CACHED_CONTRIBUTION_BYTES)
        {
            let Some(evicted_key) = self.order.pop_front() else {
                break;
            };
            if let Some((_digest, evicted_bytes)) = self.entries.remove(&evicted_key) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes.len());
            }
        }

        let digest = ContentDigest::sha256_of(&bytes);
        self.total_bytes = self.total_bytes.saturating_add(bytes.len());
        self.entries.insert(key.clone(), (digest, bytes));
        self.order.push_back(key);
    }

    /// Load the raw bytes for `blob_ref`, verifying SHA-256 integrity before returning.
    pub(super) fn load(&self, blob_ref: &BlobRef) -> Result<Vec<u8>, SdkError> {
        let key = blob_ref.as_str();
        let Some((stored_digest, bytes)) = self.entries.get(key) else {
            return Err(SdkError::NotFound(format!(
                "mode gate contribution blob `{blob_ref}` not found"
            )));
        };

        let actual_digest = ContentDigest::sha256_of(bytes);
        if &actual_digest != stored_digest {
            return Err(SdkError::Internal(format!(
                "mode gate contribution blob integrity check failed for `{blob_ref}`"
            )));
        }

        if key.starts_with("blob:sha256:") {
            blob_ref.verify_sha256_bytes(bytes).map_err(|err| {
                SdkError::Internal(format!(
                    "mode gate sha256 blob integrity check failed for `{blob_ref}`: {err}"
                ))
            })?;
        } else if key.starts_with("blob:mode:") {
            let expected_prefix = actual_digest
                .as_hex()
                .get(..16)
                .unwrap_or(actual_digest.as_hex());
            let ref_suffix = key.rsplit(':').next();
            if ref_suffix != Some(expected_prefix) {
                return Err(SdkError::Internal(format!(
                    "mode gate digest prefix mismatch for `{blob_ref}`"
                )));
            }
        } else {
            return Err(SdkError::Internal(format!(
                "unsupported mode gate contribution blob scheme `{blob_ref}`"
            )));
        }

        Ok(bytes.clone())
    }
}
