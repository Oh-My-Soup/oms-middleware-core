//! Provider-aware bitmap archive planner (`SnapcompactPlanner`) with exact integer CJK
//! auto-switching, foveated archive tiers (3 HQ head + denser middle + 3 HQ tail), and
//! strict frame-count (`MAX_FRAMES_DEFAULT = 80`) & byte budget caps.
//!
//! Modeled on `packages/snapcompact/src/snapcompact.ts` using pure integer arithmetic
//! (zero floating-point comparisons).

use serde::{Deserialize, Serialize};

/// Default hard cap on frames per snapcompact archive (`80` frames).
pub const MAX_FRAMES_DEFAULT: usize = 80;

/// High-quality legible frames preserved at the chronological head (oldest edge).
pub const HQ_HEAD_FRAMES: usize = 3;

/// High-quality legible frames preserved at the chronological tail (newest edge).
pub const HQ_TAIL_FRAMES: usize = 3;

/// Default inline base64 byte budget across all archive frames (~3 MB).
pub const DEFAULT_BYTE_BUDGET: u64 = 3_000_000;

/// Conservative per-frame base64 payload estimate in bytes for standard 1568px frames.
pub const DEFAULT_FRAME_BYTES_ESTIMATE: u64 = 112_000;

/// Conservative per-frame base64 payload estimate in bytes for denser/CJK 1568px frames.
pub const DENSE_FRAME_BYTES_ESTIMATE: u64 = 140_000;

/// Wire provider family governing default snapcompact grid geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderFamily {
    Anthropic,
    OpenAi,
    Google,
    Unknown,
}

/// Provider-optimal bitmap frame shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapShape {
    /// Anthropic legible grid (`11on16-bw`: 11px advance × 16px pitch @ 1568px).
    Anthropic11x16Bw,
    /// `OpenAI` / Google legible grid (`8on22-bw`: 8px advance × 22px pitch @ 1568px).
    OpenAiGoogle8x22Bw,
    /// Wide-glyph CJK grid (`cjk16-bw`: 16px advance × 22px pitch @ 1568px).
    Cjk16Bw,
    /// Denser low-tier middle grid for foveated archives (`8on16-bw`: 8px × 16px @ 1568px).
    Dense8x16Bw,
}

/// Concrete pixel cell geometry and capacity for a [`SnapShape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapShapeGeometry {
    pub cell_width: u32,
    pub cell_height: u32,
    pub frame_size: u32,
    pub cols: usize,
    pub rows: usize,
    pub chars_per_frame: usize,
    pub estimated_frame_bytes: u64,
}

impl SnapShape {
    /// Return deterministic integer grid geometry and capacity for this shape.
    pub const fn geometry(self) -> SnapShapeGeometry {
        let (cell_width, cell_height, frame_size, estimated_frame_bytes) = match self {
            Self::Anthropic11x16Bw => (11, 16, 1568, DEFAULT_FRAME_BYTES_ESTIMATE),
            Self::OpenAiGoogle8x22Bw => (8, 22, 1568, DEFAULT_FRAME_BYTES_ESTIMATE),
            Self::Cjk16Bw => (16, 22, 1568, DENSE_FRAME_BYTES_ESTIMATE),
            Self::Dense8x16Bw => (8, 16, 1568, DENSE_FRAME_BYTES_ESTIMATE),
        };
        let cols = (frame_size / cell_width) as usize;
        let rows = (frame_size / cell_height) as usize;
        let chars_per_frame = cols * rows;
        SnapShapeGeometry {
            cell_width,
            cell_height,
            frame_size,
            cols,
            rows,
            chars_per_frame,
            estimated_frame_bytes,
        }
    }

    /// Denser companion shape used for the foveated middle of long archives.
    pub const fn dense_middle_companion(self) -> Self {
        match self {
            Self::Anthropic11x16Bw | Self::OpenAiGoogle8x22Bw | Self::Dense8x16Bw => {
                Self::Dense8x16Bw
            }
            // CJK retains wide cells so ideographs remain readable, while still marking middle tier.
            Self::Cjk16Bw => Self::Cjk16Bw,
        }
    }
}

/// Foveation tier assigned to each planned frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameQualityTier {
    /// Chronological head (first 3 frames, highest legibility).
    HighQualityHead,
    /// Middle archive span (denser cell geometry to compress frame count).
    DenseMiddle,
    /// Chronological tail (last 3 frames closest to live turns, highest legibility).
    HighQualityTail,
}

/// One planned frame slice in a [`SnapcompactPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedFrame {
    pub frame_index: usize,
    pub tier: FrameQualityTier,
    pub shape: SnapShape,
    pub char_start: usize,
    pub char_end: usize,
    pub estimated_bytes: u64,
}

/// Complete deterministic snapcompact archive rendering plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapcompactPlan {
    pub provider_family: ProviderFamily,
    pub primary_shape: SnapShape,
    pub dense_middle_shape: SnapShape,
    pub wide_char_count: usize,
    pub total_char_count: usize,
    pub cjk_auto_switched: bool,
    pub foveated: bool,
    pub frames: Vec<PlannedFrame>,
    pub dropped_frames: usize,
    pub estimated_total_bytes: u64,
    pub max_frames_cap: usize,
    pub byte_budget: u64,
}

/// Configuration for [`SnapcompactPlanner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapcompactConfig {
    /// Maximum frames permitted (hard-clamped to `<= MAX_FRAMES_DEFAULT = 80`).
    pub max_frames: usize,
    /// Total inline image payload byte budget across all planned frames.
    pub byte_budget: u64,
    /// Optional override for characters per HQ frame (defaults to `shape.geometry().chars_per_frame`).
    pub hq_chars_per_frame_override: Option<usize>,
    /// Optional override for characters per dense middle frame (defaults to `dense_shape.geometry().chars_per_frame`).
    pub dense_chars_per_frame_override: Option<usize>,
}

impl Default for SnapcompactConfig {
    fn default() -> Self {
        Self {
            max_frames: MAX_FRAMES_DEFAULT,
            byte_budget: DEFAULT_BYTE_BUDGET,
            hq_chars_per_frame_override: None,
            dense_chars_per_frame_override: None,
        }
    }
}

/// Deterministic provider-aware snapcompact archive planner.
#[derive(Debug, Clone, Default)]
pub struct SnapcompactPlanner {
    config: SnapcompactConfig,
}

impl SnapcompactPlanner {
    pub fn new(config: SnapcompactConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &SnapcompactConfig {
        &self.config
    }

    /// Count graphic `total_chars` and CJK/wide `wide_chars`, and determine whether text
    /// crosses the >=25% wide threshold via exact integer arithmetic:
    /// `total_chars > 0 && 4 * wide_chars >= total_chars`.
    pub fn count_wide_chars(text: &str) -> (usize, usize, bool) {
        let mut total_chars: usize = 0;
        let mut wide_chars: usize = 0;
        for ch in text.chars() {
            if ch.is_whitespace() || ch.is_control() {
                continue;
            }
            total_chars += 1;
            if is_cjk_or_wide_char(ch) {
                wide_chars += 1;
            }
        }
        let is_cjk_heavy =
            total_chars > 0 && (wide_chars as u128).saturating_mul(4) >= (total_chars as u128);
        (wide_chars, total_chars, is_cjk_heavy)
    }

    /// Select optimal [`SnapShape`] for `(provider, text)` with automatic integer CJK switching.
    pub fn select_shape(provider: ProviderFamily, text: &str) -> (SnapShape, usize, usize, bool) {
        let (wide_chars, total_chars, cjk_heavy) = Self::count_wide_chars(text);
        if cjk_heavy {
            return (SnapShape::Cjk16Bw, wide_chars, total_chars, true);
        }
        let shape = match provider {
            ProviderFamily::Anthropic => SnapShape::Anthropic11x16Bw,
            ProviderFamily::OpenAi | ProviderFamily::Google | ProviderFamily::Unknown => {
                SnapShape::OpenAiGoogle8x22Bw
            }
        };
        (shape, wide_chars, total_chars, false)
    }

    /// Plan foveated, frame-capped, byte-budgeted archive frames for `text`.
    pub fn plan(&self, provider: ProviderFamily, text: &str) -> SnapcompactPlan {
        let (primary_shape, wide_char_count, total_char_count, cjk_auto_switched) =
            Self::select_shape(provider, text);
        let dense_middle_shape = primary_shape.dense_middle_companion();

        let hq_geom = primary_shape.geometry();
        let dense_geom = dense_middle_shape.geometry();

        let hq_cap = self
            .config
            .hq_chars_per_frame_override
            .unwrap_or(hq_geom.chars_per_frame)
            .max(1);
        let dense_cap = self
            .config
            .dense_chars_per_frame_override
            .unwrap_or(dense_geom.chars_per_frame)
            .max(1);

        let max_frames_cap = self.config.max_frames.clamp(1, MAX_FRAMES_DEFAULT);
        let byte_budget = self.config.byte_budget;

        let char_len = text.chars().count();
        if char_len == 0 {
            return SnapcompactPlan {
                provider_family: provider,
                primary_shape,
                dense_middle_shape,
                wide_char_count,
                total_char_count,
                cjk_auto_switched,
                foveated: false,
                frames: Vec::new(),
                dropped_frames: 0,
                estimated_total_bytes: 0,
                max_frames_cap,
                byte_budget,
            };
        }

        let uniform_frame_count = char_len.div_ceil(hq_cap);
        let edge_total = HQ_HEAD_FRAMES + HQ_TAIL_FRAMES;

        let mut raw_frames: Vec<PlannedFrame> = Vec::new();
        let foveated: bool;

        if uniform_frame_count <= edge_total {
            foveated = false;
            let mut offset = 0usize;
            while offset < char_len {
                let end = offset.saturating_add(hq_cap).min(char_len);
                let tier = if raw_frames.len() < HQ_HEAD_FRAMES {
                    FrameQualityTier::HighQualityHead
                } else {
                    FrameQualityTier::HighQualityTail
                };
                raw_frames.push(PlannedFrame {
                    frame_index: raw_frames.len(),
                    tier,
                    shape: primary_shape,
                    char_start: offset,
                    char_end: end,
                    estimated_bytes: hq_geom.estimated_frame_bytes,
                });
                offset = end;
            }
        } else {
            foveated = true;
            // 1. First 3 HQ Head frames.
            let mut offset = 0usize;
            for _ in 0..HQ_HEAD_FRAMES {
                let end = offset.saturating_add(hq_cap).min(char_len);
                raw_frames.push(PlannedFrame {
                    frame_index: raw_frames.len(),
                    tier: FrameQualityTier::HighQualityHead,
                    shape: primary_shape,
                    char_start: offset,
                    char_end: end,
                    estimated_bytes: hq_geom.estimated_frame_bytes,
                });
                offset = end;
            }

            // 2. Reserve span for final 3 HQ Tail frames.
            let tail_span = (HQ_TAIL_FRAMES * hq_cap).min(char_len.saturating_sub(offset));
            let middle_end = char_len.saturating_sub(tail_span);

            // 3. Denser Middle frames covering `[offset, middle_end)`.
            while offset < middle_end {
                let end = offset.saturating_add(dense_cap).min(middle_end);
                raw_frames.push(PlannedFrame {
                    frame_index: raw_frames.len(),
                    tier: FrameQualityTier::DenseMiddle,
                    shape: dense_middle_shape,
                    char_start: offset,
                    char_end: end,
                    estimated_bytes: dense_geom.estimated_frame_bytes,
                });
                offset = end;
            }

            // 4. Final 3 HQ Tail frames covering `[middle_end, char_len)`.
            while offset < char_len {
                let end = offset.saturating_add(hq_cap).min(char_len);
                raw_frames.push(PlannedFrame {
                    frame_index: raw_frames.len(),
                    tier: FrameQualityTier::HighQualityTail,
                    shape: primary_shape,
                    char_start: offset,
                    char_end: end,
                    estimated_bytes: hq_geom.estimated_frame_bytes,
                });
                offset = end;
            }
        }

        // Enforce `max_frames_cap` (<= MAX_FRAMES_DEFAULT = 80) AND `byte_budget`.
        // Evict oldest middle frames first to preserve both HQ head and HQ tail edges;
        // if still over budget, evict oldest remaining frames so newest tail survives.
        let initial_count = raw_frames.len();
        let mut total_bytes: u64 = raw_frames.iter().map(|frame| frame.estimated_bytes).sum();

        while raw_frames.len() > max_frames_cap
            || (total_bytes > byte_budget && raw_frames.len() > 1)
        {
            let evict_idx = raw_frames
                .iter()
                .position(|frame| frame.tier == FrameQualityTier::DenseMiddle)
                .unwrap_or(0);
            let removed = raw_frames.remove(evict_idx);
            total_bytes = total_bytes.saturating_sub(removed.estimated_bytes);
        }

        // If even a single frame exceeds byte_budget and byte_budget == 0, drop it.
        if byte_budget == 0 {
            raw_frames.clear();
            total_bytes = 0;
        }

        // Re-index deterministically `0..frames.len()`.
        for (idx, frame) in raw_frames.iter_mut().enumerate() {
            frame.frame_index = idx;
        }

        let dropped_frames = initial_count.saturating_sub(raw_frames.len());

        SnapcompactPlan {
            provider_family: provider,
            primary_shape,
            dense_middle_shape,
            wide_char_count,
            total_char_count,
            cjk_auto_switched,
            foveated,
            frames: raw_frames,
            dropped_frames,
            estimated_total_bytes: total_bytes,
            max_frames_cap,
            byte_budget,
        }
    }
}

/// Returns `true` if `ch` is a CJK or East Asian wide glyph requiring double cell width.
pub const fn is_cjk_or_wide_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1100..=0x115F       // Hangul Jamo
            | 0x2E80..=0x303E // CJK Radicals & Symbols
            | 0x3040..=0x30FF // Hiragana & Katakana
            | 0x3130..=0x318F // Hangul Compatibility Jamo
            | 0x3200..=0x4DBF // Enclosed CJK & CJK Ext A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xA960..=0xA97F // Hangul Jamo Extended-A
            | 0xAC00..=0xD7AF // Hangul Syllables
            | 0xF900..=0xFAFF // CJK Compatibility Ideographs
            | 0xFE30..=0xFE6F // CJK Compatibility Forms
            | 0xFF01..=0xFF60 // Fullwidth ASCII Variants
            | 0xFFE0..=0xFFE6 // Fullwidth Symbol Variants
            | 0x20000..=0x2FA1F // CJK Extensions B–F
    )
}
