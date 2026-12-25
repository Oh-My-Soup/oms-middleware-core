# oms-middleware-core

Middleware for [OMS](https://github.com/Oh-My-Soup/oms-next): plan and explore mode gates, plus compaction and stream rule components.

## Use

```bash
oms-next module enable middleware --apply
```

- Choose the mode with `--mode normal|plan|explore`, `mode` in the `config.toml` of `oms-next`, or `/mode` in the TUI.
- Under `oms-next`, both `plan` and `explore` deny tools that write or execute.
- `oms-next` wires in only the mode gate. The crate also provides `ShakeCompaction`, `HandoffCompaction`, `SnapcompactPlanner` and `TtsrRuleEngine` as library types.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
