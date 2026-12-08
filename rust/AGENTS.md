# Rust Implementation Rules (`rust/`)

Follow root [`AGENTS.md`](../AGENTS.md) and [`conformance/semantics.md`](../conformance/semantics.md).

- **Layer 0 purity**: `rust/dct8` keeps `#![no_std]` + `alloc` compatibility for handle-indexed `TypedBank` and `DualBank` (`#![forbid(unsafe_code)]` in `bank.rs`), isolating POSIX `mmap`/`madvise` virtual-cage calls strictly inside `cage.rs` behind `feature = "std"`.
- **Every `unsafe` block carries a `// SAFETY:` proof**: `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "warn"` are workspace-enforced.
- **Dual-bank promotion over single-cursor escape hatches**: when an inner computation produces ephemeral scratch graphs and promotes a compact normal form to an outer session, use `DualBank` so promotion writes directly into the session bank in one pass before O(1) scratch rewind.
