# Benchmarking

DCT8 uses [Foundry](https://github.com/Yikai-Liao/foundry) (`benchkit`) to run paired A/B commit comparisons, shuffled multi-block peer comparisons against upstream `microsoft/mimalloc` and system `malloc`/`free`, and hosted PR / `main` benchmark pipelines.

## Command capabilities

Run commands from the repository root after `bun install --frozen-lockfile`:

| Task | Command | What it provides |
|---|---|---|
| Check governance gates | `bun run --silent tools check` | SPDX headers, symlinks, AST import boundaries, portable paths, and Core SLOC budgets |
| Inspect Core Engine Production SLOC | `bun run --silent tools code HEAD --text` | Per-language (`cpp`) and subsystem (`lexical_arena`, `tracing_gc`) AST Production SLOC |
| Smoke-verify all benchmark kernels | `./build/dct8_bench_worker` | Runs every kernel once and verifies exact 64-bit live-graph digests against recurrence oracles |
| Paired A/B revision screen vs `HEAD` | `bun run --silent tools compare commit HEAD --pairs 15` | Adjacent AB/BA sample pairs across the current tree and baseline commit |
| Shuffled peer comparison vs `mimalloc` | `bun run --silent tools compare peers --blocks 3 --out target/dct8-peers` | Shuffled multi-block comparison of `dct8`, `dct8-make`, `mimalloc`, and `sys-malloc` |

Keep raw outputs in `target/` or `bench/results/` (both gitignored); never commit raw benchmark dumps.

## Workloads and physical metrics

[`bench/catalog.toml`](../../bench/catalog.toml) defines the 8 benchmark regimes implemented in `bench/cpp/worker.cpp`. Synthetic `ops/s` metrics are forbidden: every case reports a physical latency unit.

| Operation | Execution | Unit & Display | What it measures |
|---|---|---|---|
| `lexical_arena` | `serial` | `items` (`ns/item`) | 64 nested LIFO frames × 64 identical 64 B slots + `in_cage` classification vs `mi_malloc_small`/`mi_free_size` and `malloc`/`free` |
| `ephemeral_ast` | `serial`, `t4` | `items` (`ns/item`) | Homogeneous depth-9 binary trees (24 B `TreeNode`) with 0% escape |
| `gcbench` | `serial`, `t4` | `items` (`ns/item`) | Boehm GCBench / CLBG BinaryTrees (stretch + resident + tiered depths 4, 6, 8) |
| `write_barrier` | `serial` | `calls` (latency) | Mature 64-slot ring promoted via `gc.collect()` and mutated 384 times with young depth-4 trees under MMU `PROT_READ` write-watch |
| `sliding_window` | `t4` | `calls` (latency) | 4-thread sliding LRU window of cyclic multi-parent diamond DAGs vs `std::allocate_shared` (`mimalloc`) and `std::make_shared` |
| `hetero_noscan` | `t4` | `calls` (latency) | Heterogeneous graph mixing 24 B `TermNode`, 128 B `NOSCAN` `Embedding128`, and RAII `DocRecord` with verified destructor counts |
| `xthread_pipe` | `t4` | `calls` (latency) | Cross-thread producer-consumer SPSC ring handoff (`mimalloc-bench` `xmalloc` analog) |
| `realtime_isolation` | `t4` | `calls` (latency) + `rt_p99_us`, `rt_max_us` | 3 parallel GC churn workers alongside an unmanaged real-time thread measuring tick tail latency |

## Anti-cheat and fairness rules

1. **Seed-dependent graphs and exact oracles:** every kernel seeds its allocations and payloads from Foundry's `seed` parameter, traverses live graphs inside `run_batch`, and verifies an exact 64-bit digest against an independent recurrence oracle in `verify()`.
2. **Full-strength peer anchor:** `mimalloc` links upstream `microsoft/mimalloc` (`v3.7.1` by default) compiled with `-O3`, native microarchitecture flags, and LTO, calling `mi_malloc_small` + sized `mi_free_size` (and `mi_stl_allocator` for `shared_ptr` DAGs).
3. **Trusted-file separation:** optimization PRs must not modify `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, `conformance/**`, or `.github/workflows/*`.

## Core engine code size

`bun run --silent tools code HEAD --text` reports AST Production SLOC for `[code.languages.cpp]` defined in [`policy.toml`](../../policy.toml): handwritten headers under `cpp/include/dct8/**/*.hpp` split into `lexical_arena` (`cpp/include/dct8/lexical_arena.hpp`) and `tracing_gc` (`cpp/include/dct8/dct8.hpp`). Compatibility headers under `cpp/include/pulse/`, tests, and benchmark workers are excluded from Core Engine SLOC.
