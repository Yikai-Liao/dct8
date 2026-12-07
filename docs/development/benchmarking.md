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

[`bench/catalog.toml`](../../bench/catalog.toml) defines the 12 benchmark regimes (15 scenarios) implemented in `bench/cpp/worker.cpp`. Synthetic `ops/s` metrics are forbidden: every case reports a physical latency unit.

| Operation | Execution | Unit & Display | What it measures |
|---|---|---|---|
| `lexical_arena` | `serial` | `items` (`ns/item`) | 4 MiB per-thread lexical arena: 64 nested LIFO frames × 64 identical 64 B slots + `in_cage` classification vs `mi_malloc_small`/`mi_free_size` and `malloc`/`free` |
| `ephemeral_ast` | `serial`, `t4` | `items` (`ns/item`) | Homogeneous depth-9 binary trees (24 B `TreeNode`) with 0% escape |
| `gcbench` | `serial`, `t4` | `items` (`ns/item`) + `max_pause_us` | Boehm GCBench / CLBG BinaryTrees (stretch + resident + tiered depths 4, 6, 8) with in-heap `max_pause_us` reporting |
| `write_barrier` | `serial` | `calls` (latency) | Mature 64-slot ring promoted via `gc.collect()` and mutated 384 times with young depth-4 trees under MMU `PROT_READ` write-watch |
| `sliding_window` | `t4` | `calls` (latency) + `max_pause_us` | 4-thread sliding LRU window of cyclic multi-parent diamond DAGs vs `std::allocate_shared` (`mimalloc`) and `std::make_shared`, with in-heap `max_pause_us` reporting |
| `hetero_noscan` | `t4` | `calls` (latency) | Heterogeneous graph mixing 24 B `TermNode`, 128 B `NOSCAN` `Embedding128`, and RAII `DocRecord` with verified destructor counts |
| `xthread_pipe` | `t4` | `calls` (latency) | Cross-thread producer-consumer SPSC ring handoff (`mimalloc-bench` `xmalloc` analog) |
| `realtime_isolation` | `t4` | `calls` (latency) + `rt_p99_us`, `rt_max_us` | 3 parallel GC churn workers alongside an unmanaged real-time thread measuring tick tail latency |
| `jit_manual_hotbin` | `serial`, `t4` | `items` (`ns/item`) | Layer-1 `<dct8/jit_abi.h>` `DCT8_RECLAIM_MANUAL` hot bump bins (`bins[0..7]`, 96 B SWAR-sized + 16–128 B mixed slots), `dct8_in_managed_pool_hot()`, `dct8_manual_free()`, and 4-thread producer-consumer remote-free / orphan-chunk reclamation |
| `jit_card_barrier` | `serial` | `calls` (latency) | Layer-1 `DCT8_BARRIER_CARD_TABLE` 3-instruction zero-TLS card mark (`dct8_write_barrier_unchecked` / `dct8_write_barrier`), `DCT8_SCAN_TAGGED_SLOTS` 2-bit tagged-slot layout (mixed scalar + managed pointers, zero false retention), and `DCT8_RECLAIM_TRACED_LAZY_FIN` O(0) `needs_finalize == 0` sweep under young-gen churn |
| `medium_large_rss` | `serial` | `calls` (latency) + `rss_delta_bytes`, `peak_rss_bytes` | Tier-2 geometric Immix (`320 B – 8 KiB`), Tier-3 `128 KiB` span, and `> 4 MiB` multi-chunk `kLargeSpan` allocations (verifying `dct8_in_managed_pool_hot` continuation bitmap queries) plus sweep/release `madvise` physical page return |
| `large_live_pause` | `serial` | `calls` (latency) + `minor_max_pause_us`, `major_max_pause_us`, `peak_rss_bytes` | 64.0 MiB resident persistent pointer graph (`1,048,512 × 64 B` `dct8::edge<T>` nodes) promoted to mature, followed by 12 MiB nursery churn with mature edge mutations (measuring Minor GC pause) and explicit Major GC (measuring `O(Live)` Major mark pause) |

## Anti-cheat and fairness rules

1. **Seed-dependent graphs and exact oracles:** every kernel seeds its allocations and payloads from Foundry's `seed` parameter, traverses live graphs inside `run_batch`, and verifies an exact 64-bit digest against an independent recurrence oracle in `verify()`.
2. **Full-strength peer anchor:** `mimalloc` links upstream `microsoft/mimalloc` (`v3.7.1` by default) compiled with `-O3`, native microarchitecture flags, and LTO, calling `mi_malloc_small` + sized `mi_free_size` (and `mi_stl_allocator` for `shared_ptr` DAGs).
3. **Trusted-file separation:** optimization PRs must not modify `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, `conformance/**`, or `.github/workflows/*`.

## Local-only extended peer comparison matrix

Hosted CI/CD (`pr-benchmarks` and `main-benchmarks`) runs only the lightweight, deterministic peer set (`dct8`, `dct8-make`, `mimalloc`, and `sys-malloc`). The extended allocator and GC peers below are strictly **local-only** for milestone evaluations and are **never run in CI/CD**; raw measurements stay outside Git.

| Peer | Category | Execution scope | What it tests against DCT8 |
|---|---|---|---|
| `microsoft/mimalloc` (`v3.7.1`) | Manual / slab C allocator | CI + Local | Primary full-strength baseline anchor (`mi_malloc_small`, sized `mi_free_size`, `mi_stl_allocator` for cyclic `shared_ptr` DAGs) |
| `jemalloc` | Production C/C++ general allocator | **Local-only** | Multi-threaded arena contention, cross-thread producer-consumer handoff (`xthread_pipe`), heterogeneous size-class scaling, and steady-state RSS |
| Boehm `bdwgc` | Conservative C/C++ tracing GC | **Local-only** | Pause latency, Highway SIMD mark/sweep throughput, and memory retention vs classic conservative C/C++ GC (`gcbench`, `ephemeral_ast`, `realtime_isolation`) |
| Go 1.27 Green Tea GC | Modern SIMD / span-aware tracing GC | **Local-only** | Throughput, pause tail latency, and span-oriented marking efficiency on allocation-heavy tree/graph regimes |

## Honest Wave-1 Cloud baseline caveats (Wave-2 targets)

Wave-1 (`8ba5448`, DCT8 1.0 compiled core) improved all 10 scenarios over pre-Wave-1 `main` on Cloud `ubuntu-24.04-arm` (`main-benchmarks` run `47670086332`), while leaving three concrete shortfalls tracked as Wave-2 optimization targets:

1. **`hetero_noscan/mixed_embed_raii@t4` trails `sys-malloc`:** DCT8 beats `mimalloc` (`149.6 us` raw / `148.8 us` `make<T>` vs `188.7 us`, `1.26x`), but loses to system `malloc`/`free` (`111.4 us`, `0.74x`; also reproduced locally on macOS ARM64 at `44.8`/`35.0 us` vs `27.5 us`). Wave-2 target: isolate and reduce heterogeneous `NOSCAN` + RAII finalizer dispatch overhead.
2. **`write_barrier/old_to_young_ring@serial` (`make<T>`) slightly trails `mimalloc`:** Raw DCT8 matches `mimalloc` (`76.09 us` vs `78.63 us`, `1.03x`), while `dct8-make` (`81.86 us`, `0.96x`) is ~4% slower. Wave-2 target: tighten `make<T>` allocation and generational write-watch barrier overhead.
3. **`realtime_isolation/tail_pause@t4` worst-case `rt_max_us` spike:** Throughput (`170.8`/`166.0 us` vs `454.3 us` `mimalloc`, `2.28x`–`2.55x`) and `rt_p99_us` (`0.05 us` vs `0.04 us` `mimalloc`) are strong, but Cloud worst-case `rt_max_us` spiked to `45.37 us` (raw) and `77.09 us` (`make<T>`) versus `6.19 us` (`mimalloc`) and `9.01 us` (`sys-malloc`). Wave-2 target: audit unmanaged RT thread scheduling, page-fault, and signal-jitter outliers alongside cold-start 4 MiB chunk first-touch overhead observed in un-warmed single-shot runs.

## Core engine code size

`bun run --silent tools code HEAD --text` reports AST Production SLOC for `[code.languages.cpp]` defined in [`policy.toml`](../../policy.toml): handwritten headers and compiled sources under `cpp/include/dct8/**/*.{h,hpp}` and `cpp/src/**/*.{hpp,cpp}` split into `lexical_arena`, `tracing_gc`, and `interpose`. Tests and benchmark workers are excluded from Core Engine SLOC.
