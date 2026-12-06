# Working on DCT8

Build a small, reliable layered memory substrate — a zero-dependency demand-paged lexical arena and a 100% signal-free, card-table generational local garbage collector — with paired regression and peer benchmarks powered by Foundry. Prefer fewer concepts, states, and independently maintained rules over ad-hoc fast paths or wrappers. Code and documentation are in English. `CLAUDE.md` is a symlink to this file; edit `AGENTS.md` directly.

## Start with the task

| Task | Read |
|---|---|
| Public memory, arena, GC, card-barrier, or RT isolation contract | [Shared semantics](conformance/semantics.md) |
| C++20 engine layout, Highway marking, card barriers, or C++ rules | [Engine reference](docs/design/engine.md) and [C++20 rules](cpp/AGENTS.md) |
| Benchmark workloads, physical units, or paired/peer comparisons | [Benchmarking](docs/development/benchmarking.md) and [`bench/catalog.toml`](bench/catalog.toml) |
| Governance rules, AST boundaries, or Core SLOC budgets | [`policy.toml`](policy.toml) |
| Commits, PR validation, or release checklist | [Contributing](CONTRIBUTING.md) or [Releasing](RELEASING.md) |
| Unfinished work or planned Rust port | [Roadmap](ROADMAP.md) |

Read only the sections your task needs. [The documentation index](docs/README.md) maps every fact to its single owner.

## Development loop

Run the maintained Foundry CLI and CMake commands from the repository root (`bun run --silent tools` keeps output compact for agents):

- Check governance gates: `bun run --silent tools check`.
- Inspect Core Engine Production SLOC: `bun run --silent tools code HEAD --text`.
- Build and run correctness, generational card-barrier, differential oracle, and concurrency tests: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DDCT8_BUILD_TESTS=ON -DDCT8_BUILD_BENCHMARKS=ON && cmake --build build -j 8 && ctest --test-dir build --output-on-failure -V`.
- Smoke-verify all benchmark oracles: `./build/dct8_bench_worker`.
- Paired A/B screen vs `HEAD`: `bun run --silent tools compare commit HEAD --pairs 15`.
- Shuffled peer comparison vs `microsoft/mimalloc`: `bun run --silent tools compare peers --blocks 3 --out target/dct8-peers`.

Keep raw benchmark outputs in `target/` or `bench/results/` (gitignored) and remove temporary `build/` / `target/` directories before committing.

## Engine design and quality boundaries

- **Keep the two layers decoupled.** `cpp/include/dct8/lexical_arena.hpp` must never include `<hwy/...>`, `dct8.hpp`, or signal handlers (`lexical-arena-zero-deps` in `policy.toml`), so JIT runtimes (`v16`) consume it with zero GC or SIMD coupling.
- **Preserve plain-struct soundness.** Zero base classes, zero object headers, and zero user macros; `consteval` pointer projection (`type_has_any_ptr<T>()`) must never route pointer-bearing or non-trivially-destructible types to `NOSCAN`.
- **Preserve real-time thread isolation (`Send + !Sync`).** Every `dct8::heap` is single-owner with zero cross-thread STW pauses; external threads see `0.0 ns` GC interference, and cross-thread graphs transfer zero-copy via `dct8::parcel<T>` / `scope::adopt`.
- **One owner per fact.** Before documenting a rule or number, check the [ownership table](docs/README.md#who-owns-what) and link to the owner instead of duplicating it. Track unfinished work in [`ROADMAP.md`](ROADMAP.md).
- **Anti-cheat benchmark discipline.** Every benchmark kernel in `bench/cpp/worker.cpp` constructs seed-dependent graphs, traverses live payloads inside `run_batch`, and verifies exact 64-bit digests in `verify()`. Compare against full-strength upstream `microsoft/mimalloc` (`mi_malloc_small` + sized `mi_free_size`). Never edit `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, `conformance/**`, or `.github/workflows/*` inside optimization PRs.
- **Language-specific rules stay in language directories.** C++20 formatting, clang-tidy, Highway SIMD, and chunk-pool rules live in [`cpp/AGENTS.md`](cpp/AGENTS.md); future Rust rules will live in `rust/AGENTS.md`.

## Commands

Run checks for the affected boundary:

```sh
bun run --silent tools check
bun run --silent tools code HEAD --text
cmake -B build -DCMAKE_BUILD_TYPE=Release -DDCT8_BUILD_TESTS=ON -DDCT8_BUILD_BENCHMARKS=ON
cmake --build build -j 8
ctest --test-dir build --output-on-failure -V
./build/dct8_bench_worker
```

Use Conventional Commits (at most 64 characters in the title) and sign off every commit with `git commit -s` (DCO). Report checks actually run and any remaining gaps.
