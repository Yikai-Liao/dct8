# DCT8 Agent Instructions

`CLAUDE.md` is a symlink to this file; edit `AGENTS.md` directly.

## Overview

`dct8` is a header-only C++20 + Google Highway non-intrusive local garbage collector (`Gen-Stride-Immix`) and 4 GiB virtual-address-isolated lexical scratch substrate (`dct8::lexical_arena`).

## Architecture & Non-Negotiable Invariants

1. **Zero-Dependency Lexical Arena (`include/dct8/lexical_arena.hpp`)**:
   - Must never include `<hwy/...>` or `dct8.hpp`, install signal handlers, or allocate physical pages eagerly.
   - `in_cage(ptr)` must remain a 1-instruction unsigned range test (`(uintptr_t(p) - cage_base) < cage_size`).
   - Enforced mechanically by `policy.toml` (`lexical-arena-zero-deps`).
2. **Non-Intrusive Plain-Struct Semantics (`include/dct8/dct8.hpp`)**:
   - Zero base classes, zero object headers, zero user macros. `consteval` aggregate pointer projection (`type_has_any_ptr<T>()`) must remain exact and sound (pointer-bearing aggregates must never be misclassified as `NOSCAN`).
3. **Real-Time Unmanaged Thread Isolation**:
   - Threads outside `dct8::guard` (or inside `dct8::unmanaged_guard`) must experience `0.0 ns` stop-the-world interference from GC cycles.
4. **Anti-Cheat Benchmark Governance (`benchkit`)**:
   - Every benchmark case in `bench/worker.cpp` must construct seed-dependent object graphs, traverse live payloads inside `run_batch`, and verify exact 64-bit live-graph digests against a deterministic recurrence oracle in `verify()`.
   - Never compare against crippled malloc loops; `mimalloc` uses upstream `microsoft/mimalloc` (`mi_malloc_small` + sized `mi_free_size`).
   - Never touch `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, or `.github/workflows/*` in optimization PRs (`trusted-change-gate`).

## Commands

```bash
# Governance & core LOC accounting (Foundry)
bun run --silent tools check
bun run --silent tools code HEAD

# Build & run correctness + MMU write-watch + concurrency suite
cmake -B build -DCMAKE_BUILD_TYPE=Release -DDCT8_BUILD_TESTS=ON -DDCT8_BUILD_BENCHMARKS=ON
cmake --build build -j 8
ctest --test-dir build --output-on-failure -V

# Paired A/B regression gate vs HEAD & shuffled peer comparison vs mimalloc
bun run --silent tools compare commit HEAD --pairs 15
bun run --silent tools compare peers --blocks 5
```

## Style & Commits

- C++20 (`-Wall -Wextra`, zero unreasoned `#pragma diagnostic ignored` or `NOLINT`).
- Conventional Commits (`feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `chore:`) with DCO sign-off (`git commit -s`).
