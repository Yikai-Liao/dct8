# Documentation

Every fact has one owner. Other pages link to it and never restate its numbers or rules, so a change touches its owner and the code, not a chain of pages. Pick your task below.

## Start here

| Task | Read |
|---|---|
| Use DCT8 in a C++20 project | [Getting started](guide/getting-started.md) |
| Check virtual-cage, GC, card-barrier, destructor, or RT isolation guarantees | [Shared semantics](../conformance/semantics.md) |
| Understand or modify the current 0.x C++20 engine | [Engine reference](design/engine.md) and [C++20 rules](../cpp/AGENTS.md) |
| Review the finalized DCT8 1.0 layered architecture and C11/C++20 ABI contracts | [Architecture v1](design/architecture-v1.md) |
| Run paired commit comparisons, CI/local-only peer matrices, or review Wave-1 caveats | [Benchmarking](development/benchmarking.md) |
| Contribute, validate, or format commits | [Contributing](../CONTRIBUTING.md) |
| Plan future work or Rust port status | [Roadmap](../ROADMAP.md) |
| Version and cut a release | [Releasing](../RELEASING.md) |

## Who owns what

| Fact | Owner | Update it when |
|---|---|---|
| Virtual-cage, reachability, card-barrier, destructor, and RT isolation contracts | [Shared semantics](../conformance/semantics.md) | Any public memory or GC guarantee changes |
| Current 0.x C++20 engine layout, block metadata, SIMD marking, topology prober, and safepoint invariants | [Engine reference](design/engine.md) | A current 0.x subsystem boundary, memory layout, or internal invariant changes |
| Finalized DCT8 1.0 layered architecture, build targets, Layer 0–3 API/ABI contracts, and retained-copy drift registry | [Architecture v1](design/architecture-v1.md) | A 1.0 target, header/TU boundary, `jit_abi.h` layout, or reclamation invariant changes |
| C++20 coding, Highway SIMD, signal-free chunk safety, and header containment rules | [C++20 instructions](../cpp/AGENTS.md) | C++ toolchain or implementation discipline changes |
| Mechanical governance rules (SPDX, symlinks, AST boundaries, Core SLOC budgets) | [`policy.toml`](../policy.toml) | A boundary, budget, or language scope changes |
| Benchmark workloads, physical units, CI/local-only peer matrices, Wave-1 baseline caveats, and verification oracles | [Benchmarking](development/benchmarking.md) and [`bench/catalog.toml`](../bench/catalog.toml) | A benchmark case, unit, peer, caveat, or command changes |
| Public API usage, CMake FetchContent setup, and migration from `pulse` | [Getting started](guide/getting-started.md) | Public headers, targets, or usage patterns change |
| Unfinished work and planned Rust port acceptance | [Roadmap](../ROADMAP.md) | Work starts, lands, or is rejected |
| Versioning, compatibility policy, and release checklist | [Releasing](../RELEASING.md) | Release process or package scope changes |
| Automated PR code-review checklist | [Review rubric](../.agentic-review.md) | Review bars change |
