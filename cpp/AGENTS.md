# Working on the C++20 implementation

The C++20 compiled static library lives in `cpp/include/dct8/` (thin public headers) and `cpp/src/` (separately compiled `.cpp` translation units packaged into `dct8::dct8` and `dct8::interpose`, with tests in `cpp/tests/`). `cpp/CLAUDE.md` is a symlink to this file; edit `cpp/AGENTS.md` directly. The repository [instructions](../AGENTS.md), [architecture v1](../docs/design/architecture-v1.md), and [shared semantics](../conformance/semantics.md) apply alongside the C++20 rules below.

## DCT8 substrate and runtime invariants

- **Thin, zero-OS public headers (`cpp/include/dct8/`):** public headers must never include `<hwy/...>`, `<sys/mman.h>`, `<csignal>`, `<signal.h>`, `<pthread.h>`, `<setjmp.h>`, `<sys/sysctl.h>`, or `<Python.h>`. Mechanically enforced by `public-headers-hygiene` and `lexical-arena-zero-deps` in [`policy.toml`](../policy.toml).
- **Mandatory dynamic-dispatch Google Highway SIMD (`cpp/src/mark_sweep_simd.cpp`):** all vector marking and sweeping lives inside `cpp/src/mark_sweep_simd.cpp` using `HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH` so portable x86_64 binaries (`DCT8_ENABLE_NATIVE_OPT=OFF`) execute AVX2/AVX-512 automatically. Never include `<hwy/...>` outside `mark_sweep_simd.cpp` (`highway-isolated-to-simd-tu` in [`policy.toml`](../policy.toml)).
- **Exact arity-32 `consteval` pointer projection (`cpp/include/dct8/gc.hpp`):** `type_has_any_ptr<T>()` and `kTypePtrMask<T>` must stay sound for aggregates up to arity 32, scalar C arrays, `gc<T>`/`edge<T>`/`vec<T>`, and private-field classes. Never misclassify a pointer-bearing type or non-trivially-destructible type as `NOSCAN`.
- **Unbounded 4 MiB chunks, `ChunkRadix`, & signal-free card barriers (`cpp/src/va_pool.cpp`):** conservative stack scanning and interior-pointer resolution must reject chunk offsets `< 160 KiB` (`block_idx < 5`) on normal chunks and enforce `(addr - m->block_addr) < m->span_bytes` on `recip24 == 0` spans; guard `ChunkRadix::lookup` by `idx < (1ULL << 35)`. Never install `SIGSEGV`/`SIGBUS` handlers or call `mprotect(..., PROT_READ)` on heap pages; all generational tracking uses the inline per-chunk 512 B card table (`DCT8_BARRIER_CARD_TABLE`). Enforce `align <= 32768` so `kLargeSpan` payload always starts inside Chunk 0 (`offset = 160 KiB`), and drain SC reader-epoch shards before `pool_free_large_span` calls `munmap`.
- **Single-owner (`Send + !Sync`) real-time isolation:** every `dct8::heap` is owned by at most one attached thread at a time (concurrent second-thread attach traps via `std::abort()`), with zero cross-thread STW coordinator and zero-copy cross-thread graph transfer via `dct8::parcel<T>` / `scope::adopt`.
- **Portable CMake discovery:** discover Google Highway via pre-existing target -> `find_package(hwy CONFIG)` -> `PkgConfig` -> `FetchContent` (`1.2.0`). Never leak `-mcpu=native` / `-march=native` as `INTERFACE` or hardcode machine-local paths (`/opt/homebrew`, `/Users/`, `/home/`); enforced by `portable-build-paths` in [`policy.toml`](../policy.toml).

## Universal C++20 engineering rules

- **Toolchain & compiler floor:** C++20 (`cxx_std_20`, `CMAKE_CXX_EXTENSIONS OFF`), CMake 3.22+, GCC 11+, Clang 15+, macOS 13.0+ libc++. Compile tests and workers with `-Wall -Wextra` (plus `-Wpedantic` where compatible with inline asm/GNU attributes, and `-Werror` when `DCT8_WARNINGS_AS_ERRORS=ON`; MSVC `/W4 /utf-8 /permissive-` + `/WX`). Never add unreasoned `#pragma diagnostic ignored` or `NOLINT` suppressions.
- **Formatting & static analysis:** [`.clang-format`](../.clang-format) owns layout (LLVM-based, 4-space indent, 100 columns, `PointerAlignment: Left`, `SortIncludes: Never`, `Standard: c++20`); [`.clang-tidy`](../.clang-tidy) configures static safety checks. Format new or edited C++ code with `clang-format` (or `clice format`) and lint against `build/compile_commands.json` with `clang-tidy` (or `clice lint`).
- **Naming:** follow `PascalCase` for new internal types, concepts, enums, enumerators, and template parameters; `snake_case` for functions, variables, and public struct fields; `snake_case_` (trailing underscore) for private class members; `UPPER_CASE` for new `constexpr`/`static const` constants; `DCT8_UPPER_CASE` for new macros; `snake_case.hpp`/`.cpp` for files; `is_*`/`has_*` for predicates. Public C++20 API names (`heap`, `scope`, `gc`, `edge`, `root`, `parcel`, `pack`, `vec`, `allocator`, `heap_options`, `heap_stats`, `collection_mode`, `lexical_arena`, `lexical_scope`) follow STL `snake_case`. Never use leading `_` + uppercase or `__`.
- **Namespaces & headers:** use `dct8` and `dct8::detail` only (no `using namespace` in headers; no `namespace std` injection). Use `#pragma once` only in C++ headers. Group includes in 4 blank-line-separated alphabetical blocks: (1) own header, (2) C/C++ standard library `<...>`, (3) third-party `<...>`, (4) project `"..."`. Keep `<dct8/lexical_arena.hpp>` pure C++20 stdlib only (all POSIX `mmap`/`madvise` calls stay in `cpp/src/os_vm.cpp` and `cpp/src/lexical_arena.cpp`).
- **Ownership, views & classes:** prefer value semantics and Rule of Zero outside encapsulated low-level allocator/arena/MMU primitives (`heap`, `GlobalChunkPool`, `lexical_arena`). Single-argument constructors must be `explicit`; avoid implicit conversion operators. Pass cheap values and views (`std::span`, `std::string_view`) by value, larger non-consumed inputs by `const&`, and consumed sinks by `&&`. Use aggregate options structs (`dct8::heap_options`) or `enum class`, never boolean flag chains.
- **Errors & `noexcept`:** validate at boundaries; trust invariants internally. Core headers must not print to `stdout`/`stderr` or pull `<iostream>`. Use `noexcept` only on paths that cannot throw (`std::bad_alloc` only on throwing `operator new` / `make<T>` paths).
- **Casts, integers & macros:** use checked arithmetic before narrowing or unsigned subtraction; use named casts (`static_cast`, `std::bit_cast`) and zero C-style casts; restrict `reinterpret_cast` to explicit virtual-address/MMU/allocator boundaries with alignment and aliasing comments (such as TBAA-isolated `enum class BumpCursor`). Prefer templates, concepts, and `if constexpr` over macros; restrict macros to `DCT8_*` compiler/platform guards. Zero RTTI/`dynamic_cast`, zero virtual inheritance, zero C++20 modules.
- **Comments:** document public APIs with concise NumPy-style `/** ... */` interface comments (`Parameters`, `Returns`, `Throws`, `Notes`) when adding or revising APIs; use `//` body comments for non-obvious invariants, units, ownership, and alignment/aliasing rules.

## Validation

Build and run from the repository root:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DDCT8_BUILD_TESTS=ON -DDCT8_BUILD_BENCHMARKS=ON
cmake --build build -j 8
ctest --test-dir build --output-on-failure -V
./build/dct8_bench_worker
```

For sanitizer validation of non-interposed targets (`test_dct8` and `test_jit_abi_c` link `dct8::dct8`, which never overrides `::operator new`), build with `-DCMAKE_BUILD_TYPE=Debug -DDCT8_BUILD_BENCHMARKS=OFF -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer"`.
