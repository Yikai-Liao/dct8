# Working on the C++20 implementation

The C++20 header-only library lives in `cpp/include/dct8/` (with thin 0.x compatibility forwards in `cpp/include/pulse/` and tests in `cpp/tests/`). `cpp/CLAUDE.md` is a symlink to this file; edit `cpp/AGENTS.md` directly. The repository [instructions](../AGENTS.md), [shared semantics](../conformance/semantics.md), and [engine reference](../docs/design/engine.md) apply alongside the C++20 rules below.

## DCT8 substrate and runtime invariants

- **Zero-dependency `lexical_arena` (`cpp/include/dct8/lexical_arena.hpp`):** must never include `<hwy/...>`, `dct8.hpp`, or `pulse_gc.hpp`, never install signal handlers, and never eagerly fault physical pages. `in_cage(ptr)` stays a single unsigned range test (`(uintptr_t(p) - cage_base) < cage_size`). Mechanically enforced by `lexical-arena-zero-deps` in [`policy.toml`](../policy.toml).
- **Portable Google Highway SIMD (`cpp/include/dct8/dct8.hpp`):** all vector marking and sweeping uses `hwy::HWY_NAMESPACE` (`#include "hwy/highway.h"`). Never write raw NEON/AVX intrinsics for SIMD loops (spin-wait pause hints such as `_mm_pause()` are the only permitted scalar intrinsic).
- **Exact `consteval` pointer projection:** `type_has_any_ptr<T>()` and `kTypePtrMask<T>` must stay sound for aggregates, scalar C arrays, and private-field classes. Never misclassify a pointer-bearing type or non-trivially-destructible type as `NOSCAN`.
- **MMU `PROT_READ` write-watch signal safety:** `GlobalVaPool::wp_signal_handler` runs in `SA_SIGINFO` signal context. Keep it strictly async-signal-safe (atomic loads/stores and `mprotect` only; zero heap allocations, mutexes, or I/O), and always chain non-DCT8 faults immediately to the previous handler or `SIG_DFL`.
- **Real-time unmanaged thread isolation:** never register or pause threads outside `dct8::guard`, and preserve `unmanaged_guard` register/stack snapshots and `dct8::poll()` cooperative safepoints.
- **Portable CMake discovery:** discover Google Highway via `find_package(hwy CONFIG)` -> `PkgConfig` -> `FetchContent` (`1.2.0`). Never hardcode machine-local paths (`/opt/homebrew`, `/Users/`, `/home/`); enforced by `portable-build-paths` in [`policy.toml`](../policy.toml).

## Universal C++20 engineering rules

- **Toolchain & compiler floor:** C++20 (`cxx_std_20`, `CMAKE_CXX_EXTENSIONS OFF`), CMake 3.22+, GCC 11+, Clang 15+, macOS 13.0+ libc++. Compile tests and workers with `-Wall -Wextra` (plus `-Wpedantic` where compatible with inline asm/GNU attributes, and `-Werror` when `DCT8_WARNINGS_AS_ERRORS=ON`; MSVC `/W4 /utf-8 /permissive-` + `/WX`). Never add unreasoned `#pragma diagnostic ignored` or `NOLINT` suppressions.
- **Formatting & static analysis:** [`.clang-format`](../.clang-format) owns layout (LLVM-based, 4-space indent, 100 columns, `PointerAlignment: Left`, `SortIncludes: Never`, `Standard: c++20`); [`.clang-tidy`](../.clang-tidy) configures static safety checks. Format new or edited C++ code with `clang-format` (or `clice format`) and lint against `build/compile_commands.json` with `clang-tidy` (or `clice lint`).
- **Naming:** follow `PascalCase` for new internal types, concepts, enums, enumerators, and template parameters; `snake_case` for functions, variables, and public struct fields; `snake_case_` (trailing underscore) for private class members; `UPPER_CASE` for new `constexpr`/`static const` constants; `DCT8_UPPER_CASE` for new macros; `snake_case.hpp`/`.cpp` for files; `is_*`/`has_*` for predicates. Existing STL-style public names (`space`, `guard`, `unmanaged_guard`, `var`, `config`, `stats`, `lexical_arena`, `allocator`) are preserved for 0.x API stability. Never use leading `_` + uppercase or `__`.
- **Namespaces & headers:** use `dct8` and `dct8::detail` only (no `using namespace` in headers; no `namespace std` injection). Use `#pragma once` only in C++ headers. Group includes in 4 blank-line-separated alphabetical blocks: (1) own header, (2) C/C++ standard library `<...>`, (3) third-party `<...>`, (4) project `"..."`. Keep `<dct8/lexical_arena.hpp>` strictly stdlib + POSIX `<sys/mman.h>` only.
- **Ownership, views & classes:** prefer value semantics and Rule of Zero outside encapsulated low-level allocator/arena/MMU primitives (`space`, `GlobalVaPool`, `lexical_arena`). Single-argument constructors must be `explicit`; avoid new implicit conversion operators (existing `var<T>::operator T*()` is retained for 0.x compatibility). Pass cheap values and views (`std::span`, `std::string_view`) by value, larger non-consumed inputs by `const&`, and consumed sinks by `&&`. Use aggregate options structs (`dct8::config`) or `enum class`, never boolean flag chains.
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

For sanitizer validation of non-interposed paths, build with `-DDCT8_DISABLE_GLOBAL_NEW_OVERRIDE` and `-DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer"`.
