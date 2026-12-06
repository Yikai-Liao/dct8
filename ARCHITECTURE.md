# DCT8 Architecture

## Two-Layer Memory Substrate

1. **`include/dct8/lexical_arena.hpp` (`dct8::lexical_arena` / `dct8::lexical_region`)**
   - Reserves a single 4 GiB demand-paged virtual address cage (`MAP_NORESERVE`) partitioned into 64 MiB thread-local slices.
   - Provides 1-instruction `in_cage(ptr)` classification (used by `v16` to separate JIT frame scratch allocations from CPython `PyObject*` pointers) and single-store LIFO `enter()` / `alloc()` / `leave(mark)` rewind.

2. **`include/dct8/dct8.hpp` (`Gen-Stride-Immix` Local Tracing GC)**
   - **Lexical Interposition**: `dct8::space`, `dct8::guard`, `dct8::unmanaged_guard`, `dct8::var<T>`, and typed `dct8::make<T>(...)`.
   - **Compile-Time Pointer Projection**: C++20 `[dcl.init.aggr]/16` `consteval` inspection computes exact pointer-offset bitmasks (`kTypePtrMask<T>`) and routes pointer-free structs to `NOSCAN` blocks.
   - **Hardware Write-Watched Generational Eden**: Dynamic L1/L2/L3 cache-topology discovery sizes per-CPU Eden budgets and uses `mprotect(..., PROT_READ)` + `SA_SIGINFO` to keep single-writer persistent graphs at zero-STW microsecond pauses until cross-thread mutation occurs.
   - **Google Highway SIMD Wavefront**: Portable `hwy::HWY_NAMESPACE` marking across ARM64 NEON/SVE2 and x86_64 AVX2/AVX-512 with sidecar `BlockMeta` bitmaps.
