// SPDX-License-Identifier: MIT

//! Demand-paged POSIX virtual-address cage (`LexicalCage`) and thread-local
//! `LexicalScope` matching the C++20 `dct8::lexical_arena` contract.

use alloc::alloc::{Layout, alloc, dealloc};
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Default virtual-address reservation size (4 GiB).
pub const CAGE_DEFAULT_BYTES: usize = 4usize << 30;
/// Per-thread slice size carved out of the virtual cage (4 MiB, up to 1,024 threads).
pub const SLICE_BYTES: usize = 4usize << 20;
/// Default allocation alignment inside a slice (64-byte cache line).
pub const DEFAULT_ALIGN: usize = 64;

const MAX_SLICES: usize = CAGE_DEFAULT_BYTES / SLICE_BYTES;

static CAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static CAGE_SIZE: AtomicUsize = AtomicUsize::new(0);

/// O(1) single-subtraction range check classifying whether `ptr` resides inside
/// the process-wide demand-paged virtual cage.
#[inline(always)]
pub fn in_cage(ptr: *const u8) -> bool {
    let sz = CAGE_SIZE.load(Ordering::Acquire);
    if sz == 0 {
        return false;
    }
    let base = CAGE_BASE.load(Ordering::Relaxed);
    (ptr as usize).wrapping_sub(base) < sz
}

/// Returns the virtual base address of the process cage (initializing it on first call).
#[inline]
pub fn cage_base() -> usize {
    LexicalCage::global().base
}

#[cfg(unix)]
fn os_page_size() -> usize {
    static PAGE_SIZE: AtomicUsize = AtomicUsize::new(0);
    let cached = PAGE_SIZE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and queries an immutable kernel constant.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page = if raw > 0 && (raw as usize).is_power_of_two() {
        raw as usize
    } else {
        4096
    };
    PAGE_SIZE.store(page, Ordering::Relaxed);
    page
}

#[cfg(unix)]
fn os_vm_reserve(bytes: usize) -> Option<NonNull<u8>> {
    if bytes == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
    #[cfg(not(target_os = "linux"))]
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON;

    // SAFETY: Anonymous private mapping with null hint requests fresh demand-paged VA space
    // without touching existing mappings; MAP_FAILED is checked before constructing NonNull.
    let ptr = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        None
    } else {
        NonNull::new(ptr.cast::<u8>())
    }
}

#[cfg(unix)]
fn os_vm_discard_pages(base: usize, bytes: usize) {
    if bytes == 0 || base == 0 {
        return;
    }
    let page = os_page_size();
    let mask = page - 1;
    let Some(start_raw) = base.checked_add(mask) else {
        return;
    };
    let Some(end_raw) = base.checked_add(bytes) else {
        return;
    };
    let start = start_raw & !mask;
    let end = end_raw & !mask;
    if end <= start {
        return;
    }
    #[cfg(target_os = "macos")]
    let advice = libc::MADV_FREE_REUSABLE;
    #[cfg(not(target_os = "macos"))]
    let advice = libc::MADV_DONTNEED;

    // SAFETY: `[start, end)` is OS-page-aligned and lies strictly within an unused suffix
    // of a thread-owned private anonymous slice inside the virtual cage.
    unsafe {
        let _ = libc::madvise(start as *mut libc::c_void, end - start, advice);
    }
}

#[cfg(unix)]
fn os_vm_release(base: usize, bytes: usize) {
    if bytes == 0 || base == 0 {
        return;
    }
    // SAFETY: Only invoked on standalone fallback mappings owned exclusively by the exiting thread.
    unsafe {
        let _ = libc::munmap(base as *mut libc::c_void, bytes);
    }
}

#[cfg(not(unix))]
fn os_vm_reserve(_bytes: usize) -> Option<NonNull<u8>> {
    None
}

#[cfg(not(unix))]
fn os_vm_discard_pages(_base: usize, _bytes: usize) {}

#[cfg(not(unix))]
fn os_vm_release(_base: usize, _bytes: usize) {}

struct CageFreePool {
    next_fresh: usize,
    free_stack: Vec<u32>,
}

/// Process-wide demand-paged virtual cage managing recyclable 4 MiB thread slices.
pub struct LexicalCage {
    base: usize,
    size: usize,
    max_slices: usize,
    pool: Mutex<CageFreePool>,
}

impl LexicalCage {
    /// Initializes or retrieves the process-wide [`LexicalCage`].
    pub fn global() -> &'static Self {
        static INSTANCE: OnceLock<LexicalCage> = OnceLock::new();
        INSTANCE.get_or_init(Self::init)
    }

    fn init() -> Self {
        let mut try_bytes = CAGE_DEFAULT_BYTES;
        while try_bytes >= SLICE_BYTES {
            if let Some(ptr) = os_vm_reserve(try_bytes) {
                let base = ptr.as_ptr() as usize;
                let max_slices = try_bytes / SLICE_BYTES;
                CAGE_BASE.store(base, Ordering::Relaxed);
                CAGE_SIZE.store(try_bytes, Ordering::Release);
                return Self {
                    base,
                    size: try_bytes,
                    max_slices,
                    pool: Mutex::new(CageFreePool {
                        next_fresh: 0,
                        free_stack: Vec::with_capacity(max_slices.min(MAX_SLICES)),
                    }),
                };
            }
            try_bytes >>= 1;
        }
        Self {
            base: 0,
            size: 0,
            max_slices: 0,
            pool: Mutex::new(CageFreePool {
                next_fresh: 0,
                free_stack: Vec::new(),
            }),
        }
    }

    /// Reserved virtual size in bytes (`0` if OS virtual reservation failed).
    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Discards unused physical OS pages above the calling thread's current bump
    /// cursor (`MADV_FREE_REUSABLE` on macOS, `MADV_DONTNEED` on Linux/Unix).
    ///
    /// When called outside all active [`LexicalScope`]s on the thread, this
    /// reclaims physical RSS across the entire 4 MiB thread slice while retaining
    /// the slice reservation for subsequent zero-syscall reuse.
    pub fn trim_current_thread() {
        let _ = TLS_SLICE.try_with(|cell| {
            // SAFETY: Thread-local non-reentrant read; only whole OS pages strictly at or above
            // `st.cur` within `[slice_base, end)` are advised unused.
            let st = unsafe { &*cell.0.get() };
            if st.slice_base != 0 && st.cur < st.end {
                os_vm_discard_pages(st.cur, st.end - st.cur);
            }
        });
    }

    fn acquire_slice(&self) -> Option<(usize, u32)> {
        if self.base == 0 || self.max_slices == 0 {
            return None;
        }
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = pool.free_stack.pop() {
            return Some((self.base + (idx as usize) * SLICE_BYTES, idx));
        }
        if pool.next_fresh < self.max_slices {
            let idx = pool.next_fresh as u32;
            pool.next_fresh += 1;
            return Some((self.base + (idx as usize) * SLICE_BYTES, idx));
        }
        None
    }

    fn release_slice(&self, idx: u32) {
        if self.base == 0 || (idx as usize) >= self.max_slices {
            return;
        }
        let slice_addr = self.base + (idx as usize) * SLICE_BYTES;
        os_vm_discard_pages(slice_addr, SLICE_BYTES);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if pool.free_stack.len() < self.max_slices {
            pool.free_stack.push(idx);
        }
    }
}

struct OverflowAlloc {
    ptr: NonNull<u8>,
    layout: Layout,
}

/// Opaque LIFO mark returned by [`LexicalScope::enter_raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LexicalMark {
    slice_base: usize,
    cur: usize,
    overflow_len: usize,
}

#[derive(Clone, Copy)]
struct ScopeFrame {
    id: u64,
    mark: LexicalMark,
    active: bool,
}

struct ThreadSliceState {
    initialized: bool,
    owns_mmap: bool,
    slice_idx: u32,
    slice_base: usize,
    cur: usize,
    end: usize,
    next_frame_id: u64,
    frames: Vec<ScopeFrame>,
    overflow: Vec<OverflowAlloc>,
}

impl ThreadSliceState {
    const fn new() -> Self {
        Self {
            initialized: false,
            owns_mmap: false,
            slice_idx: u32::MAX,
            slice_base: 0,
            cur: 0,
            end: 0,
            next_frame_id: 1,
            frames: Vec::new(),
            overflow: Vec::new(),
        }
    }

    fn ensure_init(&mut self) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        self.frames.reserve(16);
        if let Some((base, idx)) = LexicalCage::global().acquire_slice() {
            self.slice_idx = idx;
            self.owns_mmap = false;
            self.slice_base = base;
            self.cur = base;
            self.end = base + SLICE_BYTES;
            return;
        }
        if let Some(ptr) = os_vm_reserve(SLICE_BYTES) {
            let base = ptr.as_ptr() as usize;
            self.owns_mmap = true;
            self.slice_base = base;
            self.cur = base;
            self.end = base + SLICE_BYTES;
        }
    }

    #[inline(always)]
    fn capture_mark(&self) -> LexicalMark {
        LexicalMark {
            slice_base: self.slice_base,
            cur: self.cur,
            overflow_len: self.overflow.len(),
        }
    }

    fn rewind_to_mark(&mut self, mark: LexicalMark) {
        if mark.slice_base != self.slice_base {
            return;
        }
        if self.slice_base != 0 {
            let aligned_target = mark.cur & !(DEFAULT_ALIGN - 1);
            if aligned_target >= self.slice_base && aligned_target <= self.cur {
                self.cur = aligned_target;
            }
        } else if mark.cur == 0 {
            self.cur = 0;
        }
        if self.overflow.len() > mark.overflow_len {
            self.free_overflow_since(mark.overflow_len);
        }
    }

    fn free_overflow_since(&mut self, target_len: usize) {
        while self.overflow.len() > target_len {
            if let Some(ovf) = self.overflow.pop() {
                // SAFETY: Every OverflowAlloc was allocated via `alloc::alloc::alloc` with `ovf.layout`.
                unsafe { dealloc(ovf.ptr.as_ptr(), ovf.layout) };
            }
        }
    }
}

impl Drop for ThreadSliceState {
    fn drop(&mut self) {
        self.free_overflow_since(0);
        if self.slice_base != 0 {
            if self.owns_mmap {
                os_vm_release(self.slice_base, SLICE_BYTES);
            } else if self.slice_idx != u32::MAX {
                LexicalCage::global().release_slice(self.slice_idx);
            }
        }
        self.initialized = false;
        self.owns_mmap = false;
        self.slice_idx = u32::MAX;
        self.slice_base = 0;
        self.cur = 0;
        self.end = 0;
        self.frames.clear();
    }
}

struct TlsCell(UnsafeCell<ThreadSliceState>);

std::thread_local! {
    static TLS_SLICE: TlsCell = const { TlsCell(UnsafeCell::new(ThreadSliceState::new())) };
}

/// RAII thread-local bump scope backed by the 4 GiB [`LexicalCage`].
///
/// Enforces strict innermost-frame LIFO allocation: attempting to allocate from
/// an outer `LexicalScope` while an inner `LexicalScope` is active returns `None`,
/// and dropping an outer scope out of order defers cursor/overflow rewind until
/// all inner scopes exit.
pub struct LexicalScope {
    frame_id: u64,
    _not_send: core::marker::PhantomData<*mut ()>,
}

impl Default for LexicalScope {
    fn default() -> Self {
        Self::new()
    }
}

impl LexicalScope {
    /// Enters a new LIFO lexical scope on the calling thread.
    #[inline]
    pub fn new() -> Self {
        let frame_id = TLS_SLICE.with(|cell| {
            // SAFETY: `TLS_SLICE` is strictly thread-local and never re-entered inside this closure.
            let st = unsafe { &mut *cell.0.get() };
            st.ensure_init();
            let id = st.next_frame_id;
            st.next_frame_id += 1;
            let mark = st.capture_mark();
            st.frames.push(ScopeFrame {
                id,
                mark,
                active: true,
            });
            id
        });
        Self {
            frame_id,
            _not_send: core::marker::PhantomData,
        }
    }

    /// Low-level unpaired enter returning a [`LexicalMark`] for JIT / manual frames.
    #[inline]
    pub fn enter_raw() -> LexicalMark {
        TLS_SLICE.with(|cell| {
            // SAFETY: `TLS_SLICE` is strictly thread-local and non-reentrant.
            let st = unsafe { &mut *cell.0.get() };
            st.ensure_init();
            st.capture_mark()
        })
    }

    /// Low-level unpaired rewind restoring the cursor and freeing overflow blocks
    /// allocated after `mark`.
    ///
    /// # Safety
    ///
    /// `mark` must have been obtained from [`Self::enter_raw`] on the calling
    /// thread, no references or pointers allocated after `mark` may be accessed
    /// after this call, and no [`LexicalScope`] entered after `mark` may remain live.
    #[inline]
    pub unsafe fn leave_raw(mark: LexicalMark) {
        let _ = TLS_SLICE.try_with(|cell| {
            // SAFETY: Thread-local non-reentrant access; caller upholds the `leave_raw` safety contract.
            let st = unsafe { &mut *cell.0.get() };
            if mark.slice_base == st.slice_base {
                while st.frames.last().is_some_and(|f| {
                    f.mark.cur >= mark.cur && f.mark.overflow_len >= mark.overflow_len
                }) {
                    st.frames.pop();
                }
                st.rewind_to_mark(mark);
            }
        });
    }

    /// Discards unused physical OS pages above the current page-aligned cursor in
    /// the calling thread's slice (`MADV_FREE_REUSABLE` / `MADV_DONTNEED`).
    #[inline]
    pub fn discard_unused_pages(&self) {
        LexicalCage::trim_current_thread();
    }

    /// Allocates `bytes` with `align` (power of two, rounded up to 64B stride in slice).
    ///
    /// Returns `None` if `align` is invalid, arithmetic overflows, `self` is not
    /// the innermost active [`LexicalScope`] on this thread, or the OS is out of memory.
    #[inline]
    pub fn alloc_bytes(&self, bytes: usize, align: usize) -> Option<NonNull<u8>> {
        if align == 0 || !align.is_power_of_two() {
            return None;
        }
        let eff_align = align.max(8);
        let sz = if bytes == 0 { eff_align } else { bytes };

        TLS_SLICE.with(|cell| {
            // SAFETY: Thread-local non-reentrant access.
            let st = unsafe { &mut *cell.0.get() };
            st.ensure_init();
            if st.frames.last().map(|f| f.id) != Some(self.frame_id) {
                return None;
            }
            if st.cur != 0 {
                let mask = eff_align - 1;
                let aligned = st.cur.checked_add(mask)? & !mask;
                let next = aligned.checked_add(sz)?;
                let next64 = next.checked_add(DEFAULT_ALIGN - 1)? & !(DEFAULT_ALIGN - 1);
                if next64 <= st.end {
                    st.cur = next64;
                    return NonNull::new(aligned as *mut u8);
                }
            }
            let layout = Layout::from_size_align(sz, eff_align.max(DEFAULT_ALIGN)).ok()?;
            // SAFETY: `layout` has non-zero size `sz >= 1` and valid power-of-two alignment.
            let raw = unsafe { alloc(layout) };
            let ptr = NonNull::new(raw)?;
            st.overflow.push(OverflowAlloc { ptr, layout });
            Some(ptr)
        })
    }

    /// Allocates and initializes a `Copy` slice inside the active lexical scope.
    #[inline]
    #[allow(
        clippy::mut_from_ref,
        reason = "Arena bump allocation yields disjoint freshly-carved regions per call"
    )]
    pub fn alloc_slice_copy<T: Copy>(&self, src: &[T]) -> Option<&mut [T]> {
        if src.is_empty() {
            return Some(&mut []);
        }
        if core::mem::size_of::<T>() == 0 {
            // SAFETY: Zero-sized elements require zero storage; `NonNull::dangling()` is properly aligned.
            return unsafe {
                Some(core::slice::from_raw_parts_mut(
                    NonNull::<T>::dangling().as_ptr(),
                    src.len(),
                ))
            };
        }
        let bytes = core::mem::size_of_val(src);
        let align = core::mem::align_of::<T>().max(DEFAULT_ALIGN);
        let ptr = self.alloc_bytes(bytes, align)?.cast::<T>();
        // SAFETY: `ptr` is freshly allocated from the innermost frame, aligned for `T`,
        // non-overlapping with `src`, and remains live until `self` drops.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len());
            Some(core::slice::from_raw_parts_mut(ptr.as_ptr(), src.len()))
        }
    }

    /// Allocates a `count`-element slice filled with `value` (`>= 64B` aligned).
    #[inline]
    #[allow(
        clippy::mut_from_ref,
        reason = "Arena bump allocation yields disjoint freshly-carved regions per call"
    )]
    pub fn alloc_slice_fill<T: Copy>(&self, count: usize, value: T) -> Option<&mut [T]> {
        if count == 0 {
            return Some(&mut []);
        }
        if core::mem::size_of::<T>() == 0 {
            // SAFETY: Zero-sized elements require zero storage; `NonNull::dangling()` is properly aligned.
            return unsafe {
                Some(core::slice::from_raw_parts_mut(
                    NonNull::<T>::dangling().as_ptr(),
                    count,
                ))
            };
        }
        let bytes = count.checked_mul(core::mem::size_of::<T>())?;
        let align = core::mem::align_of::<T>().max(DEFAULT_ALIGN);
        let ptr = self.alloc_bytes(bytes, align)?.cast::<T>();
        // SAFETY: `ptr` is freshly allocated for `count` elements of `T`; every slot is initialized
        // via `write` before forming the mutable slice reference tied to `&self`.
        unsafe {
            let base = ptr.as_ptr();
            for i in 0..count {
                base.add(i).write(value);
            }
            Some(core::slice::from_raw_parts_mut(base, count))
        }
    }
}

impl Drop for LexicalScope {
    #[inline]
    fn drop(&mut self) {
        let _ = TLS_SLICE.try_with(|cell| {
            // SAFETY: Thread-local non-reentrant access; `try_with` gracefully skips if TLS
            // was already torn down by `ThreadSliceState::drop`.
            let st = unsafe { &mut *cell.0.get() };
            if st.frames.last().map(|f| f.id) == Some(self.frame_id) {
                let Some(top) = st.frames.pop() else {
                    return;
                };
                let mut earliest = top.mark;
                while st.frames.last().is_some_and(|f| !f.active) {
                    if let Some(prev) = st.frames.pop() {
                        earliest = prev.mark;
                    }
                }
                st.rewind_to_mark(earliest);
            } else if let Some(frame) = st.frames.iter_mut().rev().find(|f| f.id == self.frame_id) {
                frame.active = false;
            }
        });
    }
}
