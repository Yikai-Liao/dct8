// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

//! Safe handle-indexed contiguous bump banks and dual-bank scratch promotion.
//!
//! Hides backing vector growth, `u32` capacity bounds, and rewind bookkeeping.
//! Callers address elements by [`BankId`] (`u32`) or [`BankSlice`] (`offset, len`),
//! enabling zero-`unsafe` O(1) mark/rewind and single-pass promotion from an
//! inner scratch bank to an outer session bank.

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

/// Compact 32-bit index into a [`TypedBank`].
#[repr(transparent)]
pub struct BankId<T> {
    raw: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for BankId<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for BankId<T> {}

impl<T> PartialEq for BankId<T> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<T> Eq for BankId<T> {}

impl<T> PartialOrd for BankId<T> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for BankId<T> {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.raw.cmp(&other.raw)
    }
}

impl<T> core::hash::Hash for BankId<T> {
    #[inline(always)]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl<T> fmt::Debug for BankId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BankId({})", self.raw)
    }
}

impl<T> BankId<T> {
    /// Creates an identifier from a raw `u32` slot index.
    #[inline(always)]
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            raw,
            _marker: PhantomData,
        }
    }

    /// Returns the underlying `u32` slot index.
    #[inline(always)]
    pub const fn raw(self) -> u32 {
        self.raw
    }

    /// Returns the slot index widened to `usize`.
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.raw as usize
    }
}

/// Contiguous slice handle `(start, len)` inside a [`TypedBank`].
pub struct BankSlice<T> {
    start: u32,
    len: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for BankSlice<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for BankSlice<T> {}

impl<T> PartialEq for BankSlice<T> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.start == other.start && self.len == other.len
    }
}

impl<T> Eq for BankSlice<T> {}

impl<T> core::hash::Hash for BankSlice<T> {
    #[inline(always)]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.start.hash(state);
        self.len.hash(state);
    }
}

impl<T> fmt::Debug for BankSlice<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BankSlice({}..{})",
            self.start,
            self.start.saturating_add(self.len)
        )
    }
}

impl<T> BankSlice<T> {
    /// Empty slice constant requiring zero bank storage.
    pub const EMPTY: Self = Self {
        start: 0,
        len: 0,
        _marker: PhantomData,
    };

    /// Creates a slice handle from raw `(start, len)`.
    #[inline(always)]
    pub const fn from_raw(start: u32, len: u32) -> Self {
        Self {
            start,
            len,
            _marker: PhantomData,
        }
    }

    /// Number of elements in the slice.
    #[inline(always)]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Returns `true` when the slice has zero elements.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Raw starting index.
    #[inline(always)]
    pub const fn start_raw(self) -> u32 {
        self.start
    }
}

/// Opaque LIFO watermark into a [`TypedBank`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankMark {
    len: u32,
}

impl BankMark {
    /// Raw element count captured at mark time.
    #[inline(always)]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Returns `true` if the mark was captured on an empty bank.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Returned when a [`TypedBank`] exceeds its configured `u32` slot ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverflowError;

impl fmt::Display for OverflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TypedBank slot ceiling exceeded")
    }
}

impl core::error::Error for OverflowError {}

/// Contiguous `u32`-addressed bump bank with O(1) [`BankMark`] rewind.
///
/// For `Copy` / trivially droppable elements (such as `16B` NbE `Value` nodes),
/// `rewind` compiles down to a single `Vec::truncate` length store while keeping
/// backing capacity warm in L1/L2 cache across thousands of scopes.
#[derive(Debug, Clone)]
pub struct TypedBank<T> {
    items: Vec<T>,
    max_items: u32,
}

impl<T> Default for TypedBank<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> TypedBank<T> {
    /// Default hard ceiling (`u32::MAX - 1` slots).
    pub const DEFAULT_MAX_ITEMS: u32 = u32::MAX - 1;

    /// Creates an empty bank with default `u32` capacity ceiling.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            max_items: Self::DEFAULT_MAX_ITEMS,
        }
    }

    /// Creates a bank with pre-allocated capacity and an explicit slot ceiling.
    #[inline]
    pub fn with_limits(initial_cap: usize, max_items: u32) -> Self {
        let cap = initial_cap.min(max_items as usize);
        Self {
            items: Vec::with_capacity(cap),
            max_items,
        }
    }

    /// Number of live elements currently in the bank.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if no elements are live.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Allocated slot capacity of the underlying buffer.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.items.capacity()
    }

    /// Captures the current watermark for a subsequent [`Self::rewind`].
    #[inline(always)]
    pub fn mark(&self) -> BankMark {
        BankMark {
            len: self.items.len() as u32,
        }
    }

    /// Rewinds the bank back to `mark`, dropping any elements allocated after it.
    ///
    /// If `mark` is ahead of the current length (for example after a full reset),
    /// this call is a safe no-op.
    #[inline(always)]
    pub fn rewind(&mut self, mark: BankMark) {
        let target = mark.len as usize;
        if target < self.items.len() {
            self.items.truncate(target);
        }
    }

    /// Clears all live elements while retaining allocated capacity.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Clears all live elements and shrinks retained capacity to at most `max_retained`.
    #[inline]
    pub fn reset_and_trim(&mut self, max_retained: usize) {
        self.items.clear();
        if self.items.capacity() > max_retained {
            self.items.shrink_to(max_retained);
        }
    }

    /// Appends one item and returns its [`BankId`], or [`OverflowError`] if the
    /// configured slot ceiling is reached.
    #[inline(always)]
    pub fn push(&mut self, item: T) -> Result<BankId<T>, OverflowError> {
        let idx = self.items.len();
        if idx >= self.max_items as usize {
            return Err(OverflowError);
        }
        self.items.push(item);
        Ok(BankId::from_raw(idx as u32))
    }

    /// Appends a contiguous slice of `Copy` items and returns a [`BankSlice`].
    #[inline]
    pub fn extend_copy(&mut self, src: &[T]) -> Result<BankSlice<T>, OverflowError>
    where
        T: Copy,
    {
        if src.is_empty() {
            return Ok(BankSlice::EMPTY);
        }
        let start = self.items.len();
        let end = start.checked_add(src.len()).ok_or(OverflowError)?;
        if end > self.max_items as usize {
            return Err(OverflowError);
        }
        self.items.extend_from_slice(src);
        Ok(BankSlice::from_raw(start as u32, src.len() as u32))
    }

    /// Borrows the element at `id`.
    #[inline(always)]
    pub fn get(&self, id: BankId<T>) -> &T {
        &self.items[id.index()]
    }

    /// Mutably borrows the element at `id`.
    #[inline(always)]
    pub fn get_mut(&mut self, id: BankId<T>) -> &mut T {
        &mut self.items[id.index()]
    }

    /// Checked borrow of `id`, returning `None` if `id` was invalidated by rewind.
    #[inline(always)]
    pub fn try_get(&self, id: BankId<T>) -> Option<&T> {
        self.items.get(id.index())
    }

    /// Borrows the contiguous slice identified by `handle`.
    #[inline(always)]
    pub fn slice(&self, handle: BankSlice<T>) -> &[T] {
        if handle.is_empty() {
            return &[];
        }
        let start = handle.start as usize;
        let end = start
            .checked_add(handle.len())
            .expect("BankSlice range overflow");
        &self.items[start..end]
    }

    /// Checked slice borrow, returning `None` if `handle` was invalidated by rewind.
    #[inline(always)]
    pub fn try_slice(&self, handle: BankSlice<T>) -> Option<&[T]> {
        if handle.is_empty() {
            return Some(&[]);
        }
        let start = handle.start as usize;
        let end = start.checked_add(handle.len())?;
        self.items.get(start..end)
    }

    /// Borrows all live items as a slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }
}

/// Paired `(session, scratch)` region solving the single-cursor LIFO promotion gap.
///
/// Inner reductions allocate freely inside `scratch`, then promote only the
/// surviving result subgraph directly into `session` before `scratch` rewinds
/// to its entry watermark in O(1).
#[derive(Debug)]
pub struct DualBank<SessionItem, ScratchItem = SessionItem> {
    /// Long-lived session bank (reused across a batch of declarations).
    pub session: TypedBank<SessionItem>,
    /// Short-lived scratch bank (rewound at the end of every inner scope).
    pub scratch: TypedBank<ScratchItem>,
}

impl<SessionItem, ScratchItem> Default for DualBank<SessionItem, ScratchItem> {
    fn default() -> Self {
        Self::new()
    }
}

impl<SessionItem, ScratchItem> DualBank<SessionItem, ScratchItem> {
    /// Creates an empty dual-bank pair with default `u32` ceilings.
    #[inline]
    pub const fn new() -> Self {
        Self {
            session: TypedBank::new(),
            scratch: TypedBank::new(),
        }
    }

    /// Creates a new dual-bank pair with explicit capacities and ceilings.
    #[inline]
    pub fn with_limits(
        session_cap: usize,
        session_max: u32,
        scratch_cap: usize,
        scratch_max: u32,
    ) -> Self {
        Self {
            session: TypedBank::with_limits(session_cap, session_max),
            scratch: TypedBank::with_limits(scratch_cap, scratch_max),
        }
    }

    /// Runs `f` with mutable access to both `session` and `scratch`, rewinding
    /// `scratch` back to its entry watermark unconditionally upon return.
    #[inline(always)]
    pub fn with_scratch<R>(
        &mut self,
        f: impl FnOnce(&mut TypedBank<SessionItem>, &mut TypedBank<ScratchItem>) -> R,
    ) -> R {
        let mark = self.scratch.mark();
        struct Guard<'a, T> {
            bank: &'a mut TypedBank<T>,
            mark: BankMark,
        }
        impl<T> Drop for Guard<'_, T> {
            #[inline(always)]
            fn drop(&mut self) {
                self.bank.rewind(self.mark);
            }
        }
        let guard = Guard {
            bank: &mut self.scratch,
            mark,
        };
        f(&mut self.session, guard.bank)
    }

    /// Clears all live elements from both `session` and `scratch` while retaining capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.session.clear();
        self.scratch.clear();
    }

    /// Clears both banks and trims excess capacity above the specified bounds.
    #[inline]
    pub fn reset_session(&mut self, max_session_cap: usize, max_scratch_cap: usize) {
        self.session.reset_and_trim(max_session_cap);
        self.scratch.reset_and_trim(max_scratch_cap);
    }
}
