// SPDX-License-Identifier: MIT

//! DCT8 Layer 0 memory substrate: demand-paged virtual-cage lexical arenas and
//! zero-`unsafe` handle-indexed dual-bank regions.
//!
//! # Architecture & Interface Contract
//!
//! - [`TypedBank`] and [`DualBank`] (`no_std` + `alloc`, `#![forbid(unsafe_code)]`):
//!   contiguous `u32`-addressed value and slice arenas with single-store LIFO
//!   [`BankMark`] rewind and direct scratch-to-session subgraph promotion.
//!   Designed for pure-functional evaluators and typecheckers (such as NbE
//!   kernels) where inner reductions allocate millions of transient nodes and
//!   promote only the surviving normal form into the outer session bank without
//!   violating strict single-cursor LIFO.
//! - [`LexicalCage`] and [`LexicalScope`] (`feature = "std"`): process-wide
//!   demand-paged 4 GiB POSIX virtual cage (`MAP_NORESERVE` where supported),
//!   recyclable 4 MiB per-thread slices, 1-ALU [`in_cage`] classification, and
//!   OS page discard (`MADV_FREE_REUSABLE` / `MADV_DONTNEED`) on thread exit or
//!   explicit [`LexicalCage::trim_current_thread`].

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod bank;
#[cfg(feature = "std")]
pub mod cage;

pub use bank::{BankId, BankMark, BankSlice, DualBank, OverflowError, TypedBank};
#[cfg(feature = "std")]
pub use cage::{
    CAGE_DEFAULT_BYTES, DEFAULT_ALIGN, LexicalCage, LexicalMark, LexicalScope, SLICE_BYTES,
    cage_base, in_cage,
};
