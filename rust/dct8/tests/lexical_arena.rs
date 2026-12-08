// SPDX-License-Identifier: MIT
//! Integration tests for DCT8 virtual cage and dual-bank scratch promotion.

use dct8::{BankId, BankSlice, DualBank, OverflowError, TypedBank};
#[cfg(feature = "std")]
use dct8::{
    CAGE_DEFAULT_BYTES, DEFAULT_ALIGN, LexicalCage, LexicalScope, SLICE_BYTES, cage_base, in_cage,
};

#[cfg(feature = "std")]
#[test]
fn virtual_cage_nested_rewind_alignment_and_in_cage_classification() {
    let base = cage_base();
    assert_ne!(base, 0);
    assert!(LexicalCage::global().size() >= SLICE_BYTES);
    assert!(LexicalCage::global().size() <= CAGE_DEFAULT_BYTES);

    let outer = LexicalScope::new();
    assert!(outer.alloc_bytes(64, 0).is_none());
    assert!(outer.alloc_bytes(64, 3).is_none());

    let a = outer
        .alloc_slice_copy(&[10u64, 20, 30, 40])
        .expect("outer slice");
    let a_ptr = a.as_ptr().cast::<u8>();
    assert_eq!((a_ptr as usize) % DEFAULT_ALIGN, 0);
    assert!(in_cage(a_ptr));

    // Zero-sized and empty slices succeed without consuming storage.
    let empty: &mut [u64] = outer.alloc_slice_fill(0, 1).expect("empty fill");
    assert!(empty.is_empty());
    let zst: &mut [()] = outer.alloc_slice_fill(8, ()).expect("zst fill");
    assert_eq!(zst.len(), 8);

    let inner_addr = {
        let inner = LexicalScope::new();
        let b = inner.alloc_slice_fill(16, 99u64).expect("inner slice");
        assert!(in_cage(b.as_ptr().cast::<u8>()));
        assert_eq!(b[0], 99);
        assert_eq!(b[15], 99);

        // Over-aligned small allocation (`16 B` @ `256 B` align) stays inside the slice.
        let over = inner.alloc_bytes(16, 256).expect("256B aligned");
        assert_eq!((over.as_ptr() as usize) % 256, 0);
        assert!(in_cage(over.as_ptr()));
        b.as_ptr() as usize
    };

    // Outer allocation remains intact after inner rewind, and next allocation reuses `inner_addr`.
    assert_eq!(a, &[10, 20, 30, 40]);
    let reused = outer.alloc_slice_copy(&[7u64; 4]).expect("reused slice");
    assert_eq!(reused.as_ptr() as usize, inner_addr);

    // Zero-byte allocation consumes one 64B slot inside the cage.
    let z0 = outer.alloc_bytes(0, 64).expect("zero-byte slot");
    let z1 = outer.alloc_bytes(0, 64).expect("next zero-byte slot");
    assert!(in_cage(z0.as_ptr()));
    assert_eq!(
        (z1.as_ptr() as usize) - (z0.as_ptr() as usize),
        DEFAULT_ALIGN
    );

    // Heap Box is outside the 4 GiB cage.
    let heap_box = Box::new(42u64);
    assert!(!in_cage((&*heap_box as *const u64).cast::<u8>()));
}

#[cfg(feature = "std")]
#[test]
fn overflow_beyond_slice_falls_back_and_trims_cleanly() {
    {
        let scope = LexicalScope::new();
        let huge = scope
            .alloc_bytes(SLICE_BYTES + 4096, 64)
            .expect("overflow alloc");
        assert!(!in_cage(huge.as_ptr()));
        scope.discard_unused_pages();
    }
    LexicalCage::trim_current_thread();
}

#[cfg(feature = "std")]
#[test]
fn strict_lifo_guard_and_out_of_order_drop_preserve_soundness() {
    let base_addr = {
        let probe = LexicalScope::new();
        probe.alloc_bytes(64, 64).unwrap().as_ptr() as usize
    };

    let outer = LexicalScope::new();
    let _outer_slot = outer.alloc_slice_copy(&[1u64, 2, 3, 4]).unwrap();

    let inner = LexicalScope::new();
    // Allocating from `outer` while `inner` is active violates LIFO and returns `None`.
    assert!(outer.alloc_bytes(64, 64).is_none());
    assert!(outer.alloc_slice_copy(&[5u64; 4]).is_none());

    let inner_in_cage = inner.alloc_slice_fill(8, 0xABCD_EF01u64).unwrap();
    let inner_overflow = inner
        .alloc_slice_fill((SLICE_BYTES / 8) + 64, 0x1234_5678u64)
        .unwrap();

    // Dropping `outer` out of order while `inner` holds live `&mut` borrows must NOT rewind or UAF.
    drop(outer);
    assert_eq!(inner_in_cage[0], 0xABCD_EF01);
    assert_eq!(inner_overflow[0], 0x1234_5678);
    assert_eq!(inner_overflow[inner_overflow.len() - 1], 0x1234_5678);

    // Once `inner` finally drops, both `inner` and deferred `outer` rewind back to `base_addr`.
    drop(inner);

    let after = LexicalScope::new();
    let next_addr = after.alloc_bytes(64, 64).unwrap().as_ptr() as usize;
    assert_eq!(next_addr, base_addr);
}

#[cfg(feature = "std")]
#[test]
fn unpaired_raw_marks_and_multithreaded_slice_recycling() {
    // 1. Deterministic same-thread `enter_raw` / `leave_raw` address reuse.
    let m0 = LexicalScope::enter_raw();
    let first_raw_addr = {
        let scope = LexicalScope::new();
        let p = scope.alloc_bytes(128, 64).unwrap().as_ptr();
        assert!(in_cage(p));
        p as usize
    };
    // SAFETY: `m0` was captured on this thread and `scope` above was already dropped.
    unsafe { LexicalScope::leave_raw(m0) };
    let reused_raw_addr = {
        let scope = LexicalScope::new();
        scope.alloc_bytes(128, 64).unwrap().as_ptr() as usize
    };
    assert_eq!(reused_raw_addr, first_raw_addr);

    // 2. Spawn 16 sequential short-lived threads; exited threads push their 4 MiB slices
    // onto `free_stack`, so the distinct slice set stays bounded well below 16 even when
    // sibling test threads exit concurrently.
    let mut distinct_slices = std::collections::BTreeSet::new();
    for i in 0..16u64 {
        let addr = std::thread::spawn(move || {
            let scope = LexicalScope::new();
            let s = scope.alloc_slice_fill(4, i).unwrap();
            assert!(in_cage(s.as_ptr().cast::<u8>()));
            assert_eq!(s, &[i; 4]);
            s.as_ptr() as usize
        })
        .join()
        .expect("worker thread");
        distinct_slices.insert(addr);
    }
    assert!(
        distinct_slices.len() <= 8,
        "expected thread-exit slice recycling, got {} distinct slices",
        distinct_slices.len()
    );
}

#[test]
fn dual_bank_promotes_normal_form_before_scratch_rewind() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Node {
        Lit(u64),
        Add(u32, u32),
    }

    fn promote(
        id: BankId<Node>,
        scratch: &TypedBank<Node>,
        session: &mut TypedBank<Node>,
    ) -> BankId<Node> {
        match *scratch.get(id) {
            Node::Lit(n) => session.push(Node::Lit(n)).unwrap(),
            Node::Add(l, r) => {
                let pl = promote(BankId::from_raw(l), scratch, session);
                let pr = promote(BankId::from_raw(r), scratch, session);
                session.push(Node::Add(pl.raw(), pr.raw())).unwrap()
            }
        }
    }

    // `Node` intentionally does NOT implement `Default`; `DualBank::default()` must still work.
    let mut default_banks: DualBank<Node> = DualBank::default();
    assert!(default_banks.session.is_empty());
    default_banks.clear();

    let mut banks: DualBank<Node> = DualBank::with_limits(64, 10_000, 256, 10_000);
    let promoted_root = banks.with_scratch(|session, scratch| {
        for i in 0..500 {
            let _ = scratch.push(Node::Lit(i)).unwrap();
        }
        let l = scratch.push(Node::Lit(40)).unwrap();
        let r = scratch.push(Node::Lit(2)).unwrap();
        let sum = scratch.push(Node::Add(l.raw(), r.raw())).unwrap();
        assert_eq!(scratch.len(), 503);

        promote(sum, scratch, session)
    });

    assert_eq!(banks.scratch.len(), 0);
    assert_eq!(banks.session.len(), 3);
    assert_eq!(*banks.session.get(promoted_root), Node::Add(0, 1));

    // Verify `clear` and `reset_session` zero live items and trim excess capacity.
    banks.clear();
    assert!(banks.session.is_empty());
    assert!(banks.scratch.is_empty());
    assert!(banks.session.try_get(promoted_root).is_none());

    banks.reset_session(0, 0);
    assert_eq!(banks.session.capacity(), 0);
    assert_eq!(banks.scratch.capacity(), 0);
}

#[test]
fn typed_bank_slices_ceilings_and_unwind_rewind() {
    let mut bank = TypedBank::<u32>::with_limits(4, 6);
    assert!(bank.mark().is_empty());

    let empty = bank.extend_copy(&[]).unwrap();
    assert_eq!(empty, BankSlice::EMPTY);
    assert!(bank.slice(empty).is_empty());

    let s1 = bank.extend_copy(&[10, 20, 30]).unwrap();
    let mark = bank.mark();
    assert_eq!(mark.len(), 3);

    let s2 = bank.extend_copy(&[40, 50, 60]).unwrap();
    assert_eq!(bank.slice(s1), &[10, 20, 30]);
    assert_eq!(bank.slice(s2), &[40, 50, 60]);
    assert_eq!(bank.as_slice(), &[10, 20, 30, 40, 50, 60]);

    // Ceiling reached (`max_items == 6`).
    assert_eq!(bank.push(70), Err(OverflowError));
    assert_eq!(OverflowError.to_string(), "TypedBank slot ceiling exceeded");

    // Rewind invalidates `s2` while keeping `s1` intact.
    bank.rewind(mark);
    assert_eq!(bank.len(), 3);
    assert_eq!(bank.try_slice(s1), Some(&[10, 20, 30][..]));
    assert_eq!(bank.try_slice(s2), None);

    // Panic inside `DualBank::with_scratch` must still rewind `scratch` to its entry watermark.
    #[cfg(feature = "std")]
    {
        let mut dual = DualBank::<u32>::new();
        let base_id = dual.scratch.push(111).unwrap();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            dual.with_scratch(|_session, scratch| {
                let _ = scratch.extend_copy(&[1, 2, 3, 4]).unwrap();
                panic!("simulated reduction abort");
            });
        }));
        assert!(caught.is_err());
        assert_eq!(dual.scratch.len(), 1);
        assert_eq!(*dual.scratch.get(base_id), 111);
    }
}
