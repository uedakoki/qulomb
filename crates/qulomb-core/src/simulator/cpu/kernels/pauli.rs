//! Basis traversal for CPU Pauli rotations, independent of amplitude arithmetic.

pub(super) fn rotation_pivot(mask: usize) -> usize {
    1usize << mask.trailing_zeros()
}

// With mask and pivot both zero, this visits each basis amplitude by itself.
// Otherwise pivot is one set bit of mask, selecting exactly one member of
// each XOR pair. The caller supplies a register large enough for the mask.
pub(super) fn for_each_rotation_pair(
    len: usize,
    mask: usize,
    pivot: usize,
    apply: &mut impl FnMut(usize, usize),
) {
    let mut source = 0;
    while source < len {
        if source & pivot == 0 {
            apply(source, source ^ mask);
        }
        source += 1;
    }
}

#[cfg(kani)]
#[kani::proof]
fn nonzero_pauli_mask_has_valid_rotation_pivot() {
    let mask: usize = kani::any();
    kani::assume(mask != 0);
    let pivot = rotation_pivot(mask);
    assert!(pivot.is_power_of_two());
    assert_eq!(mask & pivot, pivot);
    kani::cover!(mask == usize::MAX);
    kani::cover!(mask == 1usize << (usize::BITS - 1));
}
