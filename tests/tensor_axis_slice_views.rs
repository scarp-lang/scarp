use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{slice_axis, TensorLimits},
    value::NumericTensor,
};

fn limits(work: u64, bytes: usize) -> TensorLimits {
    TensorLimits {
        max_steps: work,
        max_vector_bytes: bytes,
    }
}

#[test]
fn slice_reuses_visible_storage_at_nonzero_offset_and_preserves_bits() {
    let tiny = f64::from_bits(1);
    let backing = NumericTensor::new(
        &[
            90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0, 0.0, 1.0, -0.0, tiny, -tiny, 5.0, 6.0,
            7.0,
        ],
        &[2, 1, 4, 2],
    )
    .unwrap();
    let view = backing.slice_first(1).unwrap();
    let sliced = slice_axis(&view, 1, 1, 3, limits(24, 0)).unwrap();
    assert_eq!(sliced.shape(), &[1, 2, 2]);
    assert_eq!(sliced.cells().as_ptr(), view.cells()[2..].as_ptr());
    let bits = sliced
        .cells()
        .iter()
        .map(|v| v.get().to_bits())
        .collect::<Vec<_>>();
    assert_eq!(
        bits,
        [
            (-0.0_f64).to_bits(),
            1,
            (-tiny).to_bits(),
            5.0_f64.to_bits()
        ]
    );
    assert_eq!(
        slice_axis(&view, 1, 1, 3, limits(23, 0)).unwrap_err().kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn full_extent_is_shared_but_noncontiguous_slice_still_requires_cells() {
    let input = NumericTensor::new(&[1.0, 2.0, 3.0, -0.0, 5.0, 6.0], &[2, 3]).unwrap();
    let full = slice_axis(&input, 1, 0, 3, limits(30, 0)).unwrap();
    assert_eq!(full.cells().as_ptr(), input.cells().as_ptr());
    assert_eq!(
        slice_axis(&input, 1, 1, 2, limits(10, 15))
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
    let strided = slice_axis(&input, 1, 1, 2, limits(10, 16)).unwrap();
    assert_eq!(strided.shape(), &[2, 1]);
    assert_eq!(
        strided.cells().iter().map(|x| x.get()).collect::<Vec<_>>(),
        [2.0, 5.0]
    );
}

#[test]
fn empty_slice_remains_empty_and_bad_bounds_precede_resource_checks() {
    let input = NumericTensor::new(&[1.0, 2.0, 3.0], &[1, 3]).unwrap();
    let empty = slice_axis(&input, 1, 3, 3, limits(0, 0)).unwrap();
    assert_eq!(empty.shape(), &[1, 0]);
    assert!(empty.is_empty());
    assert_ne!(empty.cells().as_ptr(), input.cells().as_ptr());
    assert_eq!(
        slice_axis(&input, 1, 3, 4, limits(0, 0)).unwrap_err().kind,
        Kind::VectorLength
    );
}
