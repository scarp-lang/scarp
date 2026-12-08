use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{
        linear::{matrix_diagonal, matrix_diagonal_embed},
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 100_000,
    max_vector_bytes: 1_000_000,
};

fn bits(tensor: &NumericTensor) -> Vec<u64> {
    tensor
        .cells()
        .iter()
        .map(|cell| cell.get().to_bits())
        .collect()
}

fn bounded(rows: usize, columns: usize, offset: i64) -> impl Iterator<Item = usize> {
    (0..rows).flat_map(move |r| {
        (0..columns).filter_map(move |c| {
            ((c as i128) - (r as i128) == i128::from(offset)).then_some(r * columns + c)
        })
    })
}

#[test]
fn rectangular_selection_and_embedding_match_an_independent_coordinate_oracle() {
    let offsets = (-(10_i64)..=10).chain([i64::MIN, i64::MAX]);
    for rows in 0..=8 {
        for columns in 0..=8 {
            let input: Vec<_> = (0..rows * columns)
                .map(|index| match index % 4 {
                    0 => -0.0,
                    1 => f64::MAX,
                    2 => f64::from_bits(1),
                    _ => -((index + 1) as f64),
                })
                .collect();
            let matrix = NumericTensor::new(&input, &[rows, columns]).unwrap();
            for offset in offsets.clone() {
                let indices: Vec<usize> = bounded(rows, columns, offset).collect();
                let actual = matrix_diagonal(&matrix, offset, LIMITS).unwrap();
                let expected: Vec<_> = indices
                    .iter()
                    .map(|&index| input[index].to_bits())
                    .collect();
                assert_eq!(actual.shape(), &[expected.len()]);
                assert_eq!(bits(&actual), expected, "{rows}x{columns}, offset {offset}");
                let embedded =
                    matrix_diagonal_embed(&actual, rows, columns, offset, LIMITS).unwrap();
                let mut sparse = vec![0; rows * columns];
                for (&index, value) in indices.iter().zip(expected) {
                    sparse[index] = value;
                }
                assert_eq!(embedded.shape(), &[rows, columns]);
                assert_eq!(bits(&embedded), sparse, "{rows}x{columns}, offset {offset}");
            }
        }
    }
}

#[test]
fn selecting_and_embedding_are_adjoint_as_linear_maps() {
    for rows in 1..=7 {
        for columns in 1..=7 {
            let cells: Vec<_> = (0..rows * columns)
                .map(|i| ((i * 13 % 59) as f64) - 26.0)
                .collect();
            let x = NumericTensor::new(&cells, &[rows, columns]).unwrap();
            for offset in -8..=8 {
                let count = bounded(rows, columns, offset).count();
                let seed: Vec<_> = (0..count).map(|i| (i * 9 % 17) as f64 - 8.0).collect();
                let g = NumericTensor::new(&seed, &[count]).unwrap();
                let dx = matrix_diagonal(&x, offset, LIMITS).unwrap();
                let eg = matrix_diagonal_embed(&g, rows, columns, offset, LIMITS).unwrap();
                let dot = |t: &NumericTensor, other: &[f64]| {
                    t.cells()
                        .iter()
                        .zip(other)
                        .map(|(cell, b)| cell.get() * b)
                        .sum::<f64>()
                };
                assert_eq!(dot(&dx, &seed), dot(&eg, &cells));
            }
        }
    }
}

#[test]
fn highly_rectangular_empty_shapes_and_host_limits_stay_bounded() {
    let max = scarp::value::MAX_VECTOR_LENGTH;
    let empty = NumericTensor::new(&[], &[0]).unwrap();
    for (rows, columns) in [(0, max), (max, 0)] {
        for offset in [i64::MIN, 0, i64::MAX] {
            let m = matrix_diagonal_embed(&empty, rows, columns, offset, LIMITS).unwrap();
            assert_eq!(m.shape(), &[rows, columns]);
            assert_eq!(matrix_diagonal(&m, offset, LIMITS).unwrap(), empty);
        }
    }
    let bad_rank = matrix_diagonal(&empty, 0, LIMITS).unwrap_err();
    assert_eq!(bad_rank.kind, DiagnosticKind::VectorLength);
    let bad_vector = matrix_diagonal_embed(&empty, 3, 3, 0, LIMITS).unwrap_err();
    assert_eq!(bad_vector.kind, DiagnosticKind::VectorLength);
    assert!(matrix_diagonal_embed(&empty, max, max, i64::MAX, LIMITS).is_err());
}

#[test]
fn diagonal_checks_exact_work_and_output_byte_boundaries() {
    let matrix = NumericTensor::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let vector = NumericTensor::new(&[7.0, 8.0], &[2]).unwrap();
    let exact = |steps, bytes| TensorLimits {
        max_steps: steps,
        max_vector_bytes: bytes,
    };

    let out = matrix_diagonal(&matrix, 1, exact(2, 16)).unwrap();
    assert_eq!(bits(&out), [2.0_f64.to_bits(), 6.0_f64.to_bits()]);
    assert!(matrix_diagonal(&matrix, 1, exact(1, 16)).is_err());
    assert!(matrix_diagonal(&matrix, 1, exact(2, 15)).is_err());
    let empty = matrix_diagonal(&matrix, i64::MAX, exact(0, 0)).unwrap();
    assert_eq!(empty.shape(), &[0]);

    let out = matrix_diagonal_embed(&vector, 2, 3, 1, exact(8, 48)).unwrap();
    assert_eq!(
        bits(&out),
        [0, 7.0_f64.to_bits(), 0, 0, 0, 8.0_f64.to_bits()]
    );
    assert!(matrix_diagonal_embed(&vector, 2, 3, 1, exact(7, 48)).is_err());
    assert!(matrix_diagonal_embed(&vector, 2, 3, 1, exact(8, 47)).is_err());
    let out = matrix_diagonal_embed(&empty, 2, 3, i64::MAX, exact(6, 48)).unwrap();
    assert_eq!(bits(&out), [0; 6]);
}
