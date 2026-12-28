use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    simulator::cpu::ShotCounts,
    statevector::Precision,
};

pub fn check_partial_batch(
    run: impl Fn(&Circuit, usize, Precision, Option<u64>) -> Result<ShotCounts, CoreError>,
) -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new_with_clbits(3, 66)?;
    builder.h(0)?;
    builder.cnot(0, 2)?;
    builder.measure(vec![0], vec![64])?;
    // An imaginary permutation forces an out-of-place write after collapse.
    let mut imaginary = [0.0; 64];
    for column in 0..8 {
        imaginary[(column ^ 1) * 8 + column] = 1.0;
    }
    builder.unitary_matrix(&[0, 2, 1], &[0.0; 64], &imaginary)?;
    builder.h(1)?;
    builder.measure(vec![0, 2, 1], vec![0, 65, 32])?;
    let circuit = builder.build()?;
    let counts = run(&circuit, 4103, Precision::F32, Some(0x0123_4567_89ab_cdef))?;
    // The two equiprobable draws are the high bits of the integer measurement
    // hashes at ordinals 0 and 1. Replaying shots 0..7 in the tail changes all counts.
    assert_eq!(
        counts,
        vec![
            (vec![0, 3], 995),
            (vec![1 << 32, 3], 1007),
            (vec![1, 0], 1037),
            (vec![(1 << 32) + 1, 0], 1064),
        ]
    );
    Ok(())
}
