// Check basis permutations against an independent index calculation.
use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    simulator::{cpu, InitialState, RunOptions},
    statevector::{Precision, StateVector, StateVectorParts},
};

#[derive(Clone, Copy)]
enum GateSpec {
    X(usize),
    Controlled(usize, usize),
    Swap(usize, usize),
    Toffoli(usize, usize, usize),
}

fn expected_destination(mut index: usize, n: usize, gates: &[GateSpec]) -> usize {
    // Calculate after each step using labeled bit positions, not masks
    // or a cloned implementation of the GPU's owner/peer logic.
    let mut bits = vec![false; n];
    for bit in &mut bits {
        *bit = index & 1 == 1;
        index /= 2;
    }
    for &gate in gates {
        match gate {
            GateSpec::X(target) => bits[target] = !bits[target],
            GateSpec::Controlled(c, t) if bits[c] => bits[t] = !bits[t],
            GateSpec::Swap(a, b) => bits.swap(a, b),
            GateSpec::Toffoli(a, b, t) if bits[a] && bits[b] => bits[t] = !bits[t],
            _ => (),
        }
    }
    bits.into_iter()
        .rev()
        .fold(0, |acc, b| 2 * acc + usize::from(b))
}

fn witness(
    mut run: impl FnMut(&Circuit, RunOptions<'_>, bool) -> Result<StateVector, CoreError>,
) -> Result<(), CoreError> {
    for width in [5, 8] {
        let top = width - 1;
        let middle = width - 2;
        let len = 1 << width;
        for order in [false, true] {
            let (a, b) = if order { (top, 0) } else { (0, top) };
            let cs = [
                GateSpec::X(middle),
                GateSpec::Controlled(a, b),
                GateSpec::Swap(b, middle),
                GateSpec::Toffoli(middle, a, b),
                GateSpec::X(a),
            ];
            let re = [0.5, -0.5, 0.0, 0.0];
            let im = [0.0, 0.0, 0.5, -0.5];
            // Each relative phase occupies a distinct non-contiguous support member.
            // Three variants cycle the markers through every control configuration.
            for toggle in [0, 1 << middle, 1] {
                let support = [0, 3, 1 << top, (1 << top) + 3].map(|x| x ^ toggle);
                let mut initial_re = vec![0.0; len];
                let mut initial_im = vec![0.0; len];
                for (i, j) in support.into_iter().enumerate() {
                    initial_re[j] = re[i];
                    initial_im[j] = im[i];
                }
                for prefix in 2..=cs.len() {
                    let gates = &cs[..prefix];
                    let mut builder = CircuitBuilder::new(width)?;
                    for &gate in gates {
                        match gate {
                            GateSpec::X(t) => builder.x(t)?,
                            GateSpec::Controlled(c, t) => builder.cnot(c, t)?,
                            GateSpec::Swap(a, b) => builder.swap(a, b)?,
                            GateSpec::Toffoli(a, b, t) => builder.toffoli(a, b, t)?,
                        };
                    }
                    let circuit = builder.build()?;
                    let destination = support.map(|x| expected_destination(x, width, gates));
                    for fused in [false, true] {
                        let got = run(
                            &circuit,
                            RunOptions {
                                initial_state: InitialState::F32StateVector {
                                    re: &initial_re,
                                    im: &initial_im,
                                },
                                precision: Precision::F32,
                            },
                            fused,
                        )?;
                        let StateVectorParts::F32 {
                            re: actual_re,
                            im: actual_im,
                        } = got.parts()
                        else {
                            panic!("expected f32 state");
                        };
                        for i in 0..len {
                            let expected = destination
                                .iter()
                                .position(|&j| j == i)
                                .map_or((0.0, 0.0), |k| (re[k], im[k]));
                            assert_eq!(
                                (actual_re[i], actual_im[i]),
                                expected,
                                "width={width} reverse={order} prefix={prefix} toggle={toggle} fused={fused} index={i}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cpu_permutation_fixture_reference() -> Result<(), CoreError> {
    witness(|c, options, fused| {
        if fused {
            cpu::run_with_options(c, options)
        } else {
            cpu::run_unfused_with_options(c, options)
        }
    })
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires native Metal device"]
fn metal_moves_complex_support_on_native_permutations() -> Result<(), CoreError> {
    use qulomb_core::simulator::metal;
    witness(|c, options, fused| {
        if fused {
            metal::run_with_options(c, options)
        } else {
            metal::run_unfused_with_options(c, options)
        }
    })
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires native CUDA device"]
fn cuda_moves_complex_support_on_native_permutations() -> Result<(), CoreError> {
    witness(qulomb_core::simulator::run_cuda_f32)
}
