#![allow(clippy::expect_used, clippy::unwrap_used)]

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::Pauli,
    simulator::{self, InitialState, Pauli as SimulatorPauli, PreparedState, RunOptions},
    statevector::{Precision, StateVector, StateVectorParts},
};

/// Backend entry points exercised by the shared Rust conformance cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    #[cfg(feature = "metal")]
    Metal,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "vulkan")]
    Vulkan,
}

impl Backend {
    pub fn run(self, circuit: &Circuit, options: RunOptions<'_>) -> Result<StateVector, CoreError> {
        match self {
            Self::Cpu => simulator::cpu::run_with_options(circuit, options),
            #[cfg(feature = "metal")]
            Self::Metal => simulator::metal::run_with_options(circuit, options),
            #[cfg(feature = "cuda")]
            Self::Cuda => simulator::run_cuda(circuit, options, true),
            #[cfg(feature = "vulkan")]
            Self::Vulkan => simulator::run_vulkan(circuit, options, true),
        }
    }

    pub fn run_no_readback(
        self,
        circuit: &Circuit,
        options: RunOptions<'_>,
    ) -> Result<(), CoreError> {
        match self {
            Self::Cpu => simulator::cpu::run_no_readback_with_options(circuit, options, true),
            #[cfg(feature = "metal")]
            Self::Metal => simulator::metal::run_no_readback_with_options(circuit, options, true),
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => self.prepare(circuit, options)?.run_no_readback(),
        }
    }

    pub fn prepare(
        self,
        circuit: &Circuit,
        options: RunOptions<'_>,
    ) -> Result<PreparedState, CoreError> {
        match self {
            Self::Cpu => simulator::cpu::prepare_state(circuit, options, true),
            #[cfg(feature = "metal")]
            Self::Metal => simulator::metal::prepare_state(circuit, options, true),
            #[cfg(feature = "cuda")]
            Self::Cuda => simulator::prepare_cuda(circuit, options, true),
            #[cfg(feature = "vulkan")]
            Self::Vulkan => simulator::prepare_vulkan(circuit, options, true),
        }
    }

    fn statevector_probabilities(
        self,
        circuit: &Circuit,
        precision: Precision,
    ) -> Result<Vec<f64>, CoreError> {
        #[cfg(feature = "metal")]
        if matches!(self, Self::Metal) {
            let result = simulator::metal::probabilities_with_metrics(
                circuit,
                RunOptions {
                    precision,
                    initial_state: InitialState::Zero,
                },
            )?;
            return Ok(result.probabilities.into_iter().map(f64::from).collect());
        }

        let state = self.run(
            circuit,
            RunOptions {
                precision,
                initial_state: InitialState::Zero,
            },
        )?;
        Ok(probabilities(&state))
    }

    fn sampled_counts(
        self,
        circuit: &Circuit,
        shots: usize,
        seed: u32,
    ) -> Result<Vec<u32>, CoreError> {
        match self {
            Self::Cpu => {
                Ok(simulator::cpu::sample_counts_with_metrics(circuit, shots, seed)?.counts)
            }
            #[cfg(feature = "metal")]
            Self::Metal => {
                Ok(simulator::metal::sample_counts_with_metrics(circuit, shots, seed)?.counts)
            }
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => unreachable!("sampling is tested separately on these devices"),
        }
    }

    fn measured_counts(
        self,
        circuit: &Circuit,
        shots: usize,
        precision: Precision,
    ) -> Result<Vec<(Vec<u64>, usize)>, CoreError> {
        match self {
            Self::Cpu => simulator::cpu::run_shots(circuit, shots, precision, Some(0x409)),
            #[cfg(feature = "metal")]
            Self::Metal => simulator::metal::run_shots(circuit, shots, precision, Some(0x409)),
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => unreachable!("sampling is tested separately on these devices"),
        }
    }

    fn z_expectations(
        self,
        circuit: &Circuit,
        terms: &[Vec<usize>],
        options: RunOptions<'_>,
    ) -> Result<Vec<f64>, CoreError> {
        match self {
            Self::Cpu => {
                simulator::cpu::multi_term_z_expectations_with_options(circuit, terms, options)
            }
            #[cfg(feature = "metal")]
            Self::Metal => Ok(simulator::metal::multi_term_z_expectations_with_metrics(
                circuit, terms,
            )?
            .expectations),
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Ok(self
                .prepare(circuit, options)?
                .multi_term_z_expectations(terms)?
                .values),
        }
    }

    fn pauli_expectations(
        self,
        circuit: &Circuit,
        terms: &[Vec<(Pauli, usize)>],
        options: RunOptions<'_>,
    ) -> Result<Vec<f64>, CoreError> {
        match self {
            Self::Cpu => {
                simulator::cpu::general_pauli_expectations_with_options(circuit, terms, options)
            }
            #[cfg(feature = "metal")]
            Self::Metal => Ok(simulator::metal::general_pauli_expectations_with_metrics(
                circuit, terms,
            )?
            .expectations),
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => Ok(self
                .prepare(circuit, options)?
                .general_pauli_expectations(terms)?
                .values),
        }
    }
}

pub fn run_case(backend: Backend, precision: Precision) {
    gate_semantics_and_ordering(backend, precision);
    initial_state_and_result(backend, precision);
    destructive_interference(backend, precision);
    probabilities_and_norm(backend, precision);
    sampling_and_measurement(backend, precision);
    reductions_and_prepared_state(backend, precision);
    no_readback_and_error_precedence(backend, precision);
}

fn destructive_interference(backend: Backend, precision: Precision) {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.h(0).unwrap();
    let re = [3.0 / 50.0_f64.sqrt(); 2];
    let im = [4.0 / 50.0_f64.sqrt(); 2];
    let narrow_re = re.map(|value| value as f32);
    let narrow_im = im.map(|value| value as f32);
    let input = match precision {
        Precision::F32 => InitialState::F32StateVector {
            re: &narrow_re,
            im: &narrow_im,
        },
        Precision::F64 => InitialState::F64StateVector { re: &re, im: &im },
    };
    let state = backend
        .run(&builder.build().unwrap(), options(precision, input))
        .unwrap();
    assert_amplitudes(&state, &[0.6, 0.0], &[0.8, 0.0], tolerance(precision));
    let residual = probabilities(&state)[1];
    #[cfg(feature = "vulkan")]
    if backend == Backend::Vulkan {
        // SPIR-V may contract one product with the subtraction.
        let epsilon = match precision {
            Precision::F32 => f64::from(f32::EPSILON),
            Precision::F64 => f64::EPSILON,
        };
        assert!(residual <= epsilon * epsilon, "{precision:?}: {residual}");
        return;
    }
    assert_eq!(residual, 0.0, "{backend:?} {precision:?}");
}

fn empty_circuit(n_qubits: usize) -> Circuit {
    CircuitBuilder::new(n_qubits)
        .expect("test circuit width must be valid")
        .build()
        .expect("test circuit must be valid")
}

fn options(precision: Precision, initial_state: InitialState<'_>) -> RunOptions<'_> {
    RunOptions {
        precision,
        initial_state,
    }
}

fn gate_semantics_and_ordering(backend: Backend, precision: Precision) {
    let base = empty_circuit(2);
    let mut immutable_builder = CircuitBuilder::new(base.n_qubits()).unwrap();
    immutable_builder.h(0).unwrap();
    immutable_builder.cnot(0, 1).unwrap();
    let updated = immutable_builder.build().unwrap();
    assert_eq!(base.gates().len(), 0);
    assert_eq!(updated.gates().len(), 2);

    let mut x0 = CircuitBuilder::new(2).unwrap();
    x0.x(0).unwrap();
    assert_basis_state(
        &backend.run(&x0.build().unwrap(), options(precision, InitialState::Zero)),
        1,
    );

    let mut x1 = CircuitBuilder::new(2).unwrap();
    x1.x(1).unwrap();
    assert_basis_state(
        &backend.run(&x1.build().unwrap(), options(precision, InitialState::Zero)),
        2,
    );

    let mut asymmetric = CircuitBuilder::new(2).unwrap();
    asymmetric.x(1).unwrap();
    asymmetric.cnot(1, 0).unwrap();
    assert_basis_state(
        &backend.run(
            &asymmetric.build().unwrap(),
            options(precision, InitialState::Zero),
        ),
        3,
    );

    let mut swap = CircuitBuilder::new(2).unwrap();
    swap.x(0).unwrap();
    swap.swap(0, 1).unwrap();
    assert_basis_state(
        &backend.run(
            &swap.build().unwrap(),
            options(precision, InitialState::Zero),
        ),
        2,
    );

    let mut toffoli = CircuitBuilder::new(3).unwrap();
    toffoli.x(0).unwrap();
    toffoli.x(1).unwrap();
    toffoli.toffoli(1, 0, 2).unwrap();
    assert_basis_state(
        &backend.run(
            &toffoli.build().unwrap(),
            options(precision, InitialState::Zero),
        ),
        7,
    );

    let mut hadamard = CircuitBuilder::new(1).unwrap();
    hadamard.h(0).unwrap();
    let state = backend
        .run(
            &hadamard.build().unwrap(),
            options(precision, InitialState::Zero),
        )
        .unwrap();
    assert_amplitudes(
        &state,
        &[std::f64::consts::FRAC_1_SQRT_2; 2],
        &[0.0, 0.0],
        tolerance(precision),
    );

    let mut rz = CircuitBuilder::new(1).unwrap();
    rz.x(0).unwrap();
    rz.rz(0, std::f64::consts::FRAC_PI_2).unwrap();
    let state = backend
        .run(&rz.build().unwrap(), options(precision, InitialState::Zero))
        .unwrap();
    assert_amplitudes(
        &state,
        &[0.0, std::f64::consts::FRAC_1_SQRT_2],
        &[0.0, std::f64::consts::FRAC_1_SQRT_2],
        tolerance(precision),
    );

    let one_qubit_x_re = [0.0_f32, 1.0, 1.0, 0.0];
    let one_qubit_x_im = [0.0_f32; 4];
    let mut unitary = CircuitBuilder::new(2).unwrap();
    unitary
        .unitary_matrix(&[1], &one_qubit_x_re, &one_qubit_x_im)
        .unwrap();
    assert_basis_state(
        &backend.run(
            &unitary.build().unwrap(),
            options(precision, InitialState::Zero),
        ),
        2,
    );

    let swap_re = [
        1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let swap_im = [0.0_f32; 16];
    let mut two_qubit_unitary = CircuitBuilder::new(2).unwrap();
    two_qubit_unitary.x(0).unwrap();
    two_qubit_unitary
        .unitary_matrix(&[1, 0], &swap_re, &swap_im)
        .unwrap();
    assert_basis_state(
        &backend.run(
            &two_qubit_unitary.build().unwrap(),
            options(precision, InitialState::Zero),
        ),
        2,
    );

    let mut bell = CircuitBuilder::new(2).unwrap();
    bell.h(0).unwrap();
    bell.cnot(0, 1).unwrap();
    let bell = backend
        .run(
            &bell.build().unwrap(),
            options(precision, InitialState::Zero),
        )
        .unwrap();
    let bell_amplitude = 1.0 / 2.0_f64.sqrt();
    assert_amplitudes(
        &bell,
        &[bell_amplitude, 0.0, 0.0, bell_amplitude],
        &[0.0; 4],
        tolerance(precision),
    );
}

fn initial_state_and_result(backend: Backend, precision: Precision) {
    let circuit = empty_circuit(2);
    assert_basis_state(
        &backend.run(&circuit, options(precision, InitialState::Zero)),
        0,
    );
    assert_basis_state(
        &backend.run(&circuit, options(precision, InitialState::Basis(2))),
        2,
    );

    match precision {
        Precision::F32 => {
            let re = [0.0_f32, 1.0, 0.0, 0.0];
            let im = [0.0_f32; 4];
            let state = backend
                .run(
                    &circuit,
                    options(precision, InitialState::F32StateVector { re: &re, im: &im }),
                )
                .unwrap();
            assert_basis_state_result(&state, 1);

            let mut h = CircuitBuilder::new(1).unwrap();
            h.h(0).unwrap();
            let state = backend
                .run(
                    &h.build().unwrap(),
                    options(
                        precision,
                        InitialState::F32StateVector {
                            re: &[0.0, 1.0],
                            im: &[0.0, 0.0],
                        },
                    ),
                )
                .unwrap();
            let amplitude = std::f64::consts::FRAC_1_SQRT_2;
            assert_amplitudes(&state, &[amplitude, -amplitude], &[0.0, 0.0], 1e-5);
        }
        Precision::F64 => {
            let re = [0.0_f64, 1.0, 0.0, 0.0];
            let im = [0.0_f64; 4];
            let state = backend
                .run(
                    &circuit,
                    options(precision, InitialState::F64StateVector { re: &re, im: &im }),
                )
                .unwrap();
            assert_eq!(state.precision(), Precision::F64);
            assert_basis_state_result(&state, 1);
        }
    }

    assert_eq!(
        backend
            .run(&circuit, options(precision, InitialState::Basis(4)))
            .unwrap_err(),
        CoreError::BasisIndexOutOfRange {
            index: 4,
            state_len: 4,
        }
    );
}

fn probabilities_and_norm(backend: Backend, precision: Precision) {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.h(0).unwrap();
    let circuit = builder.build().unwrap();
    let state = backend
        .run(&circuit, options(precision, InitialState::Zero))
        .unwrap();
    let expected = [0.5, 0.5];
    assert_close(&probabilities(&state), &expected, tolerance(precision));
    assert_close(
        &backend
            .statevector_probabilities(&circuit, precision)
            .unwrap(),
        &expected,
        1e-5,
    );
    assert!((probabilities(&state).iter().sum::<f64>() - 1.0).abs() <= tolerance(precision));
}

fn sampling_and_measurement(backend: Backend, precision: Precision) {
    let mut measured = CircuitBuilder::new_with_clbits(1, 1).unwrap();
    measured.measure(vec![0], vec![0]).unwrap();
    let error = backend
        .run(
            &measured.build().unwrap(),
            options(precision, InitialState::Zero),
        )
        .unwrap_err();
    let expected = match backend {
        #[cfg(feature = "cuda")]
        Backend::Cuda if precision == Precision::F32 => {
            CoreError::UnsupportedCapability("cuda gate is outside the f32 core parity contract")
        }
        _ => CoreError::UnsupportedCapability("measurement requires run_shots"),
    };
    assert_eq!(error, expected);

    match backend {
        Backend::Cpu => {}
        #[cfg(feature = "metal")]
        Backend::Metal => {}
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        _ => return,
    }

    let mut h = CircuitBuilder::new(1).unwrap();
    h.h(0).unwrap();
    let h = h.build().unwrap();
    let first = backend.sampled_counts(&h, 128, 0x409);
    let repeated = backend.sampled_counts(&h, 128, 0x409);
    let first = first.unwrap();
    assert_eq!(first, repeated.unwrap());
    assert_eq!(
        first.iter().map(|count| u64::from(*count)).sum::<u64>(),
        128
    );
    assert_eq!(first.len(), 2);

    let mut measured = CircuitBuilder::new_with_clbits(2, 2).unwrap();
    measured.x(1).unwrap();
    measured.measure(vec![1, 0], vec![1, 0]).unwrap();
    let counts = backend
        .measured_counts(&measured.build().unwrap(), 32, precision)
        .unwrap();
    assert_eq!(counts, vec![(vec![2], 32)]);
}

fn reductions_and_prepared_state(backend: Backend, precision: Precision) {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.x(0).unwrap();
    let circuit = builder.build().unwrap();
    let terms = vec![vec![0], vec![1], vec![0, 1], vec![0]];
    let values = backend
        .z_expectations(&circuit, &terms, options(precision, InitialState::Zero))
        .unwrap();
    assert_close(&values, &[-1.0, 1.0, -1.0, -1.0], tolerance(precision));

    let pauli_terms = vec![vec![(SimulatorPauli::Z, 0)], vec![(SimulatorPauli::Z, 1)]];
    let pauli = backend
        .pauli_expectations(
            &circuit,
            &pauli_terms,
            options(precision, InitialState::Zero),
        )
        .unwrap();
    assert_close(&pauli, &[-1.0, 1.0], tolerance(precision));

    let mut prepared = backend
        .prepare(&circuit, options(precision, InitialState::Zero))
        .unwrap();
    let prepared_values = prepared.multi_term_z_expectations(&terms).unwrap();
    assert_close(&prepared_values.values, &values, tolerance(precision));
    prepared.run_no_readback().unwrap();
    prepared.dispose().unwrap();
    assert_eq!(
        prepared.run_no_readback(),
        Err(CoreError::InvalidInput(
            "prepared state is already disposed"
        ))
    );
}

fn no_readback_and_error_precedence(backend: Backend, precision: Precision) {
    let circuit = empty_circuit(1);
    backend
        .run_no_readback(&circuit, options(precision, InitialState::Zero))
        .unwrap();

    let shape = backend.run(
        &circuit,
        options(
            precision,
            InitialState::F32StateVector {
                re: &[1.0],
                im: &[0.0, 0.0],
            },
        ),
    );
    assert_eq!(
        shape,
        Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)",
        ))
    );

    #[cfg(feature = "metal")]
    if backend == Backend::Metal {
        let unsupported = backend.run(&circuit, options(Precision::F64, InitialState::Zero));
        assert_eq!(
            unsupported.unwrap_err(),
            CoreError::UnsupportedCapability(
                "unsupported precision for device: metal does not support f64",
            )
        );
    }

    let overflow = empty_circuit(usize::BITS as usize - 1);
    assert_eq!(
        backend.run(&overflow, options(precision, InitialState::Zero)),
        Err(CoreError::ResourceSizeOverflow {
            operation: "state_len * scalar_bytes",
        })
    );
}

fn tolerance(precision: Precision) -> f64 {
    match precision {
        Precision::F32 => 1e-5,
        Precision::F64 => 1e-12,
    }
}

fn assert_basis_state(result: &Result<StateVector, CoreError>, index: usize) {
    let state = result
        .as_ref()
        .expect("backend basis-state case must succeed");
    assert_basis_state_result(state, index);
}

fn assert_basis_state_result(state: &StateVector, index: usize) {
    match state.parts() {
        StateVectorParts::F32 { re, im } => {
            assert_eq!(re[index], 1.0);
            assert!(re
                .iter()
                .enumerate()
                .all(|(candidate, value)| candidate == index || value.abs() <= 1e-5));
            assert!(im.iter().all(|value| value.abs() <= 1e-5));
        }
        StateVectorParts::F64 { re, im } => {
            assert_eq!(re[index], 1.0);
            assert!(re
                .iter()
                .enumerate()
                .all(|(candidate, value)| candidate == index || value.abs() <= 1e-12));
            assert!(im.iter().all(|value| value.abs() <= 1e-12));
        }
    }
}

fn assert_amplitudes(
    state: &StateVector,
    expected_re: &[f64],
    expected_im: &[f64],
    tolerance: f64,
) {
    assert_eq!(expected_re.len(), state.len());
    assert_eq!(expected_im.len(), state.len());
    match state.parts() {
        StateVectorParts::F32 { re, im } => {
            assert_close(
                &re.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
                expected_re,
                tolerance,
            );
            assert_close(
                &im.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
                expected_im,
                tolerance,
            );
        }
        StateVectorParts::F64 { re, im } => {
            assert_close(re, expected_re, tolerance);
            assert_close(im, expected_im, tolerance);
        }
    }
}

fn probabilities(state: &StateVector) -> Vec<f64> {
    match state.parts() {
        StateVectorParts::F32 { re, im } => re
            .iter()
            .zip(im)
            .map(|(re, im)| f64::from(*re) * f64::from(*re) + f64::from(*im) * f64::from(*im))
            .collect(),
        StateVectorParts::F64 { re, im } => re
            .iter()
            .zip(im)
            .map(|(re, im)| re * re + im * im)
            .collect(),
    }
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected}"
        );
    }
}
