// Compile the extracted controller, not a second Rust implementation of it.
// Only its plan, reservation and leaf effects are deterministic stand-ins.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Precision {
    F32,
    F64,
}
#[derive(Debug, PartialEq)]
enum CoreError {
    BackendExecutionFailed(String),
    Width,
    Input,
    Gate,
    Reserve(usize),
}
#[derive(Debug, PartialEq)]
struct StateVector(Precision, u8);
impl StateVector {
    fn precision(&self) -> Precision {
        self.0
    }
}
mod statevector {
    use super::CoreError;
    pub fn state_len(n: usize) -> Result<usize, CoreError> {
        1usize.checked_shl(n as u32).ok_or(CoreError::Width)
    }
}
struct Circuit {
    n: usize,
    original: &'static [u8],
}
impl Circuit {
    fn n_qubits(&self) -> usize {
        self.n
    }
}
enum PlanBackend {
    CpuSequential(&'static [u8]),
    CpuDirect,
    Other,
}
struct Estimate(bool);
impl Estimate {
    fn required_bytes(&self) -> usize {
        if self.0 { 3 } else { 2 }
    }
    fn estimated_peak_bytes(&self) -> usize {
        2
    }
    fn persistent_bytes(&self) -> usize {
        1
    }
    fn temporary_bytes(&self) -> usize {
        1
    }
    fn single_allocation_bytes(&self) -> usize {
        2
    }
}
#[derive(Clone, Copy)]
enum ValidatedInitialState<'a> {
    #[allow(dead_code)] // Used by the genuine getter negative.
    Zero,
    Requested(&'a i8),
}
impl ValidatedInitialState<'_> {
    fn materialize(&self, _len: usize, p: Precision) -> Result<StateVector, CoreError> {
        match *self {
            Self::Zero => Ok(StateVector(p, 0)),
            Self::Requested(&v) if v >= 0 => Ok(StateVector(p, v as u8)),
            Self::Requested(&-2) => Err(CoreError::Reserve(8)),
            Self::Requested(_) => Err(CoreError::Input),
        }
    }
}
struct Options {
    precision: Precision,
}
struct ExecutionPlan<'a> {
    circuit: &'a Circuit,
    initial_state: ValidatedInitialState<'a>,
    backend: PlanBackend,
    options: Options,
    estimate: Estimate,
}
include!(env!("CPU_RAW_INITIAL_STATE"));
impl<'a> ExecutionPlan<'a> {
    fn circuit(&self) -> &Circuit {
        self.circuit
    }
    fn backend(&self) -> &PlanBackend {
        &self.backend
    }
    fn resource_estimate(&self) -> &Estimate {
        &self.estimate
    }
    fn options(&self) -> &Options {
        &self.options
    }
}
mod cpu {
    pub mod execution {
        use super::super::*;
        include!(env!("CPU_RAW_CONTROLLER"));
        include!(env!("CPU_RAW_DISCARD"));
        type RunOptions<'a> = &'a ExecutionPlan<'a>;
        fn run_with_options_and_fusion(
            circuit: &Circuit,
            options: RunOptions<'_>,
            gate_fusion: bool,
        ) -> Result<StateVector, CoreError> {
            assert!(std::ptr::eq(circuit, options.circuit));
            assert_eq!(
                gate_fusion,
                matches!(options.backend, PlanBackend::CpuSequential(_))
            );
            execute_plan(options)
        }
        pub(crate) fn probe(plan: &ExecutionPlan<'_>) -> Result<StateVector, CoreError> {
            execute_plan(plan)
        }
    }
    mod kernels {
        use super::super::*;
        fn execute(
            circuit: &Circuit,
            state: &mut StateVector,
            operations: Option<&[u8]>,
        ) -> Result<(), CoreError> {
            for value in operations.unwrap_or(circuit.original) {
                if *value == 0 {
                    return Err(CoreError::Gate);
                }
                state.1 = (state.1 * 2) + value;
            }
            Ok(())
        }
        pub fn run_f32(
            c: &Circuit,
            s: &mut StateVector,
            ops: Option<&[u8]>,
        ) -> Result<(), CoreError> {
            assert_eq!(s.0, Precision::F32);
            execute(c, s, ops)
        }
        pub fn run_f64(
            c: &Circuit,
            s: &mut StateVector,
            ops: Option<&[u8]>,
        ) -> Result<(), CoreError> {
            assert_eq!(s.0, Precision::F64);
            execute(c, s, ops)
        }
    }
}
fn main() {
    use cpu::execution::probe as execute_plan;
    let circuit = Circuit {
        n: 1,
        original: &[3, 4],
    };
    let mut plan = ExecutionPlan {
        circuit: &circuit,
        initial_state: ValidatedInitialState::Requested(&2),
        backend: PlanBackend::CpuDirect,
        options: Options {
            precision: Precision::F32,
        },
        estimate: Estimate(false),
    };
    plan.backend = PlanBackend::CpuSequential(&[]);
    // The zero-start mutation passes the first call and fails only on reuse.
    for value in &[0, 5, 2] {
        plan.initial_state = ValidatedInitialState::Requested(value);
        assert_eq!(
            execute_plan(&plan),
            Ok(StateVector(Precision::F32, *value as u8)),
            "invocation input lost for {value}"
        );
    }
    plan.initial_state = ValidatedInitialState::Requested(&2);
    plan.backend = PlanBackend::CpuDirect;
    assert_eq!(
        execute_plan(&plan),
        Ok(StateVector(Precision::F32, 18)),
        "original payload lost"
    );
    for p in [Precision::F32, Precision::F64] {
        plan.options.precision = p;
        plan.backend = PlanBackend::CpuDirect;
        assert_eq!(execute_plan(&plan), Ok(StateVector(p, 18)));
        plan.backend = PlanBackend::CpuSequential(&[7]);
        assert_eq!(execute_plan(&plan), Ok(StateVector(p, 11)));
        plan.backend = PlanBackend::CpuSequential(&[7, 0, 9]);
        assert_eq!(execute_plan(&plan), Err(CoreError::Gate));
    }
    // A rejected materialization precedes the failing gate in both modes.
    for fusion in [false, true] {
        let bad = Circuit {
            n: 1,
            original: &[0],
        };
        let mut request = ExecutionPlan {
            circuit: &bad,
            initial_state: ValidatedInitialState::Requested(&-2),
            backend: if fusion {
                PlanBackend::CpuSequential(&[0])
            } else {
                PlanBackend::CpuDirect
            },
            options: Options {
                precision: Precision::F32,
            },
            estimate: Estimate(false),
        };
        let discard = cpu::execution::run_no_readback_with_options;
        assert_eq!(
            discard(&bad, &request, fusion),
            Err(CoreError::Reserve(8)),
            "discard lost first reserve error"
        );
        request.initial_state = ValidatedInitialState::Requested(&2);
        assert_eq!(discard(&bad, &request, fusion), Err(CoreError::Gate));
    }
    plan.backend = PlanBackend::Other;
    plan.initial_state = ValidatedInitialState::Requested(&-1);
    plan.estimate = Estimate(true);
    plan.circuit = &Circuit {
        n: usize::BITS as usize,
        original: &[],
    };
    assert!(matches!(
        execute_plan(&plan),
        Err(CoreError::BackendExecutionFailed(_))
    ));
    plan.estimate = Estimate(false);
    assert_eq!(execute_plan(&plan), Err(CoreError::Width));
    plan.circuit = &circuit;
    assert_eq!(execute_plan(&plan), Err(CoreError::Input));
    plan.initial_state = ValidatedInitialState::Requested(&2);
    assert!(matches!(
        execute_plan(&plan),
        Err(CoreError::BackendExecutionFailed(_))
    ));
    println!("actual CPU controller: four modes, original/lowered and first failure passed");
}
