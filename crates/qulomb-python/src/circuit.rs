use numpy::{Element, PyReadonlyArray1};
use pyo3::prelude::*;
use qulomb_core::{
    circuit::{Circuit as CoreCircuit, CircuitBuilder as CoreCircuitBuilder},
    error::CoreError,
    gate::{Gate, Pauli},
    parametric::{ParametricCircuit, ParametricCircuitBuilder},
};

use crate::error::to_py_err;

/// Immutable execution snapshot produced from the mutable Python builder.
#[pyclass(frozen)]
pub(crate) struct NativeCircuit {
    pub(crate) inner: CoreCircuit,
}

type GateRecord = (
    &'static str,
    Vec<usize>,
    Vec<usize>,
    Vec<f64>,
    Vec<usize>,
    Vec<(f64, f64)>,
);

#[pymethods]
impl NativeCircuit {
    fn gate_records(&self) -> Vec<GateRecord> {
        self.inner.gates().iter().map(gate_record).collect()
    }
}

fn pauli_ids(paulis: &[Pauli]) -> Vec<usize> {
    paulis
        .iter()
        .map(|p| match p {
            Pauli::X => 1,
            Pauli::Y => 2,
            Pauli::Z => 3,
        })
        .collect()
}

fn gate_record(gate: &Gate) -> GateRecord {
    let controlled =
        |name, target, controls| (name, vec![target], controls, vec![], vec![], vec![]);
    let single = |name, target, params| (name, vec![target], vec![], params, vec![], vec![]);
    match gate {
        Gate::X { target } => single("X", *target, vec![]),
        Gate::Y { target } => single("Y", *target, vec![]),
        Gate::Z { target } => single("Z", *target, vec![]),
        Gate::H { target } => single("H", *target, vec![]),
        Gate::S { target } => single("S", *target, vec![]),
        Gate::Sdag { target } => single("Sdag", *target, vec![]),
        Gate::T { target } => single("T", *target, vec![]),
        Gate::Tdag { target } => single("Tdag", *target, vec![]),
        Gate::SqrtX { target } => single("SqrtX", *target, vec![]),
        Gate::SqrtY { target } => single("SqrtY", *target, vec![]),
        Gate::SqrtXdag { target } => single("SqrtXdag", *target, vec![]),
        Gate::SqrtYdag { target } => single("SqrtYdag", *target, vec![]),
        Gate::Rx { target, angle } => single("RX", *target, vec![*angle]),
        Gate::Ry { target, angle } => single("RY", *target, vec![*angle]),
        Gate::Rz { target, angle } => single("RZ", *target, vec![*angle]),
        Gate::U1 { target, lambda } => single("U1", *target, vec![*lambda]),
        Gate::U2 {
            target,
            phi,
            lambda,
        } => single("U2", *target, vec![*phi, *lambda]),
        Gate::U3 {
            target,
            theta,
            phi,
            lambda,
        } => single("U3", *target, vec![*theta, *phi, *lambda]),
        Gate::GlobalPhase { phi } => ("GlobalPhase", vec![], vec![], vec![*phi], vec![], vec![]),
        Gate::Cnot { control, target } => controlled("CNOT", *target, vec![*control]),
        Gate::Cz { control, target } => controlled("CZ", *target, vec![*control]),
        Gate::Toffoli {
            control1,
            control2,
            target,
        } => controlled("TOFFOLI", *target, vec![*control1, *control2]),
        Gate::Swap { target1, target2 } => (
            "SWAP",
            vec![*target1, *target2],
            vec![],
            vec![],
            vec![],
            vec![],
        ),
        Gate::Pauli { targets, paulis } => (
            "Pauli",
            targets.clone(),
            vec![],
            vec![],
            pauli_ids(paulis),
            vec![],
        ),
        Gate::PauliRotation {
            targets,
            paulis,
            angle,
        } => (
            "PauliRotation",
            targets.clone(),
            vec![],
            vec![*angle],
            pauli_ids(paulis),
            vec![],
        ),
        Gate::UnitaryMatrix(matrix) => (
            "UnitaryMatrix",
            matrix.targets().to_vec(),
            vec![],
            vec![],
            vec![],
            matrix.coefficients().collect(),
        ),
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => (
            "MultiControlled",
            vec![*target],
            controls.clone(),
            vec![],
            vec![],
            matrix.re.into_iter().zip(matrix.im).collect(),
        ),
        Gate::Measurement { .. } => ("Measurement", vec![], vec![], vec![], vec![], vec![]),
    }
}

/// Immutable private parameterized snapshot used by the QURI bridge.
#[pyclass(frozen)]
pub(crate) struct NativeParametricCircuit {
    pub(crate) inner: ParametricCircuit,
}

impl NativeParametricCircuit {
    /// Lower one vector into a fresh concrete native circuit.
    ///
    /// The parameterized snapshot remains immutable and reusable, while the
    /// returned circuit is owned by exactly one run or prepared-state setup.
    pub(crate) fn bind(&self, values: &[f64]) -> Result<NativeCircuit, CoreError> {
        self.inner.bind(values).map(|inner| NativeCircuit { inner })
    }
}

#[pymethods]
impl NativeParametricCircuit {
    #[pyo3(name = "bind")]
    fn py_bind(&self, values: Vec<f64>) -> PyResult<NativeCircuit> {
        self.bind(&values).map_err(to_py_err)
    }
}

/// Mutable native gate buffer used by the public Python ``Circuit``.
#[pyclass]
pub(crate) struct NativeCircuitBuilder {
    inner: CoreCircuitBuilder,
}

/// Mutable private builder for a parameterized circuit snapshot.
#[pyclass]
pub(crate) struct NativeParametricCircuitBuilder {
    inner: ParametricCircuitBuilder,
}

#[pymethods]
impl NativeParametricCircuitBuilder {
    #[new]
    #[pyo3(signature = (n_qubits, parameter_count, n_clbits=0))]
    fn new(n_qubits: usize, parameter_count: usize, n_clbits: usize) -> PyResult<Self> {
        Ok(Self {
            inner: ParametricCircuitBuilder::new(n_qubits, n_clbits, parameter_count)
                .map_err(to_py_err)?,
        })
    }

    fn rx(&mut self, target: usize, slot: usize) -> PyResult<()> {
        self.inner.push_rx(target, slot).map_err(to_py_err)
    }

    fn ry(&mut self, target: usize, slot: usize) -> PyResult<()> {
        self.inner.push_ry(target, slot).map_err(to_py_err)
    }

    fn rz(&mut self, target: usize, slot: usize) -> PyResult<()> {
        self.inner.push_rz(target, slot).map_err(to_py_err)
    }

    fn pauli_rotation(
        &mut self,
        targets: Vec<usize>,
        paulis: Vec<String>,
        slot: usize,
    ) -> PyResult<()> {
        let paulis = paulis
            .into_iter()
            .map(|pauli| match pauli.as_str() {
                "X" => Ok(qulomb_core::gate::Pauli::X),
                "Y" => Ok(qulomb_core::gate::Pauli::Y),
                "Z" => Ok(qulomb_core::gate::Pauli::Z),
                _ => Err(pyo3::exceptions::PyValueError::new_err(
                    "pauli labels must be one of X, Y, Z",
                )),
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.inner
            .push_pauli_rotation(targets, paulis, slot)
            .map_err(to_py_err)
    }

    /// Append one gate from an already converted concrete snapshot.
    ///
    /// Keeping this operation private lets the bridge preserve static gates
    /// interleaved with parameterized gates without exposing a public circuit
    /// conversion hook.
    fn append_concrete(&mut self, circuit: &NativeCircuit, gate_index: usize) -> PyResult<()> {
        let gate =
            circuit.inner.gates().get(gate_index).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("gate index out of range")
            })?;
        self.inner.push_concrete(gate.clone()).map_err(to_py_err)
    }

    fn append_circuit(&mut self, circuit: &NativeCircuit) -> PyResult<()> {
        for gate in circuit.inner.gates() {
            self.inner.push_concrete(gate.clone()).map_err(to_py_err)?;
        }
        Ok(())
    }

    fn snapshot(&self) -> NativeParametricCircuit {
        NativeParametricCircuit {
            inner: self.inner.build(),
        }
    }
}

#[pymethods]
impl NativeCircuitBuilder {
    #[new]
    #[pyo3(signature = (n_qubits, n_clbits=0))]
    fn new(n_qubits: usize, n_clbits: usize) -> PyResult<Self> {
        Ok(Self {
            inner: CoreCircuitBuilder::new_with_clbits(n_qubits, n_clbits).map_err(to_py_err)?,
        })
    }

    fn x(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::X { target })
    }

    fn measure(&mut self, targets: Vec<usize>, cbits: Vec<usize>) -> PyResult<()> {
        self.push(Gate::Measurement { targets, cbits })
    }

    fn y(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::Y { target })
    }

    fn z(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::Z { target })
    }

    fn h(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::H { target })
    }

    fn s(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::S { target })
    }

    fn sdag(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::Sdag { target })
    }

    fn t(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::T { target })
    }

    fn tdag(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::Tdag { target })
    }

    fn rx(&mut self, target: usize, angle: f64) -> PyResult<()> {
        self.push(Gate::Rx { target, angle })
    }

    fn ry(&mut self, target: usize, angle: f64) -> PyResult<()> {
        self.push(Gate::Ry { target, angle })
    }

    fn rz(&mut self, target: usize, angle: f64) -> PyResult<()> {
        self.push(Gate::Rz { target, angle })
    }

    fn sqrtx(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::SqrtX { target })
    }

    fn sqrty(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::SqrtY { target })
    }

    fn sqrtxdag(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::SqrtXdag { target })
    }

    fn sqrtydag(&mut self, target: usize) -> PyResult<()> {
        self.push(Gate::SqrtYdag { target })
    }

    fn global_phase(&mut self, phi: f64) -> PyResult<()> {
        self.push(Gate::global_phase(phi).map_err(to_py_err)?)
    }

    fn pauli(&mut self, targets: Vec<usize>, paulis: Vec<String>) -> PyResult<()> {
        let paulis = paulis
            .into_iter()
            .map(|pauli| match pauli.as_str() {
                "X" => Ok(qulomb_core::gate::Pauli::X),
                "Y" => Ok(qulomb_core::gate::Pauli::Y),
                "Z" => Ok(qulomb_core::gate::Pauli::Z),
                _ => Err(pyo3::exceptions::PyValueError::new_err(
                    "pauli labels must be one of X, Y, Z",
                )),
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.push(Gate::pauli(targets, paulis).map_err(to_py_err)?)
    }

    fn pauli_rotation(
        &mut self,
        targets: Vec<usize>,
        paulis: Vec<String>,
        angle: f64,
    ) -> PyResult<()> {
        let paulis = paulis
            .into_iter()
            .map(|pauli| match pauli.as_str() {
                "X" => Ok(qulomb_core::gate::Pauli::X),
                "Y" => Ok(qulomb_core::gate::Pauli::Y),
                "Z" => Ok(qulomb_core::gate::Pauli::Z),
                _ => Err(pyo3::exceptions::PyValueError::new_err(
                    "pauli labels must be one of X, Y, Z",
                )),
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.push(Gate::pauli_rotation(targets, paulis, angle).map_err(to_py_err)?)
    }

    fn multi_controlled(
        &mut self,
        controls: Vec<usize>,
        target: usize,
        re: Vec<f64>,
        im: Vec<f64>,
    ) -> PyResult<()> {
        if re.len() != 4 || im.len() != 4 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "multi_controlled matrix must be 2x2",
            ));
        }
        self.push(
            Gate::multi_controlled(
                controls,
                target,
                qulomb_core::gate::SingleQubitMatrixF64 {
                    re: re.try_into().map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(
                            "multi_controlled matrix must be 2x2",
                        )
                    })?,
                    im: im.try_into().map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(
                            "multi_controlled matrix must be 2x2",
                        )
                    })?,
                },
            )
            .map_err(to_py_err)?,
        )
    }

    #[pyo3(signature = (target, lambda_))]
    fn u1(&mut self, target: usize, lambda_: f64) -> PyResult<()> {
        self.push(Gate::U1 {
            target,
            lambda: lambda_,
        })
    }

    #[pyo3(signature = (target, phi, lambda_))]
    fn u2(&mut self, target: usize, phi: f64, lambda_: f64) -> PyResult<()> {
        self.push(Gate::U2 {
            target,
            phi,
            lambda: lambda_,
        })
    }

    #[pyo3(signature = (target, theta, phi, lambda_))]
    fn u3(&mut self, target: usize, theta: f64, phi: f64, lambda_: f64) -> PyResult<()> {
        self.push(Gate::U3 {
            target,
            theta,
            phi,
            lambda: lambda_,
        })
    }

    fn cnot(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.push(Gate::Cnot { control, target })
    }

    fn cz(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.push(Gate::Cz { control, target })
    }

    fn swap(&mut self, target1: usize, target2: usize) -> PyResult<()> {
        self.push(Gate::Swap { target1, target2 })
    }

    fn toffoli(&mut self, control1: usize, control2: usize, target: usize) -> PyResult<()> {
        self.push(Gate::Toffoli {
            control1,
            control2,
            target,
        })
    }

    fn unitary_matrix(
        &mut self,
        targets: Vec<usize>,
        matrix: PyReadonlyArray1<'_, num_complex::Complex32>,
    ) -> PyResult<()> {
        let (re, im) =
            split_unitary_buffer(matrix, |value| (value.re, value.im)).map_err(to_py_err)?;
        self.push(Gate::unitary_matrix(targets, re, im).map_err(to_py_err)?)
    }

    fn unitary_matrix_f64(
        &mut self,
        targets: Vec<usize>,
        matrix: PyReadonlyArray1<'_, num_complex::Complex64>,
    ) -> PyResult<()> {
        let (re, im) =
            split_unitary_buffer(matrix, |value| (value.re, value.im)).map_err(to_py_err)?;
        self.push(Gate::unitary_matrix_f64(targets, re, im).map_err(to_py_err)?)
    }

    /// Build an immutable execution snapshot while keeping the builder usable.
    fn build(&self) -> PyResult<NativeCircuit> {
        let circuit = self.inner.build().map_err(to_py_err)?;
        Ok(NativeCircuit { inner: circuit })
    }
}

impl NativeCircuitBuilder {
    fn push(&mut self, gate: Gate) -> PyResult<()> {
        self.inner.push(gate).map_err(to_py_err)
    }
}

fn split_unitary_buffer<C, T, F>(
    values: PyReadonlyArray1<'_, C>,
    split: F,
) -> Result<(Vec<T>, Vec<T>), CoreError>
where
    C: Copy + Element,
    T: Copy,
    F: Fn(C) -> (T, T),
{
    let values = values
        .as_slice()
        .map_err(|_| CoreError::InvalidInput("unitary_matrix values must be C-contiguous"))?;
    let requested_bytes = values.len().checked_mul(std::mem::size_of::<T>()).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "unitary matrix component buffer size",
        },
    )?;
    let mut re = Vec::new();
    re.try_reserve_exact(values.len())
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;
    let mut im = Vec::new();
    im.try_reserve_exact(values.len())
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;
    for value in values.iter().copied() {
        let (real, imaginary) = split(value);
        re.push(real);
        im.push(imaginary);
    }
    Ok((re, im))
}
