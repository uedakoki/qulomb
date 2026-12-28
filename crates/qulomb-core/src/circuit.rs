use std::{
    fmt,
    sync::{Arc, Mutex},
};

use crate::{
    error::CoreError,
    gate::{validate_multi_controlled_matrix, Gate, Pauli, SingleQubitMatrixF64},
    simulator::{HostPlan, HostPlanKey},
    statevector::state_len,
};

/// Immutable circuit consisting of validated gates.
pub struct Circuit {
    n_qubits: usize,
    n_clbits: usize,
    gates: Vec<Gate>,
    host_plan_cache: Mutex<Option<Arc<HostPlan>>>,
    #[cfg(test)]
    host_plan_builds: std::sync::atomic::AtomicUsize,
}

impl fmt::Debug for Circuit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Circuit")
            .field("n_qubits", &self.n_qubits)
            .field("n_clbits", &self.n_clbits)
            .field("gates", &self.gates)
            .finish()
    }
}

impl Clone for Circuit {
    fn clone(&self) -> Self {
        // A clone is a new immutable snapshot.  In particular it must not
        // inherit the source circuit's cached host plan.
        Self {
            n_qubits: self.n_qubits,
            n_clbits: self.n_clbits,
            gates: self.gates.clone(),
            host_plan_cache: Mutex::new(None),
            #[cfg(test)]
            host_plan_builds: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl PartialEq for Circuit {
    fn eq(&self, other: &Self) -> bool {
        self.n_qubits == other.n_qubits
            && self.n_clbits == other.n_clbits
            && self.gates == other.gates
    }
}

impl Circuit {
    /// Validate the immutable circuit before it crosses a planner or backend
    /// boundary.
    pub(crate) fn validate(&self) -> Result<(), CoreError> {
        state_len(self.n_qubits)?;
        for gate in &self.gates {
            validate_gate(self.n_qubits, self.n_clbits, gate)?;
        }
        Ok(())
    }

    /// Fallibly snapshot this immutable circuit without relying on `Vec::clone`.
    /// Callers use this after all checked sizing/preflight has succeeded.
    pub(crate) fn try_snapshot(&self) -> Result<Self, CoreError> {
        Self::try_snapshot_parts(self.n_qubits, self.n_clbits, &self.gates)
    }

    fn try_snapshot_parts(
        n_qubits: usize,
        n_clbits: usize,
        source_gates: &[Gate],
    ) -> Result<Self, CoreError> {
        let bytes = snapshot_required_bytes(source_gates)?;
        let mut gates = Vec::new();
        gates
            .try_reserve_exact(source_gates.len())
            .map_err(|error| CoreError::ResourceAllocationFailed {
                requested_bytes: bytes,
                message: error.to_string(),
            })?;
        for gate in source_gates {
            gates.push(match gate {
                Gate::Measurement { targets, cbits } => Gate::Measurement {
                    targets: try_snapshot_vec(targets)?,
                    cbits: try_snapshot_vec(cbits)?,
                },
                Gate::Pauli { targets, paulis } => Gate::Pauli {
                    targets: try_snapshot_vec(targets)?,
                    paulis: try_snapshot_vec(paulis)?,
                },
                Gate::PauliRotation {
                    targets,
                    paulis,
                    angle,
                } => Gate::PauliRotation {
                    targets: try_snapshot_vec(targets)?,
                    paulis: try_snapshot_vec(paulis)?,
                    angle: *angle,
                },
                Gate::MultiControlled {
                    controls,
                    target,
                    matrix,
                } => Gate::MultiControlled {
                    controls: try_snapshot_vec(controls)?,
                    target: *target,
                    matrix: *matrix,
                },
                Gate::UnitaryMatrix(unitary) => Gate::UnitaryMatrix(unitary.clone()),
                _ => gate.clone(),
            });
        }
        Ok(Self {
            n_qubits,
            n_clbits,
            gates,
            host_plan_cache: Mutex::new(None),
            #[cfg(test)]
            host_plan_builds: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub(crate) fn host_plan(&self, key: HostPlanKey) -> Result<Arc<HostPlan>, CoreError> {
        let mut cache = self
            .host_plan_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(host_plan) = cache.as_ref() {
            if host_plan.key() == key {
                return Ok(Arc::clone(host_plan));
            }
        }

        // The lock intentionally covers construction.  This keeps same-key
        // callers from duplicating a host plan while retaining the bounded
        // single-entry cache contract.
        let host_plan = Arc::new(HostPlan::build(self, key)?);
        *cache = Some(Arc::clone(&host_plan));
        Ok(host_plan)
    }

    #[cfg(test)]
    pub(crate) fn host_plan_build_count(&self) -> usize {
        self.host_plan_builds
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn record_host_plan_build(&self) {
        self.host_plan_builds
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    pub(crate) fn snapshot_required_bytes(&self) -> Result<usize, CoreError> {
        snapshot_required_bytes(&self.gates)
    }

    pub(crate) fn snapshot_storage_bytes(&self) -> Result<usize, CoreError> {
        let gate_bytes = self
            .gates
            .capacity()
            .checked_mul(std::mem::size_of::<Gate>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "circuit snapshot gate storage",
            })?;
        self.gates.iter().try_fold(gate_bytes, |total, gate| {
            total.checked_add(gate_snapshot_storage_bytes(gate)?).ok_or(
                CoreError::ResourceSizeOverflow {
                    operation: "circuit snapshot storage sum",
                },
            )
        })
    }
    /// Create an empty circuit with `n_qubits` qubits.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidQubitCount`] when `n_qubits` is zero.
    pub fn new(n_qubits: usize) -> Result<Self, CoreError> {
        Self::new_with_clbits(n_qubits, 0)
    }

    /// Create an empty circuit with quantum and classical widths.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidQubitCount`] when `n_qubits` is zero, or a
    /// resource-size error when the requested quantum width cannot be represented.
    pub fn new_with_clbits(n_qubits: usize, n_clbits: usize) -> Result<Self, CoreError> {
        if n_qubits == 0 {
            return Err(CoreError::InvalidQubitCount);
        }
        state_len(n_qubits)?;
        Ok(Self {
            n_qubits,
            n_clbits,
            gates: Vec::new(),
            host_plan_cache: Mutex::new(None),
            #[cfg(test)]
            host_plan_builds: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Return the circuit width.
    #[must_use]
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// Return the classical register width.
    #[must_use]
    pub fn n_clbits(&self) -> usize {
        self.n_clbits
    }

    /// Return the circuit gates in insertion order.
    #[must_use]
    pub fn gates(&self) -> &[Gate] {
        &self.gates
    }
}

/// Mutable circuit builder that validates gates as they are appended.
#[derive(Debug)]
pub struct CircuitBuilder {
    n_qubits: usize,
    n_clbits: usize,
    gates: Vec<Gate>,
}

impl CircuitBuilder {
    /// Create an empty mutable builder for `n_qubits` qubits.
    ///
    /// # Errors
    ///
    /// Returns the same width validation errors as [`Circuit::new`].
    pub fn new(n_qubits: usize) -> Result<Self, CoreError> {
        Self::new_with_clbits(n_qubits, 0)
    }

    /// Create an empty builder with quantum and classical register widths.
    ///
    /// # Errors
    ///
    /// Returns the same width validation errors as [`Circuit::new_with_clbits`].
    pub fn new_with_clbits(n_qubits: usize, n_clbits: usize) -> Result<Self, CoreError> {
        let circuit = Circuit::new_with_clbits(n_qubits, n_clbits)?;
        Ok(Self {
            n_qubits: circuit.n_qubits,
            n_clbits: circuit.n_clbits,
            gates: circuit.gates,
        })
    }

    /// Validate and append one gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width.
    pub fn push(&mut self, gate: Gate) -> Result<(), CoreError> {
        validate_gate(self.n_qubits, self.n_clbits, &gate)?;
        let requested_len =
            self.gates
                .len()
                .checked_add(1)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "circuit builder gate count",
                })?;
        let requested_bytes = requested_len
            .checked_mul(std::mem::size_of::<Gate>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "circuit builder gate storage",
            })?;
        self.gates
            .try_reserve(1)
            .map_err(|error| CoreError::ResourceAllocationFailed {
                requested_bytes,
                message: error.to_string(),
            })?;
        self.gates.push(gate);
        Ok(())
    }

    /// Append a mid-circuit measurement.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn measure(&mut self, targets: Vec<usize>, cbits: Vec<usize>) -> Result<(), CoreError> {
        self.push(Gate::Measurement { targets, cbits })
    }

    /// Append an `X` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn x(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::X { target })
    }

    /// Append a `Y` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn y(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::Y { target })
    }

    /// Append a `Z` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn z(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::Z { target })
    }

    /// Append an `H` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn h(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::H { target })
    }

    /// Append an `S` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn s(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::S { target })
    }

    /// Append an `Sdag` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn sdag(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::Sdag { target })
    }

    /// Append a `T` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn t(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::T { target })
    }

    /// Append a `Tdag` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn tdag(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::Tdag { target })
    }

    /// Append an `RX` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn rx(&mut self, target: usize, angle: impl Into<f64>) -> Result<(), CoreError> {
        self.push(Gate::Rx {
            target,
            angle: angle.into(),
        })
    }

    /// Append an `RY` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn ry(&mut self, target: usize, angle: impl Into<f64>) -> Result<(), CoreError> {
        self.push(Gate::Ry {
            target,
            angle: angle.into(),
        })
    }

    /// Append an `RZ` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn rz(&mut self, target: usize, angle: impl Into<f64>) -> Result<(), CoreError> {
        self.push(Gate::Rz {
            target,
            angle: angle.into(),
        })
    }

    /// Append a `sqrtX` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn sqrtx(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::SqrtX { target })
    }

    /// Append an adjoint `sqrtX` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn sqrtxdag(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::SqrtXdag { target })
    }

    /// Append a `sqrtY` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn sqrty(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::SqrtY { target })
    }

    /// Append an adjoint `sqrtY` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn sqrtydag(&mut self, target: usize) -> Result<(), CoreError> {
        self.push(Gate::SqrtYdag { target })
    }

    /// Append a finite global phase in radians.
    ///
    /// # Errors
    ///
    /// Returns an error when the phase or gate is invalid, or gate storage cannot be extended.
    pub fn global_phase(&mut self, phi: f64) -> Result<(), CoreError> {
        self.push(Gate::global_phase(phi)?)
    }

    /// Append a tensor-product Pauli gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the Pauli payload or gate is invalid, or gate storage cannot be
    /// extended.
    pub fn pauli(&mut self, targets: Vec<usize>, paulis: Vec<Pauli>) -> Result<(), CoreError> {
        self.push(Gate::pauli(targets, paulis)?)
    }

    /// Append a Pauli rotation.
    ///
    /// # Errors
    ///
    /// Returns an error when the rotation payload or gate is invalid, or gate storage cannot be
    /// extended.
    pub fn pauli_rotation(
        &mut self,
        targets: Vec<usize>,
        paulis: Vec<Pauli>,
        angle: f64,
    ) -> Result<(), CoreError> {
        self.push(Gate::pauli_rotation(targets, paulis, angle)?)
    }

    /// Append an all-ones multi-controlled one-qubit operation.
    ///
    /// # Errors
    ///
    /// Returns an error when the controls, matrix, or gate is invalid, or gate storage cannot be
    /// extended.
    pub fn multi_controlled(
        &mut self,
        controls: Vec<usize>,
        target: usize,
        matrix: SingleQubitMatrixF64,
    ) -> Result<(), CoreError> {
        self.push(Gate::multi_controlled(controls, target, matrix)?)
    }

    /// Append a `U1` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn u1(&mut self, target: usize, lambda: impl Into<f64>) -> Result<(), CoreError> {
        self.push(Gate::U1 {
            target,
            lambda: lambda.into(),
        })
    }

    /// Append a `U2` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn u2(
        &mut self,
        target: usize,
        phi: impl Into<f64>,
        lambda: impl Into<f64>,
    ) -> Result<(), CoreError> {
        self.push(Gate::U2 {
            target,
            phi: phi.into(),
            lambda: lambda.into(),
        })
    }

    /// Append a `U3` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn u3(
        &mut self,
        target: usize,
        theta: impl Into<f64>,
        phi: impl Into<f64>,
        lambda: impl Into<f64>,
    ) -> Result<(), CoreError> {
        self.push(Gate::U3 {
            target,
            theta: theta.into(),
            phi: phi.into(),
            lambda: lambda.into(),
        })
    }

    /// Append a `CNOT` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn cnot(&mut self, control: usize, target: usize) -> Result<(), CoreError> {
        self.push(Gate::Cnot { control, target })
    }

    /// Append a `CZ` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn cz(&mut self, control: usize, target: usize) -> Result<(), CoreError> {
        self.push(Gate::Cz { control, target })
    }

    /// Append a `SWAP` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn swap(&mut self, target1: usize, target2: usize) -> Result<(), CoreError> {
        self.push(Gate::Swap { target1, target2 })
    }

    /// Append a `TOFFOLI` gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the gate is invalid for the builder width or gate storage cannot be
    /// extended.
    pub fn toffoli(
        &mut self,
        control1: usize,
        control2: usize,
        target: usize,
    ) -> Result<(), CoreError> {
        self.push(Gate::Toffoli {
            control1,
            control2,
            target,
        })
    }

    /// Append an arbitrary-arity single-precision unitary matrix gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the matrix or gate is invalid, or gate storage cannot be extended.
    pub fn unitary_matrix(
        &mut self,
        targets: &[usize],
        re: &[f32],
        im: &[f32],
    ) -> Result<(), CoreError> {
        self.push(Gate::unitary_matrix(
            targets.to_vec(),
            re.to_vec(),
            im.to_vec(),
        )?)
    }

    /// Append an arbitrary-arity double-precision unitary matrix gate.
    ///
    /// # Errors
    ///
    /// Returns an error when the matrix or gate is invalid, or gate storage cannot be extended.
    pub fn unitary_matrix_f64(
        &mut self,
        targets: &[usize],
        re: &[f64],
        im: &[f64],
    ) -> Result<(), CoreError> {
        self.push(Gate::unitary_matrix_f64(
            targets.to_vec(),
            re.to_vec(),
            im.to_vec(),
        )?)
    }

    /// Build an immutable circuit.
    ///
    /// # Errors
    ///
    /// Returns a resource-size or allocation error when the immutable snapshot cannot be created.
    pub fn build(&self) -> Result<Circuit, CoreError> {
        Circuit::try_snapshot_parts(self.n_qubits, self.n_clbits, &self.gates)
    }
}

fn snapshot_required_bytes(gates: &[Gate]) -> Result<usize, CoreError> {
    let gate_bytes = gates.len().checked_mul(std::mem::size_of::<Gate>()).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "circuit snapshot gate storage",
        },
    )?;
    gates.iter().try_fold(gate_bytes, |total, gate| {
        total
            .checked_add(gate_snapshot_required_bytes(gate)?)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "circuit snapshot storage sum",
            })
    })
}

fn try_snapshot_vec<T: Clone>(values: &[T]) -> Result<Vec<T>, CoreError> {
    let mut snapshot = crate::statevector::try_reserve_vec(values.len())?;
    snapshot.extend_from_slice(values);
    Ok(snapshot)
}

fn checked_snapshot_payload_bytes<T>(len: usize) -> Result<usize, CoreError> {
    len.checked_mul(std::mem::size_of::<T>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "gate snapshot payload storage",
        })
}

fn checked_snapshot_payload_pair<T, U>(
    first_len: usize,
    second_len: usize,
) -> Result<usize, CoreError> {
    checked_snapshot_payload_bytes::<T>(first_len)?
        .checked_add(checked_snapshot_payload_bytes::<U>(second_len)?)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "gate snapshot payload storage sum",
        })
}

fn gate_snapshot_required_bytes(gate: &Gate) -> Result<usize, CoreError> {
    match gate {
        Gate::Measurement { targets, cbits } => {
            checked_snapshot_payload_pair::<usize, usize>(targets.len(), cbits.len())
        }
        Gate::Pauli { targets, paulis }
        | Gate::PauliRotation {
            targets, paulis, ..
        } => checked_snapshot_payload_pair::<usize, Pauli>(targets.len(), paulis.len()),
        Gate::MultiControlled { controls, .. } => {
            checked_snapshot_payload_bytes::<usize>(controls.len())
        }
        _ => Ok(0),
    }
}

fn gate_snapshot_storage_bytes(gate: &Gate) -> Result<usize, CoreError> {
    match gate {
        Gate::Measurement { targets, cbits } => {
            checked_snapshot_payload_pair::<usize, usize>(targets.capacity(), cbits.capacity())
        }
        Gate::Pauli { targets, paulis }
        | Gate::PauliRotation {
            targets, paulis, ..
        } => checked_snapshot_payload_pair::<usize, Pauli>(targets.capacity(), paulis.capacity()),
        Gate::MultiControlled { controls, .. } => {
            checked_snapshot_payload_bytes::<usize>(controls.capacity())
        }
        _ => Ok(0),
    }
}

fn validate_qubit(n_qubits: usize, qubit: usize) -> Result<(), CoreError> {
    if qubit >= n_qubits {
        Err(CoreError::QubitOutOfRange(qubit))
    } else {
        Ok(())
    }
}

fn validate_parameter(context: &'static str, value: f64) -> Result<(), CoreError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(CoreError::InvalidGateParameter(context))
    }
}

fn validate_scalar_gate(
    n_qubits: usize,
    target: Option<usize>,
    parameters: &[(&'static str, f64)],
) -> Result<(), CoreError> {
    if let Some(target) = target {
        validate_qubit(n_qubits, target)?;
    }
    for &(name, value) in parameters {
        validate_parameter(name, value)?;
    }
    Ok(())
}

fn validate_gate(n_qubits: usize, n_clbits: usize, gate: &Gate) -> Result<(), CoreError> {
    let validate_qubit = |qubit| validate_qubit(n_qubits, qubit);
    match gate {
        Gate::Measurement { targets, cbits } => {
            if targets.is_empty() || targets.len() != cbits.len() {
                return Err(CoreError::InvalidInput(
                    "measurement targets and cbits must be non-empty and have equal length",
                ));
            }
            for (index, target) in targets.iter().enumerate() {
                if targets[..index].contains(target) || cbits[..index].contains(&cbits[index]) {
                    return Err(CoreError::InvalidInput(
                        "measurement targets and cbits must be unique",
                    ));
                }
                validate_qubit(*target)?;
                if cbits[index] >= n_clbits {
                    return Err(CoreError::InvalidInput(
                        "measurement classical bit out of range",
                    ));
                }
            }
            if targets.len() >= usize::BITS as usize {
                return Err(CoreError::ResourceSizeOverflow {
                    operation: "measurement outcome width",
                });
            }
            Ok(())
        }
        Gate::X { target }
        | Gate::Y { target }
        | Gate::Z { target }
        | Gate::H { target }
        | Gate::S { target }
        | Gate::Sdag { target }
        | Gate::T { target }
        | Gate::Tdag { target }
        | Gate::SqrtX { target }
        | Gate::SqrtXdag { target }
        | Gate::SqrtY { target }
        | Gate::SqrtYdag { target } => validate_qubit(*target),
        Gate::GlobalPhase { phi } => {
            validate_scalar_gate(n_qubits, None, &[("global_phase phi", *phi)])
        }
        Gate::Pauli { targets, paulis } => validate_pauli_targets(n_qubits, targets, paulis),
        Gate::PauliRotation {
            targets,
            paulis,
            angle,
        } => {
            validate_pauli_targets(n_qubits, targets, paulis)?;
            validate_parameter("pauli_rotation angle", *angle)
        }
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => {
            if controls.is_empty() {
                return Err(CoreError::InvalidInput(
                    "multi_controlled requires at least one control",
                ));
            }
            for (index, control) in controls.iter().enumerate() {
                if controls[..index].contains(control) {
                    return Err(CoreError::InvalidInput(
                        "multi_controlled controls must be unique",
                    ));
                }
                if *control == *target {
                    return Err(CoreError::InvalidInput(
                        "multi_controlled controls and target must be distinct",
                    ));
                }
            }
            for control in controls {
                validate_qubit(*control)?;
            }
            validate_qubit(*target)?;
            validate_multi_controlled_matrix(matrix)
        }
        Gate::Rx { target, angle } => {
            validate_scalar_gate(n_qubits, Some(*target), &[("rx angle", *angle)])
        }
        Gate::Ry { target, angle } => {
            validate_scalar_gate(n_qubits, Some(*target), &[("ry angle", *angle)])
        }
        Gate::Rz { target, angle } => {
            validate_scalar_gate(n_qubits, Some(*target), &[("rz angle", *angle)])
        }
        Gate::U1 { target, lambda } => {
            validate_scalar_gate(n_qubits, Some(*target), &[("u1 lambda", *lambda)])
        }
        Gate::U2 {
            target,
            phi,
            lambda,
        } => validate_scalar_gate(
            n_qubits,
            Some(*target),
            &[("u2 phi", *phi), ("u2 lambda", *lambda)],
        ),
        Gate::U3 {
            target,
            theta,
            phi,
            lambda,
        } => validate_scalar_gate(
            n_qubits,
            Some(*target),
            &[
                ("u3 theta", *theta),
                ("u3 phi", *phi),
                ("u3 lambda", *lambda),
            ],
        ),
        Gate::Cnot { control, target } => {
            validate_qubit(*control)?;
            validate_qubit(*target)?;
            if control == target {
                return Err(CoreError::InvalidCnot);
            }
            Ok(())
        }
        Gate::Cz { control, target } => {
            validate_qubit(*control)?;
            validate_qubit(*target)?;
            if control == target {
                return Err(CoreError::InvalidCz);
            }
            Ok(())
        }
        Gate::Swap { target1, target2 } => {
            validate_qubit(*target1)?;
            validate_qubit(*target2)?;
            if target1 == target2 {
                return Err(CoreError::InvalidSwap);
            }
            Ok(())
        }
        Gate::Toffoli {
            control1,
            control2,
            target,
        } => {
            validate_qubit(*control1)?;
            validate_qubit(*control2)?;
            validate_qubit(*target)?;
            if control1 == control2 || control1 == target || control2 == target {
                return Err(CoreError::InvalidToffoli);
            }
            Ok(())
        }
        Gate::UnitaryMatrix(unitary) => {
            for target in unitary.targets() {
                validate_qubit(*target)?;
            }
            Ok(())
        }
    }
}

fn validate_pauli_targets(
    n_qubits: usize,
    targets: &[usize],
    paulis: &[Pauli],
) -> Result<(), CoreError> {
    if targets.is_empty() || targets.len() != paulis.len() {
        return Err(CoreError::InvalidInput(
            "pauli targets and paulis must be non-empty and have equal length",
        ));
    }
    for (index, target) in targets.iter().enumerate() {
        if targets[..index].contains(target) {
            return Err(CoreError::InvalidInput("pauli targets must be unique"));
        }
        if *target >= n_qubits {
            return Err(CoreError::QubitOutOfRange(*target));
        }
    }
    Ok(())
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(64)] // Include the diagnostic string comparisons.
fn measurement_checks_pairs_in_order() {
    let [q0, c0, q1, c1]: [usize; 4] = kani::any();
    let gate = Gate::Measurement {
        targets: vec![q0, q1],
        cbits: vec![c0, c1],
    };
    let actual = validate_gate(3, 3, &gate);
    const CLASSICAL_RANGE: &str = "measurement classical bit out of range";
    const DUPLICATE: &str = "measurement targets and cbits must be unique";
    if q0 >= 3 {
        assert!(matches!(actual, Err(CoreError::QubitOutOfRange(q)) if q == q0));
        kani::cover!(c0 >= 3, "first qubit out of range before classical bit");
    } else if c0 >= 3 {
        assert!(matches!(
            actual,
            Err(CoreError::InvalidInput(CLASSICAL_RANGE))
        ));
        kani::cover!(q1 == q0, "first classical range before second duplicate");
    } else if q0 == q1 || c0 == c1 {
        assert!(matches!(actual, Err(CoreError::InvalidInput(DUPLICATE))));
        kani::cover!(q0 == q1 && c1 != c0 && c1 < 3, "duplicate qubit only");
        kani::cover!(
            c0 == c1 && q1 != q0 && q1 < 3,
            "duplicate classical bit only"
        );
        kani::cover!(c0 == c1 && q1 >= 3, "duplicate before qubit range");
    } else if q1 >= 3 {
        assert!(matches!(actual, Err(CoreError::QubitOutOfRange(q)) if q == q1));
        kani::cover!(c1 >= 3, "second qubit out of range before classical bit");
    } else if c1 >= 3 {
        assert!(matches!(
            actual,
            Err(CoreError::InvalidInput(CLASSICAL_RANGE))
        ));
        kani::cover!(true, "second classical bit out of range");
    } else {
        assert!(actual.is_ok());
        kani::cover!(true, "two valid pairs");
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(20)] // Include the diagnostic string comparisons.
fn scalar_angle_gate_validation_keeps_target_and_parameter_order() {
    let n: usize = kani::any();
    let target: Option<usize> = kani::any();
    let parameter_count: usize = kani::any();
    let angles: [f64; 3] = kani::any();
    kani::assume(n > 0 && n < usize::BITS as usize);
    kani::assume((1..=3).contains(&parameter_count));

    let names = ["first", "second", "third"];
    let parameters = std::array::from_fn::<_, 3, _>(|i| (names[i], angles[i]));
    let actual = validate_scalar_gate(n, target, &parameters[..parameter_count]);

    // Compare the classifier to the binary64 encoding, not the production
    // is_finite predicate. Invalid inputs must name their first failing field.
    let nonfinite = |i: usize| ((angles[i].to_bits() >> 52) & 0x7ff) == 0x7ff;
    if let Some(target) = target.filter(|&target| target >= n) {
        assert_eq!(actual, Err(CoreError::QubitOutOfRange(target)));
        kani::cover!(nonfinite(0));
    } else {
        let expected = if nonfinite(0) {
            Some(names[0])
        } else if parameter_count >= 2 && nonfinite(1) {
            Some(names[1])
        } else if parameter_count == 3 && nonfinite(2) {
            Some(names[2])
        } else {
            None
        };
        assert_eq!(
            actual,
            expected.map_or(Ok(()), |p| Err(CoreError::InvalidGateParameter(p)))
        );
        kani::cover!(target.is_none() && nonfinite(0));
        kani::cover!(parameter_count == 3 && !nonfinite(0) && nonfinite(1) && nonfinite(2));
        kani::cover!(parameter_count == 3 && !nonfinite(0) && !nonfinite(1) && nonfinite(2));
        kani::cover!(parameter_count == 3 && angles == [f64::MAX; 3]);
    }
}

#[cfg(test)]
mod tests {
    use super::{CircuitBuilder, CoreError};
    use crate::gate::{Gate, ValidatedUnitary};
    use crate::simulator::{ExecutionPlan, InitialState, PlanBackendKind, RunOptions};

    #[test]
    fn measurement_destinations_are_unique_per_gate() -> Result<(), CoreError> {
        let mut builder = CircuitBuilder::new_with_clbits(3, 3)?;
        assert_eq!(
            builder.measure(vec![0, 1], vec![2, 2]),
            Err(CoreError::InvalidInput(
                "measurement targets and cbits must be unique"
            ))
        );
        builder.measure(vec![0], vec![2])?;
        builder.measure(vec![1], vec![2])?;
        assert_eq!(builder.build()?.gates().len(), 2);
        Ok(())
    }

    #[test]
    fn scalar_gate_parameters_must_be_finite() {
        let invalid_values = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

        for value in invalid_values {
            let cases = [
                (
                    Gate::Rx {
                        target: 0,
                        angle: value,
                    },
                    "rx angle",
                ),
                (
                    Gate::Ry {
                        target: 0,
                        angle: value,
                    },
                    "ry angle",
                ),
                (
                    Gate::Rz {
                        target: 0,
                        angle: value,
                    },
                    "rz angle",
                ),
                (
                    Gate::U1 {
                        target: 0,
                        lambda: value,
                    },
                    "u1 lambda",
                ),
                (
                    Gate::U2 {
                        target: 0,
                        phi: value,
                        lambda: 0.2,
                    },
                    "u2 phi",
                ),
                (
                    Gate::U2 {
                        target: 0,
                        phi: 0.1,
                        lambda: value,
                    },
                    "u2 lambda",
                ),
                (
                    Gate::U3 {
                        target: 0,
                        theta: value,
                        phi: 0.2,
                        lambda: 0.3,
                    },
                    "u3 theta",
                ),
                (
                    Gate::U3 {
                        target: 0,
                        theta: 0.1,
                        phi: value,
                        lambda: 0.3,
                    },
                    "u3 phi",
                ),
                (
                    Gate::U3 {
                        target: 0,
                        theta: 0.1,
                        phi: 0.2,
                        lambda: value,
                    },
                    "u3 lambda",
                ),
            ];

            for (gate, expected_context) in cases {
                let Ok(mut builder) = CircuitBuilder::new(1) else {
                    panic!("one-qubit circuit builder must be valid");
                };
                let Err(error) = builder.push(gate) else {
                    panic!("non-finite scalar gate parameter must be rejected");
                };
                let message = error.to_string();
                assert!(
                    message.contains(expected_context),
                    "expected {expected_context:?} in {message:?}"
                );
            }
        }
    }

    #[test]
    fn unitary_matrix_finite_validation_is_preserved() {
        let Err(error) =
            ValidatedUnitary::new(vec![0], vec![1.0, 0.0, 0.0, f32::NAN], vec![0.0; 4])
        else {
            panic!("non-finite unitary matrix value must be rejected");
        };

        assert_eq!(error.to_string(), "unitary_matrix values must be finite");
    }

    #[test]
    fn extension_gate_reaches_execution_plan_after_validation() {
        let mut builder = match CircuitBuilder::new(1) {
            Ok(builder) => builder,
            Err(error) => panic!("one-qubit circuit: {error}"),
        };
        if let Err(error) = builder.global_phase(0.25) {
            panic!("finite global phase: {error}");
        }
        let circuit = match builder.build() {
            Ok(circuit) => circuit,
            Err(error) => panic!("snapshot must succeed: {error}"),
        };
        let result = ExecutionPlan::new(
            &circuit,
            RunOptions {
                precision: crate::statevector::Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::CpuDirect,
            &[],
        );
        assert!(result.is_ok(), "validated extension gate must be plannable");
    }
}
