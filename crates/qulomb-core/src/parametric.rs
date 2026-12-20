//! Internal parameterized circuit snapshots.
//!
//! The types in this module deliberately contain no QURI Parts types.  The
//! adapter maps its positional parameters to zero-based slots before handing
//! a snapshot to this boundary.  A snapshot owns parameter-independent gate
//! structure; values and the concrete execution state are materialized for
//! each evaluation.

use crate::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::{Gate, Pauli},
};

/// One internal parameterized operation.
#[derive(Debug, Clone, PartialEq)]
pub enum ParametricGate {
    /// A concrete operation which does not depend on a slot.
    Concrete(Gate),
    /// X-axis rotation whose angle is read from `slot`.
    Rx { target: usize, slot: usize },
    /// Y-axis rotation whose angle is read from `slot`.
    Ry { target: usize, slot: usize },
    /// Z-axis rotation whose angle is read from `slot`.
    Rz { target: usize, slot: usize },
    /// Pauli rotation whose angle is read from `slot`.
    PauliRotation {
        targets: Vec<usize>,
        paulis: Vec<Pauli>,
        slot: usize,
    },
}

/// Immutable, backend-neutral parameterized circuit snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricCircuit {
    n_qubits: usize,
    n_clbits: usize,
    parameter_count: usize,
    gates: Vec<ParametricGate>,
}

impl ParametricCircuit {
    /// Create a parameterized circuit with an empty gate sequence.
    pub fn new(
        n_qubits: usize,
        n_clbits: usize,
        parameter_count: usize,
    ) -> Result<Self, CoreError> {
        Circuit::new_with_clbits(n_qubits, n_clbits)?;
        Ok(Self {
            n_qubits,
            n_clbits,
            parameter_count,
            gates: Vec::new(),
        })
    }

    /// Return the quantum width.
    #[must_use]
    pub const fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// Return the classical width.
    #[must_use]
    pub const fn n_clbits(&self) -> usize {
        self.n_clbits
    }

    /// Return the number of distinct positional slots.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        self.parameter_count
    }

    /// Return the immutable operation sequence.
    #[must_use]
    pub fn gates(&self) -> &[ParametricGate] {
        &self.gates
    }

    /// Append one concrete operation to the snapshot under construction.
    ///
    /// This is used by the private Python bridge for static gates interleaved
    /// with the four supported parameterized families.
    fn push_concrete(&mut self, gate: Gate) -> Result<(), CoreError> {
        validate_concrete_gate(self.n_qubits, self.n_clbits, &gate)?;
        self.gates.push(ParametricGate::Concrete(gate));
        Ok(())
    }

    /// Append an RX slot operation.
    fn push_rx(&mut self, target: usize, slot: usize) -> Result<(), CoreError> {
        self.validate_slot(slot)?;
        self.push_slot_gate(ParametricGate::Rx { target, slot })
    }

    /// Append an RY slot operation.
    fn push_ry(&mut self, target: usize, slot: usize) -> Result<(), CoreError> {
        self.validate_slot(slot)?;
        self.push_slot_gate(ParametricGate::Ry { target, slot })
    }

    /// Append an RZ slot operation.
    fn push_rz(&mut self, target: usize, slot: usize) -> Result<(), CoreError> {
        self.validate_slot(slot)?;
        self.push_slot_gate(ParametricGate::Rz { target, slot })
    }

    /// Append a Pauli-rotation slot operation.
    fn push_pauli_rotation(
        &mut self,
        targets: Vec<usize>,
        paulis: Vec<Pauli>,
        slot: usize,
    ) -> Result<(), CoreError> {
        self.validate_slot(slot)?;
        let gate = Gate::pauli_rotation(targets.clone(), paulis.clone(), 0.0)?;
        validate_concrete_gate(self.n_qubits, self.n_clbits, &gate)?;
        self.gates.push(ParametricGate::PauliRotation {
            targets,
            paulis,
            slot,
        });
        Ok(())
    }

    /// Bind one positional vector into a fresh concrete circuit.
    ///
    /// Parameter-independent structure remains owned by `self`; the returned
    /// concrete circuit and all angle payloads are parameter-dependent and
    /// must not be reused for another vector.
    pub fn bind(&self, values: &[f64]) -> Result<Circuit, CoreError> {
        validate_values(values, self.parameter_count)?;
        let mut builder = CircuitBuilder::new_with_clbits(self.n_qubits, self.n_clbits)?;
        for gate in &self.gates {
            let concrete = match gate {
                ParametricGate::Concrete(gate) => gate.clone(),
                ParametricGate::Rx { target, slot } => Gate::Rx {
                    target: *target,
                    angle: values[*slot],
                },
                ParametricGate::Ry { target, slot } => Gate::Ry {
                    target: *target,
                    angle: values[*slot],
                },
                ParametricGate::Rz { target, slot } => Gate::Rz {
                    target: *target,
                    angle: values[*slot],
                },
                ParametricGate::PauliRotation {
                    targets,
                    paulis,
                    slot,
                } => Gate::PauliRotation {
                    targets: targets.clone(),
                    paulis: paulis.clone(),
                    angle: values[*slot],
                },
            };
            builder.push(concrete)?;
        }
        builder.build()
    }

    fn validate_slot(&self, slot: usize) -> Result<(), CoreError> {
        if slot >= self.parameter_count {
            return Err(CoreError::InvalidInput(
                "parametric slot is outside parameter_count",
            ));
        }
        Ok(())
    }

    fn push_slot_gate(&mut self, gate: ParametricGate) -> Result<(), CoreError> {
        let target = match &gate {
            ParametricGate::Rx { target, .. }
            | ParametricGate::Ry { target, .. }
            | ParametricGate::Rz { target, .. } => *target,
            ParametricGate::PauliRotation { .. } | ParametricGate::Concrete(_) => {
                unreachable!("slot gate helper receives a one-target rotation")
            }
        };
        if target >= self.n_qubits {
            return Err(CoreError::QubitOutOfRange(target));
        }
        self.gates.push(gate);
        Ok(())
    }
}

/// Mutable builder for an immutable parameterized circuit snapshot.
#[derive(Debug)]
pub struct ParametricCircuitBuilder {
    inner: ParametricCircuit,
}

impl ParametricCircuitBuilder {
    /// Create a builder.
    pub fn new(
        n_qubits: usize,
        n_clbits: usize,
        parameter_count: usize,
    ) -> Result<Self, CoreError> {
        Ok(Self {
            inner: ParametricCircuit::new(n_qubits, n_clbits, parameter_count)?,
        })
    }

    /// Append a concrete gate.
    pub fn push_concrete(&mut self, gate: Gate) -> Result<(), CoreError> {
        self.inner.push_concrete(gate)
    }

    /// Append an RX slot operation.
    pub fn push_rx(&mut self, target: usize, slot: usize) -> Result<(), CoreError> {
        self.inner.push_rx(target, slot)
    }

    /// Append an RY slot operation.
    pub fn push_ry(&mut self, target: usize, slot: usize) -> Result<(), CoreError> {
        self.inner.push_ry(target, slot)
    }

    /// Append an RZ slot operation.
    pub fn push_rz(&mut self, target: usize, slot: usize) -> Result<(), CoreError> {
        self.inner.push_rz(target, slot)
    }

    /// Append a Pauli-rotation slot operation.
    pub fn push_pauli_rotation(
        &mut self,
        targets: Vec<usize>,
        paulis: Vec<Pauli>,
        slot: usize,
    ) -> Result<(), CoreError> {
        self.inner.push_pauli_rotation(targets, paulis, slot)
    }

    /// Clone the current gate buffer into an immutable execution snapshot.
    #[must_use]
    pub fn build(&self) -> ParametricCircuit {
        self.inner.clone()
    }
}

fn validate_values(values: &[f64], expected_count: usize) -> Result<(), CoreError> {
    if values.len() != expected_count {
        return Err(CoreError::InvalidInput(
            "parametric vector length must equal parameter_count",
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(CoreError::InvalidInput(
            "parametric values must be finite real numbers",
        ));
    }
    Ok(())
}

fn validate_concrete_gate(n_qubits: usize, n_clbits: usize, gate: &Gate) -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new_with_clbits(n_qubits, n_clbits)?;
    builder.push(gate.clone())
}

#[cfg(test)]
mod tests {
    use super::ParametricCircuitBuilder;
    use crate::error::CoreError;
    use crate::gate::Pauli;

    #[test]
    fn duplicate_slots_and_zero_empty_bind_deterministically() -> Result<(), CoreError> {
        let mut builder = ParametricCircuitBuilder::new(1, 0, 1)?;
        builder.push_rx(0, 0)?;
        builder.push_ry(0, 0)?;
        let circuit = builder.build();
        let plan = circuit;
        assert_eq!(plan.bind(&[0.25])?.gates().len(), 2);

        let empty = ParametricCircuitBuilder::new(1, 0, 0)?.build();
        let empty_plan = empty;
        let empty_circuit = empty_plan.bind(&[])?;
        assert!(empty_circuit.gates().is_empty());
        Ok(())
    }

    #[test]
    fn builder_snapshots_remain_independent_after_appending() -> Result<(), CoreError> {
        let mut builder = ParametricCircuitBuilder::new(1, 0, 1)?;
        builder.push_rx(0, 0)?;
        let first = builder.build();
        builder.push_ry(0, 0)?;
        let second = builder.build();
        assert_eq!(first.bind(&[0.25])?.gates().len(), 1);
        assert_eq!(second.bind(&[0.25])?.gates().len(), 2);
        assert_eq!(first.bind(&[0.25])?.gates().len(), 1);
        Ok(())
    }

    #[test]
    fn bind_validates_unused_slots_after_length() -> Result<(), CoreError> {
        let mut builder = ParametricCircuitBuilder::new(1, 0, 2)?;
        builder.push_rx(0, 0)?;
        let plan = builder.build();
        assert_eq!(
            plan.bind(&[f64::NAN]),
            Err(CoreError::InvalidInput(
                "parametric vector length must equal parameter_count"
            ))
        );
        assert_eq!(
            plan.bind(&[0.0, f64::NAN]),
            Err(CoreError::InvalidInput(
                "parametric values must be finite real numbers"
            ))
        );
        Ok(())
    }

    #[test]
    fn invalid_vectors_are_rejected_before_lowering() -> Result<(), CoreError> {
        let mut builder = ParametricCircuitBuilder::new(1, 0, 1)?;
        builder.push_pauli_rotation(vec![0], vec![Pauli::Z], 0)?;
        let circuit = builder.build();
        let plan = circuit;
        assert!(matches!(plan.bind(&[]), Err(CoreError::InvalidInput(_))));
        assert!(matches!(
            plan.bind(&[f64::NAN]),
            Err(CoreError::InvalidInput(_))
        ));
        assert!(matches!(
            plan.bind(&[0.1, 0.2]),
            Err(CoreError::InvalidInput(_))
        ));
        Ok(())
    }
}
