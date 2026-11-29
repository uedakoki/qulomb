//! CPU expectation and marginal-probability reductions.
//!
//! This module owns validation and host-side reduction over a statevector.  It
//! consumes the common execution plan and prepared-state result boundary;
//! state preparation and gate application remain owned by the CPU execution
//! and kernel modules.

use crate::{
    circuit::Circuit,
    error::CoreError,
    statevector::{qubit_mask, try_reserve_vec, Precision, StateVector, StateVectorParts},
};

use super::super::{
    reduction::CompensatedSum, DeviceAllocationMember, ExecutionPlan, Pauli, PlanBackendKind,
    PlanReadback, PreparedReductionResult,
};
use super::{execute_plan, InitialState, RunOptions};

/// Evaluate an unweighted single Pauli term containing only Z operators.
///
/// The returned scalar is the Pauli expectation before any operator
/// coefficient is applied. Identity-only terms are intentionally rejected so
/// callers keep the backend boundary reserved for non-trivial reductions.
///
/// # Errors
///
/// Returns an error when the term is empty, contains duplicate qubits, or
/// references a qubit outside the circuit width.
pub fn single_term_z_expectation(circuit: &Circuit, z_qubits: &[usize]) -> Result<f64, CoreError> {
    single_term_z_expectation_with_options(
        circuit,
        z_qubits,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
}

/// Evaluate an unweighted single Z-only Pauli term with explicit run options.
///
/// # Errors
///
/// Returns an error when the term shape or run options violate the CPU
/// execution contract.
pub fn single_term_z_expectation_with_options(
    circuit: &Circuit,
    z_qubits: &[usize],
    options: RunOptions<'_>,
) -> Result<f64, CoreError> {
    validate_z_qubits(circuit.n_qubits(), z_qubits, false)?;
    let plan = reduction_plan(
        circuit,
        options,
        match options.precision {
            Precision::F32 => PlanBackendKind::CpuSequential,
            Precision::F64 => PlanBackendKind::CpuSequentialF64,
        },
        &[],
    )?;
    let state = execute_plan(&plan)?;
    Ok(z_expectation_from_state(&state, z_qubits))
}

/// Evaluate multiple unweighted Z-only Pauli terms from one prepared state.
///
/// Expectations are returned in the same order as `z_qubit_terms`. Operator
/// coefficients and identity terms remain the caller's responsibility.
///
/// # Errors
///
/// Returns an error when the term list is empty, any term is empty, contains
/// duplicate qubits, references an out-of-range qubit, or the run options
/// violate the CPU execution contract.
pub fn multi_term_z_expectations_with_options(
    circuit: &Circuit,
    z_qubit_terms: &[Vec<usize>],
    options: RunOptions<'_>,
) -> Result<Vec<f64>, CoreError> {
    if z_qubit_terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "multi_term_z_expectations requires at least one term",
        ));
    }
    for z_qubits in z_qubit_terms {
        validate_z_qubits(circuit.n_qubits(), z_qubits, false)?;
    }
    let output_bytes = z_qubit_terms
        .len()
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "reduction output length * element size",
        })?;
    // Reserve reduction output before state allocation and gate execution so
    // an output allocation failure cannot leave a partially executed run.
    let output = [DeviceAllocationMember::Output(output_bytes)];
    let plan = reduction_plan(
        circuit,
        options,
        if options.precision == Precision::F32 {
            PlanBackendKind::CpuSequential
        } else {
            PlanBackendKind::CpuDirect
        },
        &output,
    )?;
    let mut expectations = try_reserve_vec::<f64>(z_qubit_terms.len())?;
    let state = execute_plan(&plan)?;
    expectations.extend(
        z_qubit_terms
            .iter()
            .map(|z_qubits| z_expectation_from_state(&state, z_qubits)),
    );
    Ok(expectations)
}

/// Evaluate multiple unweighted non-identity General Pauli terms from one prepared state.
///
/// Expectations are returned in input order and duplicate terms are preserved.
/// Operator coefficients and identity terms remain the caller's responsibility.
///
/// # Errors
///
/// Returns an error when the term list is empty, any term is empty, contains
/// duplicate qubits, references an out-of-range qubit, or the run options
/// violate the CPU execution contract.
pub fn general_pauli_expectations_with_options(
    circuit: &Circuit,
    terms: &[Vec<(Pauli, usize)>],
    options: RunOptions<'_>,
) -> Result<Vec<f64>, CoreError> {
    validate_general_pauli_terms(circuit.n_qubits(), terms, false)?;
    let output_bytes = terms.len().checked_mul(std::mem::size_of::<f64>()).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "reduction output length * element size",
        },
    )?;
    let output = [DeviceAllocationMember::Output(output_bytes)];
    let plan = reduction_plan(
        circuit,
        options,
        if options.precision == Precision::F32 {
            PlanBackendKind::CpuSequential
        } else {
            PlanBackendKind::CpuDirect
        },
        &output,
    )?;
    let mut expectations = try_reserve_vec::<f64>(terms.len())?;
    let state = execute_plan(&plan)?;
    expectations.extend(
        terms
            .iter()
            .map(|term| general_pauli_expectation_from_state(&state, term)),
    );
    Ok(expectations)
}

fn reduction_plan<'a>(
    circuit: &Circuit,
    options: RunOptions<'a>,
    backend: PlanBackendKind,
    extra_device_allocations: &[DeviceAllocationMember],
) -> Result<ExecutionPlan<'a>, CoreError> {
    ExecutionPlan::new_with_readback(
        circuit,
        options,
        backend,
        extra_device_allocations,
        PlanReadback::NoReadback,
    )
}

pub(in crate::simulator) fn validate_general_pauli_terms(
    n_qubits: usize,
    terms: &[Vec<(Pauli, usize)>],
    allow_identity: bool,
) -> Result<(), CoreError> {
    if terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "general_pauli_expectations requires at least one term",
        ));
    }
    for term in terms {
        if term.is_empty() && !allow_identity {
            return Err(CoreError::UnsupportedCapability(
                "general_pauli_expectations requires non-identity terms",
            ));
        }
        let mut seen = 0usize;
        for &(_, qubit) in term {
            if qubit >= n_qubits {
                return Err(CoreError::QubitOutOfRange(qubit));
            }
            let mask = qubit_mask(qubit)?;
            if (seen & mask) != 0 {
                return Err(CoreError::UnsupportedCapability(
                    "general_pauli_expectations requires unique qubits within each term",
                ));
            }
            seen |= mask;
        }
    }
    Ok(())
}

fn general_pauli_expectation_from_state(state: &StateVector, term: &[(Pauli, usize)]) -> f64 {
    match state.parts() {
        StateVectorParts::F32 { re, im } => general_pauli_expectation_from_parts(re, im, term),
        StateVectorParts::F64 { re, im } => general_pauli_expectation_from_parts(re, im, term),
    }
}

fn general_pauli_expectation_from_parts<T>(re: &[T], im: &[T], term: &[(Pauli, usize)]) -> f64
where
    T: Copy + Into<f64>,
{
    let mut expectation = CompensatedSum::default();
    for source in 0..re.len() {
        let mut target = source;
        let mut phase_re = 1.0;
        let mut phase_im = 0.0;
        for &(pauli, qubit) in term {
            let bit = (source >> qubit) & 1;
            match pauli {
                Pauli::X => target ^= 1 << qubit,
                Pauli::Y => {
                    target ^= 1 << qubit;
                    let sign = if bit == 0 { 1.0 } else { -1.0 };
                    let next_re = -phase_im * sign;
                    let next_im = phase_re * sign;
                    phase_re = next_re;
                    phase_im = next_im;
                }
                Pauli::Z => {
                    if bit == 1 {
                        phase_re = -phase_re;
                        phase_im = -phase_im;
                    }
                }
            }
        }
        let source_re = re[source].into();
        let source_im = im[source].into();
        let transformed_re = phase_re * source_re - phase_im * source_im;
        let transformed_im = phase_re * source_im + phase_im * source_re;
        let target_re = re[target].into();
        let target_im = im[target].into();
        expectation.add(target_re * transformed_re + target_im * transformed_im);
    }
    expectation.finish()
}

pub(in crate::simulator) fn validate_z_qubits(
    n_qubits: usize,
    z_qubits: &[usize],
    allow_identity: bool,
) -> Result<(), CoreError> {
    if z_qubits.is_empty() && !allow_identity {
        return Err(CoreError::UnsupportedCapability(
            "single_term_z_expectation requires at least one Z qubit",
        ));
    }
    let mut seen = 0usize;
    for &qubit in z_qubits {
        if qubit >= n_qubits {
            return Err(CoreError::QubitOutOfRange(qubit));
        }
        let mask = qubit_mask(qubit)?;
        if (seen & mask) != 0 {
            return Err(CoreError::UnsupportedCapability(
                "single_term_z_expectation requires unique Z qubits",
            ));
        }
        seen |= mask;
    }
    Ok(())
}

pub(in crate::simulator) fn validate_z_terms(
    n_qubits: usize,
    z_qubit_terms: &[Vec<usize>],
    allow_identity: bool,
) -> Result<(), CoreError> {
    if z_qubit_terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "multi_term_z_expectations requires at least one term",
        ));
    }
    for z_qubits in z_qubit_terms {
        validate_z_qubits(n_qubits, z_qubits, allow_identity)?;
    }
    Ok(())
}

/// Validate and normalize the ordered qubit subset used by a marginal
/// probability reduction.  The position of each qubit in `subset` is part of
/// the output contract, so duplicate qubits are rejected rather than silently
/// collapsed.
pub(in crate::simulator) fn validate_marginal_subset(
    n_qubits: usize,
    subset: &[isize],
) -> Result<Vec<usize>, CoreError> {
    let mut seen = 0usize;
    for &raw_qubit in subset {
        let qubit = usize::try_from(raw_qubit).map_err(|_| {
            CoreError::InvalidInput("marginal probability subset qubit index must be non-negative")
        })?;
        if qubit >= n_qubits {
            return Err(CoreError::QubitOutOfRange(qubit));
        }
        let mask = qubit_mask(qubit)?;
        if (seen & mask) != 0 {
            return Err(CoreError::InvalidInput(
                "marginal probability subset requires unique qubits",
            ));
        }
        seen |= mask;
    }
    let mut normalized = try_reserve_vec::<usize>(subset.len())?;
    for &raw_qubit in subset {
        normalized.push(usize::try_from(raw_qubit).map_err(|_| {
            CoreError::InvalidInput("marginal probability subset qubit index must be non-negative")
        })?);
    }
    Ok(normalized)
}

/// Return the number of entries in a marginal probability vector.
pub(in crate::simulator) fn marginal_output_len(subset_len: usize) -> Result<usize, CoreError> {
    let shift = u32::try_from(subset_len).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "marginal output length 1 << subset width",
    })?;
    1usize
        .checked_shl(shift)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "marginal output length 1 << subset width",
        })
}

fn z_expectation_from_state(state: &StateVector, z_qubits: &[usize]) -> f64 {
    match state.parts() {
        StateVectorParts::F32 { re, im } => z_expectation_from_parts_f32(re, im, z_qubits),
        StateVectorParts::F64 { re, im } => z_expectation_from_parts_f64(re, im, z_qubits),
    }
}

pub(in crate::simulator) fn prepared_single_term_z_expectation(
    state: &StateVector,
    z_qubits: &[usize],
) -> Result<PreparedReductionResult, CoreError> {
    let mut values = try_reserve_vec::<f64>(1)?;
    values.push(z_expectation_from_state(state, z_qubits));
    Ok(PreparedReductionResult {
        values,
        host_device_transfer_seconds: 0.0,
        host_device_transfer_bytes: 0,
        reduction_dispatch_count: 0,
        temporary_buffer_bytes: 0,
    })
}

pub(in crate::simulator) fn prepared_multi_term_z_expectations(
    state: &StateVector,
    z_qubit_terms: &[Vec<usize>],
) -> Result<PreparedReductionResult, CoreError> {
    let mut values = try_reserve_vec::<f64>(z_qubit_terms.len())?;
    values.extend(
        z_qubit_terms
            .iter()
            .map(|z_qubits| z_expectation_from_state(state, z_qubits)),
    );
    Ok(PreparedReductionResult {
        values,
        host_device_transfer_seconds: 0.0,
        host_device_transfer_bytes: 0,
        reduction_dispatch_count: 0,
        temporary_buffer_bytes: 0,
    })
}

pub(in crate::simulator) fn prepared_general_pauli_expectations(
    state: &StateVector,
    terms: &[Vec<(Pauli, usize)>],
) -> Result<PreparedReductionResult, CoreError> {
    let mut values = try_reserve_vec::<f64>(terms.len())?;
    values.extend(
        terms
            .iter()
            .map(|term| general_pauli_expectation_from_state(state, term)),
    );
    Ok(PreparedReductionResult {
        values,
        host_device_transfer_seconds: 0.0,
        host_device_transfer_bytes: 0,
        reduction_dispatch_count: 0,
        temporary_buffer_bytes: 0,
    })
}

pub(in crate::simulator) fn prepared_marginal_probabilities(
    state: &StateVector,
    subset: &[usize],
) -> Result<PreparedReductionResult, CoreError> {
    let output_len = marginal_output_len(subset.len())?;
    let mut values = try_reserve_vec::<f64>(output_len)?;
    values.resize(output_len, 0.0);
    if subset.is_empty() {
        values[0] = 1.0;
        return Ok(PreparedReductionResult {
            values,
            host_device_transfer_seconds: 0.0,
            host_device_transfer_bytes: 0,
            reduction_dispatch_count: 0,
            temporary_buffer_bytes: 0,
        });
    }
    match state.parts() {
        StateVectorParts::F32 { re, im } => {
            marginal_probabilities_from_parts(re, im, subset, &mut values)
        }
        StateVectorParts::F64 { re, im } => {
            marginal_probabilities_from_parts(re, im, subset, &mut values)
        }
    }
    Ok(PreparedReductionResult {
        values,
        host_device_transfer_seconds: 0.0,
        host_device_transfer_bytes: 0,
        reduction_dispatch_count: 0,
        temporary_buffer_bytes: 0,
    })
}

fn marginal_probabilities_from_parts<T>(re: &[T], im: &[T], subset: &[usize], values: &mut [f64])
where
    T: Copy + Into<f64>,
{
    for (index, (re, im)) in re.iter().zip(im).enumerate() {
        let mut outcome = 0usize;
        for (position, qubit) in subset.iter().copied().enumerate() {
            outcome |= ((index >> qubit) & 1) << position;
        }
        let re = (*re).into();
        let im = (*im).into();
        let probability = re * re + im * im;
        values[outcome] += probability;
    }
}

fn z_expectation_from_parts_f32(re: &[f32], im: &[f32], z_qubits: &[usize]) -> f64 {
    let mut expectation = CompensatedSum::default();
    for (index, (re, im)) in re.iter().zip(im).enumerate() {
        let probability = f64::from(*re) * f64::from(*re) + f64::from(*im) * f64::from(*im);
        expectation.add(super::kernels::z_parity_sign(index, z_qubits) * probability);
    }
    expectation.finish()
}

fn z_expectation_from_parts_f64(re: &[f64], im: &[f64], z_qubits: &[usize]) -> f64 {
    let mut expectation = CompensatedSum::default();
    for (index, (re, im)) in re.iter().zip(im).enumerate() {
        let probability = re * re + im * im;
        expectation.add(super::kernels::z_parity_sign(index, z_qubits) * probability);
    }
    expectation.finish()
}
