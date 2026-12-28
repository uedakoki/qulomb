//! CPU expectation and marginal-probability reductions.
//!
//! This module validates inputs and dispatches `CubeCL` CPU reductions. It
//! consumes the common execution plan and prepared-state result boundary;
//! state preparation and gate application remain owned by the CPU execution
//! and kernel modules.

use crate::{
    circuit::Circuit,
    error::CoreError,
    kernels::{
        pauli_expectation::cpu_pauli_expectations_kernel,
        probability::{cpu_marginal_probabilities_kernel, probabilities_kernel},
    },
    simulator::runtime::{
        catch_stage, gate_grid, host,
        pauli::{pauli_masks, z_qubit_parity_mask},
        LifecycleStage,
    },
    statevector::{
        qubit_mask, split_logical_index, try_reserve_vec, Precision, StateVector, StateVectorParts,
    },
};

use super::super::{ExecutionPlan, Pauli, PlanBackendKind, PreparedReductionResult};
use super::{execute_plan, InitialState, RunOptions};
use cubecl::{
    prelude::{AddressType, BufferArg, Client, CubeCount, CubeDim, CubeElement, Float},
    server::Handle,
};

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
    let plan = reduction_plan(circuit, options, 1, true)?;
    let state = execute_plan(&plan)?;
    z_expectation_from_state(&state, z_qubits)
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
    validate_z_terms(circuit.n_qubits(), z_qubit_terms, false)?;
    let plan = reduction_plan(circuit, options, z_qubit_terms.len(), false)?;
    let mut expectations = try_reserve_vec::<f64>(z_qubit_terms.len())?;
    let state = execute_plan(&plan)?;
    z_expectations(&state, z_qubit_terms, &mut expectations)?;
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
    let plan = reduction_plan(circuit, options, terms.len(), false)?;
    let mut expectations = try_reserve_vec::<f64>(terms.len())?;
    let state = execute_plan(&plan)?;
    pauli_expectations(&state, terms, &mut expectations)?;
    Ok(expectations)
}

fn reduction_plan<'a>(
    circuit: &Circuit,
    options: RunOptions<'a>,
    terms: usize,
    scalar: bool,
) -> Result<ExecutionPlan<'a>, CoreError> {
    let backend = match (options.precision, scalar) {
        (Precision::F32, _) => PlanBackendKind::CpuSequential,
        (Precision::F64, true) => PlanBackendKind::CpuSequentialF64,
        (Precision::F64, false) => PlanBackendKind::CpuDirect,
    };
    ExecutionPlan::new_cpu_pauli(circuit, options, backend, terms, scalar)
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
        pauli_masks(n_qubits, term)?;
    }
    Ok(())
}

pub(in crate::simulator) fn validate_z_qubits(
    n_qubits: usize,
    z_qubits: &[usize],
    allow_identity: bool,
) -> Result<(), CoreError> {
    z_qubit_parity_mask(n_qubits, z_qubits, allow_identity).map(|_| ())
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

enum Reduction<'a> {
    Pauli(&'a [u32]),
    Marginal(&'a [usize]),
    Probabilities,
}

fn reduce(
    state: &StateVector,
    operation: Reduction<'_>,
    output: &mut [f64],
) -> Result<(), CoreError> {
    match state.parts() {
        StateVectorParts::F32 { re, im } => reduce_parts(re, im, operation, output),
        StateVectorParts::F64 { re, im } => reduce_parts(re, im, operation, output),
    }
}

fn reduction_grid(count: usize) -> CubeCount {
    CubeCount::new_1d(u32::try_from(count).unwrap_or(u32::MAX))
}

fn reduce_parts<T: Float + CubeElement>(
    re: &[T],
    im: &[T],
    operation: Reduction<'_>,
    values: &mut [f64],
) -> Result<(), CoreError> {
    host::with_client(|client| {
        catch_stage("cpu", LifecycleStage::Launch, || {
            client
                .exclusive(|| reduce_on_client(client, re, im, operation, values))
                .map_err(|error| error.to_string())
        })?
    })
}

fn reduce_on_client<T: Float + CubeElement>(
    client: &Client,
    re: &[T],
    im: &[T],
    operation: Reduction<'_>,
    values: &mut [f64],
) -> Result<(), CoreError> {
    let len = re.len();
    let real = host::upload(client, re)?;
    let imag = host::upload(client, im)?;
    if let Reduction::Marginal(subset) = operation {
        marginal_into::<T>(client, &real, &imag, len, subset, values)?;
        return Ok(());
    }
    let output = host::empty(client, size_of_val(values))?;
    if let Reduction::Pauli(masks) = operation {
        let descriptors = host::upload(client, masks)?;
        // Keep the launch shape stable across term counts for JIT reuse.
        let units = client.properties().hardware.max_units_per_cube as usize;
        // SAFETY: Every validated term contributes five words and one scalar.
        // Its flip mask addresses a partner in the same statevector.
        // In one cube each unit owns a distinct residue class modulo CUBE_DIM.
        // The term bound guards all accesses, including those of surplus units.
        unsafe {
            cpu_pauli_expectations_kernel::launch_unchecked::<T>(
                client,
                CubeCount::new_1d(1),
                CubeDim::new(client, units),
                AddressType::U64,
                BufferArg::from_raw_parts(real, len),
                BufferArg::from_raw_parts(imag, len),
                BufferArg::from_raw_parts(descriptors, masks.len()),
                BufferArg::from_raw_parts(output.clone(), values.len()),
                len,
                values.len(),
            );
        }
    } else {
        let (grid, dim, address) =
            gate_grid(client, len, AddressType::U64).map_err(CoreError::BackendExecutionFailed)?;
        // SAFETY: Both planes and the f64 output contain exactly len elements.
        unsafe {
            probabilities_kernel::launch_unchecked::<T, f64>(
                client,
                grid,
                dim,
                address,
                BufferArg::from_raw_parts(real, len),
                BufferArg::from_raw_parts(imag, len),
                BufferArg::from_raw_parts(output.clone(), len),
                len,
            );
        }
    }
    host::read_into(client, output, values)
}

pub(super) fn marginal_into<T: Float + CubeElement>(
    client: &Client,
    re: &Handle,
    im: &Handle,
    len: usize,
    targets: &[usize],
    values: &mut [f64],
) -> Result<Handle, CoreError> {
    if targets.is_empty() || values.len() != marginal_output_len(targets.len())? {
        return Err(CoreError::InvalidInput("inconsistent marginal dimensions"));
    }
    let mut indices = try_reserve_vec::<u32>(targets.len())?;
    for &target in targets {
        if target >= len.ilog2() as usize {
            return Err(CoreError::QubitOutOfRange(target));
        }
        indices.push(target as u32);
    }
    let subset = host::upload(client, &indices)?;
    let output = host::empty(client, size_of_val(values))?;
    // SAFETY: Both input planes cover len amplitudes. The validated ordered
    // targets select distinct low bits, and there is one scalar per outcome.
    unsafe {
        cpu_marginal_probabilities_kernel::launch_unchecked::<T>(
            client,
            reduction_grid(values.len()),
            CubeDim::new_1d(1),
            AddressType::U64,
            BufferArg::from_raw_parts(re.clone(), len),
            BufferArg::from_raw_parts(im.clone(), len),
            BufferArg::from_raw_parts(subset.clone(), indices.len()),
            BufferArg::from_raw_parts(output.clone(), values.len()),
            len,
            values.len(),
            indices.len(),
        );
    }
    host::read_into(client, output, values)?;
    Ok(subset)
}

pub(in crate::simulator) fn probabilities(state: &StateVector) -> Result<Vec<f64>, CoreError> {
    let mut values = try_reserve_vec::<f64>(state.len())?;
    values.resize(state.len(), 0.0);
    reduce(state, Reduction::Probabilities, &mut values)?;
    Ok(values)
}

fn mask_words((flip, parity, phase): (u64, u64, usize)) -> [u32; 5] {
    let flip = split_logical_index(flip);
    let parity = split_logical_index(parity);
    [flip.low, flip.high, parity.low, parity.high, phase as u32]
}

fn z_expectation_from_state(state: &StateVector, z_qubits: &[usize]) -> Result<f64, CoreError> {
    let mask = z_qubit_parity_mask(state.len().ilog2() as usize, z_qubits, true)?;
    let mut value = [0.0];
    reduce(
        state,
        Reduction::Pauli(&mask_words((0, mask, 0))),
        &mut value,
    )?;
    Ok(value[0])
}

fn expectation_batch(
    state: &StateVector,
    masks: impl ExactSizeIterator<Item = Result<(u64, u64, usize), CoreError>>,
    values: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let count = masks.len();
    let mut descriptors = try_reserve_vec::<[u32; 5]>(count)?;
    for mask in masks {
        descriptors.push(mask_words(mask?));
    }
    values.resize(count, 0.0);
    reduce(state, Reduction::Pauli(descriptors.as_flattened()), values)
}

fn z_expectations(
    state: &StateVector,
    terms: &[Vec<usize>],
    values: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let n = state.len().ilog2() as usize;
    expectation_batch(
        state,
        terms
            .iter()
            .map(|term| z_qubit_parity_mask(n, term, true).map(|parity| (0, parity, 0))),
        values,
    )
}

fn pauli_expectations(
    state: &StateVector,
    terms: &[Vec<(Pauli, usize)>],
    values: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let n = state.len().ilog2() as usize;
    expectation_batch(state, terms.iter().map(|term| pauli_masks(n, term)), values)
}

// The fused pass needs only its uploaded descriptors as scratch. State
// planes and the final readback buffer are excluded on all backends.
fn cpu_result<D>(
    values: Vec<f64>,
    descriptors: usize,
) -> Result<PreparedReductionResult, CoreError> {
    let temporary_buffer_bytes =
        descriptors
            .checked_mul(size_of::<D>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CPU reduction descriptor bytes",
            })?;
    Ok(PreparedReductionResult {
        values,
        host_device_transfer_seconds: 0.0,
        host_device_transfer_bytes: 0,
        reduction_dispatch_count: usize::from(descriptors != 0),
        temporary_buffer_bytes,
    })
}

pub(in crate::simulator) fn prepared_single_term_z_expectation(
    state: &StateVector,
    z_qubits: &[usize],
) -> Result<PreparedReductionResult, CoreError> {
    let mut values = try_reserve_vec::<f64>(1)?;
    values.push(z_expectation_from_state(state, z_qubits)?);
    cpu_result::<[u32; 5]>(values, 1)
}

pub(in crate::simulator) fn prepared_multi_term_z_expectations(
    state: &StateVector,
    z_qubit_terms: &[Vec<usize>],
) -> Result<PreparedReductionResult, CoreError> {
    let mut values = try_reserve_vec::<f64>(z_qubit_terms.len())?;
    z_expectations(state, z_qubit_terms, &mut values)?;
    cpu_result::<[u32; 5]>(values, z_qubit_terms.len())
}

pub(in crate::simulator) fn prepared_general_pauli_expectations(
    state: &StateVector,
    terms: &[Vec<(Pauli, usize)>],
) -> Result<PreparedReductionResult, CoreError> {
    let mut values = try_reserve_vec::<f64>(terms.len())?;
    pauli_expectations(state, terms, &mut values)?;
    cpu_result::<[u32; 5]>(values, terms.len())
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
    } else {
        reduce(state, Reduction::Marginal(subset), &mut values)?;
    }
    cpu_result::<u32>(values, subset.len())
}

#[cfg(test)]
mod tests {
    use super::{reduce_parts, Reduction};

    #[test]
    fn ordered_marginals_match_forward_projection_and_keep_tiny_imaginary_mass(
    ) -> Result<(), super::CoreError> {
        let mut re = std::array::from_fn::<_, 32, _>(|i| (i + 1) as f32 / 128.0);
        let mut im = std::array::from_fn::<_, 32, _>(|i| (31 - i) as f32 / 256.0);
        re[19] = 0.0;
        im[19] = 2.0f32.powi(-88);
        let wide_re = re.map(f64::from);
        let wide_im = im.map(f64::from);
        for subset in [&[4, 1, 3][..], &[1], &[1, 0, 2, 4, 3]] {
            let mut expected = vec![0.0; 1 << subset.len()];
            for basis in 0..re.len() {
                let mut outcome = 0;
                for (position, &qubit) in subset.iter().enumerate() {
                    outcome |= ((basis >> qubit) & 1) << position;
                }
                expected[outcome] += wide_re[basis].powi(2) + wide_im[basis].powi(2);
            }
            let mut actual = vec![0.0; expected.len()];
            reduce_parts(&re, &im, Reduction::Marginal(subset), &mut actual)?;
            assert_eq!(actual, expected);
            reduce_parts(&wide_re, &wide_im, Reduction::Marginal(subset), &mut actual)?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }
}
