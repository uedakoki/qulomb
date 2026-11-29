use qulomb_core::{device::Device, error::CoreError, statevector::Precision};

use crate::{
    circuit::{NativeCircuit, NativeParametricCircuit},
    statevector::NativeStateVector,
};

use super::{core, prepared::NativePreparedState, request::OwnedInitialState, result};

/// Bind one parameter vector into a fresh concrete circuit.
///
/// This private boundary owns parameter-dependent lowering.  Callers must do
/// this before copying an initial state or preparing backend-owned state so an
/// invalid vector cannot create parameter-dependent lifecycle state.
pub(super) fn bind(
    circuit: &NativeParametricCircuit,
    values: &[f64],
) -> Result<NativeCircuit, CoreError> {
    circuit.bind(values)
}

/// Execute a freshly bound circuit through the existing statevector boundary.
///
/// Metrics and Python result materialization remain owned by the shared core
/// and result bridges; this module only joins them to parametric lowering.
pub(super) fn run(
    device: Device,
    precision: Precision,
    circuit: &NativeCircuit,
    initial_state: &OwnedInitialState,
    gate_fusion: bool,
) -> Result<NativeStateVector, CoreError> {
    core::run_statevector(
        device,
        precision,
        &circuit.inner,
        initial_state,
        gate_fusion,
    )
    .and_then(result::statevector)
}

/// Prepare backend-owned state for one freshly bound parameter vector.
pub(super) fn prepare(
    device: Device,
    precision: Precision,
    circuit: &NativeCircuit,
    initial_state: &OwnedInitialState,
    gate_fusion: bool,
) -> Result<NativePreparedState, CoreError> {
    core::prepare_state(
        device,
        precision,
        &circuit.inner,
        initial_state,
        gate_fusion,
    )
    .map(NativePreparedState::new)
}
