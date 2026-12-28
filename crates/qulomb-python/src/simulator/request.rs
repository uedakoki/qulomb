use numpy::PyReadonlyArray1;
use qulomb_core::{
    device::Device,
    error::CoreError,
    simulator::{cpu::InitialState, Pauli},
    statevector::Precision,
};

#[cfg(feature = "metal")]
use qulomb_core::simulator::metal;

/// Owned core input produced from a typed `NumPy` statevector buffer.
///
/// The public Python facade performs ndarray normalization.  This private
/// bridge only checks the typed, contiguous buffer contract and converts the
/// interleaved `NumPy` complex payload into the core's structure-of-arrays
/// representation once.
pub(super) enum OwnedInitialState {
    Zero,
    Basis(usize),
    F32StateVector { re: Vec<f32>, im: Vec<f32> },
    F64StateVector { re: Vec<f64>, im: Vec<f64> },
}

impl OwnedInitialState {
    pub(super) fn as_borrowed(&self) -> InitialState<'_> {
        match self {
            Self::Zero => InitialState::Zero,
            Self::Basis(index) => InitialState::Basis(*index),
            Self::F32StateVector { re, im } => InitialState::F32StateVector { re, im },
            Self::F64StateVector { re, im } => InitialState::F64StateVector { re, im },
        }
    }
}

pub(super) fn parse_precision(value: &str) -> Result<Precision, CoreError> {
    match value {
        "f32" => Ok(Precision::F32),
        "f64" => Ok(Precision::F64),
        unsupported => Err(CoreError::UnsupportedPrecision(unsupported.to_owned())),
    }
}

pub(super) fn parse_device(value: &str) -> Result<Device, CoreError> {
    match value {
        "cpu" => Ok(Device::Cpu),
        "metal" => Ok(Device::Metal),
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(Device::Vulkan),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Ok(Device::Cuda)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(CoreError::UnsupportedDevice(value.to_owned()))
            }
        }
        unsupported => Err(CoreError::UnsupportedDevice(unsupported.to_owned())),
    }
}

fn try_split_complex32<I>(values: I) -> Result<(Vec<f32>, Vec<f32>), CoreError>
where
    I: ExactSizeIterator<Item = num_complex::Complex32>,
{
    let len = values.len();
    let requested_bytes =
        len.checked_mul(std::mem::size_of::<f32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "initial state length * f32 size",
            })?;
    let mut re = Vec::new();
    re.try_reserve_exact(len)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;
    let mut im = Vec::new();
    im.try_reserve_exact(len)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;
    for value in values {
        re.push(value.re);
        im.push(value.im);
    }
    Ok((re, im))
}

fn try_split_complex64<I>(values: I) -> Result<(Vec<f64>, Vec<f64>), CoreError>
where
    I: ExactSizeIterator<Item = num_complex::Complex64>,
{
    let len = values.len();
    let requested_bytes =
        len.checked_mul(std::mem::size_of::<f64>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "initial state length * f64 size",
            })?;
    let mut re = Vec::new();
    re.try_reserve_exact(len)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;
    let mut im = Vec::new();
    im.try_reserve_exact(len)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;
    for value in values {
        re.push(value.re);
        im.push(value.im);
    }
    Ok((re, im))
}

/// Convert the private initial-state arguments into one typed core request.
pub(super) fn prepare_initial_state(
    n_qubits: usize,
    precision: Precision,
    initial_state_kind: &str,
    basis_index: usize,
    state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
    state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
) -> Result<OwnedInitialState, CoreError> {
    match initial_state_kind {
        "zero" if state32.is_none() && state64.is_none() => Ok(OwnedInitialState::Zero),
        "basis" if state32.is_none() && state64.is_none() => {
            Ok(OwnedInitialState::Basis(basis_index))
        }
        "f32_statevector" if state64.is_none() => {
            let values = state32.ok_or(CoreError::InvalidInput(
                "f32 initial_state requires a complex64 array",
            ))?;
            let values = values.as_array();
            qulomb_core::simulator::validate_interleaved_statevector_f32(
                values.iter().map(|value| (value.re, value.im)),
                n_qubits,
            )?;
            if precision != Precision::F32 {
                return Err(CoreError::UnsupportedCapability(
                    "initial_state dtype must match precision",
                ));
            }
            let (re, im) = try_split_complex32(values.iter().copied())?;
            Ok(OwnedInitialState::F32StateVector { re, im })
        }
        "f64_statevector" if state32.is_none() => {
            let values = state64.ok_or(CoreError::InvalidInput(
                "f64 initial_state requires a complex128 array",
            ))?;
            let values = values.as_array();
            qulomb_core::simulator::validate_interleaved_statevector_f64(
                values.iter().map(|value| (value.re, value.im)),
                n_qubits,
            )?;
            if precision != Precision::F64 {
                return Err(CoreError::UnsupportedCapability(
                    "initial_state dtype must match precision",
                ));
            }
            let (re, im) = try_split_complex64(values.iter().copied())?;
            Ok(OwnedInitialState::F64StateVector { re, im })
        }
        "zero" | "basis" | "f32_statevector" | "f64_statevector" => Err(CoreError::InvalidInput(
            "initial_state payload does not match its kind",
        )),
        _ => Err(CoreError::UnsupportedCapability(
            "unsupported initial_state type",
        )),
    }
}

/// Convert the string labels accepted by the private native reduction bridge.
pub(super) fn parse_pauli_terms(
    terms: Vec<Vec<(String, usize)>>,
) -> Result<Vec<Vec<(Pauli, usize)>>, CoreError> {
    terms
        .into_iter()
        .map(|term| {
            term.into_iter()
                .map(|(pauli, qubit)| {
                    let pauli = match pauli.as_str() {
                        "X" => Pauli::X,
                        "Y" => Pauli::Y,
                        "Z" => Pauli::Z,
                        _ => {
                            return Err(CoreError::UnsupportedCapability(
                                "general_pauli_expectations supports only X, Y, and Z",
                            ));
                        }
                    };
                    Ok((pauli, qubit))
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()
}

#[cfg(feature = "metal")]
pub(super) fn parse_metal_reduction_strategy(
    strategy: &str,
) -> Result<metal::MetalReductionStrategy, CoreError> {
    match strategy {
        "pairwise" => Ok(metal::MetalReductionStrategy::Pairwise),
        "block" => Ok(metal::MetalReductionStrategy::Block),
        "fused_block" => Ok(metal::MetalReductionStrategy::FusedBlock),
        _ => Err(CoreError::UnsupportedCapability(
            "Metal reduction strategy must be pairwise, block, or fused_block",
        )),
    }
}
