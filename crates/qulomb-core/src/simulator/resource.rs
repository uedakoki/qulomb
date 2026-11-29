//! Resource accounting and readback lifetime ownership.
//!
//! Allocation descriptors and lifetime grouping live here so planning and
//! prepared-state code consume one accounting contract instead of rebuilding
//! resource semantics in backend adapters.

use crate::{
    error::CoreError,
    statevector::{state_len, Precision, ResourceEstimate},
};

use super::dispatch::PlanBackendKind;

/// Host-side plan bookkeeping is tracked separately from GPU buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostAllocationMember {
    CircuitSnapshot(usize),
    LoweredOperations(usize),
    Output(usize),
    ReadbackBytes(usize),
    ReturnedVec(usize),
    UnitaryHostConversionReal(usize),
    UnitaryHostConversionImaginary(usize),
    DiagonalDescriptorsUpload(usize),
    DiagonalPhaseRealUpload(usize),
    DiagonalPhaseImaginaryUpload(usize),
}

/// A concrete Metal buffer allocation retained by an execution plan.
///
/// The variants deliberately model buffers rather than aggregate byte totals:
/// `max_page_size` applies to every individual device allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeviceAllocationMember {
    StateReal(usize),
    StateImaginary(usize),
    FusedScratchReal(usize),
    FusedScratchImaginary(usize),
    Output(usize),
    Contribution(usize),
    PartialCurrent(usize),
    PartialNext(usize),
    UnitaryScratchReal(usize),
    UnitaryScratchImaginary(usize),
    UnitaryMatrixReal(usize),
    UnitaryMatrixImaginary(usize),
    UnitaryTargetMasksLow(usize),
    UnitaryTargetMasksHigh(usize),
    DiagonalDescriptors(usize),
    DiagonalPhaseReal(usize),
    DiagonalPhaseImaginary(usize),
}

impl DeviceAllocationMember {
    pub(crate) const fn bytes(self) -> usize {
        match self {
            Self::StateReal(bytes)
            | Self::StateImaginary(bytes)
            | Self::FusedScratchReal(bytes)
            | Self::FusedScratchImaginary(bytes)
            | Self::Output(bytes)
            | Self::Contribution(bytes)
            | Self::PartialCurrent(bytes)
            | Self::PartialNext(bytes)
            | Self::UnitaryScratchReal(bytes)
            | Self::UnitaryScratchImaginary(bytes)
            | Self::UnitaryMatrixReal(bytes)
            | Self::UnitaryMatrixImaginary(bytes)
            | Self::UnitaryTargetMasksLow(bytes)
            | Self::UnitaryTargetMasksHigh(bytes)
            | Self::DiagonalDescriptors(bytes)
            | Self::DiagonalPhaseReal(bytes)
            | Self::DiagonalPhaseImaginary(bytes) => bytes,
        }
    }
}

impl DeviceAllocationMember {
    fn kind(self) -> u8 {
        match self {
            Self::StateReal(_) => 0,
            Self::StateImaginary(_) => 1,
            Self::FusedScratchReal(_) => 2,
            Self::FusedScratchImaginary(_) => 3,
            Self::Output(_) => 4,
            Self::Contribution(_) => 5,
            Self::PartialCurrent(_) => 6,
            Self::PartialNext(_) => 7,
            Self::UnitaryScratchReal(_) => 8,
            Self::UnitaryScratchImaginary(_) => 9,
            Self::UnitaryMatrixReal(_) => 10,
            Self::UnitaryMatrixImaginary(_) => 11,
            Self::UnitaryTargetMasksLow(_) => 12,
            Self::UnitaryTargetMasksHigh(_) => 13,
            Self::DiagonalDescriptors(_) => 14,
            Self::DiagonalPhaseReal(_) => 15,
            Self::DiagonalPhaseImaginary(_) => 16,
        }
    }
}

/// Checked, device-independent layout for Metal shot execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MetalShotLayout {
    pub(crate) shots: usize,
    pub(crate) state_len: usize,
    pub(crate) classical_limbs: usize,
    pub(crate) max_outcomes: usize,
    pub(crate) state_row_bytes: usize,
}

impl MetalShotLayout {
    pub(crate) fn checked(
        n_qubits: usize,
        n_clbits: usize,
        shots: usize,
        max_measurement_targets: usize,
    ) -> Result<Self, CoreError> {
        let state_len = state_len(n_qubits)?;
        let state_row_bytes = state_len.checked_mul(std::mem::size_of::<f32>()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "metal shot state row bytes",
            },
        )?;
        let classical_limbs = n_clbits
            .checked_add(63)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "metal shot classical limb count",
            })?
            / 64;
        let max_outcomes = 1usize.checked_shl(max_measurement_targets as u32).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "metal shot measurement outcomes",
            },
        )?;
        shots
            .checked_mul(state_row_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "metal shot state backing bytes",
            })?;
        shots
            .checked_mul(classical_limbs)
            .and_then(|v| v.checked_mul(8))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "metal shot classical bytes",
            })?;
        shots
            .checked_mul(max_outcomes)
            .and_then(|v| v.checked_mul(4))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "metal shot probability bytes",
            })?;
        Ok(Self {
            shots,
            state_len,
            classical_limbs,
            max_outcomes,
            state_row_bytes,
        })
    }
}

/// Host materialization that occurs after device execution.  It is part of
/// the plan because the payload coexists with live device handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanReadback {
    NoReadback,
    StateVector,
    /// A device readback whose raw `Bytes` allocation remains live while the
    /// checked payload is copied into the final returned `Vec`.
    Buffer {
        raw_bytes: usize,
        final_vec_bytes: usize,
    },
}

impl PlanReadback {
    /// Describe a readback with its exact raw and returned element layouts.
    pub(crate) fn buffer(
        raw_elements: usize,
        raw_element_bytes: usize,
        final_vec_elements: usize,
        final_vec_element_bytes: usize,
    ) -> Result<Self, CoreError> {
        let raw_bytes =
            raw_elements
                .checked_mul(raw_element_bytes)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "raw readback element count * element bytes",
                })?;
        let final_vec_bytes = final_vec_elements
            .checked_mul(final_vec_element_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "returned Vec element count * element bytes",
            })?;
        Ok(Self::Buffer {
            raw_bytes,
            final_vec_bytes,
        })
    }
}

pub(crate) fn readback_host_lifetime(
    n_qubits: usize,
    precision: Precision,
    readback: PlanReadback,
) -> Result<(usize, usize), CoreError> {
    match readback {
        PlanReadback::NoReadback => Ok((0, 0)),
        PlanReadback::StateVector => {
            let estimate = ResourceEstimate::for_statevector(n_qubits, precision)?;
            Ok((
                estimate.persistent_bytes(),
                estimate.single_allocation_bytes(),
            ))
        }
        PlanReadback::Buffer {
            raw_bytes,
            final_vec_bytes,
        } => Ok((
            raw_bytes
                .checked_add(final_vec_bytes)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "raw readback and returned Vec lifetime sum",
                })?,
            raw_bytes.max(final_vec_bytes),
        )),
    }
}

pub(super) fn validate_extra_device_allocations(
    backend: PlanBackendKind,
    members: &[DeviceAllocationMember],
) -> Result<(), CoreError> {
    let mut seen = 0u32;
    for &member in members {
        if matches!(
            member,
            DeviceAllocationMember::StateReal(_)
                | DeviceAllocationMember::StateImaginary(_)
                | DeviceAllocationMember::FusedScratchReal(_)
                | DeviceAllocationMember::FusedScratchImaginary(_)
                | DeviceAllocationMember::DiagonalDescriptors(_)
                | DeviceAllocationMember::DiagonalPhaseReal(_)
                | DeviceAllocationMember::DiagonalPhaseImaginary(_)
        ) {
            return Err(CoreError::InvalidInput(
                "execution plan extra allocations must not include backend state buffers",
            ));
        }
        if matches!(
            backend,
            PlanBackendKind::CpuDirect | PlanBackendKind::CpuSequential
        ) && !matches!(member, DeviceAllocationMember::Output(_))
        {
            return Err(CoreError::InvalidInput(
                "CPU execution plans accept only host output allocations",
            ));
        }
        // Outputs are concrete, independently-live payloads and may occur
        // more than once.  Every other helper/state buffer has one runtime
        // role and therefore must be unique.
        if matches!(member, DeviceAllocationMember::Output(_)) {
            continue;
        }
        let bit = 1u32 << member.kind();
        if seen & bit != 0 {
            return Err(CoreError::InvalidInput(
                "execution plan device allocation members must be unique",
            ));
        }
        seen |= bit;
    }
    Ok(())
}

pub(crate) fn device_lifetime_groups(
    members: &[DeviceAllocationMember],
) -> Result<(usize, usize, usize, (usize, usize)), CoreError> {
    let mut state = 0usize;
    let mut scratch = 0usize;
    let mut output = 0usize;
    let mut contribution = 0usize;
    let mut current = None;
    let mut reduction_peak = (0usize, 0usize);
    for member in members {
        match *member {
            DeviceAllocationMember::StateReal(bytes)
            | DeviceAllocationMember::StateImaginary(bytes) => {
                state = state
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "device state lifetime sum",
                    })?
            }
            DeviceAllocationMember::FusedScratchReal(bytes)
            | DeviceAllocationMember::FusedScratchImaginary(bytes) => {
                scratch = scratch
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "device scratch lifetime sum",
                    })?
            }
            DeviceAllocationMember::Output(bytes) => {
                output = output
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "device output lifetime sum",
                    })?
            }
            DeviceAllocationMember::Contribution(bytes) => {
                contribution =
                    contribution
                        .checked_add(bytes)
                        .ok_or(CoreError::ResourceSizeOverflow {
                            operation: "device contribution lifetime sum",
                        })?
            }
            DeviceAllocationMember::PartialCurrent(bytes) => {
                current = Some(bytes);
                reduction_peak = (
                    contribution
                        .checked_add(bytes)
                        .ok_or(CoreError::ResourceSizeOverflow {
                            operation: "reduction contribution/current lifetime sum",
                        })?,
                    contribution.max(bytes),
                );
            }
            DeviceAllocationMember::PartialNext(bytes) => {
                let prior = current.unwrap_or(0);
                let sum = prior
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "reduction partial lifetime sum",
                    })?;
                reduction_peak.0 = reduction_peak.0.max(sum);
                reduction_peak.1 = reduction_peak.1.max(prior.max(bytes));
                current = Some(bytes);
            }
            DeviceAllocationMember::UnitaryScratchReal(bytes)
            | DeviceAllocationMember::UnitaryScratchImaginary(bytes)
            | DeviceAllocationMember::UnitaryMatrixReal(bytes)
            | DeviceAllocationMember::UnitaryMatrixImaginary(bytes)
            | DeviceAllocationMember::UnitaryTargetMasksLow(bytes)
            | DeviceAllocationMember::UnitaryTargetMasksHigh(bytes)
            | DeviceAllocationMember::DiagonalDescriptors(bytes)
            | DeviceAllocationMember::DiagonalPhaseReal(bytes)
            | DeviceAllocationMember::DiagonalPhaseImaginary(bytes) => {
                scratch = scratch
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "unitary scratch lifetime sum",
                    })?;
            }
        }
    }
    if current.is_none() {
        reduction_peak = (contribution, contribution);
    }
    Ok((state, scratch, output, reduction_peak))
}
