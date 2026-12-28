//! Resource accounting and readback lifetime ownership.
//!
//! Allocation descriptors and lifetime grouping live here so planning and
//! prepared-state code consume one accounting contract instead of rebuilding
//! resource semantics in backend adapters.

use crate::{
    error::CoreError,
    gate::{Gate, MatrixPrecision},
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

pub(super) fn unitary_plane_bytes(arity: usize) -> Result<usize, CoreError> {
    let dim = state_len(arity)?;
    dim.checked_mul(dim)
        .and_then(|elements| elements.checked_mul(size_of::<f32>()))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "unitary matrix bytes",
        })
}

// CUDA retains the logical masks and both u32 lanes while serializing one
// plane at a time. A matrix plane is always larger than a mask lane.
pub(super) fn cuda_unitary_staging_bytes(arity: usize, plane: usize) -> Result<usize, CoreError> {
    arity
        .checked_mul(size_of::<usize>() + 2 * size_of::<u32>())
        .and_then(|masks| masks.checked_add(plane))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA unitary host staging",
        })
}

/// CUDA uploads one gate at a time. Only the offset density pass copies targets.
pub(super) fn cuda_unitary_upload_peak(
    gates: &[Gate],
    target_offset: usize,
) -> Result<usize, CoreError> {
    let mut peak = 0;
    for gate in gates {
        let Gate::UnitaryMatrix(unitary) = gate else {
            continue;
        };
        let arity = unitary.targets().len();
        if arity < 2 {
            continue;
        }
        let plane = unitary_plane_bytes(arity)?;
        let staging = cuda_unitary_staging_bytes(arity, plane)?;
        let shifted = if target_offset == 0 {
            0
        } else {
            std::mem::size_of_val(unitary.targets())
        };
        // Two device planes plus two temporary host planes only for f64 storage.
        let planes = if unitary.precision() == MatrixPrecision::F64 {
            4
        } else {
            2
        };
        let bytes = plane
            .checked_mul(planes)
            .and_then(|bytes| bytes.checked_add(arity.checked_mul(2 * size_of::<u32>())?))
            .and_then(|bytes| bytes.checked_add(staging))
            .and_then(|bytes| bytes.checked_add(shifted))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA unitary upload peak",
            })?;
        peak = peak.max(bytes);
    }
    Ok(peak)
}

/// Native shot kernels use one word for narrow outcomes, two if needed.
/// The last value, not the length of the array, determines its width.
pub(crate) fn measurement_outcome_words(outcome_count: usize) -> usize {
    if u32::try_from(outcome_count.saturating_sub(1)).is_ok() {
        1
    } else {
        2
    }
}

pub(crate) fn checked_metal_shot_elements(
    shots: usize,
    width: usize,
    operation: &'static str,
) -> Result<usize, CoreError> {
    shots
        .checked_mul(width)
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}

/// Checked one-axis dispatch for the native Metal measurement kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MetalShotGrid {
    pub(crate) cubes: u32,
    pub(crate) last_index: usize,
}

impl MetalShotGrid {
    pub(crate) fn checked(
        work: usize,
        cube_units: u32,
        max_cubes_x: u32,
    ) -> Result<Self, CoreError> {
        let units = cube_units as usize;
        if units == 0 {
            return Err(CoreError::BackendExecutionFailed(
                "metal shot workgroup has zero units".to_owned(),
            ));
        }
        let cubes =
            u32::try_from(work.div_ceil(units)).map_err(|_| CoreError::ResourceSizeOverflow {
                operation: "metal shot grid cube count",
            })?;
        if cubes > max_cubes_x {
            return Err(CoreError::UnsupportedCapability(
                "metal shot grid exceeds the device x-axis cube limit",
            ));
        }
        let last_index = if cubes == 0 {
            0
        } else {
            (cubes as usize - 1)
                .checked_mul(units)
                .and_then(|start| start.checked_add(units - 1))
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "metal shot grid last index",
                })?
        };
        Ok(Self { cubes, last_index })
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
    pub(crate) fn validate_measurement_indices(self) -> Result<(), CoreError> {
        if u32::try_from(self.shots.saturating_sub(1)).is_err() {
            return Err(CoreError::UnsupportedCapability(
                "metal shot indices must fit in the u32 measurement RNG domain",
            ));
        }
        Ok(())
    }

    pub(crate) fn classical_descriptor(cbit: usize) -> Result<u32, CoreError> {
        u32::try_from(cbit).map_err(|_| {
            CoreError::UnsupportedCapability("metal measurement classical indices must fit in u32")
        })
    }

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
        shots
            .checked_mul(measurement_outcome_words(max_outcomes))
            .and_then(|v| v.checked_mul(std::mem::size_of::<u32>()))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "metal shot selected outcome bytes",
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

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(2)]
fn metal_measurement_host_descriptor_accepts_exact_u32_domain() {
    let cbit: usize = kani::any();
    let encode = MetalShotLayout::classical_descriptor(cbit);
    let limit = 1u128 << 32;
    if (cbit as u128) < limit {
        assert_eq!(u128::from(encode.unwrap()), cbit as u128);
    } else {
        assert!(matches!(encode, Err(CoreError::UnsupportedCapability(_))));
    }
    kani::cover!(cbit == u32::MAX as usize);
    kani::cover!(cbit == u32::MAX as usize + 1);
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(64)]
fn metal_shot_grid_matches_numerical_cover_at_common_metal_workgroup_widths() {
    let work: usize = kani::any();
    let units = 32u32 << (kani::any::<u8>() & 3);
    let limit: u32 = kani::any();
    let need = (work as u128 + u128::from(units) - 1) / u128::from(units);
    let result = MetalShotGrid::checked(work, units, limit);
    if need > u32::MAX as u128 {
        assert!(matches!(
            result,
            Err(CoreError::ResourceSizeOverflow {
                operation: "metal shot grid cube count"
            })
        ));
    } else if need > limit as u128 {
        assert!(matches!(result, Err(CoreError::UnsupportedCapability(_))));
    } else {
        let grid = result.unwrap();
        assert_eq!(u128::from(grid.cubes), need);
        if work == 0 {
            assert_eq!(grid.last_index, 0);
        } else {
            assert_eq!(grid.last_index as u128 + 1, need * u128::from(units));
            assert!(grid.last_index >= work - 1);
            assert!((grid.last_index as u128) < work as u128 + u128::from(units) - 1);
        }
    }
    kani::cover!(need > u32::MAX as u128);
    kani::cover!(need <= u32::MAX as u128 && need > limit as u128);
    kani::cover!(need == u32::MAX as u128 && limit == u32::MAX);
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(2)]
fn metal_shot_measurement_narrow_lanes_match_last_index_bounds() {
    let shots: usize = kani::any();
    let outcomes: usize = kani::any();
    kani::assume(outcomes > 0);
    let layout = MetalShotLayout {
        shots,
        max_outcomes: outcomes,
        state_len: 1,
        classical_limbs: 1,
        state_row_bytes: 4,
    };
    let rng_fits = (shots as u128) <= 1u128 << 32;
    let narrow = (outcomes as u128) <= 1u128 << 32;
    assert_eq!(layout.validate_measurement_indices().is_ok(), rng_fits);
    assert_eq!(
        measurement_outcome_words(outcomes),
        if narrow { 1 } else { 2 }
    );
    kani::cover!(rng_fits && narrow && shots == (1usize << 32) && outcomes == (1usize << 32));
    kani::cover!(!rng_fits && shots == (1usize << 32) + 1 && outcomes == 1);
    kani::cover!(rng_fits && !narrow && outcomes == (1usize << 32) + 1 && shots == 1);
}

#[cfg(all(test, target_pointer_width = "64"))]
mod metal_shot_geometry_tests {
    use super::{
        checked_metal_shot_elements, measurement_outcome_words, MetalShotGrid, MetalShotLayout,
    };
    use crate::error::CoreError;

    #[test]
    fn metal_grid_checks_padding_narrowing_and_device_limit_without_buffers() {
        let work = u32::MAX as usize;
        assert_eq!(
            MetalShotGrid::checked(work, 96, u32::MAX).ok(),
            Some(MetalShotGrid {
                cubes: 44_739_243,
                last_index: work + 32
            })
        );
        assert_eq!(
            MetalShotGrid::checked(33, 32, 2).ok(),
            Some(MetalShotGrid {
                cubes: 2,
                last_index: 63
            })
        );
        assert!(matches!(
            MetalShotGrid::checked(33, 32, 1),
            Err(CoreError::UnsupportedCapability(_))
        ));
        assert!(matches!(
            MetalShotGrid::checked(work * 32 + 1, 32, u32::MAX),
            Err(CoreError::ResourceSizeOverflow {
                operation: "metal shot grid cube count"
            })
        ));
        assert!(matches!(
            checked_metal_shot_elements(usize::MAX, 2, "test extent"),
            Err(CoreError::ResourceSizeOverflow {
                operation: "test extent"
            })
        ));
    }

    #[test]
    fn metal_measurement_checked_narrow_storage_retains_last_uint32_at_boundary() {
        let limit = 1usize << 32;
        let range = |shots, targets: usize| {
            MetalShotLayout::checked(targets.max(2), 2, shots, targets)
                .and_then(MetalShotLayout::validate_measurement_indices)
        };
        assert!(range(limit, 1).is_ok());
        assert!(range(1, 32).is_ok());
        assert!(matches!(
            range(limit + 1, 1),
            Err(CoreError::UnsupportedCapability(_))
        ));
        assert!(range(1, 33).is_ok());
        assert_eq!(measurement_outcome_words(1 << 32), 1);
        assert_eq!(measurement_outcome_words(1 << 33), 2);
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
