"""Lower the numerical CUDA shot-width seam; reject unexpected host/error wiring."""

import re
import sys
from pathlib import Path

from lower_mid_measurement import _operand, _section
from lower_shot_schedule import CUDA, SHOTS, _function


def _body(source: str, fn: str) -> str:
    return source.split(f"fn {fn}(", 1)[1].split("\n}", 1)[0]


def _exact(code: str, source: str) -> None:
    _operand(r"\s+".join(map(re.escape, code.split())), source)


def _pins(source: str, *snippets: str) -> None:
    for snippet in snippets:
        _exact(snippet, source)


def _batch_width(root: Path) -> None:
    """Bind both work and operand bounds to the grid actually passed to CubeCL."""
    _pins(
        _function(root, CUDA / "kernels.rs", "wide_geometry"),
        "let needed = checked_shot_cube_count(work, units)?;",
        "let [x, y, z] = checked_wide_static_grid(",
        "let launched = [x, y, z].into_iter().try_fold(units, |total, axis| {",
        "total.checked_mul(axis as usize).ok_or(wide_grid_error())",
        "cuda_address_type(context, work.max(operands).max(launched - 1), &[])",
    )
    _pins(
        _function(root, SHOTS, "run"),
        "let count = capacity.min(shots - start);",
        "let shot_offset = u32::try_from(start).map_err(|_| size_error())?;",
        """
        execute_batch(
            backend, &mut buffers, gates, measurements, layout, count, seed, shot_offset,
        )?;
        """,
        "backend.finish(&buffers.state, &buffers.status, &buffers.classical, count)?;",
        "merge_counts(&mut counts, partial)?; start += count;",
    )
    _pins(
        _function(root, SHOTS, "execute_batch"),
        "let len = shots.checked_mul(state_len).ok_or_else(size_error)?;",
        """
        launch_initialize_shots(
            backend, &buffers.state.real, &buffers.state.imag, &buffers.classical, &buffers.status,
            shots, state_len, classical_words,
        )?;
        """,
        """
        if let Some(tree) = WideTree::checked(shots, outcome_count)? {
            let ordinal = u32::try_from(measurement_ordinal).map_err(|_| size_error())?;
        """,
        """
        .enqueue(backend.client(), &tree, |work, operands| {
            backend.geometry(work, operands)
        })?;
        } else {
        launch_measurement_probabilities(
            backend, state_re, state_im, &buffers.probabilities, &measurement.targets,
            shots, state_len, state_len, target_count, outcome_count,
        )?;
        launch_measurement_sample_write(
            backend, &buffers.probabilities, &buffers.outcomes, &buffers.classical, &buffers.status,
            &measurement.targets, &measurement.cbits, shots, target_count, outcome_count,
            classical_words, seed, shot_offset, measurement_ordinal,
        )?;
        }
        launch_measurement_collapse(
            backend, state_re, state_im, &buffers.outcomes, &buffers.probabilities,
            &measurement.targets, shots, state_len, state_len, target_count, outcome_count,
        )?;
        """,
    )
    for kernel, geometry in (
        ("initialize_shots", "work, work"),
        (
            "measurement_probabilities",
            "work, state_elements .max(target_count) .max(row_stride) .max(state_len) .max(shots),",
        ),
        (
            "measurement_sample_write",
            (
                "shots, probability_elements .max(classical_elements) .max(outcome_elements)"
                " .max(target_count) .max(classical_words) .max(outcome_count),"
            ),
        ),
        (
            "measurement_collapse",
            (
                "work, state_elements .max(probability_elements) .max(outcome_elements)"
                " .max(target_count) .max(state_len) .max(row_stride) .max(shots),"
            ),
        ),
    ):
        launch = _function(root, SHOTS, "launch_" + kernel)
        compact = re.sub(r"\s+", "", launch)
        for actual in (
            f"let (cube_count, cube_dim, address_type) = backend.geometry({geometry})?;",
            f"{kernel}_kernel::launch_unchecked(backend.client(),cube_count,cube_dim,address_type,",
        ):
            _exact(re.sub(r"\s+", "", actual), compact)
    for operation, tail in (
        ("sample_write", "shot_offset, ordinal, outcome_words == 2, );"),
        ("collapse", "shots, row_stride, state_len, target_count, outcome_words == 2, );"),
    ):
        _pins(
            _function(root, SHOTS, "launch_measurement_" + operation),
            "let outcome_words = measurement_outcome_words(outcome_count);",
            "BufferArg::from_raw_parts(outcomes.clone(), outcome_elements),",
            tail,
        )


def _lower(root: Path) -> str:
    core = root / "crates/qulomb-core/src"
    cuda = core / "simulator/runtime/cuda"
    execution = (cuda / "execution.rs").read_text()
    kernels = (cuda / "kernels.rs").read_text()
    resource = (cuda / "resource.rs").read_text()
    plan = _body(execution, "preflight_cuda_shots")
    entry = _body(execution, "run_cuda_shots")
    admitted = _body(execution, "validate_shot_measurement")
    radix = _operand(
        r"let outcome_count = (\d+)usize\.checked_shl\(targets\.len\(\) as u32\)", plan
    )
    word_bias = _operand(
        r"let classical_words = if measurement_count == 0 \{\s*0\s*\} else \{\s*"
        r"n_clbits\s*\.checked_add\((\d+)\)",
        plan,
    )
    limb_bias = _operand(
        r"let classical_limbs = if measurement_count == 0 \{\s*0\s*\} else \{\s*"
        r"n_clbits\s*\.checked_add\((\d+)\)",
        plan,
    )
    word_div = _operand(r'"CUDA classical register word count",\s*\}\)\?\s*/\s*(\d+)', plan)
    limb_div = _operand(r'"CUDA classical register limb count",\s*\}\)\?\s*/\s*(\d+)', plan)
    limit_type = _operand(
        r"if len > (u(?:16|32|64))::MAX as usize \|\| "
        r"indices\.iter\(\)\.any\(\|index\| \*index > \1::MAX as usize\)",
        _body(kernels, "required_address_type"),
    )
    _pins(
        plan,
        """
        Gate::Measurement { targets, cbits } => {
            validate_shot_measurement(n_qubits, n_clbits, targets, cbits)?;
        """,
        "max_outcome_count = max_outcome_count.max(outcome_count);",
        """
        measurements.push(CudaShotMeasurementInput {
            targets: target_values, cbits: cbit_values, target_count: targets.len(),
            outcome_count, descriptor_bytes,
        });
        """,
        """
        Ok(CudaShotLayout {
            state_len, probability_bytes, outcome_bytes, classical_words,
            classical_bytes, classical_limbs, measurements,
            device_measurements, needs_unitary_scratch,
        })
        """,
        "let value = u32::try_from(target).map_err(|_| {",
        "target_values.extend_from_slice(&value.to_le_bytes());",
        "let value = u32::try_from(cbit).map_err(|_| {",
        "cbit_values.extend_from_slice(&value.to_le_bytes());",
        """
        let probability_count = max_outcome_count.max(1);
        let probability_bytes = resource::state_component_bytes(probability_count)?;
        let outcome_bytes =
            measurement_outcome_words(probability_count) * std::mem::size_of::<u32>();
        """,
        """
        let state_len = crate::statevector::state_len(n_qubits)?;
        resource::state_buffers_bytes(state_len)?;
        """,
        """
        if measurement_count != 0 && shots > 0 {
            u32::try_from(shots - 1).map_err(|_| CoreError::ResourceSizeOverflow {
                operation: "CUDA shot RNG index range",
            })?;
        }
        """,
    )
    _pins(
        _body(execution, "upload_measurements"),
        """
        self.device_measurements.push(CudaShotMeasurement {
            targets, cbits, target_count: input.target_count, outcome_count: input.outcome_count,
        });
        """,
    )
    _pins(
        entry,
        """
        let mut layout = preflight_cuda_shots(
            source.n_qubits(), source.n_clbits(), source.gates(), shots, precision,
        )?;
        """,
        """
        let context = dispatch.initialize_client()?;
        preflight_shot_device_allocations(&context, &layout, circuit.gates())?;
        layout.upload_measurements(&context)?;
        let actual_seed = cuda_shot_seed(seed)?;
        """,
        """
        shots::run( &mut backend, circuit.gates(), shots, actual_seed, &layout.device_measurements,
            shots::Layout { state_len: layout.state_len, classical_words: layout.classical_words,
            scratch: layout.needs_unitary_scratch, sparse: false, },
        )
        """,
    )
    _pins(
        _function(root, CUDA / "execution.rs", "geometry"),
        "kernels::wide_geometry(self.context, work, operands)",
    )
    _batch_width(root)
    _pins(
        admitted,
        "if targets.is_empty() || targets.len() != cbits.len() {",
        """
        for (index, (&target, &cbit)) in targets.iter().zip(cbits).enumerate() {
        if targets[..index].contains(&target) || cbits[..index].contains(&cbit) {
        """,
        "validate_target(n_qubits, target)?; if cbit >= n_clbits {",
        """
        if targets.len() >= usize::BITS as usize {
            return Err(CoreError::ResourceSizeOverflow {
                operation: "measurement outcome width",
            });
        }
        Ok(())
        """,
    )
    _pins(
        _body((core / "statevector.rs").read_text(), "state_len"),
        """
        1usize .checked_shl(u32::try_from(n_qubits).unwrap_or(u32::MAX))
        .ok_or(CoreError::QubitCountTooLarge(n_qubits))
        """,
    )
    _pins(
        _body(resource, "state_component_bytes"),
        'checked_device_bytes(len, "CUDA statevector component buffer")',
    )
    _pins(
        _body(resource, "checked_device_bytes"),
        """
        elements .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })
        """,
    )
    _pins(
        _body(resource, "state_buffers_bytes"),
        """
        checked_device_bytes(
            len.checked_mul(2).ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA statevector component count",
            })?,
            "CUDA statevector buffers",
        )
        """,
    )
    _pins(
        _body(resource, "max_allocation_bytes"),
        "usize::try_from(context.client().properties().memory.max_page_size).map_err(|_| {",
    )
    _pins(
        _body(resource, "preflight_allocation"),
        """
        if bytes > limit_bytes {
            return Err(CoreError::ResourceLimitExceeded { requested_bytes: bytes, limit_bytes, });
        }
        Ok(())
        """,
    )
    _pins(
        _body(execution, "preflight_shot_device_allocations"),
        """
        let limit_bytes = resource::max_allocation_bytes(context)?;
        for bytes in [
            resource::state_component_bytes(layout.state_len)?,
            layout.probability_bytes,
            layout.outcome_bytes,
            layout.classical_bytes,
            std::mem::size_of::<u32>(),
        ] { resource::preflight_allocation(bytes, limit_bytes)?; }
        """,
    )
    _pins(
        _body(kernels, "required_address_type"),
        "AddressType::U64 } else { AddressType::U32 }",
    )
    _pins(
        _body(kernels, "cuda_address_type"),
        """
        let address_type = required_address_type(len, indices);
        if context.client().properties().supports_address(address_type) { Ok(address_type) }
        """,
    )
    _pins(
        _body((core / "simulator/resource.rs").read_text(), "measurement_outcome_words"),
        "if u32::try_from(outcome_count.saturating_sub(1)).is_ok() { 1 } else { 2 }",
    )
    _pins(
        _body(kernels, "preflight_shot_grid"),
        "let dim = CubeDim::new(context.client(), work);",
        "checked_shot_cube_count(work, dim.num_elems() as usize).map(|_| ())",
    )
    _pins(
        _body(kernels, "checked_shot_cube_count"),
        "u32::try_from(work.div_ceil(units)).map_err",
        'operation: "CUDA shot grid cube count",',
    )
    _pins(
        _body(execution, "preflight_shot_device_allocations"),
        "kernels::preflight_shot_grid(context, "
        "layout.state_len.max(layout.classical_words).max(1))?;",
        "kernels::preflight_shot_grid(context, layout.state_len)?;",
        "kernels::preflight_shot_grid(context, 1)?;",
        """
        for measurement in &layout.measurements {
            kernels::preflight_shot_grid(context, measurement.outcome_count)?;
        }
        """,
    )
    kernel_source = (core / "kernels/measurement.rs").read_text()
    sample = _section(kernel_source, "measurement_sample_write_kernel")
    collapse = _section(kernel_source, "measurement_collapse_kernel")
    write_shift = _operand(
        r"if wide_outcome \{\s*let wide = u64::cast_from\(selected\);\s*"
        r"outcomes\[shot \* 2usize\] = u32::cast_from\(wide\);\s*"
        r"outcomes\[shot \* 2usize \+ 1usize\] = u32::cast_from\(wide >> (\d+)u64\);",
        sample,
    )
    read_shift = _operand(
        r"let selected = if wide_outcome \{\s*"
        r"let low = u64::cast_from\(outcomes\[shot \* 2usize\]\);\s*"
        r"let high = u64::cast_from\(outcomes\[shot \* 2usize \+ 1usize\]\);\s*"
        r"usize::cast_from\(low \| \(high << (\d+)u64\)\)\s*"
        r"\} else \{\s*outcomes\[shot\] as usize\s*\};",
        collapse,
    )
    _pins(
        collapse,
        """
        let norm = probabilities[shot * (1usize << target_count) + selected];
        if norm > 0.0 && norm - norm == 0.0 {
        """,
    )
    _pins(
        sample,
        """
        let base = shot * outcome_count;
        let mut total = 0.0;
        let mut i = 0usize;
        while i < outcome_count {
            let p = probabilities[base + i];
            if (p < 0.0 || p - p != 0.0) && status[shot] == 0u32 { status[shot] = 1u32; }
            total = total + p;
            i = i + 1usize;
        }
        let total_valid = total > 0.0 && total - total == 0.0;
        if !total_valid && status[shot] == 0u32 { status[shot] = 5u32; }
        """,
    )
    _pins(
        _body((core / "simulator/resource.rs").read_text(), "validate_measurement_indices"),
        """
        if u32::try_from(self.shots.saturating_sub(1)).is_err() {
            return Err(CoreError::UnsupportedCapability(
                "metal shot indices must fit in the u32 measurement RNG domain",
            ));
        }
        Ok(())
        """,
    )
    _pins(
        _body(execution, "cuda_measurement_status_error"),
        "CoreError::BackendExecutionFailed(message.to_owned())",
    )
    _pins(
        _function(root, CUDA / "execution.rs", "finish"),
        """
        let statuses = read_u32_buffer(self.context, status, shots, "CUDA shot status")?;
        if let Some(status_value) = statuses.into_iter().find(|&status| status != 0) {
            return Err(cuda_measurement_status_error(status_value));
        }
        let word_count = shots.checked_mul(self.layout.classical_words).ok_or(
        """,
        """
        let words = read_u32_buffer(
            self.context, classical, word_count, "CUDA shot classical register",
        )?;
        decode_cuda_shot_counts(
            &words, self.layout.classical_words, self.layout.classical_limbs,
        )
        """,
    )
    _pins(
        _body(execution, "read_u32_buffer"),
        "let trim = handle .size_in_used() .checked_sub(expected_bytes as u64)",
        ".read_one(handle.clone().offset_end(trim))",
        "if bytes.len() != expected_bytes {",
    )
    _pins(
        _body(execution, "decode_cuda_shot_counts"),
        """
        for words in words.chunks_exact(classical_words) {
            let mut key = try_reserve_vec::<u64>(classical_limbs)?;
            for limb in 0..classical_limbs {
                let word = limb.checked_mul(2).ok_or(CoreError::ResourceSizeOverflow {
        """,
        "key.push(u64::from(low) | (u64::from(high) << 32));",
    )
    _pins(
        (core / "simulator/plan.rs").read_text(),
        "if max_targets != 0 { layout.validate_measurement_indices()?; }",
    )
    _pins(
        _body((core / "error.rs").read_text(), "code"),
        "Self::ResourceLimitExceeded { .. } => CoreErrorCode::ResourceLimitExceeded,",
        """
        Self::BackendExecutionFailed(_) | Self::CompactNativeCounts(_) => {
            CoreErrorCode::BackendExecutionFailed
        }
        """,
    )
    resource_code = _operand(
        r'Self::ResourceLimitExceeded => "(\w+)"', (core / "error.rs").read_text()
    )
    runtime_code = _operand(
        r'Self::BackendExecutionFailed => "(\w+)"', (core / "error.rs").read_text()
    )
    bridge = root / "crates/qulomb-python/src"
    _pins(
        _body((bridge / "simulator/core.rs").read_text(), "run_shots"),
        "Device::Cuda => qulomb_core::simulator::run_cuda_shots(circuit, shots, precision, seed),",
    )
    _pins(
        _body((bridge / "simulator.rs").read_text(), "run_shots"),
        """
        py.detach(|| {
            core_bridge::run_shots(self.device, self.precision, &circuit.inner, shots, seed)
        })
        .map_err(to_py_err)
        """,
    )
    errors = (bridge / "error.rs").read_text()
    _pins(
        errors,
        """
        CoreError::ResourceLimitExceeded { requested_bytes, limit_bytes, }
            => (Some(*requested_bytes), Some(*limit_bytes)),
        """,
        """
        let code = err.code();
        let error_code = code.as_str();
        """,
        """
        attach_py_error_metadata(
            &py_err, error_code, category, &message_attr, capability_code,
            requested_bytes, limit_bytes,
        );
        """,
    )
    _pins(
        (root / "python/qulomb/simulator.py")
        .read_text()
        .split("    def run_shots(", 1)[1]
        .split("    def _run_trajectory(", 1)[0],
        """
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        try:
            counts: dict[int, int] = {}
        """,
    )
    py_translation = (root / "python/qulomb/_error_translation.py").read_text()
    _pins(
        py_translation,
        """
        requested_bytes = _native_resource_bytes(exc, "requested_bytes")
        limit_bytes = _native_resource_bytes(exc, "limit_bytes")
        raise ExecutionError(
            message, error_code=code, category=category_for_code(code),
            requested_bytes=requested_bytes, limit_bytes=limit_bytes,
        ) from exc
        """,
    )
    return f"""namespace ShotOutcomeWidth
def sourceCudaOutcomes (arity : Nat) := if arity < 64 then some ({radix} * 2^arity) else none
def sourceCudaWords (n : Nat) := (n + {word_bias}) / {word_div}
def sourceCudaLimbs (n : Nat) := (n + {limb_bias}) / {limb_div}
def sourceAddressU64 (len : Nat) (indices : List Nat) :=
  2^{limit_type[1:]} - 1 < len \u2228 \u2203 i \u2208 indices, 2^{limit_type[1:]} - 1 < i
def sourceBatchU64 (work operandExtent lastLane : Nat) :=
  sourceAddressU64 (max (max work operandExtent) lastLane) []
-- Per-row requirements before scaling by active rows and padding the grid.
def sourceShotWidths (stateLen outcomeCount classicalWords targets : Nat) :
    Prop \u00d7 Prop \u00d7 Prop :=
  (sourceAddressU64 (max outcomeCount stateLen) [targets],
    sourceAddressU64 (max (max (max 1 outcomeCount) classicalWords) targets) [],
    sourceAddressU64 stateLen [])
def sourceAllocFits (request limit : Nat) := ¬ limit < request
def sourceMetalShotIndexFits (shots : Nat) := shots - 1 < 2^32
def sourceCudaShotIndexFits (shots : Nat) := shots = 0 \u2228 shots - 1 < 2^32
def sourceOutcomeWords (outcomes : Nat) := if outcomes - 1 < 2^32 then 1 else 2
def sourceWideWrite (value : Nat) := (value % 2^32, (value >>> {write_shift}) % 2^32)
def sourceWideRead (lo hi : Nat) := (lo ||| (hi <<< {read_shift})) % 2^64
def sourceGpuGroups (work units : Nat) :=
  (work + units - 1) / units
def sourceGridFits (work units : Nat) := sourceGpuGroups work units < 2^32
def sourceCudaResourceCode := "{resource_code}"
def sourceCudaShotPreflight (measurements shots : Nat) :=
  measurements = 0 \u2228 sourceCudaShotIndexFits shots
def sourceCudaRuntimeCode := "{runtime_code}"
end ShotOutcomeWidth
"""


def _descriptors(root: Path) -> str:
    """Lower the ordered descriptor occurrences, not device execution."""
    core = root / "crates/qulomb-core/src"
    metal = _body((core / "simulator/metal/sampling.rs").read_text(), "run_shots_with_metrics")
    execution = (core / "simulator/runtime/cuda/execution.rs").read_text()
    cuda = _body(execution, "run_cuda_shots")
    plan = _body(execution, "preflight_cuda_shots")
    planning = (core / "simulator/plan.rs").read_text()
    circuit = (core / "circuit.rs").read_text()
    _pins(
        _body(circuit, "try_snapshot_parts"),
        """
        for gate in source_gates {
            gates.push(match gate {
                Gate::Measurement { targets, cbits } => Gate::Measurement {
                    targets: try_snapshot_vec(targets)?,
                    cbits: try_snapshot_vec(cbits)?,
                },
        """,
    )
    _pins(
        circuit,
        "snapshot.extend_from_slice(values); Ok(snapshot)",
        "let host_plan = Arc::new(HostPlan::build(self, key)?);",
    )
    _pins(
        planning,
        "let circuit = source.try_snapshot()?;",
        "PlanBackendKind::MetalShots => { "
        "(PlanBackend::MetalShots, StorageAllocationSummary::default()) }",
        "let host = circuit.host_plan(host_key)?;",
    )
    _pins(metal, "let plan = ExecutionPlan::new_metal_shots(circuit, shots, precision)?;")
    _pins(cuda, "let circuit = source.try_snapshot()?;", "layout.upload_measurements(&context)?;")
    metal_order = _operand(
        r"for \(&target, &cbit\) in targets\.iter\(\)\.zip\(cbits\)(\.rev\(\))? \{",
        metal,
    )
    cuda_order = _operand(
        r"for &target in targets(\.iter\(\)\.rev\(\))? \{\s*"
        r"let value = u32::try_from\(target\)[\s\S]+?\n\s*"
        r"target_values.extend_from_slice\(&value.to_le_bytes\(\)\);\s*\}",
        plan,
    )
    _pins(
        metal,
        """
        for gate in gates {
            if let Gate::Measurement { targets, cbits } = gate {
        """,
        """
        target_values.push(target as u32);
                cbit_values.push(MetalShotLayout::classical_descriptor(cbit)?);
        """,
        """
        let target_handle = create_buffer(&client, u32::as_bytes(&target_values))?;
        let cbit_handle = create_buffer(&client, u32::as_bytes(&cbit_values))?;
        let outcome_count = 1usize.checked_shl(targets.len() as u32).ok_or(
        """,
        "let gates = plan.circuit().gates();",
        (
            "measurements.push(shots::Measurement { targets: target_handle, cbits:"
            " cbit_handle, target_count: targets.len(), outcome_count, });"
        ),
        "shots::run( &mut backend, gates, shots, actual_seed, &measurements,",
    )
    _pins(
        _body((core / "simulator/resource.rs").read_text(), "classical_descriptor"),
        "u32::try_from(cbit).map_err(|_| { CoreError::UnsupportedCapability(",
    )
    _pins(
        plan,
        """
        for gate in gates {
            match gate {
                Gate::Measurement { targets, cbits } => {
                    validate_shot_measurement(n_qubits, n_clbits, targets, cbits)?;
        """,
        "for &cbit in cbits { let value = u32::try_from(cbit)",
        "cbit_values.extend_from_slice(&value.to_le_bytes());",
    )
    _pins(
        _body(execution, "upload_measurements"),
        "for input in &self.measurements {",
        "context.client().create_from_slice(&input.targets)",
        "context.client().create_from_slice(&input.cbits)",
    )
    _pins(
        cuda,
        (
            "shots::run( &mut backend, circuit.gates(), shots,"
            " actual_seed, &layout.device_measurements,"
        ),
    )
    _pins(
        _function(root, SHOTS, "execute_batch"),
        """
        let mut measurement_ordinal = 0usize;
        for gate in gates {
            if let Gate::Measurement { .. } = gate {
                let measurement = measurements .get(measurement_ordinal) .ok_or_else(size_error)?;
                let target_count = measurement.target_count;
                let outcome_count = measurement.outcome_count;
        """,
        """
        targets: &measurement.targets, cbits: &measurement.cbits, row_stride: state_len,
        state_len, target_count, outcomes: outcome_count,
        classical_words, seed, shot_offset, ordinal, } .enqueue(backend.client(),
        """,
        "measurement_ordinal += 1; } else",
    )
    # Recognized same-grammar alternatives flow into the ordinary typed
    # contract. The remaining whole files must still pass the existing
    # active-route custody; this recognizer is not an alternate authority.
    return f"""namespace ActualShotDescriptors
def metalTargetOrder (targets : List Nat) := {"targets.reverse" if metal_order else "targets"}
def cudaTargetOrder (targets : List Nat) := {"targets.reverse" if cuda_order else "targets"}
end ActualShotDescriptors
"""


if __name__ == "__main__":
    lower = _descriptors if sys.argv[2:] == ["--descriptors"] else _lower
    print(lower(Path(sys.argv[1])))
