"""Use only the shared snapshot and device lemmas required by the GPU plan."""

import hashlib
from pathlib import Path

from check_host_snapshot import CIRCUIT, PLAN, ROOT, _projection, _rust
from lower_entry import CORE, SIM, check_largest_unitary, ordered
from lower_gpu_density import extract

verify = Path(__file__).resolve().parent.parent
stages = _projection(
    _rust(ROOT, CIRCUIT, ("try_snapshot_parts",)),
    _rust(ROOT, CIRCUIT, ("host_plan",)),
    _rust(ROOT, PLAN, ("new_with_readback_and_output_phase_and_fusion",)),
)
circuit = (ROOT / CIRCUIT).read_text()
plan = (ROOT / PLAN).read_text()
dispatch = (SIM / "dispatch.rs").read_text()
resource = (SIM / "resource.rs").read_text()
planner = (SIM / "fusion/planner.rs").read_text()
assembly = (SIM / "fusion/assembly.rs").read_text()
metadata = (SIM / "fusion/metadata.rs").read_text()
ordered(
    extract(circuit, "host_plan"),
    "host_plan_cache.lock()",
    "host_plan.key()==key",
    "return Ok(Arc::clone(host_plan))",
    "HostPlan::build(self,key)?",
    "*cache=Some(Arc::clone(&host_plan))",
)
ordered(
    extract(circuit, "try_snapshot_parts"),
    "let bytes=snapshot_required_bytes(source_gates)?",
    "try_reserve_exact(source_gates.len())",
    "requested_bytes:bytes,",
    "for gate in source_gates",
    "Gate::Pauli{",
    "targets:try_snapshot_vec(targets)?",
    "paulis:try_snapshot_vec(paulis)?",
    "Gate::PauliRotation{",
    "targets:try_snapshot_vec(targets)?",
    "paulis:try_snapshot_vec(paulis)?",
    "controls:try_snapshot_vec(controls)?",
    "Gate::UnitaryMatrix(unitary.clone())",
)
ordered(
    extract(circuit, "gate_snapshot_required_bytes"),
    "checked_snapshot_payload_pair::<usize,Pauli>(targets.len(),paulis.len())",
    "checked_snapshot_payload_bytes::<usize>(controls.len())",
    "_=>Ok(0)",
)
ordered(
    extract((CORE / "statevector.rs").read_text(), "try_reserve_vec"),
    "len.checked_mul(std::mem::size_of::<T>())",
    "try_reserve_exact(len)",
    "requested_bytes:bytes,",
)
ordered(
    extract(dispatch, "run_cuda_f32"),
    "state_len(circuit.n_qubits())?",
    "ValidatedInitialState::validate(options,PlanBackendKind::CudaDirect,len)?",
    "runtime::validate_cuda_f32_gates(circuit.n_qubits(),circuit.gates())?",
    "ExecutionPlan::new_with_readback_and_fusion(",
    "initial_state.materialize(len,Precision::F32)?",
    "runtime::run_cuda_f32(plan.circuit().n_qubits(),re,im,plan.circuit().gates(),",
    "plan.cuda_fused_operations()",
)
ordered(
    extract(plan, "validate_gate_capabilities"),
    "PlanBackendKind::MetalDirect|PlanBackendKind::MetalFused",
    "for gate in circuit.gates()",
    "unitary.validate_f32_execution_coefficients()?",
)
ordered(
    extract(dispatch, "uses_device_allocations"),
    "Self::MetalFused(_)|Self::MetalDirect|Self::MetalShots=>true",
    "Self::CudaDirect=>true",
)
ordered(extract(planner, "plan_operations"), "try_reserve_vec::<PlannedOperation>(gates.len())?")
ordered(
    extract(planner, "plan_next"),
    "try_reserve_vec::<Gate>(end-start)?",
    "try_reserve_vec::<usize>(run_len)?",
    "try_reserve_vec::<Gate>(run_len)?",
)
ordered(
    extract(assembly, "lower_operations"),
    "LoweringCapability::FusedSingleQubitRun=>planned_operations.len()",
    "try_reserve_vec::<LoweredOperation>(lowered_len)?",
)
ordered(
    extract(assembly, "assemble_single_qubit_run"),
    "try_reserve_vec::<FusedTargetMatrix>(run.target_order().len())?",
    "source_gates:run.source_gates().to_vec()",
)
for name, targets in (("planned", "target_order"), ("lowered", "target_matrix")):
    ordered(
        extract(metadata, f"{name}_storage_summary"),
        "storage_bytes(values,",
        "run.gate_storage_bytes()?",
        f"run.{targets}_storage_bytes()?",
        "run.source_gate_storage_bytes()?",
    )
# Reuse the runtime boundary pinned by device admission. Planning has a
# separate catch, before runtime stage classification.
pins = (verify / "device-admission/admission_source.sha256").read_text().splitlines()
for name in ("stage_error", "catch_stage"):
    body = extract((SIM / "runtime.rs").read_text(), name)
    digest = hashlib.sha256(body.encode()).hexdigest()
    if f"{digest}  crates/qulomb-core/src/simulator/runtime.rs:{name}" not in pins:
        raise ValueError(f"device admission runtime boundary changed: {name}")
ordered(
    extract(plan, "lower_cuda_fused_operations"),
    "let requested_bytes = circuit.gates().len().checked_mul(std::mem::size_of::<Gate>())",
    '.ok_or(CoreError::ResourceSizeOverflow {operation: "CUDA fused gate snapshot",})?;',
    "match catch_unwind(AssertUnwindSafe(|| {",
    "let planned = plan_operations(circuit, &NoDiagonalCapability)?;",
    "let planned_storage = planned_storage_summary(&planned)?;",
    "let lowered = lower_operations(&planned, LoweringCapability::FusedSingleQubitRun)?;",
    "Ok((lowered, planned_storage)) })) { Ok(result) => result,",
    "Err(_) => Err(CoreError::ResourceAllocationFailed {requested_bytes,",
)
check_largest_unitary(plan)
ordered(
    extract(plan, "build"),
    "source.try_snapshot()?",
    "planned_storage_summary(&planned)?",
    "lower_operations(&planned,capability)?",
    "if key.backend == PlanBackendKind::CudaDirect && key.fusion {",
    "let (lowered, planned) = lower_cuda_fused_operations(&circuit)?;",
    "planned_storage = planned; Some(lowered) } else { None };",
    "PlanBackend::CudaDirect => cuda_fused_operations.as_ref()"
    ".map(lowered_storage_summary).transpose()?",
    "diagonal_gate_count",
    "checked_mul(7)",
    "checked_mul(4)",
    "run.target_matrices().len()>=2",
    "PlanBackend::CudaDirect=>2",
    "PlanBackend::MetalDirect|PlanBackend::MetalFused(_)=>3",
    "let largest = largest_unitary(&circuit, generic_arity);",
    "if let Some((arity, convert)) = largest {",
    "unitary_plane_bytes(arity)?",
    "checked_mul(size_of::<u32>())",
    "if convert{unitary_conversion_bytes=unitary_matrix_bytes;}",
    "cuda_unitary_staging_bytes(arity,unitary_matrix_bytes)?",
    "2*size_of::<u32>()+size_of::<crate::statevector::LogicalIndexLanes>()",
    "circuit.snapshot_storage_bytes()?",
)
ordered(
    extract(resource, "cuda_unitary_staging_bytes"),
    "size_of::<usize>()+2*size_of::<u32>()",
    "masks.checked_add(plane)",
)
ordered(
    extract(plan, "new_with_readback_and_output_phase_and_fusion"),
    "circuit.host_plan(host_key)?",
    "if unitary_matrix_bytes!=0",
    "ResourceEstimate::for_statevector(",
    "UnitaryScratchReal(",
    "UnitaryScratchImaginary(",
    "UnitaryMatrixReal(",
    "UnitaryMatrixImaginary(",
    "UnitaryTargetMasksLow(",
    "UnitaryTargetMasksHigh(",
    "usize::from(diagonal_gate_count!=0)*3",
    ".checked_add(4)",
    "count.checked_add(unitary_extra)",
    "count.checked_add(diagonal_extra)",
    "try_reserve_vec::<DeviceAllocationMember>(device_allocation_count)?",
    "ResourceEstimate::for_statevector(",
    "usize::from(unitary_conversion_bytes!=0)*2",
    "count.checked_add(2)",
    "count.checked_add(usize::from(diagonal_gate_count!=0)*3)",
    "try_reserve_vec::<HostAllocationMember>(host_allocation_count)?",
    "device_allocations.capacity()",
    "host_allocations.capacity()",
    "host_payload_storage.checked_add(descriptor_storage)",
    "snapshot_bytes.checked_add(planned_storage.total_bytes)",
    "sum.checked_add(lowered_storage.total_bytes)",
    "planner_construction_total.max(plan_host)",
    "device_lifetime_groups(&device_allocations)?",
    "plan_host.checked_add(device_state)",
    "sum.checked_add(scratch)",
    "sum.checked_add(host.unitary_staging_bytes)",
    "let temporary_peak=gate_phase.max(reduction_phase).max(readback_phase).max(cpu_output_phase);",
    "ResourceEstimate::for_statevector_with_lifetime_summaries(",
)

# Trace the getters through the saved host and per-call request separately.
ordered(
    plan,
    "fn circuit(&self)->&Circuit{&self.circuit}",
    "fn cuda_fused_operations(&self)->Option<&[LoweredOperation]>{"
    "self.cuda_fused_operations.as_deref()}",
    "fn circuit(&self)->&Circuit{self.host.circuit()}",
    "fn options(&self)->RunOptions<'a>{self.options}",
    "fn initial_state(&self)->ValidatedInitialState<'a>{self.initial_state}",
    "fn backend(&self)->&PlanBackend{&self.host.backend}",
    "fn cuda_fused_operations(&self)->Option<&[LoweredOperation]>{"
    "self.host.cuda_fused_operations()}",
    "fn device_allocations(&self)->&[DeviceAllocationMember]{&self.device_allocations}",
)
ordered(
    extract(
        (SIM / "metal/execution.rs").read_text(),
        "execute_plan_to_device_with_lifecycle_and_allocation",
    ),
    "let circuit=plan.circuit();",
    "let options=plan.options();",
    "state_len(circuit.n_qubits())?",
    "preflight_execution_buffers(plan,len,limits)?",
    "plan.initial_state().materialize(len,options.precision)?",
    "plan.device_allocations()",
    "UnitaryScratchReal",
    "plan.device_allocations()",
    "UnitaryScratchImaginary",
    "if let PlanBackend::MetalFused(operations)=plan.backend()",
    "let mut remaining = operations.as_slice();",
    "while let Some((operation, tail)) = remaining.split_first()",
    "if let Some(run) = rotation_run(remaining, len)",
    "launch_rotation_run(&client, &re_handle, &im_handle, len, &run)?;",
    "remaining = &remaining[run.count..];",
    "continue;",
    "remaining = tail;",
    "match operation",
    "matches!(plan.backend(),PlanBackend::MetalDirect)",
    "for gate in circuit.gates()",
)
ordered(
    extract((SIM / "metal/resource.rs").read_text(), "preflight_execution_buffers"),
    "for member in plan.device_allocations(){preflight_allocation(member.bytes(),limits)?;",
)

host = (verify / "pair-index/HostSnapshot.lean").read_text()
device = (verify / "device-admission/Resources.lean").read_text()
# Reuse copies and dispatch already imported by the normal Metal execution.
print("import StateFusion\nnamespace GateCache\nopen _root_.HostSnapshot _root_.DeviceResources")
print(stages)
print("namespace HostSnapshot")
print(host[host.index("def reservePlanes") : host.index("#print axioms")])
print("end HostSnapshot\nopen GateCache.HostSnapshot")
print("def sourcePeak (g r b c : Nat) := max (max (max g r) b) c")
print(device[device.index("structure Demand") : device.index("-- Characterize the least")])
print(device[device.index("theorem first_refusal") : device.index("theorem vulkan_requests")])
print("end GateCache")
