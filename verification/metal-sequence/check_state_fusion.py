"""Check CUDA's ordinary fusion selection, stable target fold and handoff."""

import sys
from pathlib import Path

from lower_entry import SIM, ordered
from lower_fusion_assembly import project
from lower_gpu_density import extract

fusion = SIM / "fusion"
planner = (fusion / "planner.rs").read_text()
plan = (SIM / "plan.rs").read_text()
assembly = (fusion / "assembly.rs").read_text()
ordered(
    extract(plan, "build"),
    "if key.backend == PlanBackendKind::CudaDirect && key.fusion",
    "lower_cuda_fused_operations(&circuit)?",
    "Some(lowered)",
)
ordered(
    extract(plan, "lower_cuda_fused_operations"),
    "plan_operations(circuit,&NoDiagonalCapability)?",
    "lower_operations(&planned,LoweringCapability::FusedSingleQubitRun)?",
)
ordered(
    planner,
    "impl DiagonalCapabilityProfile for NoDiagonalCapability {"
    "fn supports_diagonal_gate(&self,_gate:&Gate)->bool{false}",
)
ordered(
    extract(planner, "plan_next"),
    "gate:gates[start].clone()",
    "start+1",
    "DiagonalClassification::Eligible=>{return Ok(barrier("
    "GenericBarrierReason::DiagonalBackendUnsupported));",
    "DiagonalClassification::InventoryUnsupported=>{return Ok(barrier("
    "GenericBarrierReason::DiagonalInventoryUnsupported));",
    "if gates[start].single_qubit_matrix().is_none()",
    "order::span(gates,start,|gate|{diagonal_classification(gate)==DiagonalClassification::NotDiagonal"
    "&&gate.single_qubit_matrix().is_some()})",
    "for gate in &gates[start..end]",
    "let Some((target,_matrix))=gate.single_qubit_matrix()",
    "order::remember(&mut target_order,target);source_gates.push(gate.clone());",
)
order = (fusion / "planner/order.rs").read_text()
ordered(extract(order, "remember"), "if !targets.contains(&target){targets.push(target);}")
ordered(
    extract(order, "span"), "while index<gates.len()&&belongs(&gates[index]){index+=1;}", "index"
)
ordered(
    extract(assembly, "lower_operations"),
    "for operation in planned_operations",
    "LoweringCapability::FusedSingleQubitRun=>{lowered.push(LoweredOperation::FusedSingleQubitRun("
    "assemble_single_qubit_run(run)?,));",
    "lowered.push(LoweredOperation::GenericBarrier(barrier.clone()))",
)
ordered(
    extract(assembly, "assemble_single_qubit_run"),
    "for &target in run.target_order()",
    "order::compose_target(run.source_gates(),target,&Gate::single_qubit_matrix,multiply_single_qubit_matrices,)",
    "target_matrices.push(FusedTargetMatrix{target,matrix});",
)
ordered(
    extract((fusion / "assembly/order.rs").read_text(), "compose_target"),
    "let mut index=0;",
    "let mut composed=None;",
    "while index<gates.len()&&!invalid",
    "match gate_matrix(&gates[index])",
    "if gate_target==target",
    "Some(previous)=>multiply(matrix,previous),None=>matrix,",
    "index+=1;",
)
if project(assembly) != (Path(sys.argv[1]) / "NativeFusionAssembly.lean").read_text():
    raise ValueError("CUDA and the shared stored-product projection differ")
ordered(
    extract((SIM / "runtime/cuda/execution.rs").read_text(), "execute_to_device"),
    "if let Some(operations)=request.fused_operations",
    "let mut remaining = operations;",
    "while let Some((operation, tail)) = remaining.split_first()",
    "if let Some(run) = rotation_run(remaining, len)",
    'catch_stage("cuda", LifecycleStage::Launch, || {'
    "launch_rotation_run(context.client(), &buffers.real, &buffers.imag, len, &run,)})?;",
    "remaining = &remaining[run.count..];",
    "continue;",
    "remaining = tail;",
    "match operation",
    "for target_matrix in run.target_matrices()",
    "kernels::launch_single_qubit("
    "&context,&buffers,len,target_matrix.target,target_matrix.matrix,)",
    "LoweredOperation::GenericBarrier(barrier)",
    "barrier.gate()",
)
