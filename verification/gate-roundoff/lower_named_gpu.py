# ruff: noqa: RUF001  # Lean uses the multiplication symbol in type syntax.
"""Project the raw named-angle callers, not the GPU compiler or the driver."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract, squash
from lower_rotation_stage import check_entry

CORE = "crates/qulomb-core/src/"
SIM = CORE + "simulator/"


def check_gpu_entry(root: Path) -> None:
    """Reuse exact current source receipts; no historical file exemptions."""
    checks = {
        "raw-gpu-geometry/admission.sha256": (
            SIM + "mod.rs",
            SIM + "plan.rs",
            SIM + "metal.rs",
            SIM + "metal/dispatch.rs",
            SIM + "metal/execution.rs",
            SIM + "runtime/rotation.rs",
            SIM + "runtime.rs",
            SIM + "runtime/cuda.rs",
            SIM + "runtime/cuda/execution.rs",
            SIM + "runtime/cuda/kernels.rs",
            CORE + "kernels/diagonal.rs",
            CORE + "statevector.rs",
        ),
        "gate-roundoff/fusion-assembly-source.sha256": (
            SIM + "fusion.rs",
            SIM + "fusion/planner.rs",
            SIM + "fusion/planner/order.rs",
            SIM + "fusion/assembly.rs",
            SIM + "fusion/assembly/order.rs",
        ),
        "pauli-egress/sources.sha256": (
            CORE + "lib.rs",
            CORE + "kernels/mod.rs",
            SIM + "dispatch.rs",
            "crates/qulomb-python/src/simulator.rs",
            "crates/qulomb-python/src/simulator/core.rs",
            "python/qulomb/simulator.py",
        ),
        "measurement-source/terminal_source.sha256": (
            "crates/qulomb-python/src/simulator/result.rs",
        ),
    }
    for manifest, files in checks.items():
        rows = [
            line.split() for line in (root / "verification" / manifest).read_text().splitlines()
        ]
        for file in files:
            (expected,) = [row[0] for row in rows if row[1:2] == [file] and row[2:] in ([], ["*"])]
            if sha256((root / file).read_bytes()).hexdigest() != expected:
                raise ValueError(f"changed named-angle source custody: {file}")


def require_body(root: Path, file: str, name: str, *parts: str) -> None:
    """Require the unique reviewed call shape inside its pinned live definition."""
    body = squash(extract((root / file).read_text(), name))
    if any(body.count(part) != 1 for part in parts):
        raise ValueError(f"unreviewed named-angle route: {file}:{name}")


def selected_slots(source: str) -> str:
    """Emit signed real/imaginary slots for the actual one-target descriptor."""
    body = squash(extract(source, "encode_diagonal_gate")).partition("{")[2]
    head = (
        "letone=(1.0,0.0);let(kind,selector0,selector1,condition,phases)="
        "ifletSome((target,matrix))=gate.single_qubit_matrix_f64(){"
        "(0,logical_qubit_mask(target)?,0,0,["
    )
    close = "one,one,],)}else"
    match = re.search(
        re.escape(head)
        + r"\((-?)matrix\.(re|im)\[([0-3])\],(-?)matrix\.(re|im)\[([0-3])\]\),"
        + r"\((-?)matrix\.(re|im)\[([0-3])\],(-?)matrix\.(re|im)\[([0-3])\]\),"
        + re.escape(close),
        body,
    )
    if not match:
        raise ValueError("unreviewed Metal one-target diagonal descriptor")
    signs = iter(match.groups())
    cells = [
        f"{sign}(planes.{1 if plane == 're' else 2}[{index}]?.getD 0)"
        for sign, plane, index in zip(signs, signs, signs, strict=True)
    ]
    return (
        "def metalSelected (planes : List Rat × List Rat) (high : Bool) : Rat × Rat :=\n"
        f"  if high then ({cells[2]}, {cells[3]}) else ({cells[0]}, {cells[1]})\n"
    )


def project(root: Path) -> str:
    """Call only from the existing pinned verifier, never on unchecked active files."""
    m = SIM + "metal/dispatch.rs"
    c = SIM + "runtime/cuda/kernels.rs"
    # These whole files are checked before projection. Follow the live module
    # and the imported launch, not just a separate file with the right name.
    for file, binding in (
        (CORE + "lib.rs", "pubmodkernels;"),
        (CORE + "lib.rs", "pubmodstatevector;"),
        (CORE + "kernels/mod.rs", "pubmoddiagonal;"),
        (m, "diagonal::apply_diagonal_run_kernel,"),
        (m, "pub(super)usecrate::kernels::diagonal::encode_diagonal_gate;"),
    ):
        if squash((root / file).read_text()).count(binding) != 1:
            raise ValueError(f"unreviewed active diagonal binding: {file}:{binding}")
    require_body(
        root,
        m,
        "launch_diagonal_run",
        "apply_diagonal_run_kernel::launch_unchecked::<f32>(client,cube_count,cube_dim,address_type,"
        "BufferArg::from_raw_parts(re_handle.clone(),len),"
        "BufferArg::from_raw_parts(im_handle.clone(),len),"
        "BufferArg::from_raw_parts(payload.descriptors.clone(),payload.descriptor_len),"
        "BufferArg::from_raw_parts(payload.phase_re.clone(),payload.phase_len),"
        "BufferArg::from_raw_parts(payload.phase_im.clone(),payload.phase_len),"
        "len,run_start,run_gate_count,);",
    )
    getter = "ifletSome((target,matrix))=gate.single_qubit_matrix(){"
    for file, method, edge in (
        (m, "launch_gate_with_offset", "client,re_handle,im_handle"),
        (c, "launch_gate", "context,buffers"),
    ):
        require_body(
            root,
            file,
            method,
            getter + f"returnlaunch_single_qubit({edge},len,"
            "offset_qubit(target,target_offset)?,matrix,);}",
        )
        require_body(
            root,
            file,
            "launch_single_qubit",
            "let[r00,i00,r01,i01,r10,i10,r11,i11]=matrix.kernel_entries();",
        )
    require_body(
        root,
        m,
        "launch_gate",
        "launch_gate_with_offset(client,re_handle,im_handle,len,gate,0,unitary_scratch)",
    )
    require_body(
        root,
        c,
        "execute_prepared_gate",
        "execute_prepared_gate_with_offset(context,buffers,len,gate,0,scratch)",
    )
    require_body(
        root,
        c,
        "execute_prepared_gate_with_offset",
        'catch_stage("cuda",LifecycleStage::Launch,||{'
        "launch_gate(context,buffers,len,gate,target_offset,scratch,resources.as_ref(),)})",
    )
    require_body(
        root,
        SIM + "metal/execution.rs",
        "run_with_options_and_metrics_inner",
        "sync_client(&execution.client,&[&execution.re_handle,&execution.im_handle],)?;",
        "letre=read_buffer(&execution.client,execution.re_handle)?;"
        "letim=read_buffer(&execution.client,execution.im_handle)?;",
        "state_re.copy_from_slice(re);state_im.copy_from_slice(im);Ok(MetalRunResult{state,",
    )
    cuda = SIM + "runtime/cuda/execution.rs"
    require_body(
        root,
        cuda,
        "execute_to_device",
        "sync_client(&context,&[&buffers.real,&buffers.imag])?;"
        "Ok(PreparedCudaState{context,buffers,len,})",
    )
    require_body(
        root,
        cuda,
        "run_f32",
        "letstate=self.execute_to_device(request)?;"
        'readback_state(&state.context,state.buffers,state.len,"CUDAexecution")',
    )
    require_body(
        root,
        cuda,
        "readback_state",
        "letstate=readback_statevector(context,buffers,len,baseline)?;",
    )
    require_body(
        root,
        SIM + "runtime.rs",
        "run_cuda_f32",
        "let(real,imag)=result.observed_statevector().components();"
        "crate::statevector::StateVector::try_from_validated_f32_parts(real,imag)",
    )
    require_body(
        root,
        SIM + "runtime/cuda/execution.rs",
        "readback_statevector",
        "letreal=context.client().read_one(buffers.real.clone())"
        ".map_err(|error|error.to_string())?;"
        "letimag=context.client().read_one(buffers.imag.clone())"
        ".map_err(|error|error.to_string())?;"
        "CudaStatevector::from_readback(&real,&imag,len,baseline)",
    )
    require_body(
        root,
        SIM + "plan.rs",
        "build",
        "PlanBackendKind::MetalFused=>{plan_operations(&circuit,&MetalF32DiagonalCapability)?}",
        "letlowered=lower_operations(&planned,capability)?;",
    )
    require_body(
        root,
        SIM + "plan.rs",
        "lower_cuda_fused_operations",
        "letplanned=plan_operations(circuit,&NoDiagonalCapability)?;",
        "letlowered=lower_operations(&planned,LoweringCapability::FusedSingleQubitRun)?;",
    )
    require_body(
        root,
        SIM + "fusion/planner.rs",
        "diagonal_classification",
        "|Gate::Rz{..}|Gate::U1{..}|Gate::GlobalPhase{..}|Gate::Cz{..}=>DiagonalClassification::Eligible,",
    )
    require_body(
        root,
        SIM + "fusion/assembly.rs",
        "assemble_single_qubit_run",
        "order::compose_target(run.source_gates(),target,&Gate::single_qubit_matrix,"
        "multiply_single_qubit_matrices,)",
        "target_matrices.push(FusedTargetMatrix{target,matrix});",
    )
    require_body(
        root,
        SIM + "fusion/assembly/order.rs",
        "compose_target",
        "matchgate_matrix(&gates[index]){",
        "Some(previous)=>multiply(matrix,previous),None=>matrix,",
    )
    require_body(
        root,
        m,
        "build_diagonal_payload",
        "foroperationinoperations{ifletLoweredOperation::DiagonalRun(run)=operation{"
        "forgateinrun.gates(){encode_diagonal_gate(gate,&mutdescriptors,&mutphase_re,&mutphase_im)?;}}}",
    )
    require_body(
        root,
        SIM + "metal/execution.rs",
        "execute_plan_to_device_with_lifecycle_and_allocation",
        "ifletPlanBackend::MetalFused(operations)=plan.backend(){letmutremaining=operations.as_slice();"
        "whileletSome((operation,tail))=remaining.split_first(){"
        "ifletSome(run)=rotation_run(remaining,len){"
        "launch_rotation_run(&client,&re_handle,&im_handle,len,&run)?;"
        "kernel_dispatch_count+=1;remaining=&remaining[run.count..];continue;}"
        "remaining=tail;matchoperation{",
        "launch_diagonal_run(&client,&re_handle,&im_handle,len,payload,diagonal_gate_offset,"
        "run.gates().len(),)?;",
    )
    require_body(
        root,
        cuda,
        "execute_to_device",
        "ifletSome(operations)=request.fused_operations{letmutremaining=operations;"
        "whileletSome((operation,tail))=remaining.split_first(){"
        "ifletSome(run)=rotation_run(remaining,len){"
        'catch_stage("cuda",LifecycleStage::Launch,||{'
        "launch_rotation_run(context.client(),&buffers.real,&buffers.imag,len,&run,)})?;"
        "remaining=&remaining[run.count..];continue;}"
        "remaining=tail;matchoperation{LoweredOperation::FusedSingleQubitRun(run)=>{"
        "fortarget_matrixinrun.target_matrices(){",
        "kernels::launch_single_qubit(&context,&buffers,len,target_matrix.target,"
        "target_matrix.matrix,)",
    )
    require_body(
        root,
        CORE + "kernels/diagonal.rs",
        "apply_diagonal_run_kernel",
        "letnext_re=phase_re[phase];letnext_im=phase_im[phase];",
        "letproduct_re=accumulated_re*next_re-accumulated_im*next_im;"
        "letproduct_im=accumulated_re*next_im+accumulated_im*next_re;"
        "accumulated_re=product_re;accumulated_im=product_im;",
        "letold_re=re[index];letold_im=im[index];"
        "re[index]=accumulated_re*old_re-accumulated_im*old_im;"
        "im[index]=accumulated_re*old_im+accumulated_im*old_re;",
    )
    require_body(
        root,
        CORE + "kernels/diagonal.rs",
        "encode_diagonal_gate",
        "letconvert=|value:f64|F::from(value).ok_or(",
        "for(re,im)inphases{phase_re.push(convert(re)?);phase_im.push(convert(im)?);}",
    )
    return (
        "import NativeRotationStage\nimport PlanModel\nnamespace ActualGpuNamedAngle\n"
        "def metalDirect (cast : Rat → Rat) (q : Nat) (m : List Rat × List Rat) :=\n"
        "  (q + 0, NativeRotationStage.source32 cast m)\n"
        "def cudaDirect (cast : Rat → Rat) (q : Nat) (m : List Rat × List Rat) :=\n"
        "  (q + 0, NativeRotationStage.source32 cast m)\n"
        + selected_slots((root / CORE / "kernels/diagonal.rs").read_text())
        + """-- Scope groups proven from the audited entries. A barrier is
-- an original two-qubit gate; the selected source is never a new sorted tape.
inductive Command
  | u1 (target : Nat) (angle : Rat)
  | rz (target : Nat) (angle : Rat)
  | rx (target : Nat) (angle : Rat)
  | cnot (control target : Nat)

def policy (metal : Bool) : Command → PlanModel.Family
  | .u1 .. | .rz .. => .eligible metal
  | .rx .. => .notDiagonal true
  | .cnot .. => .notDiagonal false

def optimized (metal : Bool) (source : List Command) := PlanModel.plan (policy metal) source

-- Nominal pre-ABI handoff. The two done buffers, fence, reads and
-- assembly are abstract calls in the observed source order. Backend-specific
-- decode/validation errors remain in publish, after reading both raw buffers.
def finish (work : Except E (H × H)) (fence : H → H → Except E Unit)
    (real imag : H → Except E B) (publish : B → B → Except E V) : Except E V :=
  work.bind fun (re,im) =>
    (fence re im).bind fun _ =>
      (real re).bind fun realRead =>
        (imag im).bind fun imagRead => publish realRead imagRead

end ActualGpuNamedAngle
"""
    )


if __name__ == "__main__":
    root, output = map(Path, sys.argv[1:])
    check_entry(root)
    check_gpu_entry(root)
    (output / "ActualGpuNamedAngle.lean").write_text(project(root))
