"""Decode the dedicated CPU call under the active whole-module guards."""

import re
import sys
from pathlib import Path

import admission
import extract_initial_state_handoff as entry
import lower_owned_unitary as owned
from cpu_run_source import matches_cpu_run
from lower_gpu_density import extract, squash


def require(body: str, *parts: str) -> None:
    """Require ordered operands inside a separately pinned active definition."""
    rest = squash(body)
    for part in parts:
        if squash(part) not in rest:
            raise ValueError(f"missing or reordered Dense operand: {part}")
        rest = rest.split(squash(part), 1)[1]


def shared_call(cpu: str, gates: str, rotation: str, single: str, kernel: str) -> str:
    """Check the live CubeCL upload, independently of the captured scalar loop."""
    from lower_action import two_rows

    if not matches_cpu_run(cpu):
        raise ValueError("changed Dense CPU launch or status propagation")
    require(
        extract(cpu, "launch_state"),
        "try_gates(circuit.gates(), &mut |gate| {launch::<F>(client,re,im,len,gate,0)})",
        "while let Some((operation, tail)) = remaining.split_first()",
        "rotation_run(remaining, len)",
        "remaining = tail; match operation {",
        "LoweredOperation::GenericBarrier(barrier) => {"
        "launch::<F>(client,re,im,len,barrier.gate(),0)?}",
    )
    require(
        extract(rotation, "rotation_run"),
        "let (first, rest) = operations.split_first()?; let first = rotation_term(first)?;",
    )
    require(
        extract(rotation, "rotation_term"),
        "let Gate::PauliRotation {targets,paulis,angle,} = barrier.gate() else {return None;};",
    )
    require(
        extract(cpu, "offset"),
        "let index = target.checked_add(target_offset)",
        "Ok(index)",
    )
    require(
        extract(cpu, "launch"),
        "let index = |target| offset(target, target_offset, len);",
        "if let Some((target,matrix)) = gate.single_qubit_matrix_f64() {"
        "return launch_single::<F>(client,re,im,len,index(target)?,matrix);}",
        "if let Some(([a,b],matrix)) = gate.two_qubit_matrix_f64() {"
        "return launch_two::<F>(client,re,im,len,[index(a)?,index(b)?],matrix);}",
        "return launch_unitary::<F>(client,re,im,len,unitary,target_offset)",
    )
    for arity, size, kind, launch, targets in (
        (1, 4, "one", "single", "stride as u32,(stride>>32) as u32,pair_count,"),
        (2, 16, "two", "two", "targets[0] as u32,0,targets[1] as u32,0,len,"),
    ):
        name = kind + "_qubit_matrix_f64"
        getter = admission._named(gates, admission.GATE, f"Gate.{launch}_qubit_matrix_f64")
        order = (
            "unitary.targets()[0]" if arity == 1 else "[unitary.targets()[0],unitary.targets()[1]]"
        )
        require(getter, f"unitary.{name}().map(|matrix|({order},matrix))")
        payload = admission._named(gates, admission.GATE, "ValidatedUnitary." + name)
        require(
            payload,
            f"if self.payload.targets.len() != {arity} {{return None;}}",
            "match &self.payload.matrix {",
            "ValidatedUnitaryMatrix::F32 {re,im} => Some(",
            *(
                f"{p}: <&[f32] as TryInto<[f32;{size}]>>::"
                f"try_into({p}.as_slice()).ok()?.map(f64::from),"
                for p in ("re", "im")
            ),
            "ValidatedUnitaryMatrix::F64 {re,im} => Some(",
            "re:re.as_slice().try_into().ok()?,im:im.as_slice().try_into().ok()?,",
        )
        width = 1 << arity
        params = "".join(f"m{r}{c}_re:F,m{r}{c}_im:F," for r in range(width) for c in range(width))
        indices = (
            "stride_low:u32,stride_high:u32,pair_count:usize,"
            if arity == 1
            else "target0_low:u32,target0_high:u32,target1_low:u32,target1_high:u32,len:usize,"
        )
        require(
            extract(single if arity == 1 else kernel, f"apply_{launch}_qubit_kernel"),
            "re:&mut[F],im:&mut[F]," + indices + params + "){",
        )
        slots = "".join(f"r[{k}],i[{k}]," for k in range(size))
        require(
            extract(cpu, "launch_" + launch),
            "let r = matrix.re.map(F::coefficient); let i = matrix.im.map(F::coefficient);",
            f"apply_{launch}_qubit_kernel::launch_unchecked::<F>(client,count,dim,address,"
            "BufferArg::from_raw_parts(re.clone(),len),BufferArg::from_raw_parts(im.clone(),len),"
            + targets
            + slots
            + ");",
        )
    require(extract(cpu, "launch_single"), "let stride = logical_qubit_mask(target)?;")
    two_rows(kernel)
    cases = []
    for bits, cast in ((32, "value as f32"), (64, "value")):
        require(
            extract(cpu, f"run_f{bits}"),
            f"StateVectorPartsMut::F{bits} {{ re, im }} = state.parts_mut()",
            f"run::<f{bits}>(circuit,re,im,lowered_operations)",
        )
        fuse = "true" if bits == 32 else "false"
        require(
            cpu,
            f"impl Amplitude for f{bits} {{const FUSE_ROTATIONS:bool={fuse};"
            f"fn coefficient(value:f64)->Self{{{cast}}}}}",
        )
        # Widening a finite stored f32 to f64 and back is exact.
        convert = "(if stored64 then narrow else id)" if bits == 32 else "id"
        cases.append(f"  | .f{bits} => (a,b,{convert})")
    return "\n".join(cases)


def call(root: Path, bits: int) -> str:
    """Project the reached getter operands, including the earlier single-target exclusion."""
    gates = (root / admission.GATE).read_text()
    cpu = (root / owned.CPU).read_text()
    p = f"f{bits}"
    suffix = "" if bits == 32 else "_f64"
    one = "one_qubit_matrix" + suffix
    two = "two_qubit_matrix" + suffix
    require(
        extract(cpu, "run_" + p),
        f"StateVectorPartsMut::F{bits} {{ re, im }}",
        "if let Some(operations) = lowered_operations { try_gates(operations, &mut |operation|",
        "LoweredOperation::GenericBarrier(barrier) => {",
        f"apply_gate_{p}(re, im, barrier.gate())?;",
    )
    require(
        extract(cpu, "apply_gate_" + p),
        f"if let Some((target, matrix)) = gate.single_qubit_matrix{suffix}()",
        "return Ok(()); }",
        f"if let Some((targets, matrix)) = gate.{two}() {{",
        f"apply_two_qubit_matrix_{p}(re, im, targets, matrix); return Ok(()); }}",
    )
    require(
        admission._named(gates, admission.GATE, "Gate.single_qubit_matrix" + suffix),
        "if let Self::UnitaryMatrix(unitary) = self {",
        f"return unitary.{one}()",
    )
    require(
        admission._named(gates, admission.GATE, "ValidatedUnitary." + one),
        "if self.payload.targets.len() != 1 { return None; }",
    )
    payload = admission._named(gates, admission.GATE, "ValidatedUnitary." + two)
    require(
        payload, "if self.payload.targets.len() != 2 { return None; }", "match &self.payload.matrix"
    )
    arms = payload.split("ValidatedUnitaryMatrix::")[1:]
    casts = []
    for stored, arm in zip((32, 64), arms, strict=True):
        require(arm, f"F{stored} {{ re, im }} => Some(")
        for plane in ("re", "im"):
            if stored == bits:
                require(arm, f"{plane}: {plane}.as_slice().try_into().ok()?,")
            else:
                cast = "|value| value as f32" if bits == 32 else "f64::from"
                require(
                    arm,
                    f"{plane}: <&[f{stored}] as TryInto<[f{stored}; 16]>>::"
                    f"try_into({plane}.as_slice()).ok()?.map({cast}),",
                )
        casts.append("narrow" if "value as f32" in arm else "id")
    getter = admission._named(gates, admission.GATE, "Gate." + two)
    require(getter, f"Self::UnitaryMatrix(unitary) => unitary.{two}().map(")
    ((i, j),) = re.findall(
        r"\|matrix\|\(\[unitary.targets\(\)\[([01])\],unitary.targets\(\)\[([01])\]\],matrix\)",
        squash(getter),
    )
    require(
        extract(cpu, "apply_two_qubit_matrix_" + p),
        "validated_qubit_mask(targets[0]), validated_qubit_mask(targets[1])",
        "for base in 0..len { if (base & masks[0]) != 0 || (base & masks[1]) != 0 { continue; }",
        "for (slot, index) in indices.iter().enumerate() {",
        "in_re[slot] = re[*index]; in_im[slot] = im[*index]; }",
        "for (row, index) in indices.iter().enumerate() {",
        "let mut out_re = 0.0; let mut out_im = 0.0; for col in 0..4 {",
        "re[*index] = out_re; im[*index] = out_im;",
    )
    a, b = "ab"[int(i)], "ab"[int(j)]
    return f"  | .{p} => ({a}, {b}, if stored64 then {casts[1]} else {casts[0]})"


def main(root: Path, out: Path, dense: Path) -> None:
    """Bind the existing public, initial-array, planner and arithmetic projections."""
    entry.cpu_entry_preflight(root)
    bridge = root / owned.FFI
    require(
        extract((bridge / "simulator.rs").read_text(), "run"),
        "request_bridge::prepare_initial_state(circuit.inner.n_qubits(), self.precision,"
        "initial_state_kind, basis_index, state32, state64,).map_err(to_py_err)?;",
        "core_bridge::run_statevector(self.device, self.precision, &circuit.inner,"
        "&initial_state, true,).and_then(result_bridge::statevector)",
    )
    require(
        extract((bridge / "simulator/core.rs").read_text(), "run_statevector"),
        "RunOptions { precision, initial_state: initial_state.as_borrowed(), };",
        "Device::Cpu => { let state = if gate_fusion { cpu::run_with_options(circuit, options)",
    )
    core = root / owned.CORE
    require(
        extract((core / "circuit.rs").read_text(), "try_snapshot_parts"),
        "Gate::UnitaryMatrix(unitary) => Gate::UnitaryMatrix(unitary.clone())",
    )
    require(
        extract((core / "simulator/plan.rs").read_text().split("impl HostPlan {", 1)[1], "build"),
        "let circuit = source.try_snapshot()?;",
        "plan_operations(&circuit, &CpuDiagonalCapability)?",
        "let lowered = lower_operations(&planned, capability)?;",
        "(PlanBackend::CpuSequential(lowered), planned_storage)",
    )
    require(
        extract((core / "simulator/cpu/execution.rs").read_text(), "run_with_options"),
        "run_with_options_and_fusion(circuit, options, true)",
    )
    pair = root / "verification/pair-index"
    initial = "\n".join(
        (
            entry.lower(root),
            entry._norm_source(root),
            (pair / "InitialStateHandoff.lean").read_text(),
            (pair / "CpuEntryMass.lean").read_text(),
        )
    )
    (out / "NativeCpuOwnedUnitary.lean").write_text(owned._source(root))
    _, gram, reviewed = admission._gram(root, wrong_sign=False)
    if (
        admission._bindings(root, reviewed)
        != (admission.HERE / "admission-source.sha256").read_text()
    ):
        raise ValueError("changed admission source")
    native = (
        "import Std\n"
        + gram
        + admission._two_target_slots(root)
        + admission._generic_representation(root)
    )
    if native != (dense / "admission/NativeUnitaryGram.lean").read_text():
        raise ValueError("different admitted slot projection")
    planner = (root / (owned.CORE + "simulator/fusion/planner.rs")).read_text()
    require(
        extract(planner, "plan_next"),
        "gate: gates[start].clone(),",
        "start + 1,",
        "DiagonalClassification::NotDiagonal => {}",
        "if gates[start].single_qubit_matrix().is_none() {",
        "return Ok(barrier(GenericBarrierReason::NonDiagonalBarrier));",
    )
    require(extract(planner, "gate"), "&self.gate")
    (out / "NativeDenseCall.lean").write_text(
        "import CpuRaw\nimport OwnedRawHost\n" + initial + "\n"
        "def denseCall (p : CpuRaw.Precision) (stored64 : Bool) (a b : Nat)\n"
        "    (narrow : Rat → Rat) : Prod Nat (Prod Nat (Rat → Rat)) :=\n"
        "  match p with\n" + call(root, 32) + "\n" + call(root, 64) + "\n"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
