"""Project the audited immutable snapshot and warm host-plan source seams."""

import argparse
import json
import os
import re
import runpy
import subprocess
from hashlib import sha256
from pathlib import Path

from extract_host_state_numbers import check_materialization
from extract_initial_state_handoff import _python, _rust, cpu_entry_preflight

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CIRCUIT = "crates/qulomb-core/src/circuit.rs"
PLAN = "crates/qulomb-core/src/simulator/plan.rs"
KEY = "pub(crate) struct HostPlanKey"
FORWARD = "for gate in source_gates {"
REVERSED = "for gate in source_gates.iter().rev() {"
BUILD = "let host_plan = Arc::new(HostPlan::build(self, key)?);"
PUBLISH = "*cache = Some(Arc::clone(&host_plan));"
EARLY_CLEAR = "*cache = None;\n        " + BUILD


def _once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"negative control drifted: {old}")
    return source.replace(old, new)


def _key() -> str:
    source = (ROOT / PLAN).read_text(encoding="utf-8")
    (key,) = re.findall(
        rf"(?m)^#\[derive\(Debug, Clone, Copy, Eq, PartialEq\)\]\n{re.escape(KEY)} \{{[^}}]+}}",
        source,
    )
    return key


def _audit_item(language: str, path: str, selectors: tuple[str, ...]) -> str:
    if language == "rust":
        return _rust(ROOT, path, selectors)
    if language == "python":
        return _python(ROOT, path, selectors)
    if language == "key":
        return _key()
    source = (ROOT / path).read_text(encoding="utf-8")
    if language == "top":
        (name,) = selectors
        (item,) = re.findall(rf"(?ms)^fn {re.escape(name)}\b[^{{]*\{{.*?^}}", source)
        return item
    if language != "binding" or any(source.count(s.replace("~", "\n")) != 1 for s in selectors):
        raise ValueError(f"changed snapshot binding: {path}:{selectors}")
    return "|".join(selectors)


def _check_host_plan() -> None:
    """Check the reached host operands before admitting enclosing source receipts."""
    build = _rust(ROOT, PLAN, ("build",))
    invocation = _rust(ROOT, PLAN, ("new_with_readback_and_output_phase_and_fusion",))
    capability = _rust(ROOT, PLAN, ("validate_gate_capabilities",))
    resource = "crates/qulomb-core/src/simulator/resource.rs"

    def ordered(body: str, *steps: str) -> None:
        code = "".join(body.split())
        for step in steps:
            token = "".join(step.split())
            if code.count(token) != 1:
                raise ValueError(f"missing or ambiguous host-plan step: {step}")
            code = code.split(token, 1)[1]

    ordered(
        capability,
        "if backend != PlanBackendKind::MetalShots && circuit.gates().iter().any(",
        'return Err(CoreError::UnsupportedCapability("measurement requires run_shots",));',
        '#[cfg(feature = "metal")] if matches!(backend, PlanBackendKind::MetalDirect | '
        "PlanBackendKind::MetalFused | PlanBackendKind::MetalShots)",
        "for gate in circuit.gates() { if let Gate::UnitaryMatrix(unitary) = gate { "
        "unitary.validate_f32_execution_coefficients()?;",
    )
    ordered(
        _rust(ROOT, PLAN, ("largest_unitary",)),
        "circuit.gates().iter().filter_map(|gate| match gate {",
        "Gate::UnitaryMatrix(unitary) if unitary.targets().len() >= generic_arity => Some(("
        "unitary.targets().len(), unitary.precision() == MatrixPrecision::F64, )),"
        "_ => None, }).max()",
    )
    ordered(
        build,
        "let circuit = source.try_snapshot()?;",
        "PlanBackendKind::Gpu(_) => { if let Some(capability) = key.lowering {"
        "let planned = plan_operations(&circuit, &CpuDiagonalCapability)?;",
        "PlanBackend::Gpu(Some(lower_operations(&planned, capability)?)), storage,",
        "(PlanBackend::Gpu(None), StorageAllocationSummary::default())",
        "plan_operations(&circuit, &CpuDiagonalCapability)?",
        "let planned_storage = planned_storage_summary(&planned)?;",
        "let lowered = lower_operations(&planned, capability)?;",
        "PlanBackend::CpuSequential(lowered), planned_storage",
        "lowered_storage_summary(ops)?",
        "let generic_arity = match backend { PlanBackend::MetalShots => 1,"
        '#[cfg(feature = "cuda")] PlanBackend::CudaDirect => 2,'
        "PlanBackend::MetalDirect | PlanBackend::MetalFused(_) => 3, _ => usize::MAX, };",
        "let largest = largest_unitary(&circuit, generic_arity);",
        "if let Some((arity, convert)) = largest {",
        "unitary_matrix_bytes = super::resource::unitary_plane_bytes(arity)?;",
        "unitary_target_bytes = arity.checked_mul(size_of::<u32>())",
        "if convert { unitary_conversion_bytes = unitary_matrix_bytes; }",
        "unitary_staging_bytes = match backend {"
        '#[cfg(feature = "cuda")] PlanBackend::CudaDirect => {'
        "super::resource::cuda_unitary_staging_bytes(arity, unitary_matrix_bytes)? }"
        "_ => arity.checked_mul(2 * size_of::<u32>() + "
        "size_of::<crate::statevector::LogicalIndexLanes>(),)",
        "let snapshot_bytes = circuit.snapshot_storage_bytes()?;",
        "Ok(Self { key, circuit, backend,",
        "unitary_conversion_bytes, unitary_staging_bytes, "
        "unitary_matrix_bytes, unitary_target_bytes,",
    )
    ordered(
        _rust(ROOT, resource, ("unitary_plane_bytes", "cuda_unitary_staging_bytes")),
        "let dim = state_len(arity)?;",
        "dim.checked_mul(dim).and_then(|elements| elements.checked_mul(size_of::<f32>()))",
        "arity.checked_mul(size_of::<usize>() + 2 * size_of::<u32>())"
        ".and_then(|masks| masks.checked_add(plane))",
    )
    ordered(
        invocation,
        "let initial_state = ValidatedInitialState::validate(options, backend, len)?;",
        "validate_gate_capabilities(circuit, backend)?;",
        "let host = circuit.host_plan(host_key)?; let circuit = &host.circuit;"
        "let backend = &host.backend;",
        "let unitary_conversion_bytes = host.unitary_conversion_bytes;"
        "let unitary_matrix_bytes = host.unitary_matrix_bytes;"
        "let unitary_target_bytes = host.unitary_target_bytes;"
        "let snapshot_bytes = host.snapshot_bytes;"
        "let unitary_device_allocations = if unitary_matrix_bytes != 0 {"
        "let state_bytes = ResourceEstimate::for_statevector("
        "circuit.n_qubits(), options.precision)?"
        ".single_allocation_bytes();"
        "Some(["
        "DeviceAllocationMember::UnitaryScratchReal(state_bytes),"
        "DeviceAllocationMember::UnitaryScratchImaginary(state_bytes),"
        "DeviceAllocationMember::UnitaryMatrixReal(unitary_matrix_bytes),"
        "DeviceAllocationMember::UnitaryMatrixImaginary(unitary_matrix_bytes),"
        "DeviceAllocationMember::UnitaryTargetMasksLow(unitary_target_bytes),"
        "DeviceAllocationMember::UnitaryTargetMasksHigh(unitary_target_bytes),"
        "]) } else { None };",
        "try_reserve_vec::<DeviceAllocationMember>(device_allocation_count)?;",
        "if let Some(unitary_device_allocations) = unitary_device_allocations {"
        "device_allocations.extend(unitary_device_allocations); }",
        "count.checked_add(usize::from(unitary_conversion_bytes != 0) * 2)",
        "try_reserve_vec::<HostAllocationMember>(host_allocation_count)?;",
        "if unitary_conversion_bytes != 0 {",
        "UnitaryHostConversionReal(unitary_conversion_bytes,)",
        "UnitaryHostConversionImaginary(unitary_conversion_bytes,)",
        "let gate_workspace = match backend {"
        '#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]'
        "PlanBackend::Gpu(_) => host.cpu_gate_scratch.total_bytes, _ => scratch, };",
        "let gate_phase = plan_host.checked_add(device_state)"
        ".and_then(|sum| sum.checked_add(gate_workspace))"
        ".and_then(|sum| sum.checked_add(host.unitary_staging_bytes))",
        "readback_host_lifetime(circuit.n_qubits(), options.precision, readback)?;",
        "Ok(Self { host, options, initial_state, resource_estimate,",
    )


def _check_sources() -> None:
    _check_host_plan()
    cpu_entry_preflight(ROOT)
    owned = runpy.run_path(str(HERE.parent / "heterogeneous-plan-source/lower_owned_unitary.py"))
    owned["_require"](
        ROOT, "../gate-roundoff/rotation-entry.sha256", ["crates/qulomb-core/src/gate.rs"]
    )
    owned["_require"](
        ROOT,
        "../raw-gpu-geometry/admission.sha256",
        ["crates/qulomb-core/src/simulator/resource.rs"],
    )
    check_materialization(ROOT)
    overlap = runpy.run_path(str(HERE.parent / "overlap-handoff/check.py"))
    overlap["_check_error_custody"](ROOT)
    overlap["_require_binding"](ROOT, "qulomb/__init__.py", "circuit", "CircuitBuilder")
    for line in (HERE / "host_snapshot_source.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            expected, language, path, names = line.split(maxsplit=3)
            actual = _audit_item(language, path, tuple(names.split("|")))
            if sha256(actual.encode()).hexdigest() != expected:
                raise ValueError(f"changed snapshot/cache seam: {path}:{names}")


STATE = "crates/qulomb-core/src/statevector.rs"
REAL = "re: try_copy_vec(re)?,"
IMAG = "im: try_copy_vec(im)?,"


def _copy_order(body: str) -> str:
    # Struct fields are evaluated in written order. Keep both names and
    # operands fixed so even an equal-length swap changes the first refusal.
    if body.count(REAL) != 1 or body.count(IMAG) != 1:
        raise ValueError("changed checked CPU plane copies")
    return "[false, true]" if body.index(REAL) < body.index(IMAG) else "[true, false]"


def _owned_planes(width: int) -> str:
    """Compose the validated borrow with the arguments of the checked plane copies."""
    validate, materialize = (_rust(ROOT, PLAN, (name,)) for name in ("validate", "materialize"))
    variant = f"F{width}StateVector"
    ((real, imag),) = re.findall(
        rf"Self::{variant} \{{ re(?:: (re|im))?, im(?:: (re|im))? \}}", validate
    )
    borrowed = {"re": real or "re", "im": imag or "im"}
    ((first, second),) = re.findall(
        rf"Self::{variant} \{{ re, im \}} => "
        rf"StateVector::try_from_validated_f{width}_parts\((re|im), (re|im)\)",
        materialize,
    )
    planes = {"re": "input.1", "im": "input.2"}
    return f"({planes[borrowed[first]]}, {planes[borrowed[second]]})"


def _projection(copy: str, cache: str, invocation: str, f32: str | None = None) -> str:
    if f32 is None:
        f32 = _rust(ROOT, STATE, ("try_from_validated_f32_parts",))
    f64 = _rust(ROOT, STATE, ("try_from_validated_f64_parts",))
    if copy.count(FORWARD) + copy.count(REVERSED) != 1:
        raise ValueError("changed actual snapshot loop")
    if (
        cache.count(BUILD) != 1
        or cache.count(PUBLISH) != 1
        or cache.index(BUILD) > cache.index(PUBLISH)
    ):
        raise ValueError("changed actual successful cache publication")
    checks = (
        ("circuit.validate()?", ".circuit"),
        ("state_len(circuit.n_qubits())?", ".width"),
        ("ValidatedInitialState::validate(options, backend, len)?", ".input"),
        ("validate_gate_capabilities(circuit, backend)?", ".capability"),
        ("validate_extra_device_allocations(backend, extra_device_allocations)?", ".extra"),
    )
    cache_call = "circuit.host_plan(host_key)?"
    if invocation.count(cache_call) != 1 or any(
        invocation.count(call) != 1 or invocation.index(call) > invocation.index(cache_call)
        for call, _ in checks
    ):
        raise ValueError("this invocation must validate before using the cached host")
    order = ", ".join(
        name for _, name in sorted(checks, key=lambda item: invocation.index(item[0]))
    )
    fields = ", ".join(json.dumps(n) for n in re.findall(r"pub\(crate\) (\w+):", _key()))
    readback = re.findall(
        r"\.push\(HostAllocationMember::(?:ReadbackBytes|ReturnedVec)\((raw_bytes|final_vec_bytes)\)\)",
        invocation,
    )
    if len(readback) != 2:
        raise ValueError("the two per-call readback members must be explicit")
    readback_fields = ", ".join(str(name == "raw_bytes").lower() for name in readback)
    return f"""namespace HostSnapshot
inductive Stage where | circuit | width | input | capability | extra
def sourceCopyOrder (wide : Bool) : List Bool :=
  if wide then {_copy_order(f64)} else {_copy_order(f32)}
def sourceOwnedPlanes (wide : Bool) (input : Prod (List A) (List A)) :=
  if wide then {_owned_planes(64)} else {_owned_planes(32)}
def sourceForward := {str(FORWARD in copy).lower()}
def sourceClearsBeforeBuild := {str(EARLY_CLEAR in cache).lower()}
def sourceAdmission : List Stage := [{order}]
def sourceKeyFields : List String := [{fields}]
def sourceReadbackFields : List Bool := [{readback_fields}]
end HostSnapshot
"""


def _check_lean(out: Path) -> None:
    copy = _rust(ROOT, CIRCUIT, ("try_snapshot_parts",))
    cache = _rust(ROOT, CIRCUIT, ("host_plan",))
    invocation = _rust(ROOT, PLAN, ("new_with_readback_and_output_phase_and_fusion",))
    f32 = _rust(ROOT, STATE, ("try_from_validated_f32_parts",))
    gap = "\n                "
    swapped = _once(f32, REAL + gap + IMAG, IMAG + gap + REAL)
    for name, snapshot, slot, request, failure in (
        ("snapshot_cache", copy, cache, invocation, ""),
        ("imaginary_first", copy, cache, invocation, "first_plane_refusal"),
        ("restored", copy, cache, invocation, ""),
        (
            "reverse_snapshot",
            _once(copy, FORWARD, REVERSED),
            cache,
            invocation,
            "source_snapshot_order",
        ),
        (
            "early_cache_clear",
            copy,
            _once(cache, BUILD, EARLY_CLEAR),
            invocation,
            "failed_host_build_keeps_slot",
        ),
        (
            "readback_uses_wrong_size",
            copy,
            cache,
            _once(
                invocation,
                "HostAllocationMember::ReturnedVec(final_vec_bytes)",
                "HostAllocationMember::ReturnedVec(raw_bytes)",
            ),
            "readback_uses_current_sizes",
        ),
    ):
        file = out / f"{name}.lean"
        file.write_text(
            "import Std\n"
            + _projection(snapshot, slot, request, swapped if name == "imaginary_first" else f32)
            + (HERE / "HostSnapshot.lean").read_text()
        )
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", str(file)], capture_output=True, text=True
        )
        file.with_suffix(".log").write_text(result.stdout + result.stderr)
        if failure:
            if not result.returncode or not any(
                failure in line and "sorryAx" in line for line in result.stdout.splitlines()
            ):
                raise ValueError(f"escaped source-linked Lean property: {failure}")
        else:
            result.check_returncode()
            if "sorryAx" in result.stdout:
                raise ValueError("unexpected sorryAx")
    if (out / "snapshot_cache.lean").read_bytes() != (out / "restored.lean").read_bytes():
        raise ValueError("restored plane projection differs from stock")
    print("actual snapshot order, warm checks, first plane refusal and per-call data")


def _check_rust(out: Path) -> None:
    cargo = subprocess.check_output(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "-p",
            "qulomb-core",
            "--lib",
            "--message-format=json",
        ],
        cwd=ROOT,
        text=True,
    )
    (core,) = [
        Path(file)
        for line in cargo.splitlines()
        if (artifact := json.loads(line)).get("reason") == "compiler-artifact"
        and artifact["target"]["name"] == "qulomb_core"
        for file in artifact["filenames"]
        if file.endswith(".rlib")
    ]
    sizes = "\n".join(
        f"fn {name}{_rust(ROOT, CIRCUIT, (name,))}"
        for name in ("checked_snapshot_payload_bytes", "checked_snapshot_payload_pair")
    )
    cache = "fn host_plan" + _rust(ROOT, CIRCUIT, ("host_plan",))
    fixture = (HERE / "host_snapshot_probe.rs.in").read_text().replace("ACTUAL_SIZE", sizes)
    for name, body, negative in (
        ("native_cache", cache, False),
        ("native_early_clear", _once(cache, BUILD, EARLY_CLEAR), True),
    ):
        file = out / f"{name}.rs"
        file.write_text(fixture.replace("ACTUAL_CACHE", body))
        binary = out / name
        subprocess.run(
            [
                "rustc",
                "-Dwarnings",
                "--edition=2024",
                "-L",
                f"dependency={core.parent / 'deps'}",
                "--extern",
                f"qulomb_core={core}",
                str(file),
                "-o",
                str(binary),
            ],
            check=True,
        )
        result = subprocess.run([str(binary.resolve())], capture_output=True, text=True)
        file.with_suffix(".log").write_text(result.stdout + result.stderr)
        if negative:
            if not result.returncode or "same exact old Arc" not in result.stderr:
                raise ValueError("early cache clear escaped the actual critical-section cutout")
        else:
            result.check_returncode()
    print("actual Rust host cache seam, checked width arithmetic and early-clear negative")


VALIDATE_PUSH = "validate_gate(self.n_qubits, self.n_clbits, &gate)?;"
DROP_ON_INVALID = """validate_gate(self.n_qubits, self.n_clbits, &gate).map_err(|error| {
            let _ = self.gates.pop();
            error
        })?;"""


def _binding_projection(body: str) -> str:
    # The pinned match arms preserve all non-angle fields. Decode the
    # operand independently so replacing a live slot reaches the theorem.
    rows = re.findall(r"angle: values\[(\*slot|0)\]", body)
    if len(rows) != 4:
        raise ValueError("expected four native slot reads")
    arms = "\n".join(
        f"  | .{name}, " + ("slot => slot" if index == "*slot" else "_ => 0")
        for name, index in zip(("rx", "ry", "rz", "pauli"), rows, strict=True)
    )
    return f"""inductive Rotation where | rx | ry | rz | pauli
def nativeSlot : Rotation → Nat → Nat
{arms}
"""


def _builder_projection(push: str, walk: str, binding: str) -> str:
    valid = push.count(VALIDATE_PUSH)
    dropped = push.count(DROP_ON_INVALID)
    if (valid, dropped) not in {(1, 0), (0, 1)}:
        raise ValueError("unsupported builder validation branch")
    stages = {
        ".validate": DROP_ON_INVALID if dropped else VALIDATE_PUSH,
        ".len": ".checked_add(1)",
        ".bytes": ".checked_mul(std::mem::size_of::<Gate>())",
        ".reserve": ".try_reserve(",
        ".commit": "self.gates.push(gate);",
    }
    if any(push.count(token) != 1 for token in stages.values()):
        raise ValueError("missing or ambiguous builder effect")
    order = ", ".join(sorted(stages, key=lambda stage: push.index(stages[stage])))
    (reserve,) = re.findall(r"\.try_reserve\((\d+)\)", push)
    return f"""namespace NativeBuilderLifecycle
inductive Stage where | validate | len | bytes | reserve | commit
  deriving DecidableEq
def stages : List Stage := [{order}]
def dropsOnInvalid : Bool := {str(bool(dropped)).lower()}
def additional : Nat := {reserve}
def nativeWalk (gates : List G) : List G := {walk}
{_binding_projection(binding)}end NativeBuilderLifecycle
"""


def _check_builder(out: Path) -> None:
    if not subprocess.check_output(["lean", "--version"], text=True).startswith(
        "Lean (version 4.36.0,"
    ):
        raise ValueError("builder lifecycle requires Lean 4.36.0")
    plan = HERE.parent / "heterogeneous-plan-source"
    owned = runpy.run_path(str(plan / "lower_owned_unitary.py"))
    # Reuse admitted f32/f64 raw wrapper, error and forward GateLoop sources.
    owned["_require"](
        ROOT,
        "../gate-roundoff/rotation-entry.sha256",
        [
            "python/qulomb/__init__.py",
            "python/qulomb/circuit.py",
            CIRCUIT,
            "crates/qulomb-python/src/circuit.rs",
            "crates/qulomb-python/src/lib.rs",
        ],
    )
    # BuilderLifecycle imports OwnedRawHost, not the custom diagonal kernel model.
    owned["_check_host_sources"](ROOT)
    owned["_require"](ROOT, owned["ASSEMBLY"], [owned["CPU"]])
    owned["_write_raw_host"](ROOT, out)
    walk = owned["_driver_order"](ROOT)
    snapshots = _projection(
        _rust(ROOT, CIRCUIT, ("try_snapshot_parts",)),
        _rust(ROOT, CIRCUIT, ("host_plan",)),
        _rust(ROOT, PLAN, ("new_with_readback_and_output_phase_and_fusion",)),
    )
    (out / "BuilderSnapshots.lean").write_text(
        "import Std\n" + snapshots + (HERE / "HostSnapshot.lean").read_text()
    )
    (out / "CircuitOrderSpec.lean").write_bytes((plan / "CircuitOrderSpec.lean").read_bytes())
    (out / "BuilderLifecycle.lean").write_bytes((HERE / "BuilderLifecycle.lean").read_bytes())
    p = _rust(ROOT, CIRCUIT, ("push",))
    # Only this grammar-preserving locality is changed. Run the unchanged
    # ordinary typed specification on it, not a source-pin failure.
    bad = _once(p, VALIDATE_PUSH, DROP_ON_INVALID)
    env = os.environ.copy()
    env["LEAN_NUM_THREADS"] = "1"
    env["LEAN_PATH"] = os.pathsep.join(filter(None, [str(out), env.get("LEAN_PATH")]))
    for unit in ("BuilderSnapshots", "CircuitOrderSpec", "OwnedRawHost"):
        subprocess.run(
            ["lean", "-DwarningAsError=true", "-o", f"{unit}.olean", f"{unit}.lean"],
            cwd=out,
            env=env,
            check=True,
        )
    bind = _rust(ROOT, "crates/qulomb-core/src/parametric.rs", ("bind",))
    wrong_slot = _once(
        bind,
        "paulis: paulis.clone(),\n                    angle: values[*slot]",
        "paulis: paulis.clone(),\n                    angle: values[0]",
    )
    for name, body, binding in (
        ("stock", p, bind),
        ("pop-on-validation-error", bad, bind),
        ("wrong-slot", p, wrong_slot),
        ("restored", p, bind),
    ):
        source = _builder_projection(body, walk, binding)
        (out / f"{name}.source.lean").write_text(source)
        (out / "NativeBuilderLifecycle.lean").write_text(source)
        subprocess.run(
            [
                "lean",
                "-DwarningAsError=true",
                "-o",
                "NativeBuilderLifecycle.olean",
                "NativeBuilderLifecycle.lean",
            ],
            cwd=out,
            env=env,
            check=True,
        )
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", "BuilderLifecycle.lean"],
            cwd=out,
            env=env,
            capture_output=True,
            text=True,
        )
        log = result.stdout + result.stderr
        (out / f"{name}.lean.log").write_text(log)
        if name == "pop-on-validation-error":
            if result.returncode != 1 or "live.dropLast = live" not in log:
                raise ValueError(
                    "builder rejected-append control did not fail the owned prefix law"
                )
        elif name == "wrong-slot":
            if result.returncode != 1 or "case pauli" not in log or "nativeSlot" not in log:
                raise ValueError("native rebinding lost the requested Pauli slot")
        else:
            result.check_returncode()
    for suffix in ("source.lean", "lean.log"):
        if (out / f"stock.{suffix}").read_bytes() != (out / f"restored.{suffix}").read_bytes():
            raise ValueError("builder restoration differs from the admitted stock")
    print("builder lifecycle: stock 0 / rejected-pop 1 / wrong-slot 1 / restored 0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--builder-lifecycle-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    _check_sources()
    builder_out = out / "builder"
    builder_out.mkdir()
    _check_builder(builder_out)
    if not args.builder_lifecycle_only:
        _check_lean(out)
        _check_rust(out)
