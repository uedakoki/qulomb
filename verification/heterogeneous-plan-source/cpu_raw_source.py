"""Project the actual CPU plan-consumer branch and its returned state handoff."""

import re
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from check_host_snapshot import CIRCUIT, _check_sources, _projection, _rust
from cpu_run_source import matches_cpu_run
from lower_gpu_density import extract, squash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = "crates/qulomb-core/src/"
EXECUTION = CORE + "simulator/cpu/execution.rs"
PLAN = CORE + "simulator/plan.rs"
KERNEL = CORE + "simulator/cpu/kernels.rs"
# Match input precision, outer plan variant, actual callee and the actual payload.
_ROUTE = re.compile(
    r"\(Precision::F(32|64), PlanBackend::(CpuSequential\(operations\)|CpuDirect)\) => \{\s*"
    r"super::kernels::run_f(32|64)\(circuit, &mut state, (Some\(operations\)|None|Some\(&\[\]\))\)"
    r"\s*\}",
)
_DIRECT_ARGUMENT = "run_f32(circuit, &mut state, None)"
_MUTATED_ARGUMENT = "run_f32(circuit, &mut state, Some(&[]))"
_GETTER = re.compile(r"\{\s*(self\.initial_state|ValidatedInitialState::Zero)\s*}$")
_EXTRA = {
    EXECUTION: "run_with_options_and_fusion run_with_options_and_fusion_and_extra cpu_plan_backend",
    PLAN: "new_with_readback_and_output_phase",
    KERNEL: (
        "run_f32 run_f64 resident run launch_state launch launch_diagonal launch_single offset grid"
    ),
    CORE + "simulator/runtime/rotation.rs": "rotation_run rotation_term",
    CORE + "simulator/cpu/sequence.rs": "try_gates",
    CORE + "circuit.rs": "gates n_qubits",
    CORE + "statevector.rs": "precision",
}


def _one(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"missing or ambiguous CPU controller operand: {old}")
    return text.replace(old, new)


def _bindings(source: str) -> str:
    # Bind the top-level imports used by the audited controller and kernel bodies.
    return "\n".join(re.findall(r"(?ms)^(?:use|mod) [^;]+;", source))


def _checked_controller(
    mutation: str,
) -> tuple[str, str, str, str, str, str]:
    original = extract((ROOT / EXECUTION).read_text(), "execute_plan")
    body = (
        _one(original, _DIRECT_ARGUMENT, _MUTATED_ARGUMENT)
        if mutation == "empty-direct"
        else original
    )
    rows = list(_ROUTE.finditer(body))
    if len(rows) != 4:
        raise ValueError("expected all four actual CPU branches")
    normalized = _ROUTE.sub(lambda m: m[0].replace(m[4], "@operations@"), body)
    audited = [(EXECUTION, "execute_plan", normalized)]
    for file in (EXECUTION, KERNEL):
        imports = _bindings((ROOT / file).read_text())
        audited.append((file, "module_bindings", imports))
    for file, names in _EXTRA.items():
        source = (ROOT / file).read_text()
        audited.extend((file, n, extract(source, n)) for n in names.split())
    plan = (ROOT / PLAN).read_text()
    host, invocation = plan.split("impl<'a> ExecutionPlan<'a> {", 1)
    host = host.split("impl HostPlan {", 1)[1]
    audited.append((PLAN, "HostPlan::circuit", extract(host, "circuit")))
    audited.extend(
        (PLAN, f"ExecutionPlan::{n}", extract(invocation, n))
        for n in ("circuit", "options", "backend", "resource_estimate")
    )
    getter = extract(invocation, "initial_state")
    if mutation == "zero-start":
        getter = _one(getter, "self.initial_state", "ValidatedInitialState::Zero")
    (expression,) = _GETTER.findall(getter)
    audited.append((PLAN, "ExecutionPlan::initial_state", _one(getter, expression, "@input@")))
    choice = ".invocation" if expression == "self.initial_state" else ".zero"
    # Bind active declarations as well as the selected bodies. These are source
    # receipts, independent of the historical compiler captures of scalar loops.
    for path in (KERNEL, PLAN, CORE + "simulator/cpu.rs"):
        audited.append((path, "module", (ROOT / path).read_text()))
    fingerprints = "".join(
        f"{sha256(text.encode()).hexdigest()}  {file}:{name}\n" for file, name, text in audited
    )
    manifest = HERE / "cpu-raw.sha256"
    if fingerprints != manifest.read_text():
        raise ValueError("changed actual CPU plan, controller, or kernel seam")
    mode = {"Some(operations)": ".planned", "None": ".original", "Some(&[])": ".empty"}
    cases = []
    for m in rows:
        precision, plan, kernel, arg = m.groups()
        plan = "sequential" if plan.startswith("CpuSequential") else "direct"
        cases.append(f"  | .f{precision}, .{plan} => some (.f{kernel}, {mode[arg]})")
    (final_state,) = re.findall(r"\bOk\((state)\)\s*\}$", body)
    if final_state != "state":
        raise ValueError("the returned raw state is not the mutated state")
    positions = {
        ".resource": body.index("let estimate = plan.resource_estimate()"),
        ".width": body.index("crate::statevector::state_len(circuit.n_qubits())?"),
        ".input": body.index("let mut state = plan.initial_state().materialize"),
    }
    # Rust evaluates the checked length argument before calling materialize.
    if not (positions[".resource"] < positions[".input"] < positions[".width"]):
        raise ValueError("the materializer must receive the checked width")
    return (
        body,
        "\n".join(cases),
        fingerprints,
        "def sourcePrefix : List Stage := [.resource, .width, .input]",
        getter,
        f"def sourceInput : InitialInput := {choice}",
    )


def _direct_boundary(body: str) -> tuple[str, str]:
    # Protect active declarations and the direct plane/plan getters as in the
    # existing scalar/rotation source lanes, not just a matched old body.
    verification = ROOT / "verification/gate-roundoff"
    for file, paths in (
        (
            "fusion-assembly-source.sha256",
            (
                EXECUTION,
                CORE + "simulator/cpu/sequence.rs",
                CORE + "statevector.rs",
            ),
        ),
        ("rotation-entry.sha256", (CORE + "circuit.rs",)),
    ):
        rows = [
            tuple(line.split())
            for line in (verification / file).read_text().splitlines()
            if line and not line.startswith("#")
        ]
        for path in paths:
            if [digest for digest, name in rows if name == path] != [
                sha256((ROOT / path).read_bytes()).hexdigest()
            ]:
                raise ValueError(f"changed active CPU return boundary: {path}")
    if not body.endswith("}?;\n    Ok(state)\n}"):
        raise ValueError("missing checked CPU status before state publication")
    return _direct_callbacks((ROOT / KERNEL).read_text()), "  status.map (fun _ => state)"


def _direct_callbacks(kernels: str) -> str:
    callbacks = []
    for width in ("32", "64"):
        wrapper = squash(extract(kernels, f"run_f{width}"))
        if f"letStateVectorPartsMut::F{width}{{re,im}}=state.parts_mut()else{{" not in wrapper:
            raise ValueError(f"changed f{width} state planes")
        match = re.search(r"};run::<f(32|64)>\(circuit,re,im,lowered_operations\)}$", wrapper)
        if not match or match[1] != width:
            raise ValueError(f"changed f{width} typed CPU caller")
        callbacks.append(f"  | .f{width} => .f{match[1]}")
    resident = squash(extract(kernels, "resident"))
    if not resident.endswith(
        "{host::with_client(|client|{letmutreal=host::upload(client,re)?;"
        "letmutimag=host::upload(client,im)?;execute(client,&mutreal,&mutimag,re.len())?;"
        "host::read_into(client,real,re)?;host::read_into(client,imag,im)})}"
    ):
        raise ValueError("changed CPU plane transfer or status propagation")
    if not matches_cpu_run(kernels):
        raise ValueError("changed CPU direct traversal or shared launch")
    traversal = squash(extract(kernels, "launch_state")).partition("{")[2]
    if not traversal.startswith(
        "letSome(mutremaining)=loweredelse{"
        "returnsuper::sequence::try_gates(circuit.gates(),&mut|gate|{"
        "launch::<F>(client,re,im,len,gate,0)});};"
    ):
        raise ValueError("changed CPU direct traversal or gate callback")
    return "\n".join(callbacks)


def _lowered(kernels: str) -> str:
    """Check the shared match and the precise arguments of every lowered leaf."""
    variants = (
        (
            "DiagonalRun(run)",
            ".diagonal",
            ".diagonal",
            "launch_diagonal::<F>(client,re,im,len,run.gates())?",
        ),
        (
            "SingleQubitMatrix(target_matrix)",
            ".singleMatrix",
            ".pair",
            "letmatrix=target_matrix.matrix;launch_single::<F>(client,re,im,len,"
            "target_matrix.target,SingleQubitMatrixF64{re:matrix.re.map(f64::from),"
            "im:matrix.im.map(f64::from),},)?;",
        ),
        ("SingleQubitGate(gate)", ".singleGate", ".gate", "launch::<F>(client,re,im,len,gate,0)?"),
        (
            "GenericBarrier(barrier)",
            ".barrier",
            ".gate",
            "launch::<F>(client,re,im,len,barrier.gate(),0)?",
        ),
        (
            "FusedSingleQubitRun(_)",
            ".fusedRun",
            ".invalidLowering",
            'unreachable!("sequentialloweringexpandsfusedruns")',
        ),
    )
    run = squash(extract(kernels, "launch_state"))
    remaining = run.partition("};whileletSome((operation,tail))=remaining.split_first(){")[2]
    expected = (
        "ifF::FUSE_ROTATIONS{ifletSome(run)=rotation_run(remaining,len){"
        "launch_rotation_run(client,re,im,len,&run).map_err(CoreError::BackendExecutionFailed)?;"
        "remaining=&remaining[run.count..];continue;}}remaining=tail;matchoperation{"
    )
    for pattern, ctor, _, action in variants:
        arm = f"{action}," if ctor == ".singleGate" else f"{{{action}}}"
        expected += f"LoweredOperation::{pattern}=>{arm}"
    if remaining != expected + "}}Ok(())}":
        raise ValueError("changed CPU lowered traversal, payload or gate callback")
    return "\n".join(
        f"  | .f{width}, {ctor} => {leaf}"
        for width in ("32", "64")
        for _, ctor, leaf, _ in variants
    )


def _install_projection(
    output: Path, routes: str, prefix: str, input_choice: str, body: str
) -> None:
    _check_sources()
    snapshot = _projection(
        _rust(ROOT, CIRCUIT, ("try_snapshot_parts",)),
        _rust(ROOT, CIRCUIT, ("host_plan",)),
        _rust(ROOT, PLAN, ("new_with_readback_and_output_phase_and_fusion",)),
    )
    (output / "HostSnapshot.lean").write_text(
        "import Std\n" + snapshot + (ROOT / "verification/pair-index/HostSnapshot.lean").read_text()
    )
    _install_raw(output, routes, prefix, input_choice, body)


def _install_raw(output: Path, routes: str, prefix: str, input_choice: str, body: str) -> None:
    """Project only the CPU consumer, without requiring a host-snapshot archive."""
    proof = (HERE / "CpuRaw.lean").read_text()
    callbacks, finish = _direct_boundary(body)
    for mark, projection in (
        ("ROUTES", routes),
        ("PREFIX", prefix),
        ("INPUT", input_choice),
        ("LEAVES", _lowered((ROOT / KERNEL).read_text())),
        ("DIRECT_CALLBACKS", callbacks),
        ("DIRECT_FINISH", finish),
    ):
        proof = _one(proof, "-- SOURCE_" + mark, projection)
    (output / "CpuRaw.lean").write_text(proof)


def _discard(output: Path, swallow: bool) -> None:
    wrapper = extract((ROOT / EXECUTION).read_text(), "run_no_readback_with_options")
    if swallow:
        wrapper = _one(wrapper, "gate_fusion)?;", "gate_fusion);")
    (propagate,) = re.findall(
        r"\{\s*let _ = run_with_options_and_fusion\(circuit, options, gate_fusion\)(\??);"
        r"\s*Ok\(\(\)\)\s*\}\Z",
        wrapper,
    )
    (output / "discard.rs").write_text(wrapper)
    effect = "_result.map fun _ => ()" if propagate else ".ok ()"
    (output / "NativeDiscard.lean").write_text(
        "def sourceDiscard (_result : Except E S) : Except E Unit := " + effect + "\n"
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--mutation", choices=("empty-direct", "zero-start", "swallow"), default="stock"
    )
    args = cli.parse_args()
    body, cases, receipt, prefix, getter, choice = _checked_controller(args.mutation)
    args.output.mkdir(exist_ok=True)
    (args.output / "controller.rs").write_text(body)
    (args.output / "initial_state.rs").write_text(
        "impl<'a> ExecutionPlan<'a> {\n" + getter + "\n}\n"
    )
    _install_projection(args.output, cases, prefix, choice, body)
    _discard(args.output, args.mutation == "swallow")
    (args.output / "source.sha256").write_text(receipt)
