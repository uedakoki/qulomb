"""Check the CPU QURI state-sampler handoff using existing source authorities."""

import ast
import copy
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from extract_terminal_routes import _named

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLER = "python/qulomb_quri/sampler.py"


def _checked(manifest: Path, paths: set[str], *, sampler: str | None = None) -> None:
    rows = [line.split() for line in manifest.read_text().splitlines() if line and line[0] != "#"]
    for path in sorted(paths):
        matches = [row[0] for row in rows if row[1] == path and row[2:] in ([], ["*"])]
        payload = (
            sampler.encode()
            if path == SAMPLER and sampler is not None
            else (ROOT / path).read_bytes()
        )
        if matches != [sha256(payload).hexdigest()]:
            raise SystemExit(f"changed CPU state sampler authority: {path}")


def _initial(call: ast.Call, *, standard: bool) -> ast.expr:
    if standard and len(call.args) == 6:
        return call.args[5]
    if (
        not standard
        and len(matches := [p.value for p in call.keywords if p.arg == "initial_state"]) == 1
    ):
        return matches[0]
    raise SystemExit("unsupported state-sampler array operand")


def _retry(leaf: ast.Try, *, standard: bool) -> ast.Return:
    """Admit only the real review alternate: after ValueError retry without the state."""
    error = "unsupported state-sampler retry"
    if (
        len(leaf.body) != 1
        or len(leaf.handlers) != 1
        or leaf.orelse
        or leaf.finalbody
        or not isinstance(leaf.body[0], ast.Return)
        or not isinstance(leaf.body[0].value, ast.Call)
    ):
        raise SystemExit(error)
    (handler,) = leaf.handlers
    (normal,) = leaf.body
    alternate = copy.deepcopy(normal)
    if not isinstance(alternate.value, ast.Call):
        raise SystemExit(error)
    if standard:
        alternate.value.args[5] = ast.Constant(None)
    else:
        (initial,) = [p for p in alternate.value.keywords if p.arg == "initial_state"]
        initial.value = ast.Constant(None)
    if (
        not isinstance(handler.type, ast.Name)
        or handler.type.id != "ValueError"
        or handler.name is not None
        or len(handler.body) != 1
        or ast.dump(handler.body[0]) != ast.dump(alternate)
    ):
        raise SystemExit(error)
    return normal


def _project(source: str) -> tuple[str, str]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    choices = {}
    forwards = {}
    # Process bottom to top so that locations in the upper arm remain valid.
    for factory, standard in (
        ("create_vector_ideal_state_sampler", False),
        ("create_vector_state_sampler", True),
    ):
        (outer,) = _named(tree, factory)
        (call,) = [stmt for stmt in outer.body if isinstance(stmt, ast.FunctionDef)]
        last = call.body[-1]
        choices[standard] = isinstance(last, ast.Try)
        if isinstance(last, ast.Try):
            normal = _retry(last, standard=standard)
            if normal.end_lineno is None or last.end_lineno is None:
                raise SystemExit("missing state-sampler retry source locations")
            # The original return keeps its indentation after eliding the try.
            region = lines[normal.lineno - 1 : normal.end_lineno]
            if any(not line.startswith(" " * (last.col_offset + 4)) for line in region):
                raise SystemExit("unexpected state-sampler retry indentation")
            lines[last.lineno - 1 : last.end_lineno] = [line[4:] for line in region]
        elif isinstance(last, ast.Return):
            normal = last
        else:
            raise SystemExit("missing CPU state sampler return")
        if not isinstance(normal.value, ast.Call):
            raise SystemExit("missing CPU state sampler lower call")
        arg = _initial(normal.value, standard=standard)
        forwards[standard] = isinstance(arg, ast.Name) and arg.id == "initial_state"
        if not forwards[standard]:
            if choices[standard] or not isinstance(arg, ast.Constant) or arg.value is not None:
                raise SystemExit("unsupported CPU state sampler initial array expression")
            row = lines[arg.lineno - 1]
            if arg.end_lineno != arg.lineno or row[arg.col_offset : arg.end_col_offset] != "None":
                raise SystemExit("unsupported CPU state sampler initial array location")
            lines[arg.lineno - 1] = (
                row[: arg.col_offset] + "initial_state" + row[arg.end_col_offset :]
            )
    policy = "\n".join(
        f"def {name} : Bool := {str(choices[standard]).lower()}"
        for name, standard in (("sourceStandardRetry", True), ("sourceIdealRetry", False))
    )
    forwarding = "\n".join(
        f"def {name} : Bool := {str(forwards[standard]).lower()}"
        for name, standard in (("sourceStandardForward", True), ("sourceIdealForward", False))
    )
    return "".join(lines), policy + "\n" + forwarding


def _state_cast(source: str) -> list[str]:
    tree = ast.parse(source)
    (convert,) = _named(tree, "_convert_state")
    (helper,) = _named(tree, "_copy_initial_state")
    if (
        ast.unparse(convert.body[-2])
        != (
            "if isinstance(quri_state, QuantumStateVector):\n"
            "    initial_state = _copy_initial_state(quri_state.vector, precision)\n"
            "else:\n    initial_state = None"
        )
        or ast.unparse(convert.body[-1]) != "return (converted_circuit, initial_state)"
    ):
        raise SystemExit("changed QURI state copy handoff")
    normalize, select, result = helper.body
    if (
        [arg.arg for arg in helper.args.args] != ["vector", "precision"]
        or not isinstance(normalize, ast.Try)
        or [ast.unparse(stmt) for stmt in normalize.body]
        != ["normalized_precision = Precision(precision)"]
        or normalize.orelse
        or normalize.finalbody
        or not isinstance(select, ast.Assign)
        or [ast.unparse(target) for target in select.targets] != ["dtype"]
        or ast.unparse(result) != "return np.array(vector, dtype=dtype, order='C', copy=True)"
    ):
        raise SystemExit("changed QURI state copy operands")
    dtype = select.value
    if not isinstance(dtype, ast.IfExp) or ast.unparse(dtype.test) != (
        "normalized_precision is Precision.F32"
    ):
        raise SystemExit("unsupported QURI state cast selector")
    widths = {"np.complex64": ".f32", "np.complex128": ".f64"}
    try:
        return [widths[ast.unparse(arm)] for arm in (dtype.body, dtype.orelse)]
    except KeyError:
        raise SystemExit("unsupported QURI state cast dtype") from None


def _source_boundaries(sampler: str) -> str:
    # Project the reached proportional-sampling tail, not just the sampler export.
    (route,) = _named(ast.parse(sampler), "_sample_native_circuit")
    reached = ast.parse(
        "validated_probabilities = _validated_probability_vector(probabilities, circuit=circuit)\n"
        "return _host_sample_counts(rng, validated_probabilities, shots)"
    ).body
    if [ast.dump(stmt) for stmt in route.body[-2:]] != [ast.dump(stmt) for stmt in reached]:
        raise SystemExit("changed reached CPU host sampling handoff")
    backend = ast.parse((ROOT / "python/qulomb_quri/_sampling_backend.py").read_text())
    (draw,) = _named(backend, "host_sample_counts")
    # Whole source is already checked. This projection records each actual
    # statement in order, and checks that the public map reads the drawn rows.
    phases = {
        ast.dump(
            ast.parse("dense_counts = rng.multinomial(shots, probabilities)").body[0]
        ): ".multinomial",
        ast.dump(
            ast.parse(
                "return {index: int(count) for index, count in enumerate(dense_counts) "
                "if int(count) > 0}"
            ).body[0]
        ): ".publish",
    }
    try:
        effects = [phases[ast.dump(stmt)] for stmt in draw.body[1:]]
    except KeyError:
        raise SystemExit("unrecognized reached CPU host sampling statement") from None
    if sorted(effects) != sorted(phases.values()):
        raise SystemExit("changed reached CPU host sampling effects")

    state = (ROOT / "python/qulomb_quri/state.py").read_text()
    casts = _state_cast(state)
    for wrong in ("quri_state.vector, Precision.F32", "quri_state.vector[::-1], precision"):
        mutated = state.replace("quri_state.vector, precision", wrong)
        try:
            _state_cast(mutated)
        except SystemExit as exc:
            if str(exc) != "changed QURI state copy handoff":
                raise
        else:
            raise SystemExit("accepted changed QURI state copy handoff")
    return (
        "inductive HostEffect where | multinomial | publish\n"
        "def sourceCpu64HostEffects : List HostEffect := [" + ", ".join(effects) + "]\n"
        "def sourceQuriCast : InitialStateHandoff.Precision → InitialStateHandoff.Precision\n"
        f"  | .f32 => {casts[0]}\n  | .f64 => {casts[1]}"
    )


def main(out: Path) -> None:
    """Write and check the ordinary closed CPU handoff projection."""
    out.mkdir()
    checked_sampler, policy = _project((ROOT / SAMPLER).read_text())
    _checked(
        HERE / "terminal_payload_source.sha256",
        {SAMPLER, "python/qulomb_quri/_sampling_backend.py", "python/qulomb_quri/__init__.py"},
        sampler=checked_sampler,
    )
    _checked(
        HERE.parent / "pauli-egress/sources.sha256",
        {
            "crates/qulomb-core/src/error.rs",
            "crates/qulomb-python/src/error.rs",
            "python/qulomb/_error_translation.py",
            "python/qulomb_quri/errors.py",
            "python/qulomb_quri/state.py",
        },
    )
    # Real compact and probability PyO3 callers, their shared input adapter/plan.
    _checked(
        HERE / "cpu-shot-abi.sha256",
        {
            "crates/qulomb-python/src/simulator.rs",
            "crates/qulomb-python/src/simulator/core.rs",
            "python/qulomb/simulator.py",
            "python/qulomb/_simulator_input.py",
            "crates/qulomb-python/src/lib.rs",
            "python/qulomb/__init__.py",
            "python/qulomb/errors.py",
        },
    )
    pair = HERE.parent / "pair-index"
    _checked(
        HERE.parent / "gate-roundoff/fusion-assembly-source.sha256",
        {"crates/qulomb-core/src/simulator/plan.rs"},
    )
    _checked(
        pair / "cpu-entry-mass-source.sha256",
        {
            "crates/qulomb-core/src/simulator/reduction.rs",
            "crates/qulomb-python/src/simulator/request.rs",
        },
    )
    projected = subprocess.check_output(
        [sys.executable, "-B", str(pair / "extract_initial_state_handoff.py")], text=True
    )
    lean = os.environ.get("LEAN", "lean")
    version = subprocess.check_output([lean, "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise SystemExit("Lean 4.36.0 required")
    (out / "lean-version.txt").write_text(version)
    source = out / "CpuStateSampler.lean"
    source.write_text(
        "import Lean.Elab.Command\nimport Lean.Util.CollectAxioms\n"
        + (pair / "ScalarAngle.lean").read_text()
        + projected
        + "\n"
        + (pair / "InitialStateHandoff.lean").read_text()
        + "\nnamespace CpuStateSampler\n"
        + policy
        + "\n"
        + _source_boundaries(checked_sampler)
        + "\nend CpuStateSampler\n"
        + (HERE / "CpuStateSampler.lean").read_text()
    )
    raise SystemExit(
        subprocess.run([lean, "-DwarningAsError=true", str(source)], check=False).returncode
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
