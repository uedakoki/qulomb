"""Check public gate forwarding and replay the actual builder and CPU order in Lean."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent
ROOT = VERIFY.parent
LANES = [
    "pair-index",
    "metal-sequence",
    "noise-source",
    "gpu-unitary-source",
    "heterogeneous-plan-source",
]
sys.path[:0] = [str(VERIFY / lane) for lane in LANES]

import check_host_snapshot as host  # noqa: E402
from lower import checked_model  # noqa: E402
from lower_entry import CORE, SIM, named  # noqa: E402
from lower_gpu_density import extract, squash  # noqa: E402
from lower_owned_unitary import _driver_order  # noqa: E402

SCALARS = {
    "rx": "angle",
    "ry": "angle",
    "rz": "angle",
    "u1": "lambda_",
    "u2": "phi lambda_",
    "u3": "theta phi lambda_",
}
WIRES = {
    "cnot": "control target",
    "cz": "control target",
    "swap": "target1 target2",
    "toffoli": "control1 control2 target",
}
SINGLE = ["x", "y", "z", "h", "s", "sdag", "t", "tdag", "sqrtx", "sqrtxdag", "sqrty", "sqrtydag"]
METHODS = {*SINGLE, *SCALARS, *WIRES, "global_phase", "pauli", "pauli_rotation", "unitary_matrix"}


def expected(name: str) -> tuple[list[str], str]:
    """Independent public signature, check order and forwarded argument positions."""
    if name == "global_phase":
        return (
            ["phi"],
            "return self._append(self._builder.global_phase, "
            '_validate_finite_real("global_phase", "phi", phi))',
        )
    if name.startswith("pauli"):
        wires = ["targets", "paulis"]
        args = ["normalized_targets", "normalized_paulis"]
        lines = [
            "normalized_targets = self._normalize_targets(targets)",
            "normalized_paulis = _normalize_paulis(paulis)",
        ]
        scalars = ["angle"] if name == "pauli_rotation" else []
    else:
        wires = WIRES.get(name, "target").split()
        args = [f"self._normalize_qubit({q})" for q in wires]
        lines = []
        scalars = SCALARS.get(name, "").split()
    for arg in scalars:
        label = arg.rstrip("_")
        lines.append(f'normalized_{label} = _validate_finite_real("{name}", "{label}", {arg})')
        args.append("normalized_" + label)
    lines.append(f"return self._append(self._builder.{name}, {', '.join(args)})")
    return wires + scalars, "\n".join(lines)


def check_python(source: str) -> None:
    """Reject changed gate attribution, argument order and pre-append effects."""
    (builder,) = [
        c
        for c in ast.parse(source).body
        if isinstance(c, ast.ClassDef) and c.name == "CircuitBuilder"
    ]
    methods = {m.name: m for m in builder.body if isinstance(m, ast.FunctionDef)}
    public = {k for k in methods if not k.startswith("_")} - {
        "n_qubits",
        "n_clbits",
        "build",
        "measure",
    }
    if public != METHODS:
        raise ValueError(public ^ METHODS)
    for name in sorted(METHODS):
        node = methods[name]
        args = node.args
        if (
            not ast.get_docstring(node)
            or node.decorator_list
            or args.defaults
            or args.kwonlyargs
            or args.vararg
            or args.kwarg
            or args.posonlyargs
        ):
            raise ValueError(name)
        names = [a.arg for a in args.args]
        if name == "unitary_matrix":
            if names != ["self", "targets", "matrix"]:
                raise ValueError(name)
            check_matrix(node.body[1:])
            continue
        params, body = expected(name)
        if names != ["self", *params] or ast.unparse(node.body[1:]) != ast.unparse(ast.parse(body)):
            raise ValueError(name)
    for method, action, result in (
        ("_append", "native_method(*args)", "return self"),
        (
            "build",
            "native = self._builder.build()",
            "return _circuit_snapshot(native, self._n_qubits, self._n_clbits, "
            "tuple(self._controlled_sources))",
        ),
    ):
        statements = methods[method].body
        block, last = statements[1:] if ast.get_docstring(methods[method]) else statements
        if (
            not isinstance(block, ast.Try)
            or block.orelse
            or block.finalbody
            or ast.unparse(block.body) != action
            or ast.unparse(last) != result
        ):
            raise ValueError(method)


def check_matrix(body: list[ast.stmt]) -> None:
    """Check both complex widths, shape test and C-order flattening."""
    first, block, last = body
    if not isinstance(block, ast.Try) or block.orelse or block.finalbody:
        raise ValueError("unitary_matrix")
    normal = ast.unparse([first, *block.body, last])
    expected_buffer = """normalized_targets = self._normalize_targets(targets)
array = np.asarray(matrix)
dimension = 2 ** len(normalized_targets)
if array.shape != (dimension, dimension):
    raise InvalidCircuitError('unitary_matrix shape must be square with dimension 2**len(targets)')
precision = _matrix_precision(array.dtype)
if precision == 'f32':
    flattened = array.astype(np.complex64, copy=False).reshape(-1)
    native_method = self._builder.unitary_matrix
else:
    flattened = array.astype(np.complex128, copy=False).reshape(-1)
    native_method = self._builder.unitary_matrix_f64
matrix_buffer = flattened
return self._append(native_method, normalized_targets, matrix_buffer)"""
    if normal != ast.unparse(ast.parse(expected_buffer)):
        raise ValueError("unitary_matrix")


def check_wires(bridge: str) -> None:
    """Rust shorthand fields alone cannot detect an exchange of same-typed parameters."""
    concrete = bridge.split("impl NativeCircuitBuilder {", 1)[1]
    for name, fields in WIRES.items():
        args = ",".join(f"{field}:usize" for field in fields.split())
        body = squash(extract(concrete, name))
        if not body.startswith(f"fn{name}(&mutself,{args})->PyResult<()>{{"):
            raise ValueError(name)


def proof() -> str:
    """Join live projections without requiring previously built olean files."""
    pair = VERIFY / "pair-index"
    planner = VERIFY / "heterogeneous-plan-source"
    native_plan, receipt = checked_model(ROOT)
    if receipt != (planner / "host.sha256").read_text():
        raise ValueError("unreviewed planner, execution or preflight context")
    snapshot = host._projection(
        host._rust(ROOT, host.CIRCUIT, ("try_snapshot_parts",)),
        host._rust(ROOT, host.CIRCUIT, ("host_plan",)),
        host._rust(ROOT, host.PLAN, ("new_with_readback_and_output_phase_and_fusion",)),
    )
    native = subprocess.check_output(
        [sys.executable, "-B", VERIFY / "metal-sequence/check_native_call.py"],
        text=True,
        env=os.environ | {"PYTHONPATH": os.pathsep.join(str(VERIFY / lane) for lane in LANES)},
    )
    lifecycle = native[native.index("namespace GateCache") : native.index("namespace NativeCall")]
    forwarding = native[
        native.index("namespace NativeCall") : native.index("def NativeCall.gramTerm")
    ]
    catalog = named((CORE / "gate.rs").read_text(), (SIM / "fusion/planner.rs").read_text())
    tags = re.findall(r"^  \| (\w+)", catalog.split("def eligible")[0], re.M)
    if {k.lower() for k in tags} != set(SINGLE) | SCALARS.keys():
        raise ValueError("named gate inventory")
    return "\n".join(
        [
            (planner / "CircuitOrderSpec.lean").read_text(),
            (planner / "PlanModel.lean").read_text().removeprefix("import Std"),
            native_plan.removeprefix("import PlanModel"),
            (planner / "Refinement.lean").read_text().removeprefix("import NativePlan"),
            snapshot,
            (pair / "HostSnapshot.lean").read_text(),
            lifecycle.replace("open _root_.HostSnapshot", ""),
            "namespace NativeBuilderLifecycle",
            f"def nativeWalk (gates : List G) : List G := {_driver_order(ROOT)}",
            "end NativeBuilderLifecycle",
            "namespace FusedMetal\nabbrev C := Prod Rat Rat\n"
            "abbrev Matrix := Bool → Bool → C\nend FusedMetal",
            catalog.removeprefix("import MetalExecution\n"),
            forwarding,
            (HERE / "Methods.lean").read_text(),
        ]
    )


if __name__ == "__main__":
    source = (ROOT / "python/qulomb/circuit.py").read_text()
    check_python(source)
    bridge = (ROOT / "crates/qulomb-python/src/circuit.rs").read_text()
    check_wires(bridge)
    try:
        check_wires(
            host._once(
                bridge,
                "fn cnot(&mut self, control: usize, target: usize)",
                "fn cnot(&mut self, target: usize, control: usize)",
            )
        )
    except ValueError as error:
        if str(error) != "cnot":
            raise
    else:
        raise ValueError("missed reversed native control")
    for method, old, new in (
        ("sdag", "self._builder.sdag,", "self._builder.s,"),
        ("ry", '"ry", "angle", angle', '"ry", "angle", -angle'),
        ("cnot", "self._builder.cnot,", "self._builder.cz,"),
        ("unitary_matrix", "np.asarray(matrix)", "np.asarray(matrix).T"),
        ("global_phase", '"global_phase", "phi", phi', '"global_phase", "phi", 0'),
    ):
        try:
            check_python(source.replace(old, new, 1))
        except ValueError as error:
            if str(error) != method:
                raise
        else:
            raise ValueError(f"missed {method} mutation")
    program = proof()
    cmd = ["lean", "-DwarningAsError=true", "--stdin", "Methods.lean"]
    output = subprocess.check_output(cmd, input=program, text=True)
    for theorem in (
        "payload",
        "coefficients_preserved",
        "reject",
        "first_rejection",
        "snapshot",
        "planned_snapshot",
        "first_error",
    ):
        if f"'BuilderMethods.{theorem}'" not in output or "sorryAx" in output:
            raise ValueError(theorem)
    for old, new, failure in (
        (
            ".U3 theta phi lambda => .U3 theta phi lambda",
            ".U3 theta phi lambda => .U3 phi theta lambda",
            "case named.U3",
        ),
        (
            "(Refinement.collect policy gates).foldl dispatch initial",
            "(Refinement.collect policy gates.dropLast).foldl dispatch initial",
            "unsolved goals",
        ),
        (
            "def nativeWalk (gates : List G) : List G := gates",
            "def nativeWalk (gates : List G) : List G := gates.reverse",
            "unsolved goals",
        ),
    ):
        mutated = host._once(program, old, new)
        result = subprocess.run(cmd, input=mutated, capture_output=True, text=True)
        if result.returncode != 1 or failure not in result.stdout:
            raise ValueError((old, result.stdout))
    print("26 builder methods, snapshot, planner and first errors checked; nine mutations rejected")
