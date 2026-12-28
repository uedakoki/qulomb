"""Guard the audited terminal payload slice; lower its arithmetic and Metal copy."""

import ast
import hashlib
import re
import sys
from base64 import urlsafe_b64encode
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from typing import cast

from extract_terminal_routes import _guard_sampling_imports, _named

SAMPLER = "python/qulomb_quri/sampler.py"
CORE_BRIDGE = "crates/qulomb-python/src/simulator/core.rs"
STATE_VECTOR = "crates/qulomb-python/src/statevector.rs"
MEASUREMENT = "crates/qulomb-core/src/kernels/measurement.rs"
METAL_READBACK = "crates/qulomb-core/src/simulator/metal/readback.rs"

BORN_PATTERNS = (
    ("terminalCpu32Born", CORE_BRIDGE, "probabilities", r"re \* re ([+-]) im \* im", 1),
    (
        "terminalHost64Born",
        STATE_VECTOR,
        "probabilities",
        r"value\.re \* value\.re ([+-]) value\.im \* value\.im",
        2,
    ),
    (
        "terminalDevice32Born",
        MEASUREMENT,
        "amplitude_weight",
        r"re \* re ([+-]) im \* im",
        1,
    ),
)


def _slice(path: Path, name: str) -> str:
    source = path.read_text(encoding="utf-8")
    if name == "*":
        return source
    if name == "MAX_NATIVE_IDEAL_SHOTS":
        (limit,) = re.findall(
            r"^pub\(super\) const MAX_NATIVE_IDEAL_SHOTS: usize = .+;$", source, re.M
        )
        return limit
    if path.suffix == ".py":
        defs = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.FunctionDef) and node.name == name
        ]
        if len(defs) == 1:
            return ast.dump(defs[0])
    else:
        # A fail-closed literal slice guard for these named Rust items, not a parser.
        # Include contiguous attributes immediately before the signature.
        matches = re.findall(
            rf"^(?P<i> *)(?P<body>(?:(?:\#\[[^\n]+\]|///[^\n]*)\n(?P=i))*"
            rf"(?:(?:pub(?:\([^\n]+?\))?) )?fn {name}(?:<[^>\n]+>)?\([\s\S]+?^(?P=i)\}})",
            source,
            re.MULTILINE,
        )
        if len(matches) == 1:
            return matches[0][1]
    raise ValueError(f"expected unique terminal payload item: {path.name}:{name}")


def _ideal_store(body: str) -> tuple[str, str]:
    # The bound check and all surrounding code are pinned after projection.
    index = r"(ABSOLUTE_POS|len\s*-\s*1\s*-\s*ABSOLUTE_POS)"
    pattern = (
        rf"let real = re\[ABSOLUTE_POS\];\s+let imag = im\[{index}\];\s+"
        r"weighted_counts\[ABSOLUTE_POS\] = \(real \* real \+ imag \* imag\) \* shots;"
    )
    (imag,) = re.findall(pattern, body)

    position = "i" if imag == "ABSOLUTE_POS" else "i.rev"

    return (
        re.sub(pattern, "AUDITED_IDEAL_STORE", body),
        f"""
def terminalIdealStore {{n : Nat}} [Mul a] [Add a]
    (state : Fin n → Prod a a) (shots : a) (i : Fin n) : Prod (Fin n) a :=
  let real := (state i).1
  let imag := (state {position}).2
  (i, (real * real + imag * imag) * shots)""",
    )


def _ideal_launch(body: str) -> str:
    # Match all three raw arguments in ABI order, including their common extent.
    real, imag, output = re.findall(r"BufferArg::from_raw_parts\((\w+)\.clone\(\), len\)", body)
    if output != "weighted_counts_handle":
        raise ValueError("changed Metal ideal output buffer")
    plane = {"re_handle": "1", "im_handle": "2"}
    return (
        f"def terminalIdealPlanes (z : Prod a a) : Prod a a := (z.{plane[real]}, z.{plane[imag]})"
    )


def _ideal_input(source: str) -> str:
    # The pinned factories call the same helper with a converted circuit.
    tree = ast.parse(source)
    args = []
    for suffix in ("sampler", "state_sampler"):
        (factory,) = _named(tree, "create_vector_ideal_" + suffix)
        (inner,) = [node for node in factory.body if isinstance(node, ast.FunctionDef)]
        (call,) = [
            node
            for node in ast.walk(inner)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "_ideal_result_from_circuit"
        ]
        keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        args.append({None: "none", "initial_state": "initial"}[keywords.get("initial_state")])
    return (
        "def terminalIdealInput (stateFactory : Bool) (initial : Option a) : Option a :=\n"
        f"  if stateFactory then {args[1]} else {args[0]}"
    )


def _ideal_host(source: str) -> str:
    # The complete backend is pinned. Project the order of the rejecting
    # branches, including the width call, and the PyArray1<f32> tolerance.
    tree = ast.parse(source)
    (shape,) = _named(tree, "require_backend_vector")
    (ideal,) = _named(tree, "validated_ideal_counts")
    guards = {
        "not isinstance(payload, np.ndarray)": "array",
        "payload.ndim != 1": "rank",
        "payload.shape != (expected_count,)": "length",
        "not valid_dtype": "dtype",
        "not bool(np.all(np.isfinite(counts)))": "nonfinite",
        "bool(np.any(counts < 0.0))": "negative",
        "not np.isfinite(total) or not np.isclose(total, float(shots), "
        "rtol=tolerance, atol=tolerance)": "mass",
    }
    order = []
    for node in [*shape.body, *ideal.body]:
        if isinstance(node, ast.If) and isinstance(node.body[0], ast.Raise):
            order.append(guards[ast.unparse(node.test)])
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "expected_count":
            order.append("width")
    (exponent,) = re.findall(r"tolerance = 1e-(\d{1,2}) if counts\.dtype\.itemsize <= 4", source)
    return (
        f"def terminalIdealTolerance : Rat := 1 / {10 ** int(exponent)}\n"
        "def terminalIdealChecks (array rank width length dtype nonfinite negative mass : a) "
        f": List a := [{', '.join(order)}]"
    )


def _lower(file: str, name: str, body: str) -> tuple[str, list[str]]:
    expressions = []
    if file == "python/qulomb_quri/_sampling_backend.py" and name == "*":
        expressions.append(_ideal_host(body))
    if name == "launch_ideal_counts":
        expressions.append(_ideal_launch(body))
    if name == "ideal_counts_kernel":
        body, store = _ideal_store(body)
        expressions.append(store)
    if file == SAMPLER and name == "*":
        expressions.append(_ideal_input(body))
    if name == "ideal_counts_with_options_and_metrics":
        # One output is allocated, launched, fenced, and consumed on the same client.
        flow = (
            r"let (\w+) = create_empty_buffer\(&execution\.client, weighted_counts_bytes\)\?; "
            r"launch_ideal_counts\( &execution\.client, "
            r"&execution\.re_handle, &execution\.im_handle, "
            r"&\1, shots, execution\.len, \)\?; sync_client\(&execution\.client, &\[&\1\]\)\?; "
            r".*?read_buffer\(&execution\.client, \1\)\?;"
        )
        if not re.search(flow, " ".join(body.split())):
            raise ValueError("changed Metal ideal launch/fence/readback")

        calls = re.findall(
            r"^    (?:let \w+ =\s+|    weighted_counts: )?(\w+)(?:::<f32>|::buffer)?\(",
            body,
            re.MULTILINE,
        )
        stages = ["prepare", *(call for call in calls if call != "Ok")]
        expressions.append(
            "inductive IdealStage where\n  | " + " | ".join(stages) + "\n  deriving DecidableEq\n"
            "def terminalIdealStages : List IdealStage := [." + ", .".join(stages) + "]"
        )
    for lean_name, source_file, source_name, expression, expected in BORN_PATTERNS:
        if (file, name) != (source_file, source_name):
            continue
        operators = re.findall(expression, body)
        if len(operators) != expected:
            raise ValueError(f"changed terminal Born expression at {file}:{name}")
        body = re.sub(expression, "AUDITED_BORN", body)
        if expected == 2 and operators[0] != operators[1]:
            raise ValueError(f"different host precision formulas at {file}:{name}")
        expressions.append(
            f"def {lean_name} (real imag : Rat) : Rat := real * real {operators[-1]} imag * imag"
        )
    if (file, name) == (METAL_READBACK, "try_copy_readback_with_capacity"):
        # Vec::extend_from_slice on a newly reserved empty vector preserves order.
        # Only the audited sequence (and its explicit reverse negative) may lower.
        copy = r"copied\.extend_from_slice\(values\);(?:\n    (copied\.reverse\(\);))?"
        effects = re.findall(copy, body)
        if len(effects) != 1:
            raise ValueError("changed Metal terminal readback copy")
        body = re.sub(copy, "AUDITED_COPY", body)
        result = "values.reverse" if effects[0] else "values"
        expressions.append(f"def terminalMetalReadback (values : List a) : List a := {result}")
    return body, expressions


def _items(root: Path) -> list[str]:
    sampler = (root / SAMPLER).read_text(encoding="utf-8")
    _guard_sampling_imports(
        ast.parse(sampler),
        sampler,
        extra=(
            "from ._sampling_backend import validated_probability_vector "
            "as _validated_probability_vector\n"
            "from ._sampling_backend import validated_ideal_counts as _validated_ideal_counts\n"
            "from .state import _convert_state\n"
        ),
    )
    expressions = []
    lines = Path(__file__).with_name("terminal_payload_source.sha256").read_text().splitlines()
    for line in lines:
        if not line or line.startswith("#"):
            continue
        expected, file, name = line.split()
        body, functions = _lower(file, name, _slice(root / file, name))
        if hashlib.sha256(body.encode()).hexdigest() != expected:
            raise ValueError(f"changed reviewed terminal payload: {file}:{name}")
        expressions += functions
    return expressions


def _concurrent_normalizer(root: Path) -> str:
    # Reuse the exact adapter authority already checked by the noisy runner.
    # The legacy no-argument terminal projector does not depend on it.
    file = "python/qulomb_quri/errors.py"
    manifest = (
        Path(__file__).resolve().parents[1] / "noise-source/quri_trajectory_bridge_source.sha256"
    )
    rows = [row.split() for row in manifest.read_text().splitlines() if row.split()[-1:] == [file]]
    if len(rows) != 1:
        raise ValueError(f"missing unique concurrent shot validator source: {file}")
    (expected, _) = rows[0]
    source = (root / file).read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"changed reviewed concurrent shot validator: {file}")
    (validator,) = _named(ast.parse(source), "_validate_sampler_shots")
    convert = ast.dump(ast.parse("normalized_shots = int(shots)").body[0])
    value = ast.dump(ast.parse("return normalized_shots").body[0])
    if not any(ast.dump(node) == convert for node in ast.walk(validator)) or (
        ast.dump(validator.body[-1]) != value
    ):
        raise ValueError("unsupported concurrent shot validator success")
    # Only its already-admitted nonnegative integral result is projected.
    # Validation failures and Python's int/type machinery are not Nat casts.
    return "def concurrentNormalizedShots (converted : Nat) : Nat := converted"


def _concurrent_base(root: Path) -> str:
    """Lower only the captured base of the two direct list-comprehension wrappers."""
    tree = ast.parse((root / SAMPLER).read_text(encoding="utf-8"))
    base_kind = []
    for factory, request, value in (
        ("create_concurrent_vector_sampler", "circuit", "cast(CircuitLike, circuit)"),
        ("create_concurrent_vector_state_sampler", "state", "state"),
    ):
        (outer,) = _named(tree, factory)
        body = outer.body[1:] if ast.get_docstring(outer) is not None else outer.body
        if request == "circuit":
            (wrapper,) = _named(tree, "_concurrent_sampler")
            match body:
                case [ast.Return(ast.Call(ast.Name("_concurrent_sampler"), [base], []))] if (
                    not wrapper.decorator_list
                    and ast.unparse(wrapper.args)
                    == "sampler: Callable[[CircuitLike, int], SamplerResult]"
                ):
                    capture = ast.Assign([ast.Name("sampler", ast.Store())], base)
                    body = [capture, *wrapper.body]
                case _:
                    raise ValueError(f"changed concurrent sampler wrapper: {factory}")
        if len(body) != 3 or not isinstance(body[0], ast.Assign):
            raise ValueError(f"changed concurrent sampler closure: {factory}")
        capture, inner, returned = body
        call = body[0].value
        bases = {"create_vector_sampler": "false", "create_vector_state_sampler": "true"}
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ValueError(f"missing captured standard sampler: {factory}")
        if call.func.id not in bases:
            raise ValueError(f"unsupported concurrent sampler base: {factory}")
        (standard,) = _named(tree, call.func.id)
        inner_name = "state_sampler" if bases[call.func.id] == "true" else "sampler"
        (leaf,) = [
            n for n in standard.body if isinstance(n, ast.FunctionDef) and n.name == inner_name
        ]
        zero = ast.parse(
            "normalized_shots = _validate_sampler_shots(shots)\n"
            "if normalized_shots == 0:\n    return {}"
        ).body
        if [ast.dump(n) for n in leaf.body[:2]] != [ast.dump(n) for n in zero]:
            raise ValueError(f"changed concurrent sampler zero guard: {factory}")
        expected = ast.parse(
            f"sampler = {call.func.id}(device=device, seed=seed, precision=precision)"
        ).body[0]
        if ast.dump(capture) != ast.dump(expected):
            raise ValueError(f"changed concurrent sampler capture: {factory}")
        result = f"return [sampler({value}, shots) for {request}, shots in {request}_shots]"
        if (
            not isinstance(inner, ast.FunctionDef)
            or ast.dump(returned) != ast.dump(ast.parse("return concurrent_sampler").body[0])
            or inner.name != "concurrent_sampler"
            or inner.decorator_list
            or len(inner.args.args) != 1
            or inner.args.args[0].arg != f"{request}_shots"
            or [ast.dump(node) for node in inner.body]
            != [ast.dump(node) for node in ast.parse(result).body]
        ):
            raise ValueError(f"changed direct concurrent sampler iteration: {factory}")
        base_kind.append(bases[call.func.id])
    return (
        "def concurrentBaseIsState (stateFactory : Bool) : Bool :=\n"
        f"  if stateFactory then {base_kind[1]} else {base_kind[0]}"
    )


_QURI_SAMPLING_SHA = "9d83c2ae22e818dbef1006fdd36d0154d8592af1c2bbad6250ada5cba6a4b70e"


def _locked_quri_sampling() -> bytes:
    package = distribution("quri-parts-core")
    if package.version != "0.30.0":
        raise ValueError("use the locked QURI Parts core 0.30.0")
    (member,) = [
        p for p in (package.files or ()) if str(p) == "quri_parts/core/sampling/__init__.py"
    ]
    path = cast(Path, package.locate_file(member)).resolve()
    loaded = import_module("quri_parts.core.sampling").__file__
    if not loaded or Path(loaded).resolve() != path:
        raise ValueError("different QURI sampling module loaded")
    body = path.read_bytes()
    digest = hashlib.sha256(body)
    if (
        member.hash is None
        or member.hash.mode != "sha256"
        or urlsafe_b64encode(digest.digest()).decode().rstrip("=") != member.hash.value
        or digest.hexdigest() != _QURI_SAMPLING_SHA
    ):
        raise ValueError("changed locked QURI sampling source or RECORD")
    return body


def _quri_parametric_projection(body: bytes) -> str:
    # Only the materialization at the two active assignments can vary.
    # The complete source bytes outside those delimiters remain pinned.
    source = body.decode("utf-8")
    tree = ast.parse(source)
    normalized = source
    eager = []
    for kind in ("circuit", "state"):
        suffix = "_state" if kind == "state" else ""
        nested = f"_concurrent_parametric{suffix}_sampler"
        callback = f"concurrent{suffix}_sampler"
        entry = f"create_concurrent_parametric{suffix}_sampler_from_concurrent{suffix}_sampler"
        (factory,) = _named(tree, entry)
        (inner,) = [n for n in factory.body if isinstance(n, ast.FunctionDef) and n.name == nested]
        assign, returned = inner.body
        rows = f"{kind}_shot_tuples"
        bound = f"param_{kind}.bind_parameters(param)"
        if kind == "state":
            bound = f"cast(_StateT, {bound})"
        rhs = f"({bound}, shot) for shot, param in shot_param_tuples"
        expected = f"return {callback}({rows})"
        if ast.dump(returned) != ast.dump(ast.parse(expected).body[0]):
            raise ValueError(f"unsupported QURI parametric direct call: {entry}")
        actual = ast.dump(assign)
        if actual == ast.dump(ast.parse(f"{rows} = [{rhs}]").body[0]):
            eager.append("true")
        elif isinstance(assign, ast.Assign) and actual == ast.dump(
            ast.parse(f"{rows} = ({rhs})").body[0]
        ):
            segment = ast.get_source_segment(source, assign.value)
            if segment is None or normalized.count(segment) != 1:
                raise ValueError(f"ambiguous QURI parametric generator: {entry}")
            normalized = normalized.replace(segment, "[" + segment[1:-1] + "]", 1)
            eager.append("false")
        else:
            raise ValueError(f"unsupported QURI parametric bind: {entry}")
    if hashlib.sha256(normalized.encode()).hexdigest() != _QURI_SAMPLING_SHA:
        raise ValueError("changed QURI parametric source outside the projected binding stage")
    return (
        "def quriParametricPrebind (stateFactory : Bool) : Bool :=\n"
        f"  if stateFactory then {eager[1]} else {eager[0]}"
    )


if __name__ == "__main__":
    try:
        root = Path(sys.argv[1])
        if sys.argv[2:] == ["--parametric-concurrent"]:
            definitions = [_quri_parametric_projection(_locked_quri_sampling())]
        else:
            definitions = _items(root)
            if sys.argv[2:] == ["--concurrent"]:
                definitions.extend((_concurrent_base(root), _concurrent_normalizer(root)))
            elif sys.argv[2:]:
                raise ValueError(
                    "usage: extract_terminal_payload.py ROOT [--concurrent|--parametric-concurrent]"
                )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print("import Std\n\n" + "\n".join(definitions))
