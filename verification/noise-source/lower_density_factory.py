# ruff: noqa: RUF001  # Lean uses the multiplication symbol in product types.
"""Bind the five density factories and project their accepted Rust owner lookup."""

import ast
import re
import sys
from hashlib import sha256
from pathlib import Path

from check_noise_admission import _check_sources, _projection
from lower_gpu_density import extract, squash
from negative_gpu_density import replace_once

V = Path("verification")
PY = "python/qulomb_quri/density.py"
HOST = "python/qulomb_quri/_sampling_backend.py"
BRIDGE = "python/qulomb/simulator.py"
NATIVE = "crates/qulomb-python/src/simulator/density.rs"
REQUEST = "crates/qulomb-python/src/simulator/request.rs"
ADAPTER = "python/qulomb_quri/_density_noise.py"
FACTORIES = (
    ("create_density_matrix_sampler", False, False),
    ("create_density_matrix_ideal_sampler", False, True),
    ("create_density_matrix_state_sampler", True, False),
    ("create_density_matrix_ideal_state_sampler", True, True),
)
# Pin active declarations and imports, not only the bodies with familiar names.
ACTIVE = {
    V / "pauli-egress/sources.sha256": (
        "crates/qulomb-python/src/lib.rs",
        "crates/qulomb-python/src/simulator.rs",
        REQUEST,
        "python/qulomb/__init__.py",
        "python/qulomb_quri/__init__.py",
        "python/qulomb_quri/errors.py",
        BRIDGE,
    ),
    V / "noise-source/thermal_native.sha256": (PY, NATIVE, HOST),
    V / "noise-source/bounded-kraus-source.sha256": (ADAPTER,),
}


def _fn(text: str, name: str) -> ast.FunctionDef:
    (node,) = (
        node
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    return node


def _call(fn: ast.FunctionDef, name: str) -> ast.Call:
    (call,) = (
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == name
    )
    return call


def _kwargs(call: ast.Call) -> dict[str | None, str]:
    return {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}


def _python(root: Path) -> tuple[bool, bool, list[tuple[bool, bool]]]:
    density = (root / PY).read_text()
    states = _fn(density, "_initial_state")
    match states.body[0]:
        case ast.If(test=test, body=[ast.Return(value=zero)], orelse=[]) if (
            ast.unparse(test) == "isinstance(state, CircuitQuantumState)"
            and ast.unparse(zero) == "(None, None, 0)"
        ):
            pass
        case _:
            raise ValueError("changed circuit-state initialization")
    if [ast.unparse(arg) for arg in _call(states, "np.asarray").args] != ["state.vector"]:
        raise ValueError("changed QURI vector read")
    transact = _fn(density, "_density_request")
    shared = {
        "device": "device",
        "precision": "precision",
        "probabilities": "probabilities",
        "pauli_terms": "normalized_terms",
        "max_memory_bytes": "max_memory_bytes",
        "adapter_owned_bytes": "adapter_owned_bytes",
    }
    preflight = _call(transact, "Simulator._preflight_density_matrix")
    execute = _call(transact, "Simulator._run_density_matrix")
    if (
        [ast.unparse(arg) for arg in preflight.args] != ["circuit"]
        or [ast.unparse(arg) for arg in execute.args] != ["circuit"]
        or _kwargs(preflight)
        != shared | {"initial_state": "state_source", "channel_specs": "plan.channel_specs"}
        or _kwargs(execute)
        != shared | {"initial_state": "statevector", "channel_applications": "applications"}
    ):
        raise ValueError("density preflight/run changed request roles")
    estimate = _fn(density, "estimator")
    sample = _fn(density, "sampler")
    for fn, requirements in (
        (
            estimate,
            {"probabilities": "False", "pauli_terms": "terms", "initial_state": "state"},
        ),
        (sample, {"probabilities": "True", "initial_state": "initial_state"}),
    ):
        dispatch = _call(fn, "_density_request")
        if [ast.unparse(arg) for arg in dispatch.args] != [
            "quri_circuit",
            "noise_model",
        ] or not requirements.items() <= _kwargs(dispatch).items():
            raise ValueError(f"changed density request route: {fn.name}")
    _call(estimate, "ExactEstimate")
    validate = _fn(density, "_validated_probabilities")
    first = validate.body[0]
    if not isinstance(first, ast.If) or not (
        ast.unparse(first.test) == "probabilities is None"
        and len(first.body) == 1
        and isinstance(first.body[0], ast.Raise)
        and ast.unparse(first.body[0].exc).startswith("BackendContractError(")
        and not first.orelse
    ):
        raise ValueError("omitted requested density diagonal no longer raises BackendContractError")
    check = _call(sample, "_validated_probabilities")
    weigh = _call(sample, "_sampling_backend.host_ideal_result")
    draw = _call(sample, "_sampling_backend.host_sample_counts")
    if (
        [ast.unparse(arg) for arg in check.args] != ["probabilities"]
        or _kwargs(check) != {"circuit": "circuit", "precision": "precision"}
        or [ast.unparse(arg) for arg in weigh.args] != ["validated", "normalized_shots"]
        or [ast.unparse(arg) for arg in draw.args] != ["rng", "validated", "normalized_shots"]
        or check.lineno >= min(weigh.lineno, draw.lineno)
    ):
        raise ValueError("density sampling must validate the same diagonal before either consumer")
    found = []
    for factory, state, ideal in FACTORIES:
        call = _call(_fn(density, factory), "_density_sampler")
        flags = _kwargs(call)
        if (flags["state_sampler"], flags["ideal"], flags["seed"]) != (
            str(state),
            str(ideal),
            "None" if ideal else "seed",
        ):
            raise ValueError(f"changed density factory mode: {factory}")
        found.append((flags["state_sampler"] == "True", flags["ideal"] == "True"))
    return (
        _kwargs(_call(estimate, "_density_request"))["probabilities"] == "True",
        _kwargs(_call(sample, "_density_request"))["probabilities"] == "True",
        found,
    )


def _roles(source: str) -> tuple[str, list[str]]:
    # Recognize the exact append/index/borrow chain. The semantic control
    # changes only the accessed Rust index, not a proof or fixture bit.
    run = extract(source, "run")
    order = (
        "validate_initial_state(",
        "validate_density_support(self.device.as_str(), precision, &circuit.inner)",
        "let (estimated_native_bytes, bridge_overhead) = preflight_density_memory(",
        "let native_limit = max_memory_bytes.map(|limit| limit - bridge_overhead);",
        "let initial_state = request::prepare_initial_state(",
        "let mut channels = Vec::with_capacity(channel_applications.len());",
        "for (after_gate, targets, operators) in channel_applications {",
        "for operator in 0..shape[0] {",
        "for row in 0..dimension {",
        "for column in 0..dimension {",
        "real.push(value.re);",
        "imaginary.push(value.im);",
        "kraus_operators.push(KrausOperator::new(real, imaginary).map_err(to_py_err)?);",
        "let channel = KrausChannel::new(targets, kraus_operators).map_err(to_py_err)?;",
        "application_indices.push((after_gate, channels.len()));",
        "channels.push(channel);",
        "let applications = application_indices",
        "circuit: &circuit.inner,",
        "initial_state: initial_state.as_borrowed(),",
        "channel_applications: &applications,",
        "max_memory_bytes: native_limit,",
        "validate_density_request(&density_request).map_err(to_py_err)?;",
        ".detach(|| match self.device.as_str() {",
        "let (trace, output_probabilities, expectations) = result.into_parts();",
    )
    if (
        "letvalue=view[(operator,row,column)];real.push(value.re);imaginary.push(value.im);"
        not in squash(run)
    ):
        raise ValueError("changed density coefficient copy")
    if any(run.count(snippet) != 1 for snippet in order):
        raise ValueError("changed density request stages or operands")
    positions = [run.index(snippet) for snippet in order]
    if sorted(positions) != positions:
        raise ValueError("changed density request stage order")
    (subscript,) = re.findall(
        r"\.map\(\|\(after_gate, index\)\| \{\s*"
        r"DensityChannelApplication::new\(\*after_gate, &channels\[(\*index|0)\]\)\s*"
        r"\}\)\s*\.collect::<Vec<_>>\(\)",
        run,
    )
    body = squash(run)
    roles = {
        "run_cpu": "cpu",
        "qulomb_core::simulator::metal::run_density": "metal",
        "qulomb_core::simulator::density::run_cuda": "cuda",
        "qulomb_core::simulator::density::run_vulkan": "vulkan",
    }
    execution = []
    for device in ("cpu", "metal", "cuda", "vulkan"):
        # The exact source identity above covers cfg, unavailable branches,
        # and map_err. Only the successfully entered configured arm is lowered.
        prefix = f'"{device}"=>'
        if device == "metal":
            prefix += '{#[cfg(feature="' + device + '")]{'
        elif device in ("cuda", "vulkan"):
            prefix = '#[cfg(feature="' + device + '")]' + prefix
        (callee,) = re.findall(re.escape(prefix) + r"([a-z_:]+)\(density_request\)", body)
        execution.append(roles[callee])
    return ("_index" if subscript == "*index" else "0"), execution


def _initial_planes(source: str) -> str:
    # Direct enum match only. Whole request.rs is approved independently;
    # admit the named positional substitutions only in the negative projection.
    body = squash(extract(source, "as_borrowed"))
    match = re.fullmatch(
        r"pub\(super\)fnas_borrowed\(&self\)->InitialState<'_>\{matchself\{"
        r"Self::Zero=>InitialState::Zero,"
        r"Self::Basis\(index\)=>InitialState::Basis\(\*index\),"
        r"Self::F32StateVector\{re,im\}=>InitialState::F32StateVector\{(re,im|re:im,im:re)\},"
        r"Self::F64StateVector\{re,im\}=>InitialState::F64StateVector\{(re,im|re:im,im:re)\},"
        r"\}\}",
        body,
    )
    if not match:
        raise ValueError("changed OwnedInitialState borrow grammar")

    prepared = squash(extract(source, "prepare_initial_state"))
    for repr_bits in (32, 64):
        split = squash(extract(source, f"try_split_complex{repr_bits}"))
        if (
            split.count("forvalueinvalues{re.push(value.re);im.push(value.im);}Ok((re,im))") != 1
            or prepared.count(
                f"let(re,im)=try_split_complex{repr_bits}(values.iter().copied())?;"
                f"Ok(OwnedInitialState::F{repr_bits}StateVector{{re,im}})"
            )
            != 1
        ):
            raise ValueError(f"changed ordered f{repr_bits} owner creation")
    f32, f64 = ("re im" if pair == "re,im" else "im re" for pair in match.groups())
    return f"""inductive InitialPlanes (A B : Type) where
  | zero | basis (index : Nat)
  | f32 (re im : List A)
  | f64 (re im : List B)
def borrowInitial : InitialPlanes A B → InitialPlanes A B
  | .zero => .zero
  | .basis i => .basis i
  | .f32 re im => .f32 {f32}
  | .f64 re im => .f64 {f64}
"""


def _retention(density: str, host: str) -> str:
    factory = _fn(density, "_density_sampler")
    init, entry, returned = factory.body
    if (
        ast.unparse(init) != "rng = np.random.default_rng(seed) if not ideal else None"
        or not isinstance(entry, ast.FunctionDef)
        or entry.name != "sampler"
        or ast.unparse(returned) != "return sampler"
    ):
        raise ValueError("density factory must construct and capture one generator")
    start = [ast.unparse(item) for item in entry.body[:2]]
    if start != [
        "normalized_shots = _validate_sampler_shots(shots)",
        "if normalized_shots == 0:\n    return {}",
    ]:
        raise ValueError("density sampler must validate and return zero before work")
    draw = _call(entry, "_sampling_backend.host_sample_counts")
    last = entry.body[-1]
    if not isinstance(last, ast.Return) or last.value is not draw:
        raise ValueError("density standard call must use the final draw result")
    receiver, *args = [ast.unparse(arg) for arg in draw.args]
    if args != ["validated", "normalized_shots"] or receiver not in (
        "rng",
        "np.random.default_rng(seed)",
    ):
        raise ValueError("unrecognized density generator receiver or draw arguments")
    allowed = [draw.args[0]] if receiver == "rng" else []
    match entry.body[-2]:
        case ast.If(test=ast.Compare(left=guard) as test) if ast.unparse(test) == "rng is None":
            allowed.append(guard)
        case _:
            raise ValueError("density sampler no longer guards the captured generator")
    observed = [node for node in ast.walk(entry) if isinstance(node, ast.Name) and node.id == "rng"]
    if set(observed) != set(allowed) or any(
        isinstance(node, ast.Nonlocal) for node in ast.walk(entry)
    ):
        raise ValueError("density sampler accesses the generator outside its final draw")
    method = _fn(host, "host_sample_counts")
    if ast.get_docstring(method) is None or [ast.unparse(item) for item in method.body[1:]] != [
        "dense_counts = rng.multinomial(shots, probabilities)",
        "return {index: int(count) for index, count in enumerate(dense_counts) if int(count) > 0}",
    ]:
        raise ValueError("host sampling must invoke the supplied generator exactly once")
    return (
        "namespace ActualDensityFactory\n"
        f"def sourceRetainsRng : Bool := {str(receiver == 'rng').lower()}\n"
        # The first checked direct call has no catch or fallback. Its actual
        # validator stays a checked source input; Python validation is opaque.
        "def sourceShotValidation {E : Type} (reached : Except E Nat) : Except E Nat := reached\n"
        "def sourceHostCalls : Nat := 1\nend ActualDensityFactory\n"
    )


def _render(source: str, request: str, flags: tuple[bool, bool, list[tuple[bool, bool]]]) -> str:
    index, execution = _roles(source)
    ask_estimate, ask_sample, samplers = flags
    modes = ", ".join(f"({str(a).lower()}, {str(b).lower()})" for a, b in samplers)
    arms = "".join(
        f"  | .{tag} => {callee}\n"
        for tag, callee in zip(("cpu", "metal", "cuda", "vulkan"), execution, strict=True)
    )
    return (
        "import Std\nnamespace ActualDensityFactory\n"
        f"def slot (_index : Nat) : Nat := {index}\n"
        f"def samplerModes : List (Bool × Bool) := [{modes}]\n"
        f"def estimateDiagonal : Bool := {str(ask_estimate).lower()}\n"
        f"def sampleDiagonal : Bool := {str(ask_sample).lower()}\n"
        "inductive Device where\n  | cpu | metal | cuda | vulkan\n"
        "def chosen (cpu metal cuda vulkan : A) : Device → A\n"
        + arms
        + _initial_planes(request)
        + "end ActualDensityFactory\n"
    )


def main(root: Path, out: Path) -> None:
    """Lower the reviewed active source, then the semantic owner control."""
    for manifest, paths in ACTIVE.items():
        rows = [line.split() for line in (root / manifest).read_text().splitlines()]
        for path in paths:
            (expected,) = [row[0] for row in rows if row[1:2] == [path] and row[2:] in ([], ["*"])]
            if sha256((root / path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"changed active density factory source: {path}")
    adapter = (root / ADAPTER).read_text()
    # The admission module already checks the adapter/library request and
    # typed native error identities. No nested cargo or new policy here.
    _check_sources(root, adapter)
    _projection(root, adapter)
    states = _python(root)
    stock = (root / NATIVE).read_text()
    mutant = replace_once(
        stock, "new(*after_gate, &channels[*index])", "new(*after_gate, &channels[0])"
    )
    request_stock = (root / REQUEST).read_text()
    request_swap = replace_once(
        request_stock,
        "=> InitialState::F32StateVector { re, im },",
        "=> InitialState::F32StateVector { re: im, im: re },",
    )
    density = (root / PY).read_text()
    host = (root / HOST).read_text()
    retained = _retention(density, host)
    reset = replace_once(
        density,
        "host_sample_counts(rng, validated, normalized_shots)",
        "host_sample_counts(np.random.default_rng(seed), validated, normalized_shots)",
    )
    model = _render(stock, request_stock, states)
    (out / "ActualDensityFactory.lean").write_text(model + retained)
    (out / "WrongDensityFactory.lean").write_text(_render(mutant, request_stock, states) + retained)
    (out / "WrongInitialPlanes.lean").write_text(_render(stock, request_swap, states) + retained)
    (out / "WrongDensityRng.lean").write_text(model + _retention(reset, host))
    (out / "wrong-owner.Rust.txt").write_text(extract(mutant, "run"))
    (out / "wrong-initial.Rust.txt").write_text(extract(request_swap, "as_borrowed"))
    print(
        "Density factories: active bindings, owner subscript and borrowed initial planes projected"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
