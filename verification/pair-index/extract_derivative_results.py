"""Project the locked QURI derivative coefficient and result-join expressions."""

from __future__ import annotations

import ast
import hashlib
import importlib
import runpy
import sys
from math import cos, sin
from pathlib import Path
from unittest.mock import patch

from extract_estimator_helpers import admitted_sources
from extract_prepared_ownership import check as check_prepared_owner
from extract_prepared_ownership import check_boundary as check_prepared_boundary

SHIFT = "circuit/parameter_shift.py"
GRAD = "core/estimator/gradient.py"
HESS = "core/estimator/hessian.py"
HERE = Path(__file__).resolve().parent
OWNER = HERE.parents[1] / "python/qulomb_quri/estimator.py"


def _function(source: bytes, name: str, owner: str = "") -> ast.FunctionDef:
    scope: ast.AST = ast.parse(source)
    if owner:
        (scope,) = [
            node
            for node in ast.walk(scope)
            if isinstance(node, ast.ClassDef) and node.name == owner
        ]
    (found,) = [
        node
        for node in ast.walk(scope)
        if isinstance(node, ast.FunctionDef) and node.name == name and not node.decorator_list
    ]
    return found


def _present(tree: ast.AST, statements: tuple[str, ...]) -> None:
    actual = {ast.dump(node, include_attributes=False) for node in ast.walk(tree)}
    for statement in statements:
        (wanted,) = ast.parse(statement).body
        if ast.dump(wanted, include_attributes=False) not in actual:
            raise ValueError(f"unrecognized QURI derivative source: {statement}")


def _axis_pipeline(fn: ast.FunctionDef, source: str) -> None:
    """Bind each source stage once, in order and without an alternate producer."""
    expected = ast.parse(source).body
    names = [
        assignment.targets[0].id
        for assignment in expected
        if isinstance(assignment, ast.Assign) and isinstance(assignment.targets[0], ast.Name)
    ]
    stations = []
    for assignment, name in zip(expected, names, strict=True):
        targets = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and node.id == name
        ]
        direct = [
            (index, step)
            for index, step in enumerate(fn.body)
            if isinstance(step, ast.Assign) and step.targets == targets
        ]
        if len(targets) != 1 or len(direct) != 1:
            raise ValueError(f"alternate derivative axis producer: {fn.name}/{name}")
        index, step = direct[0]
        if ast.dump(step) != ast.dump(assignment):
            raise ValueError(f"unrecognized derivative axis producer: {fn.name}/{name}")
        if any(
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == name
            for node in ast.walk(fn)
        ):
            raise ValueError(f"unrecognized derivative axis access: {fn.name}/{name}")
        stations.append(index)
    if stations != sorted(stations):
        raise ValueError(f"changed derivative axis stage order: {fn.name}")


def _public_leaf() -> None:
    # Reuse the Pauli egress custody for the actual public factory, prepared
    # execution and error translation. A named method can remain intact
    # while a late binding changes which implementation the leaf calls.
    root = HERE.parents[1]
    manifest = root / "verification/pauli-egress/sources.sha256"
    rows = [line.split() for line in manifest.read_text().splitlines() if line and line[0] != "#"]
    for relative in (
        "python/qulomb_quri/__init__.py",
        "python/qulomb_quri/estimator.py",
        "python/qulomb_quri/_estimator_execution.py",
        "python/qulomb_quri/_estimator_result.py",
        "python/qulomb/__init__.py",
        "python/qulomb/simulator.py",
        "python/qulomb/_prepared_state.py",
        "python/qulomb/_error_translation.py",
        "python/qulomb/errors.py",
    ):
        (expected,) = [digest for digest, path, item in rows if path == relative and item == "*"]
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unrecognized public derivative estimator: {relative}")
    check_prepared_owner(OWNER)
    check_prepared_boundary(root)


def lower(sources: dict[str, bytes]) -> str:
    """Recognize only the named live operations used by the Lean models."""
    shift = _function(sources[SHIFT], "_get_derivative")
    signs = [
        ast.unparse(node.iter)
        for node in ast.walk(shift)
        if isinstance(node, ast.For) and ast.unparse(node.target) == "sign"
    ]
    if signs != ["(1, -1)"]:
        raise ValueError("unrecognized source shift signs")
    (update,) = [
        node
        for node in ast.walk(shift)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "new_shift"
    ]
    # Materialization below is still k * pi/2. Keep the step itself in
    # the Lean term so a wrong step of the same shape is distinguishable.
    scales = {
        "s.get(raw_p, 0) + sign": 1,
        "s.get(raw_p, 0) + 2 * sign": 2,
    }
    scale = scales.get(ast.unparse(update.value))
    if scale is None:
        raise ValueError("unrecognized occurrence shift step")
    _present(
        shift,
        (
            """for shifts, coef in self.shifts_with_coef:
    for raw_p in self.param_mapping.out_params:
        c = _get_linear_deriv(deriv_mapping, raw_p)
        if c == 0.0:
            continue
        for sign in (1, -1):
            s = dict(shifts)
            new_shift = s.get(raw_p, 0) + STEP
            if new_shift == 0:
                del s[raw_p]
            else:
                s[raw_p] = new_shift
            key = frozenset(s.items())
            new_shifts_map[key] = new_shifts_map.get(key, 0) + coef * c * sign / 2.0""".replace(
                "STEP", "sign" if scale == 1 else "2 * sign"
            ),
        ),
    )
    mapping = sources["circuit/parameter_mapping.py"]
    _present(
        _function(mapping, "m", "LinearParameterMapping"),
        (
            "in_param_vals = {**param_vals, CONST: 1.0}",
            """for out_param in out_params:
    fn = mapping[out_param]
    if isinstance(fn, Parameter):
        v = in_param_vals[fn]
    else:
        v = sum(c * in_param_vals[p] for p, c in fn.items())
    out_param_vals[out_param] = v""",
        ),
    )
    _present(
        _function(sources[SHIFT], "_get_linear_deriv"),
        ("if param not in deriv.mapping:\n    return 0.0", "return fn[CONST]"),
    )
    _present(
        _function(mapping, "get_derivatives", "LinearParameterMapping"),
        (
            "new_mappings[fn][out_param] = {CONST: 1.0}",
            "new_mappings[p][out_param] = {CONST: c}",
            "return [LinearParameterMapping._from_immutable_data(in_params, out_params, "
            "MappingProxyType(new_mappings[p])) for p in self.in_params]",
        ),
    )
    axis_derivatives = _function(sources[SHIFT], "get_derivatives")
    _axis_pipeline(axis_derivatives, "deriv_mappings = self.param_mapping.get_derivatives()")
    (only_return,) = [node for node in ast.walk(axis_derivatives) if isinstance(node, ast.Return)]
    _present(
        only_return,
        ("return [self._get_derivative(deriv_mapping) for deriv_mapping in deriv_mappings]",),
    )
    _present(
        _function(sources[SHIFT], "get_shifted_parameters_and_coef"),
        (
            "d[out_p] = d[out_p] + shift * math.pi / 2",
            "shifted_vars = tuple(d[out_p] for out_p in self.param_mapping.out_params)",
            "result.append((shifted_vars, coef))",
        ),
    )
    _present(
        _function(
            sources["core/state/state_parametric.py"],
            "with_primitive_circuit",
            "ParametricCircuitQuantumState",
        ),
        (
            "return ParametricCircuitQuantumState("
            "self._n_qubits, self._circuit.primitive_circuit())",
        ),
    )
    grad = _function(sources[GRAD], "parameter_shift_gradient_estimates")
    _axis_pipeline(
        grad,
        """
derivatives = parameter_shift.get_derivatives()
shifted_params_and_coefs = [d.get_shifted_parameters_and_coef(params) for d in derivatives]
gate_params_list = list(gate_params)
    """,
    )
    _present(
        grad,
        (
            "gate_params.add(p)",
            "raw_param_state = state.with_primitive_circuit()",
            "estimates = estimator(op, cast(_ParametricStateT, raw_param_state), gate_params_list)",
            "estimates_dict = dict(zip(gate_params_list, estimates))",
            """for params_and_coefs in shifted_params_and_coefs:
    g = 0.0 + 0.0j
    var = 0.0
    for p, c in params_and_coefs:
        g += estimates_dict[p].value * c
        var += (estimates_dict[p].error ** 2) * abs(c) ** 2
    grad.append(g)
    err_diag.append(np.sqrt(var))""",
            "return _Estimates(grad, np.diag(err_diag).tolist())",
        ),
    )
    hess = _function(sources[HESS], "parameter_shift_hessian_estimates")
    _axis_pipeline(
        hess,
        """
derivatives = [derivs_i.get_derivatives() for derivs_i in parameter_shift.get_derivatives()]
shifted_params_and_coeffs_list = [
    [deriv.get_shifted_parameters_and_coef(params) for deriv in derivs] for derivs in derivatives
]
uniq_g_params_list = list(uniq_g_params)
    """,
    )
    _present(
        hess,
        (
            "uniq_g_params.add(p)",
            "raw_param_state = cast(_ParametricStateT, state.with_primitive_circuit())",
            "estimates = estimator(op, raw_param_state, uniq_g_params_list)",
            "estimates_dict = dict(zip(uniq_g_params_list, estimates))",
            "g += estimates_dict[p].value * c",
            """for i in range(len(derivatives)):
    for j in range(len(derivatives)):
        g = 0.0 + 0.0j
        for p, c in shifted_params_and_coeffs_list[i][j]:
            g += estimates_dict[p].value * c
        hessian[i, j] = g""",
            "hessian = np.zeros((len(derivatives), len(derivatives)), dtype=np.complex128)",
            "return _MatrixEstimates(hessian.tolist(), None)",
        ),
    )
    central = _function(sources[GRAD], "numerical_gradient_estimates")
    _present(
        central,
        (
            """for i in range(len(params)):
    a = list(params)
    a[i] = params[i] + (delta * 0.5)
    v.append(a)
    a = list(params)
    a[i] = params[i] - (delta * 0.5)
    v.append(a)""",
            "estimates = list(estimator(op, state, v))",
            """for i in range(len(params)):
    d = estimates[2 * i].value - estimates[2 * i + 1].value
    grad.append(d / delta)
    var = (estimates[2 * i].error ** 2) + (estimates[2 * i + 1].error ** 2)
    err_diag.append(np.sqrt(var) / delta)""",
            "return _Estimates(grad, np.diag(err_diag).tolist())",
        ),
    )
    _public_leaf()  # The actual failure stays an error before the host fold.
    return f"""namespace DerivativeSource
def occurrenceStep (sign : Int) : Int := {scale} * sign
def shiftedWeight (weight slope sign : Rat) : Rat := weight * slope * sign / 2
def accumulate (value coefficient result : Rat) : Rat := result + value * coefficient
def central (plus minus delta : Rat) : Rat := (plus - minus) / delta
def gradientAxes (f : A → B) (axes : List A) : List B :=
  axes.map f
def hessianAxes (f : A → A → B) (axes : List A) : List (List B) :=
  axes.map (fun i => axes.map (fun j => f i j))
end DerivativeSource"""


def _replace(audited: str, before: str, after: str) -> str:
    if audited.count(before) != 1:
        raise ValueError(f"ambiguous derivative negative: {before}")
    return audited.replace(before, after, 1)


def _compile(name: str, source: str) -> dict[str, object]:
    scope = vars(importlib.import_module(name)).copy()
    exec(compile(source, f"<{name} derivative negative>", "exec"), scope)
    return scope


def _mutant(sources: dict[str, bytes], path: str, before: str, after: str) -> dict[str, object]:
    name = "quri_parts." + path.removesuffix(".py").replace("/", ".")
    return _compile(name, _replace(sources[path].decode(), before, after))


def _axis_witness(fixture: dict[str, object], hessian: object, precision: str, width: int) -> None:
    circuit = fixture["LinearMappedParametricQuantumCircuit"](1)
    params = circuit.add_parameters(*("x", "y", "z", "w")[:width])
    for axis, param in enumerate(params):
        if axis == 1:
            circuit.add_ParametricRZ_gate(0, {param: 1})
        else:
            circuit.add_ParametricRY_gate(0, {param: 1})
    state = fixture["ParametricCircuitQuantumState"](1, circuit)
    op = fixture["pauli_label"]("Z0")
    point = (0.0, 0.0, 0.1, 0.2)[:width]
    with fixture["create_vector_estimator"](device="cpu", precision=precision) as base:
        batch = fixture["create_general_estimator_from_estimator"](
            base
        ).concurrent_parametric_estimator
        grad = fixture["create_parameter_shift_gradient_estimator"](batch)(op, state, point)
        matrix = hessian(batch)(op, state, point)
    # Bloch Z after RY(x), RZ(y), RY(z) [and RY(w)]:
    # cos(x)cos(t)-sin(x)cos(y)sin(t), t=z [or z+w].
    c, s = cos(sum(point[2:])), sin(sum(point[2:]))
    tolerance = 1e-5 if precision == "f32" else 1e-12
    want_grad = [-s if j != 1 else 0.0 for j in range(width)]
    want_hessian = [[-c if 1 not in (i, j) else 0.0 for j in range(width)] for i in range(width)]
    fixture["np"].testing.assert_allclose(grad.values, want_grad, atol=tolerance, rtol=0)
    dimensions = [len(row) for row in matrix.values]
    if dimensions != [width] * width:
        raise AssertionError(
            f"independent full Hessian shape: got {dimensions}, expected {width}x{width}"
        )
    fixture["np"].testing.assert_allclose(
        matrix.values,
        want_hessian,
        atol=tolerance,
        rtol=0,
        err_msg="independent full derivative Hessian",
    )


def _late_error(fixture: dict[str, object]) -> None:
    module = importlib.import_module("qulomb_quri.estimator")
    execute = module._execution._estimate_native_general_pauli_terms
    error = fixture["ExecutionError"](
        "injected late derivative leaf error",
        error_code="backend_execution_failed",
        category="runtime",
    )
    events = []

    def later_failure(**kwargs: object) -> object:
        if len(events) == 1:
            events.append("typed failure")
            raise error
        result = execute(**kwargs)
        events.append("native success")
        return result

    def call() -> object:
        with (
            patch.object(module._execution, "_estimate_native_general_pauli_terms", later_failure),
            fixture["create_vector_estimator"](device="cpu", precision="f64") as base,
        ):
            batch = fixture["create_general_estimator_from_estimator"](
                base
            ).concurrent_parametric_estimator
            gradient = fixture["create_parameter_shift_gradient_estimator"](batch)
            return gradient(
                fixture["pauli_label"]("X0"), fixture["_mixed_circuit"](), (0.37, -0.19)
            )

    try:
        call()
    except fixture["ExecutionError"] as observed:
        if observed is not error or events != ["native success", "typed failure"]:
            raise ValueError("shifted estimator changed the first typed failure") from observed
    else:
        raise ValueError("real shifted estimator must not return after a later typed failure")
    unsafe_owner = _compile(
        module.__name__,
        _replace(
            OWNER.read_text(),
            "self._release_cached_best_effort()\n            raise",
            "self._release_cached_best_effort()\n            return ExactEstimate(value=0j)",
        ),
    )
    events.clear()
    with patch.object(
        module._VectorEstimator, "__call__", unsafe_owner["_VectorEstimator"].__call__
    ):
        result = call()
    if len(result.values) != 2 or events != [
        "native success",
        "typed failure",
        "native success",
        "native success",
    ]:
        raise ValueError("mutated owner must produce the false success this witness distinguishes")
    print("real second shifted reduction error: stock stops at 2, mutant publishes after 4")


def behavior(sources: dict[str, bytes]) -> None:
    """Discriminate changes in the actual imported host functions, off-device."""
    root = HERE.parents[1]
    with patch.object(sys, "path", [str(root), *sys.path]):
        fixture = runpy.run_path(str(root / "tests/quri/test_estimator_helpers.py"))
    fixture_fn = fixture["test_estimator_helpers_keep_batch_order_and_mixed_derivatives"]
    for precision in ("f32", "f64"):
        fixture_fn(precision)
        for width in (3, 4):
            _axis_witness(
                fixture, fixture["create_parameter_shift_hessian_estimator"], precision, width
            )
    fixture["test_estimator_helpers_admission_and_first_leaf_failure"]()
    _late_error(fixture)
    truncated = _replace(
        sources[HESS].decode(),
        "for j in range(len(derivatives)):",
        "for j in range(min(2, len(derivatives))):",
    )
    try:
        lower({**sources, HESS: truncated.encode()})
    except ValueError as problem:
        if "for j in range(len(derivatives))" not in str(problem):
            raise
    else:
        raise ValueError("source refinement accepted a truncated Hessian")
    truncated_factory = _compile("quri_parts.core.estimator.hessian", truncated)[
        "create_parameter_shift_hessian_estimator"
    ]
    try:
        _axis_witness(fixture, truncated_factory, "f64", 3)
    except AssertionError as mismatch:
        if "independent full derivative Hessian" not in str(mismatch):
            raise
        print("truncated Hessian column rejected by source check and independent third-axis result")
        print(mismatch)
    else:
        raise ValueError("three-axis witness accepted a truncated Hessian")
    sliced = _replace(
        sources[HESS].decode(),
        "for derivs_i in parameter_shift.get_derivatives()",
        "for derivs_i in parameter_shift.get_derivatives()[:3]",
    )
    try:
        lower({**sources, HESS: sliced.encode()})
    except ValueError as problem:
        if "parameter_shift_hessian_estimates/derivatives" not in str(problem):
            raise
    else:
        raise ValueError("source refinement accepted a sliced Hessian producer")
    sliced_factory = _compile("quri_parts.core.estimator.hessian", sliced)[
        "create_parameter_shift_hessian_estimator"
    ]
    try:
        _axis_witness(fixture, sliced_factory, "f64", 4)
    except AssertionError as mismatch:
        if "independent full Hessian shape: got [3, 3, 3], expected 4x4" not in str(mismatch):
            raise
        print("sliced Hessian producer rejected by source check and independent four-axis shape")
        print(mismatch)
    else:
        raise ValueError("four-axis witness accepted a sliced Hessian producer")
    print(f"four-axis reference includes D[3,3]={-cos(0.1 + 0.2):.16g}: CPU f32/f64")
    print("public mixed affine gradient, Hessian & central difference: CPU f32/f64")
    print("existing estimator admission & first failure: CPU")
    shift = importlib.import_module("quri_parts.circuit.parameter_shift")
    coalescing = _mutant(sources, SHIFT, "new_shifts_map.get(key, 0) + coef", "coef")
    wrong_hessian = _mutant(
        sources,
        HESS,
        "dict(zip(uniq_g_params_list, estimates))",
        "dict(zip(reversed(uniq_g_params_list), estimates))",
    )
    wrong_central = _mutant(
        sources,
        GRAD,
        "estimates[2 * i].value - estimates[2 * i + 1].value",
        "estimates[2 * i + 1].value - estimates[2 * i].value",
    )
    mutations = (
        (
            "coalescing",
            patch.object(
                shift.ShiftedParameters,
                "_get_derivative",
                coalescing["ShiftedParameters"]._get_derivative,
            ),
        ),
        (
            "point-to-estimate association",
            patch.dict(
                fixture_fn.__globals__,
                {
                    "create_parameter_shift_hessian_estimator": wrong_hessian[
                        "create_parameter_shift_hessian_estimator"
                    ]
                },
            ),
        ),
        (
            "central plus/minus",
            patch.dict(
                fixture_fn.__globals__,
                {
                    "create_numerical_gradient_estimator": wrong_central[
                        "create_numerical_gradient_estimator"
                    ]
                },
            ),
        ),
    )
    for name, context in mutations:
        try:
            with context:
                fixture_fn("f64")
        except AssertionError:
            print(f"real altered QURI source rejected by independent observable: {name}")
        else:
            raise ValueError(f"false green for {name}")


if __name__ == "__main__":
    sources = admitted_sources(
        GRAD, HESS, SHIFT, "circuit/parameter_mapping.py", "core/state/state_parametric.py"
    )
    if len(sys.argv) == 1:
        print(lower(sources))
    elif sys.argv[1:] == ["--behavior"]:
        behavior(sources)
    else:
        raise SystemExit("usage: extract_derivative_results.py [--behavior]")
