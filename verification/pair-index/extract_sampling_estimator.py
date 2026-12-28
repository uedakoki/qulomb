"""Project the locked QURI sampling estimator from allocation through lazy results."""

import ast
import hashlib
import sys
from base64 import urlsafe_b64encode
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

from extract_estimator_helpers import _check, _implementation

SAMPLING = "quri_parts/core/estimator/sampling/"
ESTIMATOR = f"{SAMPLING}estimator.py"
PAULI = f"{SAMPLING}pauli.py"
STATISTICS = "quri_parts/core/utils/statistics.py"
PINS = {
    f"{SAMPLING}__init__.py": "02e6a1c67e07aa8491a5134575483569b210d98b299e7cb414e4362c439ff452",
    ESTIMATOR: "99eff8ae9bdc05b4218aab40d93b19302acd64f07789547e4ded6c1823f6a636",
    PAULI: "f63d4eb4ea0fdbbe14ddf8069e8448349118dcf40898bda1ae8c2ae2f15fe002",
    STATISTICS: "24e0d8308b26be86b56de71790477c5d3977581c5a47dd2a382255893905aed4",
    f"{SAMPLING}estimator_helpers.py": (
        "64478b74a7598eee2d1a61905ac0e101ba93ede13641ecadd8689b3ffe00cc5f"
    ),
    "quri_parts/core/estimator/utils.py": (
        "2127d28c0da04653e9a6f0a9c838e9d6924b5fd530fb20c9b23065578547be58"
    ),
}
ALLOC_ARGS = "op, measurements, shots_allocator, total_shots"


def installed() -> dict[str, bytes]:
    """Load only the exact active files from the pinned installation."""
    if not __debug__:
        raise ValueError("QURI sampling estimator width checks require Python assertions")
    d = distribution("quri-parts-core")
    if d.version != "0.30.0":
        raise ValueError("verify sampling estimator with locked QURI Parts core 0.30.0")
    paths = {}
    for name, expected in PINS.items():
        (member,) = [p for p in d.files or () if str(p) == name]
        path = d.locate_file(member).resolve()
        module_name = name.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        loaded = import_module(module_name).__file__
        body = path.read_bytes()
        digest = hashlib.sha256(body)
        if (
            loaded is None
            or Path(loaded).resolve() != path
            or digest.hexdigest() != expected
            or member.hash is None
            or member.hash.mode != "sha256"
            or member.hash.value != urlsafe_b64encode(digest.digest()).decode().rstrip("=")
        ):
            raise ValueError(f"changed active locked QURI sampling estimator source/RECORD: {name}")
        paths[name] = body
    prefix = "quri_parts.core."
    estimator = import_module(prefix + "estimator.sampling.estimator")
    pauli = import_module(prefix + "estimator.sampling.pauli")
    stats = import_module(prefix + "utils.statistics")
    if (
        estimator.general_pauli_sum_expectation_estimator
        is not pauli.general_pauli_sum_expectation_estimator
        or estimator.general_pauli_sum_sample_variance
        is not pauli.general_pauli_sum_sample_variance
        or pauli.count_var is not stats.count_var
    ):
        raise ValueError("changed active QURI sampling result binding")
    return paths


def result_projection(module: ast.Module, sources: dict[str, bytes]) -> str:
    """Keep both properties tied to the exact original group, reconstructor and counts."""
    (estimate,) = [
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "_Estimate"
    ]

    def method(name: str) -> ast.FunctionDef:
        (node,) = [f for f in estimate.body if isinstance(f, ast.FunctionDef) and f.name == name]
        return node

    _check(
        method("__init__").body,
        """
self._op = op
self._const = const
self._pauli_sets = pauli_sets
self._pauli_recs = pauli_recs
self._sampling_counts = sampling_counts
""",
    )
    value = method("value")
    error = method("error")
    for accessor in (value, error):
        if [ast.unparse(d) for d in accessor.decorator_list] != ["cached_property"]:
            raise ValueError("changed QURI sampling estimate accessor")
    _check(
        value.body,
        """
val = self._const
for pauli_set, pauli_rec, counts in zip(
    self._pauli_sets, self._pauli_recs, self._sampling_counts
):
    val += general_pauli_sum_expectation_estimator(counts, pauli_set, self._op, pauli_rec)
return val
""",
    )
    loop = error.body[1]
    if not isinstance(loop, ast.For) or not isinstance(loop.body[2], ast.AugAssign):
        raise ValueError("changed sampling error accumulation")
    quotient = loop.body[2].value
    if not isinstance(quotient, ast.BinOp):
        raise ValueError("expected sampling error quotient")
    denominator = {"total_counts": "n", "total_counts + 1": "n + 1"}.get(
        ast.unparse(quotient.right)
    )
    if denominator is None:
        raise ValueError("unrecognized denominator for the squared standard error")
    quotient.right = ast.Name(id="total_counts", ctx=ast.Load())
    _check(
        error.body,
        """
square_err: float = 0.0
for pauli_set, pauli_rec, counts in zip(
    self._pauli_sets, self._pauli_recs, self._sampling_counts
):
    total_counts = sum(counts.values())
    var = general_pauli_sum_sample_variance(counts, pauli_set, self._op, pauli_rec)
    square_err += var / total_counts
return sqrt(square_err)
""",
    )
    pauli = ast.parse(sources[PAULI])
    _check(
        _implementation(pauli, "general_pauli_expectation_estimator").body[1:],
        """
if len(counts) == 0:
    raise ValueError("No measurement counts supplied (counts is empty).")
if pauli == PAULI_IDENTITY:
    return 1.0
reconstructor = reconstructor_factory(pauli)
val = 0.0
for key, count in counts.items():
    val += reconstructor(key) * count
val /= sum(counts.values())
return val
""",
    )
    _check(
        _implementation(pauli, "general_pauli_sum_expectation_estimator").body[1:],
        """
pauli_exp_and_coefs = [
    (general_pauli_expectation_estimator(counts, pauli, reconstructor_factory), coefs[pauli])
    for pauli in pauli_set if pauli in coefs
]
if not pauli_exp_and_coefs:
    return 0
pauli_exp_seq, coef_seq = zip(*pauli_exp_and_coefs)
return cast(complex, np.inner(pauli_exp_seq, coef_seq))
""",
    )
    _check(
        _implementation(pauli, "general_pauli_sum_sample_variance").body[1:],
        """
pauli_values = defaultdict(list)
for pauli in pauli_set:
    if pauli not in coefs:
        continue
    reconstructor = reconstructor_factory(pauli)
    c = coefs[pauli]
    for bits in counts:
        val = reconstructor(bits) * c
        pauli_values[bits].append(val)
value_count_list = [(sum(pauli_values[bits]), count) for bits, count in counts.items()]
value_counts: dict[complex, Union[int, float]] = defaultdict(float)
for val, count in value_count_list:
    value_counts[val] += count
return count_var(value_counts)
""",
    )
    stats = ast.parse(sources[STATISTICS])
    _check(
        _implementation(stats, "count_mean").body[1:],
        """
values, counts = zip(*value_counts.items())
sum = np.sum(counts)
return cast(_T, np.inner(values, counts) / sum)
""",
    )
    variance = _implementation(stats, "count_var").body[1:]
    square = variance[3]
    if not isinstance(square, ast.Assign):
        raise ValueError("expected squared centered rule")
    norm = {
        "np.abs(np.asarray(values) - mean) ** 2": "u * u + v * v",
        "np.real(np.asarray(values) - mean) ** 2": "u * u + (v - v)",
    }.get(ast.unparse(square.value))
    if norm is None:
        raise ValueError("unrecognized complex second moment")
    square.value = ast.parse("np.abs(np.asarray(values) - mean) ** 2", mode="eval").body
    _check(
        variance,
        """
mean = count_mean(value_counts)
values, counts = zip(*value_counts.items())
sum = np.sum(counts)
square_errors = np.abs(np.asarray(values) - mean) ** 2
return cast(float, np.inner(square_errors, counts) / sum)
""",
    )
    return (
        f"def sourceSamplingErrorDenominator (n : Nat) : Nat := {denominator}\n"
        f"def sourceSamplingSquare (u v : Rat) : Rat := {norm}\n"
    )


def lower(sources: dict[str, bytes]) -> str:
    """Check eager control and expose the actual per-row budget operand."""
    module = ast.parse(sources[ESTIMATOR])
    expected = _implementation(module, "create_general_sampling_estimator")
    _check(
        expected.body[1:],
        """
sampling_estimator = create_sampling_estimator(
    total_shots, sampler, measurement_factory, shots_allocator
)
return create_general_estimator_from_estimator(sampling_estimator)
""",
    )
    _check(
        _implementation(module, "create_sampling_estimator").body[1:],
        """
def estimator(op: Estimatable, state: CircuitQuantumState) -> Estimate[complex]:
    return sampling_estimate(op, state, total_shots, sampler, measurement_factory, shots_allocator)
return estimator
""",
    )
    leaf = _implementation(module, "sampling_estimate")
    if ast.unparse(leaf.args.defaults[0]) != "get_sampling_circuits_and_shots":
        raise ValueError("changed default preparation callback")
    if len(leaf.body[1:]) != 11:
        raise ValueError("changed sampling estimator leaf steps")
    # Accept just two operands at the actual allocator call; everything else
    # is the same executable source. The divided operand must reach Lean.
    assigned = leaf.body[8]
    if not isinstance(assigned, ast.Assign) or not isinstance(assigned.value, ast.Call):
        raise ValueError("changed sampling estimator allocator call")
    budget = ast.unparse(assigned.value.args[-1])
    budgets = {"total_shots": "total", "total_shots // 2": "total / 2"}
    if budget not in budgets:
        raise ValueError("unrecognized sampling allocation budget")
    assigned.value.args[-1] = ast.Name(id="total_shots", ctx=ast.Load())
    _check(
        leaf.body[1:],
        """
assert is_estimatable(op, state), "Number of qubits of the operator is too large to estimate."
if not isinstance(op, Operator):
    op = Operator({op: 1.0})
if len(op) == 0:
    return _ConstEstimate(0.0)
if len(op) == 1 and PAULI_IDENTITY in op:
    return _ConstEstimate(op[PAULI_IDENTITY])
const = op.constant
measurements = measurement_factory(op)
measurements = [m for m in measurements if m.pauli_set != {PAULI_IDENTITY}]
shots_map = distribute_shots_among_pauli_sets(op, measurements, shots_allocator, total_shots)
circuit_and_shots = circuit_shot_pair_prep_fn(state, measurements, shots_map)
sampling_counts = sampler(circuit_and_shots)
return get_estimate_from_sampling_result(op, measurements, const, sampling_counts)
""",
    )
    helpers = ast.parse(sources[f"{SAMPLING}estimator_helpers.py"])
    _check(
        _implementation(helpers, "distribute_shots_among_pauli_sets").body[1:],
        """
pauli_sets = {m.pauli_set for m in measurement_groups}
shot_allocs = shots_allocator(operator, pauli_sets, total_shots)
return {pauli_set: n_shots for pauli_set, n_shots in shot_allocs}
""",
    )
    _check(
        _implementation(helpers, "get_sampling_circuits_and_shots").body[1:],
        """
return [(state.circuit + m.measurement_circuit, n_shots) for m in measurement_groups
        if (n_shots := shots_map[m.pauli_set]) > 0]
""",
    )
    _check(
        _implementation(module, "get_estimate_from_sampling_result").body[1:],
        """
pauli_sets = tuple(m.pauli_set for m in measurement_groups)
pauli_recs = tuple(m.pauli_reconstructor_factory for m in measurement_groups)
return _Estimate(op, const, pauli_sets, pauli_recs, tuple(sampling_counts))
""",
    )
    return (
        f"import Std\n\ndef sourceEstimateBudget (total : Nat) : Nat := {budgets[budget]}\n"
        + result_projection(module, sources)
    )


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--divide-budget"]):
        raise SystemExit("usage: extract_sampling_estimator.py [--divide-budget]")
    sources = installed()
    if sys.argv[1:]:
        source = sources[ESTIMATOR]
        original = ALLOC_ARGS.encode()
        if source.count(original) != 1:
            raise ValueError("expected one actual allocator operand")
        sources[ESTIMATOR] = source.replace(original, original + b" // 2", 1)
    print(lower(sources))
