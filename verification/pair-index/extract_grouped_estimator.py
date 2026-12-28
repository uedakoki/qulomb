"""Check and project the audited QURI grouped estimator result loop."""

import ast
from hashlib import sha256
from importlib import import_module
from importlib.metadata import distribution
from importlib.util import find_spec
from inspect import getsource
from pathlib import Path
from textwrap import dedent

from extract_shot_boundary import same_statements

# Whole-file pins guard imports and bindings outside the projected statements.
REPO = {
    "qulomb_quri/estimator": "707ede4072bf10f5690902f434fd2628358b1893f51c6b092d70052f0399c97a",
    "qulomb_quri/_estimator_execution": (
        "9d392e56703a42db9d116f8d11f6806a7c9de3d4d79dcb3980e542656978af8a"
    ),
    "qulomb_quri/operator": "39d2019dfc9769b82a7373dd314ca471469428a825c0280f1f9ad85bdcd3dc86",
    "qulomb/simulator": "8586750f4edb96789a81f8bc2c19ba7e2b6cadf53771b046b34bcda6b22c9c01",
}
QURI = {
    "core/measurement/bitwise_commuting_pauli": (
        "ee743459e04aa68cb22a0b21b40aabeb079c89c72d44dacc04f037cfcb30ba43"
    ),
    "core/operator/grouping/pauli_grouping": (
        "2f2cf1c072f8c8b52c9736bd73bc40ffc265266d42a2ccc78134faa1ec6f9ddb"
    ),
    "core/operator/representation/bsf": (
        "9e34f51c09bed2a78eac2c0ac87b978e6e8e5cb20c847ef937104c39e5fed157"
    ),
    "core/utils/bit": "fe2336f67046a3df4e8e7522739f490a5a4adf8486c291a46c9f21770125e6a8",
}


def _read(path: Path, expected: str) -> bytes:
    body = path.read_bytes()
    if sha256(body).hexdigest() != expected:
        raise SystemExit(f"grouped estimator audited source changed: {path.name}")
    return body


def _fn(source: bytes, name: str) -> list[ast.stmt]:
    (fn,) = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if fn.decorator_list:
        raise SystemExit("unsupported grouped estimator binding")
    return fn.body


def _check(actual: list[ast.stmt], expected: str) -> None:
    if not same_statements(actual, ast.parse(expected).body):
        raise SystemExit("unsupported grouped estimator route")


def _contains(actual: list[ast.stmt], expected: str) -> None:
    pattern = ast.parse(expected).body
    if not any(same_statements(actual[i : i + len(pattern)], pattern) for i in range(len(actual))):
        raise SystemExit("unsupported grouped estimator data flow")


def lower_readback(estimate: bytes, execution: bytes) -> str:
    """Project only Qulomb dispatch, reconstruction and result slots."""
    dispatch = _fn(estimate, "estimate_with_internal_acceleration")
    _contains(
        dispatch,
        """
if capability in ("same_state_pauli_grouped_readback", "hamiltonian_grouped_readback"):
    metrics["hamiltonian_grouping_strategy"] = "quri_bitwise_commuting"
    if capability == "same_state_pauli_grouped_readback":
        metrics["term_evaluation_mode"] = "same_state_grouped_readback"
    else:
        metrics["benchmark_metric_surface"] = "hamiltonian_grouped_readback"
    return _execution._estimate_grouped_converted_terms(
        device=device, precision=precision, state=quri_state, terms=converted.terms, metrics=metrics
    )
""",
    )

    _check(
        _fn(execution, "_grouped_probability_expectation"),
        """
expectation = 0.0
for index, probability in enumerate(probabilities):
    expectation += float(probability) * reconstructor(index)
return complex(expectation)
""",
    )
    body = _fn(execution, "_estimate_grouped_converted_terms")
    _contains(
        body,
        """
quri_labels = tuple(_quri_pauli_label(term) for term, _ in terms)
term_indices_by_label: dict[PauliLabel, list[int]] = {}
for index, label in enumerate(quri_labels):
    term_indices_by_label.setdefault(label, []).append(index)
""",
    )
    _contains(
        body,
        """
term_expectations: list[complex | None] = [
    1.0 + 0.0j if label == PAULI_IDENTITY else None for label in quri_labels
]
""",
    )
    (outer,) = [
        n for n in body if isinstance(n, ast.If) and ast.unparse(n.test) == "non_identity_operator"
    ]
    (groups,) = [n for n in outer.body if isinstance(n, ast.For)]
    _contains(
        outer.body,
        """
simulator = Simulator(device=device, precision=precision)
measurements = bitwise_commuting_pauli_measurement(non_identity_operator)
""",
    )
    _contains(
        groups.body,
        """
probabilities, transfer_seconds = simulator._probabilities(
    convert_circuit(cast(CircuitLike, state.circuit + measurement.measurement_circuit))
)
""",
    )
    (labels,) = [n for n in groups.body if isinstance(n, ast.For)]
    _check(
        labels.body,
        """
if label == PAULI_IDENTITY:
    continue
expectation = _grouped_probability_expectation(
    probabilities, measurement.pauli_reconstructor_factory(label)
)
for term_index in term_indices_by_label[label]:
    term_expectations[term_index] = expectation
""",
    )
    _contains(
        body,
        """
for expectation, (_, coeff) in zip(term_expectations, terms, strict=True):
    if expectation is None:
        raise UnsupportedOperatorError("QURI measurement grouping did not cover a Pauli term")
    resolved_expectations.append(expectation)
    value += coeff * expectation
""",
    )
    return """namespace GroupedEstimator
def sourceExpectation (probabilities : List Rat) (reconstruct : Nat → Rat) : Rat :=
  probabilities.zipIdx.foldl (fun acc p => acc + p.1 * reconstruct p.2) 0
-- Visit the original slots in the bucket for this label. Distinct slots
-- may share one canonical label, but no slot outside the bucket is written.
def sourceWrite (slots : List (Prod Nat (Option Rat))) (row : Prod Nat Rat) :
    List (Prod Nat (Option Rat)) :=
  slots.map fun slot => if row.1 = slot.1 then (slot.1, some row.2) else slot
def sourceInitial (identity : Nat) (labels : List Nat) : List (Prod Nat (Option Rat)) :=
  labels.map fun label => (label, if label = identity then some 1 else none)
def sourceFinish (slots : List (Option A)) : Option (List A) :=
  slots.mapM id
def sourceWeighted (values : List Rat) (weights : List (Prod Rat Rat)) : Prod Rat Rat :=
  (values.zip weights).foldl (fun (r, i) (v, cr, ci) => (r + cr*v, i + ci*v)) (0, 0)
inductive GroupError where
  | missingTerm
  deriving DecidableEq
def sourceResult (slots : List (Option Rat)) (weights : List (Prod Rat Rat)) :
    Except GroupError (Prod Rat Rat) := do
  match sourceFinish slots with
  | none => throw .missingTerm
  | some values => pure (sourceWeighted values weights)
end GroupedEstimator"""


def lower(estimate: bytes, execution: bytes, upstream: bytes) -> str:
    """Add the pinned upstream rotation and mask to the shared readback loop."""
    readback = lower_readback(estimate, execution)
    circuit = _fn(upstream, "bitwise_commuting_pauli_measurement_circuit")
    (basis,) = [
        n for n in circuit if isinstance(n, ast.For) and ast.unparse(n.iter) == "pauli_map.items()"
    ]
    (gate,) = {
        n.func.id
        for n in ast.walk(basis)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"Sdag", "S"}
    }
    _check(
        [basis],
        f"""
for index, pauli in pauli_map.items():
    if pauli == SinglePauli.X:
        circuit.append(H(index))
    elif pauli == SinglePauli.Y:
        circuit.append({gate}(index))
        circuit.append(H(index))
""",
    )
    y_sign = -1 if gate == "Sdag" else 1
    _check(
        _fn(upstream, "bitwise_pauli_reconstructor_factory")[1:],
        """
if pauli == PAULI_IDENTITY:
    return lambda bits: 1
bsv = pauli_label_to_bsv(pauli)
p_z_or_x = bsv.z | bsv.x
return lambda bits: parity_sign_of_bits(bits & p_z_or_x)
""",
    )

    return f"""namespace GroupedEstimator
def sourceYPhase : Prod Rat Rat := (0, {y_sign})
def sourceMask (basis x z : Nat) : Nat := basis &&& (z ||| x)
end GroupedEstimator
{readback}"""


def lower_parity(source: str) -> str:
    """Read the active Python >= 3.10 QURI popcount decoder."""
    body = _fn(dedent(source).encode(), "parity_sign_of_bits")[1:]
    (ret,) = body
    if not isinstance(ret, ast.Return):
        raise SystemExit("unsupported QURI parity return")
    arithmetic = ast.unparse(ret.value)
    constant, multiplier = {
        "1 - 2 * (bits.bit_count() % 2)": (1, -2),
        "-1 + 2 * (bits.bit_count() % 2)": (-1, 2),
    }.get(arithmetic, (None, None))
    if constant is None:
        raise SystemExit("unsupported QURI parity arithmetic")
    return f"""namespace GroupedEstimator
def sourceParitySign (bits : List Bool) : Rat :=
  ({constant}) + ({multiplier}) * (bits.count true % 2 : Nat)
end GroupedEstimator"""


def lower_partition(measurement: bytes, grouping: bytes, bsf: bytes) -> str:
    """Bind QURI's partition producer, not just its rotation consumers."""
    _check(
        _fn(measurement, "bitwise_commuting_pauli_measurement")[1:],
        """
pauli_sets = bitwise_pauli_grouping(paulis)
return tuple(
    CommutablePauliSetMeasurementTuple(
        pauli_set=pauli_set,
        measurement_circuit=bitwise_commuting_pauli_measurement_circuit(pauli_set),
        pauli_reconstructor_factory=bitwise_pauli_reconstructor_factory,
    )
    for pauli_set in pauli_sets
)
""",
    )
    _check(
        _fn(bsf, "bsv_bitwise_commute")[1:],
        """
x1_z2 = bsv1.x & bsv2.z
z1_x2 = bsv1.z & bsv2.x
non_commuting = x1_z2 ^ z1_x2
return non_commuting == 0
""",
    )
    _check(
        _fn(bsf, "pauli_label_to_bsv")[1:],
        """
x: int = 0
z: int = 0
phase: complex = 1
for i, p in pauli:
    b = 1 << i
    if p == SinglePauli.X:
        x += b
    elif p == SinglePauli.Y:
        x += b
        z += b
        phase *= -1j
    elif p == SinglePauli.Z:
        z += b
return BinarySymplecticVector(x=x, z=z, phase=phase)
""",
    )
    partition = _fn(grouping, "bitwise_pauli_grouping")
    _contains(
        partition,
        """
if isinstance(paulis, Operator):
    paulis = paulis.keys()
""",
    )
    _contains(
        partition,
        """
pauli_groups = [frozenset(group.paulis) for group in groups]
if identity:
    pauli_groups.append(frozenset(identity))
if all_X:
    pauli_groups.append(frozenset(all_X))
if all_Y:
    pauli_groups.append(frozenset(all_Y))
if all_Z:
    pauli_groups.append(frozenset(all_Z))
return frozenset(pauli_groups)
""",
    )
    (visit,) = [node for node in partition if isinstance(node, ast.For)]
    _check(
        [visit],
        """
for pauli in paulis:
    if pauli == PAULI_IDENTITY:
        identity.append(pauli)
        continue
    has_X = False
    has_Y = False
    has_Z = False
    for _, p in pauli:
        if p == SinglePauli.X:
            has_X = True
        if p == SinglePauli.Y:
            has_Y = True
        if p == SinglePauli.Z:
            has_Z = True
        if (has_X and has_Y) or (has_Y and has_Z) or (has_Z and has_X):
            break
    if has_X and (not has_Y) and (not has_Z):
        all_X.append(pauli)
        continue
    if (not has_X) and has_Y and (not has_Z):
        all_Y.append(pauli)
        continue
    if (not has_X) and (not has_Y) and has_Z:
        all_Z.append(pauli)
        continue
    bsv = pauli_label_to_bsv(pauli)
    _add_pauli_to_groups(pauli, bsv, groups)
""",
    )
    insert = _fn(grouping, "_add_pauli_to_groups")
    loop = insert[0]
    if not isinstance(loop, ast.For) or not isinstance(loop.body[0], ast.If):
        raise SystemExit("unsupported grouping insertion")
    stmt = loop.body[0].body[0]
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        raise SystemExit("unsupported grouping append")
    (arg,) = stmt.value.args
    actual = ast.unparse(arg)
    payload = {"pauli": "p", "group.paulis[0]": "members.headD p"}.get(actual)
    if payload is None:
        raise SystemExit("unsupported grouped append operand")
    _check(
        insert,
        f"""
for group in groups:
    if bsv_bitwise_commute(bsv, group.bsv):
        group.paulis.append({actual})
        group.bsv = BinarySymplecticVector(
            x=(bsv.x | group.bsv.x),
            z=(bsv.z | group.bsv.z),
            phase=bsv.phase * group.bsv.phase,
        )
        return
group = _Group(bsv=bsv)
group.paulis.append(pauli)
groups.append(group)
""",
    )
    return f"""namespace GroupedEstimator
def sourceCommutes (p q : Prod Nat Nat) : Bool := ((p.1 &&& q.2) ^^^ (p.2 &&& q.1)) == 0
def sourceJoin (p q : Prod Nat Nat) : Prod Nat Nat := (p.1 ||| q.1, p.2 ||| q.2)
-- The flag scan stops once more than one axis is seen. For a normalized
-- label with unique sites, mask equality/zeros express its pure cases.
def sourceClass (p : Prod Nat Nat) : Option (Prod Bool Bool) :=
  if p = (0, 0) then some (false, false)
  else if p.2 = 0 then some (true, false)
  else if p.1 = p.2 then some (true, true)
  else if p.1 = 0 then some (false, true)
  else none
def sourceAppend (members : List (Prod Nat Nat)) (p : Prod Nat Nat) :=
  members ++ [{payload}]
end GroupedEstimator"""


def main() -> None:
    """Emit only from the audited checkout and locked upstream modules."""
    root = Path(__file__).resolve().parents[2]
    local = {n: _read(root / f"python/{n}.py", h) for n, h in REPO.items()}
    package = distribution("quri-parts-core")
    if any(
        p.version != "0.30.0"
        for p in (package, distribution("quri-parts-circuit"), distribution("quri-parts-rust"))
    ):
        raise SystemExit("locked QURI Parts 0.30.0 required")
    files = {}
    for name, expected in QURI.items():
        path = package.locate_file(f"quri_parts/{name}.py").resolve()
        spec = find_spec("quri_parts." + name.replace("/", "."))
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != path:
            raise SystemExit(f"unexpected QURI runtime module: {name}")
        files[name] = _read(path, expected)
    bit = import_module("quri_parts.core.utils.bit")
    measurement = import_module("quri_parts.core.measurement.bitwise_commuting_pauli")
    grouping = import_module("quri_parts.core.operator.grouping.pauli_grouping")
    bsf = import_module("quri_parts.core.operator.representation.bsf")
    if (
        import_module("quri_parts.core.measurement").bitwise_commuting_pauli_measurement
        is not measurement.bitwise_commuting_pauli_measurement
        or measurement.bitwise_pauli_grouping is not grouping.bitwise_pauli_grouping
        or not hasattr(int, "bit_count")
        or measurement.parity_sign_of_bits is not bit.parity_sign_of_bits
        or measurement.pauli_label_to_bsv is not bsf.pauli_label_to_bsv
        or grouping.pauli_label_to_bsv is not bsf.pauli_label_to_bsv
        or grouping.bsv_bitwise_commute is not bsf.bsv_bitwise_commute
    ):
        raise SystemExit("unexpected active QURI grouping binding")
    print(lower_parity(getsource(bit.parity_sign_of_bits)))
    print(
        lower_partition(
            files["core/measurement/bitwise_commuting_pauli"],
            files["core/operator/grouping/pauli_grouping"],
            files["core/operator/representation/bsf"],
        )
    )
    print(
        lower(
            local["qulomb_quri/estimator"],
            local["qulomb_quri/_estimator_execution"],
            files["core/measurement/bitwise_commuting_pauli"],
        )
    )


if __name__ == "__main__":
    main()
