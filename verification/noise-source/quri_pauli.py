"""Bind the QURI Pauli decoder to its immutable ID table and ordered builder calls."""

import ast

_PAULI_BRANCH = """
if name in {"Pauli", "PauliRotation"}:
    targets = _read_and_validate_targets(
        gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index)
    _read_and_validate_controls(
        gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index)
    try:
        raw_pauli_ids = _require_attr(gate, "pauli_ids", gate_name=name)
        pauli_ids = tuple(cast(Iterable[object], raw_pauli_ids))
    except (TypeError, ValueError) as exc:
        raise CircuitConversionError(
            f"invalid QURI gate payload for {name}: missing pauli_ids"
        ) from exc
    labels_list: list[str] = []
    for value in pauli_ids:
        try:
            valid_id = type(value) is int or (
                not isinstance(value, bool) and isinstance(value, Integral)
            )
            label = _PAULI_LABELS.get(cast(int, value), "") if valid_id else ""
        except Exception:
            label = ""
        labels_list.append(label)
    labels = tuple(labels_list)
    if not targets or len(labels) != len(targets) or not all(labels):
        raise _QuriPayloadError("Pauli targets and pauli_ids must have equal non-empty length")
    if name == "Pauli":
        return builder.pauli(targets, labels)
    parameters = _normalize_quri_scalar_parameters(
        _read_quri_parameters(gate, gate_name=name, circuit_gate_index=circuit_gate_index),
        gate_name=name, circuit_gate_index=circuit_gate_index)
    if len(parameters) != 1:
        raise _QuriPayloadError("expected one parameter")
    return builder.pauli_rotation(targets, labels, parameters[0])
"""


def pauli_ids(source: str) -> dict[int, str]:
    """Extract the table only when the checked branch actually uses it."""
    tree = ast.parse(source)
    expected = ast.parse(
        "from numbers import Integral, Real\n"
        "from types import MappingProxyType\n"
        '_PAULI_LABELS = MappingProxyType({1: "X", 2: "Y", 3: "Z"})'
    )
    numbers, types, table = (
        next((n for n in tree.body if ast.dump(n) == ast.dump(stmt)), None)
        for stmt in expected.body
    )
    if not isinstance(numbers, ast.ImportFrom) or not isinstance(types, ast.ImportFrom):
        raise ValueError("changed Pauli ID imports")
    if not isinstance(table, ast.Assign) or not isinstance(table.value, ast.Call):
        raise ValueError("changed Pauli ID table")
    (converter,) = (
        fn
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "_convert_direct_gate"
    )
    if not max(numbers.lineno, types.lineno) < table.lineno < converter.lineno:
        raise ValueError("reordered Pauli ID bindings")
    protected = {"_PAULI_LABELS", "MappingProxyType", "Integral", "type", "int", "bool", "all"}
    for node in ast.walk(tree):
        if node in (table.targets[0], types.names[0], numbers.names[0]):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            name = node.id
        elif isinstance(node, ast.alias):
            name = node.asname or node.name
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
        elif isinstance(node, ast.arg):
            name = node.arg
        else:
            continue
        if name in protected:
            raise ValueError(f"shadowed Pauli ID binding: {name}")
    if len(converter.body) < 3 or ast.dump(converter.body[2]) != ast.dump(
        ast.parse(_PAULI_BRANCH).body[0]
    ):
        raise ValueError("changed Pauli ID conversion")
    return ast.literal_eval(table.value.args[0])
