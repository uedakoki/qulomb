"""Check the reviewed Python projections, then replay both general proofs."""

import ast
import importlib.metadata as md
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
QURI = HERE.parents[1] / "python/qulomb_quri"


def function(source: str, name: str) -> ast.FunctionDef:
    """Find a unique declaration at each nesting level."""
    node: ast.Module | ast.FunctionDef | ast.ClassDef = ast.parse(source)
    for part in name.split("."):
        (node,) = [
            n
            for n in node.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part
        ]
    if not isinstance(node, ast.FunctionDef):
        raise ValueError(name)
    if ast.get_docstring(node) is not None:
        node.body = node.body[1:]
    return node


def require(body: list[ast.stmt], expected: str) -> None:
    """Reject any unreviewed statements or control-flow changes."""
    if ast.dump(ast.Module(body, [])) != ast.dump(ast.parse(expected)):
        raise ValueError(f"projection changed: {ast.unparse(ast.Module(body, []))}")


def reverse(source: str) -> None:
    """Match the full export loop and the controlled-matrix equality guard."""
    fn = function(source, "circuit_from_qulomb")
    require(
        fn.body,
        """if not isinstance(circuit, Circuit):
    raise CircuitConversionError("expected an immutable Qulomb Circuit")
result = QuantumCircuit(circuit.n_qubits, circuit.n_clbits)
records, controlled_sources = circuit._gate_records()
sources = iter(controlled_sources)
for name, targets, controls, params, paulis, entries in records:
    if name == "Measurement":
        raise UnsupportedGateError("Measurement is only supported by the shot runner")
    if name == "GlobalPhase":
        scalar = exp(1j * params[0])
        gate = UnitaryMatrix([0], [[scalar, 0], [0, scalar]])
    elif name in {"UnitaryMatrix", "MultiControlled"}:
        dim = 1 << len(targets)
        matrix = [[complex(re, im) for re, im in entries[i:i+dim]]
                  for i in range(0, len(entries), dim)]
        gate = (UnitaryMatrix(targets, matrix) if name == "UnitaryMatrix"
                else _multi_controlled_gate(targets, controls, matrix, next(sources)))
    else:
        gate = QuantumGate(name, targets, controls, params=params, pauli_ids=paulis)
    result.add_gate(gate)
return result.freeze()""",
    )
    require(
        function(source, "_multi_controlled_gate").body,
        """if source is not None:
    name, params = source
    if _matrix_for_multi_controlled(name, params) == matrix:
        return QuantumGate(name, targets, controls, params=params)
else:
    for name, spec in QURI_GATE_SPECS.items():
        if (name.startswith("MC") and not spec.parameter_shape
                and _matrix_for_multi_controlled(name, ()) == matrix):
            return QuantumGate(name, targets, controls)
raise UnsupportedGateError("cannot exactly represent MultiControlled matrix in QURI")""",
    )

    require(
        function(source, "_controlled_matrix").body,
        """if controls:
    return builder._multi_controlled(controls, target, matrix, source)
return builder.unitary_matrix([target], matrix)""",
    )
    direct = function(source, "_convert_direct_gate")
    guards = []
    for node in direct.body[:3]:
        if not isinstance(node, ast.If) or node.orelse:
            raise ValueError("unexpected matrix dispatch")
        guards.append(ast.If(node.test, [ast.Pass()], []))
    require(
        guards + direct.body[3:],
        """if name == "Permutation":
    pass
if spec.builder_method == "identity":
    pass
if name in {"Pauli", "PauliRotation"}:
    pass
if spec.builder_method == "unitary_matrix":
    targets = _normalize_quri_qubit_indices(
        _require_attr(gate, "target_indices", gate_name=name),
        gate_name=name, circuit_gate_index=circuit_gate_index, field="target")
    matrix = _require_attr(gate, "unitary_matrix", gate_name=name)
    _read_and_validate_controls(gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index)
    return builder.unitary_matrix(targets, matrix)
control_minimum, control_maximum = _arity_bounds(spec.control_arity)
if control_minimum == 1 and control_maximum is None:
    controls = _read_and_validate_controls(
        gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index)
    targets = _read_and_validate_targets(
        gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index)
    parameters = _read_and_validate_parameters(
        gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index)
    return _controlled_matrix(builder, controls, targets[0],
        _matrix_for_multi_controlled(name, parameters), (name, parameters))
return _convert_simple_gate(builder, gate, name=name, spec=spec,
                            circuit_gate_index=circuit_gate_index)""",
    )


def matrix_buffers(source: str) -> None:
    """Inspect both successful C-order paths up to the native builder calls."""
    dense = function(source, "CircuitBuilder.unitary_matrix")
    controlled = function(source, "CircuitBuilder._multi_controlled")
    for fn in (dense, controlled):
        (block,) = [node for node in fn.body if isinstance(node, ast.Try)]
        if block.orelse or block.finalbody:
            raise ValueError("unexpected matrix write after normalization")
        index = fn.body.index(block)
        fn.body[index : index + 1] = block.body
    require(
        dense.body,
        """normalized_targets = self._normalize_targets(targets)
array = np.asarray(matrix)
dimension = 2 ** len(normalized_targets)
if array.shape != (dimension, dimension):
    raise InvalidCircuitError("unitary_matrix shape must be square with dimension 2**len(targets)")
precision = _matrix_precision(array.dtype)
if precision == "f32":
    flattened = array.astype(np.complex64, copy=False).reshape(-1)
    native_method = self._builder.unitary_matrix
else:
    flattened = array.astype(np.complex128, copy=False).reshape(-1)
    native_method = self._builder.unitary_matrix_f64
matrix_buffer = flattened
return self._append(native_method, normalized_targets, matrix_buffer)""",
    )
    require(
        controlled.body,
        """normalized_controls = [self._normalize_qubit(control) for control in controls]
normalized_target = self._normalize_qubit(target)
array = np.asarray(matrix, dtype=np.complex128)
if array.shape != (2, 2):
    raise InvalidCircuitError("multi_controlled matrix must be 2x2")
if not np.all(np.isfinite(array)):
    raise InvalidCircuitError("multi_controlled matrix values must be finite")
flattened = array.reshape(-1)
self._append(self._builder.multi_controlled, normalized_controls, normalized_target,
             flattened.real.tolist(), flattened.imag.tolist())
self._controlled_sources.append(source)
return self""",
    )


def ordinary(source: str) -> None:
    """Check the ordinary route from the exported register counts to build."""
    require(
        function(source, "convert_circuit").body,
        """if isinstance(quri_circuit, _CompiledCircuit):
    return quri_circuit.qulomb_circuit
return _convert_circuit(quri_circuit, allow_measurement=False)""",
    )
    body = function(source, "_convert_circuit").body
    route = body[2]
    if not isinstance(route, ast.If):
        raise ValueError("missing conversion route")
    route.body = [ast.Pass()]  # The shot branch is unreachable on this route.
    require(
        body,
        """try:
    qubit_count = quri_circuit.qubit_count
except Exception as exc:
    raise CircuitConversionError("invalid QURI circuit payload: missing qubit_count") from exc
validated_measurements: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
if allow_measurement:
    pass
else:
    try:
        builder = CircuitBuilder(qubit_count, getattr(quri_circuit, "cbit_count", 0))
    except Exception as exc:
        raise CircuitConversionError(f"invalid QURI circuit payload: {exc}") from exc
    try:
        gates = tuple(quri_circuit.gates)
    except Exception as exc:
        raise CircuitConversionError("invalid QURI circuit payload: unable to read gates") from exc
for circuit_gate_index, gate in enumerate(gates):
    name = _gate_name(gate)
    if allow_measurement and name == "Measurement":
        targets, cbits = validated_measurements[circuit_gate_index]
        try:
            builder.measure(targets, cbits)
        except InvalidCircuitError as exc:
            raise CircuitConversionError(f"invalid QURI gate payload for {name}: {exc}") from exc
    else:
        _append_concrete_gate(builder, gate, name, circuit_gate_index)
return builder.build()""",
    )


def snapshot(source: str) -> None:
    """Match normalization, register storage and the public snapshot readout."""

    def match_body(name: str, parameters: str, expected: str) -> None:
        fn = function(source, name)
        if [arg.arg for arg in fn.args.args] != parameters.split():
            raise ValueError(f"{name} parameters changed")
        require(fn.body, expected)

    match_body(
        "_normalize_integer",
        "value",
        """if isinstance(value, bool):
    if name == 'n_qubits':
        raise InvalidCircuitError('n_qubits must be a positive integer')
    raise InvalidCircuitError(f'{name} must be an integer')
try:
    normalized = index(cast(SupportsIndex, value))
except Exception:
    raise InvalidCircuitError(f'{name} must be an integer') from None
if normalized < minimum or normalized > maximum:
    if name == 'n_qubits':
        if normalized <= 0:
            raise InvalidCircuitError('n_qubits must be a positive integer')
        raise InvalidCircuitError('n_qubits is too large')
    raise InvalidCircuitError(f'{name} out of range: {normalized}')
return normalized""",
    )
    match_body(
        "CircuitBuilder.__init__",
        "self n_qubits n_clbits",
        """normalized_width = _normalize_integer(
    n_qubits, name='n_qubits', minimum=1, maximum=_MAX_QUBIT_COUNT)
normalized_clbits = _normalize_integer(n_clbits, name='n_clbits', minimum=0, maximum=sys.maxsize)
self._controlled_sources: list[_ControlledSource] = []
try:
    self._builder = (NativeCircuitBuilder(normalized_width) if normalized_clbits == 0
                     else NativeCircuitBuilder(normalized_width, normalized_clbits))
except ValueError as exc:
    raise _translate_invalid_circuit_error(exc) from exc
self._n_qubits = normalized_width
self._n_clbits = normalized_clbits""",
    )
    match_body(
        "CircuitBuilder.build",
        "self",
        """try:
    native = self._builder.build()
except (RuntimeError, MemoryError) as exc:
    _raise_public_native_error(exc)
except ValueError as exc:
    raise _translate_invalid_circuit_error(exc) from exc
return _circuit_snapshot(
    native, self._n_qubits, self._n_clbits, tuple(self._controlled_sources))""",
    )
    match_body(
        "_circuit_snapshot",
        "native n_qubits n_clbits controlled_sources",
        """circuit = object.__new__(Circuit)
object.__setattr__(circuit, '_controlled_sources', controlled_sources)
object.__setattr__(circuit, '_native', native)
object.__setattr__(circuit, '_n_qubits', n_qubits)
object.__setattr__(circuit, '_n_clbits', n_clbits)
object.__setattr__(circuit, '_snapshot_token', _CIRCUIT_SNAPSHOT_TOKEN)
return circuit""",
    )
    for name in ("n_qubits", "n_clbits"):
        prop = function(source, f"Circuit.{name}")
        if [ast.unparse(d) for d in prop.decorator_list] != ["property"]:
            raise ValueError(f"missing Circuit.{name} property")
        require(prop.body, f"return self._{name}")


def backend(source: str) -> None:
    """Check immediate submission and read-only retrieval."""
    require(
        function(source, "QulombSamplingBackend.__init__").body,
        "self._sampler = create_vector_sampler(device=device, seed=seed, precision=precision)",
    )
    require(
        function(source, "QulombSamplingBackend.sample").body,
        """
counts = self._sampler(cast(CircuitLike, circuit), shots)
return _CompletedJob(_Result(MappingProxyType(counts)))""",
    )
    require(function(source, "_CompletedJob.result").body, "return self._result")


def vector_sampler(source: str) -> None:
    """Require one retained generator and the validated shot count at submission."""
    factory = function(source, "create_vector_sampler")
    require(factory.body[:1], "rng = np.random.default_rng(seed)")
    if not isinstance(factory.body[1], ast.FunctionDef):
        raise ValueError("missing sampler")
    require(factory.body[2:], "return sampler")
    require(
        function(source, "create_vector_sampler.sampler").body,
        """normalized_shots = _validate_sampler_shots(shots)
if normalized_shots == 0:
    return {}
_validate_host_sample_shots(normalized_shots)
native_circuit = convert_circuit(circuit)
return _sample_native_circuit(device, precision, rng, native_circuit, normalized_shots)""",
    )


def upstream(source: str) -> None:
    """Check ordered submission and deferred reads of the completed jobs."""
    for prefix, body in (
        ("", "job = backend.sample(circuit, shots)\nreturn job.result().counts"),
        (
            "concurrent_",
            """jobs = [backend.sample(circuit, shots) for circuit, shots in shot_circuit_pairs]
return map(lambda j: j.result().counts, jobs)""",
        ),
    ):
        name = f"create_{prefix}sampler_from_sampling_backend"
        require(function(source, name + ".sampler").body, body)
        factory = function(source, name)
        if not isinstance(factory.body[0], ast.FunctionDef):
            raise ValueError(name)
        require(factory.body[1:], "return sampler")


def main() -> None:
    """Exercise mutations without writing into the checkout or installed packages."""
    core = md.distribution("quri-parts-core")
    if core.version != "0.30.0":
        raise ValueError(f"unexpected quri-parts-core {core.version}")
    for check, path, changes in (
        (
            reverse,
            QURI / "convert.py",
            [
                ("circuit.n_qubits, circuit.n_clbits", "circuit.n_qubits, 0"),
                ("[0, scalar]", "[0, 1]"),
                ("== matrix", "!= matrix"),
                ("entries[i : i + dim]", "entries[i : i + dim][::-1]"),
                ("complex(re, im)", "complex(im, re)"),
                ("not spec.parameter_shape", "spec.parameter_shape"),
                ("next(sources)", "None"),
                ('if name == "Permutation":', 'if name == "UnitaryMatrix":'),
                (
                    "_matrix_for_multi_controlled(name, parameters),",
                    "_matrix_for_multi_controlled(name, ()),",
                ),
                (
                    "builder.unitary_matrix(targets, matrix)",
                    "builder.unitary_matrix(targets[::-1], matrix)",
                ),
            ],
        ),
        (
            matrix_buffers,
            QURI.parent / "qulomb/circuit.py",
            [
                ("array.reshape(-1)", "array.T.reshape(-1)"),
                ("copy=False).reshape(-1)", "copy=False).T.reshape(-1)"),
                ("flattened.imag.tolist()", "flattened.real.tolist()"),
            ],
        ),
        (
            ordinary,
            QURI / "convert.py",
            [
                ('getattr(quri_circuit, "cbit_count", 0)', "0"),
                ('"cbit_count", 0', '"cbit_count", 1'),
                ("return builder.build()", "return CircuitBuilder(qubit_count).build()"),
            ],
        ),
        (
            snapshot,
            QURI.parent / "qulomb/circuit.py",
            [
                ("self._n_clbits = normalized_clbits", "self._n_clbits = 0"),
                ("native, self._n_qubits, self._n_clbits", "native, self._n_qubits, 0"),
                ('circuit, "_n_clbits", n_clbits', 'circuit, "_n_clbits", 0'),
                ("return self._n_qubits", "return self._n_clbits"),
            ],
        ),
        (
            backend,
            QURI / "backend.py",
            [
                ("return self._result", "return self.sample()"),
                ("MappingProxyType(counts)", "MappingProxyType({})"),
                ("circuit), shots)", "circuit), shots + 1)"),
            ],
        ),
        (
            vector_sampler,
            QURI / "sampler.py",
            [
                ("rng = np.random.default_rng(seed)", "rng = np.random.default_rng(0)"),
                ("normalized_shots == 0", "normalized_shots <= 1"),
            ],
        ),
        (
            upstream,
            core.locate_file("quri_parts/core/sampling/__init__.py"),
            [("j.result().counts, jobs)", "j.result().counts, reversed(jobs))")],
        ),
    ):
        source = path.read_text()
        check(source)
        for old, new in changes:
            try:
                check(source.replace(old, new))
            except ValueError:
                continue
            raise ValueError(f"undetected mutation: {new}")
    sampler = (HERE.parent / "measurement-source/ConcurrentSampler.lean").read_text()
    start = sampler.index("namespace ConcurrentSampler")
    stop = sampler.index("def selected", start)
    definitions = sampler[start:stop] + "\nend ConcurrentSampler\n"
    # Use the same emitted loop as verify-quri-concrete-circuit without
    # importing the native extension in this isolated proof environment.
    pair = HERE.parent / "pair-index"
    concrete = ast.parse((pair / "check_quri_concrete.py").read_text())
    (loop,) = [
        node.value
        for node in ast.walk(concrete)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "namespace ConcreteCircuit" in node.value
    ]
    forward = loop + (pair / "ConcreteCircuit.lean").read_text()
    for name, preamble, proofs in (
        (
            "Reverse",
            "",
            [
                "QuriReverse.snapshot_widths",
                "QuriReverse.roundtrip",
                "QuriReverse.first_failure",
                "QuriReverse.rejected",
            ],
        ),
        (
            "Reimport",
            (HERE / "Reverse.lean").read_text() + (HERE / "Matrix.lean").read_text() + forward,
            [
                "QuriReverse.reimport",
                "QuriReverse.row_entry",
                "QuriReverse.row_major",
                "QuriReverse.first_match",
                "QuriReverse.search_failure",
                "QuriReverse.controlled_result",
                "QuriReverse.reimport_payloads",
            ],
        ),
        (
            "Jobs",
            definitions,
            [
                "QuriJobs.transparent",
                "QuriJobs.reread",
                "QuriJobs.completed_batch",
                "QuriJobs.failed_batch",
            ],
        ),
    ):
        model = preamble + (HERE / f"{name}.lean").read_text()
        model += "".join(f"\n#print axioms {proof}\n" for proof in proofs)
        output = subprocess.check_output(
            ["lean", "-DwarningAsError=true", "--stdin", name + ".lean"], input=model, text=True
        )
        print(output, end="")
        for proof in proofs:
            report = re.search(rf"'{re.escape(proof)}' depends on axioms: \[(.*?)\]", output, re.S)
            if not report or set(report[1].replace(",", " ").split()) - {
                "propext",
                "Quot.sound",
                "Classical.choice",
            }:
                raise ValueError(proof)


if __name__ == "__main__":
    main()
