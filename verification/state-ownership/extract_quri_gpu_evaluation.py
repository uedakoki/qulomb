"""Connect the ordinary QURI GPU state evaluator to the ordered host proof."""

from hashlib import sha256

from check_return_reentry import (
    CUDA,
    GPU_CUSTODY,
    NATIVE,
    ROOT,
    _check_item,
    _check_pins,
    _gpu_roles,
    _manifest,
    _projection,
    _read,
    _rust,
)


def source_gate_order() -> bool:
    """Project the live nonmeasurement conversion's gate enumeration."""
    path = "python/qulomb_quri/convert.py"
    source = _read(path)
    forward = "    for circuit_gate_index, gate in enumerate(gates):\n"
    reverse = "    for circuit_gate_index, gate in enumerate(reversed(gates)):\n"
    before, start, rest = source.partition("\ndef _convert_circuit(")
    active, end, after = rest.partition("\ndef convert_circuit(")
    if not start or not end:
        raise ValueError("missing active QURI conversion")
    (binding,) = [variant for variant in (forward, reverse) if active.count(variant) == 1]
    expected, *_ = next(row.split() for row in _manifest() if f" file {path} " in row)
    # The remainder binds the actual tuple, dispatch, and lexical exports.
    audited = before + start + active.replace(binding, forward) + end + after
    if sha256(audited.encode()).hexdigest() != expected:
        raise ValueError("changed QURI conversion outside ordered enumeration")
    return binding == reverse


def source_append_twice() -> bool:
    """Project the number of native calls made by the reached Python append."""
    builder = "python/qulomb/circuit.py"
    source = _read(builder)
    before, start, rest = source.partition("\n    def _append(")
    active, end, after = rest.partition("\n    def measure(")
    if not start or not end:
        raise ValueError("missing active Python CircuitBuilder append")
    call = "            native_method(*args)\n"
    count = active.count(call)
    if count not in (1, 2) or active.count(call * count) != 1:
        raise ValueError("unsupported Python builder append calls")
    # Permit the explicit repeated call for projection, but bind all other
    # builder code, including lexical dispatch, initialization and errors.
    audited = before + start + active.replace(call * count, call) + end + after
    manifest = ROOT / "verification/gpu-permutation-source/host.sha256"
    rows = [row.split() for row in manifest.read_text().splitlines()]
    for path, contents in (
        (builder, audited.encode()),
        (
            "crates/qulomb-python/src/circuit.rs",
            _read("crates/qulomb-python/src/circuit.rs").encode(),
        ),
        (
            "python/qulomb_quri/_generated_gate_compatibility.py",
            _read("python/qulomb_quri/_generated_gate_compatibility.py").encode(),
        ),
    ):
        (digest,) = (row[0] for row in rows if row[1:] == [path])
        if sha256(contents).hexdigest() != digest:
            raise ValueError(f"changed QURI builder source outside append occurrence: {path}")
    return count == 2


if __name__ == "__main__":
    _check_pins(GPU_CUSTODY)
    for row in _manifest():
        path = row.split()[2]
        if path in {
            NATIVE,
            "python/qulomb_quri/__init__.py",
            "crates/qulomb-core/src/circuit.rs",
            "crates/qulomb-python/src/circuit.rs",
            "python/qulomb/circuit.py",
        }:
            _check_item(ROOT, row)
    print(
        _gpu_roles(
            _rust(
                ROOT,
                "crates/qulomb-core/src/simulator/metal/execution.rs",
                ("run_with_options_and_metrics_inner",),
            ),
            _rust(ROOT, CUDA, ("readback_statevector",)),
        )
    )
    print(_projection(_rust(ROOT, NATIVE, ("repair",)), _rust(ROOT, NATIVE, ("upper",))))
    print("namespace QuriGpuEvaluation")
    print(f"def sourceReverse := {str(source_gate_order()).lower()}")
    print(f"def sourceAppendTwice := {str(source_append_twice()).lower()}")
    print("end QuriGpuEvaluation")
