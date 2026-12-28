"""Lower the native gate serializer into the reverse-conversion proof."""

import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent
ROOT = VERIFY.parent
sys.path[:0] = [str(VERIFY / lane) for lane in ("noise-source", "quri-reverse")]
from check import function, require, reverse, snapshot  # noqa: E402
from lower_gpu_density import extract, squash  # noqa: E402

BRIDGE = "crates/qulomb-python/src/circuit.rs"
CORE = "crates/qulomb-core/src/circuit.rs"
GATES = "crates/qulomb-core/src/gate.rs"
PROOFS = ("planes", "projection", "metadata", "appended", "handoff", "exported")
TYPES = {
    "usize": "Nat",
    "f64": "Nat",
    "Vec<usize>": "List Nat",
    "Vec<Pauli>": "List Axis",
    "SingleQubitMatrixF64": "Matrix",
    "ValidatedUnitary": "Matrix",
}


def checked(source: str, name: str, template: str) -> None:
    """Match a complete implementation and its signature."""
    if squash(extract(source, name)) != squash(template):
        raise ValueError(name)


def boundaries(bridge: str, core: str, gates: str, python: str) -> None:
    """Reuse the builder's reviewed source bindings up to the immutable snapshot."""
    pins = {}
    for manifest in (
        "pair-index/parametric-binding",
        "pair-index/quri-concrete",
        "gpu-unitary-source/admission-source",
    ):
        for line in (VERIFY / f"{manifest}.sha256").read_text().splitlines():
            digest, key = line.split("  ")
            pins[key] = digest
    for path, source, names in (
        (
            CORE,
            core,
            "Circuit:new_with_clbits CircuitBuilder:new_with_clbits push build "
            "try_snapshot_parts try_snapshot_vec",
        ),
        (BRIDGE, bridge, "NativeCircuitBuilder:new NativeCircuitBuilder:multi_controlled build"),
        (
            GATES,
            gates,
            "ValidatedUnitary.new ValidatedUnitary.new_f64 validate_unitary_shape_and_targets",
        ),
    ):
        for item in names.split():
            owner, _, name = item.rpartition("." if path == GATES else ":")
            scope = (
                source.split(f"impl {owner} {{", 1)[1].split("\nimpl ", 1)[0] if owner else source
            )
            body = extract(scope, name)
            if item == "NativeCircuitBuilder:new":
                body = scope.split(body)[0] + body
            if hashlib.sha256(body.encode()).hexdigest() != pins[f"{path}:{item}"]:
                raise ValueError(item)
    native = bridge.split("type GateRecord =", 1)[1].split("fn gate_records", 1)[0]
    if squash(native) != squash("""(&'static str, Vec<usize>, Vec<usize>, Vec<f64>,
        Vec<usize>, Vec<(f64,f64)>,); #[pymethods] impl NativeCircuit {"""):
        raise ValueError("GateRecord signature")
    checked(core, "gates", "pub fn gates(&self) -> &[Gate] { &self.gates }")
    checked(
        bridge,
        "gate_records",
        """fn gate_records(&self) -> Vec<GateRecord> {
        self.inner.gates().iter().map(gate_record).collect() }""",
    )
    checked(
        bridge,
        "pauli_ids",
        """fn pauli_ids(paulis: &[Pauli]) -> Vec<usize> {
        paulis.iter().map(|p| match p {
            Pauli::X => 1, Pauli::Y => 2, Pauli::Z => 3,
        }).collect() }""",
    )
    checked(gates, "targets", "pub fn targets(&self) -> &[usize] { &self.payload.targets }")
    checked(
        gates,
        "coefficients",
        """pub fn coefficients(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        let narrow = self.f32_parts().into_iter().flat_map(|(re, im)| {
            re.iter().zip(im).map(|(&r, &i)| (f64::from(r), f64::from(i)))
        });
        let wide = self.f64_parts().into_iter().flat_map(|(re, im)|
            re.iter().copied().zip(im.iter().copied()));
        narrow.chain(wide)
    }""",
    )
    for bits in (32, 64):
        arms = "".join(
            f"ValidatedUnitaryMatrix::F{n}"
            + ("{re,im}=>Some((re,im))," if bits == n else "{..}=>None,")
            for n in (32, 64)
        )
        checked(
            gates,
            f"f{bits}_parts",
            f"fn f{bits}_parts(&self)->Option<(&[f{bits}],&[f{bits}])>"
            + "{match &self.payload.matrix{"
            + arms
            + "}}",
        )
    snapshot(python)
    (multi,) = (
        node
        for node in ast.walk(ast.parse(python))
        if isinstance(node, ast.FunctionDef) and node.name == "_multi_controlled"
    )
    if (
        hashlib.sha256(ast.dump(multi).encode()).hexdigest()
        != pins["python/qulomb/circuit.py:CircuitBuilder:_multi_controlled"]
    ):
        raise ValueError("controlled gate metadata")
    records = function(python, "Circuit._gate_records")
    if records.decorator_list:
        raise ValueError("unexpected gate record decorator")
    require(records.body, "return self._native.gate_records(), self._controlled_sources")


def expression(value: str) -> str:
    """Translate the allowed Rust data projections, keeping list order."""
    if re.fullmatch(r"vec!\[(?:\*\w+(?:,\*\w+)*)?\]", value):
        return value[4:].replace("*", "v_")
    return {
        "targets.clone()": "v_targets",
        "controls.clone()": "v_controls",
        "pauli_ids(paulis)": "v_paulis.map axis",
        "matrix.targets().to_vec()": "v_matrix.targets",
        "matrix.coefficients().collect()": "v_matrix.re.zip v_matrix.im",
        "matrix.re.into_iter().zip(matrix.im).collect()": "v_matrix.re.zip v_matrix.im",
    }[value]


def lower(bridge: str, gates: str) -> str:
    """Take the input fields from the enum, independently of the serializer."""
    enum = squash(gates.split("pub enum Gate {")[1].split("\n}")[0])
    fields = {}
    declarations = ["inductive Gate where"]
    while enum:
        item = re.match(r"(\w+)(?:\{([^}]+)\}|\((ValidatedUnitary)\)),", enum)
        if not item or item[1] in fields:
            raise ValueError(enum)
        enum = enum[item.end() :]
        args = (item[2] or "matrix:ValidatedUnitary").rstrip(",").split(",")
        typed = dict(arg.split(":") for arg in args)
        fields[item[1]] = list(typed)
        binders = " ".join(f"(v_{k} : {TYPES[t]})" for k, t in typed.items())
        declarations.append(f"  | {item[1]} {binders}")
    raw = extract(bridge, "gate_record")
    if any(not re.fullmatch(r"[A-Za-z0-9]+", s) for s in re.findall('"([^"]*)"', raw)):
        raise ValueError("invalid tag")
    before, arms = squash(raw).split("matchgate{")
    if before != squash("""fn gate_record(gate: &Gate) -> GateRecord {
       let controlled = |name,target,controls| (name,vec![target],controls,vec![],vec![],vec![]);
       let single = |name,target,params| (name,vec![target],vec![],params,vec![],vec![]);"""):
        raise ValueError("gate_record helpers")
    declarations.append("def rust : Gate → Wire")
    while arms != "}}":
        arm = re.match(
            r'Gate::(\w+)(?:\{([^}]+)\}|\((matrix)\))=>(single|controlled)?\("(\w+)",(.*?)\),(?=Gate::|}})',
            arms,
        )
        if not arm:
            raise ValueError(arms)
        arms = arms[arm.end() :]
        name, labels, matrix, helper, tag, values = arm.groups()
        slots = fields.pop(name)
        if labels != ".." and sorted((labels or matrix).rstrip(",").split(",")) != sorted(slots):
            raise ValueError(name)
        args = " ".join("v_" + s for s in slots)
        if labels == "..":
            args = " ".join("_" for _ in slots)
        if helper:
            target, payload = values.split(",", 1)
            empty = "vec![]"
            cs, ps = (empty, payload) if helper == "single" else (payload, empty)
            parts = [f"vec![{target}]", cs, ps, empty, empty]
        else:
            parts = re.split(r",(?![^\[]*\])", values.rstrip(","))
        if len(parts) != 5:
            raise ValueError(values)
        row = ", ".join(map(expression, parts))
        declarations.append(f'  | .{name} {args} => ("{tag}", {row})')
    if fields:
        raise ValueError(fields)
    return "\n".join(declarations)


def main() -> None:
    """Prove the live projection and reject misordered or dropped operands."""
    bridge = (ROOT / BRIDGE).read_text()
    gates = (ROOT / GATES).read_text()
    core = (ROOT / CORE).read_text()
    python = (ROOT / "python/qulomb/circuit.py").read_text()
    boundaries(bridge, core, gates, python)
    reverse((ROOT / "python/qulomb_quri/convert.py").read_text())
    model = (
        (VERIFY / "quri-reverse/Reverse.lean").read_text()
        + "\n"
        + (HERE / "Records.lean").read_text()
    )
    model += "".join(f"\n#print axioms NativeRecord.{name}" for name in PROOFS)
    replay(model, bridge, gates)
    for before, after, case in (
        ("*theta, *phi, *lambda", "*phi, *theta, *lambda", "U3"),
        (
            'controlled("CNOT", *target, vec![*control])',
            'controlled("CNOT", *control, vec![*target])',
            "Cnot",
        ),
        ("*control1, *control2", "*control2, *control1", "Toffoli"),
        (
            '("GlobalPhase", vec![], vec![], vec![*phi]',
            '("GlobalPhase", vec![], vec![], vec![]',
            "GlobalPhase",
        ),
    ):
        replay(model, mutate(bridge, before, after), gates, case)

    for index, before, after in (
        (0, "gates().iter().map(gate_record)", "gates().iter().rev().map(gate_record)"),
        (0, "Pauli::Z => 3", "Pauli::Z => 1"),
        (
            1,
            "Circuit::try_snapshot_parts(self.n_qubits, self.n_clbits, &self.gates)",
            "Circuit::try_snapshot_parts(self.n_qubits, 0, &self.gates)",
        ),
        (2, "re.len() != expected_len || im.len() != expected_len", "re.len() != expected_len"),
        (3, "self._controlled_sources.append(source)", "self._controlled_sources.append(None)"),
        (2, "f64::from(r), f64::from(i)", "f64::from(i), f64::from(r)"),
        (
            2,
            "re.iter().copied().zip(im.iter().copied())",
            "im.iter().copied().zip(re.iter().copied())",
        ),
        (
            3,
            "return self._native.gate_records(), self._controlled_sources",
            "return self._native.gate_records(), ()",
        ),
    ):
        inputs = [bridge, core, gates, python]
        inputs[index] = mutate(inputs[index], before, after)
        try:
            boundaries(*inputs)
        except ValueError as error:
            print("Rejected", before, error)
        else:
            raise ValueError(f"missed mutation: {after}")


def mutate(source: str, before: str, after: str) -> str:
    """Require a unique witness site for each perturbation."""
    if source.count(before) != 1:
        raise ValueError(before)
    return source.replace(before, after)


def replay(model: str, bridge: str, gates: str, case: str | None = None) -> None:
    """Require the named Lean case to fail for each perturbed serializer."""
    proof = mutate(model, "-- INSERT RUST PROJECTION", lower(bridge, gates))
    run = subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin"], input=proof, text=True, capture_output=True
    )
    if case:
        if run.returncode == 0 or f"case {case}" not in run.stdout or "rfl" not in run.stdout:
            raise ValueError(run.stdout + run.stderr)
        print("Lean rejected", case)
        return
    print(run.stdout, run.stderr)
    run.check_returncode()
    for name in PROOFS:
        line = next(
            line for line in run.stdout.splitlines() if line.startswith(f"'NativeRecord.{name}' ")
        )
        if line.endswith("does not depend on any axioms"):
            continue
        axioms = line.split("depends on axioms: [")[1].removesuffix("]").split(", ")
        if set(axioms) - {"propext", "Quot.sound", "Classical.choice"}:
            raise ValueError(line)


if __name__ == "__main__":
    main()
