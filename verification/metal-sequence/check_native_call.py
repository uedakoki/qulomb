"""Project only the native builder and positional binding into the GPU entry."""

import re
import sys
from pathlib import Path

from admission import _gram
from check_host_snapshot import CIRCUIT, ROOT, _builder_projection, _rust
from lower_entry import CORE, SIM, named, ordered
from lower_gpu_density import extract, squash

pair = Path(__file__).resolve().parent.parent / "pair-index"
bridge = (ROOT / "crates/qulomb-python/src/circuit.rs").read_text()
concrete = bridge.split("impl NativeCircuitBuilder {", 1)[1]
slots = bridge.split("impl NativeParametricCircuitBuilder {", 1)[1].split(
    "impl NativeCircuitBuilder {", 1
)[0]
gate = (CORE / "gate.rs").read_text()
param = (CORE / "parametric.rs").read_text()
inner, outer = param.split("impl ParametricCircuitBuilder {", 1)
binding = extract(param, "bind")
ordered(extract(slots, "new"), "ParametricCircuitBuilder::new(n_qubits,n_clbits,parameter_count)")
ordered(extract(slots, "snapshot"), "NativeParametricCircuit{inner:self.inner.build(),}")
ordered(extract(outer, "build"), "self.inner.clone()")
ordered(extract(inner, "validate_slot"), "if slot>=self.parameter_count")
ordered(extract(inner, "push_slot_gate"), "if target>=self.n_qubits", "self.gates.push(gate)")
ordered(extract(outer, "push_concrete"), "self.inner.push_concrete(gate)")
ordered(
    extract(inner, "push_concrete"),
    "validate_concrete_gate(self.n_qubits,self.n_clbits,&gate)?;",
    "self.gates.push(ParametricGate::Concrete(gate))",
)
ordered(
    extract(param, "validate_concrete_gate"),
    "CircuitBuilder::new_with_clbits(n_qubits,n_clbits)?",
    "builder.push(gate.clone())",
)
ordered(
    extract(outer, "push_pauli_rotation"), "self.inner.push_pauli_rotation(targets,paulis,slot)"
)
ordered(
    extract(inner, "push_pauli_rotation"),
    "self.validate_slot(slot)?",
    "Gate::pauli_rotation(targets.clone(),paulis.clone(),0.0)?",
    "validate_concrete_gate(self.n_qubits,self.n_clbits,&gate)?",
    "self.gates.push(ParametricGate::PauliRotation{targets,paulis,slot,})",
)
ordered(
    extract(gate, "validate_pauli_payload"),
    "targets.is_empty()",
    "targets.len()!=paulis.len()",
    "targets[..index].contains(target)",
)
ordered(
    extract(gate, "multi_controlled"),
    "controls.is_empty()",
    "controls[..index].contains(control)",
    "*control==target",
    "validate_multi_controlled_matrix(&matrix)?",
    "Ok(Self::MultiControlled{controls,target,matrix,})",
)
ordered(
    extract(gate, "validate_multi_controlled_matrix"),
    "validate_unitary_f64(&matrix.re,&matrix.im,2)",
)
ordered(
    extract(gate, "pauli"),
    "validate_pauli_payload(&targets,&paulis)?",
    "Ok(Self::Pauli{targets,paulis})",
)
ordered(
    extract(gate, "pauli_rotation"),
    "validate_pauli_payload(&targets,&paulis)?",
    "!angle.is_finite()",
    "Ok(Self::PauliRotation{targets,paulis,angle,})",
)
ordered(extract(gate, "global_phase"), "!phi.is_finite()", "Ok(Self::GlobalPhase{phi})")
ordered(
    binding,
    "validate_values(values,self.parameter_count)?",
    "CircuitBuilder::new_with_clbits(self.n_qubits,self.n_clbits)?",
    "for gate in &self.gates",
    "ParametricGate::Concrete(gate)=>gate.clone()",
)
ordered(
    extract(param, "validate_values"),
    "values.len()!=expected_count",
    "values.iter().any(|value|!value.is_finite())",
)
ordered(extract(bridge, "bind"), "self.inner.bind(values).map(|inner|NativeCircuit{inner})")
ordered(
    extract(slots, "append_concrete"),
    "circuit.inner.gates().get(gate_index).ok_or_else",
    "self.inner.push_concrete(gate.clone()).map_err(to_py_err)",
)
ordered(
    extract(concrete, "new"),
    "CoreCircuitBuilder::new_with_clbits(n_qubits,n_clbits).map_err(to_py_err)?",
)
ordered(
    extract(concrete, "build"),
    "let circuit=self.inner.build().map_err(to_py_err)?;Ok(NativeCircuit{inner:circuit})",
)
ordered(extract(concrete, "push"), "self.inner.push(gate).map_err(to_py_err)")
ordered(
    extract((CORE / "circuit.rs").read_text(), "build"),
    "Circuit::try_snapshot_parts(self.n_qubits,self.n_clbits,&self.gates)",
)
for k in ("Rx", "Ry", "Rz"):
    ordered(extract(outer, "push_" + k.lower()), f"self.inner.push_{k.lower()}(target,slot)")
    ordered(
        extract(slots, k.lower()), f"self.inner.push_{k.lower()}(target,slot).map_err(to_py_err)"
    )
    ordered(
        extract(inner, "push_" + k.lower()),
        "self.validate_slot(slot)?",
        f"self.push_slot_gate(ParametricGate::{k}{{target,slot}})",
    )
    ordered(
        binding,
        f"ParametricGate::{k}{{target,slot}}=>Gate::{k}{{target:*target,angle:values[*slot],}}",
    )
ordered(
    binding,
    "ParametricGate::PauliRotation{targets,paulis,slot,}=>Gate::PauliRotation{targets:targets.clone(),paulis:paulis.clone(),angle:values[*slot],}",
    "builder.push(concrete)?;",
    "builder.build()",
)
for owner, method, call in (
    (
        slots,
        "pauli_rotation",
        "self.inner.push_pauli_rotation(targets,paulis,slot).map_err(to_py_err)",
    ),
    (concrete, "pauli", "self.push(Gate::pauli(targets,paulis).map_err(to_py_err)?)"),
    (
        concrete,
        "pauli_rotation",
        "self.push(Gate::pauli_rotation(targets,paulis,angle).map_err(to_py_err)?)",
    ),
):
    ordered(
        extract(owner, method),
        "paulis.into_iter().map(|pauli|match pauli.as_str(){",
        *(f'"{x}"=>Ok(qulomb_core::gate::Pauli::{x}),' for x in "XYZ"),
        "_=>Err(pyo3::exceptions::PyValueError::new_err",
        ".collect::<PyResult<Vec<_>>>()?;",
        call,
    )
ordered(
    extract(concrete, "multi_controlled"),
    "re.len()!=4||im.len()!=4",
    "self.push(Gate::multi_controlled(controls,target,qulomb_core::gate::SingleQubitMatrixF64{re:re.try_into()",
    "im:im.try_into()",
    ".map_err(to_py_err)?",
)
ordered(extract(concrete, "global_phase"), "self.push(Gate::global_phase(phi).map_err(to_py_err)?)")
ordered(
    extract(bridge, "split_unitary_buffer"),
    "values.as_slice()",
    "values.len().checked_mul",
    "re.try_reserve_exact(values.len())",
    "im.try_reserve_exact(values.len())",
    "for value in values.iter().copied(){let(real,imaginary)=split(value);"
    "re.push(real);im.push(imaginary);}",
    "Ok((re,im))",
)
for width, suffix in ((32, ""), (64, "_f64")):
    method = "unitary_matrix" + suffix
    ordered(
        extract(concrete, method),
        f"num_complex::Complex{width}",
        "let(re,im)=split_unitary_buffer(matrix,|value|(value.re,value.im)).map_err(to_py_err)?;",
        f"self.push(Gate::{method}(targets,re,im).map_err(to_py_err)?)",
    )
    args = "targets,re,im," if suffix else "targets,re,im"
    ordered(extract(gate, method), f"ValidatedUnitary::new{suffix}({args})")
    ordered(
        extract(gate.split("impl ValidatedUnitary {", 1)[1], "new" + suffix),
        "validate_unitary_shape_and_targets(&targets,&re,&im)?",
        "!value.is_finite()",
        f"validate_unitary_f{width}(&re,&im,dim)?",
        f"targets,matrix:ValidatedUnitaryMatrix::F{width}{{re,im}}",
    )
for k, args in (
    ("Cnot", "control,target"),
    ("Cz", "control,target"),
    ("Swap", "target1,target2"),
    ("Toffoli", "control1,control2,target,"),
):
    ordered(extract(concrete, k.lower()), f"self.push(Gate::{k}{{{args}}})")

# Reuse just the builder portion. The unrelated execution walk is not imported.
projection = _builder_projection(
    _rust(ROOT, CIRCUIT, ("push",)),
    "gates",
    _rust(ROOT, "crates/qulomb-core/src/parametric.rs", ("bind",)),
)
builder = (pair / "BuilderLifecycle.lean").read_text()
print("import GatePlanLink\nnamespace GateCache\nopen _root_.HostSnapshot")
print("\n".join(line for line in projection.splitlines() if not line.startswith("def nativeWalk")))
print(builder[builder.index("namespace BuilderLifecycle") : builder.index("abbrev Planes")])
print("end BuilderLifecycle\nend GateCache\nnamespace NativeCall\nopen MetalEntry")
print("def fromMethod : Named → Named")
catalog = named(gate, (SIM / "fusion/planner.rs").read_text()).split("def eligible", 1)[0]
for name, fields in re.findall(r"^  \| (\w+)(?: \(([^:]+) : Rat\))?$", catalog, re.M):
    args = fields.split()
    method = name.lower()
    actual = squash(extract(concrete, method))
    if sys.argv[1:] == ["--swap-u3"] and name == "U3":
        actual = actual.replace("{target,theta,phi,", "{target,theta:phi,phi:theta,")
    params = "".join("," + ("lambda_" if x == "lambda" else x) + ":f64" for x in args)
    start = f"fn{method}(&mutself,target:usize{params})->PyResult<()>{{self.push(Gate::"
    if not actual.startswith(start) or not actual.endswith("})}"):
        raise ValueError(actual)
    kind, record = actual[len(start) : -3].split("{")
    entries = record.rstrip(",").split(",")
    values = {x.split(":")[0]: x.split(":")[-1].removesuffix("_") for x in entries}
    if list(values) != ["target", *args] or values["target"] != "target":
        raise ValueError(actual)
    print(f"  | .{name} {' '.join(args)} => .{kind} {' '.join(values[x] for x in args)}")
print("end NativeCall")

# Reuse the two live Gram expressions with one rounding per scalar operation.
_, terms, loops = _gram(ROOT, wrong_sign=False)
print("def NativeCall.gramTerm (wide : Bool) (r : Rat → Rat) (a b x y : Rat) : Prod Rat Rat :=")
for width, loop in zip((32, 64), loops, strict=True):
    ordered(
        loop,
        f"constATOL:f{width}=1e-5;",
        f"constRTOL:f{width}=1e-5;",
        "forlhs_colin0..dim",
        "forrhs_colin0..dim",
        "letmutacc_re=0.0;",
        "letmutacc_im=0.0;",
        "forrowin0..dim",
        "letlhs=row*dim+lhs_col;",
        "letrhs=row*dim+rhs_col;",
        "AUDITED_Re",
        "AUDITED_Im",
        "letexpected=iflhs_col==rhs_col{1.0}else{0.0};",
        "ATOL+RTOL*expected",
    )
    parts = []
    for role in ("Re", "Im"):
        (expr,) = re.findall(rf"def unitaryGram{role}{width} .* := (.*)", terms)
        parts.append("r (" + re.sub(r"[ab]\*[xy]", r"r (\g<0>)", expr) + ")")
    print(("  if !wide then " if width == 32 else "  else ") + "(" + ", ".join(parts) + ")")

circuit = (ROOT / CIRCUIT).read_text()
ordered(
    extract(circuit, "validate_qubit"), "ifqubit>=n_qubits", "CoreError::QubitOutOfRange(qubit)"
)
validation = extract(circuit, "validate_gate")
for variant, fields, conflict in (
    ("Cnot", ["control", "target"], "control==target"),
    ("Cz", ["control", "target"], "control==target"),
    ("Swap", ["target1", "target2"], "target1==target2"),
    (
        "Toffoli",
        ["control1", "control2", "target"],
        "control1==control2||control1==target||control2==target",
    ),
):
    arm = validation.split(f"Gate::{variant} {{", 1)[1].split("Gate::", 1)[0]
    ordered(
        arm,
        *(f"validate_qubit(*{q})?;" for q in fields),
        f"if{conflict}",
        f"returnErr(CoreError::Invalid{variant});",
    )
ordered(
    extract(gate, "validate_multi_controlled_matrix"),
    "validate_unitary_f64(&matrix.re,&matrix.im,2)",
)
ordered(
    extract(gate, "multi_controlled"),
    "validate_multi_controlled_matrix(&matrix)?;",
    "Ok(Self::MultiControlled",
)
