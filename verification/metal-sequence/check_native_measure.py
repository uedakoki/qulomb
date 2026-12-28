"""Check the Qulomb builder's measurement operands and project the width-check order."""

import ast
import sys

from check_host_snapshot import ROOT
from lower_entry import CORE, ordered
from lower_gpu_density import extract, squash

tree = ast.parse((ROOT / "python/qulomb/circuit.py").read_text())
(builder,) = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CircuitBuilder")


def method(name: str) -> str:
    """Read only the selected Qulomb builder method."""
    (fn,) = (n for n in builder.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.unparse(fn)


ordered(
    method("measure"),
    "target_list = self._normalize_measurement_operand(targets,",
    "normalize=self._normalize_qubit)",
    "cbit_list = self._normalize_measurement_operand(cbits,",
    "minimum=0, maximum=self._n_clbits - 1))",
    "return self._append(self._builder.measure, target_list, cbit_list)",
)
ordered(
    method("_normalize_measurement_operand"),
    "if scalar is not None:",
    "return [normalize(value)]",
    "values = list(value)",
    "return [normalize(item) for item in values]",
)
ordered(method("_normalize_qubit"), "minimum=0, maximum=self._n_qubits - 1)")
ordered(method("_append"), "native_method(*args)")
bridge = (ROOT / "crates/qulomb-python/src/circuit.rs").read_text()
ordered(
    extract(bridge, "measure"),
    "targets:Vec<usize>,cbits:Vec<usize>",
    "self.push(Gate::Measurement{targets,cbits})",
)
ordered(
    extract(bridge, "append_concrete"),
    "circuit.inner.gates().get(gate_index)",
    "self.inner.push_concrete(gate.clone()).map_err(to_py_err)",
)
core = (CORE / "circuit.rs").read_text()
ordered(
    extract(core, "try_snapshot_parts"),
    "for gate in source_gates",
    "gates.push(match gate",
    "Gate::Measurement{targets,cbits}=>Gate::Measurement{",
    "targets:try_snapshot_vec(targets)?,cbits:try_snapshot_vec(cbits)?,",
)
param = (CORE / "parametric.rs").read_text()
ordered(
    extract(param, "bind"),
    "validate_values(values,self.parameter_count)?",
    "CircuitBuilder::new_with_clbits(self.n_qubits,self.n_clbits)?",
    "for gate in &self.gates",
    "ParametricGate::Concrete(gate)=>gate.clone()",
    "builder.push(concrete)?",
    "builder.build()",
)
ordered(extract(core, "validate_qubit"), "if qubit>=n_qubits", "CoreError::QubitOutOfRange(qubit)")
arm = (
    squash(extract(core, "validate_gate"))
    .split("Gate::Measurement{targets,cbits}=>{", 1)[1]
    .split("Gate::X{", 1)[0]
)
shape = "iftargets.is_empty()||targets.len()!=cbits.len(){"
loop = "for(index,target)intargets.iter().enumerate(){"
width = "iftargets.len()>=usize::BITSasusize{"
if sys.argv[1:] == ["--width-first"]:
    first, middle, last = arm.index(loop), arm.index(width), arm.index("Ok(())")
    arm = arm[:first] + arm[middle:last] + arm[first:middle] + arm[last:]
ordered(
    arm,
    shape,
    "CoreError::InvalidInput",
    loop,
    "iftargets[..index].contains(target)||cbits[..index].contains(&cbits[index])",
    "CoreError::InvalidInput",
    "validate_qubit(*target)?;",
    "ifcbits[index]>=n_clbits",
    "CoreError::InvalidInput",
    "Ok(())",
)
ordered(
    arm,
    shape,
    width,
    'CoreError::ResourceSizeOverflow{operation:"measurement outcome width",}',
    "Ok(())",
)
if arm.count(width) != 1 or arm.count(loop) != 1:
    raise ValueError("ambiguous measurement validation")
print("import NativeCall\nnamespace MixedCall")
print("def widthFirst : Bool :=", str(arm.index(width) < arm.index(loop)).lower())
print("end MixedCall")
