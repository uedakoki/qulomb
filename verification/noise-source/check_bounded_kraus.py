"""Project the ordered CPU Kraus writes and the first checked result phases."""

import ast
import re
import sys
from hashlib import sha256
from pathlib import Path

from check_cpu_trace_source import check
from check_noise_admission import _require_import
from lower_gpu_density import dynamic_cube, extract, lower, squash
from lower_gpu_density_estimate import check_pauli_action, ordered

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src"


def _observation(cube: str, cells: str, accumulator: str) -> str:
    """Lower the ordered diagonal, mask-selected Pauli rows and compensated sum."""
    projections = []
    diagonal = dynamic_cube(cells, "density_diagonal_kernel")
    (address,) = re.findall(r"diagonal\[index\] = rho_re\[(index \* len \+ index)\];", diagonal)
    projections.append(
        f"def traceOffset (len basis : Nat) : Nat := {address.replace('index', 'basis')}"
    )
    ordered(
        extract(cube, "sum"),
        "let mut total = CompensatedSum::default();",
        "for &value in values {total.add(value.into());}",
        "total.finish()",
    )
    ordered(
        extract(cube, "result"),
        "density_diagonal_kernel::launch_unchecked::<F>(",
        "BufferArg::from_raw_parts(self.re.clone(), self.cells),",
        "BufferArg::from_raw_parts(row.clone(), len),",
        "host::read_into(client, row.clone(), &mut values)?;",
        'let trace = finite_runtime_value(sum(&values), "density trace")?;',
        "for term in terms {",
        "let (flip, parity, phase) = pauli_masks(request.circuit.n_qubits(), term)?;",
        "density_pauli_contributions_kernel::launch_unchecked::<F>(",
        "BufferArg::from_raw_parts(self.re.clone(), self.cells),",
        "BufferArg::from_raw_parts(self.im.clone(), self.cells),",
        "BufferArg::from_raw_parts(row.clone(), len),",
        "flip as u32, (flip >> 32) as u32, parity as u32, (parity >> 32) as u32, phase, len,",
        "host::read_into(client, row.clone(), &mut values)?;",
        "expectations.push(sum(&values));",
        "validate_expectations(&expectations)?;",
    )
    update = extract(accumulator, "add")
    finalize = extract(accumulator, "finish")
    if (
        not all(
            shape in update
            for shape in (
                "let next = self.sum + value;",
                "if self.sum.abs() >= value.abs()",
                "self.correction += (self.sum - next) + value;",
                "self.correction += (value - next) + self.sum;",
                "self.sum = next;",
            )
        )
        or "self.sum + self.correction" not in finalize
    ):
        raise ValueError("changed CPU density compensated accumulation")
    projections.append(
        """def realFoldStep (rn : Rat → Rat) (hi lo x : Rat) : Prod Rat Rat :=
  let next := rn (hi + x)
  let residual := if |x| ≤ |hi| then rn (rn (hi - next) + x) else rn (rn (x - next) + hi)
  (next, rn (lo + residual))
def realFoldFinish (rn : Rat → Rat) (hi lo : Rat) : Rat := rn (hi + lo)"""
    )

    body = dynamic_cube(cells, "density_pauli_contributions_kernel")
    (address,) = re.findall(r"let matrix_index = (index \* len \+ column);", body)
    address = address.replace("index", "basis").replace("column", "target")
    (sign,) = re.findall(
        r"contributions\[index\] = phase_re \* rho_re\[matrix_index\] "
        r"([+-]) phase_im \* rho_im\[matrix_index\];",
        body,
    )
    for width in ("32", "64"):
        projections.append(
            f"def pauliOffset{width} (len basis target : Nat) : Nat := {address}\n"
            f"def pauliLeaf{width} (rn : Rat → Rat) (pr pi re im : Rat) : Rat :=\n"
            f"  rn (rn (pr * re) {sign} rn (pi * im))"
        )
    return "\n".join(projections)


def project(root: Path) -> str:
    """Bind the streamed commits and readbacks independently of dot-rounding bounds."""
    core = root / CORE
    cube = (core / "simulator/density/cube.rs").read_text()
    cells = (core / "kernels/density.rs").read_text()
    check_pauli_action(root)
    lower(cells)
    dispatch = squash(extract(cube, "execute"))
    for width in (32, 64):
        if f"Precision::F{width}=>run::<f{width}>(" not in dispatch:
            raise ValueError("changed CPU density precision dispatch")
    ordered(
        extract(cube, "run"),
        "state.apply_channel(client, application.channel(), destination, cast)?;",
        "std::mem::swap(&mut state, destination);",
        "drop(spare);",
        "state.result::<F>(client, request)",
    )
    ordered(
        extract(cube, "apply_channel"),
        "for (index, operator) in channel.operators().iter().enumerate() {",
        "kraus_density_kernel::launch_unchecked::<F>(",
        "BufferArg::from_raw_parts(destination.re.clone(), self.cells),",
        "BufferArg::from_raw_parts(destination.im.clone(), self.cells),",
        "self.len, arity, dimension, 1, index != 0,",
    )
    # First write initializes the destination. Only subsequent launches read it.
    body = dynamic_cube(cells, "kraus_density_kernel")

    def commit(plane: str) -> str:
        ops = re.findall(rf"output_{plane}\[index\] (\+=|=) sum_{plane};", body)
        if ops != ["+=", "="]:
            raise ValueError("changed CPU Kraus accumulation or initialization")
        return "if accumulate then old + term else term"

    finish = extract(cube, "result")
    phases = (
        "let trace =",
        "if let Some(output) = &mut probabilities",
        "for term in terms {",
        "validate_expectations(&expectations)?",
    )
    stages = sorted(range(len(phases)), key=lambda i: finish.index(phases[i]))
    return f"""import GateRoundoff

namespace NativeCpuKraus
def commitReal (accumulate : Bool) (old term : Rat) : Rat := {commit("re")}
def commitImag (accumulate : Bool) (old term : Rat) : Rat := {commit("im")}
def finish32 : List Nat := {stages}
def finish64 : List Nat := {stages}
def committed32 {{A : Type}} (destination : A) : A := destination
def committed64 {{A : Type}} (destination : A) : A := destination
{_observation(cube, cells, (core / "simulator/reduction.rs").read_text())}
end NativeCpuKraus
"""


def verify(root: Path) -> None:
    """Bind the common complex arithmetic, reduction and public result routes."""
    # Keep the live Kraus materializer, Python-to-native method and exports:
    # rebinding can change the input coefficients or the observed result.
    for line in (HERE / "bounded-kraus-source.sha256").read_text().splitlines():
        expected, path = line.split()
        if sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed bounded Kraus source: {path}")
    check(root)
    # Raw Pauli already shares the trace guard; retain the distinct ideal result path.
    sampler = "python/qulomb_quri/_sampling_backend.py"
    (expected,) = (
        digest
        for digest, path in map(
            str.split, (HERE / "thermal_native.sha256").read_text().splitlines()
        )
        if path == sampler
    )
    if sha256((root / sampler).read_bytes()).hexdigest() != expected:
        raise ValueError("changed density ideal-weight validation")
    _require_import(
        ast.parse((root / "python/qulomb_quri/__init__.py").read_text()),
        "create_density_matrix_ideal_state_sampler",
        "from .density import create_density_matrix_ideal_state_sampler",
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    verify(base)
    print(project(base), end="")
