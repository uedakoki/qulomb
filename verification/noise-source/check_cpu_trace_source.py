"""Tie the CPU density trace leaves to the reviewed live source."""

import ast
import re
import sys
from hashlib import sha256
from pathlib import Path

from check_noise_admission import ADAPTER, DENSITY, _check_sources, _projection, _require_import
from lower_gpu_density import dynamic_cube, extract, lower, squash

HERE = Path(__file__).resolve().parent


def check(root: Path) -> None:
    """Check the reviewed route without importing or running product code."""
    # Reuse the exact native density callbacks and public estimator already
    # audited for thermal factors. This check gives no theorem about floats.
    for line in (HERE / "thermal_native.sha256").read_text().splitlines():
        expected, path = line.split()
        if path.endswith("_sampling_backend.py"):
            continue  # The identity estimator does not run the sampler.
        if sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed CPU trace seam: {path}")

    payload = (root / ADAPTER).read_text()
    _check_sources(root, payload)
    order = _projection(root, payload)
    if (
        "[.plan, .quota, .materialize, .launch]" not in order
        or "def sourceForward : Bool := true" not in order
    ):
        raise ValueError("changed density admission or materialization order")
    # Keep the f64-canonical materializer and the top-level estimate binding.
    tree = ast.parse(payload)
    (materializer,) = (
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_kraus_payload"
    )
    # Same published fingerprint as the thermal probe (source, not bytecode).
    body = ast.get_source_segment(payload, materializer)
    if body is None or sha256((body + "\n").encode()).hexdigest() != (
        "94b27c894a09bb3f0f07fd432cb46202a7b54313c2fb4ccfb30a928570685d00"
    ):
        raise ValueError("changed complex128 Kraus materializer")
    _require_import(
        ast.parse((root / DENSITY).read_text()),
        "ExactEstimate",
        "from ._estimator_result import ExactEstimate",
    )
    check_estimator_result(root)
    _require_import(
        ast.parse((root / "python/qulomb_quri/__init__.py").read_text()),
        "create_density_matrix_estimator",
        "from .density import create_density_matrix_estimator",
    )


def check_estimator_result(root: Path) -> None:
    """Guard against constructor hooks that replace the stored estimate."""
    estimate = (root / "python/qulomb_quri/_estimator_result.py").read_bytes()
    if sha256(estimate).hexdigest() != (
        "0bf3e7d5cb7052bd034f610c1b6d297dae38c519a5ca5c876e807bc14b944931"
    ):
        raise ValueError("changed raw density estimate wrapper")


def projection(root: Path) -> str:
    """Lower the CPU Kraus coefficient accesses and Pauli scalar operands."""
    core = root / "crates/qulomb-core/src"
    cube = (core / "simulator/density/cube.rs").read_text()
    cells = (core / "kernels/density.rs").read_text()
    lower(cells)
    call = squash(extract(cube, "apply_channel"))
    if (
        "for(index,operator)inchannel.operators().iter().enumerate()" not in call
        or "kraus_density_kernel::launch_unchecked::<F>(" not in call
        or "self.len,arity,dimension,1,index!=0,);" not in call
    ):
        raise ValueError("CPU Kraus must stream one operator at a time")
    body = dynamic_cube(cells, "kraus_density_kernel")

    # Each CPU launch contains a single operator. Its starting offset is zero.
    def binding(name: str, local: str, inner: str) -> str:
        (expression,) = re.findall(rf"let {name} = operator_offset \+ ([a-z_+* ]+);", body)
        names = {
            "dimension": "dim",
            local: "row" if local == "local_row" else "col",
            inner: "inner",
        }
        return " ".join(names.get(word, word) for word in expression.split())

    phase = dynamic_cube(cells, "density_pauli_contributions_kernel")
    (sign,) = re.findall(
        r"contributions\[index\] = phase_re \* rho_re\[matrix_index\] "
        r"([+-]) phase_im \* rho_im\[matrix_index\];",
        phase,
    )
    if "let source_row_offset = source_row * len;" not in body or (
        "let source_index = source_row_offset + source_column;" not in body
    ):
        raise ValueError("changed CPU Kraus source index")
    return f"""namespace NativeCpuTrace
def leftCoefficient (dim row inner : Nat) : Nat :=
  {binding("left_index", "local_row", "input_local_row")}
def rightCoefficient (dim col inner : Nat) : Nat :=
  {binding("right_index", "local_column", "input_local_column")}
def sourceIndex (len row col : Nat) : Nat := row * len + col
def pauli32 (phaseRe phaseIm valueRe valueIm : Rat) : Rat :=
  phaseRe * valueRe {sign} phaseIm * valueIm
def pauli64 (phaseRe phaseIm valueRe valueIm : Rat) : Rat :=
  phaseRe * valueRe {sign} phaseIm * valueIm
end NativeCpuTrace
"""


if __name__ == "__main__":
    base = Path(sys.argv[1])
    check(base)
    print(projection(base), end="")
