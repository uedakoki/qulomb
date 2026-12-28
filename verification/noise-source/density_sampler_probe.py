"""Bind the density-specific output seams and compile the actual CPU finish."""

import ast
import subprocess
import symtable
import sys
from pathlib import Path

from lower_density_observable import _check_source, _function_digest
from lower_density_payload import check_payload
from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src/"
CPU = CORE + "simulator/density.rs"
METAL = CORE + "simulator/metal/density.rs"
CUDA = CORE + "simulator/runtime/cuda/density.rs"
PY = "python/qulomb_quri/density.py"
CUBE = CORE + "simulator/density/cube.rs"
SEAMS = {
    CPU: "run_cpu output_parts validate_expectations finite_runtime_value",
    CUBE: "execute run initialize apply_channel result sum",
    CORE + "kernels/density.rs": "density_diagonal_kernel",
    METAL: "launch_diagonal",
    CUDA: "read_f32_as_f64",
    CORE + "simulator/runtime/cuda/kernels.rs": "launch_density_diagonal",
    CORE + "simulator/metal/readback.rs": "try_copy_f32_as_f64",
    PY: (
        "_validated_probabilities _density_sampler create_density_matrix_sampler "
        "create_density_matrix_ideal_sampler create_density_matrix_state_sampler "
        "create_density_matrix_ideal_state_sampler"
    ),
}


def custody(root: Path) -> dict[str, str]:
    """Record the inspected functions, not unrelated file bytes."""
    return {
        f"{path}:{name}": _function_digest(path, name, (root / path).read_bytes().decode("utf-8"))
        for path, names in SEAMS.items()
        for name in names.split()
    }


def _density_imports(source: str) -> None:
    # The common guard checks np.iinfo(np.int64).max at the defining
    # assignment, plus the shared payload module. Bind the consumer names here.
    expected = {
        "_MAX_HOST_SAMPLE_SHOTS": "sampler",
        "_sampling_backend": None,
    }
    tree = ast.parse(source)
    scope = symtable.symtable(source, PY, "exec")
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    for name, module in expected.items():
        matching = [
            (node, alias)
            for node in imports
            for alias in node.names
            if (alias.asname or alias.name.split(".")[0]) in {name, "*"}
        ]
        if len(matching) != 1:
            raise ValueError(f"changed density sampling binding: {name}")
        node, alias = matching[0]
        if (
            node not in tree.body
            or not isinstance(node, ast.ImportFrom)
            or node.level != 1
            or node.module != module
            or alias.name != name
            or alias.asname is not None
            or scope.lookup(name).is_assigned()
            or any(
                isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names
                for node in ast.walk(tree)
            )
        ):
            raise ValueError(f"changed density sampling binding: {name}")


def _check_imports(root: Path) -> None:
    source = (root / PY).read_text()
    _density_imports(source)
    cap = "_MAX_HOST_SAMPLE_SHOTS"
    tree = ast.parse(source)
    (binding,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and any(alias.name == cap for alias in node.names)
    ]
    original = ast.unparse(binding)
    normalized = ast.unparse(tree)
    for wrong in (
        replace_once(
            normalized, original, original.replace(cap, f"_MAX_NATIVE_IDEAL_SHOTS as {cap}")
        ),
        replace_once(normalized, original, f"{original}, other as {cap}"),
        replace_once(normalized, original, original.replace(".sampler", ".other")),
        source + f"\n{cap} = 1\n",
    ):
        try:
            _density_imports(wrong)
        except ValueError as exc:
            if str(exc) != f"changed density sampling binding: {cap}":
                raise
        else:
            raise ValueError("accepted changed density host cap binding")


def _compiled(root: Path, out: Path, *, reordered: bool) -> None:
    cpu = (root / CPU).read_text()
    cube = (root / CUBE).read_text()
    kernel = extract((root / CORE / "kernels/density.rs").read_text(), "density_diagonal_kernel")
    # Replace only the CubeCL lane and termination primitives with a Rust loop.
    lane = kernel.split("{", 1)[1].rsplit("}", 1)[0]
    lane = replace_once(lane, "let index = ABSOLUTE_POS;", "")
    lane = replace_once(lane, "terminate!();", "continue;")
    result = extract(cube, "result")
    finish = result[result.index("let trace = ") : result.index("for term in terms {")]
    trace = 'let trace = finite_runtime_value(sum(&values), "density trace")?;'
    if reordered:
        finish = replace_once(finish, trace, "") + trace
    finish = replace_once(finish, "request.options.precision", "precision")
    diagonal = "\n\n".join((extract(cpu, "finite_runtime_value"), extract(cube, "sum")))
    reduction = (root / CORE / "simulator/reduction.rs").read_text().split("#[cfg(kani)]")[0]
    source = (
        (HERE / "density_sampler_probe.rs.in")
        .read_text()
        .replace("@REDUCTION@", reduction)
        .replace("@DIAGONAL@", diagonal)
        .replace("@LANE@", lane)
        .replace("@FINISH@", finish)
    )
    rust = out / ("wrong_order.rs" if reordered else "diagonal.rs")
    rust.write_text(source)
    binary = rust.with_suffix("")
    subprocess.run(
        ["rustc", "--edition", "2024", "--test", str(rust), "-o", str(binary)], check=True
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    rust.with_suffix(".log").write_text(run.stdout + run.stderr)
    if reordered:
        if (
            run.returncode != 101
            or "test reports_trace_failure_before_a_bad_diagonal_without_partial_result ... FAILED"
            not in run.stdout
            or "density matrix produced an invalid diagonal probability" not in run.stdout
        ):
            raise ValueError("reordering accepted or rejected for an unrelated reason")
    else:
        run.check_returncode()


def main(root: Path, out: Path, *, payload_only: bool = False) -> None:
    """Check the handoff and execute both compiled CPU boundaries."""
    check_payload(root, out / "public-payload")
    if payload_only:
        return
    # Reuse the already checked raw Rust/Python bodies at the native dispatch,
    # result tuple, and read/synchronization boundaries. This is source custody,
    # not a proof of device synchronization or the behavior of NumPy.
    _check_source(root)
    _check_imports(root)
    expected = dict(
        line.split() for line in (HERE / "density_sampler_source.sha256").read_text().splitlines()
    )
    if (actual := custody(root)) != expected:
        changed = sorted(
            key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key)
        )
        raise ValueError(f"changed density sampler seams: {changed}")
    for reordered in (False, True):
        _compiled(root, out, reordered=reordered)
    print("density sampler seams checked; real CPU finish passed; trace/diagonal reversal rejected")


if __name__ == "__main__":
    if not (len(sys.argv) == 3 or sys.argv[3:] == ["--payload-only"]):
        raise SystemExit(f"usage: {sys.argv[0]} ROOT OUT [--payload-only]")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), payload_only=len(sys.argv) == 4)
