"""Join the actual QURI input/copy order to the density resource contract."""

import argparse
import ast
import json
import subprocess
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from lower_density_observable import _function_digest
from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src/simulator/density.rs"
NATIVE = "crates/qulomb-python/src/simulator/density.rs"
ADAPTER = "python/qulomb_quri/_density_noise.py"
DENSITY = "python/qulomb_quri/density.py"
SAMPLER = "python/qulomb_quri/sampler.py"
BRIDGE = "python/qulomb/simulator.py"
ORDER = "for boundary, targets, noise in plan.scheduled:"
REVERSED = "for boundary, targets, noise in reversed(plan.scheduled):"
_PLATFORM_LIMIT = '_USIZE_MAX = (1 << (calcsize("P") * 8)) - 1'
_ITEM_SIZE = "_COMPLEX128_BYTES = np.dtype(np.complex128).itemsize"
ERROR_FILES = {
    "crates/qulomb-core/src/error.rs",
    "crates/qulomb-python/src/error.rs",
    "python/qulomb/_error_translation.py",
}
# Select the admission seams from the old manifests, not all output kernels.
REUSE = {
    "density_observable_source.sha256": {
        NATIVE: "new preflight run validate_pauli_metadata",
        BRIDGE: "_preflight_density_matrix _run_density_matrix",
        DENSITY: "_density_request create_density_matrix_estimator",
    },
    "density_sampler_source.sha256": {
        DENSITY: "_density_sampler create_density_matrix_sampler "
        "create_density_matrix_ideal_sampler create_density_matrix_state_sampler "
        "create_density_matrix_ideal_state_sampler",
    },
    "trajectory_terminal_source.sha256": {
        SAMPLER: "_stochastic_trajectory_counts create_stochastic_vector_sampler "
        "create_stochastic_vector_state_sampler",
        BRIDGE: "__init__ _run_trajectory _prepare_initial_state",
        "crates/qulomb-python/src/simulator.rs": "run_trajectory",
        "crates/qulomb-python/src/simulator/core.rs": "run_trajectory",
        ADAPTER: "_scheduled_noise _append_noise_pairs _plan_noise_model _materialize_noise_plan",
    },
}
NEW = {
    ADAPTER: "_validate_memory_limit _matrix_payload_count _channel_shape "
    "_validate_kraus_noise _kraus_operators",
    DENSITY: "_initial_state _materialize_initial_state",
    NATIVE: "preflight_density_memory initial_state_copy_bytes validate_initial_state "
    "validate_density_support validate_density_build_support",
    CORE: "estimate_density_resources estimate_cpu_peak_bytes "
    "estimate_metal_density_peak_bytes estimate_cuda_density_peak_bytes "
    "estimate_gpu_density_peak_bytes gpu_peak",
}


def _read(root: Path, path: str) -> str:
    return (root / path).read_text(encoding="utf-8")


def _fingerprints(root: Path, seams: dict[str, str], adapter: str) -> dict[str, str]:
    return {
        f"{path}:{name}": _function_digest(
            path, name, adapter if path == ADAPTER else _read(root, path)
        )
        for path, names in seams.items()
        for name in names.split()
    }


def _check_sources(root: Path, adapter: str) -> None:
    _require_constants(adapter)
    for name, seams in (*REUSE.items(), ("noise_admission_source.sha256", NEW)):
        actual = _fingerprints(root, seams, adapter)
        expected = dict(line.split() for line in (HERE / name).read_text().splitlines())
        for key, digest in actual.items():
            if expected.get(key) != digest:
                raise ValueError(f"changed noise admission seam: {key}")
    # CUDA density delegates its gate upload peak to the shared resource module.
    resource = "crates/qulomb-core/src/simulator/resource.rs"
    rows = _read(root, "verification/raw-gpu-geometry/admission.sha256").splitlines()
    (expected_resource,) = [digest for digest, path in map(str.split, rows) if path == resource]
    if sha256((root / resource).read_bytes()).hexdigest() != expected_resource:
        raise ValueError(f"changed noise admission seam: {resource}")
    error_manifest = _read(root, "verification/pauli-egress/sources.sha256")
    custody = {}
    for line in error_manifest.splitlines():
        if line and not line.startswith("#"):
            digest, path, selector = line.split()
            if path in ERROR_FILES and selector == "*":
                custody[path] = digest
    if custody.keys() != ERROR_FILES or any(
        sha256((root / path).read_bytes()).hexdigest() != digest for path, digest in custody.items()
    ):
        raise ValueError("changed shared native/public error metadata sources")
    bindings = (
        (NATIVE, "use crate::{circuit::NativeCircuit, simulator::request, simulator::to_py_err};"),
        ("crates/qulomb-python/src/simulator.rs", "error::to_py_err,"),
        ("crates/qulomb-python/src/simulator/error.rs", "pub(super) use crate::error::to_py_err;"),
    )
    for path, binding in bindings:
        if _read(root, path).count(binding) != 1:
            raise ValueError(f"changed native density error binding: {path}")


def _require_import(tree: ast.Module, name: str, expected: str) -> None:
    found = [
        (n, alias)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for alias in n.names
        if (alias.asname or alias.name) in {name, "*"}
    ]
    (declaration,) = ast.parse(expected).body
    (wanted,) = [a for a in declaration.names if (a.asname or a.name) == name]
    if (
        len(found) != 1
        or type(node := found[0][0]) is not type(declaration)
        or node not in tree.body
        or ast.dump(found[0][1]) != ast.dump(wanted)
        or (
            isinstance(node, ast.ImportFrom)
            and (node.module, node.level) != (declaration.module, declaration.level)
        )
        or any(
            (isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, (ast.Store, ast.Del)))
            or (
                isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name
            )
            for n in ast.walk(tree)
        )
    ):
        raise ValueError(f"changed noise admission binding: {name}")


def _require_constants(source: str) -> None:
    tree = ast.parse(source)
    _require_import(tree, "calcsize", "from struct import calcsize")
    _require_import(tree, "np", "import numpy as np")
    for statement, diagnostic in (
        (_PLATFORM_LIMIT, "changed actual platform-sized memory limit"),
        (_ITEM_SIZE, "changed planned Kraus element width"),
    ):
        (expected,) = ast.parse(statement).body
        name = expected.targets[0].id
        writes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load)
        ]
        if len(writes) != 1 or not any(ast.dump(n) == ast.dump(expected) for n in tree.body):
            raise ValueError(diagnostic)


def _ordered_calls(tree: ast.Module, name: str, stages: dict[str, str]) -> str:
    (fn,) = (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    calls = sorted(
        (n.lineno, n.col_offset, key)
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and (key := ast.unparse(n.func)) in stages
    )
    if sorted(key for _, _, key in calls) != sorted(stages):
        raise ValueError(f"changed admission stages: {name}")
    return ", ".join(stages[key] for _, _, key in calls)


def _projection(root: Path, payload_source: str) -> str:
    _require_constants(payload_source)
    common = "from ._density_noise import _materialize_noise_plan, _plan_noise_model"
    density, sampler = (ast.parse(_read(root, p)) for p in (DENSITY, SAMPLER))
    for tree in (density, sampler):
        for binding in ("_materialize_noise_plan", "_plan_noise_model"):
            _require_import(tree, binding, common)
    _require_import(density, "Simulator", "from qulomb import Simulator")
    _require_import(sampler, "Simulator", "from qulomb import Simulator")
    public = ast.parse(_read(root, "python/qulomb/__init__.py"))
    _require_import(public, "Simulator", "from .simulator import Simulator")
    _require_import(
        ast.parse(_read(root, BRIDGE)),
        "NativeDensitySimulator",
        "from ._native import NativeDensitySimulator",
    )
    _require_import(
        ast.parse(_read(root, BRIDGE)),
        "_raise_public_native_error",
        "from ._error_translation import raise_public_native_error as _raise_public_native_error",
    )
    dense = _ordered_calls(
        density,
        "_density_request",
        {
            "_plan_noise_model": ".plan",
            "Simulator._preflight_density_matrix": ".quota",
            "_materialize_noise_plan": ".materialize",
            "Simulator._run_density_matrix": ".launch",
        },
    )
    trajectory = _ordered_calls(
        sampler,
        "_stochastic_trajectory_counts",
        {
            "_plan_noise_model": ".plan",
            "_materialize_noise_plan": ".materialize",
            "Simulator": ".select",
            "rng.bit_generator.random_raw": ".seed",
            "simulator._run_trajectory": ".launch",
        },
    )
    if payload_source.count(ORDER) + payload_source.count(REVERSED) != 1:
        raise ValueError("expected one actual materialization loop")
    return f"""import Std
namespace NoiseAdmission
inductive Stage where
  | plan | quota | materialize | select | seed | launch
def sourceDensity : List Stage := [{dense}]
def sourceTrajectory : List Stage := [{trajectory}]
def sourceForward : Bool := {str(ORDER in payload_source).lower()}
end NoiseAdmission
"""


def _source_negatives(root: Path, work: Path) -> None:
    payload = _read(root, ADAPTER)
    for case, old, new, diagnostic in (
        (
            "narrowed_platform_limit",
            _PLATFORM_LIMIT,
            "_USIZE_MAX = (1 << 32) - 1",
            "changed actual platform-sized memory limit",
        ),
        (
            "narrowed_kraus_element",
            _ITEM_SIZE,
            _ITEM_SIZE.replace("np.complex128", "np.complex64"),
            "changed planned Kraus element width",
        ),
        (
            "omitted_matrix_count",
            "count = len(matrices)",
            "count = len(matrices[:1])",
            f"changed noise admission seam: {ADAPTER}:_matrix_payload_count",
        ),
    ):
        try:
            _check_sources(root, replace_once(payload, old, new))
        except ValueError as error:
            if str(error) != diagnostic:
                raise
            (work / f"{case}.log").write_text(f"{error}\n")
        else:
            raise ValueError(f"{case} escaped the actual source check")


def _lean(root: Path, work: Path) -> None:
    payload = _read(root, ADAPTER)
    for case, admitted in (
        ("joined", payload),
        ("reversed_placement", replace_once(payload, ORDER, REVERSED)),
    ):
        source = _projection(root, admitted) + (HERE / "NoiseAdmission.lean").read_text()
        proof = work / f"{case}.lean"
        proof.write_text(source)
        check = subprocess.run(
            ["lean", "-DwarningAsError=true", str(proof)], text=True, capture_output=True
        )
        proof.with_suffix(".log").write_text(check.stdout + check.stderr)
        if case == "joined":
            check.check_returncode()
            if "sorryAx" in check.stdout:
                raise ValueError("unexpected sorryAx")
        elif not check.returncode or not any(
            "NoiseAdmission.placement_at" in line and "sorryAx" in line
            for line in check.stdout.splitlines()
        ):
            raise ValueError("reversed placement escaped the theorem")
    print("Lean: identity vs occurrence, budget headroom, fail-first and ordered placement")


def _native_probe(root: Path, work: Path) -> None:
    command = [
        "cargo",
        "build",
        "--locked",
        "--offline",
        "-p",
        "qulomb-core",
        "-p",
        "qulomb-python",
        "--lib",
    ]
    cargo = subprocess.check_output([*command, "--message-format=json"], cwd=root, text=True)
    modules = {}
    for line in cargo.splitlines():
        artifact = json.loads(line)
        if artifact.get("reason") == "compiler-artifact":
            name = artifact["target"]["name"]
            if name in {"num_complex", "qulomb_core"}:
                modules[name] = next(
                    Path(path) for path in artifact["filenames"] if path.endswith(".rlib")
                )
    if modules.keys() != {"num_complex", "qulomb_core"}:
        raise ValueError("actual core/complex rlib missing in cargo metadata")
    source = extract(_read(root, NATIVE), "preflight_density_memory")
    marker = "let channel_copy_bytes = channel_shapes\n        .iter()"
    for case, body in (
        ("actual_budget", source),
        ("dropped_bridge_occurrence", replace_once(source, marker, marker + ".take(1)")),
    ):
        unit = work / f"{case}.rs"
        unit.write_text(
            (HERE / "noise_admission_probe.rs.in").read_text().replace("ACTUAL_PREFLIGHT", body)
        )
        binary = work / case
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-Dwarnings",
                "-L",
                f"dependency={modules['num_complex'].parent}",
                *[
                    part
                    for name, path in modules.items()
                    for part in ("--extern", f"{name}={path}")
                ],
                str(unit),
                "-o",
                str(binary),
            ],
            check=True,
        )
        check = subprocess.run([str(binary)], text=True, capture_output=True)
        unit.with_suffix(".log").write_text(check.stdout + check.stderr)
        if case == "actual_budget":
            print(check.stdout, end="")
            check.check_returncode()
        elif not check.returncode or "per-application bridge budget" not in check.stderr:
            raise ValueError("removed bridge copy escaped the actual budget probe")
    print("native: per-application bridge validator and failing compiled single-copy mutant")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    root = HERE.parents[1]
    if any(version(f"quri-parts-{part}") != "0.30.0" for part in ("core", "circuit", "rust")):
        raise SystemExit("QURI Parts 0.30.0 required")
    if not subprocess.check_output(["lean", "--version"], text=True).startswith(
        "Lean (version 4.36.0,"
    ):
        raise SystemExit("Lean 4.36.0 required")
    out = opts.output.resolve()
    out.mkdir()
    _check_sources(root, _read(root, ADAPTER))
    _source_negatives(root, out)
    _lean(root, out)
    _native_probe(root, out)
