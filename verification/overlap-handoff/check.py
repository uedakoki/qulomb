"""Join the audited raw-state and overlap proofs, with a small ordinary quota check."""

import argparse
import ast
import re
import subprocess
import sys
from hashlib import sha256
from importlib import import_module
from importlib.metadata import distribution, version
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PAIR = HERE.parent / "pair-index"
sys.path.insert(0, str(PAIR))
from extract_host_state_numbers import check_materialization  # noqa: E402
from extract_host_state_numbers import lower as lower_host  # noqa: E402
from extract_initial_state_handoff import _rust  # noqa: E402
from extract_overlap import extract as lower_overlap  # noqa: E402

CORE = "crates/qulomb-core/src/simulator"
CORE_ERROR = "crates/qulomb-core/src/error.rs"
PY_ERROR = "crates/qulomb-python/src/error.rs"
ERROR_CUSTODY = {
    CORE_ERROR,
    PY_ERROR,
    "crates/qulomb-python/src/simulator/error.rs",
    "python/qulomb/_error_translation.py",
}
METAL = f"{CORE}/metal/resource.rs"
CUDA = f"{CORE}/runtime/cuda"
METAL_PROBE = ("checked_aligned_bytes", "preflight_allocation", "preflight_execution_buffers")
CUDA_PROBE = (
    "state_component_bytes",
    "checked_device_bytes",
    "unitary_resource_allocation_bytes",
    "preflight_allocation",
)
# Native producer/dispatch bodies are already checked by SV-HOST-002. The
# additional calls here are the ordinary limit lookups and case-specific loops.
RUST = {
    f"{CORE}/plan.rs": (
        "new_with_readback",
        "new_with_readback_and_output_phase_and_fusion",
        "device_allocations",
    ),
    f"{CORE}/cpu/execution.rs": (
        "run_with_options_and_fusion",
        "run_with_options_and_fusion_and_extra",
    ),
    METAL: ("resource_limits", *METAL_PROBE),
    f"{CUDA}/resource.rs": ("max_allocation_bytes", *CUDA_PROBE),
    f"{CUDA}/execution.rs": ("preflight_device_allocations", "preflight_f32_request"),
}
QURI = {
    "state": (
        "state/__init__.py",
        "24287e949b5997dcbe0b3230059a05439ca9deceb9370a7f5232986e95cec3be",
    ),
    "state.state": (
        "state/state.py",
        "f280d768fe4503da97188e5ae817e365fbf6264e1f4e3b96689d46413979113f",
    ),
    "state.state_vector": (
        "state/state_vector.py",
        "de7bbd1573f72e37577ca7eddecc2fa6a081871fd94980ff401b9028eb123588",
    ),
    "utils.array": (
        "utils/array.py",
        "8d246e3949e7a34a5ad12063ecd885fd40080524b348bab272761cb98580319a",
    ),
}


def _require(condition: bool, why: str) -> None:
    if not condition:
        raise SystemExit(why)


def _require_binding(
    root: Path, file: str, module: str, name: str, alias: str | None = None
) -> None:
    tree = ast.parse((root / "python" / file).read_text(encoding="utf-8"))
    binding = alias or name
    found = [
        (node, use)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for use in node.names
        if (use.asname or use.name) in {binding, "*"}
    ]
    _require(
        len(found) == 1
        and isinstance(node := found[0][0], ast.ImportFrom)
        and node in tree.body
        and (node.module, node.level, found[0][1].name, found[0][1].asname)
        == (module, 1, name, alias)
        and not any(
            (
                isinstance(n, ast.Name)
                and n.id == binding
                and isinstance(n.ctx, (ast.Store, ast.Del))
            )
            or (
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.name == binding
            )
            for n in ast.walk(tree)
        ),
        f"changed overlap binding: {file}:{binding}",
    )


def _ordinary_propagation(root: Path) -> str:
    sites = (
        (
            f"{CORE}/cpu/execution.rs",
            "run_with_options_and_fusion_and_extra",
            "PlanReadback::NoReadback,\n    )?;",
        ),
        (
            f"{CORE}/metal/execution.rs",
            "execute_plan_to_device_with_lifecycle_and_allocation",
            "preflight_execution_buffers(plan, len, limits)?;",
        ),
        (
            f"{CUDA}/execution.rs",
            "execute_to_device",
            "preflight_device_allocations(&context, len, request.gates)?;",
        ),
    )
    bits = [str(token in _rust(root, path, (name,))).lower() for path, name, token in sites]
    return f"def sourceStops : List Bool := [{', '.join(bits)}]"


def quri_transport(*, reverse: bool) -> str:
    """Verify the loaded QURI vector owner; lower its reviewed basis order."""
    core = distribution("quri-parts-core")
    expected = "0.30.0"
    _require(core.version == expected and version("numpy") == "2.5.5", "QURI/NumPy pin changed")
    for name, (relative, digest) in QURI.items():
        path = core.locate_file(f"quri_parts/core/{relative}").resolve()
        module = import_module(f"quri_parts.core.{name}")
        _require(bool(module.__file__) and Path(module.__file__).resolve() == path, name)
        _require(sha256(path.read_bytes()).hexdigest() == digest, f"changed QURI owner: {name}")
    from quri_parts.core.state import QuantumStateVector
    from quri_parts.core.state.state_vector import QuantumStateVectorMixin, readonly_array
    from quri_parts.core.utils import array

    _require(QuantumStateVector.__mro__[1] is QuantumStateVectorMixin, "QURI vector owner changed")
    _require(readonly_array is array.readonly_array, "QURI readonly array binding changed")
    # Deliberately narrow semantic negative: the same valid assignment with
    # a reversed basis order. It is never written into the installed package.
    body = core.locate_file("quri_parts/core/state/state_vector.py").read_text(encoding="utf-8")
    slot = "            self._vector = vector\n"
    _require(body.count(slot) == 1, "missing actual QURI stored vector")
    if reverse:
        body = body.replace(slot, "            self._vector = vector[::-1]\n")
    direction = "" if slot in body else ".reverse"
    return f"def sourceVector (v : List Overlap.C) : List Overlap.C := v{direction}"


def _proof(root: Path, *, reverse: bool) -> str:
    estimator = root / "python/qulomb_quri/estimator.py"
    _require_binding(
        root,
        "qulomb/simulator.py",
        "_error_translation",
        "raise_public_native_error",
        "_raise_public_native_error",
    )
    _require_binding(root, "qulomb_quri/estimator.py", "_estimator_result", "ExactEstimate")
    for name in ("create_vector_overlap_estimator", "create_vector_overlap_weighted_sum_estimator"):
        _require_binding(root, "qulomb_quri/__init__.py", "estimator", name)
    return "\n".join(
        (
            (PAIR / "ScalarAngle.lean").read_text(encoding="utf-8"),
            check_materialization(root),
            lower_host(
                (root / "crates/qulomb-python/src/statevector.rs").read_text(encoding="utf-8"),
                (root / "python/qulomb/statevector.py").read_text(encoding="utf-8"),
            ),
            (PAIR / "HostStateNumbers.lean").read_text(encoding="utf-8"),
            lower_overlap(estimator),
            (HERE / "Overlap.lean").read_text(encoding="utf-8"),
            "namespace OverlapHandoff",
            quri_transport(reverse=reverse),
            _ordinary_propagation(root),
            "end OverlapHandoff",
            (HERE / "OverlapHandoff.lean").read_text(encoding="utf-8"),
        )
    )


def fingerprints(root: Path) -> str:
    """Only named ordinary-plan functions not checked by the earlier join."""
    return "".join(
        f"{sha256(_rust(root, path, names).encode()).hexdigest()}  {path}\n"
        for path, names in RUST.items()
    )


def _check_error_custody(root: Path) -> None:
    # Shared Rust discriminators, the PyO3 metadata producer and the public
    # translator are already audited. Reuse just these files.
    manifest = root / "verification/pauli-egress/sources.sha256"
    found = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line:
            continue
        expected, path, selector = line.split()
        if path not in ERROR_CUSTODY:
            continue
        _require(
            selector == "*" and sha256((root / path).read_bytes()).hexdigest() == expected,
            f"changed ordinary error custody: {path}",
        )
        found.add(path)
    _require(found == ERROR_CUSTODY, "missing ordinary error custody")
    native = (root / "crates/qulomb-python/src/simulator.rs").read_text(encoding="utf-8")
    _require(
        native.count("mod error;") == 1 and native.count("error::to_py_err,") == 1,
        "changed ordinary PyO3 error translator binding",
    )


def _core_error_probe(root: Path) -> str:
    # Retain the real enum, code(), and as_str(). Only thiserror's Display
    # plumbing and the unrelated compact-counts payload are omitted.
    source = (root / CORE_ERROR).read_text(encoding="utf-8")
    source = re.sub(r"(?ms)^    #\[error\(.*?\)\]\n", "", source)
    return (
        source.replace("use thiserror::Error;\n", "")
        .replace(
            "use crate::compact_counts::CompactNativeCountsError;",
            "#[derive(Debug, PartialEq, Eq)] pub struct CompactNativeCountsError;",
        )
        .replace("Debug, Error, PartialEq", "Debug, PartialEq")
    )


def _rust_probe(root: Path) -> str:
    def items(path: str, names: tuple[str, ...], visibility: str = "") -> str:
        return "\n".join(f"{visibility}fn {name}{_rust(root, path, (name,))}" for name in names)

    return (
        (HERE / "small_preflight.rs.in")
        .read_text(encoding="utf-8")
        .replace("ACTUAL_CORE_ERROR", _core_error_probe(root))
        .replace(
            "ACTUAL_PY_CATEGORY",
            f"fn category_for_core_code{_rust(root, PY_ERROR, ('category_for_core_code',))}",
        )
        .replace("ACTUAL_METAL", items(METAL, METAL_PROBE))
        .replace("ACTUAL_CUDA_RESOURCES", items(f"{CUDA}/resource.rs", CUDA_PROBE, "pub(super) "))
        .replace("ACTUAL_CUDA", items(f"{CUDA}/execution.rs", ("preflight_device_allocations",)))
    )


def _run(root: Path) -> None:
    _check_error_custody(root)
    _require(
        fingerprints(root) == (HERE / "sources.sha256").read_text(), "ordinary preflight changed"
    )
    _require(
        subprocess.check_output(["lean", "--version"], text=True).startswith(
            "Lean (version 4.36.0,"
        ),
        "Lean 4.36.0 required",
    )
    with TemporaryDirectory(prefix="overlap-handoff-") as temporary:
        work = Path(temporary)
        for case in ("exact", "reverse"):
            path = work / f"{case}.lean"
            path.write_text(_proof(root, reverse=case == "reverse"), encoding="utf-8")
            result = subprocess.run(
                ["lean", "-DwarningAsError=true", str(path)], capture_output=True, text=True
            )
            print(result.stdout, end="")
            _require(not result.stderr, result.stderr)
            rejected = any(
                "OverlapHandoff.vector_keeps_basis" in line and "sorryAx" in line
                for line in result.stdout.splitlines()
            )
            if case == "exact":
                _require(
                    result.returncode == 0 and "sorryAx" not in result.stdout, "actual join failed"
                )
            else:
                _require(
                    result.returncode != 0 and rejected, "wrong QURI basis order went undetected"
                )
        source = _rust_probe(root)
        guard = "resource::preflight_allocation(bytes, limit_bytes)?;"
        classify = "Self::ResourceLimitExceeded { .. } => CoreErrorCode::ResourceLimitExceeded,"
        _require(source.count(guard) == 1, "missing real CUDA ordinary unitary quota")
        _require(source.count(classify) == 1, "missing real core resource error discriminator")
        for case, code, expected in (
            ("preflight", source, None),
            (
                "without_cuda_unitary_limit",
                source.replace(guard, "let _ = (bytes, limit_bytes);"),
                "requested_bytes: 64, limit_bytes: 63",
            ),
            (
                "wrong_resource_code",
                source.replace(
                    classify,
                    classify.replace(
                        "CoreErrorCode::ResourceLimitExceeded",
                        "CoreErrorCode::BackendExecutionFailed",
                    ),
                ),
                '("backend_execution_failed", "runtime")',
            ),
        ):
            probe = work / f"{case}.rs"
            probe.write_text(code, encoding="utf-8")
            binary = work / case
            subprocess.run(
                ["rustc", "--edition=2021", "-Dwarnings", str(probe), "-o", str(binary)],
                check=True,
            )
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            print(result.stdout, end="")
            if expected is None:
                _require(result.returncode == 0, result.stderr)
            else:
                _require(result.returncode != 0 and expected in result.stderr, f"{case} escaped")
                print(f"expected rejection: {case}: {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=HERE.parents[1])
    args = parser.parse_args()
    _run(args.root)
