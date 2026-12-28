"""Connect the independent admission table to the active build and Rust routes."""

import ast
import hashlib
import itertools
import subprocess
import sys
import tomllib
from pathlib import Path

from extract_parametric_binding import _from_import_unshadowed
from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BRIDGE = "crates/qulomb-python/src/"
CORE = "crates/qulomb-core/src/"
FEATURES = tuple(
    option
    for count in range(4)
    for option in itertools.combinations(("cuda", "metal", "vulkan"), count)
)
RUST = {
    BRIDGE + "simulator.rs": "run run_unfused",
    BRIDGE + "simulator/request.rs": "parse_device parse_precision",
    BRIDGE
    + "simulator/core.rs": "run_statevector probabilities prepare_state run_shots run_trajectory",
    BRIDGE + "error.rs": "to_py_err",
    CORE + "simulator/runtime/cuda/device.rs": (
        "cuda_target_os_supported initialize_client open_client cuda_runtime_preflight"
    ),
    CORE + "simulator/dispatch.rs": (
        "check_gpu_precision run_cuda_f32 run_cuda run_vulkan prepare_cuda prepare_vulkan "
        "run_cuda_shots run_vulkan_shots cuda_probabilities vulkan_probabilities"
    ),
    CORE + "simulator/gpu.rs": "client execute launch read evaluate",
    CORE + "simulator/gpu/shots.rs": "shots execute measure",
    CORE + "simulator/trajectory.rs": "run_cuda run_vulkan select_and_collapse select_branch",
    CORE
    + "simulator/trajectory/gpu.rs": "run preflight execute apply_channel apply_kraus normalize",
    CORE + "simulator/density.rs": "run_cuda run_vulkan run_gpu",
    CORE + "simulator/density/cube.rs": "execute_gpu run apply_channel result",
    CORE + "simulator/device_reduction.rs": "probabilities",
    CORE + "simulator/vulkan.rs": "admit_precision public_client",
    CORE + "simulator/runtime.rs": "cuda_client run_cuda_f32 stage_error catch_stage",
    CORE
    + "simulator/metal/device.rs": "client_initialization_panic_error metal_client sync_client",
}
PYTHON = {
    "python/qulomb/__init__.py": (),
    "python/qulomb/_protocols.py": ("Device", "Precision"),
    "python/qulomb/simulator.py": ("__init__", "run", "_run_with_gate_fusion"),
    "python/qulomb/_error_translation.py": ("raise_public_native_error",),
    "python/qulomb/_metal_diagnostics.py": (
        "probe_metal",
        "_metal_feature_enabled",
        "_native_target_os",
    ),
    "tools/diagnostics/cli.py": ("probe_cuda", "_cargo_probe"),
}
IMPORTS = {
    "python/qulomb/__init__.py": ((".simulator", "Simulator"),),
    "python/qulomb/simulator.py": (
        ("._native", "NativeSimulator"),
        ("._native", "cuda_feature_enabled"),
        ("._native", "vulkan_feature_enabled"),
        ("._protocols", "Device"),
        ("._protocols", "Precision"),
    ),
    "python/qulomb/_metal_diagnostics.py": ((".", "_native"), (".simulator", "Simulator")),
}


def _read(path: str) -> str:
    return (ROOT / path).read_bytes().decode()


def _rust_type(path: str, declaration: str) -> str:
    source = _read(path)
    start = source.index(declaration)
    return source[start : source.index("\n}", start) + 2]


def fingerprints() -> str:
    """Keep exact Rust bytes and Python syntax at the audited seams."""
    cells = {
        "python/qulomb/__init__.py": _read("python/qulomb/__init__.py"),
        BRIDGE + "lib.rs": _read(BRIDGE + "lib.rs"),
        BRIDGE + "simulator.rs:registration/imports/new": _read(BRIDGE + "simulator.rs").split(
            "    #[pyo3(signature", 1
        )[0],
        BRIDGE + "simulator/core.rs:imports": _read(BRIDGE + "simulator/core.rs").split(
            "pub(super) struct StateVectorCoreResult", 1
        )[0],
    }
    for path, names in RUST.items():
        source = _read(path)
        for name in names.split():
            cells[f"{path}:{name}"] = extract(source, name)
    for path, names in PYTHON.items():
        tree = ast.parse(_read(path))
        scope = tree
        if path == "python/qulomb/simulator.py":
            (scope,) = (
                cls
                for cls in tree.body
                if isinstance(cls, ast.ClassDef) and cls.name == "Simulator"
            )
        for name in names:
            (node,) = (
                n
                for n in scope.body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
            )
            cells[f"{path}:{name}"] = ast.dump(node)
        for package, name in IMPORTS.get(path, ()):
            _from_import_unshadowed(tree, package, name)
    for name, path in (
        ("pub enum Device", CORE + "device.rs"),
        ("pub enum Precision", CORE + "statevector.rs"),
    ):
        cells[f"{path}:{name}"] = _rust_type(path, name)
    return "".join(
        f"{hashlib.sha256(value.encode()).hexdigest()}  {label}\n" for label, value in cells.items()
    )


def _check_manifest(root: Path = ROOT) -> None:
    extension = tomllib.loads((root / "crates/qulomb-python/Cargo.toml").read_text())
    core = tomllib.loads((root / "crates/qulomb-core/Cargo.toml").read_text())
    build = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["maturin"]
    if (
        build["manifest-path"] != "crates/qulomb-python/Cargo.toml"
        or build["module-name"] != "qulomb._native"
        or build.get("features", [])
        or not build["locked"]
        or extension["lib"] != {"name": "_native", "crate-type": ["cdylib"]}
        or extension["features"]
        != {
            "default": [],
            "cuda": ["qulomb-core/cuda"],
            "metal": ["qulomb-core/metal"],
            "vulkan": ["qulomb-core/vulkan"],
        }
        or core["features"]["default"]
    ):
        raise ValueError("native wheel/package selection or feature forwarding changed")
    for feature, edge in (
        ("cuda", "cubecl/cuda"),
        ("metal", "cubecl/metal-native"),
        ("vulkan", "cubecl/wgpu"),
    ):
        if edge not in core["features"][feature]:
            raise ValueError(f"core feature {feature} does not select its backend")


def _resolved_features(option: tuple[str, ...], path: Path) -> None:
    command = [
        "cargo",
        "tree",
        "--locked",
        "--offline",
        "--manifest-path",
        "crates/qulomb-python/Cargo.toml",
        "-p",
        "qulomb-python",
        "--edges",
        "normal",
        "--prefix",
        "none",
        "--format",
        "{p}|{f}",
    ]
    if option:
        command.extend(("--features", ",".join(option)))
    tree = subprocess.check_output(command, cwd=ROOT, text=True)
    path.write_text(tree)
    nodes = {}
    for line in tree.splitlines():
        pkg, features = line.split("|", 1)
        nodes[pkg.split()[0]] = set(features.removesuffix(" (*)").split(","))
    selected = set(option)
    for pkg in ("qulomb-core", "qulomb-python"):
        if nodes[pkg].intersection({"cuda", "metal", "vulkan"}) != selected:
            raise ValueError(f"{pkg}: unexpected effective features in {option}")
    if "cpu" not in nodes.get("cubecl", ()) or "cubecl-cpu" not in nodes:
        raise ValueError(f"missing CubeCL CPU runtime in {option}")
    edges = {"cuda": "cuda", "metal": "metal-native", "vulkan": "wgpu"}
    for feature, enabled in edges.items():
        if (enabled in nodes.get("cubecl", ())) != (feature in selected):
            raise ValueError(f"wrong resolved CubeCL {feature} backend in {option}")


def _probe() -> str:
    read = _read
    lib = read(BRIDGE + "lib.rs")
    request = read(BRIDGE + "simulator/request.rs")
    rows = {
        "DEVICE": "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"
        + _rust_type(CORE + "device.rs", "pub enum Device"),
        "PRECISION": "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"
        + _rust_type(CORE + "statevector.rs", "pub enum Precision"),
        "PARSE": "\n".join(extract(request, name) for name in ("parse_device", "parse_precision")),
        "NEW": extract(read(BRIDGE + "simulator.rs"), "new"),
        "EXPORTS": "\n".join(
            extract(lib, name)
            for name in (
                "metal_feature_enabled",
                "cuda_feature_enabled",
                "vulkan_feature_enabled",
                "native_target_os",
            )
        ),
        "CUDA_PUBLIC": extract(read(CORE + "simulator/dispatch.rs"), "run_cuda"),
        "VULKAN_PUBLIC": extract(read(CORE + "simulator/dispatch.rs"), "run_vulkan"),
        "CUDA_CORE": extract(read(CORE + "simulator/dispatch.rs"), "run_cuda_f32"),
        "CUDA_RUNTIME": extract(read(CORE + "simulator/runtime.rs"), "run_cuda_f32"),
        "CUDA_TARGET": extract(
            read(CORE + "simulator/runtime/cuda/device.rs"), "cuda_target_os_supported"
        ),
        "RESULT": _rust_type(
            BRIDGE + "simulator/core.rs", "pub(super) struct StateVectorCoreResult"
        ),
        "NO_READBACK": extract(read(BRIDGE + "simulator/core.rs"), "run_no_readback"),
        "CPU_DISCARD": extract(
            read(CORE + "simulator/cpu/execution.rs"), "run_no_readback_with_options"
        ),
        "METAL_SYNC": extract(
            read(CORE + "simulator/metal/execution.rs"), "run_no_readback_with_options"
        ),
        "DISPATCH": extract(read(BRIDGE + "simulator/core.rs"), "run_statevector"),
    }
    source = (HERE / "native_probe.rs.in").read_text()
    for tag, code in rows.items():
        source = replace_once(source, f"@{tag}@", code)
    return source


def _compile(text: str, path: Path, option: tuple[str, ...]) -> Path:
    source = path.with_suffix(".rs")
    source.write_text(text)
    flags = [arg for feature in option for arg in ("--cfg", f'feature="{feature}"')]
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "--crate-name",
            "device_probe",
            *flags,
            str(source),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


def check_fingerprints() -> None:
    """Check the audited source boundaries independently of the native build."""
    if fingerprints() != (HERE / "admission_source.sha256").read_text():
        raise ValueError("public native admission/registration/diagnostic source changed")


def _check_native(out: Path) -> None:
    _check_manifest()
    check_fingerprints()
    expected = [
        line for line in (out / "table.tsv").read_text().splitlines() if line.count("\t") == 8
    ]
    if len(expected) != 768:
        raise ValueError("incomplete independent admission relation")
    source = _probe()
    for option in FEATURES:
        tag = "_".join(option) or "default"
        _resolved_features(option, out / f"cargo_{tag}.txt")
        binary = _compile(source, out / f"probe_{tag}", option)
        actual = subprocess.check_output([binary], text=True)
        (out / f"admission_{tag}.tsv").write_text(actual)
        rows = actual.splitlines()
        # The compiler's actual host target, not a fake macOS compile.
        target = rows[0].split("\t")[0]
        config = [
            target,
            str(int("metal" in option)),
            str(int("cuda" in option)),
            str(int("vulkan" in option)),
        ]
        accepted = [line for line in expected if line.split("\t")[:4] == config]
        if sorted(rows) != sorted(accepted) or len(accepted) != 32:
            raise ValueError(f"live constructor differs from the independent table: {tag}")
        print(f"{target}/{tag}: 32 exact constructor configurations and tagged dispatch agree")

    swap_export = replace_once(
        source,
        'fn cuda_feature_enabled() -> bool {\n    cfg!(feature = "cuda")\n}',
        'fn cuda_feature_enabled() -> bool {\n    cfg!(feature = "metal")\n}',
    )
    cpu_fallback = replace_once(
        source,
        "let state = qulomb_core::simulator::run_cuda(circuit, options, gate_fusion)?;",
        "let state = cpu::run_with_options(circuit, options)?;",
    )
    vulkan_fallback = replace_once(
        source,
        "super::gpu::Gpu::Vulkan.run(circuit, options, gate_fusion)",
        "super::cpu::run_with_options(circuit, options)",
    )
    core_fallback = replace_once(
        source,
        """    runtime::run_cuda_f32(
        plan.circuit().n_qubits(),
        re,
        im,
        plan.circuit().gates(),
        plan.cuda_fused_operations(),
    )""",
        "    super::cpu::run_with_options(circuit, options)",
    )
    ignored_resource = replace_once(
        source,
        "let _ = run_with_options_and_fusion(circuit, options, gate_fusion)?;",
        "let _ = run_with_options_and_fusion(circuit, options, gate_fusion);",
    )
    if sys.platform == "linux":
        binary = _compile(vulkan_fallback, out / "vulkan_fallback", ("vulkan",))
        result = subprocess.run([binary], capture_output=True, text=True, check=False)
        if result.returncode == 0 or "assertion failed: matches!(failed" not in result.stderr:
            raise ValueError("Vulkan fallback mutation not detected")
        print("vulkan_fallback: rejected")
    for tag, mutant, expected_failure in (
        ("ignored_resource", ignored_resource, "right: Err(ResourceAllocationFailed(37))"),
        ("swapped_export", swap_export, "assertion `left == right` failed"),
        ("cuda_cpu_fallback", cpu_fallback, 'right: Some(DeviceUnavailable("cuda"))'),
        ("cuda_inner_cpu_fallback", core_fallback, 'right: Some(DeviceUnavailable("cuda"))'),
    ):
        binary = _compile(mutant, out / tag, ("cuda",))
        result = subprocess.run([binary], capture_output=True, text=True, check=False)
        (out / f"{tag}.log").write_text(result.stdout + result.stderr)
        if result.returncode == 0 or expected_failure not in result.stderr:
            raise ValueError(f"{tag}: actual compiled source mutation not detected")
        print(f"{tag}: rejected")


if __name__ == "__main__":
    _check_native(Path(sys.argv[1]).resolve())
