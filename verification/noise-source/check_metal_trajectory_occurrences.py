"""Check the Metal f32 ordered-application handoff using existing Lean contracts."""

import argparse
import difflib
import hashlib
import os
import subprocess
from pathlib import Path

from check_quri_trajectory_bridge import _projection as quri_projection
from lower_gpu_density import extract
from lower_gpu_density import lower as density_projection
from lower_gpu_trajectory import lower as trajectory_projection
from lower_trajectory_selector import lower as selector_projection
from lower_trajectory_tree_geometry import _project, _raw_geometry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = "crates/qulomb-core/src"
METAL = f"{CORE}/simulator/metal/trajectory.rs"
SLOT = "let channel = channels.get(application_index).ok_or_else(|| {"
REUSE = "let channel = channels.get(0).ok_or_else(|| {"
FRESH = """let measured_probability = f64::from(device_norm(
        client,
        scratch_re,
        scratch_im,
        contributions,
        scalar,
        len,
    )?);"""
CACHED = "let measured_probability = probabilities[selected];"


def _ordered(text: str, *parts: str) -> None:
    if any(text.count(part) != 1 for part in parts):
        raise ValueError("unrecognized unique Metal trajectory operation")
    indexes = [text.index(part) for part in parts]
    if indexes != sorted(indexes):
        raise ValueError("changed Metal trajectory operation order")


def _verify_manifests(host: str) -> None:
    live = HERE / "trajectory-state-live.sha256"
    raw = ROOT / "verification/raw-gpu-geometry/admission.sha256"
    facades = {
        f"{CORE}/simulator/metal.rs",
        f"{CORE}/simulator/metal/device.rs",
        f"{CORE}/simulator/metal/dispatch.rs",
        f"{CORE}/simulator/metal/readback.rs",
        f"{CORE}/simulator/metal/resource.rs",
        f"{CORE}/simulator/metal/runtime.rs",
    }
    for manifest, wanted in ((live, None), (raw, facades)):
        seen = set()
        for expected, path in (line.split() for line in manifest.read_text().splitlines()):
            if wanted is not None and path not in wanted:
                continue
            if path in seen:
                raise ValueError(f"duplicate Metal trajectory authority: {path}")
            seen.add(path)
            data = host.encode() if path == METAL else (ROOT / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(
                    f"changed active Metal trajectory source outside projected slots: {path}"
                )
        if not (wanted or {METAL}) <= seen:
            raise ValueError(f"missing Metal trajectory source rows: {manifest}")


def _metal_projection(host: str) -> str:
    if (host.count(SLOT), host.count(REUSE)) not in {(1, 0), (0, 1)}:
        raise ValueError("unrecognized Metal prepared-channel index")
    if (host.count(FRESH), host.count(CACHED)) not in {(1, 0), (0, 1)}:
        raise ValueError("unrecognized Metal selected normalization operand")
    reuse = REUSE in host
    cached = CACHED in host
    operational = host.replace(REUSE, SLOT, 1).replace(CACHED, FRESH, 1)
    _verify_manifests(operational)
    pre, loop = extract(operational, "run_trajectory").split("for _ in 0..shots {", 1)
    _ordered(pre, "prepare_channels(&client, &request, limits)?", "initialize_rng(request.seed)?")
    if "next_random(" in pre or "next_random(" in extract(operational, "prepare_channels"):
        raise ValueError("a native draw precedes prepared-channel admission")
    _ordered(
        loop,
        "launch_copy_state(",
        "let mut application_index = 0usize",
        "request.applications.get(application_index)",
        "application.after_gate() != boundary",
        SLOT,
        "apply_channel(\n                    &client,\n"
        "                    &mut state_re,\n                    &mut state_im,",
        "application_index += 1",
        "request.circuit.gates().get(boundary)",
        "launch_gate(\n                    &client,\n"
        "                    &mut state_re,\n                    &mut state_im,",
        "let threshold = next_random(&mut rng) as f32",
        "launch_terminal_sample(\n            &client,\n"
        "            &state_re,\n            &state_im,",
        "sync_client(&client, &[&outcome])?",
        "read_buffer(&client, outcome.clone())?",
        "checked_readback::<u64>",
        "if selected_index >= len",
        "increment_count(&mut counts, selected)?",
    )
    _ordered(
        extract(operational, "prepare_channels"),
        "for application in request.applications",
        "let channel = application.channel()",
        "for &target in channel.targets()",
        "for operator in channel.operators()",
        "real.extend(operator.real().iter()",
        "imaginary.extend(operator.imaginary().iter()",
        "channels.push(PreparedChannel",
    )
    _ordered(
        extract(operational, "apply_channel"),
        "for operator in &prepared.operators",
        "let threshold = next_random(rng) * total",
        "prepared.operators.get(selected)",
        "launch_kraus(\n        client,\n        state_re,\n        state_im,\n"
        "        scratch_re,\n        scratch_im,\n        operator,\n        &prepared.targets,",
        FRESH,
        "if !measured_probability.is_finite() || measured_probability <= 0.0",
        "launch_normalize(client, scratch_re, scratch_im, len, inverse_norm)?",
        "std::mem::swap(state_re, scratch_re)",
        "std::mem::swap(state_im, scratch_im)",
    )
    return (
        "import GpuTrajectoryProtocol\n"
        "namespace NativeMetalOccurrence\n"
        f"def preparedSlot ({'_i' if reuse else 'i'} : Nat) : Nat := {'0' if reuse else 'i'}\n"
        "def selectedNormBackend : GpuTrajectoryProtocol.Backend"
        f" := .{'cuda' if cached else 'metal'}\n"
        "end NativeMetalOccurrence\n"
    )


def _compile(path: Path, out: Path) -> None:
    subprocess.run(
        ["lean", "-DwarningAsError=true", "-o", str(out / f"{path.stem}.olean"), str(path)],
        cwd=out,
        check=True,
    )


def _dependencies(out: Path) -> None:
    # Recompile only the existing dependency graph used by the three
    # interfaces. This does not run probes, emit GPU source, or build Cargo.
    generated = {
        "NativeDensityCell": density_projection((ROOT / CORE / "kernels/density.rs").read_text()),
        "NativeTrajectory": trajectory_projection(
            (ROOT / CORE / "kernels/trajectory.rs").read_text()
        ),
        "NativeTrajectorySelector": selector_projection(ROOT),
        "NativeRawGrid": _raw_geometry(ROOT),
        "NativeTrajectoryGeometry": _project(ROOT, False, False),
        "QuriTrajectoryBridge": quri_projection()
        + (HERE / "QuriTrajectoryBridge.lean").read_text(),
    }
    for module in (
        "NativeDensityCell",
        "NativeTrajectory",
        "Kraus",
        "GpuDensityLayout",
        "TrajectoryBits",
        "GpuTrajectoryAction",
        "GpuTrajectoryProtocol",
        "ConditionalPath",
        "TrajectoryTerminal",
        "TrajectoryNormalizationBound",
        "TrajectoryStatePath",
        "TrajectorySpec",
        "TrajectoryRefinement",
        "TrajectoryChoiceRefinement",
        "NativeTrajectorySelector",
        "TrajectoryBranchLive",
        "TrajectoryHeapSpec",
        "TrajectoryHeapSource",
        "TrajectoryCommittedBorn",
        "NativeRawGrid",
        "Geometry",
        "NativeTrajectoryGeometry",
        "TrajectoryTreeGeometry",
        "GpuDensityExecution",
        "QuriTrajectoryBridge",
    ):
        source = out / f"{module}.lean"
        if module in generated:
            source.write_text(generated[module])
        elif module == "Geometry":
            source.write_bytes((ROOT / "verification/raw-gpu-geometry/Geometry.lean").read_bytes())
        else:
            source.write_bytes((HERE / source.name).read_bytes())
        _compile(source, out)


def _check(host: str, out: Path) -> tuple[int, str]:
    projection = out / "NativeMetalOccurrence.lean"
    projection.write_text(_metal_projection(host))
    _compile(projection, out)
    checked = subprocess.run(
        ["lean", "-DwarningAsError=true", "MetalTrajectoryOccurrences.lean"],
        cwd=out,
        capture_output=True,
        check=False,
        text=True,
    )
    return checked.returncode, checked.stdout + checked.stderr


def _main(out: Path) -> None:
    version = subprocess.check_output(["lean", "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("Metal trajectory occurrence gate requires Lean 4.36.0")
    out.mkdir()
    os.environ["LEAN_PATH"] = os.pathsep.join(filter(None, (str(out), os.getenv("LEAN_PATH"))))
    (out / "lean-version.txt").write_text(version)
    _dependencies(out)
    (out / "MetalTrajectoryOccurrences.lean").write_bytes(
        (HERE / "MetalTrajectoryOccurrences.lean").read_bytes(),
    )
    stock = (ROOT / METAL).read_text()
    if REUSE in stock or CACHED in stock:
        raise ValueError("expected the actual stock Metal prepared slot and fresh norm")
    cases = {
        "stock": (stock, 0, ()),
        "slot-reuse": (
            stock.replace(SLOT, REUSE, 1),
            1,
            ("preparedSlot i = i", "Except.ok [(0, 2)]"),
        ),
        "cached-norm": (
            stock.replace(FRESH, CACHED, 1),
            1,
            ("weights[j]?", "p.norm true scratch", "zero selected norm"),
        ),
        "restored": (stock, 0, ()),
    }
    results = {}
    for name, (host, expected, witnesses) in cases.items():
        if host != stock:
            (out / f"{name}.patch").write_text(
                "".join(
                    difflib.unified_diff(
                        stock.splitlines(keepends=True),
                        host.splitlines(keepends=True),
                        fromfile=f"a/{METAL}",
                        tofile=f"b/{METAL}",
                    )
                )
            )
        (out / f"{name}.projected.lean").write_text(_metal_projection(host))
        rc, log = _check(host, out)
        (out / f"{name}.exit").write_text(f"{rc}\n")
        (out / f"{name}.log").write_text(log)
        if rc != expected or any(fragment not in log for fragment in witnesses):
            raise ValueError(f"unexpected {name} outcome ({rc}):\n{log}")
        if rc == 0 and "sorryAx" in log:
            raise ValueError(log)
        results[name] = log
    if results["stock"] != results["restored"]:
        raise ValueError("restored Metal trajectory proof output differs")
    print("Metal trajectory occurrences: stock / wrong slot / cached norm / restored (0/1/1/0)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new evidence directory")
    args = parser.parse_args()
    _main(args.output.resolve())
