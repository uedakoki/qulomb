"""Check the actual CUDA f32 trajectory's ordered application-to-public-count seam."""

import argparse
import difflib
import hashlib
import os
import subprocess
from pathlib import Path

from check_quri_trajectory_bridge import _projection as _bridge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = "crates/qulomb-core/src/simulator/runtime/cuda/trajectory.rs"
STOCK = b"let channel = channels.get(application_index).ok_or_else(|| {"
REUSE = b"let channel = channels.get(0).ok_or_else(|| {"
# The active boundary loop mutates this state via a fallible gate, then
# continues; after the loop the terminal tree reads that same state.
BOUNDARY_HANDOFF = b"""            if let Some(gate) = request.circuit.gates().get(boundary) {
                kernels::execute_prepared_gate(
                    &context,
                    &mut state,
                    len,
                    gate,
                    &mut unitary_scratch,
                )?;
            }
        }

        let threshold = next_random(&mut rng) as f32;
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_trajectory_probability_tree_leaves(
                &context,
                &state,
"""
FACADES = {
    "crates/qulomb-core/src/simulator/runtime.rs",
    "crates/qulomb-core/src/simulator/runtime/cuda.rs",
    "crates/qulomb-core/src/simulator/runtime/cuda/kernels.rs",
    "crates/qulomb-core/src/simulator/runtime/cuda/resource.rs",
}


def _source_rows(manifest: Path, required: set[str]) -> dict[str, str]:
    found = {}
    for digest, path in (row.split() for row in manifest.read_text().splitlines()):
        if path in required:
            if path in found:
                raise ValueError(f"duplicate CUDA trajectory source authority: {path}")
            found[path] = digest
    if missing := required - found.keys():
        raise ValueError(f"missing active CUDA trajectory source authority: {sorted(missing)}")
    return found


def project(host: bytes) -> str:
    """Bind the gate/terminal state edges; only the prepared slot may vary."""
    if host.count(BOUNDARY_HANDOFF) != 1:
        raise ValueError("unrecognized mutable gate to current terminal state handoff")
    if (host.count(STOCK), host.count(REUSE)) not in {(1, 0), (0, 1)}:
        raise ValueError("unrecognized actual CUDA trajectory prepared-channel operand")
    active = {
        CUDA,
        "crates/qulomb-core/src/kernels/mod.rs",
        "crates/qulomb-core/src/kernels/trajectory.rs",
        "crates/qulomb-core/src/lib.rs",
        "crates/qulomb-core/src/simulator/mod.rs",
        "crates/qulomb-core/src/simulator/trajectory.rs",
        "crates/qulomb-python/src/lib.rs",
        "crates/qulomb-python/src/simulator.rs",
        "crates/qulomb-python/src/simulator/core.rs",
        "crates/qulomb-python/src/simulator/trajectory.rs",
        "python/qulomb/_error_translation.py",
        "python/qulomb_quri/sampler.py",
    }
    authority = _source_rows(HERE / "trajectory-state-live.sha256", active)
    authority.update(_source_rows(ROOT / "verification/raw-gpu-geometry/admission.sha256", FACADES))
    for path, digest in authority.items():
        # The full prior authority also guards shared error translation and
        # the actual QURI/native entry, not just dormant named functions.
        data = host.replace(REUSE, STOCK, 1) if path == CUDA else (ROOT / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"changed active trajectory source outside the prepared slot: {path}")
    name, index = ("_i", "0") if REUSE in host else ("i", "i")
    return (
        "namespace NativeCudaOccurrence\n"
        f"def cudaPreparedSlot ({name} : Nat) : Nat := {index}\n"
        "def cudaContinueAfterGate (reached : Except E S) (suffix : S → Except E A)"
        " : Except E A := reached.bind suffix\n"
        "def cudaTerminalRead (read : S → Except E A) (state : S) : Except E A"
        " := read state\n"
        "end NativeCudaOccurrence\n"
    )


def _compile_lean(source: Path, out: Path) -> None:
    subprocess.run(
        ["lean", "-DwarningAsError=true", "-o", str(out / f"{source.stem}.olean"), str(source)],
        cwd=out,
        check=True,
    )


def _check_case(host: bytes, out: Path) -> subprocess.CompletedProcess[str]:
    source = out / "NativeCudaOccurrence.lean"
    source.write_text(project(host))
    _compile_lean(source, out)
    spec = out / "CudaTrajectoryOccurrences.lean"
    return subprocess.run(
        ["lean", "-DwarningAsError=true", spec.name],
        cwd=out,
        capture_output=True,
        check=False,
        text=True,
    )


def _main(out: Path) -> None:
    version = subprocess.check_output(["lean", "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("CUDA trajectory occurrence gate requires Lean 4.36.0")
    out.mkdir()
    os.environ["LEAN_PATH"] = os.pathsep.join(filter(None, (str(out), os.getenv("LEAN_PATH"))))
    (out / "lean-version.txt").write_text(version)
    for name in (
        "Kraus",
        "GpuDensityExecution",
        "ConditionalPath",
        "TrajectoryTerminal",
        "CudaTrajectoryOccurrences",
    ):
        (out / f"{name}.lean").write_bytes((HERE / f"{name}.lean").read_bytes())
    for name in ("Kraus", "GpuDensityExecution", "ConditionalPath", "TrajectoryTerminal"):
        _compile_lean(out / f"{name}.lean", out)

    # Re-check the existing typed public bridge against live captured operands;
    # no QURI imports, Python simulator, or device required.
    bridge = out / "QuriTrajectoryBridge.lean"
    bridge.write_text(_bridge() + (HERE / bridge.name).read_text())
    _compile_lean(bridge, out)
    host = (ROOT / CUDA).read_bytes()
    if host.count(STOCK) != 1 or REUSE in host:
        raise ValueError("expected stock CUDA trajectory prepared operand in current source")
    changed = host.replace(STOCK, REUSE, 1)
    (out / "reused-first-slot.patch").write_text(
        "".join(
            difflib.unified_diff(
                host.decode().splitlines(keepends=True),
                changed.decode().splitlines(keepends=True),
                fromfile=f"a/{CUDA}",
                tofile=f"b/{CUDA}",
            )
        )
    )
    serial = {"stock": host, "reused-first-slot": changed, "restored": host}
    results = {}
    for tag, data in serial.items():
        run = _check_case(data, out)
        results[tag] = (run.returncode, run.stdout + run.stderr)
        (out / f"{tag}.projection.lean").write_text(project(data))
        (out / f"{tag}.log").write_text(results[tag][1])
        (out / f"{tag}.exit").write_text(f"{run.returncode}\n")
        if tag != "reused-first-slot" and (run.returncode or "sorryAx" in results[tag][1]):
            raise ValueError(results[tag][1])
    red, log = results["reused-first-slot"]
    if red != 1 or "cudaPreparedSlot index = index" not in log or "[(3, 2)]" not in log:
        raise ValueError(f"expected typed original occurrence and finite counts rejection:\n{log}")
    if results["stock"] != results["restored"]:
        raise ValueError("restored CUDA trajectory occurrence output differs")
    print("CUDA trajectory occurrences: stock / reused first slot typed red / restored (0/1/0)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new evidence directory")
    _main(parser.parse_args().output.resolve())
