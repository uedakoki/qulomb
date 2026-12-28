"""Project the CUDA narrow producer's actual backing-bank operand."""

import re
import sys
from hashlib import sha256
from pathlib import Path


def _main() -> None:
    root = Path(sys.argv[1])
    kernels = root / "crates/qulomb-core/src/kernels/mod.rs"
    if sha256(kernels.read_bytes()).hexdigest() != (
        "f19e8cfd4cee23efd2bcc831ce240e4afc0f40af47da7237abf9591f1cfdfc64"
    ):
        raise SystemExit("unreviewed active dense and measurement kernel modules")
    path = root / "crates/qulomb-core/src/simulator/runtime/shots.rs"
    source = path.read_text()
    (call,) = re.finditer(
        r"launch_measurement_probabilities\(\s*backend,\s*"
        r"(state_re,\s*state_im|&buffers\.scratch\.as_ref\(\)\.unwrap\(\)\.real,\s*"
        r"&buffers\.scratch\.as_ref\(\)\.unwrap\(\)\.imag)(?=,)",
        source,
    )
    masked = source[: call.start(1)] + "<OBSERVED_SHOT_BANK>" + source[call.end(1) :]
    if sha256(masked.encode()).hexdigest() != (
        "352dee8886806aa3db84e6f27b56c9ea22e6aab3559f8270eeaa191e1163e51e"
    ):
        raise SystemExit("unreviewed CUDA shot control or operands")
    active = "true" if call[1].startswith("state_re,") else "false"
    print(
        "namespace ActualCudaDenseBetween\n"
        f"def narrowUsesActive : Bool := {active}\n"
        "end ActualCudaDenseBetween"
    )


if __name__ == "__main__":
    _main()
