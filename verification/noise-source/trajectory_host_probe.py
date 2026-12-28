"""Exercise the exact GPU host procedures with synthetic callbacks and handles."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract
from negative_gpu_density import replace_once


def check_host(root: Path) -> None:
    """Bind the reviewed caller, upload, readback and scalar dispatch routines."""
    records = Path(__file__).with_name("trajectory_host.manifest").read_text().splitlines()
    for record in records:
        expected, path, name = record.split()
        body = extract((root / path).read_text(), name)
        if sha256(body.encode()).hexdigest() != expected:
            raise ValueError(f"re-audit GPU trajectory host function {path}:{name}")


def lower(root: Path, mutant: str) -> str:
    """Copy the backend procedures, shared selector and RNG from the checkout."""
    paths = {"METAL": root / "metal/trajectory.rs", "CUDA": root / "runtime/cuda/trajectory.rs"}
    bodies = {kind: extract(p.read_text(), "apply_channel") for kind, p in paths.items()}
    shared = [
        ("cpu/sampling.rs", ["advance_rng", "next_random"]),
        ("cpu/measurement.rs", ["scan_distribution", "advance_distribution"]),
        ("trajectory.rs", ["select_branch", "invalid_branch_probability"]),
    ]
    neumaier = (root / "reduction.rs").read_text().split("#[cfg(kani)]")[0]
    bodies["SHARED"] = "\n".join(
        [neumaier]
        + [extract((root / path).read_text(), name) for path, names in shared for name in names]
    )
    modulus = 2**64
    bodies["SEED"] = str(((2**62 - 1) * pow(6_364_136_223_846_793_005, -1, modulus)) % modulus)
    if mutant == "early":
        bodies["METAL"] = replace_once(
            bodies["METAL"], "threshold < cumulative", "threshold <= cumulative"
        )
    elif mutant == "wrong-norm":
        bodies["CUDA"] = replace_once(bodies["CUDA"], "probabilities[selected]", "probabilities[0]")
    elif mutant == "stale-metal-norm":
        bodies["METAL"] = replace_once(
            bodies["METAL"], "measured_probability.sqrt()", "probabilities[selected].sqrt()"
        )
    elif mutant != "positive":
        raise ValueError(f"unsupported fixture: {mutant}")

    proof = Path(__file__).with_suffix(".rs.in").read_text()
    for name, content in bodies.items():
        adjusted = re.sub(r"pub\([^)]*\) ", "", content)
        proof = replace_once(proof, f"@{name}@", adjusted)
    return proof


if __name__ == "__main__":
    root = Path(sys.argv[1])
    check_host(root)
    print(lower(root / "crates/qulomb-core/src/simulator", sys.argv[2]))
