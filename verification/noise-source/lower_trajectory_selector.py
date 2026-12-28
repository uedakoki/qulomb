"""Project the guarded host's first positive hit: Metal prefix, CUDA residual."""

import sys
from pathlib import Path

from lower_gpu_density import extract, squash

METAL = """
    let threshold = next_random(rng) * total;
    let mut cumulative = 0.0;
    let mut selected = None;
    for (index, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if *probability > 0.0 && threshold < cumulative {
            selected = Some(index);
            break;
        }
    }
    let selected = selected.or_else(|| probabilities.iter().rposition(|value| *value > 0.0))
"""

SHARED_SELECTOR = """
    let mut threshold = next_random(rng) * total;
    scan_distribution(probabilities, &mut |&probability| {
        advance_distribution(&mut threshold, probability)
    })
    .ok_or_else(invalid_branch_probability)
"""

SCAN = """{
    let mut outcome = 0;
    let mut last = None;
    while outcome < probabilities.len() {
        match advance(&probabilities[outcome]) {
            Some(true) => return Some(outcome),
            Some(false) => last = Some(outcome),
            None => {}
        }
        outcome += 1;
    }
    last
}"""

BEFORE = """{
    let positive = probability > 0.0;
    if positive && *threshold < probability {
        return Some(true);
    }
    *threshold -= probability;
    if positive { Some(false) } else { None }
}"""
AFTER = BEFORE.replace("    *threshold -= probability;\n", "").replace(
    "    if positive &&", "    *threshold -= probability;\n    if positive &&"
)


def lower(root: Path) -> str:
    """Recognize the actual callers, strict predicates, and subtraction order."""
    core = root / "crates/qulomb-core/src/simulator"
    metal = squash(extract((core / "metal/trajectory.rs").read_text(), "apply_channel"))
    if metal.count(squash(METAL)) != 1:
        raise ValueError("unsupported Metal trajectory prefix scan")

    cuda = squash(extract((core / "runtime/cuda/trajectory.rs").read_text(), "apply_channel"))
    if cuda.count("letselected=select_branch(probabilities,rng)?;") != 1:
        raise ValueError("unsupported CUDA trajectory selector caller")
    shared = squash(extract((core / "trajectory.rs").read_text(), "select_branch"))
    if shared.count(squash(SHARED_SELECTOR)) != 1:
        raise ValueError("unsupported trajectory shared selector")

    measurement = (core / "cpu/measurement.rs").read_text()
    scan = squash(extract(measurement, "scan_distribution"))
    if not scan.endswith(squash(SCAN)):
        raise ValueError("unsupported trajectory first-hit scan")
    advance = squash(extract(measurement, "advance_distribution"))
    if advance.endswith(squash(BEFORE)):
        compared = "residual"
    elif advance.endswith(squash(AFTER)):
        compared = "next"
    else:
        raise ValueError("unsupported trajectory residual update")

    # Only a first hit. None means fall through to the actual caller's fallback,
    # not a claim about success/error eligibility outside the certified range.
    return f"""import Std
namespace NativeTrajectorySelector
def metalFirst {{F : Type}} (add : F → F → F) (positive : F → Bool) (less : F → F → Bool)
    (threshold cumulative : F) : List F → Option Nat
  | [] => none
  | p :: ps =>
    let next := add cumulative p
    if positive p && less threshold next then some 0
    else (metalFirst add positive less threshold next ps).map Nat.succ

def cudaFirst {{F : Type}} (sub : F → F → F) (positive : F → Bool) (less : F → F → Bool) :
    F → List F → Option Nat
  | _, [] => none
  | residual, p :: ps =>
    let next := sub residual p
    if positive p && less {compared} p then some 0
    else (cudaFirst sub positive less next ps).map Nat.succ
end NativeTrajectorySelector
"""


if __name__ == "__main__":
    print(lower(Path(sys.argv[1])), end="")
