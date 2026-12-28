"""Project the post-normalization plane transfers from the three live callbacks."""

import re
from pathlib import Path

from lower_gpu_density import extract, squash

ROOT = Path(__file__).resolve().parents[2] / "crates/qulomb-core/src/simulator"


def project(root: Path = ROOT) -> str:
    """Interpret only the stores or swaps after successful normalization."""
    cpu, metal, cuda = (
        squash(extract((root / path).read_text(), "apply_channel"))
        for path in ("trajectory/cpu.rs", "metal/trajectory.rs", "runtime/cuda/trajectory.rs")
    )
    lines = [
        "namespace NativeCommit",
        "inductive Backend where | cpu32 | cpu64 | metal | cuda",
        "def live {A : Type} (b : Backend) (_old fresh : Prod A A) : Prod A A := match b with",
    ]
    _, tail = cpu.split("ifcollapse{self.normalize(norm)?;")
    transfer, rest = tail.split("}", 1)
    if rest != "Ok(norm)},)}":
        raise ValueError("unexpected CPU commit")
    selected = {"std::mem::swap(&mutself.state,&mutself.scratch);": "fresh", "": "_old"}[transfer]
    for bits in (32, 64):
        lines.append(f"  | .cpu{bits} => {selected}")
    swaps = metal.split("launch_normalize(client,scratch_re,scratch_im,len,inverse_norm)?;")
    if len(swaps) != 2 or not swaps[1].endswith("Ok(())}"):
        raise ValueError("unexpected Metal commit")
    env = dict(state_re="_old.1", state_im="_old.2", scratch_re="fresh.1", scratch_im="fresh.2")
    for statement in swaps[1].removesuffix("Ok(())}").split(";"):
        if statement:
            match = re.fullmatch(r"std::mem::swap\((\w+),(\w+)\)", statement)
            if not match:
                raise ValueError(statement)
            a, b = match.groups()
            env[a], env[b] = env[b], env[a]
    lines.append(f"  | .metal => ({env['state_re']}, {env['state_im']})")
    (_, tail) = cuda.split(
        "launch_normalize_trajectory_state(context,scratch,len,inverse_norm)})?;"
    )
    value = {"std::mem::swap(state,scratch);Ok(())}": "fresh", "Ok(())}": "_old"}[tail]
    return "\n".join([*lines, f"  | .cuda => {value}", "end NativeCommit"])


if __name__ == "__main__":
    print(project())
