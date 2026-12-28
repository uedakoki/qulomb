"""Project the CPU density finish, after the checked common schedule."""

import re
import sys
from pathlib import Path

from lower_gpu_density import extract, squash

CPU = "crates/qulomb-core/src/simulator/density/cube.rs"
SCHEDULE = """try_schedule(
    request.circuit.gates(),
    request.channel_applications,
    |a| a.after_gate(),
"""


def lower(source: str, *, test_stale: bool = False) -> str:
    """The regular density/source custody separately authenticates these Rust bodies."""
    out = ["import Std", "namespace NativeCpuHistoryRoute"]
    for bits in (32, 64):
        body = extract(source, "run")
        if test_stale:
            # Model the real alternate owner selection using the existing spare.
            # Before dropping the spare, Rust may take it or keep the current owner.
            old = "    drop(spare);"
            if body.count(old) != 1:
                raise ValueError("changed stale-owner control location")
            body = body.replace(old, "    let state = spare.take().unwrap_or(state);\n" + old)
        packed = squash(body)
        if packed.count(squash(SCHEDULE)) != 1:
            raise ValueError("changed CPU density schedule input")
        applied = "state.apply_channel(client,application.channel(),destination,cast)?;"
        if packed.count(applied + "std::mem::swap(&mutstate,destination);Ok(())") != 1:
            raise ValueError("changed CPU density channel occurrence or commit")
        finish = re.search(
            r"\},\)\?;(letstate=spare\.take\(\)\.unwrap_or\(state\);)?"
            r"drop\(spare\);state\.result::<F>\(client,request\)\}$",
            packed,
        )
        if finish is None:
            raise ValueError("changed CPU density finish source")
        out.append(
            f"def finish{bits} {{S : Type}} (live : S) (_spare : Option S) : S := "
            + ("_spare.getD live" if finish[1] else "live")
        )
    return "\n".join([*out, "end NativeCpuHistoryRoute", ""])


if __name__ == "__main__":
    root, output = map(Path, sys.argv[1:])
    src = (root / CPU).read_text()
    (output / "NativeCpuHistoryRoute.lean").write_text(lower(src))
    (output / "WrongCpuHistoryRoute.lean").write_text(lower(src, test_stale=True))
