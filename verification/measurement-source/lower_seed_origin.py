"""Project the pinned host seed leaves, including the clock failure branches."""

import re
import sys

from lower_gpu_density import extract
from lower_seeded_trace import CORE, CPU, ROOT


def _folded(path: str, name: str, counter: str) -> None:
    source = (ROOT / path).read_text()
    body = extract(source, name)
    (rotate,) = re.findall(r"nonce\.rotate_left\((\d+)\)", body)
    (step,) = re.findall(rf"{counter}\.fetch_add\(([\dx_a-f]+), Ordering::Relaxed\)", body)
    if not all(
        part in body
        for part in (
            "if let Some(seed) = seed {\n        return Ok(seed);",
            'CoreError::BackendExecutionFailed("system clock is before the UNIX epoch"',
            "nanos as u64 ^ (nanos >> u64::BITS) as u64",
            f"Ok(folded_time ^ nonce.rotate_left({rotate}) ^ u64::from(std::process::id()))",
        )
    ):
        raise ValueError(name)
    print(f"""
def {name} (seed : Option U64) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64) :
    Prod (Except ClockError U64) U64 :=
  match seed, clock with
  | some s, _ => (.ok s, nonce)
  | none, none => (.error .beforeEpoch, nonce)
  | none, some ns =>
    let folded := ns.extractLsb' 0 64 ^^^ ns.extractLsb' 64 64
    (.ok (folded ^^^ nonce.rotateLeft {rotate} ^^^ pid.zeroExtend 64), nonce + {int(step, 0)})
""")


print("""namespace SeedOrigin
abbrev U64 := BitVec 64
inductive ClockError | beforeEpoch""")
_folded(CPU, "initialize_rng", "RNG_NONCE")
if sys.argv[1:] == ["--cpu-only"]:
    print("end SeedOrigin")
    sys.exit(0)
_folded(CORE + "simulator/runtime/cuda/execution.rs", "cuda_shot_seed", "CUDA_SHOT_RNG_NONCE")
metal = extract((ROOT / CORE / "simulator/metal/sampling.rs").read_text(), "run_shots_with_metrics")
(block,) = re.findall(r"let actual_seed = seed.unwrap_or_else\(\|\| \{(.*?)\}\);", metal, re.S)
(default,) = re.findall(r"\.map_or\((\d+), \|duration\| duration.as_nanos\(\) as u64\)", block)
(shift,) = re.findall(r"u64::from\(std::process::id\(\)\) << (\d+)", block)
(step,) = re.findall(r"SHOT_RNG_NONCE.fetch_add\((\d+), Ordering::Relaxed\)", block)
print(f"""
def metal (seed : Option U64) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64) :
    Prod (Except ClockError U64) U64 :=
  match seed with
  | some s => (.ok s, nonce)
  | none =>
    let time := (clock.map (fun ns => ns.extractLsb' 0 64)).getD {default}
    (.ok (time ^^^ (pid.zeroExtend 64 <<< {shift}) ^^^ nonce), nonce + {step})
end SeedOrigin""")
