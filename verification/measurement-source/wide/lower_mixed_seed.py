"""Project the live wide launch before checking the existing route fingerprints."""

import re
import sys

from lower_gpu_density import extract
from lower_seeded_trace import CORE, HERE, ROOT, WIDE, narrow_coordinates, source_bindings


def host() -> tuple[int, int, str]:
    """Read the shared per-batch counter and the wide shot base."""
    source = (ROOT / CORE / "simulator/runtime/shots.rs").read_text()
    body = extract(source, "execute_batch")
    (start,) = re.findall(r"let mut measurement_ordinal = (\d+)usize;", body)
    (step,) = re.findall(r"measurement_ordinal \+= (\d+);", body)
    (base,) = re.findall(r"seed,\s*shot_offset(?:: (0|shot_offset))?,\s*ordinal,", body)
    if "let shot_offset = u32::try_from(start)" not in extract(source, "run"):
        raise ValueError("unbound batch offset")
    if "u32::try_from(measurement_ordinal)" not in body:
        raise ValueError("unbound measurement ordinal")
    return int(start), int(step), "0" if base == "0" else "shot"


def project() -> str:
    """Keep offset and ordinal as distinct, interchangeable u32 operands."""
    launch = extract((ROOT / CORE / "simulator/wide_measurement.rs").read_text(), "enqueue")
    kernel = (ROOT / WIDE).read_text()
    ((offset, ordinal),) = re.findall(
        r"device::select_write_kernel::launch_unchecked\([\s\S]*?tree\.depth,\s*"
        r"seed_low,\s*seed_high,\s*self\.(shot_offset|ordinal),\s*"
        r"self\.(shot_offset|ordinal),\s*\);",
        launch,
    )
    (shift,) = re.findall(
        r"let \[seed_low, seed_high\] = \[self\.seed as u32, \(self\.seed >> (\d+)\) as u32\];",
        launch,
    )
    (salt,) = re.findall(
        r"let high = measurement_hash\(seed_low, seed_high, shot, ordinal\);\s*"
        r"let low = measurement_mix\(seed_high \^ ordinal \^ high \^ (0x[\da-f_]+)u32\);\s*"
        r"\(u64::cast_from\(high\) << 32u64\) \| u64::cast_from\(low\)",
        extract(kernel, "draw_grid"),
    )
    if (
        "let raw = draw_grid(seed_low, seed_high, shot_offset + shot as u32, ordinal);"
        not in extract(kernel, "select_write_kernel")
    ):
        raise ValueError("unreviewed wide lane or ordinal")
    start, step, base = host()
    field = {"shot_offset": "p.1", "ordinal": "p.2"}
    return f"""import ActualMidMeasurement
namespace MixedSeed
{narrow_coordinates()}
abbrev Word := BitVec 32
def metalCounter : Prod Nat Nat := ({start}, {step})
def cudaCounter : Prod Nat Nat := ({start}, {step})
def metalBase ({"_shot" if base == "0" else "shot"} : Word) : Word := {base}
def cudaBase ({"_shot" if base == "0" else "shot"} : Word) : Word := {base}
def uniforms (p : Prod Word Word) := ({field[offset]}, {field[ordinal]})
def splitSeed (seed : BitVec 64) := (seed.extractLsb' 0 32, seed.extractLsb' {shift} 32)
def raw (seed : BitVec 64) (offset lane ordinal : Word) : BitVec 64 :=
  let (lo, hi) := splitSeed seed
  let (base, index) := uniforms (offset, ordinal)
  let high := MidMeasurement.sourceStream lo hi (base + lane) index
  high ++ MidMeasurement.sourceMix (hi ^^^ index ^^^ high ^^^ {int(salt, 16)})
end MixedSeed"""


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        if source_bindings() != (HERE / "seeded-trace-source.sha256").read_text():
            raise ValueError("explicit seed, QURI admission or native route changed")
    else:
        print(project())
