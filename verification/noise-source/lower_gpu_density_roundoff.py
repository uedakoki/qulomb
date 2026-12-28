"""Authenticate and lower accumulator steps of the emitted f32 Kraus kernel."""

import hashlib
import sys
from pathlib import Path

from lower_density_capture import lower
from lower_density_observable import _msl_identity
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent

# Fixed compiler products: left/input/right buffer loads and the two live
# accumulators, followed by the one inner step that writes those accumulators.
# Their surrounding load/branch/store bytes are checked before using the slice.
OPERANDS = {
    "metal32": ("v136 v141 v201 v207 v191 v196 *v271 *v272", 198, 214),
    "metal64": ("v136 v141 v201 v207 v191 v196 *v271 *v272", 198, 214),
    "cuda32": ("%r14 %r15 %r175 %r176 %r173 %r174 %r198 %r199", 265, 277),
    "cuda64": ("%r1 %r2 %r44 %r45 %r42 %r43 %r56 %r57", 287, 299),
}
FILES = {
    f"{backend}{width}": f"density-kraus-U{width}.{ext}"
    for width in (32, 64)
    for backend, ext in (("metal", "msl"), ("cuda", "ptx"))
}


def _digest(source: str, name: str) -> str:
    checked = _msl_identity(source) if name.startswith("metal") else source
    return hashlib.sha256(checked.encode("ascii")).hexdigest()


def _render(programs: dict[str, str]) -> str:
    lines = [
        """namespace CurrentKraus
structure Arithmetic (F : Type) where
  neg : F → F
  mul : F → F → F
  rn : F → F → F
  fma : F → F → F → F
  add : F → F → F"""
    ]
    for name, (registers, lo, hi) in OPERANDS.items():
        inputs = registers.split()
        values = dict(
            zip(inputs, ["l.1", "l.2", "s.1", "s.2", "k.1", "k.2", "a.1", "a.2"], strict=True)
        )
        lower(programs[name].splitlines(), list(range(lo, hi)), values, fp=True)
        re, im = (values[key] for key in inputs[-2:])
        lines.append(
            f"def {name} {{F : Type}} (f : Arithmetic F) (a l s k : Prod F F) : Prod F F :=\n"
            f"  ({re}, {im})"
        )
    return "\n".join([*lines, "end CurrentKraus", ""])


def _emit(directory: Path, out: Path) -> None:
    expected = dict(
        line.split()
        for line in (HERE / "gpu_density_roundoff_emitted.sha256").read_text().splitlines()
    )
    if expected.keys() != FILES.keys():
        raise ValueError("changed GPU Kraus compiler inventory")
    programs = {}
    for name, file in FILES.items():
        source = (directory / file).read_bytes().decode("ascii")
        if _digest(source, name) != expected[name]:
            raise ValueError(f"changed emitted Kraus program: {name}")
        programs[name] = source
    (out / "CurrentKraus.lean").write_text(_render(programs), encoding="utf-8")
    # This remains well-typed and genuinely changes a live last-stage operand.
    # Lower only an in-memory negative after authenticating the original bytes.
    for name in ("metal32", "metal64"):
        programs[name] = replace_once(programs[name], "v311 * v196;", "v312 * v196;")
    (out / "wrong-kraus" / "CurrentKraus.lean").write_text(_render(programs), encoding="utf-8")


if __name__ == "__main__":
    _emit(*(Path(arg) for arg in sys.argv[1:]))
