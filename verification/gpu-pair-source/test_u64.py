"""Negative controls for the offline U64 pair receipts (requires Lean 4.36)."""

import argparse
import contextlib
import io
import re
import subprocess
import tempfile
from pathlib import Path

from msl import _decode as msl_decode
from ptx import emit_rows, require
from ptx_wide import decode as cuda_decode


def edit(text: str, pattern: str, repl: str) -> str:
    """Make a single deliberate mutation in the actual emitted text."""
    changed, n = re.subn(pattern, repl, text, count=1)
    require(n == 1 and changed != text, f"negative not applied: {pattern}")
    return changed


def main() -> None:
    """Exercise malformed and semantically incorrect emitted programs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    action = Path(__file__).with_name("Action.lean").read_text()
    for planes, lanes in [(1, 32), (8, 256)]:
        pre = args.receipts / f"pair-U64-p{planes}"
        for decoder, ext, changes, slot_change in (
            (
                msl_decode,
                ".msl",
                [
                    (r"( = info_\w+\.scalars_u32\[)1\]", r"\g<1>0]"),
                    (r"(uint64_t const \w+ = )" + str(lanes) + ";", r"\g<1>16;"),
                    (r"(bool const \w+ = \w+) >=", r"\g<1> >"),
                ],
                (r"( = info_\w+\.scalars_f32\[)2\]", r"\g<1>4]"),
            ),
            (
                cuda_decode,
                ".ptx",
                [
                    (r"(@)!(%p\d+ bra)", r"\1\2"),
                    (r"(and\.b64\s+%rd\d+, %rd\d+, )-4294967296", r"\g<1>-65536"),
                    (r"(shl\.b64\s+%rd\d+, %rd\d+, )2;", r"\g<1>1;"),
                    (r"(\.param \.align 8 \.b8 \w+_param_2\[)64\]", r"\g<1>56]"),
                ],
                (
                    r"(ld\.param\.v2\.b32\s+\{%r[0-9]+, %r[0-9]+\}, \[\w+_param_2\+)16\]",
                    r"\g<1>24]",
                ),
            ),
        ):
            text = pre.with_suffix(ext).read_text()
            decoder(text, lanes)
            for change in changes:
                try:
                    decoder(edit(text, *change), lanes)
                except (ValueError, KeyError, IndexError, AttributeError) as error:
                    print(f"{pre.name}{ext}: structure refused ({error})")
                else:
                    raise ValueError(f"undetected structure mutation: {change}")
            rows = decoder(edit(text, *slot_change), lanes)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                emit_rows(rows)
            with tempfile.TemporaryDirectory() as temp:
                witness = Path(temp) / "Bad.lean"
                witness.write_text("import Std\n\n" + out.getvalue() + action)
                result = subprocess.run(
                    ["lean", "-DwarningAsError=true", str(witness)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            require(
                result.returncode == 1 and "grind" in result.stdout,
                f"wrong failure or Lean accepted changed slot: {result.stdout}\n{result.stderr}",
            )
            print(f"{pre.name}{ext}: same-grammar coefficient rejected by Lean")


if __name__ == "__main__":
    main()
