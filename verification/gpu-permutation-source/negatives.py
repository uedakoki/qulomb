"""Mutate isolated generated inputs after provenance has been checked."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import msl
import ptx
from effects import GATES, require


def replace_once(text: str, pattern: str, replacement: str) -> str:
    """Require that the intended original instruction actually exists."""
    changed, n = re.subn(pattern, replacement, text, count=1)
    require(n == 1 and changed != text, f"mutation didn't change source: {pattern}")
    return changed


def main() -> None:
    """Exercise wrong guard, repeated ABI role and a valid but incorrect store."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("positive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    for f in (
        "Permutation.olean",
        "PairIndex.olean",
        "PairGeometry.olean",
        "U64Geometry.olean",
        "Receipt.lean",
    ):
        shutil.copyfile(args.positive / f, args.out / f)
    for gate in GATES:
        for planes in (1, 8):
            for suffix, decoder in (("msl", msl.decode), ("ptx", ptx.decode)):
                stem = f"{gate}-p{planes}"
                text = (args.receipts / f"{stem}.{suffix}").read_text()
                positive = decoder(text, gate, planes * 32)
                if suffix == "msl":
                    altered_guard = replace_once(text, r"(bool const \w+ = \w+) >=", r"\1 ==")
                    repeated = replace_once(text, r"(\.scalars_u32\[)2\]", r"\g<1>0]")
                    repeated = replace_once(repeated, r"(\.scalars_u32\[)3\]", r"\g<1>1]")
                    stores = list(re.finditer(r"^\*(\w+) = (\w+);", text, re.M))
                    bad_store = replace_once(
                        text,
                        rf"(?m)^\*{stores[-1][1]} = \w+;",
                        f"*{stores[-1][1]} = {stores[-2][2]};",
                    )
                else:
                    altered_guard = replace_once(text, r"setp\.ge\.u32", "setp.ne.b32")
                    repeated = replace_once(text, r"(_param_2\+)16\]", r"\g<1>8]")
                    stores = list(re.finditer(r"st\.global\.b32\s+(\[%rd\d+\]), (%r\d+);", text))
                    bad_store = replace_once(
                        text,
                        rf"st\.global\.b32\s+{re.escape(stores[-1][1])}, %r\d+;",
                        f"st.global.b32 {stores[-1][1]}, {stores[-2][2]};",
                    )
                for mutant in (altered_guard, repeated):
                    try:
                        decoder(mutant, gate, planes * 32)
                    except (ValueError, KeyError, AttributeError, IndexError) as error:
                        print(f"{stem}.{suffix}: structural negative refused: {error}")
                    else:
                        raise ValueError(
                            f"{stem}.{suffix}: invalid predicate reached effect decoding"
                        )
                negative = decoder(bad_store, gate, planes * 32)
                require(positive != negative, "changed register was not translated")
                (args.out / "Captured.lean").write_text(
                    "import Permutation\nnamespace BasisPermutation\n"
                    "def captured : List Effect := ["
                    + ", ".join(negative)
                    + "]\nend BasisPermutation\n"
                )
                command = ["lean", "-DwarningAsError=true"]
                env = {"LEAN_PATH": str(args.out.resolve())}
                # Keep the selected pinned Lean executable, even with a minimal environment.
                command[0] = shutil.which("lean") or "lean"
                subprocess.run(
                    [*command, "-o", "Captured.olean", "Captured.lean"],
                    cwd=args.out,
                    env=env,
                    check=True,
                )
                check = subprocess.run(
                    [*command, "Receipt.lean"],
                    cwd=args.out,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                require(
                    check.returncode == 1 and "rfl" in check.stdout,
                    f"unexpected Lean result: {check.stdout}\n{check.stderr}",
                )
                (args.out / f"{stem}-{suffix}.log").write_text(check.stdout)
                print(f"{stem}.{suffix}: valid wrong stored component rejected by Lean")


if __name__ == "__main__":
    main()
