"""Project the two CubeCL overlap rows into the same exact model as CPU vdot."""

import re
import subprocess
import sys
from pathlib import Path

import handoff

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAIR = HERE.parent / "pair-index"
CORE = ROOT / "crates/qulomb-core/src"


def projection(kernel: str, host: str) -> str:
    """Read both fixed-form dot products, retaining all indices, operands and signs."""
    start = "pub(crate) fn inner_product<F: Float>("
    if kernel.count(start) != 1 or host.count(start) != 1:
        raise ValueError("expected one overlap kernel and one launcher")
    launch = host.split(start)[1].split("\n}")[0]
    if launch.count("inner_product::launch_unchecked::<F>(") != 1:
        raise ValueError("expected one overlap launch")
    call = launch.split("inner_product::launch_unchecked::<F>(")[1].split("\n        );")[0]
    if not call.strip().endswith("pitch,") or call.count("BufferArg::") != 5:
        raise ValueError("overlap launch shape changed")
    args = re.findall(r"BufferArg::from_raw_parts\((\w+\.\w+|\w+)\.clone\(\), len\)", call)
    if args != ["state.re_handle", "state.im_handle", "bra.re_handle", "bra.im_handle", "scratch"]:
        raise ValueError("overlap launch planes changed")
    if (
        "let pitch = len / 2;" not in launch
        or "work.reduce(backend, 2, [0, 1, 0, 0])?;" not in launch
    ):
        raise ValueError("overlap pitch or scratch rows changed")
    body = kernel.split(start)[1].split("\n}")[0]
    prefix = """kr: &[F], ki: &[F], br: &[F], bi: &[F], data: &mut [F], pitch: usize, ) {
        let i = ABSOLUTE_POS; if i >= pitch { terminate!(); } let j = i + pitch;"""
    actual = " ".join(body.split())
    if not actual.startswith(" ".join(prefix.split())):
        raise ValueError("overlap kernel inputs or lane pairing changed")
    fields = {"br": "1.1", "bi": "1.2", "kr": "2.1", "ki": "2.2"}

    def operand(match: re.Match[str]) -> str:
        return match[2] + "." + fields[match[1]]

    def term(expr: str) -> str:
        # Only arithmetic on these eight scalar reads has the same syntax in Lean.
        if not re.fullmatch(r"(?:[() +*-]|[bk][ri]\[[ij]\])+", expr):
            raise ValueError("unsupported overlap arithmetic")
        return re.sub(r"([bk][ri])\[([ij])\]", operand, expr)

    outputs = actual.removeprefix(" ".join(prefix.split())).strip()
    match = re.fullmatch(r"data\[i\] = (.+); data\[i \+ pitch\] = (.+);", outputs)
    if not match:
        raise ValueError("overlap output positions changed")
    return f"""
namespace Overlap
def gpuLane (i j : Prod C C) : C := ({term(match[1])}, {term(match[2])})
end Overlap
"""


def main() -> None:
    """Require the current contraction to hold and reject a lost conjugation."""
    if not subprocess.check_output(["lean", "--version"], text=True).startswith(
        "Lean (version 4.36.0,"
    ):
        raise SystemExit("expected Lean 4.36.0")
    handoff.check()
    kernel = (CORE / "kernels/pauli_expectation/folded.rs").read_text()
    host = (CORE / "simulator/runtime/folded.rs").read_text()
    cpu = subprocess.check_output(
        [
            sys.executable,
            "-B",
            PAIR / "extract_overlap.py",
            ROOT / "python/qulomb_quri/estimator.py",
        ],
        text=True,
    )

    folded = HERE.parent / "pauli-egress"
    reduction = subprocess.check_output(
        [sys.executable, "-B", folded / "extract.py", ROOT], text=True
    )

    def source_for(text: str) -> str:
        return "\n".join(
            [
                (PAIR / "ScalarAngle.lean").read_text(),
                reduction,
                (folded / "FoldedPauli.lean").read_text(),
                (folded / "FoldedSource.lean").read_text(),
                cpu,
                (HERE.parent / "overlap-handoff/Overlap.lean").read_text(),
                projection(text, host),
                (HERE / "OverlapFold.lean").read_text(),
                handoff.axis(),
                handoff.batch_order(),
                (HERE / "Roundoff.lean").read_text(),
            ]
        )

    command = ["lean", "-DwarningAsError=true", "--stdin", "OverlapFold.lean"]
    ok = subprocess.run(
        command, input=source_for(kernel), text=True, stdout=subprocess.PIPE, check=False
    )
    print(ok.stdout, end="")
    ok.check_returncode()
    if "sorryAx" in ok.stdout or any(
        not re.search(
            rf"^'{re.escape(name)}' (?:depends on axioms|does not depend on any axioms)",
            ok.stdout,
            re.M,
        )
        for name in (
            "Overlap.weighted_rows",
            "Overlap.folded_score",
            "Overlap.reduced_fold",
            "Overlap.gpu_error",
            "Overlap.fusion_witness",
            "Overlap.blas_error",
            "Overlap.batch_error",
            "Overlap.selection",
            "Overlap.replay",
            "Overlap.mixed_batch",
        )
    ):
        raise SystemExit("missing or incomplete overlap proof")
    source = source_for(kernel)
    for old, new, failure in (
        (
            "br[i] * ki[i] - bi[i]",
            "br[i] * ki[i] + bi[i]",
            "gpuLane a b = (realPart a + realPart b, imagPart a + imagPart b)",
        ),
        ("width - 1 - qubit", "width - 0 - qubit", "omega could not prove"),
        (
            "def Overlap.flushInitial := true",
            "def Overlap.flushInitial := false",
            "case cons.initial",
        ),
        ("r.budget x.value + x.radius", "r.budget x.value", "grind` failed"),
    ):
        if old in kernel:
            changed = source_for(kernel.replace(old, new, 1))
        else:
            changed = source.replace(old, new, 1)
        failed = subprocess.run(command, input=changed, text=True, capture_output=True)
        if not failed.returncode or failure not in failed.stdout:
            raise SystemExit(f"unexpected mutation result: {old}\n{failed.stdout[-1800:]}")


if __name__ == "__main__":
    main()
