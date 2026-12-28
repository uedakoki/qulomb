"""Lower signed CubeCL products and their actual addition order into Lean."""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "crates/qulomb-core/src"
sys.path[:0] = [str(HERE.parent / part) for part in ("noise-source", "gpu-pair-source")]
from check_host import check_pair_launch  # noqa: E402
from lower_gpu_density import dynamic_cube, extract, squash  # noqa: E402


def shared(source: str) -> None:
    """Require the same precision and coefficient order for both shared GPU clients."""
    for snippet in (
        "implAmplitude for f32{const FUSE_ROTATIONS:bool=true;"
        "fn coefficient(value:f64)->Self{value as f32}}",
        "implAmplitude for f64{const FUSE_ROTATIONS:bool=false;"
        "fn coefficient(value:f64)->Self{value}}",
    ):
        if squash(snippet) not in squash(source):
            raise ValueError("amplitude cast")
    body = squash(extract(source, "launch_single")).partition("{")[2]
    if body != squash("""
        let stride = logical_qubit_mask(target)?;
        let pair_count = len / 2;
        let (count, dim, address) = grid(client, pair_count)?;
        let r = matrix.re.map(F::coefficient);
        let i = matrix.im.map(F::coefficient);
        unsafe {
            apply_single_qubit_kernel::launch_unchecked::<F>(
                client, count, dim, address,
                BufferArg::from_raw_parts(re.clone(), len),
                BufferArg::from_raw_parts(im.clone(), len),
                stride as u32, (stride >> 32) as u32, pair_count,
                r[0], i[0], r[1], i[1], r[2], i[2], r[3], i[3],
            );
        }
        Ok(())
    }"""):
        raise ValueError("shared pair launch")


def packed(source: str) -> None:
    """Require CUDA's eight host slots in interleaved row-major order."""
    if squash(extract(source, "kernel_entries")).partition("{")[2] != squash("""
        let [r00, r01, r10, r11] = self.re;
        let [i00, i01, i10, i11] = self.im;
        [r00, i00, r01, i01, r10, i10, r11, i11]
    }"""):
        raise ValueError("CUDA host packing")


def project(source: str) -> str:
    """Emit the complete four stores, preserving coefficient and input indices."""
    body = squash(dynamic_cube(source, "apply_single_qubit_kernel")).partition("{")[2]
    prefix = squash("""
        if ABSOLUTE_POS >= pair_count { terminate!(); }
        let stride = restore_logical_index(stride_low, stride_high);
        let pair = ABSOLUTE_POS;
        let block = pair / stride;
        let offset = pair % stride;
        let i0 = block * (stride * 2) + offset;
        let i1 = i0 + stride;
        let a0_re = re[i0]; let a0_im = im[i0];
        let a1_re = re[i1]; let a1_im = im[i1];
    """)
    if not body.startswith(prefix):
        raise ValueError("pair loads")
    rows = ["def sourceRow (p : Pair) : Expr := match p.high, p.imag with"]
    product = re.compile(r"([+-]?)fma\(m([01])([01])_(re|im),a([01])_(re|im),F::new\(-0\.0f32\)\)")
    stores = body[len(prefix) : -1].removesuffix(";").split(";")
    for output, store in zip(("re[i0]", "im[i0]", "re[i1]", "im[i1]"), stores, strict=True):
        dest, expression = store.split("=")
        if dest != output:
            raise ValueError("pair stores")
        row = ""
        while expression:
            term = product.match(expression)
            if not term or bool(term[1]) != bool(row):
                raise ValueError("product syntax")
            coefficient = 4 * int(term[2]) + 2 * int(term[3]) + (term[4] == "im")
            index = 2 * int(term[5]) + (term[6] == "im")
            atom = f"(.scale (p.coeff {coefficient}) (.read (p.index {index})))"
            if term[1] == "-":
                atom = f"(.neg {atom})"
            row = f"(.add {row} {atom})" if row else atom
            expression = expression[term.end() :]
        hi = "true" if "1" in dest else "false"
        im = "true" if dest.startswith("im") else "false"
        rows.append(f"  | {hi}, {im} => {row}")
    return "\n".join(rows)


def prove(rows: str, negative: bool = False) -> None:
    """Use the existing signed-interval lemmas without the unrelated native mass inputs."""
    interval = (
        (HERE.parent / "noise-source/BranchRoundoff.lean")
        .read_text()
        .split("theorem score_error")[0]
    )
    body = (HERE / "Circuit.lean").read_text().replace("-- SOURCE_ROWS", rows)
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin"],
        input=interval + "\nend BranchRoundoff\n" + body,
        text=True,
        capture_output=True,
    )
    if negative:
        if not result.returncode or not re.search(
            r"'CircuitError.row_action'.*sorryAx", result.stdout
        ):
            raise ValueError("wrong coefficient survived")
    else:
        print(result.stdout, result.stderr)
        result.check_returncode()
        if "sorryAx" in result.stdout or "CircuitError.stored_circuit" not in result.stdout:
            raise ValueError("missing circuit proof")


def main() -> None:
    """Reject reordered inputs, writes, casts and signed products."""
    check_pair_launch(SRC)
    launch = (SRC / "simulator/cpu/kernels.rs").read_text()
    kernel = (SRC / "kernels/single_qubit.rs").read_text()
    gate = (SRC / "gate.rs").read_text()
    packed(gate)
    shared(launch)
    prove(project(kernel))
    for fn, source, before, after in (
        (packed, gate, "r00, i00, r01", "i00, r00, r01"),
        (shared, launch, "i[1],", "i[0],"),
        (shared, launch, "value as f32", "value as f64"),
        (project, kernel, "im[i1] =", "re[i1] ="),
        (project, kernel, "let a0_im = im[i0]", "let a0_im = im[i1]"),
    ):
        try:
            fn(source.replace(before, after, 1))
        except ValueError:
            continue
        raise ValueError(f"mutation survived: {before}")
    prove(project(kernel.replace("- fma(m00_im", "+ fma(m00_im", 1)), True)


if __name__ == "__main__":
    main()
