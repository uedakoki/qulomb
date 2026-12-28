"""Check CPU dense-gate operands separately for the shared and captured paths."""

import hashlib
import re
import sys
from pathlib import Path

from lower_gpu_density import extract, squash

CPU = {
    "unitary_basis_index": "22d714cd6eb394916f6f10424b252c39ade129f069f30df2ef85eb485f140404",
    "apply_unitary_f32": "16b78350dacd36aae3bd91b5c3bbc526614355a1caa39ae5b9aa30ace69dcbeb",
    "apply_unitary_f64": "93e974bbd173a1cebb7acf4830e6a4c2bd718f44188ba081101d04eff5ce85df",
}


def _shared_host(root: Path) -> None:
    """Bind both CPU precisions to the shared kernel and its immutable inputs."""
    core = Path("crates/qulomb-core/src")
    cpu = core / "simulator/cpu/kernels.rs"
    for manifest, paths in (
        ("heterogeneous-plan-source/host.sha256", (core / "simulator/cpu.rs", cpu)),
        (
            "raw-gpu-geometry/admission.sha256",
            (core / "kernels/mod.rs", core / "kernels/unitary.rs"),
        ),
    ):
        rows = (root / "verification" / manifest).read_text().splitlines()
        for path in paths:
            (expected,) = [line.split()[0] for line in rows if line.split()[1:] == [str(path)]]
            if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"changed shared unitary source: {path}")
    source = (root / cpu).read_text()
    for width in (32, 64):
        run = squash(extract(source, f"run_f{width}"))
        if f"run::<f{width}>(circuit,re,im,lowered_operations)" not in run:
            raise ValueError("changed CPU unitary precision")
    route = squash(extract(source, "launch"))
    if "returnlaunch_unitary::<F>(client,re,im,len,unitary,target_offset)" not in route:
        raise ValueError("changed CPU unitary caller")
    body = squash(extract(source, "launch_unitary"))
    args = (
        ("re.clone()", "len"),
        ("im.clone()", "len"),
        ("out_re.clone()", "len"),
        ("out_im.clone()", "len"),
        ("coefficients_re", "elements"),
        ("coefficients_im", "elements"),
        ("mask_low", "arity"),
        ("mask_high", "arity"),
    )
    buffers = "".join(f"BufferArg::from_raw_parts({plane},{size})," for plane, size in args)
    for part in (
        "lettargets=unitary.targets();letarity=targets.len();letdim=state_len(arity)?;",
        "for&targetintargets{letbit=logical_qubit_mask(offset(target,target_offset,len)?)?;"
        "lows.push(bitasu32);highs.push((bit>>32)asu32);}",
        "letvalues=ifimaginary{imag}else{real};"
        "converted.extend(values.iter().copied().map(F::coefficient));",
        "letvalues=ifimaginary{imag}else{real};"
        "converted.extend(values.iter().map(|&x|F::coefficient(f64::from(x))));",
        "letcoefficients_re=upload(false)?;letcoefficients_im=upload(true)?;"
        "letmask_low=host::upload(client,&lows)?;letmask_high=host::upload(client,&highs)?;",
        "letout_re=host::empty(client,bytes)?;letout_im=host::empty(client,bytes)?;",
        "apply_unitary_kernel::launch_unchecked::<F>(client,count,block,address,"
        + buffers
        + "len,arity,dim,);}*re=out_re;*im=out_im;Ok(())}",
    ):
        _, found, body = body.partition(part)
        if not found:
            raise ValueError(f"changed CPU dense-gate operand or order: {part}")


def _main() -> None:
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["--shared-host"]:
        _shared_host(root)
        return
    if sys.argv[2:]:
        raise ValueError("expected a repository root and optional --shared-host")
    s = (root / "crates/qulomb-core/src/simulator/cpu/kernels.rs").read_text()
    for func, expected in CPU.items():
        actual = extract(s, func)
        digest = hashlib.sha256(actual.encode()).hexdigest()
        if digest != expected:
            raise ValueError(f"unreviewed CPU {func}: {digest}")
        if func.startswith("apply"):
            normalized = squash(actual)
            gather = normalized.index(
                "forcolumnin0..dimension{letindex=unitary_basis_index(base,column,targets);"
            )
            stores = normalized.index("forrowin0..dimension")
            if (
                gather >= stores
                or "input_re.push(re[index]);input_im.push(im[index]);"
                not in normalized[gather:stores]
            ):
                raise ValueError("reads do not precede writes inside the block")
            if (
                "forbasein0..re.len(){iftargets.iter().any(|&target|(base>>target)&1!=0){continue;}"
                not in normalized[:gather]
                or "letindex=unitary_basis_index(base,row,targets);"
                "re[index]=output_re;im[index]=output_im;"
                not in normalized[stores:]
            ):
                raise ValueError("changed generic block guard or row destination")
            if not re.search(
                r"output_re\+=coefficient_re\*input_re\[column\]-coefficient_im\*input_im\[column\];",
                normalized,
            ):
                raise ValueError("wrong complex real update")
            if not re.search(
                r"output_im\+=coefficient_re\*input_im\[column\]\+coefficient_im\*input_re\[column\];",
                normalized,
            ):
                raise ValueError("wrong complex imaginary update")
        print(f"CPU {func} {digest}: PASS")


if __name__ == "__main__":
    _main()
