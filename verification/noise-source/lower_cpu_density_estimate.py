"""Project the CPU estimator's prepared outer product and gate callback."""

import re
import sys
from pathlib import Path

from check_cpu_trace_source import check
from lower_gpu_density import extract, squash

NATIVE = "crates/qulomb-core/src/simulator/density/cube.rs"
SUBSTITUTE = '.map_err(|_| CoreError::BackendExecutionFailed("gate".to_owned()))'


def project(source: str, cells: str) -> str:
    """Match the two axis passes and the matching row-major outer product."""
    dispatch = squash(extract(source, "execute"))
    run = squash(extract(source, "run"))
    init = squash(extract(source, "initialize"))
    outer = extract(cells, "pure_state_density_kernel")
    conjugate = squash(extract(source, "conjugate"))
    if (
        "pure_state_density_kernel::launch_unchecked::<F>(client,count,dim,address,"
        "BufferArg::from_raw_parts(re,self.len),BufferArg::from_raw_parts(im,self.len),"
        "BufferArg::from_raw_parts(self.re.clone(),self.cells),BufferArg::from_raw_parts(self.im.clone(),self.cells),self.len,);"
        not in init
        or "letrow=index/len;letcolumn=index%len;letrow_re=state_re[row];"
        "letrow_im=state_im[row];letcolumn_re=state_re[column];letcolumn_im=state_im[column];"
        not in squash(outer)
        or "conjugate_density_imaginary_kernel::launch_unchecked::<F>(client,count,dim,address,"
        "BufferArg::from_raw_parts(self.im.clone(),self.cells),self.cells,);"
        not in conjugate
        or "im[index]=-im[index];"
        not in squash(extract(cells, "conjugate_density_imaginary_kernel"))
    ):
        raise ValueError("CPU density planes")
    for name, arg in zip(("row_re", "row_im", "column_re", "column_im"), "abcd", strict=True):
        outer = outer.replace(name, arg)
    ((real, imaginary),) = re.findall(r"rho_re\[index\] = (.*?);\s*rho_im\[index\] = (.*?);", outer)
    call = "gate(client,&mutstate.re,&mutstate.im,cells,operation,offset,)"
    if not (
        run.index("state.initialize::<F>(client,request.options.initial_state)?;")
        < run.index("try_schedule(")
        < run.index("|a|a.after_gate()")
        < run.index("foroffsetin[request.circuit.n_qubits(),0]{" + call)
        < run.index("state.result::<F>(client,request)")
    ):
        raise ValueError("CPU state handoff")
    ((ending, action),) = re.findall(re.escape(call) + r"(.*?)\?;(.*?)ifmatches!", run)
    error = {"": "_reason", squash(SUBSTITUTE): "_replacement"}[ending]
    store = {
        "state.conjugate::<F>(client)?;": "-",
        "ifoffset!=0{state.conjugate::<F>(client)?;}": "",
    }[action]
    definitions = [
        "import DensityFactory",
        "namespace ActualEstimate",
        "open DensityFactory",
        "def offset (len row column : Nat) := row * len + column",
    ]
    for width in (32, 64):
        p = f"f{width}"
        if (
            f"Precision::F{width}=>run::<{p}>(client,request,len,estimate,launch_{p}_with_offset,"
            not in dispatch
        ):
            raise ValueError("CPU precision dispatch")
        definitions.extend(
            [
                f"def outer{width} (a b c d : Rat) := ({real}, {imaginary})",
                f"def load{width} (z : Prod Rat Rat) := (z.1, -z.2)",
                f"def store{width} (z : Prod Rat Rat) := (z.1, {store}z.2)",
                f"def error{width} {{E : Type}} (_reason _replacement : E) : E := {error}",
            ]
        )
    for name in ("outer", "load", "store", "error"):
        implicit = " {E : Type}" if name == "error" else ""
        arg = " (E := E)" if implicit else ""
        definitions.append(
            f"def {name}{implicit} (p : Precision) := match p with\n"
            f"  | .f32 => {name}32{arg}\n  | .f64 => {name}64{arg}"
        )
    return "\n".join([*definitions, "end ActualEstimate", ""])


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    rust = (root / NATIVE).read_text()
    check(root)
    cells = (root / "crates/qulomb-core/src/kernels/density.rs").read_text()
    (out / "ActualEstimate.lean").write_text(project(rust, cells))
    for name, before, after in (
        (
            "adjoint",
            "state.conjugate::<F>(client)?;",
            "if offset != 0 { state.conjugate::<F>(client)?; }",
        ),
        (
            "failure",
            "offset,\n                    )?;",
            "offset,\n                    )" + SUBSTITUTE + "?;",
        ),
    ):
        changed = rust.replace(before, after, 1)
        if changed == rust:
            raise ValueError(name)
        (out / name).mkdir()
        (out / name / "density.rs").write_text(changed)
        (out / name / "ActualEstimate.lean").write_text(project(changed, cells))
