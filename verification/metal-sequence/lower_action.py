# ruff: noqa: RUF001  # Lean product types.
"""Bind Metal target and coefficient arguments to the existing source projections."""

import re
import runpy
from pathlib import Path

from lower_gpu_density import dynamic_cube, extract, squash

V = Path(__file__).resolve().parents[1]
CORE = V.parent / "crates/qulomb-core/src"


def two_rows(source: str) -> str:
    """Retain every signed product in the four in-place writes."""
    body = squash(
        dynamic_cube(
            source.replace("#[allow(clippy::too_many_arguments)]", ""), "apply_two_qubit_kernel"
        )
    )
    snapshots = "".join(f"leta{i}_{p}={p}[i{i}];" for i in range(4) for p in ("re", "im"))
    indices = "leti0=base;leti1=base|mask0;leti2=base|mask1;leti3=base|mask0|mask1;"
    masks = (
        "letbase=ABSOLUTE_POS;lettarget0=restore_logical_index(target0_low,target0_high);"
        "lettarget1=restore_logical_index(target1_low,target1_high);"
        "letmask0=1<<target0;letmask1=1<<target1;"
        "if(base&mask0)!=0||(base&mask1)!=0{terminate!();}"
    )
    if masks + indices + snapshots + "re[i0]=" not in body:
        raise ValueError("changed two-target order or snapshot")
    writes = re.findall(r"(re|im)\[i([0-3])\]=([^;]+);", body)
    if [(p, int(i)) for p, i, _ in writes] != [(p, i) for i in range(4) for p in ("re", "im")]:
        raise ValueError("changed two-target destinations")
    components = {"re": 1, "im": 2}
    rows = []
    for _, _, expression in writes:
        terms = re.split(r"([+-])", expression)
        for k in range(0, len(terms), 2):
            term = re.fullmatch(r"m([0-3])([0-3])_(re|im)\*a([0-3])_(re|im)", terms[k])
            if term is None:
                raise ValueError("changed two-target product")
            row, col, field, lane, plane = term.groups()
            index = 4 * int(row) + int(col)
            terms[k] = f"(m {index}).{components[field]} * (x {lane}).{components[plane]}"
        rows.append(" ".join(terms))
    return "\n".join(
        f"  | {i if i < 3 else '_'} => ({rows[2 * i]}, {rows[2 * i + 1]})" for i in range(4)
    )


def check_uploads(host: str) -> None:
    """Match the scalar ABI and the actual plane arguments at launch."""
    slots = "r00,i00,r01,i01,r10,i10,r11,i11"
    gate = squash(extract((CORE / "gate.rs").read_text(), "kernel_entries"))
    if not gate.endswith(
        "let[r00,r01,r10,r11]=self.re;let[i00,i01,i10,i11]=self.im;[" + slots + "]}"
    ):
        raise ValueError("changed complex scalar order")

    def planes(*names: str) -> str:
        return "".join(f"BufferArg::from_raw_parts({n}_handle.clone(),len)," for n in names)

    direct = squash(extract(host, "launch_gate_with_offset"))
    axes = (
        "Pauli::X=>SingleQubitMatrix{re:[0.0,1.0,1.0,0.0],im:[0.0;4],},"
        "Pauli::Y=>SingleQubitMatrix{re:[0.0;4],im:[0.0,-1.0,1.0,0.0],},"
        "Pauli::Z=>SingleQubitMatrix{re:[1.0,0.0,0.0,-1.0],im:[0.0;4],},"
    )
    if axes not in direct or "for(&target,&pauli)intargets.iter().zip(paulis)" not in direct:
        raise ValueError("changed Pauli word order or signed entries")
    pair = planes("re", "im")
    single = squash(extract(host, "launch_single_qubit"))
    if (
        f"let[{slots}]=matrix.kernel_entries();" not in single
        or pair + "stride_lanes.low,stride_lanes.high,pair_count," + slots + "," not in single
    ):
        raise ValueError("changed scalar matrix or planes")
    controls = "".join(f"matrix.{p}[{k}]asf32," for k in range(4) for p in ("re", "im"))
    prefix = "controls_lanes.low,controls_lanes.high,target_lanes.low,target_lanes.high,len,"
    if pair + prefix + controls not in squash(extract(host, "launch_multi_controlled")):
        raise ValueError("changed controlled coefficient order")
    matrix = "".join(f"matrix.{p}[{k}]," for k in range(16) for p in ("re", "im"))
    targets = "".join(f"target{k}_lanes.{p}," for k in range(2) for p in ("low", "high"))
    if pair + targets + "len," + matrix not in squash(extract(host, "launch_two_qubit")):
        raise ValueError("changed Metal quartet coefficient order")
    unitary = squash(extract(host, "launch_unitary_with_offset"))
    dense = pair + (
        "BufferArg::from_raw_parts(scratch.re.clone(),len),"
        "BufferArg::from_raw_parts(scratch.im.clone(),len),"
        "BufferArg::from_raw_parts(matrix_re_handle,matrix_re.len()),"
        "BufferArg::from_raw_parts(matrix_im_handle,matrix_im.len()),"
        "BufferArg::from_raw_parts(masks_low_handle,arity),"
        "BufferArg::from_raw_parts(masks_high_handle,arity),len,arity,dim,"
    )
    if dense not in unitary or (
        "std::mem::swap(re_handle,&mutscratch.re);std::mem::swap(im_handle,&mutscratch.im);"
        not in unitary
    ):
        raise ValueError("changed unitary planes, matrix, masks or scratch handoff")
    fused = squash(extract(host, "launch_fused_single_qubit_chunk"))
    if "constMAX_FUSED_TARGETS_PER_DISPATCH:usize=4;" not in squash(host) or (
        "iftarget_matrices.len()<2||target_matrices.len()>MAX_FUSED_TARGETS_PER_DISPATCH{"
        not in fused
    ):
        raise ValueError("changed fused coefficient capacity or arity guard")
    bind = (
        "for(index,target_matrix)intarget_matrices.iter().enumerate(){"
        "target_lanes[index]=logical_usize_lanes(target_matrix.target);"
        "matrix_entries[index]=target_matrix.matrix.kernel_entries();}"
        "lettarget_count=target_matrices.len();letcombination_count=1usize<<target_count;"
    )
    lanes = "".join(f"target_lanes[{k}].{p}," for k in range(4) for p in ("low", "high"))
    data = "".join(f"matrix_entries[{k}][{j}]," for k in range(4) for j in range(8))
    args = (
        pair
        + planes("output_re", "output_im")
        + lanes
        + data
        + "len,target_count,combination_count,"
    )
    if bind not in fused or args not in fused:
        raise ValueError("changed fused input, destination, targets or coefficients")


def main() -> None:
    """Emit the common assembly, geometry and Metal matrix expressions."""
    assembly = runpy.run_path(str(V / "gate-roundoff/lower_fusion_assembly.py"))
    Path("NativeFusionAssembly.lean").write_text(
        assembly["project"]((V.parent / assembly["ASSEMBLY"]).read_text())
    )
    grid = runpy.run_path(str(V / "raw-gpu-geometry/check.py"))
    receipt, families, _ = grid["_host"]()
    if receipt != (V / "raw-gpu-geometry/host.sha256").read_text():
        raise ValueError("changed shared gate grid or launcher source")
    Path("NativeRawGrid.lean").write_text(grid["_model"](families))
    ctl = V / "gpu-controlled-source"
    src = (ctl / "Controlled.lean").read_text().split("theorem actual_guard", 1)[0]
    model = runpy.run_path(str(ctl / "lower.py"))
    kernel = (CORE / model["KERNEL"]).read_text()
    body = squash(dynamic_cube(kernel, "apply_multi_controlled_kernel"))
    writes = model["WRITES"].findall(body)
    if [dest for dest, _ in writes] != model["WRITE_ORDER"]:
        raise ValueError("changed controlled store order")
    shared = runpy.run_path(str(V / "cuda-schedule-source/lower_mixed.py"))
    scalar = shared["scalar_stores"]((CORE / "kernels/single_qubit.rs").read_text())
    if scalar != [
        (dst.replace("index", "i0").replace("flipped", "i1"), expr) for dst, expr in writes
    ]:
        raise ValueError("single and controlled rows differ")
    a, b, c, d = [model["lower_math"](expr) for _, expr in writes]
    host = (CORE / "simulator/metal/dispatch.rs").read_text()
    check_uploads(host)
    quartet = two_rows((CORE / "kernels/two_qubit.rs").read_text())
    Path("MetalControl.lean").write_text(
        src.replace("import NativeControlled", "")
        + "section\nvariable {F : Type} [Add F] [Sub F] [Mul F]\n"
        + "def stored (m : Fin 2 → Fin 2 → F × F) (a0 a1 : F × F) : (F × F) × (F × F) := "
        + f"(({a},{b}),({c},{d}))\n"
        + "def quartet (m x : Nat → F × F) : Nat → F × F\n"
        + quartet
        + "\nend\nend ControlledMatrix\n"
    )


if __name__ == "__main__":
    main()
