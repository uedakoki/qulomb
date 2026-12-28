"""Match the remaining CPU stores against the previously checked scalar expressions."""

import re
import sys
from pathlib import Path

from check_cpu_columns import ordered
from lower_cpu_writes import functions
from lower_scalar_cpu import _compact, _pair


def check(src: str, fs: dict[str, str], width: int) -> None:
    """Check Pauli zip order, control owner, coefficient casts and four destinations."""
    matrix = "SingleQubitMatrix" if width == 32 else "SingleQubitMatrixF64"
    pauli = _compact(src, f"apply_pauli_f{width}")
    expected = (
        f"fnapply_pauli_f{width}(re:&mut[f{width}],im:&mut[f{width}],"
        "targets:&[usize],paulis:&[Pauli]){for(&target,&pauli)intargets.iter().zip(paulis){"
        "letmatrix=matchpauli{"
        "Pauli::X=>M{re:[0.0,1.0,1.0,0.0],im:[0.0;4],},"
        "Pauli::Y=>M{re:[0.0;4],im:[0.0,-1.0,1.0,0.0],},"
        "Pauli::Z=>M{re:[1.0,0.0,0.0,-1.0],im:[0.0;4],},};"
        f"apply_single_qubit_f{width}(re,im,target,matrix);}}}}"
    ).replace("=>M{", f"=>{matrix}{{")
    if pauli != expected:
        raise ValueError("changed Pauli axis, order or matrix")
    ordered(
        fs[f"apply_pauli_f{width}"],
        "_24 = &two-phase-mut (*re)",
        "_25 = &two-phase-mut (*im)",
        "_26 = copy target",
        "_27 = copy matrix",
        f"_23 = apply_single_qubit_f{width}<",
        "(move _24, move _25, move _26, move _27)",
    )
    body = _compact(src, f"apply_multi_controlled_f{width}")
    prefix = (
        f"fnapply_multi_controlled_f{width}(re:&mut[f{width}],im:&mut[f{width}],"
        "controls:&[usize],target:usize,matrix:SingleQubitMatrixF64,){"
        "lettarget_mask=validated_qubit_mask(target);forindexin0..re.len(){"
        "if((index>>target)&1)!=0||!controls.iter().all(|control|(index>>control)&1==1)"
        "{continue;}letflipped=index|target_mask;leta0_re=re[index];leta0_im=im[index];"
        "leta1_re=re[flipped];leta1_im=im[flipped];letm=matrix;"
    )
    pair = _compact(src, f"apply_single_qubit_f{width}")
    for lane, index in (("low", "index"), ("high", "flipped")):
        for plane in ("re", "im"):
            expr = pair.split(f"let{lane}_{plane}=", 1)[1].split(";", 1)[0].replace("matrix.", "m.")
            if width == 32:
                expr = expr.replace("]", "]asf32")
            prefix += f"{plane}[{index}]={expr};"
    if body != prefix + "}}":
        raise ValueError("changed controlled pair ownership or store")
    controlled = fs[f"apply_multi_controlled_f{width}"]
    destinations = re.findall(
        r"(_\d+) = copy (index|flipped)\n(_\d+) = &mut \(\*(re|im)\) [^\n]+\n"
        r"(_\d+) = [^\n]+::index_mut<[^>]+>\(copy \1, move \3\)\n\(\*\5\) =",
        controlled,
    )
    if [(i, plane) for _, i, _, plane, _ in destinations] != [
        ("index", "re"),
        ("index", "im"),
        ("flipped", "re"),
        ("flipped", "im"),
    ]:
        raise ValueError(destinations)


if __name__ == "__main__":
    kernels = (Path(sys.argv[1]) / "crates/qulomb-core/src/simulator/cpu/kernels.rs").read_text()
    _pair(kernels)
    state = (Path(sys.argv[1]) / "crates/qulomb-core/src/statevector.rs").read_text()
    if _compact(state, "state_len") != (
        "pubfnstate_len(n_qubits:usize)->Result<usize,CoreError>{1usize."
        "checked_shl(u32::try_from(n_qubits).unwrap_or(u32::MAX))"
        ".ok_or(CoreError::QubitCountTooLarge(n_qubits))}"
    ) or _compact(state, "try_reserve_vec") != (
        "fntry_reserve_vec<T>(len:usize)->Result<Vec<T>,CoreError>{"
        "letbytes=len.checked_mul(std::mem::size_of::<T>()).ok_or("
        'CoreError::ResourceSizeOverflow{operation:"allocationlength*elementsize",})?;'
        "letmutvalues=Vec::new();values.try_reserve_exact(len).map_err(|error|"
        "CoreError::ResourceAllocationFailed{requested_bytes:bytes,"
        "message:error.to_string(),})?;Ok(values)}"
    ):
        raise ValueError("changed dimension or typed scratch failure")
    if _compact(kernels, "z_parity_sign") != (
        "pub(super)fnz_parity_sign(index:usize,z_qubits:&[usize])->f64{"
        "letmutparity=0usize;forqubitinz_qubits{parity^=(index>>qubit)&1;}"
        "ifparity==0{1.0}else{-1.0}}"
    ) or _compact(kernels, "diagonal_unitary_local_index") != (
        "fndiagonal_unitary_local_index(unitary:&crate::gate::ValidatedUnitary,index:usize)"
        "->usize{unitary.targets().iter().enumerate().fold(0usize,|local,(bit,target)|"
        "{local|(((index>>target)&1)<<bit)})}"
    ):
        raise ValueError("changed diagonal parity or target order")
    calls = functions(Path(sys.argv[2]).read_text())
    for w in (32, 64):
        check(kernels, calls, w)
        converted = (
            "re[diagonal]asf32,im[diagonal]asf32"
            if w == 32
            else ("f64::from(re[diagonal]),f64::from(im[diagonal])")
        )
        ordered(
            _compact(kernels, f"diagonal_unitary_factor_f{w}"),
            "letlocal=diagonal_unitary_local_index(unitary,index);"
            "letdim=1usize<<unitary.targets().len();letdiagonal=local*dim+local;",
            f"match(unitary.f{w}_parts(),unitary.f{96 - w}_parts())",
            "(Some((re,im)),_)=>(re[diagonal],im[diagonal]),",
            f"(_,Some((re,im)))=>({converted}),",
        )
    changed = kernels.replace("im[flipped] = m.re[2] as f32", "im[index] = m.re[2] as f32")
    try:
        check(changed, calls, 32)
    except ValueError as err:
        if "changed controlled pair" not in str(err):
            raise
    else:
        raise ValueError("accepted an overwritten low imaginary lane")
