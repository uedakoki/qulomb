"""Check the shared scalar kernel or emit the historical Charon projection."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "noise-source"))
from lower_gpu_density import extract  # noqa: E402

KERNELS = "crates/qulomb-core/src/simulator/cpu/kernels.rs"
GATE = "crates/qulomb-core/src/gate.rs"


def _compact(src: str, fn: str) -> str:
    return re.sub(r"\s+", "", extract(src, fn))


def _formula(name: str, expression: str, atoms: dict[str, str], args: str) -> str:
    atom = "(" + "|".join(map(re.escape, atoms)) + ")"
    a, b, op, c, d = re.fullmatch(rf"{atom}\*{atom}([+-]){atom}\*{atom}", expression).groups()
    return (
        f"def {name} (r : Rounding) {args} : Option Rat := do\n"
        f"  let a ← r ({atoms[a]} * {atoms[b]})\n"
        f"  let b ← r ({atoms[c]} * {atoms[d]})\n"
        f"  r (a {op} b)"
    )


def _dispatch(src: str, bits: int) -> None:
    """Check Qulomb's early returns, ordered arguments and typed refusal."""
    code = _compact(src, f"apply_gate_f{bits}")
    suffix = "_f64" if bits == 64 else ""
    prefix = (
        f"fnapply_gate_f{bits}(re:&mut[f{bits}],im:&mut[f{bits}],gate:&Gate)->Result<(),CoreError>{{"
        f"ifletSome((target,matrix))=gate.single_qubit_matrix{suffix}()"
        f"{{apply_single_qubit_f{bits}(re,im,target,matrix);returnOk(());}}"
        f"ifletSome((targets,matrix))=gate.two_qubit_matrix{suffix}()"
        f"{{apply_two_qubit_matrix_f{bits}(re,im,targets,matrix);returnOk(());}}matchgate{{"
    )
    arms = {
        "Cnot": ("cnot", "*control,*target"),
        "Cz": ("cz", "*control,*target"),
        "Swap": ("swap", "*target1,*target2"),
        "Toffoli": ("toffoli", "*control1,*control2,*target"),
        "GlobalPhase": ("global_phase", "*phi"),
        "Pauli": ("pauli", "targets,paulis"),
        "PauliRotation": ("pauli_rotation", "targets,paulis,*angle"),
        "MultiControlled": ("multi_controlled", "controls,*target,*matrix"),
    }
    for name, (kernel, args) in arms.items():
        fields = args.replace("*", "") + ("," if args.count(",") == 2 else "")
        prefix += f"Gate::{name}{{{fields}}}=>apply_{kernel}_f{bits}(re,im,{args}),"
    prefix += (
        f"Gate::UnitaryMatrix(unitary)=>returnapply_unitary_f{bits}(re,im,unitary),"
        "Gate::Measurement{..}=>{returnErr(CoreError::UnsupportedCapability("
        '"measurementrequiresrun_shots",))}'
    )
    names = "X Y Z H S Sdag T Tdag Rx Ry Rz SqrtX SqrtXdag SqrtY SqrtYdag U1 U2 U3"
    prefix += "|".join(f"Gate::{name}{{..}}" for name in names.split())
    end = '=>unreachable!("allmatrixgatesarehandledabove"),}' + (";" if bits == 64 else "")
    if code != prefix + end + "Ok(())}":
        raise ValueError(f"changed f{bits} gate dispatch, operand order or refusal")


def _diagonal_arms(picker: str, width: int) -> None:
    cast = "asf32" if width == 32 else ""
    trig = "sin_cos_to_f32(*angle/2.0)" if width == 32 else "(angle/2.0).sin_cos()"
    arms = (
        "Gate::Cz{control,target}=>{if((index>>control)&1)==1&&((index>>target)&1)==1"
        "{(-1.0,0.0)}else{(1.0,0.0)}}"
        f"Gate::Pauli{{targets,..}}=>(z_parity_sign(index,targets){cast},0.0),"
        "Gate::PauliRotation{targets,angle,..}=>{"
        f"leteigenvalue=z_parity_sign(index,targets){cast};let(sine,cosine)={trig};"
        "(cosine,-sine*eigenvalue)}Gate::MultiControlled{controls,target,matrix,}=>{"
        "ifcontrols.iter().all(|control|((index>>control)&1)==1){"
        "letdiagonal=if((index>>target)&1)==0{0}else{3};"
        f"(matrix.re[diagonal]{cast},matrix.im[diagonal]{cast})}}else{{(1.0,0.0)}}}}"
        f"Gate::UnitaryMatrix(unitary)=>diagonal_unitary_factor_f{width}(unitary,index),"
        '_=>unreachable!("planneronlyplaceseligiblediagonalgatesinadiagonalrun"),}}'
    )
    if picker != arms:
        raise ValueError(f"changed f{width} diagonal operand or factor")


def _phase_stages(src: str, width: int) -> list[str]:
    code = _compact(src, f"complex_mul_f{width}")
    phases = re.fullmatch(
        rf"fncomplex_mul_f{width}\(lhs:\(f{width},f{width}\),rhs:\(f{width},f{width}\)\)"
        rf"->\(f{width},f{width}\)\{{\(([^,]+),([^,]+)\)\}}",
        code,
    ).groups()
    atoms = {
        f"{src}.{i}": f"{dst}.{i + 1}" for src, dst in (("lhs", "p"), ("rhs", "x")) for i in (0, 1)
    }

    # Assert the real range, source-order fold and snapshots preceding any store.
    run = _compact(src, f"apply_diagonal_run_f{width}")
    re_store, im_store = re.fullmatch(
        rf"fnapply_diagonal_run_f{width}\(re:&mut\[f{width}\],im:&mut\[f{width}\],gates:&\[Gate\]\)"
        rf"\{{forindexin0\.\.re.len\(\)\{{letmutphase=\(1.0f{width},0.0f{width}\);"
        rf"forgateingates\{{phase=complex_mul_f{width}\(phase,diagonal_factor_f{width}\(gate,index\)\);\}}"
        r"letold_re=re\[index\];letold_im=im\[index\];re\[index\]=([^;]+);im\[index\]=([^;]+);\}\}",
        run,
    ).groups()
    stores = {"phase.0": "p.1", "phase.1": "p.2", "old_re": "x.1", "old_im": "x.2"}

    picker = _compact(src, f"diagonal_factor_f{width}")
    getter = "single_qubit_matrix" if width == 32 else "single_qubit_matrix_f64"
    trig = r"sin_cos_to_f32\(\*phi\)" if width == 32 else r"phi\.sin_cos\(\)"
    _dispatch(src, width)
    z, o, arms = re.fullmatch(
        rf"fndiagonal_factor_f{width}\(gate:&Gate,index:usize\)->\(f{width},f{width}\)\{{"
        rf"ifletSome\(\(target,matrix\)\)=gate\.{getter}\(\)\{{"
        r"letdiagonal=if\(\(index>>target\)&1\)==0\{(\d+)\}else\{(\d+)\};"
        r"return\(matrix\.re\[diagonal\],matrix\.im\[diagonal\]\);\}"
        rf"matchgate\{{Gate::GlobalPhase\{{phi\}}=>\{{let\(im,re\)={trig};\(re,im\)\}}(.*)",
        picker,
    ).groups()
    _diagonal_arms(arms, width)

    scope = {"cosine": "p.1", "sine": "p.2", "old_real": "x.1", "old_imaginary": "x.2"}
    phase = _compact(src, f"apply_global_phase_f{width}")
    direct_trig = r"sin_cos_to_f32\(phi\)" if width == 32 else r"phi\.sin_cos\(\)"
    direct = re.fullmatch(
        rf"fnapply_global_phase_f{width}\(re:&mut\[f{width}\],im:&mut\[f{width}\],phi:f64\)"
        rf"\{{let\(sine,cosine\)={direct_trig};for\(real,imaginary\)inre.iter_mut\(\).zip\(im.iter_mut\(\)\)"
        r"\{letold_real=\*real;letold_imaginary=\*imaginary;\*real=([^;]+);\*imaginary=([^;]+);\}\}",
        phase,
    ).groups()
    args = "(p x : Phase)"
    slots = [
        f"def slot{width} (index target : Nat) : Nat := "
        f"if (index / (2^target)) % 2 = 0 then {z} else {o}"
    ]
    return [
        *slots,
        *(
            _formula(f"step{width}{name}", v, atoms, args)
            for name, v in zip(("Re", "Im"), phases, strict=True)
        ),
        _formula(f"store{width}Re", re_store, stores, args),
        _formula(f"store{width}Im", im_store, stores, args),
        *(
            _formula(f"direct{width}{name}", v, scope, args)
            for name, v in zip(("Re", "Im"), direct, strict=True)
        ),
    ]


def _source_gate_phase(src: str) -> list[str]:
    code = _compact(src, "phase_product")
    sine, cosine = re.fullmatch(
        r"fnphase_product\(\(sin_a,cos_a\):\(f64,f64\),\(sin_b,cos_b\):\(f64,f64\)\)"
        r"->\(f64,f64\)\{\(([^,]+),([^,]+)\)\}",
        code,
    ).groups()
    atoms = {"sin_a": "p.2", "sin_b": "x.2", "cos_a": "p.1", "cos_b": "x.1"}
    accessor = _compact(src, "single_qubit_matrix_f64")
    same = (
        "let(lambda_s,lambda_c)=lambda.sin_cos();"
        "let(phi_s,phi_c)=phi.sin_cos();"
        "let(sum_s,sum_c)=phase_product((phi_s,phi_c),(lambda_s,lambda_c));"
        "Some((*target,SingleQubitMatrixF64{"
    )
    u2 = (
        "Self::U2{target,phi,lambda,}=>{"
        + same
        + "re:[h,-h*lambda_c,h*phi_c,h*sum_c],im:[0.0,-h*lambda_s,h*phi_s,h*sum_s],},))}"
    )
    u3 = "Self::U3{target,theta,phi,lambda,}=>{let(theta_s,theta_c)=(*theta*0.5).sin_cos();"
    u3 += same + (
        "re:[theta_c,-lambda_c*theta_s,phi_c*theta_s,sum_c*theta_c,],"
        "im:[0.0,-lambda_s*theta_s,phi_s*theta_s,sum_s*theta_c],},))}"
    )
    if u2 not in accessor or u3 not in accessor:
        raise ValueError("changed source operands or ordering of scalar U2/U3 matrices")
    return [
        "def scaleUnitary (u3 : Bool) (r : Rounding) (factor z : Rat) : Option Rat := "
        "if u3 then r (z * factor) else r (factor * z)",
        _formula("combineAnglesRe", cosine, atoms, "(p x : Phase)"),
        _formula("combineAnglesIm", sine, atoms, "(p x : Phase)"),
    ]


def _pair(src: str) -> None:
    # IEEE stages match the already proved pair operand order; pair::apply
    # itself is proved over the separate, whole-file pinned pair module.
    actual = _compact(src, "apply_single_qubit_f64")
    if _compact(src, "apply_single_qubit_f32") != actual.replace("f64", "f32").replace(
        "MatrixF64", "Matrix"
    ):
        raise ValueError("changed f32 pair operands or stores")
    begin = (
        "fnapply_single_qubit_f64(re:&mut[f64],im:&mut[f64],target:usize,"
        "matrix:SingleQubitMatrixF64,){letstride=validated_qubit_mask(target);"
        "pair::apply(re,im,stride,|[(a0_re,a0_im),(a1_re,a1_im)]|{"
    )
    for lane, base in (("low", 0), ("high", 2)):
        a, b = base, base + 1
        begin += (
            f"let{lane}_re=matrix.re[{a}]*a0_re-matrix.im[{a}]*a0_im+"
            f"matrix.re[{b}]*a1_re-matrix.im[{b}]*a1_im;"
            f"let{lane}_im=matrix.re[{a}]*a0_im+matrix.im[{a}]*a0_re+"
            f"matrix.re[{b}]*a1_im+matrix.im[{b}]*a1_re;"
        )
    if actual != begin + "[(low_re,low_im),(high_re,high_im)]});}":
        raise ValueError("changed complete f64 pair callback, arithmetic or stores")


def _barrier_stages(kernels: str) -> list[str]:
    # Each arm visits 0..re.len() exactly once, selecting one owner per
    # affected pair. Match both writes with the actual peer, not just OR/XOR.
    for width in (32, 64):
        length = "re.len()" if width == 32 else "len"
        prefix = "" if width == 32 else "letlen=re.len();"
        planes = f"(re:&mut[f{width}],im:&mut[f{width}],"
        expected = {
            "cz": (
                f"fnapply_cz_f{width}{planes}control:usize,target:usize){{{prefix}forindexin0..{length}{{"
                "if((index>>control)&1)==1&&((index>>target)&1)==1{"
                "re[index]*=-1.0;im[index]*=-1.0;}}}"
            ),
            "cnot": (
                f"fnapply_cnot_f{width}{planes}control:usize,target:usize){{"
                f"lettarget_mask=validated_qubit_mask(target);{prefix}forindexin0..{length}{{"
                "if((index>>control)&1)==1&&((index>>target)&1)==0{"
                "letflipped=index|target_mask;re.swap(index,flipped);im.swap(index,flipped);}}}"
            ),
            "toffoli": (
                f"fnapply_toffoli_f{width}{planes}control1:usize,control2:usize,target:usize,){{"
                f"lettarget_mask=validated_qubit_mask(target);{prefix}forindexin0..{length}{{"
                "letcontrols_are_one=((index>>control1)&1)==1&&((index>>control2)&1)==1;"
                "ifcontrols_are_one&&((index>>target)&1)==0{"
                "letflipped=index|target_mask;re.swap(index,flipped);im.swap(index,flipped);}}}"
            ),
            "swap": (
                f"fnapply_swap_f{width}{planes}target1:usize,target2:usize){{"
                "letswap_mask=validated_qubit_mask(target1)|validated_qubit_mask(target2);"
                f"{prefix}forindexin0..{length}{{letbit1=(index>>target1)&1;"
                "letbit2=(index>>target2)&1;ifbit1==0&&bit2==1{"
                "letswapped=index^swap_mask;re.swap(index,swapped);im.swap(index,swapped);}}}"
            ),
        }
        for gate, body in expected.items():
            if _compact(kernels, f"apply_{gate}_f{width}") != body:
                raise ValueError(f"changed CPU f{width} {gate} owners, peer, or plane stores")
    return [
        "def czSign (c t x : Nat) : Rat := "
        "if ((x >>> c) &&& 1) = 1 ∧ ((x >>> t) &&& 1) = 1 then -1 else 1",
        "def cnotOwner (c t x : Nat) : Bool := "
        "decide (((x >>> c) &&& 1) = 1) && decide (((x >>> t) &&& 1) = 0)",
        "def toffoliOwner (a b t x : Nat) : Bool := "
        "(decide (((x >>> a) &&& 1) = 1) && decide (((x >>> b) &&& 1) = 1)) && "
        "decide (((x >>> t) &&& 1) = 0)",
        "def swapOwner (a b x : Nat) : Bool := "
        "decide (((x >>> a) &&& 1) = 0) && decide (((x >>> b) &&& 1) = 1)",
        "def cnotPeer (t x : Nat) : Nat := x ||| (2^t)",
        "def swapPeer (a b x : Nat) : Nat := x ^^^ ((2^a) ||| (2^b))",
    ]


def _fixed_matrices(src: str) -> list[str]:
    body = _compact(src, "single_qubit_matrix_f64")
    if "leth=std::f64::consts::FRAC_1_SQRT_2;matchself{" not in body:
        raise ValueError("changed H coefficient")
    arms = re.findall(
        r"Self::(\w+)\{target\}=>Some\(\(\*target,SingleQubitMatrixF64\{"
        r"re:\[([^\]]+)\],im:\[([^\]]+)\],\},\)\)",
        body,
    )
    names = [name for name, _, _ in arms]
    if len(names) != 12:
        raise ValueError("changed fixed gate arms")

    def plane(raw: str) -> str:
        atoms = {"0.0": "0", "1.0": "1", "0.5": "(1/2)", "h": "h"}
        slots = ["0.0"] * 4 if raw == "0.0;4" else raw.split(",")
        if len(slots) != 4:
            raise ValueError("changed fixed gate extent")
        values = [("-" if x.startswith("-") else "") + atoms[x.removeprefix("-")] for x in slots]
        return "[" + ", ".join(values) + "]"

    return [
        "inductive Fixed where | " + " | ".join(names),
        "def fixed (h : Rat) : Fixed → Prod (List Rat) (List Rat)\n"
        + "\n".join(f"  | .{name} => ({plane(re_)}, {plane(im)})" for name, re_, im in arms),
    ]


def _pauli_inputs(kernels: str, traversal: str) -> list[str]:
    if _compact(traversal, "rotation_pivot") != (
        "pub(super)fnrotation_pivot(mask:usize)->usize{1usize<<mask.trailing_zeros()}"
    ):
        raise ValueError("changed Pauli pivot")
    if _compact(kernels, "pauli_flip_mask") != (
        "fnpauli_flip_mask(paulis:&[Pauli],targets:&[usize])->usize{paulis.iter().zip(targets)"
        ".filter(|(pauli,_)|matches!(pauli,Pauli::X|Pauli::Y))"
        ".fold(0usize,|mask,(_,&target)|{mask|validated_qubit_mask(target)})}"
    ):
        raise ValueError("changed Pauli mask")
    defs = []
    for bits in (32, 64):
        body = _compact(kernels, f"pauli_phase_f{bits}")
        start = (
            f"fnpauli_phase_f{bits}(source:usize,paulis:&[Pauli],targets:&[usize])->(f{bits},f{bits},usize){{"
            "letmutphase_re=1.0;letmutphase_im=0.0;letmutflip_mask=0usize;"
            "for(&pauli,&target)inpaulis.iter().zip(targets){ifmatches!(pauli,Pauli::X|Pauli::Y)"
            "{flip_mask|=validated_qubit_mask(target);}}"
            "for(&pauli,&target)inpaulis.iter().zip(targets){letbit=(source>>target)&1;"
            "matchpauli{Pauli::X=>{}Pauli::Y=>{letfactor_im=ifbit=="
        )
        end = (
            "{1.0}else{-1.0};letnext_re=-phase_im*factor_im;letnext_im=phase_re*factor_im;"
            "phase_re=next_re;phase_im=next_im;}Pauli::Z=>{ifbit==1{phase_re=-phase_re;"
            "phase_im=-phase_im;}}}}(phase_re,phase_im,flip_mask)}"
        )
        if body not in (start + "0" + end, start + "1" + end):
            raise ValueError(f"changed f{bits} Pauli phase")
        bit = body[len(start)]
        defs.append(f"def y{bits} (b : Bool) : Rat := if b.toNat = {bit} then 1 else -1")
    return defs


def _rotation_stages(kernels: str) -> list[str]:
    # Pair callbacks snapshot both inputs before writing either component.
    rows = []
    for bits, trig in ((32, "sin_cos_to_f32(angle/2.0)"), (64, "(angle/2.0).sin_cos()")):
        body = _compact(kernels, f"apply_pauli_rotation_f{bits}")
        _, start, callback = body.partition(f"let(sine,cosine)={trig};")
        prefix = (
            "letflip_mask=pauli_flip_mask(paulis,targets);ifflip_mask==0{"
            "pauli::for_each_rotation_pair(re.len(),0,0,&mut|source,_|{"
            f"let(phase_re,phase_im,_)=pauli_phase_f{bits}(source,paulis,targets);"
            "letold_re=re[source];letold_im=im[source];"
            "lettransformed_re=phase_re*old_re-phase_im*old_im;"
            "lettransformed_im=phase_re*old_im+phase_im*old_re;"
            "re[source]=cosine*old_re+sine*transformed_im;"
            "im[source]=cosine*old_im-sine*transformed_re;});return;}"
            "letpivot=pauli::rotation_pivot(flip_mask);"
            "pauli::for_each_rotation_pair(re.len(),flip_mask,pivot,&mut|source,target|{"
            "letsource_re=re[source];letsource_im=im[source];"
            "lettarget_re=re[target];lettarget_im=im[target];"
        )
        for side in ("source", "target"):
            prefix += (
                f"let(phase_{side}_re,phase_{side}_im,_)="
                f"pauli_phase_f{bits}({side},paulis,targets);"
            )
        if not start or not callback.startswith(prefix):
            raise ValueError(f"changed f{bits} Pauli rotation snapshot or diagonal update")
        callback = callback.removeprefix(prefix)
        for side, peer in (("source", "target"), ("target", "source")):
            actual = re.match(
                rf"lettransformed_{side}_re=phase_(source|target)_re\*{peer}_re-"
                rf"phase_\1_im\*{peer}_im;lettransformed_{side}_im=phase_\1_re\*{peer}_im"
                rf"\+phase_\1_im\*{peer}_re;",
                callback,
            )
            if not actual:
                raise ValueError(f"changed f{bits} Pauli transformed {side}")
            callback = callback[actual.end() :]
            rows.append("y" if actual[1] == peer else "_x")
        stores = "".join(
            f"re[{side}]=cosine*{side}_re+sine*transformed_{side}_im;"
            f"im[{side}]=cosine*{side}_im-sine*transformed_{side}_re;"
            for side in ("source", "target")
        )
        if callback != stores + "});}":
            raise ValueError(f"changed f{bits} Pauli pair writes")
    return [
        "def rotationPhaseSites (_x y : Nat) : List Nat := [" + ", ".join(rows) + "]",
        "def rotationRow (c s : Rat) (a b phase : Phase) : Phase := "
        "(c*a.1 + s*(phase.1*b.2 + phase.2*b.1), c*a.2 - s*(phase.1*b.1 - phase.2*b.2))",
    ]


def current(gate: str) -> str:
    """Project the host coefficients still used by the shared kernel."""
    return "\n\n".join(
        (
            "namespace CpuCube",
            "abbrev Phase := Prod Rat Rat",
            "abbrev Rounding := Rat → Option Rat",
            *_source_gate_phase(gate),
            *_fixed_matrices(gate),
            "end CpuCube",
        )
    )


def _historical(root: Path) -> None:
    kernels = (root / KERNELS).read_text()
    gate = (root / GATE).read_text()
    _pair(kernels)
    print(
        "import Mathlib.Data.Rat.Defs",
        "namespace NativeScalarCpu",
        "abbrev Phase := Prod Rat Rat",
        "abbrev Rounding := Rat → Option Rat",
        *_phase_stages(kernels, 32),
        *_phase_stages(kernels, 64),
        *_source_gate_phase(gate),
        *_fixed_matrices(gate),
        *_barrier_stages(kernels),
        *_pauli_inputs(kernels, (root / KERNELS).with_suffix("").joinpath("pauli.rs").read_text()),
        *_rotation_stages(kernels),
        "end NativeScalarCpu",
        sep="\n\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--historical", action="store_true", help="use pre-CubeCL CPU sources")
    args = parser.parse_args()
    if args.historical:
        _historical(args.root)
    else:
        subprocess.run(
            [sys.executable, "-B", HERE.parent / "cpu-cube/check.py", args.root], check=True
        )
