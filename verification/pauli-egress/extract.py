"""Check the reviewed prepared egress slice and lower only its local operations."""

import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.extend(str(HERE / directory) for directory in ("../measurement-source", "../pair-index"))
from extract_reductions import _contractions, _weighted  # noqa: E402
from extract_terminal_payload import _slice  # noqa: E402

CORE = "crates/qulomb-core/src"
CPU = f"{CORE}/simulator/cpu/reduction.rs"
METAL = f"{CORE}/simulator/metal/reduction.rs"
CUDA = f"{CORE}/simulator/runtime/cuda/execution.rs"
CUDA_LAUNCH = f"{CORE}/simulator/runtime/cuda/kernels.rs"
KERNEL = f"{CORE}/kernels/pauli_expectation.rs"
FOLD_KERNEL = f"{CORE}/kernels/pauli_expectation/folded.rs"
FOLD_HOST = f"{CORE}/simulator/runtime/folded.rs"
PAULI = f"{CORE}/simulator/runtime/pauli.rs"
EXECUTION = "python/qulomb_quri/_estimator_execution.py"

# Only these checked choices may vary before the fixed source bytes are compared.
ACTIVE_MODULES = {
    FOLD_KERNEL: ("leaf", "sum_eight", "eight", "first", "next", "finish", "finish_serial"),
    FOLD_HOST: ("evaluate",),
    PAULI: ("general_pauli_masks", "pauli_masks", "z_qubit_parity_mask"),
    CPU: ("z_expectations", "pauli_expectations"),
    METAL: (
        "prepared_pairwise_expectations",
        "launch_copy_expectation_scalar",
        "planes",
        "read_expectations",
        "reduce_general_pauli_expectation_pairwise",
        "reduce_z_expectation_pairwise",
        "launch_z_expectation_contributions",
    ),
    CUDA: (
        "prepared_pairwise_expectations",
        "planes",
        "read_expectations",
        "reduce_term",
    ),
    CUDA_LAUNCH: ("launch_copy_expectation_scalar", "launch_z_expectation_contributions"),
    KERNEL: (
        "copy_expectation_scalar_kernel",
        "general_pauli_expectation_contributions_kernel",
        "pauli_contribution",
        "cpu_pauli_expectations_kernel",
        "pairwise_sum_kernel",
        "parity_sign_lanes",
        "signed_probability",
        "z_expectation_contributions_kernel",
    ),
}


def _one(body: str, pattern: str, label: str, flags: int = 0) -> re.Match[str]:
    matches = list(re.finditer(pattern, body, flags))
    if len(matches) != 1:
        raise ValueError(f"expected one {label}")
    return matches[0]


def _element(body: str, pattern: str, label: str) -> tuple[str, str]:
    found = _one(body, pattern, label)
    left, right = found.span(1)
    return body[:left] + "AUDITED" + body[right:], found[1] or ""


def _general_mask(body: str) -> tuple[str, list[str]]:
    _one(
        body,
        r"let mut flip_mask = 0u64;\s+let mut parity_mask = 0u64;\s+"
        r"let mut y_count = 0usize;\s+for &\(pauli, qubit\) in term \{",
        "GPU general independent mask row",
    )
    _one(body, r"let bit = logical_qubit_mask\(qubit\)\?;", "GPU general bit")
    _one(
        body,
        r"Ok\(\(flip_mask, parity_mask, y_count % 4\)\)",
        "GPU general phase residue",
    )
    body, step = _element(
        body,
        r"match pauli \{\s+Pauli::X => flip_mask \|= bit,\s+Pauli::Y => \{"
        r"\s+flip_mask \|= bit;\s+parity_mask \|= bit;\s+y_count \+= (1|3);\s+"
        r"\}\s+Pauli::Z => parity_mask \|= bit,\s+\}",
        "GPU general mask factor updates",
    )
    return body, [
        "def gpuGeneralStep (f q : Nat) (m : Prod Nat (Prod Nat Nat)) :\n"
        "    Prod Nat (Prod Nat Nat) :=\n"
        "  let bit := 1 <<< q\n"
        "  match f with\n"
        "  | 0 => (m.1 ||| bit, m.2.1, m.2.2)\n"
        f"  | 1 => (m.1 ||| bit, m.2.1 ||| bit, m.2.2 + {step})\n"
        "  | _ => (m.1, m.2.1 ||| bit, m.2.2)"
    ]


def _folded(name: str, body: str) -> tuple[str, list[str]]:
    """Lower the shared GPU operands. Pin all unmodelled syntax separately."""
    if name == "leaf":
        body, shift = _element(
            body,
            r"pauli_contribution::<F, F>\(re, im, source, flip, mask, 0u32, "
            r"\(mask >> (30|31)u32\) as usize\)",
            "folded shared contraction and phase decode",
        )
        return body, [f"def gpuFoldedDecode (y : Nat) := y / {1 << (int(shift) - 30)}"]
    if name in {"eight", "next"}:
        for k in range(8):
            offset = ["i", "i + m"][k] if k < 2 else f"i + m * {k}"
            read = (
                f"leaf::<F>(re, im, flip, mask, {offset})" if name == "eight" else f"data[{offset}]"
            )
            _one(body, re.escape(f"let a{k} = {read};"), f"{name} leaf {k}")
        _one(body, r"sum_eight::<F>\(a0, a1, a2, a3, a4, a5, a6, a7\)", f"{name} tree operands")
        if name == "eight":
            return body, []
    if name == "first":
        _one(body, r"fn first<F: Float>\(\s+re: &\[F\],\s+im: &\[F\],", "folded state planes")
        for row, slot in enumerate(("i", "pitch + i", "2 * pitch + i", "3 * pitch + i")):
            _one(
                body,
                re.escape(f"data[{slot}] = eight::<F>(re, im, flip, p{row}, i, pitch, single);"),
                f"folded row {row}",
            )
        return body, []
    if name == "sum_eight":
        pair = r"\(a[0-7] \+ a[0-7]\)"
        half = rf"\({pair} \+ {pair}\)"
        body, expr = _element(body, rf"({half} \+ {half})", "folded addition tree")
        leaves = [f"(v (i + m * {k}))" for k in re.findall(r"a([0-7])", expr)]
        while len(leaves) > 1:
            leaves = [f"(add {x} {y})" for x, y in zip(leaves[::2], leaves[1::2], strict=True)]
        return body, [
            "def gpuEight {A : Type} (add : A → A → A) (m : Nat) (v : Nat → A) (i : Nat) :=\n"
            f"  {leaves[0]}"
        ]
    if name == "next":
        body, pitch = _element(
            body, r"let i = \(lane / m\) \* (pitch|m) \+ lane % m;", "folded row pitch"
        )
        return body, [f"def gpuNextSlot (lane m pitch : Nat) := (lane / m) * {pitch} + lane % m"]
    if name in {"finish", "finish_serial"}:
        body, slots = _element(
            body,
            r"let slot = (select\(row == 0, s[0-3], select\(row == 1, s[0-3], "
            r"select\(row == 2, s[0-3], s[0-3]\)\)\));",
            "folded original slots",
        )
        a, b, c, d = re.findall(r"s[0-3]", slots)
        fn = "gpuReturnSlot" if name == "finish" else "gpuSerialSlot"
        return body, [
            f"def {fn} (row s0 s1 s2 s3 : Nat) :=\n"
            f"  if row = 0 then {a} else if row = 1 then {b} else if row = 2 then {c} else {d}"
        ]
    if name == "evaluate":
        body, shift = _element(
            body, r"mask: parity as u32 \| \(\(phase as u32\) << (29|30)\),", "folded phase"
        )
        return body, [f"def gpuPacked (p y : Nat) := p ||| (y <<< {shift})"]
    raise ValueError(f"unexpected folded projection: {name}")


def _lower(file: str, name: str, body: str) -> tuple[str, list[str]]:
    if file in {FOLD_KERNEL, FOLD_HOST}:
        return _folded(name, body)
    definitions = []
    if (file, name) == (KERNEL, "copy_expectation_scalar_kernel"):
        body, slot = _element(
            body, r"expectations\[(output_index(?: \+ 1)?)\] = contributions\[0\];", "kernel slot"
        )
        definitions.append(
            f"def kernelSlot (i : Nat) : Nat := i{slot.removeprefix('output_index')}"
        )
    elif (file, name) in {
        (METAL, "launch_copy_expectation_scalar"),
        (CUDA_LAUNCH, "launch_copy_expectation_scalar"),
    }:
        prefix = "metal" if file == METAL else "cuda"
        body, slot = _element(
            body, r"\n\s+(output_index(?: \+ 1)?),\n\s+\);", f"{prefix} launch slot"
        )
        definitions.append(
            f"def {prefix}LaunchSlot (i : Nat) : Nat := i{slot.removeprefix('output_index')}"
        )
    elif file in {METAL, CUDA} and name == "prepared_pairwise_expectations":
        prefix = "metal" if file == METAL else "cuda"
        body, slot = _element(
            body, r"&output_handle,\s+(output_index(?: \+ 1)?),", f"{prefix} loop slot"
        )
        effect = (
            "reduce(term)" if file == METAL else "reduce_term(state, *term, contribution_bytes)"
        )
        escaped = re.escape(effect)
        body, stage = _element(
            body,
            rf"((?:let reduction = {escaped}\?;|"
            rf"let Ok\(reduction\) = {escaped} else \{{ continue; \}};))",
            f"{prefix} error propagation",
        )
        definitions += [
            f"def {prefix}HostSlot (i : Nat) : Nat := i{slot.removeprefix('output_index')}",
            f"def {prefix}Abort : Bool := {'true' if stage.endswith('?;') else 'false'}",
        ]
    elif file in {METAL, CUDA} and name == "read_expectations":
        prefix = "metal" if file == METAL else "cuda"
        body, reverse = _element(
            body,
            r"values\.extend\((?:readback\.iter\(\)\.copied\(\)|"
            r"values_readback\.into_iter\(\))((?:\.rev\(\))?)\.map\(f64::from\)\);",
            f"{prefix} decoder sequence",
        )
        definitions.append(
            f"def {prefix}Readback (values : List Rat) := values{'.reverse' if reverse else ''}"
        )
    elif file in {METAL, CUDA} and name == "planes":
        prefix = "metal" if file == METAL else "cuda"
        real, imag = (
            ("re_handle", "im_handle") if file == METAL else ("buffers.real", "buffers.imag")
        )
        fields = {real: "real", imag: "imag"}
        names = "|".join(map(re.escape, fields))
        body, re_field = _element(body, rf"re_handle: &self\.({names}),", f"{prefix} folded real")
        body, im_field = _element(body, rf"im_handle: &self\.({names}),", f"{prefix} folded imag")
        definitions.append(
            f"def {prefix}FoldedPlanes {{A : Type}} (real imag : A) := "
            f"({fields[re_field]}, {fields[im_field]})"
        )
    elif (file, name) == (PAULI, "general_pauli_masks"):
        body, reverse = _element(
            body, r"for term in terms((?:\.iter\(\)\.rev\(\))?) \{", "GPU Pauli mask order"
        )
        definitions.append(
            "def gpuPauliMasks {A : Type} (values : List A) := "
            f"values{'.reverse' if reverse else ''}"
        )
        _one(body, r"masks\.push\(pauli_masks\(n_qubits, term\)\?\);", "GPU mask row")
    elif (file, name) == (PAULI, "pauli_masks"):
        body, mask = _general_mask(body)
        definitions += mask
    elif (file, name) in {
        (METAL, "reduce_general_pauli_expectation_pairwise"),
        (CUDA, "reduce_term"),
    }:
        prefix = "metal" if file == METAL else "cuda"
        # This is the live per-term loop, not CUDA's separate dispatch preflight.
        init = (
            r"len\.next_power_of_two\(\)"
            if file == METAL
            else r"state\s*\.len\s*\.checked_next_power_of_two\(\)\s*"
            r"\.ok_or\(CoreError::ResourceSizeOverflow \{[^}]*\}\)\?"
        )
        body, first = _element(
            body, rf"let mut stride =\s*{init}\s*/ (2|4);", f"{prefix} initial stride"
        )
        body, step = _element(body, r"stride /= (2|4);", f"{prefix} next stride")
        definitions.extend(
            (
                f"def {prefix}PauliFirst (width : Nat) := width.nextPowerOfTwo / {first}",
                f"def {prefix}PauliNext (stride : Nat) := stride / {step}",
            )
        )
    elif (file, name) == (PAULI, "z_qubit_parity_mask"):
        body, bit = _element(
            body, r"let bit = logical_qubit_mask\((qubit(?: \^ 1)?)\)\?;", "GPU Z bit"
        )
        qubit = "q ^^^ 1" if bit.endswith(" ^ 1") else "q"
        definitions.append(f"def gpuZBit (q : Nat) := {qubit}")
    elif (file, name) == (METAL, "reduce_z_expectation_pairwise"):
        _one(body, r"let mut stride = len\.next_power_of_two\(\) / 2;", "Metal Z first stride")
        _one(body, r"stride /= 2;", "Metal Z next stride")
        definitions += [
            "def metalZFirst (width : Nat) := width.nextPowerOfTwo / 2",
            "def metalZNext (stride : Nat) := stride / 2",
        ]
    elif file in {METAL, CUDA_LAUNCH} and name == "launch_z_expectation_contributions":
        prefix = "metal" if file == METAL else "cuda"
        low, high = (
            (r"parity_lanes\.low", r"parity_lanes\.high")
            if file == METAL
            else ("parity_mask_low", "parity_mask_high")
        )
        normal, swapped = rf"{low},\s+{high}", rf"{high},\s+{low}"
        body, pair = _element(
            body,
            rf"BufferArg::from_raw_parts\(contributions_handle\.clone\(\), len\),"
            rf"\s+({normal}|{swapped}),\s+len,",
            f"{prefix} ordered Z mask lanes",
        )
        swap = re.fullmatch(swapped, pair) is not None
        definitions.append(
            f"def {prefix}ZLanes (lo hi : BitVec 32) := " + ("(hi, lo)" if swap else "(lo, hi)")
        )
    elif (file, name) == (KERNEL, "parity_sign_lanes"):
        _one(
            body,
            r"let mut bits = \(index_low & parity_mask_low\) \^ \(index_high & parity_mask_high\);",
            "GPU Z parity bit intersection",
        )
        shifts = re.findall(r"bits = bits \^ \(bits >> (\d+)\);", body)
        if len(shifts) != 5:
            raise ValueError("expected five GPU Z parity folds")
        body, odd = _element(
            body, r"select\(\(bits & 1\) == 0, 1\.0, (-?1)\.0\)", "shared parity sign"
        )
        definitions.append(f"def retainedZSign (odd : Bool) : Rat := if odd then {odd} else 1")
        folded = "(lo &&& a) ^^^ (hi &&& b)"
        expr = [f"let x := {folded}"]
        expr.extend(f"let x := x ^^^ (x >>> {int(shift)})" for shift in shifts)
        expr.append("x.getLsbD 0")
        definitions.append(
            "def zKernelOdd (lo hi a b : BitVec 32) : Bool :=\n  " + "\n  ".join(expr)
        )
    elif (file, name) == (KERNEL, "signed_probability"):
        _one(
            body,
            r"parity_sign\(index, parity_mask_low, parity_mask_high\) \* "
            r"\(re \* re \+ im \* im\)",
            "GPU Z separate square/add/sign source expression",
        )
        definitions.append(
            "def zKernelLeaf (rn : Rat → Rat) (s re im : Rat) := "
            "rn (s * rn (rn (re * re) + rn (im * im)))"
        )
    elif (file, name) == (KERNEL, "z_expectation_contributions_kernel"):
        _one(
            body,
            r"let index = ABSOLUTE_POS;\s+contributions\[index\] = signed_probability\("
            r"\s+re\[index\],\s+im\[index\],\s+index,\s+parity_mask_low,\s+parity_mask_high,",
            "GPU Z same basis and mask operand order",
        )
    elif (file, name) == (KERNEL, "pairwise_sum_kernel"):
        body, right = _element(
            body,
            r"let right = (ABSOLUTE_POS \+ stride|stride \+ \(stride - 1\));",
            "right Pauli reduction operand",
        )
        operand = "lane + stride" if right.startswith("ABSOLUTE_POS") else "stride + (stride - 1)"
        definitions.append(f"def gpuPauliRight (lane stride : Nat) := {operand}")
    elif file == CPU and name in {"z_expectations", "pauli_expectations"}:
        body, reverse = _element(
            body, r"terms\s*\.iter\(\)((?:\s*\.rev\(\))?)\s*\.map\(", "CPU mask sequence"
        )
        leaf = "cpuZ" if name == "z_expectations" else "cpuPauli"
        definitions.append(
            f"def {leaf} {{A : Type}} (values : List A) := values{'.reverse' if reverse else ''}"
        )
    elif (file, name) == (KERNEL, "cpu_pauli_expectations_kernel"):
        body, limit = _element(
            body, r"while source < (len(?:\.min\(1usize\))?) \{", "CPU retained basis walk"
        )
        walk = "List.range n" if limit == "len" else "List.range (min n 1)"
        definitions.extend(
            f"def {prefix} (n : Nat) : List Nat := {walk}"
            for prefix in ("retainedZBasis32", "retainedZBasis64", "retainedPauliBasis")
        )
    elif (file, name) == (KERNEL, "general_pauli_expectation_contributions_kernel"):
        _one(
            body,
            r"if ABSOLUTE_POS >= len \{\s+terminate!\(\);\s+\}\s+"
            r"let source = ABSOLUTE_POS;\s+"
            r"let flip_mask = restore_logical_index\(flip_mask_low, flip_mask_high\);",
            "GPU general active source index and split flip mask",
        )
    elif (file, name) == (KERNEL, "pauli_contribution"):
        body, phase = _element(
            body,
            r"let sign = A::cast_from\(parity_sign\(source, "
            r"parity_mask_low, parity_mask_high\)\);\s+"
            r"let mut phase_re = A::new\(0\.0f32\);\s+let mut phase_im = A::new\(0\.0f32\);\s+"
            r"if y_count_mod_four == 0 \{\s+phase_re = sign;\s+"
            r"\} else if y_count_mod_four == 1 \{\s+phase_im = (sign|-sign);\s+"
            r"\} else if y_count_mod_four == 2 \{\s+phase_re = -sign;\s+"
            r"\} else \{\s+phase_im = -sign;\s+\}",
            "GPU general four phase cases",
        )
        factor = "-sign" if phase == "-sign" else "sign"
        definitions.append(
            "def gpuGeneralPhase (y : Nat) (sign : Rat) : Prod Rat Rat :=\n"
            "  match y with\n"
            "  | 0 => (sign, 0)\n"
            f"  | 1 => (0, {factor})\n"
            "  | 2 => (-sign, 0)\n"
            "  | _ => (0, -sign)"
        )
        body, target = _element(
            body, r"let target = (source(?: \^ flip_mask)?);", "GPU Pauli target index"
        )
        index = "source ^^^ flip" if target.endswith("flip_mask") else "source"
        definitions.append(f"def gpuPauliTarget (source flip : Nat) := {index}")
        body, sign = _element(
            body,
            r"A::cast_from\(re\[target\]\) \* transformed_re ([+-]) "
            r"A::cast_from\(im\[target\]\) \* transformed_im",
            "shared Pauli contraction",
        )
        definitions.append(
            "def retainedPauliRoundedLeaf (rn : Rat → Rat) (tr ti re im pr pi : Rat) : Rat :=\n"
            "  let xr := rn (rn (pr * re) - rn (pi * im))\n"
            "  let xi := rn (rn (pr * im) + rn (pi * re))\n"
            f"  rn (rn (tr * xr) {sign} rn (ti * xi))"
        )
        definitions.extend(
            [
                "def gpuFoldedPhase (y : Nat) := gpuGeneralPhase (gpuFoldedDecode y)",
                "def gpuFoldedLeaf (target source phase : Prod Rat Rat) : Rat :=\n"
                "  let v := ScalarAngle.phaseMul phase source\n"
                f"  target.1 * v.1 {sign} target.2 * v.2",
            ]
        )
    return body, definitions


def _active_module(root: Path, file: str) -> tuple[bytes, list[str]]:
    path = root / file
    module = path.read_bytes().decode("utf-8")
    definitions = []
    for name in ACTIVE_MODULES[file]:
        signature = (
            r"reduce_term<T: Copy \+ Into<CudaReductionTerm>>" if name == "reduce_term" else name
        )
        original = _slice(path, signature)
        body, leaves = _lower(file, name, original)
        if module.count(original) != 1:
            raise ValueError(f"expected one {name} in the checked module: {file}")
        module = module.replace(original, body, 1)
        definitions += leaves
    if file == CUDA:
        sync = _one(
            _slice(path, "execute_to_device"),
            r"sync_client\(&context, &\[&buffers\.(real|imag), &buffers\.(real|imag)\]\)\?;\s+"
            r"Ok\(PreparedCudaState \{\s+context,\s+buffers,\s+len,\s+\}\)\s+\}\s*$",
            "synchronize both current buffers before returning the prepared owner",
        )
        definitions.append(
            f"def cudaSyncPlanes {{A : Type}} (real imag : A) := ({sync[1]}, {sync[2]})"
        )
        launch = _one(
            module,
            r"CudaReductionTerm::General \{\s+flip_mask,\s+parity_mask,\s+y_count_mod_four,\s+"
            r"\} => kernels::launch_general_pauli_expectation_contributions\(\s+&state\.context,"
            r"\s+&state\.buffers\.(real|imag),\s+&state\.buffers\.(real|imag),\s+contributions_handle,"
            r"\s+flip_mask,\s+parity_mask,\s+y_count_mod_four,\s+state\.len,",
            "CUDA General launch operands",
        )
        real, imag = launch.groups()
        definitions.append(
            f"def cudaGeneralPlanes {{A : Type}} (real imag : A) := ({real}, {imag})"
        )
        # Preserve the existing digest for every byte outside the projected roles.
        for index, field in ((2, "imag"), (1, "real")):
            start, end = launch.span(index)
            module = module[:start] + field + module[end:]
    # Attributes, qualified alternatives, imports, other definitions and
    # dispatch all remain in the compared bytes, not just named fragments.
    return module.encode(), definitions


def _general_callers(root: Path) -> None:
    dispatch = _slice(root / CORE / "simulator/gpu.rs", "evaluate")
    for precision in ("f32", "f64"):
        _one(
            dispatch,
            rf"Precision::{precision.upper()} => device_reduction::evaluate::<{precision}>\("
            r"\s+&self\.client,\s+&self\.re,\s+&self\.im,\s+self\.len,\s+terms,\s+self\.limit,\s+self\.gpu,",
            f"retained {precision} device planes",
        )
    typed = (root / CORE / "simulator/device_reduction.rs").read_text()
    _one(typed, r"re_handle: re,\s+im_handle: im,\s+len,", "typed planes")
    _one(typed, r"folded::evaluate::<F>\(&backend, &masks\)", "typed reduction")
    _one(typed, r"F::from_bytes\(&bytes\)", "typed readback")
    serial = _slice(root / FOLD_KERNEL, "finish_serial")
    _one(
        serial, r"let sum = data\[base \+ i\] \+ data\[base \+ i \+ step\];", "serial tree operands"
    )
    _one(serial, r"output\[slot\] = data\[base\];", "serial slots")
    for file in (METAL, CUDA):
        _one(
            _slice(root / file, "general_pauli_expectations"),
            r"let masks = general_pauli_masks\(n_qubits, terms, true\)\?;\s+"
            r"if folded::supports\(self\.len\) \{\s+"
            r"return folded::evaluate\(self, &masks\);\s+\}\s+"
            r"prepared_pairwise_expectations\(",
            "prepared general shared masks and conditional folded dispatch",
        )
        _one(
            _slice(root / file, "prepared_pairwise_expectations"),
            r"state\.read_expectations\(\s+output_handle,\s+expectation_count,\s+readback_context,",
            "prepared shared pairwise decoder",
        )
    _one(
        _slice(root / FOLD_HOST, "evaluate"),
        r"let state = backend\.planes\(\);[\s\S]*"
        r"work\.evaluate_batch\(backend, batch\)\?;\s+\}\s+"
        r"backend\.read_expectations\(\s+work\.output,\s+output_len,",
        "folded batch failure propagation and output decoder",
    )
    _one(
        _slice(root / FOLD_HOST, "evaluate_batch"),
        r"first::launch_unchecked::<F>\([\s\S]*?"
        r"BufferArg::from_raw_parts\(state\.re_handle\.clone\(\), state\.len\),\s+"
        r"BufferArg::from_raw_parts\(state\.im_handle\.clone\(\), state\.len\),",
        "shared folded launch planes",
    )
    for file, name, pattern in (
        (
            f"{CORE}/simulator/dispatch.rs",
            "prepare_cuda_f32",
            r"PlanReadback::NoReadback,\s+gate_fusion,\s+\)\?;[\s\S]+"
            r"let state = runtime::prepare_cuda_f32\(\s+plan\.circuit\(\)\.n_qubits\(\),\s+"
            r"re,\s+im,\s+plan\.circuit\(\)\.gates\(\),\s+plan\.cuda_fused_operations\(\),\s+"
            r"\)\?;\s+let host = plan\.into_host\(\);\s+"
            r"Ok\(PreparedState::new_cuda\(host, state, accounting\)\)",
        ),
        (
            f"{CORE}/simulator/runtime.rs",
            "prepare_cuda_f32",
            r"\.prepare_f32\(cuda::CudaF32ExecutionRequest \{\s+n_qubits,\s+real,\s+imag,"
            r"\s+gates,\s+fused_operations,\s+\}\)",
        ),
        (CUDA, "prepare_f32", r"\{\s+self\.execute_to_device\(request\)\s+\}"),
    ):
        _one(_slice(root / file, name), pattern, "prepared CUDA device-only handoff")
    # These other operands are not normalized: the active-module digests
    # also cover the enclosing callers, attributes, handles and readback.
    for file, caller in (
        (METAL, "launch_general_pauli_expectation_contributions"),
        (CUDA_LAUNCH, "launch_general_pauli_expectation_contributions"),
    ):
        body = _slice(root / file, caller)
        unpack, lohi = (
            (
                r"let flip_lanes = logical_lanes\(flip_mask\);\s+"
                r"let parity_lanes = logical_lanes\(parity_mask\);",
                r"flip_lanes\.low,\s+flip_lanes\.high,\s+parity_lanes\.low,\s+parity_lanes\.high,",
            )
            if file == METAL
            else (
                r"let \(flip_mask_low, flip_mask_high\) = logical_lanes_u64\(flip_mask\);\s+"
                r"let \(parity_mask_low, parity_mask_high\) = logical_lanes_u64\(parity_mask\);",
                r"flip_mask_low,\s+flip_mask_high,\s+parity_mask_low,\s+parity_mask_high,",
            )
        )
        _one(body, unpack, "prepared general mask split")
        _one(
            body,
            r"general_pauli_expectation_contributions_kernel::launch_unchecked\([\w\s().,]+?"
            r"BufferArg::from_raw_parts\(re_handle\.clone\(\), len\),\s+"
            r"BufferArg::from_raw_parts\(im_handle\.clone\(\), len\),\s+"
            r"BufferArg::from_raw_parts\(contributions_handle\.clone\(\), len\),\s+"
            + lohi
            + r"\s+y_count_mod_four,\s+len,",
            "prepared general both original planes and ordered mask lanes",
        )
    for file, pattern in (
        (
            METAL,
            r"prepared_pairwise_expectations\(\s+self,\s+&masks,\s+"
            '"prepared General Pauli expectations",'
            r"\s+\|&\(flip_mask, parity_mask, y_count_mod_four\)\| \{\s+"
            r"reduce_general_pauli_expectation_pairwise\(\s+&self\.client,\s+&self\.re_handle,"
            r"\s+&self\.im_handle,\s+flip_mask,\s+parity_mask,\s+y_count_mod_four,\s+self\.len,",
        ),
        (
            METAL,
            r"launch_general_pauli_expectation_contributions\(\s+client,\s+re_handle,\s+im_handle,"
            r"\s+&contributions_handle,\s+flip_mask,\s+parity_mask,\s+y_count_mod_four,\s+len,",
        ),
        (
            CUDA,
            r"prepared_pairwise_expectations\(self, &masks, "
            r'"prepared CUDA General Pauli expectations"\)',
        ),
        (
            CUDA,
            r"fn from\(\(flip_mask, parity_mask, y_count_mod_four\): "
            r"\(u64, u64, usize\)\) -> Self \{"
            r"\s+Self::General \{\s+flip_mask,\s+parity_mask,\s+y_count_mod_four,\s+\}\s+\}",
        ),
        (
            KERNEL,
            r"fn restore_logical_index\(low: u32, high: u32\) -> usize \{\s+"
            r"\(\(low as u64\) \| \(\(high as u64\) << 32\)\) as usize\s+\}",
        ),
    ):
        _one(
            (root / file).read_text(encoding="utf-8"),
            pattern,
            "prepared general original source role",
        )


def _check(root: Path, *, defer_owner: bool = False) -> str:
    definitions = []
    seen = set()
    for line in (HERE / "sources.sha256").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        expected, file, kind = line.split()
        mode = "@active-module" if file in ACTIVE_MODULES else "*"
        if file in seen or kind != mode:
            raise ValueError(f"unexpected prepared egress source entry: {file}:{kind}")
        seen.add(file)
        # The batch gate checks this whole file after the typed owner proof.
        if defer_owner and file == "python/qulomb_quri/estimator.py":
            continue
        if mode == "@active-module":
            data, leaves = _active_module(root, file)
        else:
            data, leaves = (root / file).read_bytes(), []
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"changed reviewed prepared egress: {file}:{kind}")
        definitions += leaves
    if missing := ACTIVE_MODULES.keys() - seen:
        raise ValueError(f"missing active prepared egress source: {min(missing)}")
    # These parts were whole-source checked above; also identify the exact
    # active typed role rather than treating a pinned file alone as the law.
    for name, file, pattern in (
        (
            "metal slot order and original owner",
            METAL,
            r"for z_qubits in z_qubit_terms \{\s+"
            r"masks\.push\(z_qubit_parity_mask\(n_qubits, z_qubits, true\)\?\);\s*\}\s+"
            r'prepared_pairwise_expectations\(self, &masks, "prepared Z expectations", '
            r"\|mask\| \{\s+"
            r"reduce_z_expectation_pairwise\(\s+&self\.client,\s+&self\.re_handle,"
            r"\s+&self\.im_handle,\s+\*mask,\s+self\.len,",
        ),
        (
            "metal single original mask",
            METAL,
            r"masks\.push\(z_qubit_parity_mask\(n_qubits, z_qubits, true\)\?\);\s+"
            r'prepared_pairwise_expectations\(self, &masks, "prepared expectation scalar", '
            r"\|mask\| \{\s+"
            r"reduce_z_expectation_pairwise\(\s+&self\.client,\s+&self\.re_handle,"
            r"\s+&self\.im_handle,\s+\*mask,\s+self\.len,",
        ),
        (
            "cuda single original mask",
            CUDA,
            r"let mask = z_qubit_parity_mask\(n_qubits, z_qubits, true\)\?;\s+"
            r"prepared_pairwise_expectations\(self, &\[mask\], "
            r'"prepared CUDA expectation scalar"\)',
        ),
        (
            "cuda multiple original masks",
            CUDA,
            r"z_qubit_terms\s*\.iter\(\)\s*\.map\(\|z_qubits\| "
            r"z_qubit_parity_mask\(n_qubits, z_qubits, true\)\)"
            r"\s*\.collect::<Result<Vec<_>, _>>\(\)\?;\s+"
            r'prepared_pairwise_expectations\(self, &masks, "prepared CUDA Z expectations"\)',
        ),
        ("cuda original Z variant", CUDA, r"Self::Z\(mask\)\s+\}\s+\}"),
        (
            "cuda Z reaches same owner",
            CUDA,
            r"CudaReductionTerm::Z\(parity_mask\) => kernels::launch_z_expectation_contributions\("
            r"\s+&state\.context,\s+&state\.buffers\.real,\s+&state\.buffers\.imag,"
            r"\s+contributions_handle,\s+parity_mask,\s+state\.len,",
        ),
        (
            "cuda full-width split",
            CUDA_LAUNCH,
            r"fn logical_lanes_u64\(value: u64\) -> \(u32, u32\) \{\s+"
            r"\(value as u32, \(value >> 32\) as u32\)\s*\}",
        ),
        (
            "metal full-width split",
            f"{CORE}/simulator/metal/resource.rs",
            r"fn logical_lanes\(value: u64\) -> LogicalIndexLanes \{\s+"
            r"LogicalIndexLanes::from_u64\(value\)\s*\}",
        ),
        (
            "shared Metal lane constructor",
            f"{CORE}/statevector.rs",
            r"fn from_u64\(value: u64\) -> Self \{\s+"
            r"Self \{\s*low: value as u32,\s*high: \(value >> 32\) as u32,?\s*\}\s*\}",
        ),
        (
            "kernel basis split",
            KERNEL,
            r"parity_sign_lanes\(\s+index_u64 as u32,\s+\(index_u64 >> 32\) as u32,"
            r"\s+parity_mask_low,\s+parity_mask_high,",
        ),
        ("logical mask width", f"{CORE}/statevector.rs", r"Ok\(1u64 << qubit\)"),
    ):
        if file not in seen:
            raise ValueError(f"missing retained Z role source: {file}")
        _one((root / file).read_text(encoding="utf-8"), pattern, name)
    _general_callers(root)
    return "\n".join((_weighted(root / EXECUTION), _contractions(root / CORE), *definitions))


def _resource_probe(root: Path) -> str:
    # The driver uses the exact deterministic bodies behind a Rust-only seam.
    source = (HERE / "resource_probe.rs.in").read_text(encoding="utf-8")
    items = [
        (f"{CORE}/statevector.rs", "try_reserve_vec"),
        (f"{CORE}/simulator/metal/resource.rs", "checked_aligned_bytes"),
        (f"{CORE}/simulator/metal/resource.rs", "preflight_allocation"),
        (f"{CORE}/simulator/runtime/cuda/resource.rs", "catch_resource_stage"),
        (CUDA, "decode_f32_readback"),
    ]
    return source.replace("ACTUAL_FUNCTIONS", "\n".join(_slice(root / f, n) for f, n in items))


if __name__ == "__main__":
    try:
        root = Path(sys.argv[1])
        projections = _check(root, defer_owner=sys.argv[2:] == ["--quri-batch"])
        print(_resource_probe(root) if sys.argv[2:] == ["resource-probe"] else projections)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
