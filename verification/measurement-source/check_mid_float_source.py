"""Audit live numerical slices for the conditional MidFloat proof.

This is an exact, whitespace-insensitive operand/control check of selected
emitted blocks, not a parser, an IEEE emulator, or a device execution.
The existing midpoint audit checks the ordered projection and chosen index.
"""

from __future__ import annotations

import argparse
import re as regex
from collections.abc import Callable
from pathlib import Path


def _require(text: str, code: str) -> None:
    if text.count(_compact(code)) != 1:
        raise ValueError(f"missing or ambiguous numerical slice: {code.strip().splitlines()[0]}")


def _compact(text: str) -> str:
    return " ".join(text.split())


def _rust(text: str) -> None:
    text = _compact(text)
    _require(
        text,
        """
        let mut basis = 0usize; let mut sum = 0.0; while basis < state_len {
    """,
    )
    _require(
        text,
        """
        if projected == outcome {
            let re = state_re[row + basis]; let im = state_im[row + basis];
            sum = sum + re * re + im * im;
        }
        basis = basis + 1usize;
        }
        probabilities[index] = sum;
    """,
    )
    _require(
        text,
        """
        total = total + p; i = i + 1usize; }
        let total_valid = total > 0.0 && total - total == 0.0;
        if !total_valid && status[shot] == 0u32 { status[shot] = 5u32; }
    """,
    )
    _require(
        text,
        """
        let mut uniform = (random >> 8u32) as f32 * 0.000_000_059_604_645
            + (random & 0xffu32) as f32 * 0.000_000_000_232_830_64;
        if uniform >= 1.0 { uniform = 0.999_999_94; }
        let mut threshold = 0.0;
        if total_valid { threshold = uniform * total; }
    """,
    )
    _require(
        text,
        """
        if projected != selected {
            state_re[row + basis] = 0.0; state_im[row + basis] = 0.0;
        } else {
        let norm = probabilities[shot * (1usize << target_count) + selected];
        if norm > 0.0 && norm - norm == 0.0 {
            let scale = 1.0 / norm.sqrt();
            state_re[row + basis] = state_re[row + basis] * scale;
            state_im[row + basis] = state_im[row + basis] * scale;
        } else { state_re[row + basis] = 0.0; state_im[row + basis] = 0.0; }
    """,
    )


def _metal_prob(text: str, width: int) -> None:
    i = f"uint{width}_t"
    _require(
        text,
        f"""
        {i} v108_store;
        thread {i} * v108 = &v108_store;*v108 = v3;
        float const v33 = 0;
        float v109_store;
        thread float * v109 = &v109_store;*v109 = v33;
        while([&]{{
        {i} const v36 = *v108;
        bool const v37 = v36 < v100;
    """,
    )
    _require(
        text,
        f"""
        if(v67) {{
        {i} const v68 = *v108;
        {i} const v69 = v29 + v68;
        device float const* const v73 = &v1[v69];
        float const v74 = *v73;
        device float const* const v80 = &v5[v69];
        float const v81 = *v80;
        float const v83 = *v109;
        float const v139 = fma(v74, v74, v83);
        float const v140 = fma(v81, v81, v139);
        *v109 = v140;
        }}
        {i} const v87 = *v108;
        {i} const v88 = 1;
        {i} const v89 = v87 + v88;
        *v108 = v89;
        }}
        device float * const v93 = &v9[v136];
        float const v94 = *v109;
        *v93 = v94;
    """,
    )


def _metal_collapse(text: str, width: int) -> None:
    i = f"uint{width}_t"
    _require(
        text,
        f"""
        if(v66) {{
        {i} const v67 = v32 + v31;
        device float * const v71 = &v1[v67];
        float const v72 = 0;
        *v71 = v72;
        device float * const v77 = &v5[v67];
        *v77 = v72;
        }}
        else {{
        {i} const v79 = 1;
        {i} const v80 = v79 << v139;
        {i} const v81 = v30 * v80;
        {i} const v82 = v81 + v38;
        device float const* const v86 = &v13[v82];
        float const v87 = *v86;
        float const v88 = 0;
        bool const v89 = v87 > v88;
        if(v89) {{
        float const v94 = sqrt(v87);float const v95 = 1;
        float const v96 = v95 / v94;
        {i} const v97 = v32 + v31;
        device float * const v101 = &v1[v97];
        float const v102 = *v101;
        float const v103 = v102 * v96;
        *v101 = v103;
        device float * const v113 = &v5[v97];
        float const v114 = *v113;
        float const v115 = v114 * v96;
        *v113 = v115;
        }}
        else {{
        {i} const v121 = v32 + v31;
        device float * const v125 = &v1[v121];
        *v125 = v88;
        device float * const v131 = &v5[v121];
        *v131 = v88;
        }}
    """,
    )


def _metal_select(text: str, width: int) -> None:
    i = f"uint{width}_t"
    _require(
        text,
        f"""
        {i} const v37 = v433 * v377; float const v38 = 0;
        float v390_store; thread float * v390 = &v390_store;*v390 = v38;
        {i} v391_store; thread {i} * v391 = &v391_store;*v391 = v3;
        while([&]{{
        {i} const v44 = *v391; bool const v45 = v44 < v377; return v45;
        }}()) {{
        {i} const v47 = *v391; {i} const v48 = v37 + v47;
        device float const* const v52 = &v1[v48]; float const v53 = *v52;
    """,
    )
    _require(
        text,
        f"""
        float const v75 = *v390; float const v76 = v75 + v53; *v390 = v76;
        {i} const v77 = *v391; {i} const v78 = 1; {i} const v79 = v77 + v78; *v391 = v79;
        }}
        float const v80 = *v390; bool const v82 = v80 > v38;
        float const v85 = v80 - v80; bool const v87 = v85 == v38;
        bool const v88 = v82 && v87; bool const v89 = !v88;
        bool v394_store; thread bool * v394 = &v394_store;if(v89) {{
        device uint32_t * const v93 = &v13[v433];
        uint32_t const v94 = *v93; uint32_t const v95 = 0; bool const v96 = v94 == v95;
        *v394 = v96;
        }} else {{ bool const v98 = false; *v394 = v98; }}
        bool const v99 = *v394;
        if(v99) {{
            device uint32_t * const v103 = &v13[v433];
            uint32_t const v104 = 5; *v103 = v104;
        }}
    """,
    )
    _require(
        text,
        """
        uint32_t const v202 = 8; uint32_t const v203 = v201 >> v202;
        float const v204 = float(v203); float const v205 = 5.960464480e-08;
        uint32_t const v207 = 255; uint32_t const v208 = v201 & v207;
        float const v209 = float(v208); float const v210 = 2.328306440e-10;
        float const v211 = v209 * v210; float const v442 = fma(v204, v205, v211);
        float v400_store; thread float * v400 = &v400_store;*v400 = v442;
        float const v214 = *v400; float const v215 = 1;
        bool const v216 = v214 >= v215;
        if(v216) { float const v217 = 0.99999994; *v400 = v217; }
        float v401_store; thread float * v401 = &v401_store;*v401 = v38;
        if(v88) { float const v221 = *v400; float const v222 = *v390;
        float const v223 = v221 * v222; *v401 = v223; }
    """,
    )


def _llvm_prob(text: str, width: int) -> None:
    acc, merge, basis, offset, re, real_ptr, index, store_ptr, store_offset = (
        (283, 282, 284, 264, 267, 266, 200, 278, 277)
        if width == 32
        else (282, 281, 283, 266, 268, 267, 207, 277, 207)
    )
    cast_re = f"%v265 = zext i32 %v{offset} to i64" if width == 32 else ""
    cast_im = f"%v268 = zext i32 %v{offset} to i64" if width == 32 else ""
    cast_out = f"%v277 = zext i32 %v{index} to i64" if width == 32 else ""
    row = 235 if width == 32 else 237
    _require(
        text,
        f"""
        before_block7v1:
        %v{acc} = phi float [ 0.000000e+00, %then_block5v1 ], [ %v{merge}, %if_merge_block17v1 ]
    """,
    )
    _require(
        text,
        f"""
        then_block11v1:
        %v{offset} = add i{width} %v{row}, %v{basis}
        {cast_re}
        %v{real_ptr} = getelementptr inbounds nuw float, ptr addrspace(1) %0, i64
        %v{265 if width == 32 else offset}
        %v{re} = load float, ptr addrspace(1) %v{real_ptr}, align 4
        {cast_im}
        %v269 = getelementptr inbounds nuw float, ptr addrspace(1) %1, i64
        %v{268 if width == 32 else offset}
        %v270 = load float, ptr addrspace(1) %v269, align 4
        %v272 = call float @llvm.fmuladd.f32(float %v{re}, float %v{re}, float %v{acc})
        %v273 = call float @llvm.fmuladd.f32(float %v270, float %v270, float %v272)
        br label %if_merge_block17v1
        else_block12v1: br label %if_merge_block17v1
        if_merge_block17v1:
        %v{merge} = phi float [ %v{acc}, %else_block12v1 ], [ %v273, %then_block11v1 ]
        %v276 = add i{width} %v{basis}, 1
        br label %before_block7v1
        while_exit_block15v1:
        {cast_out}
        %v{store_ptr} = getelementptr inbounds nuw float, ptr addrspace(1) %2, i64 %v{store_offset}
        store float %v{acc}, ptr addrspace(1) %v{store_ptr}, align 4
    """,
    )


def _llvm_collapse(text: str, width: int) -> None:
    factor, target_count, shot, row, basis, selected = (
        (294, 253, 260, 264, 263, 267) if width == 32 else (295, 256, 263, 267, 266, 270)
    )
    cast_norm = "%v297 = zext i32 %v296 to i64" if width == 32 else ""
    cast_re = "%v306 = zext i32 %v305 to i64" if width == 32 else ""
    cast_im = "%v310 = zext i32 %v305 to i64" if width == 32 else ""
    offset_re, offset_im, pre, qim, re, im, scaled_re, scaled_im = (
        (306, 310, 307, 311, 308, 312, 309, 313)
        if width == 32
        else (305, 305, 306, 309, 307, 310, 308, 311)
    )
    if width == 32:
        zero_addr, zero_p0, zero_p1, zero_cast0, zero_cast1 = 287, 289, 292, 288, 291
        bad_addr, bad_p0, bad_p1, bad_cast0, bad_cast1 = 314, 316, 318, 315, 317
    else:
        zero_addr, zero_p0, zero_p1, zero_cast0, zero_cast1 = 290, 291, 293, 290, 290
        bad_addr, bad_p0, bad_p1, bad_cast0, bad_cast1 = 312, 313, 314, 312, 312
    for label, dst, p0, p1, off0, off1, merge in (
        ("then_block9v1", zero_addr, zero_p0, zero_p1, zero_cast0, zero_cast1, 16),
        ("else_block12v1", bad_addr, bad_p0, bad_p1, bad_cast0, bad_cast1, 17),
    ):
        cast0 = f"%v{off0} = zext i32 %v{dst} to i64" if width == 32 else ""
        cast1 = f"%v{off1} = zext i32 %v{dst} to i64" if width == 32 else ""
        _require(
            text,
            f"""
            {label}:
            %v{dst} = add i{width} %v{row}, %v{basis}
            {cast0}
            %v{p0} = getelementptr inbounds nuw float, ptr addrspace(1) %0, i64 %v{off0}
            store float 0.000000e+00, ptr addrspace(1) %v{p0}, align 4
            {cast1}
            %v{p1} = getelementptr inbounds nuw float, ptr addrspace(1) %1, i64 %v{off1}
            store float 0.000000e+00, ptr addrspace(1) %v{p1}, align 4
            br label %if_merge_block{merge}v1
        """,
        )
    _require(
        text,
        f"""
        else_block10v1:
        %v{factor} = shl i{width} 1, %v{target_count}
        %v{factor + 1} = mul i{width} %v{shot}, %v{factor}
        %v{factor + 2} = add i{width} %v{factor + 1}, %v{selected}
        {cast_norm}
        %v298 = getelementptr inbounds nuw float, ptr addrspace(1) %3, i64 %v297
        %v299 = load float, ptr addrspace(1) %v298, align 4
        %v301 = fcmp ogt float %v299, 0.000000e+00
        br i1 %v301, label %then_block11v1, label %else_block12v1
        then_block11v1:
        %v302 = call float @llvm.sqrt.f32(float %v299)
        %v304 = fdiv float 1.000000e+00, %v302
        %v305 = add i{width} %v{row}, %v{basis}
        {cast_re}
        %v{pre} = getelementptr inbounds nuw float, ptr addrspace(1) %0, i64 %v{offset_re}
        %v{re} = load float, ptr addrspace(1) %v{pre}, align 4
        %v{scaled_re} = fmul contract float %v{re}, %v304
        store float %v{scaled_re}, ptr addrspace(1) %v{pre}, align 4
        {cast_im}
        %v{qim} = getelementptr inbounds nuw float, ptr addrspace(1) %1, i64 %v{offset_im}
        %v{im} = load float, ptr addrspace(1) %v{qim}, align 4
        %v{scaled_im} = fmul contract float %v{im}, %v304
        store float %v{scaled_im}, ptr addrspace(1) %v{qim}, align 4
        br label %if_merge_block17v1
    """,
    )


def _llvm_select(text: str, width: int) -> None:
    total, fused, left, raw, right, small, large, check, uniform = (
        (794, 560, 658, 657, 662, 664, 665, 670, 790)
        if width == 32
        else (783, 556, 653, 652, 657, 659, 660, 665, 779)
    )
    shot, index, next_index, limit, base, addr, bin_ptr, bin_value = (
        (493, 793, 563, 509, 533, 542, 544, 545)
        if width == 32
        else (500, 782, 559, 513, 532, 541, 542, 543)
    )
    cast_bin = "%v543 = zext i32 %v542 to i64" if width == 32 else ""
    _require(
        text,
        f"""
        then_block5v1: %v{base} = mul i{width} %v{shot}, %v{limit}
        br label %before_block7v1
        before_block7v1:
        %v{index} = phi i{width} [ 0, %then_block5v1 ], [ %v{next_index}, %if_merge_block45v1 ]
        %v{total} = phi float [ 0.000000e+00, %then_block5v1 ], [ %v{fused}, %if_merge_block45v1 ]
        %v{addr - 2} = icmp ult i{width} %v{index}, %v{limit}
        br i1 %v{addr - 2}, label %after_block8v1, label %while_exit_block43v1
        after_block8v1: %v{addr} = add i{width} %v{base}, %v{index}
        {cast_bin}
        %v{bin_ptr} = getelementptr inbounds nuw float, ptr addrspace(1) %0, i64
        %v{543 if width == 32 else addr}
        %v{bin_value} = load float, ptr addrspace(1) %v{bin_ptr}, align 4
    """,
    )
    _require(
        text,
        f"""
        if_merge_block45v1:
        %v{fused} = fadd contract float %v{total}, %v{bin_value}
        %v{next_index} = add i{width} %v{index}, 1
        br label %before_block7v1
    """,
    )
    valid = 568 if width == 32 else 564
    cast_read = "%v573 = zext i32 %v493 to i64" if width == 32 else ""
    cast_store = "%v580 = zext i32 %v493 to i64" if width == 32 else ""
    rptr, old, zero, latched, wptr = (
        (574, 575, 577, 791, 581) if width == 32 else (569, 570, 572, 780, 575)
    )
    _require(
        text,
        f"""
        %v{valid - 3} = fcmp ogt float %v{total}, 0.000000e+00
        %v{valid - 2} = fsub contract float %v{total}, %v{total}
        %v{valid - 1} = fcmp oeq float %v{valid - 2}, 0.000000e+00
        %v{valid} = and i1 %v{valid - 3}, %v{valid - 1}
        %v{valid + 2} = xor i1 %v{valid}, true
        br i1 %v{valid + 2}, label %then_block13v1, label %else_block14v1
        then_block13v1:
        {cast_read}
        %v{rptr} = getelementptr inbounds nuw i32, ptr addrspace(1) %3, i64
        %v{573 if width == 32 else shot}
        %v{old} = load i32, ptr addrspace(1) %v{rptr}, align 4
        %v{zero} = icmp eq i32 %v{old}, 0
        br label %if_merge_block46v1
        else_block14v1: br label %if_merge_block46v1
        if_merge_block46v1:
        %v{latched} = phi i1 [ false, %else_block14v1 ], [ %v{zero}, %then_block13v1 ]
        br i1 %v{latched}, label %then_block15v1, label %else_block16v1
        then_block15v1:
        {cast_store}
        %v{wptr} = getelementptr inbounds nuw i32, ptr addrspace(1) %3, i64
        %v{580 if width == 32 else shot}
        store i32 5, ptr addrspace(1) %v{wptr}, align 4
        br label %if_merge_block47v1
    """,
    )
    hash_value = 655 if width == 32 else 650
    _require(
        text,
        f"""
        %v{raw} = lshr i32 %v{hash_value}, 8
        %v{left} = uitofp i32 %v{raw} to float
        %v{right - 1} = and i32 %v{hash_value}, 255
        %v{right} = uitofp i32 %v{right - 1} to float
        %v{small} = fmul contract float %v{right}, f0x2F800000
        %v{large} = call float @llvm.fmuladd.f32(float %v{left}, float f0x33800000, float %v{small})
        %v{check} = fcmp oge float %v{large}, 1.000000e+00
        br i1 %v{check}, label %then_block17v1, label %else_block18v1
        then_block17v1: br label %if_merge_block48v1
        else_block18v1: br label %if_merge_block48v1
        if_merge_block48v1:
        %v{uniform} = phi float [ %v{large}, %else_block18v1 ], [ f0x3F7FFFFF, %then_block17v1 ]
    """,
    )


def _reject(check: Callable[[str], None], text: str, old: str, new: str) -> None:
    if text.count(old) != 1:
        raise ValueError(f"invalid negative mutation: {old}")
    try:
        check(text.replace(old, new))
    except ValueError as err:
        if not str(err).startswith("missing or ambiguous numerical slice:"):
            raise
    else:
        raise ValueError(f"wrong numerical operand accepted: {old} -> {new}")


def _audit(text: str, kind: str, fmt: str, width: int) -> None:
    if fmt == "ll":
        text = "\n".join(line.partition(";")[0] for line in text.splitlines())
    text = _compact(text)
    check = {
        ("prob", "msl"): _metal_prob,
        ("collapse", "msl"): _metal_collapse,
        ("select", "msl"): _metal_select,
        ("prob", "ll"): _llvm_prob,
        ("collapse", "ll"): _llvm_collapse,
        ("select", "ll"): _llvm_select,
    }[kind, fmt]
    check(text, width)

    def repeat(candidate: str) -> None:
        check(candidate, width)

    # Widths share the same structural op but have different SSA identities.
    if kind == "prob":
        if fmt == "msl":
            old, new = "fma(v81, v81, v139)", "fma(v81, v81, v83)"
        else:
            acc = 283 if width == 32 else 282
            old, new = "float %v270, float %v272)", f"float %v270, float %v{acc})"
    elif kind == "collapse":
        if fmt == "msl":
            old, new = "sqrt(v87)", "sqrt(v88)"
        else:
            old, new = "@llvm.sqrt.f32(float %v299)", "@llvm.sqrt.f32(float 1.000000e+00)"
    elif fmt == "msl":
        old, new = "v217 = 0.99999994;", "v217 = 1;"
    else:
        old, new = "[ f0x3F7FFFFF, %then_block17v1 ]", "[ f0x3F800000, %then_block17v1 ]"
    _reject(repeat, text, old, new)
    if kind == "select":
        if fmt == "msl":
            old, new = "v85 = v80 - v80;", "v85 = v38 - v38;"
        else:
            subtract, total = (566, 794) if width == 32 else (562, 783)
            old = f"%v{subtract} = fsub contract float %v{total}, %v{total}"
            new = f"%v{subtract} = fsub contract float 0.000000e+00, 0.000000e+00"
        _reject(repeat, text, old, new)


def _ptx(text: str, kind: str, width: int) -> None:
    # Capture only the floating ops needed by the PTX primitive model.
    # Their contract does not certify JIT/SASS, geometry or device execution.
    _require(text, ".target sm_89")
    if kind == "prob":
        text = regex.sub(
            r"(measurement_probabilities_kernel_)[0-9a-f]{8}(?=_param_)",
            r"\g<1>ID",
            text,
        )
        re, im, step, acc, branch, dst = (
            (76, 77, 78, 83, 12, 11) if width == 32 else (20, 21, 22, 23, 15, 54)
        )
        out_address = (
            "mul.wide.u32 %rd10, %r1, 4; add.s64 %rd11, %rd6, %rd10;"
            if width == 32
            else "shl.b64 %rd53, %rd1, 2; add.s64 %rd54, %rd16, %rd53;"
        )
        if width == 32:
            read_planes = """
                add.s32 %r75, %r79, %r6; mul.wide.u32 %rd9, %r75, 4;
                add.s64 %rd2, %rd5, %rd9; add.s64 %rd3, %rd4, %rd9;
                ld.global.nc.b32 %r76, [%rd3]; ld.global.nc.b32 %r77, [%rd2];
            """
            params = (4, 5, 6)
        else:
            read_planes = """
                add.s64 %rd51, %rd56, %rd8; shl.b64 %rd52, %rd51, 2;
                add.s64 %rd12, %rd15, %rd52; add.s64 %rd13, %rd14, %rd52;
                ld.global.nc.b32 %r20, [%rd13]; ld.global.nc.b32 %r21, [%rd12];
            """
            params = (14, 15, 16)
        for slot, dst_ptr in enumerate(params):
            _require(
                text,
                f"ld.param.b64 %rd{dst_ptr}, [measurement_probabilities_kernel_ID_param_{slot}];",
            )
        if text.count(f"mov.b32 %r{acc}, 0f00000000;") != 2:
            raise ValueError("missing or ambiguous numerical slice: zero-start probability")
        _require(
            text,
            read_planes
            + f"""
            fma.rn.f32 %r{step}, %r{re}, %r{re}, %r{acc};
            fma.rn.f32 %r{acc}, %r{im}, %r{im}, %r{step};
            bra.uni $L__BB0_{branch};
            $L__BB0_{branch + 1}: {out_address}
            st.global.b32 [%rd{dst}], %r{acc};
        """,
        )
    elif kind == "collapse":
        # The entry suffix is a codegen identifier, not a buffer index.
        text = regex.sub(r"(measurement_collapse_kernel_)[0-9a-f]{8}(?=_param_)", r"\g<1>ID", text)
        if width == 32:
            read_selected = """
                ld.param.b64 %rd3, [measurement_collapse_kernel_ID_param_2];
                ld.param.b32 %r21, [measurement_collapse_kernel_ID_param_5+4];
                max.u32 %r22, %r2, 1; div.u32 %r4, %r1, %r22;
                mul.lo.s32 %r23, %r4, %r22; sub.s32 %r5, %r1, %r23;
                mul.wide.u32 %rd6, %r4, 4; add.s64 %rd7, %rd3, %rd6;
                ld.global.nc.b32 %r7, [%rd7];
            """
            read_norm = """
                setp.eq.b32 %p7, %r87, %r7; @!%p7 bra $L__BB0_9;
                ld.param.b64 %rd4, [measurement_collapse_kernel_ID_param_3];
                shl.b32 %r75, %r4, %r3; add.s32 %r76, %r7, %r75;
                mul.wide.u32 %rd12, %r76, 4; add.s64 %rd13, %rd4, %rd12;
                ld.global.nc.b32 %r9, [%rd13];
                setp.leu.f32 %p8, %r9, 0f00000000; @%p8 bra $L__BB0_12;
            """
        else:
            read_selected = """
                shl.b64 %rd28, %rd66, 2; add.s64 %rd29, %rd12, %rd28;
                ld.global.nc.b32 %rd8, [%rd29];
            """
            _require(text, "ld.param.b64 %rd12, [measurement_collapse_kernel_ID_param_2];")
            read_norm = """
                setp.eq.b64 %p8, %rd71, %rd8; @!%p8 bra $L__BB0_12;
                ld.param.b64 %rd13, [measurement_collapse_kernel_ID_param_3];
                cvt.u32.u64 %r21, %rd3; shl.b64 %rd53, %rd66, %r21;
                shl.b64 %rd54, %rd53, 2; add.s64 %rd55, %rd13, %rd54;
                shl.b64 %rd56, %rd8, 2; add.s64 %rd57, %rd55, %rd56;
                ld.global.nc.b32 %r1, [%rd57];
                setp.leu.f32 %p9, %r1, 0f00000000; @%p9 bra $L__BB0_15;
            """
        _require(text, read_selected)
        norm, root, inv = (9, 78, 79) if width == 32 else (1, 22, 23)
        re, im, dst0, dst1 = (81, 83, 18, 19) if width == 32 else (24, 26, 64, 65)
        _require(
            text,
            read_norm + f"sqrt.rn.f32 %r{root}, %r{norm}; rcp.rn.f32 %r{inv}, %r{root};",
        )
        plane_re, plane_im, row_addr = (1, 2, 17) if width == 32 else (10, 11, 63)
        effective_basis = (
            "add.s32 %r80, %r6, %r5; mul.wide.u32 %rd17, %r80, 4;"
            if width == 32
            else "add.s64 %rd62, %rd7, %rd6; shl.b64 %rd63, %rd62, 2;"
        )
        _require(
            text,
            f"""
            ld.param.b64 %rd{plane_im}, [measurement_collapse_kernel_ID_param_1];
            ld.param.b64 %rd{plane_re}, [measurement_collapse_kernel_ID_param_0];
        """,
        )
        _require(
            text,
            f"""
            rcp.rn.f32 %r{inv}, %r{root}; {effective_basis}
            add.s64 %rd{dst0}, %rd{plane_re}, %rd{row_addr};
            ld.global.b32 %r{re}, [%rd{dst0}];
            mul.f32 %r{re + 1}, %r{inv}, %r{re};
            st.global.b32 [%rd{dst0}], %r{re + 1};
            add.s64 %rd{dst1}, %rd{plane_im}, %rd{row_addr};
            ld.global.b32 %r{im}, [%rd{dst1}];
            mul.f32 %r{im + 1}, %r{inv}, %r{im};
            st.global.b32 [%rd{dst1}], %r{im + 1};
        """,
        )
    else:
        total, delta, draw, weight, product, threshold, running, current, prefix = (
            (141, 40, 87, 88, 89, 19, 142, 91, 92)
            if width == 32
            else (112, 25, 73, 74, 75, 13, 113, 76, 77)
        )
        _require(
            text,
            f"""
            setp.leu.f32 %p19, %r{total}, 0f00000000;
            sub.f32 %r{delta}, %r{total}, %r{total};
            setp.neu.f32 %p20, %r{delta}, 0f00000000;
            or.pred %p1, %p19, %p20;
        """,
        )
        _require(
            text,
            f"""
            shr.u32 %r{draw - 5}, %r{draw - 6}, 8;
            cvt.rn.f32.u32 %r{draw - 4}, %r{draw - 5};
            and.b32 %r{draw - 3}, %r{draw - 6}, 255;
            cvt.rn.f32.u32 %r{draw - 2}, %r{draw - 3};
            mul.f32 %r{draw - 1}, %r{draw - 2}, 0f2F800000;
            fma.rn.f32 %r{draw}, %r{draw - 4}, 0f33800000, %r{draw - 1};
            setp.ge.f32 %p23, %r{draw}, 0f3F800000;
            selp.f32 %r{weight}, 0f3F7FFFFF, %r{draw}, %p23;
            mul.f32 %r{product}, %r{weight}, %r{total};
            selp.f32 %r{threshold}, 0f00000000, %r{product}, %p1;
        """,
        )
        _require(
            text,
            f"""
            setp.gt.f32 %p24, %r{current}, 0f00000000;
            add.f32 %r{prefix}, %r{running}, %r{current};
            setp.lt.f32 %p25, %r{threshold}, %r{prefix};
        """,
        )


def _wide_collapse_msl(text: str) -> None:
    # Existing width proof binds v54 to the selected value, v31 to the
    # basis, v32 to the shot row start, and both operands of v82.
    _require(text, "device float * const v1 [[buffer(0)]], device float * const v5 [[buffer(1)]]")
    _require(text, "device float const* const v13 [[buffer(3)]]")
    _require(
        text,
        """
        if(v82) {
            uint64_t const v83 = v32 + v31; device float * const v87 = &v1[v83];
            float const v88 = 0; *v87 = v88; device float * const v93 = &v5[v83]; *v93 = v88;
        } else {
            uint64_t const v96 = v43 << v155; uint64_t const v97 = v30 * v96;
            uint64_t const v98 = v97 + v54; device float const* const v102 = &v13[v98];
            float const v103 = *v102; float const v104 = 0; bool const v105 = v103 > v104;
            if(v105) {
                float const v110 = sqrt(v103);float const v111 = 1; float const v112 = v111 / v110;
                uint64_t const v113 = v32 + v31; device float * const v117 = &v1[v113];
                float const v118 = *v117; float const v119 = v118 * v112; *v117 = v119;
                device float * const v129 = &v5[v113]; float const v130 = *v129;
                float const v131 = v130 * v112; *v129 = v131;
            } else {
                uint64_t const v137 = v32 + v31;
                device float * const v141 = &v1[v137]; *v141 = v104;
                device float * const v147 = &v5[v137]; *v147 = v104;
            }
        }
        } return; }
        """,
    )


def _wide_collapse_ptx(text: str) -> None:
    # Only the audited compilation and its live operands/control, not JIT/SASS.
    text = regex.sub(r"(measurement_collapse_kernel_)[0-9a-f]{8}(?=_param_)", r"\g<1>ID", text)
    _require(text, ".target sm_89")
    _require(
        text,
        """
        ld.param.b64 %rd4, [measurement_collapse_kernel_ID_param_5+8];
        mul.lo.s64 %rd27, %rd69, %rd5; sub.s64 %rd6, %rd1, %rd27;
        """,
    )
    _require(
        text,
        """
        $L__BB0_11:
        ld.param.b64 %rd11, [measurement_collapse_kernel_ID_param_1];
        ld.param.b64 %rd10, [measurement_collapse_kernel_ID_param_0];
        mul.lo.s64 %rd7, %rd69, %rd4;
        setp.eq.b64 %p8, %rd74, %rd8; @!%p8 bra $L__BB0_12;
        ld.param.b64 %rd13, [measurement_collapse_kernel_ID_param_3];
        cvt.u32.u64 %r21, %rd3; shl.b64 %rd56, %rd69, %r21; shl.b64 %rd57, %rd56, 2;
        add.s64 %rd58, %rd13, %rd57; shl.b64 %rd59, %rd8, 2; add.s64 %rd60, %rd58, %rd59;
        ld.global.nc.b32 %r1, [%rd60]; setp.leu.f32 %p9, %r1, 0f00000000; @%p9 bra $L__BB0_15;
        sqrt.rn.f32 %r22, %r1; rcp.rn.f32 %r23, %r22;
        add.s64 %rd65, %rd7, %rd6; shl.b64 %rd66, %rd65, 2;
        add.s64 %rd67, %rd10, %rd66; ld.global.b32 %r24, [%rd67];
        mul.f32 %r25, %r23, %r24; st.global.b32 [%rd67], %r25;
        add.s64 %rd68, %rd11, %rd66; ld.global.b32 %r26, [%rd68];
        mul.f32 %r27, %r23, %r26; st.global.b32 [%rd68], %r27; bra.uni $L__BB0_16;
        $L__BB0_12:
        add.s64 %rd52, %rd7, %rd6; shl.b64 %rd53, %rd52, 2;
        add.s64 %rd54, %rd10, %rd53; st.global.b32 [%rd54], 0;
        add.s64 %rd55, %rd11, %rd53; st.global.b32 [%rd55], 0; bra.uni $L__BB0_16;
        $L__BB0_15:
        add.s64 %rd61, %rd7, %rd6; shl.b64 %rd62, %rd61, 2;
        add.s64 %rd63, %rd10, %rd62; st.global.b32 [%rd63], 0;
        add.s64 %rd64, %rd11, %rd62; st.global.b32 [%rd64], 0;
        $L__BB0_16: ret; }
        """,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("emitted", type=Path, nargs="?")
    args = parser.parse_args()
    source = _compact((args.root / "crates/qulomb-core/src/kernels/measurement.rs").read_text())
    _rust(source)
    _reject(_rust, source, "norm - norm == 0.0", "norm - norm != 0.0")
    _reject(_rust, source, "sum = sum + re * re + im * im", "sum = sum + re * re + re * im")
    print("Direct arithmetic source checked; two same-grammar negatives rejected")
    if args.emitted is None:
        return
    for width in (32, 64):
        for kind in ("prob", "collapse", "select"):
            for fmt in ("msl", "ll"):
                path = args.emitted / f"mid-{kind}-U{width}.{fmt}"
                _audit(path.read_text(), kind, fmt, width)
            ptx = _compact((args.emitted / f"mid-{kind}-U{width}.ptx").read_text())
            _ptx(ptx, kind, width)

            def check_ptx(candidate: str, kind: str = kind, width: int = width) -> None:
                _ptx(candidate, kind, width)

            if kind == "collapse":
                _reject(check_ptx, ptx, "sqrt.rn.f32", "sqrt.rn.ftz.f32")
                old, new = (
                    ("add.s32 %r76, %r7, %r75;", "add.s32 %r76, %r4, %r75;")
                    if width == 32
                    else ("shl.b64 %rd56, %rd8, 2;", "shl.b64 %rd56, %rd66, 2;")
                )
                _reject(check_ptx, ptx, old, new)
                old, new = (
                    ("add.s64 %rd19, %rd2, %rd17;", "add.s64 %rd19, %rd1, %rd17;")
                    if width == 32
                    else ("add.s64 %rd65, %rd11, %rd63;", "add.s64 %rd65, %rd10, %rd63;")
                )
                _reject(check_ptx, ptx, old, new)
            elif kind == "prob":
                old, new = (
                    ("ld.global.nc.b32 %r77, [%rd2];", "ld.global.nc.b32 %r77, [%rd3];")
                    if width == 32
                    else ("ld.global.nc.b32 %r21, [%rd12];", "ld.global.nc.b32 %r21, [%rd13];")
                )
                _reject(check_ptx, ptx, old, new)
                dst, acc, half = (11, 83, 78) if width == 32 else (54, 23, 22)
                _reject(
                    check_ptx,
                    ptx,
                    f"st.global.b32 [%rd{dst}], %r{acc};",
                    f"st.global.b32 [%rd{dst}], %r{half};",
                )
            else:
                draw = 87 if width == 32 else 73
                _reject(
                    check_ptx,
                    ptx,
                    f"setp.ge.f32 %p23, %r{draw}, 0f3F800000;",
                    f"setp.gt.f32 %p23, %r{draw}, 0f3F800000;",
                )
        print(f"U{width} probability/selection/collapse checked; fourteen negatives rejected")
    for fmt, check, original, mutant in (
        ("msl", _wide_collapse_msl, "v131 = v130 * v112;", "v131 = v118 * v112;"),
        ("ptx", _wide_collapse_ptx, "mul.f32 %r27, %r23, %r26;", "mul.f32 %r27, %r23, %r24;"),
    ):
        text = _compact((args.emitted / f"mid-collapse-U64-wide.{fmt}").read_text())
        check(text)
        _reject(check, text, original, mutant)
    print("U64-wide MSL/PTX live normalization/zero stores; phase-alias mutants rejected")


if __name__ == "__main__":
    _main()
