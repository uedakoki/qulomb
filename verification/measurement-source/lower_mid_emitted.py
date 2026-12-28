"""Check matching projection, comparison and result transport in offline emissions."""

import hashlib
import re
import sys
from pathlib import Path

from lower_mid_measurement import _operand


def _msl_projection(text: str, width: int, kernel: str) -> int:
    word = f"uint{width}_t"
    if kernel == "prob":
        acc, cursor, count, descriptor = "v111", "v112", "v101", "v13"
        basis = "*v108"
        _match_groups(
            rf"\*v108 = v3;[\s\S]+?{word} const v36 = \*v108;\s*"
            r"bool const v37 = v36 < v100;\s*return v37;",
            text,
        )
        _match_groups(
            rf"{word} const v87 = \*v108;\s*{word} const v88 = 1;\s*"
            rf"{word} const v89 = v87 \+ v88;\s*\*v108 = v89;",
            text,
        )
        result = rf"{word} const v66 = \*{acc};\s*bool const v67 = v66 == v28;\s*if\(v67\)"
        _match_groups(rf"{word} const v28 = v136 % v102;", text)
        info, width_slot, count_slot = "v96", "v100", "v101"
    else:
        acc, cursor, count, descriptor = "v146", "v147", "v139", "v17"
        basis = "v31"
        _match_groups(
            rf"{word} const v30 = v171 / v138;\s*{word} const v31 = v171 % v138;[\s\S]+?"
            rf"device uint32_t const\* const v36 = &v9\[v30\];\s*"
            rf"uint32_t const v37 = \*v36;\s*{word} const v38 = {word}\(v37\);",
            text,
        )
        result = rf"{word} const v65 = \*{acc};\s*bool const v66 = v65 != v38;\s*if\(v66\)"
        info, width_slot, count_slot = "v134", "v138", "v139"
    _match_groups(
        rf"{word} const {width_slot} = info_{info}\.scalars_usize\[2\];\s*"
        rf"{word} const {count_slot} = info_{info}\.scalars_usize\[3\];",
        text,
    )
    _match_groups(rf"{word} const v3 = 0;", text)
    # Bind descriptor, cursor, basis and accumulator by def-use, including
    # initial values, the loop back-edge and the consumed result.
    fields = _match(
        rf"\*{acc} = v3;\s*{word} {cursor}_store;\s*"
        rf"thread {word} \* {cursor} = &{cursor}_store;\*{cursor} = v3;\s*"
        rf"while\(\[&\]\{{\s*{word} const v45 = \*{cursor};\s*"
        rf"bool const v46 = v45 < {count};\s*return v46;\s*\}}\(\)\) \{{\s*"
        rf"{word} const v50 = \*{cursor};\s*"
        rf"device uint32_t const\* const v52 = &{descriptor}\[v50\];\s*"
        rf"uint32_t const v53 = \*v52;\s*{word} const v54 = {word}\(v53\);\s*"
        + (rf"{word} const v55 = \*v108;\s*" if kernel == "prob" else "")
        + rf"{word} const (?P<extracted>v\d+) = {'v55' if kernel == 'prob' else basis} >> v54;\s*"
        rf"{word} const (?P<bit>v\d+) = (?P<mask>\d+);\s*"
        rf"{word} const (?P<masked>v\d+) = (?P=extracted) & (?P=bit);\s*"
        rf"{word} const (?P<shifted>v\d+) = (?P=masked) << v50;\s*"
        rf"{word} const (?P<old>v\d+) = \*{acc};\s*"
        rf"{word} const (?P<new>v\d+) = (?P=old) \| (?P=shifted);\s*"
        rf"\*{acc} = (?P=new);\s*{word} const (?P<next>v\d+) = v50 \+ (?P=bit);\s*"
        rf"\*{cursor} = (?P=next);\s*\}}\s*{result}",
        text,
    )
    return int(fields["mask"])


def _llvm_projection(text: str, width: int, kernel: str) -> int:
    word = f"i{width}"
    # Kernel instruction IDs at the (reviewed) state geometry/metadata seams;
    # the loop's own SSA values are captured and referenced below instead.
    if kernel == "prob":
        width_ptr, state_len, count_ptr, count, basis, outcome, index, divisor = (
            ("v215", "v216", "v219", "v220", "v284", "v234", "v200", "v233")
            if width == 32
            else ("v219", "v220", "v222", "v223", "v283", "v236", "v207", "v235")
        )
        after, before, back, exit_loop, descriptor = 10, 9, 8, 16, 3
        info, predicate, yes, no = 4, "eq", 11, 12
        _match_groups(
            rf"%{basis} = phi {word} \[ 0, %then_block5v1 \], "
            rf"\[ %v276, %if_merge_block17v1 \]\s*%v\d+ = icmp ult {word} %{basis}, %{state_len}",
            text,
        )
        _match_groups(rf"%v276 = add {word} %{basis}, 1", text)
        _match_groups(rf"%{outcome} = urem {word} %{index}, %{divisor}", text)
    else:
        width_ptr, state_len, count_ptr, count, basis, outcome, index, divisor = (
            ("v248", "v249", "v252", "v253", "v263", "v267", "v233", "v262")
            if width == 32
            else ("v252", "v253", "v255", "v256", "v266", "v270", "v240", "v265")
        )
        after, before, back, exit_loop, descriptor = 8, 7, 5, 15, 4
        info, predicate, yes, no = 5, "ne", 9, 10
        _match_groups(
            rf"%{basis} = urem {word} %{index}, %{divisor}\s*%v\d+ = mul {word} .+\s*"
            + (r"%v265 = zext i32 %v260 to i64\s*" if width == 32 else "")
            + rf"(?P<ptr>%v\d+) = getelementptr inbounds nuw i32, ptr addrspace\(1\) %2, i64 "
            rf"%{'v265' if width == 32 else 'v263'}\s*"
            + (
                rf"%{outcome} = load i32, ptr addrspace\(1\) (?P=ptr), align 4"
                if width == 32
                else rf"(?P<raw>%v\d+) = load i32, ptr addrspace\(1\) (?P=ptr), align 4\s*"
                rf"%{outcome} = zext i32 (?P=raw) to i64"
            ),
            text,
        )
    align = width // 8
    _match_groups(
        rf"%{width_ptr} = getelementptr inbounds nuw {word}, ptr %{info}, i64 2\s*"
        rf"%{state_len} = load {word}, ptr %{width_ptr}, align {align}\s*"
        rf"%{count_ptr} = getelementptr inbounds nuw {word}, ptr %{info}, i64 3\s*"
        rf"%{count} = load {word}, ptr %{count_ptr}, align {align}",
        text,
    )
    offset_cast = r"(?P<offset>%v\d+) = zext i32 (?P=cursor) to i64\s*" if width == 32 else ""
    shift_source = "loaded" if width == 32 else "target"
    target_cast = r"(?P<target>%v\d+) = zext i32 (?P=loaded) to i64\s*" if width == 64 else ""
    return int(
        _match(
            rf"before_block{before}v1:[^\n]*\n\s*"
            rf"(?P<cursor>%v\d+) = phi {word} \[ 0, %(?:after|then)_block{back}v1 \], "
            rf"\[ (?P<next>%v\d+), %after_block{after}v1 \]\s*"
            rf"(?P<acc>%v\d+) = phi {word} \[ 0, %(?:after|then)_block{back}v1 \], "
            rf"\[ (?P<new>%v\d+), %after_block{after}v1 \]\s*"
            rf"(?P<active>%v\d+) = icmp ult {word} (?P=cursor), %{count}\s*"
            rf"br i1 (?P=active), label %after_block{after}v1, label %while_exit_block{exit_loop}v1"
            rf"\s*after_block{after}v1:[^\n]*\n\s*"
            + offset_cast
            + rf"(?P<ptr>%v\d+) = getelementptr inbounds nuw i32, ptr addrspace\(1\) "
            rf"%{descriptor}, i64 (?P={'offset' if width == 32 else 'cursor'})\s*"
            r"(?P<loaded>%v\d+) = load i32, ptr addrspace\(1\) (?P=ptr), align 4\s*"
            + target_cast
            + rf"(?P<extracted>%v\d+) = lshr {word} %{basis}, (?P={shift_source})\s*"
            rf"(?P<masked>%v\d+) = and {word} (?P=extracted), (?P<mask>\d+)\s*"
            rf"(?P<shifted>%v\d+) = shl {word} (?P=masked), (?P=cursor)\s*"
            rf"(?P=new) = or {word} (?P=acc), (?P=shifted)\s*"
            rf"(?P=next) = add {word} (?P=cursor), 1\s*br label %before_block{before}v1\s*"
            rf"while_exit_block{exit_loop}v1:[^\n]*\n\s*"
            rf"(?P<taken>%v\d+) = icmp {predicate} {word} (?P=acc), %{outcome}\s*"
            rf"br i1 (?P=taken), label %then_block{yes}v1, label %else_block{no}v1",
            text,
        )["mask"]
    )


def _projection(text: str, fmt: str, width: int, kernel: str) -> int:
    return (_msl_projection if fmt == "msl" else _llvm_projection)(text, width, kernel)


def _match(pattern: str, text: str) -> re.Match[str]:
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError(f"missing/ambiguous generated branch: {pattern}")
    return matches[0]


def _match_groups(pattern: str, text: str) -> tuple[str, ...]:
    return _match(pattern, text).groups()


def _msl_cross(source: str, width: int) -> str:
    word = f"uint{width}_t"
    _match_groups(r"float const v38 = 0;", source)
    _match_groups(
        r"float v401_store;\s*thread float \* v401 = &v401_store;\*v401 = v38;\s*"
        r"if\(v88\) \{\s*float const v221 = \*v400;\s*float const v222 = \*v390;\s*"
        r"float const v223 = v221 \* v222;\s*\*v401 = v223;\s*\}\s*"
        r"float v402_store;\s*thread float \* v402 = &v402_store;\*v402 = v38;",
        source,
    )
    return _match_groups(
        rf"{word} v403_store;\s*thread {word} \* v403 = &v403_store;\*v403 = v3;\s*"
        r"bool const v230 = false;\s*bool v404_store;\s*"
        r"thread bool \* v404 = &v404_store;\*v404 = v230;\s*"
        rf"{word} v405_store;\s*thread {word} \* v405 = &v405_store;\*v405 = v3;\s*"
        rf"while\(\[&\]\{{\s*{word} const v236 = \*v405;\s*"
        r"bool const v237 = v236 < v377;\s*return v237;\s*\}\(\)\) \{\s*"
        rf"{word} const v239 = \*v405;\s*{word} const v240 = v37 \+ v239;\s*"
        r"device float const\* const v244 = &v1\[v240\];\s*float const v245 = \*v244;\s*"
        r"bool const v247 = v245 > v38;\s*bool const v440 = true;\s*if\(v247\) \{\s*"
        r"float const v252 = \*v402;\s*float const v253 = v252 \+ v245;\s*\*v402 = v253;\s*"
        r"bool const v254 = \*v404;\s*bool const v255 = !v254;\s*"
        r"float const v256 = \*v401;\s*float const v257 = \*v402;\s*"
        r"bool const v258 = v256 (<|<=) v257;\s*bool const v259 = v255 && v258;\s*"
        r"if\(v259\) \{\s*\*v403 = v239;\s*\*v404 = v440;\s*\}\s*\}\s*"
        r"bool const v262 = \*v404;\s*if\(v262\) \{\s*\*v405 = v377;\s*\}\s*else \{\s*"
        rf"{word} const v264 = 1;\s*{word} const v265 = v239 \+ v264;\s*\*v405 = v265;\s*\}}\s*\}}",
        source,
    )[0]


def _llvm_cross(source: str, width: int) -> str:
    word = f"i{width}"
    # Identify total/threshold and the shared loop operands at the lowering
    # seam; tie the comparison to both inputs and its live branch below.
    valid, uniform, total, prefix, found, selected, slot, base, limit = (
        ("v568", "v790", "v794", "v788", "v783", "v786", "v780", "v533", "v509")
        if width == 32
        else ("v564", "v779", "v783", "v777", "v772", "v775", "v769", "v532", "v513")
    )
    (threshold,) = _match_groups(
        rf"br i1 %{valid}, label %then_block19v1, label %else_block20v1\s*"
        r"then_block19v1:[^\n]*\n\s*"
        rf"(?P<product>%v\d+) = fmul contract float %{uniform}, %{total}\s*"
        r"br label %if_merge_block49v1\s*else_block20v1:[^\n]*\n\s*"
        r"br label %if_merge_block49v1\s*if_merge_block49v1:[^\n]*\n\s*"
        r"(?P<threshold>%v\d+) = phi float \[ 0.000000e\+00, %else_block20v1 \], "
        r"\[ (?P=product), %then_block19v1 \]\s*br label %before_block21v1",
        source,
    )[1:]
    groups = _match(
        r"before_block21v1:[^\n]*\n\s*"
        rf"%{slot} = phi {word} \[ 0, %if_merge_block49v1 \], "
        r"\[ (?P<slotNext>%v\d+), %if_merge_block53v1 \]\s*"
        rf"%{found} = phi i1 \[ false, %if_merge_block49v1 \], "
        r"\[ (?P<foundNext>%v\d+), %if_merge_block53v1 \]\s*"
        rf"%{selected} = phi {word} \[ 0, %if_merge_block49v1 \], "
        r"\[ (?P<selectedNext>%v\d+), %if_merge_block53v1 \]\s*"
        rf"%{prefix} = phi float \[ 0.000000e\+00, %if_merge_block49v1 \], "
        r"\[ (?P<prefixNext>%v\d+), %if_merge_block53v1 \]\s*"
        rf"(?P<active>%v\d+) = icmp ult {word} %{slot}, %{limit}\s*"
        r"br i1 (?P=active), label %after_block22v1, label %while_exit_block50v1\s*"
        r"after_block22v1:[^\n]*\n\s*"
        rf"(?P<index>%v\d+) = add {word} %{base}, %{slot}\s*"
        + (r"(?P<offset>%v\d+) = zext i32 (?P=index) to i64\s*" if width == 32 else "")
        + rf"(?P<buf>%v\d+) = getelementptr inbounds nuw float, ptr addrspace\(1\) "
        rf"%0, i64 (?P={'offset' if width == 32 else 'index'})\s*"
        r"(?P<bin>%v\d+) = load float, ptr addrspace\(1\) (?P=buf), align 4\s*"
        r"(?P<positive>%v\d+) = fcmp ogt float (?P=bin), 0.000000e\+00\s*"
        r"br i1 (?P=positive), label %then_block23v1, label %else_block24v1\s*"
        r"then_block23v1:[^\n]*\n\s*"
        rf"(?P<updated>%v\d+) = fadd contract float %{prefix}, (?P=bin)\s*"
        rf"(?P<available>%v\d+) = xor i1 %{found}, true\s*"
        rf"(?P<crossing>%v\d+) = fcmp (?P<cmp>olt|ole) float {threshold}, (?P=updated)\s*"
        r"(?P<choose>%v\d+) = and i1 (?P=available), (?P=crossing)\s*"
        r"br i1 (?P=choose), label %then_block25v1, label %else_block26v1\s*"
        r"then_block25v1:[^\n]*\n\s*br label %if_merge_block52v1\s*"
        r"else_block26v1:[^\n]*\n\s*br label %if_merge_block52v1\s*"
        r"if_merge_block52v1:[^\n]*\n\s*"
        rf"(?P<chooseFound>%v\d+) = phi i1 \[ %{found}, %else_block26v1 \], "
        r"\[ true, %then_block25v1 \]\s*"
        rf"(?P<chooseIndex>%v\d+) = phi {word} \[ %{selected}, %else_block26v1 \], "
        rf"\[ %{slot}, %then_block25v1 \]\s*br label %if_merge_block51v1\s*"
        r"else_block24v1:[^\n]*\n\s*br label %if_merge_block51v1\s*"
        r"if_merge_block51v1:[^\n]*\n\s*"
        rf"(?P=foundNext) = phi i1 \[ %{found}, %else_block24v1 \], "
        r"\[ (?P=chooseFound), %if_merge_block52v1 \]\s*"
        rf"(?P=selectedNext) = phi {word} \[ %{selected}, %else_block24v1 \], "
        r"\[ (?P=chooseIndex), %if_merge_block52v1 \]\s*"
        rf"(?P=prefixNext) = phi float \[ %{prefix}, %else_block24v1 \], "
        r"\[ (?P=updated), %if_merge_block52v1 \]\s*"
        r"br i1 (?P=foundNext), label %then_block27v1, label %else_block28v1\s*"
        r"then_block27v1:[^\n]*\n\s*br label %if_merge_block53v1\s*"
        r"else_block28v1:[^\n]*\n\s*"
        rf"(?P<advance>%v\d+) = add {word} %{slot}, 1\s*br label %if_merge_block53v1\s*"
        r"if_merge_block53v1:[^\n]*\n\s*"
        rf"(?P=slotNext) = phi {word} \[ (?P=advance), %else_block28v1 \], "
        rf"\[ %{limit}, %then_block27v1 \]\s*br label %before_block21v1",
        source,
    )
    return groups["cmp"]


def _select(source: str, fmt: str, width: int) -> tuple[str, int]:
    if fmt == "msl":
        compare = _msl_cross(source, width)
        result = _operand(
            rf"uint{width}_t const v312 = \*v403;\s*uint(\d+)_t const v313 = uint\d+_t"
            r"\(v312\);\s*device uint32_t \* const v317 = &v5\[v433\];\s*\*v317 = v313;",
            source,
        )
        return compare, int(result)
    predicate = _llvm_cross(source, width)
    body = source.split("\nif_merge_block57v1:", 1)[1].split("\nbefore_block37v1:", 1)[0]
    if width == 64:
        storage = _match(
            r"(?P<stored>%v\d+) = trunc i64 %v775 to i(?P<bits>\d+)\s+"
            r"(?P<output>%v\d+) = getelementptr inbounds nuw i32, "
            r"ptr addrspace\(1\) %1, i64 %v500\s+"
            r"store i(?P=bits) (?P=stored), ptr addrspace\(1\) (?P=output), align 4",
            body,
        )["bits"]
    else:
        storage = _match(
            r"(?P<shot>%v\d+) = zext i32 %v493 to i64\s+"
            r"(?P<output>%v\d+) = getelementptr inbounds nuw i32, ptr addrspace\(1\) "
            r"%1, i64 (?P=shot)\s+"
            r"store i(?P<bits>\d+) %v786, ptr addrspace\(1\) (?P=output), align 4",
            body,
        )["bits"]
    return ("<" if predicate == "olt" else "<="), int(storage)


def _scale(source: str, fmt: str) -> tuple[str, str]:
    if fmt == "msl":
        a, b = _match_groups(
            r"float const v102 = \*v101;\s*float const v103 = (v102|v114) \* v96;"
            r"\s*\*v101 = v103;[\s\S]*?float const v114 = \*v113;"
            r"\s*float const v115 = (v102|v114) \* v96;\s*\*v113 = v115;",
            source,
        )
        names = {"v102": "_re", "v114": "_im"}
        return names[a], names[b]
    ptr_a, re, a, ptr_b, im, b = _match_groups(
        r"(%v\d+) = getelementptr inbounds nuw float, ptr addrspace\(1\) %0, i64 %v\d+\s*"
        r"(%v\d+) = load float, ptr addrspace\(1\) \1, align 4\s*"
        r"(%v\d+) = fmul contract float %v\d+, %v304\s*"
        r"store float \3, ptr addrspace\(1\) \1, align 4\s*"
        r"(?:%v\d+ = zext i32 %v\d+ to i64\s+)?"
        r"(%v\d+) = getelementptr inbounds nuw float, ptr addrspace\(1\) %1, i64 %v\d+\s*"
        r"(%v\d+) = load float, ptr addrspace\(1\) \4, align 4\s*"
        r"(%v\d+) = fmul contract float %v\d+, %v304\s*"
        r"store float \6, ptr addrspace\(1\) \4, align 4",
        source,
    )
    del ptr_a, ptr_b
    names = {re: "_re", im: "_im"}
    a_in = _operand(rf"{a} = fmul contract float (%v\d+), %v304", source)
    b_in = _operand(rf"{b} = fmul contract float (%v\d+), %v304", source)
    return names[a_in], names[b_in]


def _literal_slice(code: str, source: str) -> None:
    _match_groups(r"\s+".join(map(re.escape, code.split())), source)


def _msl_global_id(source: str, width: int, delta: int) -> None:
    word = f"uint{width}_t"

    # The compiler may permute MSL builtin declarations; identify by
    # annotation without weakening the use-site/flattening checks.
    def builtin(name: str, ty: str) -> str:
        return _match_groups(rf"{ty} const {name}_v(\d+) \[\[{name}\]\]", source)[0]

    position = builtin("threadgroup_position_in_grid", "uint3")
    groups = builtin("threadgroups_per_grid", "uint3")
    local = builtin("thread_index_in_threadgroup", "uint32_t")

    def axis(name: str, arg: str, index: int, use: int) -> str:
        return _match_groups(
            rf"uint32_t const v(\d+) = {name}_v{arg}\[{index}\];\s*"
            rf"{word} const v{use} = {word}\(v\1\);",
            source,
        )[0]

    z = axis("threadgroup_position_in_grid", position, 2, 412 + delta)
    ny = axis("threadgroups_per_grid", groups, 1, 414 + delta)
    nx = axis("threadgroups_per_grid", groups, 0, 417 + delta)
    y = axis("threadgroup_position_in_grid", position, 1, 420 + delta)
    x = axis("threadgroup_position_in_grid", position, 0, 426 + delta)
    _literal_slice(
        f"""
        uint32_t const v{z} = threadgroup_position_in_grid_v{position}[2];
        {word} const v{412 + delta} = {word}(v{z});
        uint32_t const v{ny} = threadgroups_per_grid_v{groups}[1];
        {word} const v{414 + delta} = {word}(v{ny});
        {word} const v{415 + delta} = v{412 + delta} * v{414 + delta};
        uint32_t const v{nx} = threadgroups_per_grid_v{groups}[0];
        {word} const v{417 + delta} = {word}(v{nx});
        {word} const v{418 + delta} = v{415 + delta} * v{417 + delta};
        uint32_t const v{y} = threadgroup_position_in_grid_v{position}[1];
        {word} const v{420 + delta} = {word}(v{y});
        {word} const v{423 + delta} = v{420 + delta} * v{417 + delta};
        {word} const v{424 + delta} = v{418 + delta} + v{423 + delta};
        uint32_t const v{x} = threadgroup_position_in_grid_v{position}[0];
        {word} const v{426 + delta} = {word}(v{x});
        {word} const v{427 + delta} = v{424 + delta} + v{426 + delta};
        {word} const v{435 + delta} = 32;
        {word} const v{430 + delta} = v{427 + delta} * v{435 + delta};
        {word} const v{432 + delta} = {word}(thread_index_in_threadgroup_v{local});
        {word} const v{433 + delta} = v{430 + delta} + v{432 + delta};
    """,
        source,
    )


def _msl_shot_origin(source: str, width: int) -> None:
    word = f"uint{width}_t"
    _match_groups(
        r"\[\[kernel\]\] void measurement_sample_write_kernel_\w+\([^\n]*"
        r"constant info_st const\* const v372,",
        source,
    )
    _literal_slice(
        f"""
        struct info_st {{
        {word} scalars_usize[4]; uint32_t scalars_u32[4];{word} static_meta[6];
        }};
    """,
        source,
    )
    _literal_slice("constant info_st& info_v373 = *v372;", source)
    _msl_global_id(source, width, 0)
    _literal_slice(
        """
        uint32_t const v105 = uint32_t(v433);
        uint32_t const v106 = v381 + v105;
    """,
        source,
    )


def _llvm_shot_origin(source: str, width: int) -> None:
    size = 56 if width == 32 else 96
    _match_groups(
        rf"define ptx_kernel void @measurement_sample_write_kernel_\w+\([^\n]+"
        rf"ptr noalias readonly byval\(\[{size} x i8\]\) align 8 %6\)",
        source,
    )
    regs = ("tid.x", "tid.y", "tid.z", "ctaid.x", "ctaid.y", "ctaid.z", "nctaid.x", "nctaid.y")
    for reg, builtin in enumerate(regs, 379):
        _literal_slice(f"%v{reg} = call i32 @llvm.nvvm.read.ptx.sreg.{builtin}()", source)
    _literal_slice(
        """
        %v479 = mul i32 %v380, 32
        %v480 = add i32 %v379, %v479
        %v482 = mul i32 %v381, 32
        %v484 = mul i32 %v482, 1
        %v485 = add i32 %v480, %v484
    """,
        source,
    )
    if width == 32:
        _literal_slice(
            """
            %v486 = mul i32 %v384, %v385
            %v487 = mul i32 %v486, %v386
            %v488 = mul i32 %v383, %v385
            %v489 = add i32 %v487, %v488
            %v490 = add i32 %v489, %v382
            %v492 = mul i32 %v490, 32
            %v493 = add i32 %v492, %v485
        """,
            source,
        )
        _literal_slice("%v583 = add i32 %v525, %v493", source)
    else:
        _literal_slice(
            """
            %v486 = zext i32 %v384 to i64
            %v487 = zext i32 %v385 to i64
            %v488 = mul i64 %v486, %v487
            %v489 = zext i32 %v386 to i64
            %v490 = mul i64 %v488, %v489
            %v491 = zext i32 %v383 to i64
            %v492 = zext i32 %v385 to i64
            %v493 = mul i64 %v491, %v492
            %v494 = add i64 %v490, %v493
            %v495 = zext i32 %v382 to i64
            %v496 = add i64 %v494, %v495
            %v498 = mul i64 %v496, 32
            %v499 = zext i32 %v485 to i64
            %v500 = add i64 %v498, %v499
        """,
            source,
        )
        _literal_slice(
            """
            %v577 = trunc i64 %v500 to i32
            %v578 = add i32 %v525, %v577
        """,
            source,
        )


def _stream(source: str, name: str, fmt: str, width: int) -> list[str]:
    if fmt == "msl":
        _msl_shot_origin(source, width)
        raw = "v201"
        _match_groups(
            r"uint32_t const v379 = info_v373.scalars_u32\[0\];\s*uint32_t const "
            r"v380 = info_v373.scalars_u32\[1\];\s*uint32_t const "
            r"v381 = info_v373.scalars_u32\[2\];\s*uint32_t const "
            r"v382 = info_v373.scalars_u32\[3\];",
            source,
        )
        block = source.split("uint32_t const v106 = v381 + v105;", 1)[1].split(
            "uint32_t const v202", 1
        )[0]
        _literal_slice(
            f"""
            uint32_t const v202 = 8; uint32_t const v203 = {raw} >> v202;
        """,
            source,
        )
        _literal_slice(f"uint32_t const v207 = 255; uint32_t const v208 = {raw} & v207;", source)
        names = {"v379": "lo", "v380": "hi", "v106": "shot", "v382": "ordinal"}
        op = {"^": "^^^", ">>": ">>>", "*": "*"}
        statements = (
            _match_groups(r"uint32_t const (v\d+) = (.*);", stmt)
            for stmt in block.strip().splitlines()
        )
    else:
        _llvm_shot_origin(source, width)
        start, finish, raw, mask = (
            ("v585", "v657", "v655", "v661") if width == 32 else ("v580", "v652", "v650", "v656")
        )
        left, middle, position, right = (
            ("v517", "v521", "v583", "v529") if width == 32 else ("v519", "v522", "v578", "v528")
        )
        for slot, address, lane in zip(
            range(4 if width == 32 else 8, 8 if width == 32 else 12),
            ("v516", "v520", "v524", "v528") if width == 32 else ("v518", "v521", "v524", "v527"),
            (left, middle, "v525", right),
            strict=True,
        ):
            _match_groups(
                rf"%{address} = getelementptr inbounds nuw i32, ptr %6, i64 {slot}\s*"
                rf"%{lane} = load i32, ptr %{address}, align 4",
                source,
            )
        _literal_slice(f"%{finish} = lshr i32 %{raw}, 8", source)
        _literal_slice(f"%{mask} = and i32 %{raw}, 255", source)
        names = {left: "lo", middle: "hi", position: "shot", right: "ordinal"}
        op = {"xor": "^^^", "lshr": ">>>", "mul": "*"}
        block = f"{start} = " + source.split(f"%{start} = ", 1)[1].split(f"  %{finish} = ", 1)[0]
        statements = (
            _match_groups(r"^%?(v\d+) = (\w+) i32 (%v\d+), (%v\d+|[-]?\d+)$", s.strip())
            for s in block.strip().splitlines()
        )
    lines = [f"def {name}Stream (lo hi shot ordinal : BitVec 32) : BitVec 32 :="]

    def word(token: str) -> str:
        if token.lstrip("-").isdigit():
            return str(int(token) % 2**32)
        return names[token.lstrip("%")]

    for statement in statements:
        if fmt == "msl":
            dst, rhs = statement
            if rhs.isdecimal():
                expr = rhs
            else:
                left, opcode, right = rhs.split()
                b = word(right) + (".toNat" if opcode == ">>" else "")
                expr = f"{word(left)} {op[opcode]} {b}"
        else:
            dst, opcode, left, right = statement
            b = f"({word(right)} : BitVec 32).toNat" if opcode == "lshr" else word(right)
            expr = f"{word(left)} {op[opcode]} {b}"
        lines.append(f"  let {dst} : BitVec 32 := {expr}")
        names[dst] = dst
    # Read the producer used by both draw halves, not the last textual
    # temporary in the hash block (which could be a dead calculation).
    if raw not in names:
        raise ValueError("missing/ambiguous generated branch: live hash result")
    lines.append(f"  {names[raw]}")
    return lines


def _llvm_transport_body(text: str, leaf: str, wide: bool) -> str:
    """Replace the verified result transport only, preserving live endpoints."""
    body = text.split("\nentry_block2v1:", 1)[1].split("\n}", 1)[0]
    if leaf == "select":
        if wide:
            block = """
              %v744 = trunc i64 %v796 to i32
              %v746 = mul i64 %v514, 2
              %v747 = getelementptr inbounds nuw i32, ptr addrspace(1) %1, i64 %v746
              store i32 %v744, ptr addrspace(1) %v747, align 4
              %v749 = lshr i64 %v796, 32
              %v750 = trunc i64 %v749 to i32
              %v752 = add i64 %v746, 1
              %v753 = getelementptr inbounds nuw i32, ptr addrspace(1) %1, i64 %v752
              store i32 %v750, ptr addrspace(1) %v753, align 4
            """
            replacement = "OUTCOME_WRITE %v796 %v514"
        else:
            block = """
              %v730 = trunc i64 %v775 to i32
              %v731 = getelementptr inbounds nuw i32, ptr addrspace(1) %1, i64 %v500
              store i32 %v730, ptr addrspace(1) %v731, align 4
            """
            replacement = "OUTCOME_WRITE %v775 %v500"
    elif wide:
        block = """
          %v285 = mul i64 %v279, 2
          %v286 = getelementptr inbounds nuw i32, ptr addrspace(1) %2, i64 %v285
          %v287 = load i32, ptr addrspace(1) %v286, align 4
          %v288 = zext i32 %v287 to i64
          %v290 = add i64 %v285, 1
          %v291 = getelementptr inbounds nuw i32, ptr addrspace(1) %2, i64 %v290
          %v292 = load i32, ptr addrspace(1) %v291, align 4
          %v293 = zext i32 %v292 to i64
          %v295 = shl i64 %v293, 32
          %v296 = or i64 %v288, %v295
        """
        replacement = "%v296 = OUTCOME_READ %v279"
    else:
        block = """
          %v268 = getelementptr inbounds nuw i32, ptr addrspace(1) %2, i64 %v263
          %v269 = load i32, ptr addrspace(1) %v268, align 4
          %v270 = zext i32 %v269 to i64
        """
        replacement = "%v270 = OUTCOME_READ %v263"
    match = _match(r"\s+".join(map(re.escape, block.split())), body)
    body = body[: match.start()] + replacement + body[match.end() :]
    # Renumber names, not dataflow: every linked operand retains identity,
    # and every other instruction, label, type and literal must still match.
    names: dict[str, int] = {}
    return re.sub(
        r"%(?:v|inv_return_flag_v)\d+",
        lambda item: f"%tmp{names.setdefault(item[0], len(names))}",
        body,
    )


def _wide_emission(directory: Path) -> None:
    for leaf in ("select", "collapse"):
        narrow = directory / f"mid-{leaf}-U64"
        wide = directory / f"mid-{leaf}-U64-wide"
        _match(
            r"address_type: U64,\s*cube_dim: Dim3 \{\s*x: 32,\s*y: 1,\s*z: 1,\s*\},"
            r"\s*mode: Unchecked,\s*info: \w+ \{\s*wide_outcome: true,",
            wide.with_suffix(".meta").read_text(),
        )
        _match(r"wide_outcome: false,", narrow.with_suffix(".meta").read_text())
        if _llvm_transport_body(narrow.with_suffix(".ll").read_text(), leaf, False) != (
            _llvm_transport_body(wide.with_suffix(".ll").read_text(), leaf, True)
        ):
            raise ValueError(f"missing/ambiguous generated branch: wide {leaf} changed non-wire IR")

    # Check the MSL-specialized value path. The CDF's live chosen
    # descriptor feeds both words and the classical bit extraction.
    msl_select = (directory / "mid-select-U64-wide.msl").read_text()
    msl_collapse = (directory / "mid-collapse-U64-wide.msl").read_text()
    _msl_global_id(msl_select, 64, 14)
    _msl_global_id(msl_collapse, 64, -246)
    _literal_slice(
        """
        uint64_t const v152 = info_v150.scalars_usize[0];
        uint64_t const v153 = info_v150.scalars_usize[1];
        uint64_t const v154 = info_v150.scalars_usize[2];
        uint64_t const v155 = info_v150.scalars_usize[3];
        """,
        msl_collapse,
    )
    _literal_slice(
        """
        constant info_st& info_v387 = *v386;
        bool inv_return_flag_v403_store = true;
        thread bool * inv_return_flag_v403 = &inv_return_flag_v403_store;uint64_t const v3 = 0;
        uint64_t const v389 = info_v387.scalars_usize[0];
        uint64_t const v390 = info_v387.scalars_usize[1];
        uint64_t const v391 = info_v387.scalars_usize[2];
        """,
        msl_select,
    )
    _literal_slice(
        """
        bool const v34 = v447 >= v389;
        if(v34) {
        bool const v35 = false;
        *inv_return_flag_v403 = v35;
        }
        bool const v36 = *inv_return_flag_v403;
        if(v36) {
        uint64_t const v37 = v447 * v391;
        """,
        msl_select,
    )
    _literal_slice(
        """
        constant info_st& info_v150 = *v149;
        bool inv_return_flag_v161_store = true;
        thread bool * inv_return_flag_v161 = &inv_return_flag_v161_store;uint64_t const v3 = 0;
        """,
        msl_collapse,
    )
    _literal_slice(
        """
        uint64_t const v26 = v152 * v154;
        bool const v27 = v187 >= v26;
        if(v27) {
        bool const v28 = false;
        *inv_return_flag_v161 = v28;
        }
        bool const v29 = *inv_return_flag_v161;
        if(v29) {
        uint64_t const v30 = v187 / v154;
        """,
        msl_collapse,
    )
    _literal_slice("device uint32_t * const v5 [[buffer(1)]]", msl_select)
    _literal_slice(
        """
        uint64_t const v239 = *v419;
        uint64_t const v240 = v37 + v239;
        device float const* const v244 = &v1[v240];
        float const v245 = *v244;
        bool const v247 = v245 > v38;
        bool const v454 = true;
        if(v247) {
        float const v252 = *v416;
        float const v253 = v252 + v245;
        *v416 = v253;
        bool const v254 = *v418;
        bool const v255 = !v254;
        float const v256 = *v415;
        float const v257 = *v416;
        bool const v258 = v256 < v257;
        bool const v259 = v255 && v258;
        if(v259) {
        *v417 = v239;
        *v418 = v454;
        }
        """,
        msl_select,
    )
    _literal_slice(
        """
        uint64_t const v312 = *v417;
        uint64_t const v313 = uint64_t(v312);
        uint32_t const v314 = uint32_t(v313);
        uint64_t const v315 = 2;
        uint64_t const v316 = v447 * v315;
        device uint32_t * const v320 = &v5[v316];
        *v320 = v314;
        uint64_t const v321 = 32;
        uint64_t const v322 = v313 >> v321;
        uint32_t const v323 = uint32_t(v322);
        uint64_t const v326 = 1;
        uint64_t const v327 = v316 + v326;
        device uint32_t * const v331 = &v5[v327];
        *v331 = v323;
        """,
        msl_select,
    )
    _literal_slice("uint64_t const v366 = *v417; uint64_t const v368 = v366 >> v341;", msl_select)
    _literal_slice("device uint32_t const* const v9 [[buffer(2)]]", msl_collapse)
    _literal_slice("device uint32_t const* const v17 [[buffer(4)]]", msl_collapse)
    _literal_slice(
        """
        uint64_t const v30 = v187 / v154;
        uint64_t const v31 = v187 % v154;
        uint64_t const v32 = v30 * v153;
        uint64_t const v33 = 2;
        uint64_t const v34 = v30 * v33;
        device uint32_t const* const v38 = &v9[v34];
        uint32_t const v39 = *v38;
        uint64_t const v40 = uint64_t(v39);
        uint64_t const v43 = 1;
        uint64_t const v44 = v34 + v43;
        device uint32_t const* const v48 = &v9[v44];
        uint32_t const v49 = *v48;
        uint64_t const v50 = uint64_t(v49);
        uint64_t const v51 = 32;
        uint64_t const v52 = v50 << v51;
        uint64_t const v53 = v40 | v52;
        uint64_t const v54 = uint64_t(v53);
        uint64_t v162_store;
        thread uint64_t * v162 = &v162_store;*v162 = v3;
        uint64_t v163_store;
        thread uint64_t * v163 = &v163_store;*v163 = v3;
        while([&]{
        uint64_t const v61 = *v163;
        bool const v62 = v61 < v155;
        return v62;
        }()) {
        uint64_t const v66 = *v163;
        device uint32_t const* const v68 = &v17[v66];
        uint32_t const v69 = *v68;
        uint64_t const v70 = uint64_t(v69);
        uint64_t const v71 = v31 >> v70;
        uint64_t const v73 = v71 & v43;
        uint64_t const v75 = v73 << v66;
        uint64_t const v76 = *v162;
        uint64_t const v77 = v76 | v75;
        *v162 = v77;
        uint64_t const v80 = v66 + v43;
        *v163 = v80;
        }
        uint64_t const v81 = *v162;
        bool const v82 = v81 != v54;
        if(v82) {
        """,
        msl_collapse,
    )
    _literal_slice(
        """
        uint64_t const v96 = v43 << v155;
        uint64_t const v97 = v30 * v96;
        uint64_t const v98 = v97 + v54;
        device float const* const v102 = &v13[v98];
        float const v103 = *v102;
        """,
        msl_collapse,
    )

    select = (directory / "mid-select-U64-wide.ptx").read_text()
    collapse_bytes = (directory / "mid-collapse-U64-wide.ptx").read_bytes()
    collapse = collapse_bytes.decode("ascii")
    _literal_slice(
        """
        selp.b64 %rd32, %rd64, %rd63, %p2;
        selp.b64 %rd33, %rd32, %rd64, %p25;
        selp.b64 %rd64, %rd33, %rd64, %p24;
        """,
        select,
    )
    _match(r"ld.param.b64\s+%rd14, \[measurement_sample_write_kernel_\w+_param_1\];", select)
    _literal_slice(
        """
        shl.b64 %rd38, %rd1, 3;
        add.s64 %rd39, %rd14, %rd38;
        st.global.b32 [%rd39], %rd64;
        shr.u64 %rd40, %rd64, 32;
        st.global.b32 [%rd39+4], %rd40;
        """,
        select,
    )
    _match(
        r"ld.param.b64\s+%rd23, \[measurement_collapse_kernel_\w+_param_5\];\s*"
        r"ld.param.b64\s+%rd2, \[measurement_collapse_kernel_\w+_param_5\+16\];",
        collapse,
    )
    _literal_slice(
        "mul.lo.s64 %rd24, %rd2, %rd23; setp.ge.u64 %p1, %rd1, %rd24; @%p1 bra $L__BB0_16;",
        collapse,
    )
    _literal_slice("$L__BB0_16: ret;", collapse)
    # LLVM's emitted PTX takes the i32 unsigned div shortcut only
    # when both index and divisor have zero high bits. At state_len
    # 2^33 even index 1 must use div.u64.
    _literal_slice(
        """
        max.u64 %rd5, %rd2, 1;
        or.b64 %rd25, %rd1, %rd5;
        and.b64 %rd26, %rd25, -4294967296;
        setp.ne.b64 %p2, %rd26, 0;
        @!%p2 bra $L__BB0_2;
        div.u64 %rd69, %rd1, %rd5;
        bra.uni $L__BB0_4;
        $L__BB0_2:
        cvt.u32.u64 %r8, %rd5;
        cvt.u32.u64 %r9, %rd1;
        div.u32 %r10, %r9, %r8;
        cvt.u64.u32 %rd69, %r10;
        $L__BB0_4:
        """,
        collapse,
    )
    _match(r"ld.param.b64\s+%rd12, \[measurement_collapse_kernel_\w+_param_2\];", collapse)
    _literal_slice(
        """
        shl.b64 %rd28, %rd69, 3;
        add.s64 %rd29, %rd12, %rd28;
        ld.global.nc.b32 %rd30, [%rd29];
        ld.global.nc.b32 %rd31, [%rd29+4];
        shl.b64 %rd32, %rd31, 32;
        or.b64 %rd8, %rd32, %rd30;
        """,
        collapse,
    )
    _literal_slice("setp.eq.b64 %p8, %rd74, %rd8; @!%p8 bra $L__BB0_12;", collapse)
    _literal_slice(
        "shl.b64 %rd59, %rd8, 2; add.s64 %rd60, %rd58, %rd59; ld.global.nc.b32 %r1, [%rd60];",
        collapse,
    )
    # Exact reviewed output: the selected slices alone do not bind the
    # unrolled projection and its remainder descriptor loads.
    if hashlib.sha256(collapse_bytes).hexdigest() != (
        "68a0b5947abdbac5e768f9b88897632a8e01965f3b49f68d4be0ce568a46b5a3"
    ):
        raise ValueError("missing/ambiguous generated branch: unreviewed wide collapse PTX")


def _lean(directory: Path) -> str:
    out = ["import MidMeasurementSource", "", "namespace MidMeasurement"]
    for fmt in ("msl", "ll"):
        for width in (32, 64):
            name = f"{fmt}{width}"

            def read(leaf: str, fmt: str = fmt, width: int = width) -> str:
                return (directory / f"mid-{leaf}-U{width}.{fmt}").read_text()

            for leaf in ("prob", "select", "collapse"):
                metadata = read(leaf, "meta")
                _match_groups(
                    rf"address_type: U{width},\s*cube_dim: Dim3 \{{\s*x: 32,\s*y: 1,\s*z: 1,\s*\}},"
                    r"\s*mode: Unchecked,",
                    metadata,
                )
            p = _projection(read("prob"), fmt, width, "prob")
            c = _projection(read("collapse"), fmt, width, "collapse")
            comp, storage = _select(read("select"), fmt, width)
            a, b = _scale(read("collapse"), fmt)
            out.extend(_stream(read("select"), name, fmt, width))
            out.extend(
                (
                    f"def {name}Partition (basis target : Nat) := (basis >>> target) &&& {p}",
                    f"def {name}Collapse (basis target : Nat) := (basis >>> target) &&& {c}",
                    f"def {name}Crossing (t bound : Rat) := decide (t {comp} bound)",
                    f"def {name}Result (i : Nat) := (BitVec.ofNat {storage} i).toNat",
                    f"def {name}Scale (_re _im scale : Rat) := ({a} * scale, {b} * scale)",
                    f"theorem {name}Matches :",
                    f"    {name}Partition = sourcePartition ∧ {name}Collapse = sourceCollapseBit ∧",
                    f"      {name}Crossing = sourceCrossing ∧ {name}Result = sourceSelected ∧",
                    f"      {name}Scale = sourceScale ∧ {name}Stream = sourceStream :=",
                    "  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩",
                    f"theorem {name}SeedGrid : SeedGrid {name}Stream :=",
                    f"  source_seed_grid_count_of_eq {name}Stream {name}Matches.2.2.2.2.2",
                    f"#print axioms {name}Matches",
                    f"#print axioms {name}SeedGrid",
                )
            )
    out.append("end MidMeasurement")
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "--wide":
        _wide_emission(Path(sys.argv[1]))
    else:
        print(_lean(Path(sys.argv[1])))
