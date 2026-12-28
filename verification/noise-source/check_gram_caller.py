"""Check precisely the actual Gram caller wiring in the pinned Charon LLBC.

The Rust traversal and IEEE arithmetic use separate verification layers. This
checker protects the connection: what the callback reads, its cast and sign,
the two accumulator lanes, what dimensions each traversal receives, and where
the predicate's result is returned. Initial request validation is separate.
"""

import re
import sys
from pathlib import Path

PREFIX = "qulomb_core::simulator::density::validate_kraus_channel_values"


def _body(llbc: str, depth: int | None) -> str:
    functions = re.split(r"^// Full name: ", llbc, flags=re.M)
    matches = []
    for function in functions:
        identity = function.split("\n", 1)[0]
        if depth is None:
            if identity != PREFIX:
                continue
        else:
            if not identity.startswith(PREFIX) or not identity.endswith("::call_mut"):
                continue
            if "::{impl FnMut<" not in identity or not identity.endswith("}::call_mut"):
                continue
            if identity.split("::{impl FnMut<", 1)[0].count("::{closure}") != depth:
                continue
            if "TraitClause0" in identity:  # not an alias or nested shim
                continue
        code = function.split("\n{\n", 1)[1].split("\n}", 1)[0]
        matches.append(code)
    [code] = matches
    return code


def relevant(code: str) -> str:
    """Keep effects and control; only Charon annotations/declarations are omitted."""
    kept = []
    for line in code.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"let (?:mut )?[a-zA-Z0-9_]+: .+; // .+", line):
            continue
        if re.fullmatch(r"(?:↳⚡ )?(?:storage_live|storage_dead|fake_read)\(.+\)", line):
            continue
        if re.fullmatch(r"unwind_continue|unwind_terminate\(in_cleanup\)", line):
            continue
        # Pinned printed regions are arbitrary numbering; field indices are not.
        kept.append(re.sub(r"'[0-9]+", "'r", line))
    return "\n".join(kept)


def _exact(name: str, code: str, spec: str) -> None:
    # Preserve all variable flow/destination identities, but accept harmless
    # relabeling of unnamed locals. Closure field numbers stay intact.
    def normalized(x: str) -> str:
        ids = {}
        return re.sub(
            r"(?<!\.)\b_[2-9][0-9]*\b|(?<!\.)\b_1[0-9]+\b",
            lambda m: "$" + str(ids.setdefault(m[0], len(ids))),
            x.strip(),
        )

    if normalized(code) != normalized(spec):
        raise ValueError(f"unrecognized live instructions in Gram {name}")


def _single(regex: str, code: str) -> str:
    [value] = re.findall(regex, code, flags=re.M | re.S)
    return value


def _check(llbc: str) -> None:
    original = relevant(_body(llbc, None))
    outer = relevant(_body(llbc, 0))
    term = relevant(_body(llbc, 1))

    # Outer call: after the prescan, both dimensions are the same checked
    # matrix dimension. The returned typed Result is the caller's own.
    passed = _single(
        r"(^match precision \{\nPrecision::F32 => \{\ntolerance = const .+?\n"
        r"_0 = try_each_gram_pair[^\n]+\n.*?^return)(?=\n},\nOption::Some => \{)",
        original,
    )
    entered = PASSED.replace("@OUTER_CLOSURE@", PREFIX + "::{closure}")
    passed = re.sub(r"= try_each_gram_pair<.*?\]\(", "= try_each_gram_pair(", passed)
    _exact("entry call", passed, entered)

    # Compare the entire closure, including the error propagation between
    # traversal and the predicate. No unchecked gap may return success.
    closure = re.sub(r"= try_each_gram_pair<.*?\]\(", "= try_each_gram_pair(", outer)
    closure = re.sub(
        r"&\{impl FnMut.*::call_mut::\{promoted_const\} with_metadata\(const 67usize\)",
        "&INVALID_TP_DIAGNOSTIC",
        closure,
    )
    _exact(
        "entry closure",
        closure,
        ENTRY.replace("@TERM_CLOSURE@", PREFIX + "::{closure}::{closure}"),
    )
    if llbc.count("Kraus operators must be trace-preserving at the requested precision") != 1:
        raise ValueError("missing or ambiguous Gram validation diagnostic")

    _exact("term payload", term, TERM)


PASSED = """match precision {
Precision::F32 => {
tolerance = const 1.0000000000000001E-5f64
},
Precision::F64 => {
tolerance = const 1.0E-10f64
},
}
_107 = copy matrix_dimension
_108 = copy matrix_dimension
_112 = &operator_count
_113 = &matrix_dimension
_114 = &mut value
_115 = &precision
_116 = &tolerance
_111 = @OUTER_CLOSURE@ { _0: move _112, _1: move _113, _2: move _114, _3: move _115, _4: move _116 }
_110 = &mut _111
_109 = &two-phase-mut (*_110)
_0 = try_each_gram_pair(move _107, move _108, move _109)
↳⚡ conditional_drop[{built_in impl Destruct for F}::drop_glue<'r>] value
conditional_drop[{built_in impl Destruct for F}::drop_glue<'r>] value
return"""

ENTRY = """row = noretag move tupled_args.0
column = noretag move tupled_args.1
real_sum = impl_Default_for_CompensatedSum::default()
imaginary_sum = impl_Default_for_CompensatedSum::default()
_9 = copy (*(*_1)._0)
_10 = copy (*(*_1)._1)
_14 = &mut (*(*_1)._2)
_15 = &row
_16 = &column
_17 = &(*(*_1)._3)
_18 = &mut real_sum
_19 = &mut imaginary_sum
_13 = @TERM_CLOSURE@ { _0: move _14, _1: move _15, _2: move _16, _3: move _17, _4: move _18,\
 _5: move _19 }
_12 = &mut _13
_11 = &two-phase-mut (*_12)
_8 = try_each_gram_pair(move _9, move _10, move _11)
_7 = branch<(), CoreError>(move _8)
↳⚡ conditional_drop[impl_Destruct_for_Result::drop_glue<'r, (), CoreError>] _8
match _7 {
ControlFlow::Continue => {
},
ControlFlow::Break => {
residual = move (_7 as variant ControlFlow::Break)._0
_21 = move residual
_0 = from_residual<(), CoreError, CoreError>[impl_From_for_T<CoreError>](move _21)
↳⚡ conditional_drop[impl_Destruct_for_Result::drop_glue<'r, !, CoreError>] _21
conditional_drop[impl_Destruct_for_Result::drop_glue<'r, !, CoreError>] residual
conditional_drop[impl_Destruct_for_ControlFlow::drop_glue<'r, Result<!, CoreError>, ()>] _7
conditional_drop[impl_Destruct_for_Result::drop_glue<'r, !, CoreError>] residual
↳⚡ conditional_drop[impl_Destruct_for_ControlFlow::drop_glue<'r, Result<!, CoreError>, ()>] _7
conditional_drop[impl_Destruct_for_ControlFlow::drop_glue<'r, Result<!, CoreError>, ()>] _7
return
},
}
val = copy (_7 as variant ControlFlow::Continue)._0
conditional_drop[impl_Destruct_for_ControlFlow::drop_glue<'r, Result<!, CoreError>, ()>] _7
_25 = move real_sum
_24 = finish(move _25)
_27 = move imaginary_sum
_26 = finish(move _27)
_29 = copy row
_30 = copy column
_28 = move _29 == move _30
_31 = copy (*(*_1)._4)
_23 = gram_entry_is_accepted(move _24, move _26, move _28, move _31)
if move _23 {
_32 = ()
_0 = Result::Ok { _0: move _32 }
} else {
_34 = &INVALID_TP_DIAGNOSTIC
_33 = CoreError::InvalidInput { _0: move _34 }
_0 = Result::Err { _0: move _33 }
conditional_drop[impl_Destruct_for_CoreError::drop_glue<'r>] _33
}
return"""

TERM = """operator = noretag move tupled_args.0
inner = noretag move tupled_args.1
_8 = &mut (*(*_1)._0)
_10 = copy operator
_11 = copy inner
_12 = copy (*(*_1)._1)
_9 = (move _10, move _11, move _12)
_7 = TraitClause0::call_mut<'r>(move _8, move _9)
left_re_5 = copy _7.0
left_im_6 = copy _7.1
_16 = &mut (*(*_1)._0)
_18 = copy operator
_19 = copy inner
_20 = copy (*(*_1)._2)
_17 = (move _18, move _19, move _20)
_15 = TraitClause0::call_mut<'r>(move _16, move _17)
right_re_13 = copy _15.0
right_im_14 = copy _15.1
_ = (*(*_1)._3)
match (*(*_1)._3) {
Precision::F32 => {
_28 = copy left_re_5
_27 = cast<f32>(move _28)
_26 = impl_From_f32_for_f64::from(move _27)
_31 = copy left_im_6
_30 = cast<f32>(move _31)
_29 = impl_From_f32_for_f64::from(move _30)
_34 = copy right_re_13
_33 = cast<f32>(move _34)
_32 = impl_From_f32_for_f64::from(move _33)
_37 = copy right_im_14
_36 = cast<f32>(move _37)
_35 = impl_From_f32_for_f64::from(move _36)
_25 = (move _26, move _29, move _32, move _35)
},
Precision::F64 => {
_38 = copy left_re_5
_39 = copy left_im_6
_40 = copy right_re_13
_41 = copy right_im_14
_25 = (move _38, move _39, move _40, move _41)
},
}
left_re_21 = copy _25.0
left_im_22 = copy _25.1
right_re_23 = copy _25.2
right_im_24 = copy _25.3
_46 = copy left_re_21
_48 = copy left_im_22
_47 = wrap.-(move _48)
_45 = (move _46, move _47)
_50 = copy right_re_23
_51 = copy right_im_24
_49 = (move _50, move _51)
_44 = complex_mul_f64(move _45, move _49)
real = copy _44.0
imaginary = copy _44.1
_53 = &two-phase-mut (*(*_1)._4)
_54 = copy real
_52 = add<'r>(move _53, move _54)
_56 = &two-phase-mut (*(*_1)._5)
_57 = copy imaginary
_55 = add<'r>(move _56, move _57)
_58 = ()
_0 = Result::Ok { _0: move _58 }
return"""

if __name__ == "__main__":
    _check(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(
        "Native Gram: dimensions, ordered payload, precision/sign, accumulator and "
        "predicate/typed result."
    )
