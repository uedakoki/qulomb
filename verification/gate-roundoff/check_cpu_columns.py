"""Tie the pinned dense loop and scratch results to the two run callbacks."""

import sys
from pathlib import Path

from lower_cpu_writes import functions


def ordered(body: str, *parts: str) -> None:
    """Require a sequence of operands in the same function."""
    for part in parts:
        _, found, body = body.partition(part)
        if not found:
            raise ValueError(part)


def check(fs: dict[str, str], w: int) -> None:
    """Check both storage routes and all three early exits."""
    gate = fs[f"apply_gate_f{w}"]
    unitary = fs[f"apply_unitary_f{w}"]
    fixed = fs[f"apply_two_qubit_matrix_f{w}"]
    ordered(
        gate,
        "unitary = &((*gate) as variant Gate::UnitaryMatrix)._0",
        "_88 = &two-phase-mut (*re)",
        "_89 = &two-phase-mut (*im)",
        f"_90 = &(*unitary)\n_0 = apply_unitary_f{w}<",
        "(move _88, move _89, move _90)\nreturn",
        "targets_16 = copy (_14 as variant Option::Some)._0.0",
        "matrix_17 = copy (_14 as variant Option::Some)._0.1",
        "_19 = &two-phase-mut (*re)",
        "_20 = &two-phase-mut (*im)",
        f"_21 = copy targets_16\n_22 = copy matrix_17\n_18 = apply_two_qubit_matrix_f{w}<",
        "(move _19, move _20, move _21, move _22)\n_23 = ()\n_0 = Result::Ok { _0: move _23 }",
    )
    ordered(
        unitary,
        "_5 = &(*unitary)\ntargets = targets<",
        "(move _5)\n_10 = &(*targets)",
        "_9 = core::slice::{[T]}::len<",
        "(move _10)\n_8 = state_len(move _9)",
        "_7 = impl_Try_for_Result::branch<usize, CoreError>(move _8)",
        "val_13 = copy (_7 as variant ControlFlow::Continue)._0\ndimension = copy val_13",
        f"_17 = copy dimension\n_16 = try_reserve_vec<f{w}>(move _17)",
        f"_15 = impl_Try_for_Result::branch<Vec<f{w}>, CoreError>(move _16)",
        "val_20 = move (_15 as variant ControlFlow::Continue)._0\ninput_re = move val_20",
        f"_24 = copy dimension\n_23 = try_reserve_vec<f{w}>(move _24)",
        f"_22 = impl_Try_for_Result::branch<Vec<f{w}>, CoreError>(move _23)",
        "val_27 = move (_22 as variant ControlFlow::Continue)._0\ninput_im = move val_27",
        "index_59 = unitary_basis_index<",
        "output_re = copy output_re wrap.+",
        "output_im = copy output_im wrap.+",
        "_0 = Result::Err { _0: move _113 }",
        "_144 = copy base\n_145 = copy row\n_146 = &(*targets)",
        "index_143 = unitary_basis_index<",
        "(move _144, move _145, move _146)",
    )
    for branch, residual in [(7, 11), (15, 18), (22, 25)]:
        ordered(
            unitary,
            f"residual_{residual} = move (_{branch} as variant ControlFlow::Break)._0\n"
            f"_{residual + 1} = move residual_{residual}\n"
            "_0 = impl_FromResidual_Result_for_Result::from_residual<(), CoreError, CoreError>"
            f"[impl_From_for_T<CoreError>](move _{residual + 1})",
        )
    for body, first, borrow, output, index in [
        (unitary, 147, 164, "output", "index_143"),
        (fixed, 116, 144, "out", "(*index_78)"),
    ]:
        for plane in ("re", "im"):
            ordered(
                body,
                f"_{first} = copy {output}_{plane}\n_{first + 1} = copy {index}\n"
                f"_{borrow} = &mut (*{plane}) with_metadata(read {plane}.metadata)\n"
                f"_{borrow + 1} = impl_SliceIndex_slice_for_usize::index_mut<'_, f{w}>"
                f"(copy _{first + 1}, move _{borrow})\n(*_{borrow + 1}) = move _{first}",
            )
            first += 2
            borrow += 2


if __name__ == "__main__":
    fs = functions(Path(sys.argv[1]).read_text())
    for width in (32, 64):
        check(fs, width)
    # Replacing the second reserve's typed residual by the first must be detected.
    key = "apply_unitary_f64"
    fs[key] = fs[key].replace("_26 = move residual_25", "_26 = move residual_18")
    try:
        check(fs, 64)
    except ValueError as err:
        if "_26 = move residual_25" not in str(err):
            raise
    else:
        raise ValueError("accepted the wrong reserve error")
