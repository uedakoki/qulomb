"""Check whole-slice reborrows at the CPU execution boundary only."""

import re
from pathlib import Path

from lower_gpu_density import extract, squash


def check_views(state: str, kernels: str) -> None:
    """Reject changes of owner, plane, extent or precision at the call sites."""
    parts = squash(extract(state, "parts_mut"))
    arms = ""
    views = squash(
        state.split("pub enum StateVectorPartsMut<'a>", 1)[1].split("impl StateVector", 1)[0]
    )
    signatures = squash(kernels)
    for bits in (32, 64):
        tag = f"F{bits}"
        arms += f"StateVectorStorage::{tag}{{re,im}}=>StateVectorPartsMut::{tag}{{re,im}},"
        if f"{tag}{{re:&'amut[f{bits}],im:&'amut[f{bits}],}}" not in views:
            raise ValueError(f"changed {tag} slice field types")
        source = extract(kernels, f"run_f{bits}")
        run = squash(source)
        borrow = f"letStateVectorPartsMut::{tag}{{re,im}}=state.parts_mut()else{{"
        if not run.split("{", 1)[1].startswith(borrow):
            raise ValueError(f"changed {tag} owner borrow")
        gate = f"apply_gate_f{bits}"
        calls = [
            f"apply_diagonal_run_f{bits}(re,im,run.gates())",
            "apply_single_qubit_f32(re,im,target_matrix.target,target_matrix.matrix);"
            if bits == 32
            else "apply_gate_f64(re,im,gate)?",
            f"LoweredOperation::GenericBarrier(barrier)=>{{{gate}(re,im,barrier.gate())?;}}",
            f"try_gates(circuit.gates(),&mut|gate|{gate}(re,im,gate))",
        ]
        # Account for all uses, including any hidden rebinding before or
        # after a call. Ignore only the diagnostics of the rejected branches.
        body = run.split(borrow, 1)[1]
        for call in calls:
            if body.count(call) != 1:
                raise ValueError(f"changed {tag} full-slice call: {call}")
        uses = re.findall(r"\b(?:re|im|state)\b", re.sub(r'"[^"]*"', "", source))
        if uses != ["state", "re", "im", "state"] + ["re", "im"] * len(calls):
            raise ValueError(f"unexpected {tag} plane or owner use")
        for fn in [gate, f"apply_diagonal_run_f{bits}"] + (
            ["apply_single_qubit_f32"] if bits == 32 else []
        ):
            if not re.search(rf"fn{fn}\(re:&mut\[f{bits}\],im:&mut\[f{bits}\],", signatures):
                raise ValueError(f"changed slice signature: {fn}")
    if (
        parts
        != "pubfnparts_mut(&mutself)->StateVectorPartsMut<'_>{match&mutself.storage{" + arms + "}}"
    ):
        raise ValueError("parts_mut no longer lends both full owner fields")


if __name__ == "__main__":
    core = Path(__file__).resolve().parents[2] / "crates/qulomb-core/src"
    state = (core / "statevector.rs").read_text()
    kernels = (core / "simulator/cpu/kernels.rs").read_text()
    check_views(state, kernels)
    for bits in (32, 64):
        original = f"apply_gate_f{bits}(re, im, barrier.gate())"
        shortened = original.replace("re, im", "re, &mut im[1..]")
        try:
            check_views(state, kernels.replace(original, shortened))
        except ValueError as error:
            if f"changed F{bits} full-slice call" not in str(error):
                raise
        else:
            raise ValueError(f"accepted a shortened f{bits} imaginary plane")
