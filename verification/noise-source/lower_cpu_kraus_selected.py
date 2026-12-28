# ruff: noqa: S101  # Unrecognized current compiler paths must fail closed.
"""Bind the selected Kraus declarations to current structured compiler captures."""

import json
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from runpy import run_path
from typing import Any


def check_registration(q: dict[str, Any], metadata: dict[str, Any]) -> dict[str, str]:
    """Identify the actual chooser, chosen slot and each captured visit receiver."""
    outer = q["check_commit"]
    r = q["Routine"](q["exact"]("trajectory", "select_and_collapse"))
    trait = [c for c in r.calls if c.fid is None]
    (chooser,) = [c for c in trait if c.args[0] == ("arg", 2)]
    assert isinstance(chooser.args[1], q["Aggregate"])
    assert chooser.args[1].fields == (q["Ref"]("Shared", ("deref", ("arg", 1))),)
    branch, on_success, on_failure = q["outgoing"](r, chooser)
    assert q["aborts"](r, chooser) == (True, on_success)
    (worker,) = [c for c in trait if q["under"](c.path, on_success)]
    assert q["stage_then"](r, chooser, worker, direct=True)
    assert not any(q["under"](c.path, on_failure) for c in trait)
    assert q["root"](worker.args[0]) == ("deref", ("arg", 3))
    (event,) = worker.args[1].fields
    assert event.fields == (q["field"](branch, 0),), "Collapse slot not the actual picker return"
    assert q["tag_sum"](event.ty, event.variant) == "Collapse", (
        "picker routed to non-Collapse visit"
    )
    assert q["aborts"](r, worker)[0]

    source = "crates/qulomb-core/src/simulator/trajectory.rs"
    symbols = metadata["functions"]

    def emitted(i: int, method: str) -> str:
        """Match the precise typed receiver selected by Charon to named emitted code."""
        loc = q["funcs"][i]["item_meta"]["span"]["Untagged"]["data"]
        (sym,) = [
            x
            for x in symbols
            if x["is_local"]
            and not x["is_opaque"]
            and x["source"]
            == {"file": source, "begin_line": loc["beg"]["line"], "end_line": loc["end"]["line"]}
            and x["rust_name"].startswith(
                "qulomb_core::simulator::trajectory::apply_channel::{impl "
            )
            and x["rust_name"].endswith("::" + method)
        ]
        assert sym["lean_file"] == "Funs.lean"
        return sym["lean_name"]

    actual = {}
    # The existing guard proves this aggregate is shared by both arms and refers
    # to the mutable RNG owner; its actual receiver determines the closure span.
    picker_type = q["pick_f32"].args[1].ty
    picker_id = q["closure"]("apply_channel", picker_type)
    actual["picker"] = emitted(picker_id, "call_once")
    actual["picker_mut"] = emitted(picker_id, "call_mut")
    for precision, wrapped in ((32, q["pick_f32"]), (64, q["pick_f64"])):
        at = q["root"](wrapped.args[2])
        (registered,) = [v for _, a, v in outer.writes if a == at and isinstance(v, q["Aggregate"])]
        i = q["closure"]("apply_channel", registered.ty)
        # The existing guard supplies the readback of the captured live/scratch lanes.
        assert q["side_checks"][(precision - 32) // 32]
        assert q["Routine"](i).one(q["exact"]("trajectory", f"apply_kraus_f{precision}"))
        actual[f"worker{precision}"] = emitted(i, "call_mut")
        actual[f"once{precision}"] = emitted(i, "call_once")

    return actual


def check_numeric(q: dict[str, Any]) -> None:
    """Follow the same weight, total, threshold, directly returned index and first rejection."""
    i = q["exact"]("trajectory", "select_branch")
    r = q["Routine"](i)
    scan = q["named"](r, "scan_distribution")
    draw = q["named"](r, "next_random")
    total = q["named"](r, "finish")
    add = q["named"](r, "add")
    ret = q["named"](r, "ok_or_else")
    assert q["root"](draw.args[0]) == ("deref", ("arg", 2))
    assert q["root"](scan.args[0]) == ("deref", ("arg", 1))
    assert ret.args[0] == scan and ret.dest == 0
    assert [row[0] for row in r.exits if row[1] == "return" and row[2] == ret] == [ret.path]
    assert r.position[draw.sid] < r.position[scan.sid] < r.position[ret.sid]
    result = q["loaded"](q["funcs"][i]["signature"]["output"], q["vals"])["Adt"]
    optional = q["loaded"](q["funcs"][scan.fid]["signature"]["output"], q["vals"])["Adt"]
    assert q["tag_sum"](result["id"], 0) == "Ok"
    assert q["tag_sum"](optional["id"], 1) == "Some"
    assert (
        q["loaded"](result["generics"]["types"][0], q["vals"])
        == q["loaded"](optional["generics"]["types"][0], q["vals"])
        == {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    )
    (threshold,) = [a for path, a, v in r.writes if path == scan.path and v == ("Mul", draw, total)]
    # The borrowed scanner residual is this product, not a later rewrite of its place.
    assert [(path, v) for path, loc, v in r.writes if loc == threshold] == [
        (scan.path, ("Mul", draw, total))
    ], "trajectory threshold overwritten before scan"
    (cap,) = [v for path, a, v in r.writes if a == q["root"](scan.args[1]) and path == scan.path]
    assert cap.fields == (q["Ref"]("Mut", threshold),)
    callback = q["Routine"](q["closure"]("select_branch", cap.ty))
    event = q["named"](callback, "advance_distribution")
    assert event.dest == 0 and len(callback.calls) == 1
    assert q["root"](event.args[0]) == ("deref", ("field", ("read", ("deref", ("arg", 1))), 0))
    assert event.args[1] == ("read", ("deref", ("field", ("arg", 2), 0)))
    assert [v for _, why, v in callback.exits if why == "return"] == [event]

    # The shared decoder tests the actual typed double-zero comparisons.
    def cmp_to_zero(op: str, operand: object, body: Any) -> int:  # noqa: ANN401
        return q["compare_zero"](op, operand, body)

    arm = q["bool_arm"]

    (finiteTotal,) = [
        c for c in r.calls if q["final_name"](c) == "is_finite" and c.args == (total,)
    ]
    (finiteWeight,) = [
        c for c in r.calls if q["final_name"](c) == "is_finite" and c.args == (add.args[1],)
    ]
    assert arm(finiteTotal.dest, True, r) in draw.path
    assert arm(cmp_to_zero("Le", total, r), False, r) in draw.path
    assert all(r.position[c.sid] < r.position[add.sid] for c in [finiteWeight])
    failed = [
        p
        for p, k, v in r.exits
        if k == ("Break", 0)
        and isinstance(v, q["Aggregate"])
        and q["tag_sum"](v.ty, v.variant) == "Err"
        and q["final_name"](v.fields[0]) == "invalid_branch_probability"
    ]
    assert len(failed) == 3 and all(
        not q["under"](draw.path, p) and not q["under"](scan.path, p) for p in failed[1:]
    )
    assert any(arm(finiteWeight.dest, False, r) in p for p in failed)
    assert any(arm(cmp_to_zero("Lt", add.args[1], r), True, r) in p for p in failed)

    # The typed event follows the actual borrowed residual and the same f64 weight.
    a = q["Routine"](event.fid)
    wanted = ("Lt", ("read", ("deref", ("arg", 1))), ("arg", 2))
    ((hit_path, comparison, _),) = [w for w in a.writes if w[2] == wanted]
    positive = cmp_to_zero("Gt", ("arg", 2), a)
    positiveValue = next(v for _, p, v in a.writes if p == ("slot", positive))
    flag_copies = [
        dst[1]
        for _, dst, v in a.writes
        if dst[0] == "slot" and dst[1] != positive and v == positiveValue
    ]
    (firstCheck, lastCheck) = flag_copies
    assert arm(firstCheck, True, a) in hit_path
    for ok, option in ((True, ("Some", (False,))), (False, ("None", ()))):
        assert any(
            arm(lastCheck, ok, a) in path
            and target == ("slot", 0)
            and isinstance(v, q["Aggregate"])
            and (q["tag_sum"](v.ty, v.variant), v.fields) == option
            for path, target, v in a.writes
        )
    assert any(
        arm(comparison[1], True, a) in p and k == "return" and v.fields == (True,)
        for p, k, v in a.exits
        if isinstance(v, q["Aggregate"])
    )
    assert [(p, v) for p, loc, v in a.writes if loc == ("deref", ("arg", 1))] == [
        ((), ("Sub", ("read", ("deref", ("arg", 1))), ("arg", 2)))
    ]


def emit(lean: Path, target: Path, actual: dict[str, str]) -> None:
    """Select whole emitted declarations. The only generated edit is a bit-type import."""
    (target / "Actual").mkdir()
    prelude = (
        "module\npublic import Aeneas\n@[expose] public section\n"
        "-- Raw payloads, not an IEEE arithmetic model.\n"
        "abbrev F32 := BitVec 32\nabbrev F64 := BitVec 64\n"
    )
    (target / "PayloadTypes.lean").write_text(prelude)
    types = (lean / "Types.lean").read_text()
    anchor = "public import Aeneas\n"
    if types.count(anchor) != 1:
        raise ValueError("unexpected generated type header")
    (target / "Actual" / "Types.lean").write_text(
        types.replace(anchor, anchor + "public import PayloadTypes\n")
    )
    (target / "Actual" / "FunsExternal.lean").write_bytes(
        (lean / "FunsExternal_Template.lean").read_bytes()
    )

    raw = (lean / "Funs.lean").read_text()
    header = raw[: raw.index("\n/--")]
    if not header.rstrip().endswith("namespace SelectedNative"):
        raise ValueError("unexpected generated module")
    names = [
        "F32.Insts.CoreCloneClone",
        "F64.Insts.CoreCloneClone",
        "F32.Insts.CoreMarkerCopy",
        "F64.Insts.CoreMarkerCopy",
        "statevector.StateVector.parts_mut",
        "simulator.trajectory.select_and_collapse_loop.body",
        "simulator.trajectory.select_and_collapse_loop",
        "simulator.trajectory.select_and_collapse",
        *(value.removeprefix("SelectedNative.") for value in actual.values()),
    ]
    # Preserve the relative order of emitted definitions (call_mut before call_once).
    spans = []
    for name in names:
        # Match the full declaration name, not the .body sharing its prefix.
        (position,) = (m.start() for m in re.finditer(rf"\ndef\s+{re.escape(name)}(?=\s)", raw))
        spans.append((raw.rindex("\n/--", 0, position), raw.index("\n/--", position)))
    fragments = [
        header.rstrip(),
        *(raw[s:e].strip() for s, e in sorted(spans)),
        "end SelectedNative",
    ]
    (target / "NativeSelectedPayload.lean").write_text("\n".join(fragments) + "\n")
    aliases = ["import NativeSelectedPayload", "namespace NativeSelectedRegistration"]
    aliases.extend(f"noncomputable abbrev {key} := {name}" for key, name in actual.items())
    aliases.append("end NativeSelectedRegistration")
    (target / "NativeSelectedRegistration.lean").write_text("\n".join(aliases) + "\n")


def main(controller: Path, lean: Path, target: Path) -> None:
    """Use the one existing structural reader before emitting typed observations."""
    if not __debug__:
        raise SystemExit("LLBC source guards require Python assertions enabled")
    reader = Path(__file__).with_name("lower_cpu_shot_controller.py")
    args = sys.argv
    try:
        sys.argv = [str(reader), str(controller)]
        with redirect_stdout(StringIO()):
            q = run_path(str(reader))
    finally:
        sys.argv = args
    actual = check_registration(q, json.loads((lean / "translation.json").read_text()))
    check_numeric(q)
    emit(lean, target, actual)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
