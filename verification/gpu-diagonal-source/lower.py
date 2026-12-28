# ruff: noqa: RUF001  # The emitted Lean uses standard product type syntax.
"""Bind the ordered diagonal trace to actual Rust producer and consumer bodies."""

import hashlib
import re
import sys
from pathlib import Path

from lower_gpu_density import dynamic_cube, extract, squash

SOURCE = Path("crates/qulomb-core/src")

# Only these semantic alternatives are accepted. The remaining bytes of each
# relevant body, including its ABI and control-flow context, are pinned.
OFFSET = (
    r"(?<=diagonal_gate_offset=diagonal_gate_offset\.checked_add\()"
    r"(run\.gates\(\)\.len\(\)|0)(?=\)\.ok_or)"
)
CHECK_CONTROL = r"(?<=if\(index_low&condition_low\))(==|!=)(?=condition_low&&)"
PHASE = r"(?<=letphase=gate\*)(\d+)(?=\+phase_index;)"
DESCRIPTOR = r"(?<=letdescriptor=gate\*)(\d+)(?=;)"
MASK_SHIFT = r"(?<=Ok\(1u64<<)(qubit|\(qubit\^1\))(?=\)\}$)"
WITNESSES = [
    (
        "simulator/metal/execution.rs",
        "execute_plan_to_device_with_lifecycle_and_allocation",
        (OFFSET,),
    ),
    ("simulator/metal/dispatch.rs", "build_diagonal_payload", ()),
    ("kernels/diagonal.rs", "encode_diagonal_gate", ()),
    ("simulator/metal/dispatch.rs", "launch_diagonal_run", ()),
    ("simulator/fusion/planner.rs", "plan_next", ()),
    ("statevector.rs", "logical_qubit_mask", (MASK_SHIFT,)),
    ("kernels/diagonal.rs", "masked_parity", ()),
    ("kernels/diagonal.rs", "apply_diagonal_run_kernel", (CHECK_CONTROL, PHASE, DESCRIPTOR)),
]
SEALED = {
    "execute_plan_to_device_with_lifecycle_and_allocation": (
        "c60088489ff9d2bfcf634c107669ccfd23b8f43e0f1a75330200592756911fbf"
    ),
    "build_diagonal_payload": "02e5575a91bac377ff09017f172d202596e8cef251180e7a3ed97319b0d0f9a3",
    "encode_diagonal_gate": "809424040c18aab1ce3658fe6ac29d651aba25fb94d20fbb98e68ec58f2e8cce",
    "launch_diagonal_run": "d4c4a115022996f07ee03aca6a4bd58e39cb55a1f761063e71d3a701adb2c6c1",
    "logical_qubit_mask": "194e63b6df6f597ed6ef8ecfd858698baa04ca279e014af01408ff3d27aaad05",
    "plan_next": "191ce52816d794ff7bff2580d28416730b4f9606dd05763262d2a3bb83f74952",
    "masked_parity": "ceac41071c58bdd551395d1272db29ae5df7b76a79eae87806814cf67959e9e2",
    "apply_diagonal_run_kernel": "39aebe197c06b0f86189a7c280328ffa1d8ec59b2df1b6e057c0eebf8ed66159",
}


def lower(root: Path) -> str:
    """Return actual expressions plus checks of their enclosing control flow."""
    state = squash((root / SOURCE / "statevector.rs").read_text())
    launch = squash((root / SOURCE / "simulator/metal/dispatch.rs").read_text())
    for token in (
        "usecrate::error::CoreError;",
        "pubconstLOGICAL_INDEX_BITS:usize=u64::BITSasusize;",
    ):
        if state.count(token) != 1:
            raise ValueError("unreviewed logical mask type, width or error binding")
    if launch.count("statevector::{logical_qubit_mask,try_reserve_vec,LogicalIndexLanes},") != 1:
        raise ValueError("unreviewed Metal logical mask import")

    if launch.count("pub(super)usecrate::kernels::diagonal::encode_diagonal_gate;") != 1:
        raise ValueError("unreviewed shared diagonal encoder binding")
    diagonal = squash((root / SOURCE / "kernels/diagonal.rs").read_text())
    if (
        diagonal.count("usecrate::{error::CoreError,gate::Gate,statevector::logical_qubit_mask};")
        != 1
    ):
        raise ValueError("unreviewed diagonal logical mask import")

    found = {}
    for name, function, patterns in WITNESSES:
        source = (root / SOURCE / name).read_text()
        fn = dynamic_cube if function == "apply_diagonal_run_kernel" else extract
        body = squash(fn(source, function))
        values = []
        for pattern in patterns:
            matches = re.findall(pattern, body)
            if len(matches) != 1:
                raise ValueError(f"unreviewed expression in {function}: {pattern}")
            values.append(matches[0])
            body = re.sub(pattern, "@", body)
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest != SEALED[function]:
            raise ValueError(f"unreviewed control flow in {function}: {digest}")
        found[function] = values
    (advance,) = found["execute_plan_to_device_with_lifecycle_and_allocation"]
    control, phase, descriptor = found["apply_diagonal_run_kernel"]
    (mask,) = found["logical_qubit_mask"]
    shift = "qubit" if mask == "qubit" else "(qubit ^^^ 1)"
    advance = "_count" if advance == "run.gates().len()" else "0"
    control = "==" if control == "==" else "!="
    return f"""import Std
namespace NativeDiagonal

def next (cursor _count : Nat) := cursor + {advance}

def qubitMask (qubit : Nat) : Option (BitVec 64) :=
  if qubit < 64 then some (1 <<< {shift}) else none

def descriptorIndex (gate : Nat) := gate * {descriptor}

def phaseIndex (gate slot : Nat) := gate * {phase} + slot

def admitted (lo hi condLo condHi : BitVec 32) : Bool :=
  ((lo &&& condLo) {control} condLo) && ((hi &&& condHi) == condHi)

def selected (lo hi maskLo maskHi : BitVec 32) : Bool :=
  (lo &&& maskLo) != 0 || (hi &&& maskHi) != 0

def foldParity (lo hi s0 s1 : BitVec 32) : Bool :=
  let b := (lo &&& s0) ^^^ (hi &&& s1)
  let b := b ^^^ (b >>> 16)
  let b := b ^^^ (b >>> 8)
  let b := b ^^^ (b >>> 4)
  let b := b ^^^ (b >>> 2)
  let b := b ^^^ (b >>> 1)
  b.getLsbD 0

def slot (kind : Nat) (lo hi s0 s1 t0 t1 : BitVec 32) : Nat :=
  if kind = 1 then (foldParity lo hi s0 s1).toNat
  else (selected lo hi s0 s1).toNat + 2 * (selected lo hi t0 t1).toNat

def lookup (kind : Nat) (lo hi s0 s1 t0 t1 c0 c1 : BitVec 32) : Option Nat :=
  if admitted lo hi c0 c1 then some (slot kind lo hi s0 s1 t0 t1) else none

def multiply {{F : Type}} (add sub mul : F → F → F) (a b : F × F) : F × F :=
  (sub (mul a.1 b.1) (mul a.2 b.2), add (mul a.1 b.2) (mul a.2 b.1))

end NativeDiagonal"""


def offline_probe(root: Path) -> str:
    """Append a test using the checked shared encoder in its own module."""
    lower(root)
    return Path(__file__).with_name("offline.rs.in").read_text()


if __name__ == "__main__":
    mode = offline_probe if sys.argv[1] == "--offline-probe" else lower
    print(mode(Path(sys.argv[-1])))
