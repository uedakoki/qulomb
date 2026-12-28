"""Authenticate the exact reviewed offline CUDA U64 selector.

The pin covers the live draw, threshold, compare and stores together. It is
neither an interpreter nor a proof about another compiler or the CUDA driver.
"""

import hashlib
import sys
from pathlib import Path

# CubeCL 0.11.4, CUDA SM89; see offline.rs and the archived Cargo.lock.
# Any compiler artifact change needs re-review, not partial textual matching.
_REVIEWED = "f8ef84f90a18d1e1d3a0472ae785f2cd896b6f3dfcbc631a7d97718da8b3ce4e"


def _check(code: bytes) -> None:
    if hashlib.sha256(code).hexdigest() != _REVIEWED:
        raise ValueError("native CUDA wide selector differs from the fully reviewed PTX")


if __name__ == "__main__":
    code = Path(sys.argv[1]).read_bytes()
    _check(code)
    # Regression: alias the upper draw word to the lower word for one live
    # threshold limb only. The former partial operand check accepted this.
    actual = b"mul.wide.u32 \t%rd115, %r89, %r72;"
    if code.count(actual) != 1:
        raise ValueError("expected one reviewed upper-word threshold multiplication")
    bad = code.replace(actual, b"mul.wide.u32 \t%rd115, %r89, %r83;")
    try:
        _check(bad)
    except ValueError:
        print("actual CUDA U64 selector PTX: exact reviewed bytes; threshold word mutant rejected")
    else:
        raise ValueError("upper-word threshold mutant accepted")
