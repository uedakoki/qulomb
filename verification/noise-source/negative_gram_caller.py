"""Exercise both result-bypass negative controls against a live Charon extraction."""

import re
import sys
from pathlib import Path

from check_gram_caller import _body, _check


def _reject_replaced(llbc: str, old: str, new: str, reason: str) -> None:
    if llbc.count(old) != 1:
        raise ValueError("not a unique native Gram negative-control body")
    changed = llbc.replace(old, new, 1)
    try:
        _check(changed)
    except ValueError as exc:
        if reason not in str(exc):
            raise
        print(f"Gram result bypass rejected: {reason}")
    else:
        raise AssertionError(f"native Gram publisher ignored {reason}")


def _test_bypasses(llbc: str) -> None:
    # HH† for a 2I operator would otherwise be accepted by skipping diagonal
    # inspection. The new edge precedes finish and preserves all old leaves.
    closure = _body(llbc, 0)
    [finish] = re.findall(r"^    _\d+ = move real_sum$", closure, re.M)
    negative = """
    _900 = copy row
    _901 = copy column
    _902 = move _900 == move _901
    if move _902 {
        _903 = ()
        _0 = Result::Ok { _0: move _903 }
        return
    } else {
    }
"""
    bypass = closure.replace(finish, negative + finish, 1)
    _reject_replaced(llbc, closure, bypass, "Gram entry closure")

    original = _body(llbc, None)
    [tail] = re.findall(
        r"( +_0 = try_each_gram_pair[^\n]+\n(?:[^\n]*\n)*?)(?= +return\n)", original
    )
    swapped = original.replace(
        tail,
        tail
        + "                                                        _0 = Result::Ok { _0: () }\n",
        1,
    )
    _reject_replaced(llbc, original, swapped, "Gram entry call")


if __name__ == "__main__":
    _test_bypasses(Path(sys.argv[1]).read_text(encoding="utf-8"))
