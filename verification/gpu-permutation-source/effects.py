"""Shared typed checks for in-place GPU basis permutation receipts."""

from dataclasses import dataclass, field

type Expr = str | int | tuple[Expr, ...]

GATES = {"cnot": 2, "swap": 2, "toffoli": 3}


def require(condition: object, message: str) -> None:
    """Reject unsupported or invalid source shapes."""
    if not condition:
        raise ValueError(message)


def block_index() -> Expr:
    """One unsigned mixed-radix block coordinate."""
    return ("+", ("*", ("+", ("*", "ny", "z"), "y"), "nx"), "x")


def parameters(gate: str) -> list[str]:
    """Runtime qubit positions in the source wrapper's ABI order."""
    return [f"q{k}" for k in range(GATES[gate])]


def unsigned(value: str, width: int) -> int:
    """Decode a nonnegative word literal without silent truncation."""
    require(value.isdecimal() and int(value) < 2**width, f"invalid u{width} literal")
    return int(value)


def pred(value: Expr) -> Expr:
    """Lower proven U32 bit idioms into their equivalent per-bit tests."""
    if not isinstance(value, tuple):
        raise ValueError("not a predicate")
    op, *args = value
    if op in ("and", "or", "not"):
        return (op, *(pred(x) for x in args))
    require(op in ("==", "!=") and args[1] in (0, 1), "unsupported predicate or flag")
    bv, bit = args
    require(isinstance(bv, tuple) and len(bv) == 3 and bv[0] == "&", "expected bit test")
    if bv[2] == 1:
        want = (bit == 1) == (op == "==")
        return lowbit(bv[1], want)
    mask, argument = bv[1:]
    require(
        bit == 0 and isinstance(mask, tuple) and mask[:2] == ("<<", 1),
        "unrecognised mask predicate",
    )
    return ("bit", argument, mask[2], int(op == "!="))


def lowbit(arg: Expr, want: bool) -> Expr:
    """Use all relevant low bits, including the PTX two-shift AND idiom."""
    require(isinstance(arg, tuple) and len(arg) == 3, "unexpected low-bit producer")
    op, a, b = arg
    if op == ">>":
        return ("bit", a, b, int(want))
    require(op == "&" and want, "unsupported compound low bit")
    return ("and", lowbit(a, True), lowbit(b, True))


def conjunction(value: Expr, invert: bool = False) -> list[Expr]:
    """Push the exit-branch's negations to obtain selected active-lane bits."""
    require(isinstance(value, tuple), "expected Boolean tree")
    op, *args = value
    if op == "not":
        return conjunction(args[0], not invert)
    if (op, invert) in (("or", True), ("and", False)):
        return [term for x in args for term in conjunction(x, invert)]
    require(op == "bit", "unsupported condition tree")
    return [("bit", *args[:-1], 1 - args[-1] if invert else args[-1])]


def check_gate(gate: str, index: Expr, cond: Expr, *, exit_predicate: bool) -> None:
    """Check unique selected owner against the mathematical proof's criterion."""
    bits = (0, 1) if gate == "swap" else (1,) * (GATES[gate] - 1) + (0,)
    expected = [("bit", index, q, b) for q, b in zip(parameters(gate), bits, strict=True)]
    require(
        sorted(conjunction(pred(cond), exit_predicate), key=repr) == sorted(expected, key=repr),
        f"{gate}: actual predicate doesn't select the specified owner",
    )


def peers(gate: str, index: Expr) -> tuple[Expr, Expr]:
    """Expected U32 peer address; the two dialects can commute OR/XOR."""
    if gate == "swap":
        mask = ("|", ("<<", 1, "q0"), ("<<", 1, "q1"))
        return ("^", index, mask), ("^", mask, index)
    mask = ("<<", 1, parameters(gate)[-1])
    return ("|", index, mask), ("|", mask, index)


@dataclass
class Effects:
    """Track the exact scratch/register and state dependencies of eight effects."""

    operations: list[tuple[str, Expr, int]] = field(default_factory=list)
    next_temp: int = 0

    def load(self, addr: Expr) -> Expr:
        """Record a load whose result is identified by its actual source address."""
        require(self.next_temp < 4, "unexpected extra amplitude load")
        tmp = self.next_temp
        self.next_temp += 1
        self.operations.append(("load", addr, tmp))
        return ("held", tmp)

    def store(self, addr: Expr, value: Expr) -> None:
        """Keep the destination and its actual register source."""
        require(isinstance(value, tuple) and value[0] == "held", "not a saved amplitude")
        tmp = value[1]
        require(isinstance(tmp, int) and 0 <= tmp < self.next_temp, "invalid saved register")
        self.operations.append(("store", addr, tmp))

    def lower(self, gate: str, index: Expr) -> list[str]:
        """Name actual effects by owned/peer real/imag locations for Lean."""
        peer_options = peers(gate, index)
        slots = []

        def slot(addr: Expr) -> int:
            plane, i = addr
            require(plane in ("re", "im"), "unexpected amplitude buffer")
            require(i == index or i in peer_options, "unexpected address or peer")
            return (0 if plane == "re" else 1) + (0 if i == index else 2)

        for op, dst, tmp in self.operations:
            slots.append(f".{op} {slot(dst)} {tmp}")
        require(len(slots) == 8 and self.next_temp == 4, "wrong count of amplitude effects")
        return slots


def emit(slots: list[str]) -> None:
    """Print the actual local effect sequence, not a trusted replay fixture."""
    print("import Permutation\nnamespace BasisPermutation")
    print("def captured : List Effect := [" + ", ".join(slots) + "]")
    print("end BasisPermutation")
