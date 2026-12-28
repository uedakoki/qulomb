"""Project the CPU rotation coefficient operands, not the library trig implementation."""

import re
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract

HERE = Path(__file__).resolve().parent
AXES = ("Rx", "Ry", "Rz")
GATE = "crates/qulomb-core/src/gate.rs"


def check_entry(root: Path) -> None:
    """Bind the reviewed constructor, native export and enclosing Rust source."""
    for line in (HERE / "rotation-entry.sha256").read_text().splitlines():
        expected, file = line.split()
        if sha256((root / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed rotation source custody: {file}")


def _plane(values: str, names: set[str]) -> str:
    if values == "0.0; 4":
        return "[0, 0, 0, 0]"
    slots = [item.strip() for item in values.split(",")]
    if len(slots) != 4 or any(x != "0.0" and x.removeprefix("-") not in names for x in slots):
        raise ValueError("unknown rotation coefficient or extent")
    return "[" + ", ".join("0" if x == "0.0" else x for x in slots) + "]"


def project(source: str) -> tuple[str, str]:
    """Emit the actual three arms plus an isolated native half-step witness."""
    raw = extract(source, "single_qubit_matrix_f64")
    code = ["import Mathlib.Data.Rat.Defs", "namespace NativeRotationStage"]
    code.append("inductive Axis where | rx | ry | rz")
    halves = ["def half : Axis → (Rat → Option Rat) → Rat → Option Rat"]
    matrices = ["def source64 : Axis → (Rat → Prod Rat Rat) → Rat → Prod (List Rat) (List Rat)"]
    witness = ["fn half(angle: f64, axis: usize) -> f64 { match axis {"]
    for index, axis in enumerate(AXES):
        (body,) = re.findall(
            rf"(?ms)^ {{12}}Self::{axis} \{{ target, angle \}} => \{{\n(.*?)^ {{12}}\}}", raw
        )
        stmts = body.strip().splitlines()
        (re_values,) = re.findall(r"re: \[([^]]+)\],", body)
        (im_values,) = re.findall(r"im: \[([^]]+)\],", body)
        tail = re.compile(
            r"Some\(\(\s*\*target,\s*SingleQubitMatrixF64 \{\s*"
            r"re: \[[^]]+\],\s*im: \[[^]]+\],\s*\},\s*\)\)\s*"
        )
        n_calls = next(i for i, line in enumerate(stmts) if line.strip().startswith("Some"))
        if not tail.fullmatch("\n".join(stmts[n_calls:]).strip()):
            raise ValueError(f"changed {axis} result target or matrix layout")
        pattern = r"\*angle (\*|/) (\d+\.\d+)"
        first = stmts[0].strip()
        if m := re.fullmatch(rf"let half = {pattern};", first):
            op, literal = m.groups()
            listeners = stmts[1:n_calls]
        else:
            (op, literal) = re.fullmatch(
                rf"let \(\w+, \w+\) = \({pattern}\)\.sin_cos\(\);", first
            ).groups()
            listeners = [re.sub(rf"\({pattern}\)", "half", first)]
            if n_calls != 1:
                raise ValueError(f"unexpected extra {axis} coefficient stage")
        ratio = Fraction(literal) if op == "*" else 1 / Fraction(literal)
        halves.append(
            f"  | .{axis.lower()}, r, angle => r (angle * ({ratio.numerator}/{ratio.denominator}))"
        )
        witness.append(f"    {index} => angle {op} {literal},")
        lean_bindings = []
        names = set()
        for line in listeners:
            s, c, receiver = re.fullmatch(
                r"let \((\w+), (\w+)\) = (half|\(-half\))\.sin_cos\(\);", line.strip()
            ).groups()
            if s == c or {s, c} & names:
                raise ValueError(f"reused {axis} trigonometric binding")
            names.update((s, c))
            lean_bindings.append(
                f"      let ({s},{c}) := trig {'(-h)' if receiver == '(-half)' else 'h'}"
            )

        matrices.extend(
            [
                f"  | .{axis.lower()}, trig, h =>",
                *lean_bindings,
                f"      ({_plane(re_values, names)}, {_plane(im_values, names)})",
            ]
        )
    cast = extract(source, "single_qubit_matrix")
    (fields,) = re.findall(
        r"self\.single_qubit_matrix_f64\(\)\.map\(\|\(target, matrix\)\| \{\s*"
        r"\(\s*target,\s*SingleQubitMatrix \{([^}]+)\},\s*\)\s*\}\)\s*\}$",
        cast,
    )
    re_field, im_field = re.fullmatch(
        r"\s*re: matrix\.(re|im)\.map\(\|value\| value as f32\),\s*"
        r"im: matrix\.(re|im)\.map\(\|value\| value as f32\),\s*",
        fields,
    ).groups()
    pick = {"re": "1", "im": "2"}
    narrower = (
        "def source32 (r : Rat → Rat) (p : Prod (List Rat) (List Rat)) : "
        "Prod (List Rat) (List Rat) := "
        f"(p.{pick[re_field]}.map r, p.{pick[im_field]}.map r)"
    )
    # Inputs 0..15 min subnormal units and the smallest-normal binade edge,
    # including both outcomes of ties-to-even. Rust runs the extracted operator.
    witness.extend(
        [
            "    _ => unreachable!(),",
            "} }",
            """
fn main() {
    for axis in 0..3 {
        for m in (0..16).chain((1u64 << 52)..((1 << 52)+4)) {
            let expected = m / 2 + u64::from(m % 4 == 3);
            assert_eq!(half(std::hint::black_box(f64::from_bits(m)), axis).to_bits(), expected);
            assert_eq!(half(std::hint::black_box(-f64::from_bits(m)), axis).to_bits(),
                expected | (1u64 << 63));
        }
    }
    println!("actual f64 Rx/Ry/Rz half operation, signed bottom-binade ties to even");
}
""",
        ]
    )
    return "\n".join([*code, *halves, *matrices, narrower, "end NativeRotationStage", ""]), (
        "\n".join(witness)
    )


def project_u_family(source: str) -> str:
    """Recognize complete U1/U2/U3 matrix sources, including the off-diagonals."""
    accessor = extract(source, "single_qubit_matrix_f64")
    args = {
        "U1": ("target,lambda", "let(s,c)=lambda.sin_cos();", {"s": "l.2", "c": "l.1"}),
        "U2": (
            "target,phi,lambda,",
            "",
            {
                "h": "h",
                "phi_c": "p.1",
                "phi_s": "p.2",
                "lambda_c": "l.1",
                "lambda_s": "l.2",
                "sum_c": "pl.1",
                "sum_s": "pl.2",
            },
        ),
        "U3": (
            "target,theta,phi,lambda,",
            "let(theta_s,theta_c)=(*theta*0.5).sin_cos();",
            {
                "theta_c": "c",
                "theta_s": "s",
                "phi_c": "p.1",
                "phi_s": "p.2",
                "lambda_c": "l.1",
                "lambda_s": "l.2",
                "sum_c": "pl.1",
                "sum_s": "pl.2",
            },
        ),
    }
    separate = (
        "let(lambda_s,lambda_c)=lambda.sin_cos();"
        "let(phi_s,phi_c)=phi.sin_cos();"
        "let(sum_s,sum_c)=phase_product((phi_s,phi_c),(lambda_s,lambda_c));"
    )
    signatures = {
        "U1": "(l : Prod Rat Rat)",
        "U2": "(r : Rat → Rat) (h : Rat) (p l pl : Prod Rat Rat)",
        "U3": "(r : Rat → Rat) (c s : Rat) (p l pl : Prod Rat Rat)",
    }

    def atom(token: str, names: dict[str, str]) -> str:
        if token in {"0.0", "1.0"}:
            return token[0]
        val = names[token.removeprefix("-")]
        return f"(-{val})" if token.startswith("-") else val

    def cells(slots: str, names: dict[str, str]) -> list[str]:
        values = slots.removesuffix(",").split(",")
        if len(values) != 4:
            raise ValueError("expected complete 2x2 U matrix")
        result = []
        for value in values:
            pair = value.split("*")
            if len(pair) == 1:
                result.append(atom(value, names))
            elif len(pair) == 2:
                result.append(f"r ({atom(pair[0], names)} * {atom(pair[1], names)})")
            else:
                raise ValueError("unsupported U coefficient expression")
        return result

    if "".join(accessor.split()).count("leth=std::f64::consts::FRAC_1_SQRT_2;") != 1:
        raise ValueError("unreviewed U2 represented constant")
    product = "".join(extract(source, "phase_product").split())
    if product != (
        "fnphase_product((sin_a,cos_a):(f64,f64),(sin_b,cos_b):(f64,f64))->(f64,f64)"
        "{(sin_a*cos_b+cos_a*sin_b,cos_a*cos_b-sin_a*sin_b)}"
    ):
        raise ValueError("unreviewed separate phase product")
    lines = [
        "namespace NativeRotationStage",
        "def sourcePhaseProduct (r : Rat → Rat) (p l : Prod Rat Rat) : Prod Rat Rat :=",
        "  (r (r (p.1 * l.1) - r (p.2 * l.2)), r (r (p.2 * l.1) + r (p.1 * l.2)))",
    ]
    for name, (pattern, prefix, names) in args.items():
        (body,) = re.findall(
            rf"(?ms)^ {{12}}Self::{name} \{{([^}}]+)\}} => \{{\n(.*?)^ {{12}}\}}", accessor
        )
        parameters, statements = ("".join(part.split()) for part in body)
        if parameters != pattern:
            raise ValueError(f"unexpected {name} input angles")
        if name != "U1":
            prefix += separate
        match = re.fullmatch(
            re.escape(prefix)
            + r"Some\(\(\*target,SingleQubitMatrixF64\{re:\[([^]]+)\],im:\[([^]]+)\],\},\)\)",
            statements,
        )
        if match is None:
            raise ValueError(f"unreviewed {name} angle evaluation or returned target")
        real, imag = (cells(plane, names) for plane in match.groups())
        coeffs = ", ".join(f"({a}, {b})" for a, b in zip(real, imag, strict=True))
        lines.append(f"def source{name} {signatures[name]} : List (Prod Rat Rat) := [{coeffs}]")
    return "\n".join((*lines, "end NativeRotationStage", ""))


if __name__ == "__main__":
    root, output = map(Path, sys.argv[1:])
    check_entry(root)
    source = (root / GATE).read_text(encoding="utf-8")
    lean, rust = project(source)
    (output / "NativeRotationStage.lean").write_text(
        lean + project_u_family(source), encoding="utf-8"
    )
    (output / "half.rs").write_text(rust, encoding="utf-8")
