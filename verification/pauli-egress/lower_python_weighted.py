"""Bind two QURI result reducers to fixed CPython C sources and executable probes."""

from __future__ import annotations

import ast
import hashlib
import json
import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pair-index"))

from extract_reductions import _weighted  # noqa: E402

VERSIONS = ("3.12.7", "3.13.0", "3.14.10")
QURI = Path("python/qulomb_quri")


def _checked(root: Path, manifest: str) -> None:
    for line in (HERE / manifest).read_text().splitlines():
        digest, relative = line.split()
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed verified source: {relative}")


def _require(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError(f"changed verified operation: {label}")


def _one(pattern: str, source: str) -> re.Match[str]:
    matches = list(re.finditer(pattern, source, flags=re.MULTILINE))
    _require(len(matches) == 1, pattern)
    return matches[0]


def _c_function(source: str, name: str) -> str:
    return _one(rf"^{name}\([^\n]+\n[\s\S]+?^\}}", source)[0]


def _project_python(root: Path) -> tuple[ast.Module, ast.Module, str]:
    _checked(root, "python-weighted-sources.sha256")
    weighting_reference = _weighted(root / QURI / "_estimator_execution.py")
    _require(
        ":=\n  ScalarAngle.phaseMul" in weighting_reference, "weighted expectations expression"
    )
    # These are the real PyO3 scalar producers, not the Python type hints.
    # Exact values/acceptance/resources are upstream contracts.
    native = root / "crates/qulomb-python/src/simulator"
    _require(
        "-> PyResult<(Option<Bound<'py, PyArray1<f64>>>, Vec<f64>, f64)>"
        in (native / "density.rs").read_text(),
        "native density real expectation/trace payload",
    )
    _require(
        "fn reduction_payload(result: PreparedReductionResult)"
        " -> (Vec<f64>, f64, usize, usize, usize)" in (native / "prepared.rs").read_text(),
        "native prepared real expectation payload",
    )
    execution = ast.parse((root / QURI / "_estimator_execution.py").read_text())
    density = ast.parse((root / QURI / "density.py").read_text())
    (prepared,) = [
        n
        for n in execution.body
        if isinstance(n, ast.FunctionDef) and n.name == "_weighted_expectations"
    ]
    (constructor,) = [
        n
        for n in density.body
        if isinstance(n, ast.FunctionDef) and n.name == "create_density_matrix_estimator"
    ]
    (public,) = [
        n for n in constructor.body if isinstance(n, ast.FunctionDef) and n.name == "estimator"
    ]
    # Project the genuine identity/raw-score selection, zero start and
    # public materializer, not an independently retyped Python reducer.
    density_tail = public.body[-3:]
    expected = ast.parse("""
expectation_iter = iter(expectations)
value = sum(
    (
        coefficient
        * (
            complex(trace)
            if all(pauli == "I" for pauli, _ in term)
            else complex(next(expectation_iter))
        )
        for term, coefficient in converted_operator.terms
    ),
    start=0.0 + 0.0j,
)
return ExactEstimate(value=complex(value), error=0.0)
""")
    _require(
        ast.dump(ast.Module(body=density_tail, type_ignores=[])) == ast.dump(expected),
        "density identity/Pauli public value",
    )
    measured = ast.parse("def density_reducer(converted_operator, expectations, trace): pass")
    fn = measured.body[0]
    if not isinstance(fn, ast.FunctionDef):
        raise ValueError("missing density probe wrapper")
    fn.body = density_tail
    return (
        ast.Module(body=[prepared], type_ignores=[]),
        ast.fix_missing_locations(measured),
        weighting_reference,
    )


def _project_c(directory: Path) -> tuple[list[bool], str, list[str]]:
    _checked(directory, "cpython-host-sources.sha256")
    versions: list[bool] = []
    for version in VERSIONS:
        prefix = directory / version
        builtin = _c_function((prefix / "bltinmodule.c").read_text(), "builtin_sum_impl")
        arithmetic = (prefix / "complexobject.c").read_text()
        _require("PyObject *result = start;" in builtin, "built-in start")
        _require("temp = PyNumber_Add(result, item);" in builtin, "older object addition")
        _require(
            "r.real = a.real + b.real;" in _c_function(arithmetic, "_Py_c_sum")
            and "r.imag = a.imag + b.imag;" in _c_function(arithmetic, "_Py_c_sum"),
            "complex add",
        )
        product = _c_function(arithmetic, "_Py_c_prod")
        if version != VERSIONS[2]:
            _require(
                "= _Py_c_prod(a, b);" in _c_function(arithmetic, "complex_mul")
                and "a.real*b.real - a.imag*b.imag" in product
                and "a.real*b.imag + a.imag*b.real" in product,
                "older complex multiply",
            )
        else:
            _require(
                "COMPLEX_BINOP(mul, prod)" in arithmetic
                and "a = _Py_c_##FUNC(a, b);" in arithmetic
                and "ac = a*c, bd = b*d, ad = a*d, bc = b*c;" in product
                and "{ac - bd, ad + bc}" in product,
                "complex multiply before nonfinite recovery",
            )
        versions.append("if (PyComplex_CheckExact(result))" in builtin)

    newest = (directory / VERSIONS[2] / "bltinmodule.c").read_text()
    _require(versions == [False, False, True], "versioned complex sum routes")
    builtin = _c_function(newest, "builtin_sum_impl")
    newest_exact = builtin.split("if (PyComplex_CheckExact(result))", 1)[1]
    _require(
        "#ifndef SLOW_SUM" in builtin
        and "PyComplex_CheckExact(item)" in newest_exact
        and "re_sum = cs_from_double(z.real)" in newest_exact
        and "im_sum = cs_from_double(z.imag)" in newest_exact
        and "PyComplex_FromDoubles(cs_to_double(re_sum)," in newest_exact
        and "cs_to_double(im_sum))" in newest_exact,
        "exact complex accumulators/finish",
    )
    lanes = re.findall(r"\b(re_sum|im_sum) = cs_add\(\1, z\.(real|imag)\);", newest_exact)
    choice = _c_function(newest, "cs_add")
    _require(
        "double t = total.hi + x;" in choice
        and "if (fabs(total.hi) >= fabs(x))" in choice
        and "return (CompensatedSum) {t, total.lo};" in choice,
        "compensated C step",
    )
    leftovers = re.findall(r"total\.lo \+= \((total\.hi|x) - t\) \+ (total\.hi|x);", choice)
    _require(len(leftovers) == 2, "compensation operands")
    finish = _c_function(newest, "cs_to_double")
    _require(
        "if (total.lo && isfinite(total.lo))" in finish
        and "return total.hi + total.lo;" in finish
        and "return total.hi;" in finish,
        "nonfinite/zero compensation guard",
    )
    kept, other = [
        f"round (round ({a.removeprefix('total.')}-t)+{b.removeprefix('total.')})"
        for a, b in leftovers
    ]
    return versions, f"if |x| ≤ |hi| then {kept} else {other}", [f"{a}:{b}" for a, b in lanes]


def _lower(root: Path, source: Path) -> str:
    _project_python(root)
    versions, corrected, slots = _project_c(source)
    modes = ", ".join(str(v).lower() for v in versions)
    return f"""import GateRoundoff
namespace SourceCPythonWeighted
def nativeModes : List Bool := [{modes}]
def slots : List String := {json.dumps(slots)}
def correction (round : Rat → Rat) (hi x t : Rat) : Rat := {corrected}
def useCorrection (lo : Rat) (finite : Bool) : Bool := (lo != 0) && finite
end SourceCPythonWeighted
"""


def _c_probe(source: Path) -> str:
    _project_c(source)
    newest = (source / VERSIONS[2] / "bltinmodule.c").read_text()
    typedef = _one(r"^typedef struct \{[^{}]+\} CompensatedSum;", newest)[0]
    snippets = (
        "static inline CompensatedSum\n" + _c_function(newest, "cs_from_double"),
        "static inline CompensatedSum\n" + _c_function(newest, "cs_add"),
        "static inline double\n" + _c_function(newest, "cs_to_double"),
    )
    main = r"""int main(void) {
  CompensatedSum re = cs_from_double(0), im = cs_from_double(0);
  /* Only this pinned upstream helper guard, not Qulomb public policy. */
  double r[] = {0x1p55, 1.0, -0x1p55};
  double i[] = {-0x1p55, 2.0, 0x1p55};
  for (int j = 0; j < 3; ++j) { re = cs_add(re, r[j]); im = cs_add(im, i[j]); }
  double real = cs_to_double(re), imag = cs_to_double(im);
  printf("ordered result = (%a, %a)\n", real, imag);
  CompensatedSum overflow = cs_from_double(0);
  overflow = cs_add(overflow, 0x1.fffffffffffffp1023);
  overflow = cs_add(overflow, 0x1.fffffffffffffp1023);
  printf("overflow high = %a low = %a final = %a\n",
    overflow.hi, overflow.lo, cs_to_double(overflow));
  return !(real == 1 && imag == 2 && !isfinite(overflow.lo) && isinf(cs_to_double(overflow)));
}"""
    return "\n".join(("#include <math.h>", "#include <stdio.h>", typedef, *snippets, main))


def _probe(root: Path, *, observe_overflow: bool = False) -> None:
    _require(platform.python_implementation() == "CPython", "CPython runtime")
    version = platform.python_version()
    _require(version in VERSIONS, "exact audited CPython version")
    prepared, density, _ = _project_python(root)
    # Compile the actual public result data class; use accepted native scores
    # as arguments instead of reimplementing a native backend.
    result_module = ast.parse((root / QURI / "_estimator_result.py").read_text())
    (result_class,) = [
        node
        for node in result_module.body
        if isinstance(node, ast.ClassDef) and node.name == "ExactEstimate"
    ]
    evaluate = {"dataclass": dataclass, "__name__": __name__}
    exec(
        compile(
            ast.Module(body=[result_class], type_ignores=[]), "<verified public result>", "exec"
        ),
        evaluate,
    )
    for module in (prepared, density):
        exec(compile(module, "<verified QURI reducer>", "exec"), evaluate)
    big = 2.0**55
    terms = tuple(
        (term, w)
        for term, w in zip(
            ((("I", 0),), (("Z", 0),), (("Z", 1),)),
            (complex(big, -big), 1 + 2j, complex(-big, big)),
            strict=True,
        )
    )
    expected = 1 + 2j if version == VERSIONS[2] else 0j
    _require(
        evaluate["_weighted_expectations"]((1 + 0j,) * 3, terms) == expected,
        "native Pauli cancellation",
    )
    result = evaluate["density_reducer"](SimpleNamespace(terms=terms), (1.0, 1.0), 1.0)
    _require(result.value == expected and result.error == 0.0, "density cancellation")
    print(version, "ordered cancellation =", expected)
    if observe_overflow:
        # A diagnostic, not a success criterion: the project's policy outside
        # the finite arithmetic envelope has not been adopted.
        maximum = sys.float_info.max
        larger = ((terms[0][0], complex(maximum)), (terms[1][0], complex(maximum)))
        try:
            outcome = evaluate["density_reducer"](SimpleNamespace(terms=larger), (1.0,), 1.0)
        except Exception as error:  # noqa: BLE001 - record rather than prescribe a policy.
            print(version, "finite coefficient overflow raised", type(error).__name__)
        else:
            print(version, "finite coefficient overflow returned", outcome)


if __name__ == "__main__":
    try:
        root = Path(sys.argv[1])
        if sys.argv[2] in {"--probe", "--observe-overflow"}:
            _probe(root, observe_overflow=sys.argv[2] == "--observe-overflow")
        elif sys.argv[2] == "--reference-source":
            print(_project_python(root)[2])
        elif len(sys.argv) == 4 and sys.argv[3] == "--c-probe":
            print(_c_probe(Path(sys.argv[2])))
        else:
            print(_lower(root, Path(sys.argv[2])), end="")
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
