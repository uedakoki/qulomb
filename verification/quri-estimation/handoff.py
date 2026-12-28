"""Check the audited return, fresh preparation, residency and readback bodies."""

import ast
import re
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "pair-index"))
from extract_initial_state_handoff import _rust  # noqa: E402

CORE = "crates/qulomb-core/src/simulator"
NATIVE = "crates/qulomb-python/src/simulator"
SOURCES = {
    "python/qulomb_quri/state.py": (
        "_copy_initial_state _convert_state _evaluate get_marginal_probability"
    ),
    "python/qulomb_quri/_estimator_batch.py": "_reduce create_concurrent_vector_estimator",
    "python/qulomb_quri/_estimator_execution.py": "_weighted_expectations",
    "python/qulomb/simulator.py": "_prepare_state _prepare_overlap_bra",
    "python/qulomb/_prepared_state.py": "_inner_product",
    f"{NATIVE}.rs": "prepare_state",
    f"{NATIVE}/core.rs": "prepare_state",
    f"{NATIVE}/prepared.rs": "prepare_overlap_bra inner_product reduction_payload",
    f"{CORE}/dispatch.rs": "prepare_cuda prepare_vulkan",
    f"{CORE}/gpu.rs": "prepare execute launch planes inner_product synchronize",
    f"{CORE}/prepared.rs": "prepare_overlap_bra inner_product",
    f"{CORE}/device_reduction.rs": "inner_product read_expectations",
    f"{CORE}/runtime/folded.rs": "inner_product",
}


def bodies() -> dict[str, str]:
    """Select entire functions. Keep the source independent of Python AST versions."""
    result = {}
    for path, selection in SOURCES.items():
        names = tuple(selection.split())
        if path.endswith(".rs"):
            result[path] = _rust(ROOT, path, names)
        else:
            source = (ROOT / path).read_text()
            functions = [
                n
                for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.FunctionDef) and n.name in names
            ]
            if sorted(n.name for n in functions) != sorted(names):
                raise ValueError(f"missing or ambiguous definition in {path}")
            result[path] = "\n".join(ast.get_source_segment(source, n) or "" for n in functions)
    return result


def check() -> None:
    """Pin the remaining control flow, including the early exits, around the projection."""
    actual = bodies()
    pins = (HERE / "handoff.sha256").read_text().splitlines()
    expected = [f"{sha256(src.encode()).hexdigest()}  {path}" for path, src in actual.items()]
    if pins != expected:
        raise ValueError(f"re-audit changed handoffs: {set(expected) ^ set(pins)}")
    gpu = actual[f"{CORE}/gpu.rs"]
    for old, new in (
        ("im_handle: &self.im", "im_handle: &self.re"),
        ("inner_product::<f64>", "inner_product::<f32>"),
        ("resident.synchronize()?;", ""),
        ("F64 { re, im }", "F64 { im, re }"),
    ):
        if gpu.count(old) != 1:
            raise ValueError(f"missing mutation site: {old}")
        try:
            resident(gpu.replace(old, new))
        except ValueError:
            continue
        raise ValueError(f"unchecked resident mutation: {old}")
    resident(gpu)


def resident(source: str) -> None:
    """Both typed launches retain plane order and synchronize before publication."""
    launches = re.findall(
        r"StateVectorPartsMut::(F\d+) \{ (\w+), (\w+) \} => \{\s*"
        r"self.launch\(client, limit, &plan, (\w+), (\w+), transfer\)",
        source,
    )
    if launches != [(kind, "re", "im", "re", "im") for kind in ("F32", "F64")]:
        raise ValueError("state upload arguments")
    if re.findall(r"(\w+)_handle: &self\.(\w+),", source) != [("re", "re"), ("im", "im")]:
        raise ValueError("resident plane binding")
    if re.findall(r"Precision::F(\d+) => device_reduction::inner_product::<f(\d+)>", source) != [
        ("32", "32"),
        ("64", "64"),
    ]:
        raise ValueError("resident precision")
    if not re.search(
        r"resident\.synchronize\(\)\?;\s*if transfer \{.*?\}\s*Ok\(resident\)", source, re.S
    ):
        raise ValueError("synchronization before optional readback")


def axis() -> str:
    """Only lower the checked Python axis formula, never arbitrary Python syntax."""
    (expr,) = re.findall(
        r"selection\[(.+)\] = int\(value\)",
        (ROOT / "python/qulomb_quri/state.py").read_text(),
    )
    if not re.fullmatch(r"width - [0-9]+ - int\(qubit\)", expr):
        raise ValueError("unsupported marginal index")
    return "def Overlap.sourceAxis (width qubit : Nat) := " + expr.replace("int(qubit)", "qubit")


def batch_order() -> str:
    """Lower flush positions on both immediate paths of the pinned Python loop."""
    module = ast.parse((ROOT / "python/qulomb_quri/_estimator_batch.py").read_text())
    (estimator,) = [
        n
        for n in module.body
        if isinstance(n, ast.FunctionDef) and n.name == "create_concurrent_vector_estimator"
    ]
    (loop,) = [n for n in ast.walk(estimator) if isinstance(n, ast.For)]
    cases = []
    for branch in loop.body:
        if not isinstance(branch, ast.If) or not isinstance(branch.body[-1], ast.Continue):
            continue
        calls = sorted(
            (n.lineno, ast.unparse(n.func)) for n in ast.walk(branch) if isinstance(n, ast.Call)
        )
        names = [name for _, name in calls]
        cases.append(names.index("flush") < names.index("results.append"))
    initial, empty = cases
    return (
        f"def Overlap.flushInitial := {str(initial).lower()}\n"
        f"def Overlap.flushEmpty := {str(empty).lower()}"
    )
