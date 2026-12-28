"""Project the four VM branches into Lean and reject unmodelled adapter effects."""

import argparse
import ast
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1] / "python/qulomb_quri"
FACTORIES = {
    "create_vector_sampler": "vectorSample",
    "create_stochastic_vector_sampler": "stochastic",
    "create_density_matrix_estimator": "density",
    "create_vector_estimator": "vectorEstimate",
}


def require(condition: bool, message: str) -> None:
    """Fail closed even under optimized Python."""
    if not condition:
        raise ValueError(message)


def body(node: ast.ClassDef | ast.FunctionDef) -> list[ast.stmt]:
    """Ignore the documentation only."""
    return node.body[1:] if ast.get_docstring(node) is not None else node.body


def statements(nodes: list[ast.stmt]) -> str:
    """Render a complete suite without relying on positions or comments."""
    return ast.unparse(ast.Module(body=nodes, type_ignores=[]))


def check_exit(source: str) -> None:
    """Match context-manager semantics, including cleanup on callback failure."""
    tree = ast.parse(source)
    require(
        any(
            isinstance(node, ast.ImportFrom)
            and ast.unparse(node) == "from contextlib import suppress"
            for node in tree.body
        ),
        "cleanup exception suppression",
    )
    (factory,) = [
        x
        for x in tree.body
        if isinstance(x, ast.FunctionDef) and x.name == "create_vector_estimator"
    ]
    require(
        not factory.decorator_list
        and statements(body(factory))
        == "return _VectorEstimator(device=device, precision=precision)",
        "estimator factory",
    )
    (owner,) = [
        x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "_VectorEstimator"
    ]
    expected = {
        "__enter__": "self._require_open()\nreturn self",
        "__exit__": """
del exc_value, traceback
if exc_type is None:
    self.close()
    return
with suppress(BaseException):
    self.close()
""",
        "close": """
if self._closed:
    return
self._closed = True
self._release_cached()
""",
        "_release_cached": """
prepared = self._cached_prepared
self._cached_prepared = None
self._cached_state = None
if prepared is not None:
    prepared.close()
""",
    }
    for name, code in expected.items():
        (method,) = [x for x in owner.body if isinstance(x, ast.FunctionDef) and x.name == name]
        names = ["self", "exc_type", "exc_value", "traceback"] if name == "__exit__" else ["self"]
        require(
            not method.decorator_list
            and [x.arg for x in method.args.args] == names
            and statements(body(method)) == code.strip(),
            name,
        )


def project(source: str) -> str:
    """Check argument flow and read factory identities in lexical branch order."""
    module = ast.parse(source)
    *imports, owner = module.body[1:]
    if not isinstance(owner, ast.ClassDef):
        raise ValueError("missing VM class")
    require(
        statements(imports)
        == """
from typing import cast
from qulomb import Precision
from quri_parts.circuit import NonParametricQuantumCircuit
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.estimator import Estimatable
from quri_parts.core.state import CircuitQuantumState, QuantumStateVector
from quri_vm.simulator import LogicalCircuitSimulator
from ._types import CircuitLike, SamplerResult
from .density import create_density_matrix_estimator
from .estimator import ExactEstimate, create_vector_estimator
from .sampler import create_stochastic_vector_sampler, create_vector_sampler
""".strip()
        and ast.get_docstring(module) is not None,
        "VM imports",
    )
    calls = sorted(
        (
            x
            for x in ast.walk(owner)
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in FACTORIES
        ),
        key=lambda x: x.lineno,
    )
    sample, trajectory, density, vector = [FACTORIES[ast.unparse(x.func)] for x in calls]
    for call in calls:
        call.func = ast.Name(id="factory", ctx=ast.Load())
    owner.body = body(owner)
    for method in owner.body:
        if isinstance(method, ast.FunctionDef):
            method.body = body(method)
    expected = ast.parse("""
class QulombSimulator(LogicalCircuitSimulator):
    def __init__(self, *, device: str, precision: Precision | str = "f32") -> None:
        self._device = device
        self._precision = precision
    def sample(self, circuit: NonParametricQuantumCircuit, shots: int,
               noise_model: NoiseModel | None = None) -> SamplerResult:
        if noise_model is None:
            sampler = factory(device=self._device, precision=self._precision)
        else:
            sampler = factory(noise_model, device=self._device, precision=self._precision)
        return sampler(cast(CircuitLike, circuit), shots)
    def estimate(self, estimatable: Estimatable, state: CircuitQuantumState | QuantumStateVector,
                 noise_model: NoiseModel | None = None) -> ExactEstimate:
        if noise_model is not None:
            estimate = factory(noise_model, device=self._device, precision=self._precision)
            return estimate(estimatable, state)
        with factory(device=self._device, precision=self._precision) as estimator:
            return estimator(estimatable, state)
""")
    require(ast.dump(owner) == ast.dump(expected.body[0]), "VM argument or control flow")
    return f"""
def source (d : String) (p : A) (n : Option A) (j : Job A) : Call A :=
  match j with
  | .sample c k =>
    if n.isNone then ⟨.{sample},d,p,none,.sample c k,false⟩
    else ⟨.{trajectory},d,p,n,.sample c k,false⟩
  | .estimate o s =>
    if n.isSome then ⟨.{density},d,p,n,.estimate o s,false⟩
    else ⟨.{vector},d,p,none,.estimate o s,true⟩
"""


def prove(source: str, order: bool = False) -> subprocess.CompletedProcess[str]:
    """Compile the exact extraction against the independent specification."""
    proof = (HERE / "Routes.lean").read_text().replace("-- EXTRACTED", project(source))
    names = ["routes", "before_entry", "entered"]
    if order:
        proof = "import Check\n" + proof + (HERE / "Order.lean").read_text()
        names.append("public_calls")
    proof += "".join(f"\n#print axioms QuriVM.{name}" for name in names)
    return subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin", "Routes.lean"],
        input=proof,
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> None:
    """Run the positive proof and mutations on the checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--order", action="store_true", help="use freshly built observables on LEAN_PATH"
    )
    args = parser.parse_args()
    vm = (PACKAGE / "vm.py").read_text()
    estimator = (PACKAGE / "estimator.py").read_text()
    check_exit(estimator)
    result = prove(vm, args.order)
    require(
        result.returncode == 0 and "sorryAx" not in result.stdout, result.stdout + result.stderr
    )
    print(result.stdout.strip())
    for old, new in [
        ("create_vector_sampler(", "create_stochastic_vector_sampler("),
        ("create_density_matrix_estimator(", "create_vector_estimator("),
    ]:
        bad = prove(vm.replace(old, new))
        require(bad.returncode != 0 and "rfl" in bad.stdout, "route mutation survived")
    for check, source, old, new in [
        (project, vm, "device=self._device", "device='cpu'"),
        (project, vm, "precision=self._precision", "precision='f32'"),
        (project, vm, "circuit), shots", "circuit), 1"),
        (project, vm, "estimatable, state", "state, estimatable"),
        (project, vm, "noise_model is None", "not noise_model"),
        (check_exit, estimator, "with suppress(BaseException):", "if True:"),
    ]:
        try:
            check(source.replace(old, new))
        except ValueError:
            continue
        raise ValueError(f"undetected mutation: {old}")
    print("VM routes, argument flow and exit policy checked; 8 mutations rejected")


if __name__ == "__main__":
    main()
