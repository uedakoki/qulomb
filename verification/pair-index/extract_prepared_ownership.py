"""Link identity hits and detach-before-close to the audited estimator source.

This checks local control flow, not arbitrary Python rebinding, QURI inputs,
native storage ownership, or Python/NumPy internals.
"""

import ast
import hashlib
import re
import sys
from pathlib import Path

from extract_initial_state_handoff import lower as check_initial_state_handoff
from extract_shot_boundary import same_statements

# Freeze only the callbacks consumed by this ownership/accounting proof.
# Digests are review guards, not Python/Rust-to-Lean translation.
BOUNDARY = (
    (
        "python/qulomb_quri/_estimator_execution.py",
        "",
        "_estimate_native_z_only_terms _estimate_native_general_pauli_terms",
        "4c070e6afb6743c8471ac279fc744292c0b7741fd4f6244bf88310e36e348dc5",
    ),
    (
        "python/qulomb/simulator.py",
        "Simulator",
        "_prepare_state",
        "b4a75f3fa5a41e96fd2b3132e94556ef106315ce068a9e2c27156e609f965f2c",
    ),
    (
        "python/qulomb/_prepared_state.py",
        "_PreparedState",
        "__init__ _single_term_z_expectation _multi_term_z_expectations "
        "_general_pauli_expectations _run_no_readback _accounting close dispose __enter__ "
        "__exit__ __del__ "
        "_marginal_probabilities",
        "ffef6554acc88699c7ea11b192e39d3e88e6fd2222f28ebf20d65e7259f36259",
    ),
    (
        "python/qulomb/_error_translation.py",
        "",
        "raise_public_native_error",
        "30da0fe994a06d19d32cb6225ad9ff6139f1dfc7844734c6259140a66226c565",
    ),
    (
        "crates/qulomb-python/src/simulator.rs",
        "",
        "prepare_state",
        "4a0bd0bb8d52b2c09ce1c7b1b249b41f4895a3fe0d37ad19dfd3ac8402df9c32",
    ),
    (
        "crates/qulomb-python/src/simulator/request.rs",
        "",
        "as_borrowed",
        "6b3c336540207ca7df948c9687f38366c1267b6a7eef3d8ecdcc038919facf08",
    ),
    (
        "crates/qulomb-python/src/simulator/core.rs",
        "",
        "prepare_state",
        "2ce357954c1423aa84c4b7ce25db38be4d366e8ee3638da82c38f19c13200b92",
    ),
    (
        "crates/qulomb-python/src/simulator/prepared.rs",
        "",
        "new reduction_payload single_term_z_expectation multi_term_z_expectations "
        "general_pauli_expectations run_no_readback close dispose accounting "
        "marginal_probabilities",
        "76b4322801ced3f0a20e7502edfdceae25402463c14c1481d559377bd4037651",
    ),
    (
        "crates/qulomb-core/src/simulator/prepared.rs",
        "",
        "ensure_live dispose_with dispose drop preflight_reduction_accounting "
        "commit_reduction_accounting accounting single_term_z_expectation "
        "multi_term_z_expectations general_pauli_expectations run_no_readback "
        "marginal_probabilities",
        "1d9abc962157db05bef74d28b0ef85856a852f4cf5eaffd47a11f4fa88607480",
    ),
    (
        "crates/qulomb-core/src/simulator/metal/device.rs",
        "",
        "sync_client",
        "79bf724e6047e3802ec475b68b74ed9cf42340be4ba96e462f6bb9b1a70f31fe",
    ),
    (
        "crates/qulomb-core/src/simulator/metal/prepared.rs",
        "",
        "prepare_state synchronize close best_effort_close synchronize_then_release "
        "best_effort_release",
        "a388389ed37103ca38b45b7d8e09e75823275de88f2e51020ca8d59cf8ce20cc",
    ),
    (
        "crates/qulomb-core/src/simulator/cpu/prepared.rs",
        "",
        "prepare_state",
        "cd115021d5a7adfc981fb225e8f70ec8875ad6f7de738beb77647a0057f2f5de",
    ),
    (
        "crates/qulomb-core/src/simulator/dispatch.rs",
        "",
        "prepare_cuda_f32 prepare_cuda prepare_vulkan",
        "a37cac85270dd595b835bb9cc088e9bf701ff169b3ee0a3673001f2d54cc7e2b",
    ),
    (
        "crates/qulomb-core/src/simulator/runtime.rs",
        "",
        "prepare_cuda_f32",
        "fd303f2a308a51f660d829e55f9bc5b407c59a2b2e2af7ab3ec2200c89d18b37",
    ),
    (
        "crates/qulomb-core/src/simulator/runtime/cuda/execution.rs",
        "",
        "prepare_f32 synchronize close best_effort_close sync_client",
        "424fa3db832b3e297951339014f48e1bfa4305c6660cac17607ac6d07aa63137",
    ),
)


def _python_function(source: str, cls: str, name: str) -> ast.FunctionDef:
    nodes = ast.parse(source).body
    if cls:
        (owner,) = [item for item in nodes if isinstance(item, ast.ClassDef) and item.name == cls]
        nodes = owner.body
    (function,) = [
        node
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]
    if not isinstance(function, ast.FunctionDef):
        raise ValueError(f"unexpected async forwarding function: {name}")
    return function


def _rust_function(source: str, name: str) -> str:
    # Bind full named fragments including literals, without claiming to parse Rust.
    # Their bodies close at the same indentation as the declaration.
    (match,) = re.finditer(
        rf"^(?P<indent> *)(?P<item>[^\n]*\bfn {name}(?:<[^>]+>)?\([\s\S]+?^\1\}})",
        source,
        re.MULTILINE,
    )
    return match["item"]


def check_boundary(root: Path) -> None:
    """Recheck the prepare, borrow, report, and release bodies used at this boundary."""
    # Reuse the checked normalization, native_args slots and owned plane split.
    # The prepared-only borrowed-state handoff is checked in BOUNDARY below.
    check_initial_state_handoff(root)
    for file, cls, names, expected in BOUNDARY:
        source = (root / file).read_text(encoding="utf-8")
        try:
            fragments = [
                ast.dump(_python_function(source, cls, name))
                if file.endswith(".py")
                else _rust_function(source, name)
                for name in names.split()
            ]
        except ValueError as exc:
            raise SystemExit(f"Unsupported prepared boundary: {file} ({names})") from exc
        if hashlib.sha256("\0".join(fragments).encode()).hexdigest() != expected:
            raise SystemExit(f"Unsupported prepared boundary: {file} ({names})")


def check(path: Path, *, batch: bool = False) -> str:
    """Check the audited owner method fragments and emit their local model."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (owner,) = [
        item
        for item in tree.body
        if isinstance(item, ast.ClassDef) and item.name == "_VectorEstimator"
    ]
    if owner.bases or owner.keywords or owner.decorator_list:
        raise SystemExit("Unsupported estimator owner")

    def body(name: str, args: str) -> list[ast.stmt]:
        (method,) = [
            n
            for n in owner.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
        ]
        if (
            not isinstance(method, ast.FunctionDef)
            or method.decorator_list
            or ast.unparse(method.args) != args
        ):
            raise SystemExit(f"Unsupported estimator method: {name}")
        return method.body[bool(ast.get_docstring(method)) :]

    def require(actual: list[ast.stmt], expected: str, name: str) -> None:
        if not same_statements(actual, ast.parse(expected).body):
            raise SystemExit(f"Unsupported estimator ownership: {name}")

    prepare = body("_prepare_for", "self, state: _EstimatorState")
    require(
        prepare[:2],
        """
if self._cached_state is state and self._cached_prepared is not None:
    if isinstance(state.circuit, _CompiledCircuit):
        state.circuit.freeze()
    return
self._release_cached()
""",
        "hit and miss",
    )
    require(
        prepare[-3:],
        """
prepared = simulator._prepare_state(*prepare_args)
self._cached_prepared = prepared
self._cached_state = state
""",
        "prepared publication",
    )
    require(
        prepare[2:-3],
        """
if isinstance(state, QuantumStateVector):
    converted_circuit = convert_circuit(cast(CircuitLike, state.circuit))
else:
    converted_circuit = convert_circuit(cast(CircuitLike, state.circuit))
    initial_state = None
simulator = Simulator(device=self._device, precision=self._precision)
if isinstance(state, QuantumStateVector):
    _, initial_state = _convert_state(state, self._precision, converted_circuit=converted_circuit)
prepare_args = (
    (converted_circuit,) if initial_state is None else (converted_circuit, initial_state)
)
""",
        "snapshot identity and prepare arguments",
    )
    (factory,) = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name == "create_vector_estimator"
    ]
    if (
        not isinstance(factory, ast.FunctionDef)
        or factory.decorator_list
        or ast.unparse(factory.args) != "*, device: str, precision: Precision | str='f32'"
        or not ast.get_docstring(factory)
    ):
        raise SystemExit("Unsupported estimator ownership: public factory")
    require(
        factory.body[1:],
        "return _VectorEstimator(device=device, precision=precision)",
        "public owner handoff",
    )
    require(
        body("__init__", "self, *, device: str, precision: Precision | str='f32'"),
        """
self._device = device
self._precision = precision
self._cached_state: _EstimatorState | None = None
self._cached_prepared: Any | None = None
self._closed = False
""",
        "initial slot",
    )
    require(
        body("_release_cached", "self"),
        """
prepared = self._cached_prepared
self._cached_prepared = None
self._cached_state = None
if prepared is not None:
    prepared.close()
""",
        "detach and release",
    )
    require(
        body("close", "self"),
        """
if self._closed:
    return
self._closed = True
self._release_cached()
""",
        "close",
    )
    require(
        body("_require_open", "self"),
        """
if self._closed:
    raise BackendContractError(
        "estimator is closed", error_code="invalid_input", category="invalid"
    )
""",
        "closed result",
    )
    require(
        body("_release_cached_best_effort", "self"),
        """
with suppress(BaseException):
    self._release_cached()
""",
        "best-effort release",
    )
    call = body("__call__", "self, operator: object, state: _EstimatorState")
    require(
        call[:-3],
        """
self._require_open()
quri_state = _require_estimator_state(state)
converted = convert_operator(operator)
_validate_term_indices_within_state(converted.terms, qubit_count=quri_state.qubit_count)
all_z_only = all(_execution._is_z_only_term(term) for term, _ in converted.terms)
""",
        "call preflight",
    )
    handoff = """
if converted.terms:
    self._prepare_for(quri_state)
else:
    self._release_cached()
"""
    selector = "state"
    stale = "self._cached_state if self._cached_state is not None else quri_state"
    if batch and same_statements(call[-3:-2], ast.parse(handoff.replace("quri_state", stale)).body):
        selector = "_cached.getD state"
    else:
        require(call[-3:-2], handoff, "call handoff")
    execution = call[-2]
    if not isinstance(execution, ast.Try) or execution.orelse or execution.finalbody:
        raise SystemExit("Unsupported estimator ownership: execution boundary")
    require(
        execution.body,
        """
if all_z_only:
    estimate = _execution._estimate_native_z_only_terms(
        device=self._device, precision=self._precision,
        state=cast(CircuitStateLike, quri_state), terms=converted.terms,
        capability="multi_term_z_only_native_reduction", prepared_state=self._cached_prepared,
    )
else:
    estimate = _execution._estimate_native_general_pauli_terms(
        device=self._device, precision=self._precision,
        state=cast(CircuitStateLike, quri_state), terms=converted.terms,
        capability="general_pauli_native_reduction", prepared_state=self._cached_prepared,
    )
""",
        "execution handoff",
    )
    handler = ast.parse("""
try:
    pass
except BaseException:
    self._release_cached_best_effort()
    raise
""").body[0]
    if not isinstance(handler, ast.Try):
        raise SystemExit("Invalid expected handler")
    if list(map(ast.dump, handler.handlers)) != list(map(ast.dump, execution.handlers)):
        raise SystemExit("Unsupported estimator ownership: prepared execution failure")
    require(call[-1:], "return _to_exact_estimate(estimate)", "call result")
    require(
        body("__enter__", "self"),
        """
self._require_open()
return self
""",
        "context uses the same open owner",
    )
    require(
        body(
            "__exit__",
            "self, exc_type: type[BaseException] | None, "
            "exc_value: BaseException | None, traceback: object",
        ),
        """
del exc_value, traceback
if exc_type is None:
    self.close()
    return
with suppress(BaseException):
    self.close()
""",
        "context exit preserves body error",
    )
    require(
        body("__del__", "self"),
        """
with suppress(BaseException):
    self.close()
""",
        "finalizer",
    )
    return f"""namespace PreparedOwnership

def sourceOwner (_cached : Option Nat) (state : Nat) : Nat := {selector}

def sourceHit (cachedState : Option Nat) (hasPrepared : Bool) (state : Nat) : Bool :=
  cachedState == some state && hasPrepared

def sourceDetach (cachedPrepared : Option Nat) :
    Prod (Option Nat) (Prod (Option Nat) (Option Nat)) :=
  (none, none, cachedPrepared)

def sourceStop (alreadyClosed : Bool) : Prod Bool Bool :=
  if alreadyClosed then (true, false) else (true, true)

def sourceCleanup (executionOK : Bool) : Bool := !executionOK

end PreparedOwnership
"""


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        check_boundary(Path(sys.argv[2]))
    print(check(Path(sys.argv[1]), batch=sys.argv[3:] == ["--quri-batch"]), end="")
