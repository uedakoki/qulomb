"""Project binding, ordinary execution and the public overlap consumers."""

import ast
import runpy
import sys
from hashlib import sha256
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

from extract_estimator_helpers import ESTIMATOR, admitted_sources
from extract_overlap import extract as extract_overlap
from extract_shot_boundary import same_statements

CORE_STATE = "core/state/state_parametric.py"
VECTOR_STATE = "core/state/state_vector_parametric.py"
VECTOR_SHA256 = "55fda2aea1326f1c30748f081aec425a822a13d4e1693be93d042a3a2a72a275"
FACTORY = "create_vector_overlap_weighted_sum_estimator"
BINDERS = (
    (CORE_STATE, "ParametricCircuitQuantumState", "GeneralCircuitQuantumState"),
    (VECTOR_STATE, "ParametricQuantumStateVector", "QuantumStateVector"),
)


def checked_public_source(root: Path, path: str) -> bytes:
    """Reuse the existing authority for the actual public overlap sources."""
    manifest = root / "verification/pauli-egress/sources.sha256"
    (expected,) = [
        digest
        for digest, relative, role in (
            line.split() for line in manifest.read_text().splitlines() if line and line[0] != "#"
        )
        if relative == path and role == "*"
    ]
    body = (root / path).read_bytes()
    if sha256(body).hexdigest() != expected:
        raise SystemExit(f"changed public overlap source: {path}")
    return body


def lower_result(root: Path) -> str:
    """Bind the actual public data carrier, not just its import name."""
    body = checked_public_source(root, "python/qulomb_quri/_estimator_result.py")
    (result,) = [
        node
        for node in ast.parse(body).body
        if isinstance(node, ast.ClassDef) and node.name == "ExactEstimate"
    ]
    fields = ast.parse("value: complex\nerror: float = 0.0").body
    if (
        result.bases
        or result.keywords
        or [ast.unparse(decorator) for decorator in result.decorator_list]
        != ["dataclass(frozen=True)"]
        or not ast.get_docstring(result)
        or not same_statements(result.body[1:], fields)
    ):
        raise SystemExit("unsupported public overlap result shape")
    return """namespace ParametricOverlap
def sourceEstimate (value : A) : Prod A Rat := (value, 0)
end ParametricOverlap"""


def state_sources(admitted: dict[str, bytes]) -> dict[str, bytes]:
    """Use the QURI classes actually exported by the lock-matched package."""
    core = distribution("quri-parts-core")
    public = import_module("quri_parts.core.state")
    found = {}
    for relative, parameterized, bound in BINDERS:
        path = core.locate_file(f"quri_parts/{relative}").resolve()
        module = import_module("quri_parts." + relative.removesuffix(".py").replace("/", "."))
        if (
            module.__file__ is None
            or Path(module.__file__).resolve() != path
            or getattr(module, parameterized) is not getattr(public, parameterized)
            or getattr(module, bound) is not getattr(public, bound)
        ):
            raise SystemExit(f"changed active QURI overlap state binding: {relative}")
        body = path.read_bytes()
        if (relative == CORE_STATE and body != admitted[CORE_STATE]) or (
            relative == VECTOR_STATE and sha256(body).hexdigest() != VECTOR_SHA256
        ):
            raise SystemExit(f"changed reviewed QURI overlap state binder: {relative}")
        found[relative] = body
    return found


def lower_binders(sources: dict[str, bytes]) -> str:
    """Only the reached forwarded point and the bound owner's constructor are lowered."""
    branches = []
    for relative, parameterized, bound in BINDERS:
        (cls,) = [
            n
            for n in ast.parse(sources[relative]).body
            if isinstance(n, ast.ClassDef) and n.name == parameterized
        ]
        (fn,) = [
            n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "bind_parameters"
        ]
        args = (
            "self._n_qubits, self.vector, circuit"
            if relative == VECTOR_STATE
            else "self._n_qubits, circuit"
        )
        prefix = "circuit = self.parametric_circuit.bind_parameters"
        owner = ".vector width vector" if relative == VECTOR_STATE else ".circuit width"
        for argument, suffix in (("params", ""), ("tuple(reversed(params))", ".reverse")):
            expected = ast.parse(f"{prefix}({argument})\nreturn {bound}({args})").body
            if not fn.decorator_list and same_statements(fn.body[1:], expected):
                branches.append(
                    f"  | {owner} => (bind point{suffix}).bind fun circuit =>\n"
                    f"      (construct ({owner}) circuit).map fun _ => ⟨{owner}, circuit⟩"
                )
                break
        else:
            raise SystemExit(f"unsupported original point or state constructor: {parameterized}")
    return (
        """namespace ParametricOverlap

inductive Owner (V : Type) where
  | circuit (width : Nat)
  | vector (width : Nat) (initial : V)

structure Bound (V C : Type) where
  owner : Owner V
  circuit : C

def sourceStateBind (bind : List P → Except E C)
    (construct : Owner V → C → Except E Unit)
    (point : List P) : Owner V → Except E (Bound V C)
"""
        + "\n".join(branches)
        + "\nend ParametricOverlap"
    )


def lower(source: bytes) -> str:
    """Map the exact eager two-sided binding and downstream call to Lean."""
    name = "create_parametric_overlap_weighted_sum_estimator"
    (fn,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name and not node.decorator_list
    ]
    if (
        fn.type_params
        or ast.unparse(fn.args) != "estimator: OverlapWeightedSumEstimator[_StateT]"
        or not same_statements(
            fn.body,
            ast.parse(
                """
def parametric_estimator(
    kets: tuple[_ParametricStateT, Sequence[Sequence[float]]],
    bras: tuple[_ParametricStateT, Sequence[Sequence[float]]],
    weights: Sequence[complex],
) -> Estimate[complex]:
    bound_kets = [
        cast(_StateT, kets[0].bind_parameters(params)) for params in kets[1]
    ]
    bound_bras = [
        cast(_StateT, bras[0].bind_parameters(params)) for params in bras[1]
    ]
    return estimator(bound_kets, bound_bras, weights)
return parametric_estimator
"""
            ).body,
        )
    ):
        raise SystemExit("unsupported QURI parametric overlap binding")
    return """namespace ParametricOverlap

def sourceBindCall
    (ket : K → Except E A) (bra : B → Except E D)
    (base : List A → List D → List W → Except E R)
    (ks : List K) (bs : List B) (weights : List W) : Except E R := do
  let boundKets ← ks.mapM ket
  let boundBras ← bs.mapM bra
  base boundKets boundBras weights

end ParametricOverlap"""


def ordinary_sources(root: Path, handoff: dict, control: str) -> str:
    """Compose existing checked projections in the parametric gate's Lean unit."""
    import extract_host_state_numbers as host
    import extract_initial_state_handoff as initial

    pair = root / "verification/pair-index"
    owned = pair.parent / "overlap-handoff"
    handoff["_check_error_custody"](root)
    handoff["_require_binding"](
        root, "qulomb_quri/__init__.py", "estimator", "create_vector_overlap_estimator"
    )
    if handoff["fingerprints"](root) != (owned / "sources.sha256").read_text():
        raise SystemExit("ordinary overlap preflight changed")
    host._check_owner_exposure(root)
    host._check_native_return_build(root)
    checked_public_source(root, "python/qulomb_quri/convert.py")
    # Reuse the concrete checker's emitted loop without importing a native
    # extension into this source-only gate. Its catalog probes run separately.
    checker = ast.parse((pair / "check_quri_concrete.py").read_text())
    (loop,) = [
        n.value
        for n in ast.walk(checker)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and n.value.startswith("\nnamespace ConcreteCircuit\n")
    ]
    return "\n".join(
        (
            loop,
            (pair / "ConcreteCircuit.lean").read_text(),
            initial.lower(root),
            (pair / "InitialStateHandoff.lean").read_text(),
            host.check_materialization(root),
            host.lower(
                (root / "crates/qulomb-python/src/statevector.rs").read_text(),
                (root / "python/qulomb/statevector.py").read_text(),
            ),
            (pair / "HostStateNumbers.lean").read_text(),
            host.check_publication(root),
            host._NATIVE_OWNER_PROJECTION,
            (pair.parent / "state-ownership/RawPublication.lean").read_text(),
            "namespace OverlapHandoff",
            handoff["quri_transport"](reverse=False),
            handoff["_ordinary_propagation"](root),
            "example : sourceStops = [true, true, true] := rfl",
            "end OverlapHandoff",
            lower_routes(root, control),
        )
    )


def lower_routes(root: Path, control: str) -> str:
    """Recognize ordinary plan selection and ordered, fallible readback phases."""
    from extract_initial_state_handoff import _rust

    core = "crates/qulomb-core/src/simulator"
    cuda = "runtime/cuda/execution"
    # HostPlan::build selects the largest (arity, f64) at Metal >=3 / CUDA >=2.
    # One device plane is 4*4^arity bytes. Conversion adds two host planes
    # only for f64. Staging is per gate, outside the conversion guard.
    for path, names, digest in (
        (
            "plan",
            (
                "build",
                "largest_unitary",
                "validate_gate_capabilities",
                "new_with_readback_and_fusion",
                "new_with_readback_and_output_phase",
            ),
            "fce347f7ab44c9894fee619548022195f497c06e0b13e78c88515b3516a0941a",
        ),
        (
            "cpu/execution",
            ("cpu_plan_backend",),
            "e8eacfde028b5830662528ac8f19701feeb7de2f6b9581f8f61639ee9f10a264",
        ),
        (
            "resource",
            ("unitary_plane_bytes", "cuda_unitary_staging_bytes"),
            "a58c4b60f0e94523aaca181243528b7f1c5d7e5ac09cf1c94f405cd491974b2c",
        ),
        (
            "dispatch",
            ("validate_precision", "uses_device_allocations"),
            "fd1f62a5a93fbb50dcf9c7fa32ddb870eb5a7ad11c3cfedcd73922da4f7abdf0",
        ),
        (
            cuda,
            ("cuda_f32_norm_accepted", "within_amplitude_tolerance"),
            "3b28d11937eeab40be345903dc7a1353ed9639a95417aae04d4bfb3aa822870b",
        ),
    ):
        if sha256(_rust(root, f"{core}/{path}.rs", names).encode()).hexdigest() != digest:
            raise SystemExit(f"changed ordinary plan or CUDA validation: {path}")

    def stages(path: str, names: tuple[str, ...], tokens: list[str]) -> str:
        body = _rust(root, f"{core}/{path}.rs", names)
        if control == "--early-decode" and path == "metal/execution":
            # Exchange two fallible operations after admitting the complete stock body.
            read = "    let im = read_buffer(&execution.client, execution.im_handle)?;\n"
            decode = (
                '    let re = checked_readback::<f32>(&re, execution.len, "statevector real")?;\n'
            )
            if body.count(read) != 1 or body.count(decode) != 1:
                raise SystemExit("missing competing Metal read/decode")
            body = body.replace(read, "").replace(decode, decode + read)
        phases = ["sync", "readReal", "readImag", "decodeReal", "decodeImag", "finite", "mass"]
        order = [phases[i] for i in sorted(range(len(tokens)), key=lambda i: body.index(tokens[i]))]
        return "[" + ", ".join("." + phase for phase in order) + "]"

    metal = stages(
        "metal/execution",
        ("run_with_options_and_metrics_inner",),
        [
            "sync_client(",
            "let re = read_buffer",
            "let im = read_buffer",
            "let re = checked_readback",
            "let im = checked_readback",
        ],
    )
    gpu = stages(
        cuda,
        ("execute_to_device", "readback_statevector", "from_readback", "validate_components"),
        [
            "sync_client(",
            ".read_one(buffers.real",
            ".read_one(buffers.imag",
            "real: decode_f32_readback",
            "imag: decode_f32_readback",
            "!value.is_finite()",
            "!cuda_f32_norm_accepted",
        ],
    )
    # Both AST-checked factories have the same reaching definitions.
    estimator = checked_public_source(root, "python/qulomb_quri/estimator.py").decode()
    if control == "--stale-pair":
        estimator = estimator.replace(
            "np.vdot(bra_vector, ket_vector)", "np.vdot(ket_vector, ket_vector)"
        )
    (operand,) = {
        ast.unparse(n.args[0])
        for n in ast.walk(ast.parse(estimator))
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "np.vdot"
    }
    bra = {"bra_vector": "b", "ket_vector": "k"}[operand]
    return f"""namespace ParametricOverlap
inductive Phase where
  | sync | readReal | readImag | decodeReal | decodeImag | finite | mass
def sourceMetal : List Phase := {metal}
def sourceCuda : List Phase := {gpu}
def sourceScore (k {"b" if bra == "b" else "_b"} : List Overlap.C) := Overlap.pyValue ({bra}.zip k)
def sourcePreflight (lengthError : E) (check : Prod S S → Option E)
    (ks bs : List S) (ws : List Overlap.C) : Option E :=
  if ks.length = bs.length ∧ ks.length = ws.length then
    (ks.zip bs).findSome? check
  else some lengthError

def sourceVisit (run : Nat → S → Except E (List Overlap.C)) (i : Nat) (k b : S) :
    Prod (List (Prod Nat S)) (Except E Rat) :=
  match run i k with
  | .error e => ([(i, k)], .error e)
  | .ok x => ([(i, k), (i+1, b)], (run (i+1) b).map (sourceScore x))
end ParametricOverlap"""


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    handoff = runpy.run_path(str(root / "verification/overlap-handoff/check.py"))
    handoff["_require_binding"](root, "qulomb_quri/__init__.py", "estimator", FACTORY)
    handoff["_require_binding"](
        root, "qulomb_quri/estimator.py", "_estimator_result", "ExactEstimate"
    )
    controls = sys.argv[1:]
    if controls[:1] == ["--runtime"]:
        controls = controls[1:]
    admitted = admitted_sources(ESTIMATOR, CORE_STATE)
    binders = state_sources(admitted)
    if controls == ["--reverse-qsv-point"]:
        # Isolated source variation after authenticating the installed stock.
        before = b"self.parametric_circuit.bind_parameters(params)"
        if binders[VECTOR_STATE].count(before) != 1:
            raise SystemExit("concrete QSV binder control no longer uniquely matches")
        binders[VECTOR_STATE] = binders[VECTOR_STATE].replace(
            before, b"self.parametric_circuit.bind_parameters(tuple(reversed(params)))"
        )
    elif controls not in ([], ["--early-decode"], ["--stale-pair"]):
        raise SystemExit("unknown overlap control")
    # _evaluate calls _convert_state before Simulator.run. Its selected
    # input vector must not be replaced behind otherwise unchanged call sites.
    checked_public_source(root, "python/qulomb_quri/state.py")
    result = lower_result(root)
    print(extract_overlap(root / "python/qulomb_quri/estimator.py"))
    print(lower(admitted[ESTIMATOR]))
    print(lower_binders(binders))
    print(result)
    print(ordinary_sources(root, handoff, next(iter(controls), "")))
