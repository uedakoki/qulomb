"""Project the audited array injection boundary, not arbitrary Python or Rust."""

import ast
import re
import sys
from collections.abc import Iterator
from fractions import Fraction
from hashlib import sha256
from pathlib import Path


def _python(root: Path, path: str, names: tuple[str, ...]) -> str:
    tree = ast.parse((root / path).read_text())
    selected = (
        list(tree.body)
        if not names
        else [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    )
    if names and sorted(n.name for n in selected) != sorted(names):
        raise SystemExit(f"changed source declarations: {path}")
    return ast.dump(ast.Module(body=selected, type_ignores=[]))


def _rust(root: Path, path: str, names: tuple[str, ...]) -> str:
    source = (root / path).read_bytes().decode()
    bodies = []
    for name in names:
        constructor = r"#\[new\]\n\1" if name == "new" else ""
        ((_, body),) = re.findall(
            rf"(?ms)^([ ]*){constructor}(?:(?:pub(?:\([^)]*\))?)(?: const)? )?fn {name}\b"
            rf"([^{{]*\{{.*?^\1}})",
            source,
        )
        # A leading space in an accepted token such as "f32" changes what
        # actually reaches the request parser. Keep each matched body exact.
        bodies.append(body)
    return "\n".join(bodies)


# Each fingerprint admits the named full audited definitions, not just a found
# token/last return. Library implementations and dynamic rebinding are outside.
PYTHON = {
    "python/qulomb_quri/state.py": (),
    "python/qulomb/_simulator_input.py": ("normalize_initial_state", "_normalize_statevector"),
    "python/qulomb/_protocols.py": (),
    "python/qulomb/simulator.py": (
        "__init__",
        "run",
        "_run_with_gate_fusion",
        "_prepare_initial_state",
    ),
}
RUST = {
    "crates/qulomb-python/src/simulator.rs": ("new", "run"),
    "crates/qulomb-python/src/simulator/request.rs": (
        "parse_precision",
        "prepare_initial_state",
        "try_split_complex32",
        "try_split_complex64",
    ),
    "crates/qulomb-core/src/simulator/plan.rs": (
        "validate_interleaved_statevector_f32",
        "validate_interleaved_statevector_f64",
        "validate_interleaved_f32",
        "validate_interleaved_f64",
        "bounded_norm_contribution_f64",
    ),
    "crates/qulomb-core/src/statevector.rs": ("state_len",),
}
FINGERPRINTS = {
    "python/qulomb_quri/state.py": (
        "94dd660600f5a53fd218223b93a67dd3dc157294eae2fc819be309c1c4e16cdd"
    ),
    "python/qulomb/_simulator_input.py": (
        "2b848b8d50f751a6ac7c2cf1e864dccec2dc44a8ad423f0906e5cb0f3a26d4d3"
    ),
    "python/qulomb/_protocols.py": (
        "dcb4961ae96bc7ae6f08737d7f51faf5905283b4482ee93cb904025cd9e74254"
    ),
    "python/qulomb/simulator.py": (
        "56e90d24fa6a79b8fa9e782725ad76cc8bf527db5ee624c2994a1e074eb95e72"
    ),
    "crates/qulomb-python/src/simulator.rs": (
        "836e5b2880f042c4ae3ef9feec8e3690b419953bab5abfeec5cfab14aa907dbd"
    ),
    "crates/qulomb-python/src/simulator/request.rs": (
        "55b7a68c2e5b453155a3c142e3cbd19ada27713ee2e07aef159883db720bc844"
    ),
    "crates/qulomb-core/src/simulator/plan.rs": (
        "81a81860c9bdb6225f67d425697833f400aa5c5fb365c644eb4783c5f40fa2d3"
    ),
    "crates/qulomb-core/src/statevector.rs": (
        "327e92ea99079f7b46a57de59647f01aa4dce3172b5d3ad746d292877ca1f71f"
    ),
}


def _snapshots(root: Path) -> Iterator[tuple[str, str]]:
    for reader, files in ((_python, PYTHON), (_rust, RUST)):
        for path, names in files.items():
            yield path, sha256(reader(root, path, names).encode()).hexdigest()


def lower(root: Path) -> str:
    """Check the audited definitions before emitting their ordered projection."""
    for path, actual in _snapshots(root):
        if actual != FINGERPRINTS[path]:
            raise SystemExit(f"changed array handoff implementation: {path}")
    return """namespace InitialStateHandoff

-- Rust plan.rs decides shape, finite and norm (exact rounding is a premise).
-- request.rs next compares variant and precision, then reserves and splits.
inductive Outcome where
  | shape | nonfinite | norm | precision | resource | accepted
  deriving DecidableEq

inductive Precision where
  | f32 | f64
  deriving DecidableEq

-- _simulator_input.py leaves both supported complex dtypes unchanged.
-- QURI state.py selects the native dtype before the same call.
def sourcePrecision (quri : Bool) (requested stored : Precision) : Precision :=
  if quri then requested else stored

def sourceAdmission (n count : Nat) (finite norm dtype memory : Bool) : Outcome :=
  if count ≠ n then .shape
  else if !finite then .nonfinite
  else if !norm then .norm
  else if !dtype then .precision
  else if !memory then .resource
  else .accepted

-- StateVector takes a typed sequence: QURI's explicit input cast is select,
-- direct Python's same-dtype path uses id. Use SV-HOST-001 for split/readback.
-- Widen represents the outward conversion on the accepted, unmodified path;
-- an actual gate action and any repair have separate proof obligations.
def sourceRoundtrip (select : A → B) (widen : B → C) (values : List (Prod A A)) :
    List (Prod C C) :=
  List.zipWith Prod.mk
    (values.map (fun z => widen (select z.1)))
    (values.map (fun z => widen (select z.2)))

end InitialStateHandoff"""


_PLAN = "crates/qulomb-core/src/simulator/plan.rs"
_REDUCTION = "crates/qulomb-core/src/simulator/reduction.rs"
_REQUEST = "crates/qulomb-python/src/simulator/request.rs"
# Bind active enclosing Rust/Python modules, not a body a disabled decoy can match.
# Reuse only the directly reached existing pinned inputs; shot semantics are not used.
_FUSION_INPUTS = (
    _PLAN,
    "crates/qulomb-core/src/simulator/mod.rs",
    "crates/qulomb-core/src/simulator/cpu.rs",
    "crates/qulomb-core/src/simulator/cpu/execution.rs",
    "crates/qulomb-core/src/statevector.rs",
)
_ABI_INPUTS = (
    "crates/qulomb-python/src/lib.rs",
    "crates/qulomb-python/src/simulator.rs",
    "crates/qulomb-python/src/simulator/core.rs",
    "python/qulomb/__init__.py",
    "python/qulomb/simulator.py",
    "python/qulomb/_simulator_input.py",
)


def cpu_entry_preflight(root: Path) -> None:
    """Bind the actual loader, validators, accumulator and CPU input caller."""
    checks = (
        ("gate-roundoff/fusion-assembly-source.sha256", _FUSION_INPUTS),
        ("measurement-source/cpu-shot-abi.sha256", _ABI_INPUTS),
        ("pair-index/cpu-entry-mass-source.sha256", (_REDUCTION, _REQUEST)),
    )
    for manifest, targets in checks:
        rows = [
            line.split()
            for line in (root / "verification" / manifest).read_text().splitlines()
            if line and not line.startswith("#")
        ]
        for target in targets:
            actual = sha256((root / target).read_bytes()).hexdigest()
            if [digest for digest, path in rows if path == target] != [actual]:
                raise ValueError(f"changed live CPU array admission/caller: {target}")


def _norm_source(root: Path) -> str:
    # Lower the actual comparison words and precision-specific operand choices
    # after the whole-module audit (including the reduction import/binding).
    cutoffs = []
    for width in ("32", "64"):
        body = _rust(root, _PLAN, (f"validate_interleaved_f{width}",))
        (decimal,) = re.findall(r"\(norm\.finish\(\) - 1\.0\)\.abs\(\) > (1e-\d+) \{", body)
        q = Fraction.from_float(float(decimal))
        cutoffs.append(f"  | .f{width} => {q.numerator} / {q.denominator}")
    # Check the core reducer really supplies the same operations as the existing
    # HostStateNumbers projection before reusing that checked arithmetic.
    core = _rust(root, _REDUCTION, ("add", "finish"))
    host = _rust(root, "crates/qulomb-python/src/statevector.rs", ("add", "finish"))
    if core != host:
        raise ValueError("CPU initial norm has different accumulator arithmetic")
    return (
        "namespace InitialStateHandoff\n"
        "def sourceTolerance : Precision → Rat\n"
        + "\n".join(cutoffs)
        + "\nend InitialStateHandoff\n"
    )


def _cpu_composite(root: Path, *, module: bool) -> str:
    from extract_host_state_numbers import check_materialization
    from extract_host_state_numbers import lower as lower_host

    cpu_entry_preflight(root)
    stage = root / "verification/pair-index"
    host = lower_host(
        (root / "crates/qulomb-python/src/statevector.rs").read_text(),
        (root / "python/qulomb/statevector.py").read_text(),
    )
    return "\n".join(
        (
            "import Lean.Elab.Command\nimport Lean.Util.CollectAxioms",
            "import ScalarAngle" if module else (stage / "ScalarAngle.lean").read_text(),
            check_materialization(root),
            host,
            (stage / "HostStateNumbers.lean").read_text(),
            lower(root),
            _norm_source(root),
            (stage / "InitialStateHandoff.lean").read_text(),
            (stage / "CpuEntryMass.lean").read_text(),
        )
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    if sys.argv[1:] in (["--cpu-composite"], ["--cpu-module"]):
        print(_cpu_composite(root, module=sys.argv[1] == "--cpu-module"))
    elif not sys.argv[1:]:
        print(lower(root))
    else:
        raise SystemExit("usage: extract_initial_state_handoff.py [--cpu-composite|--cpu-module]")
