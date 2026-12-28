"""Connect the audited sparse-QURI operator path to typed Lean payloads."""

import re
from hashlib import sha256
from pathlib import Path

from extract_initial_state_handoff import _python, _rust
from extract_reductions import _weighted

# Full named bodies establish the path and the preparation/error ordering; this
# is a checked projection, not an interpreter for arbitrary Python or Rust.
PYTHON = {
    "python/qulomb_quri/operator.py": (),
    "python/qulomb_quri/estimator.py": (
        "_require_estimator_state",
        "__call__",
        "create_vector_estimator",
    ),
    "python/qulomb_quri/_estimator_execution.py": (
        "_is_z_only_term",
        "_estimate_native_z_only_terms",
        "_estimate_native_general_pauli_terms",
        "_validated_backend_expectations",
    ),
    "python/qulomb_quri/_estimator_result.py": (),
    "python/qulomb/_prepared_state.py": (
        "_single_term_z_expectation",
        "_multi_term_z_expectations",
        "_general_pauli_expectations",
    ),
}
RUST = {
    "crates/qulomb-python/src/simulator/request.rs": ("parse_pauli_terms",),
    "crates/qulomb-python/src/simulator/prepared.rs": (
        "single_term_z_expectation",
        "multi_term_z_expectations",
        "general_pauli_expectations",
        "reduction_payload",
    ),
    "crates/qulomb-core/src/simulator/prepared.rs": (
        "single_term_z_expectation",
        "multi_term_z_expectations",
        "general_pauli_expectations",
    ),
    "crates/qulomb-core/src/simulator/cpu/reduction.rs": (
        "prepared_single_term_z_expectation",
        "prepared_multi_term_z_expectations",
        "prepared_general_pauli_expectations",
        "validate_z_qubits",
        "validate_z_terms",
        "validate_general_pauli_terms",
        "z_expectation_from_state",
        "z_expectations",
        "pauli_expectations",
        "expectation_batch",
        "mask_words",
        "cpu_result",
    ),
    "crates/qulomb-core/src/simulator/runtime/pauli.rs": (
        "z_qubit_parity_mask",
        "pauli_masks",
    ),
}
FINGERPRINTS = {
    "python/qulomb_quri/operator.py": (
        "2e2937892a310c63e275fde83105d55a99eda6afeea32fb1b37e505a519bebe6"
    ),
    "python/qulomb_quri/estimator.py": (
        "260395462fd43b39440a96211d1a7229b206f00b45cbb10bd3471ddbac0994ee"
    ),
    "python/qulomb_quri/_estimator_execution.py": (
        "a9540c54d075f5c5d23e83bbe71e7d749776a15f4e1989785800690e1f57b2e4"
    ),
    "python/qulomb_quri/_estimator_result.py": (
        "80f3738b01ef294a5354c8cba076beb47aa9a546262aa2fe45bf996c17a70296"
    ),
    "python/qulomb/_prepared_state.py": (
        "265bf220d0f15759dc5f4c80ea0cc0393063ba03ed9b9fc8a7e7b9888bac7c51"
    ),
    "crates/qulomb-python/src/simulator/request.rs": (
        "47657401c988db4a062fb0633869c8fb56d07c699456a2e950d8cf0d41e26d6a"
    ),
    "crates/qulomb-python/src/simulator/prepared.rs": (
        "936c80113fae396e267bceeac6ea849e0292f65958202ed7b7556c5695bdbcc4"
    ),
    "crates/qulomb-core/src/simulator/prepared.rs": (
        "de20e18c8f3e1af1003e86bf73bd40b7c4f9df29331d2b98677b8ac99f97ec36"
    ),
    "crates/qulomb-core/src/simulator/cpu/reduction.rs": (
        "aacf07cfecc17ac46fac25f74c4cd3e13e5344c105a427d50a99c9da5478c190"
    ),
    "crates/qulomb-core/src/simulator/runtime/pauli.rs": (
        "53aa7ae419970b2203afcf3b6f246e7a60c6122a3fca1e547df4579b970f295a"
    ),
}


def lower(root: Path) -> str:
    """Admit verified actual bodies and emit the checked reduction argument model."""
    for reader, files in ((_python, PYTHON), (_rust, RUST)):
        for path, names in files.items():
            actual = sha256(reader(root, path, names).encode()).hexdigest()
            if actual != FINGERPRINTS[path]:
                raise SystemExit(f"changed sparse operator handoff: {path}")
    body = _rust(root, "crates/qulomb-python/src/simulator/request.rs", ("parse_pauli_terms",))
    arms = re.findall(r'"([XYZ])"\s*=>\s*Pauli::([XYZ])\s*,', body)
    if sorted(left for left, _ in arms) != list("XYZ"):
        raise SystemExit("changed native Pauli tags")
    matches = "\n".join(
        f'  | ("{text}", q) => some (.{parsed.lower()}, q)' for text, parsed in arms
    )
    return (
        _weighted(root / "python/qulomb_quri/_estimator_execution.py")
        + f"""

namespace SparseOperator
inductive Tag where
  | i | x | y | z
  deriving DecidableEq

abbrev Term := List (Prod Tag Nat)

def glyph : Tag → String
  | .i => "I" | .x => "X" | .y => "Y" | .z => "Z"

def sourceParse : Prod String Nat → Option (Prod Tag Nat)
{matches}
  | _ => none

def sourceGeneralTerm (factors : Term) : Option Term :=
  ((factors.filter (fun factor => factor.1 != .i)).map
    (fun factor => (glyph factor.1, factor.2))).mapM sourceParse

def sourceZTerm (factors : Term) : List Nat :=
  (factors.filter (fun factor => factor.1 == .z)).map Prod.snd

def sourceInRange (width : Nat) (terms : List Term) : Bool :=
  terms.all (fun term => term.all (fun factor => decide (factor.2 < width)))

inductive Error where | index

-- Adaptation and width lookup precede this model; evaluate is the prepared path.
def sourceEstimate (w : Nat) (terms : List Term)
    (evaluate : List Term → Except Error A) : Except Error A :=
  if sourceInRange w terms then evaluate terms else .error .index

end SparseOperator"""
    )


if __name__ == "__main__":
    print(lower(Path(__file__).resolve().parents[2]))
