"""Translate only the concrete ordered GPU word selection and host wire join."""

import hashlib
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "crates/qulomb-core/src"


def _item(path: Path, name: str) -> str:
    matches = list(
        re.finditer(
            rf"^(?P<indent>[ \t]*)(?:pub(?:\([^)]+\))? )?fn {name}\b.*?^(?P=indent)\}}$",
            path.read_text(),
            re.S | re.M,
        )
    )
    if len(matches) != 1:
        raise SystemExit(f"{name}: expected exactly one definition")
    return matches[0][0]


def _require_reviewed_source(source: str, expected: str, label: str) -> None:
    # Only explicitly named function bodies are pinned, not whole files.
    # Recheck ordering and data flow when changing a reviewed source body.
    # Keep the actual branched caller raw, including strings and exact source.
    content = (
        source
        if label
        in {
            "Metal launch run_shots_with_metrics",
            "Metal launch execute_batch",
            "Metal launch run",
            "Metal launch finish",
        }
        else " ".join(source.split())
    )
    actual = hashlib.sha256(content.encode()).hexdigest()
    if actual != expected:
        raise SystemExit(f"{label}: changed reviewed source; recheck ordering and data flow")


def _operands(pattern: str, text: str, label: str) -> list[int]:
    matches = re.findall(pattern, text)
    if len(matches) != 1:
        raise SystemExit(f"{label}: expected exact operand shape")
    return [int(x) for x in matches[0]]


writer = _item(root / "kernels/measurement.rs", "measurement_sample_write_kernel")
_require_reviewed_source(
    writer, "018aed7d44168065456b78a36eeb67c58850a4b957e05c36f2d132bb49bdb012", "Metal writer"
)
size, modulus = _operands(
    r"let cbit = cbits\[t\] as usize;\s+"
    r"let word = class_base \+ cbit / (\d+)usize;\s+"
    r"let bit = cbit % (\d+)usize;",
    writer,
    "writer lane address",
)
decoder = _item(root / "simulator/metal/readback.rs", "decode_sparse_shot_counts")
_require_reviewed_source(
    decoder, "92afb49911c8b867aa613397c2981bd44c4a5bfe1a8dab8a848ad186dc3f93bb", "Metal decoder"
)
stride, stride_right, shift = _operands(
    r"key\.push\(\s*u64::from\(values\[base \+ limb \* (\d+)\]\)\s+"
    r"\| \(u64::from\(values\[base \+ limb \* (\d+) \+ 1\]\) << (\d+)\),\s*\);",
    decoder,
    "readback consecutive u32 lanes into u64",
)
if stride != stride_right:
    raise SystemExit("expected two ordered lanes per limb")
# Guard the reviewed planner, layout and caller that provide the lengths,
# then the launchers that register them. This does not interpret Rust.
for file, name, digest in (
    (
        "resource.rs",
        "measurement_outcome_words",
        "b423acfb176818b828918e06bd7f4041a0aff47dcfb9467c825b3c569c31c826",
    ),
    (
        "metal/sampling.rs",
        "run_shots_with_metrics",
        "cba01e13b9e3666da756c76e4e64572afc1e9541fb089c1989a614e6a9ce415e",
    ),
    (
        "runtime/shots.rs",
        "execute_batch",
        "7a3f3fa622f0cd3d14f74a2a25c2113d2172dcd2440bcb0c00b5011f8a02d270",
    ),
    (
        "runtime/shots.rs",
        "run",
        "57970d8b1ed35c3e877b79009d76bef7658a249492e878c3e8938a91e41ac642",
    ),
    (
        "metal/sampling.rs",
        "finish",
        "ffc3361ebee7e3234459ff6170046d9b2f2e8178f77a2c6c6c093f129f2f89cd",
    ),
    (
        "plan.rs",
        "new_metal_shots",
        "d8fffa6affbcfa14d0c55c81f257724191cf6a60f9ce928041c805b367159aff",
    ),
    (
        "resource.rs",
        "validate_measurement_indices",
        "e896f9095055e417479e91eaabd2bb2b40fa2a69b3c767b7814ac0465457fdd5",
    ),
    (
        "metal/sampling.rs",
        "shot_launch_geometry",
        "f920389a00280745e61b1e985b7c979b7b874b58a5bc391ef95acea97424ba4e",
    ),
    (
        "metal/sampling.rs",
        "shot_address_type",
        "fba59cddf984b187acd9b67e338b15ef621ff93a83c30d6dbaa09da9b4052e17",
    ),
    (
        "runtime/shots.rs",
        "launch_initialize_shots",
        "e0bf5801a58a37c48575d3f11464088d7ff41ec0a867ff84fb5373376ded0a2b",
    ),
    (
        "runtime/shots.rs",
        "launch_measurement_probabilities",
        "a686312565950e15ede88b348288d159b85d94259d73d7e051024a222d15df96",
    ),
    (
        "runtime/shots.rs",
        "launch_measurement_sample_write",
        "d7f4cb689d1566fe3a8595da2c7326d9a5473bebaa116d4db9b1ab7efad2575c",
    ),
    (
        "runtime/shots.rs",
        "launch_measurement_collapse",
        "a3370e3b68b5cf65bb57e74a65d45948a143d8a5323facf98076b5c7ae9c2194",
    ),
    (
        "metal/sampling.rs",
        "launch_sparse_aggregation",
        "b9b79762aa059a89820b603f320c4a1831aafdee89212a4e2f68b65b309cc70e",
    ),
    (
        "metal/resource.rs",
        "required_address_type",
        "59f7873075cbb9e4ebe6e91c6980633d33fcb19f7572c6627d8011ce01184c0e",
    ),
):
    source = _item(root / "simulator" / file, name)
    _require_reviewed_source(source, digest, f"Metal launch {name}")

print(f"""def gpuWord (dest : Nat) : Nat := dest / {size}
def gpuBit (dest : Nat) : Nat := dest % {modulus}
def wireShift : Nat := {shift}
def wireWordsPerLimb : Nat := {stride}
def wireJoin (lo hi : Nat) : Nat := lo ||| (hi <<< wireShift)
""")
