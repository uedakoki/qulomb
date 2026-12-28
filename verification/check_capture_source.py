"""Keep historical compiler receipts tied to reviewed producer byte strings."""

import argparse
import hashlib
from pathlib import Path

# The update changes only the native measurement route in these files. The exact
# shot allocation, selection and collapse are reviewed separately. Retain the
# historical byte strings as valid inputs, and admit only these exact reviewed
# versions, not files that merely have matching non-shot function names.
# The later CUDA MultiControlled addition leaves the captured kernels, scalars,
# and selected single-qubit/gridding producer bodies unchanged; its own host
# path is checked in gpu-controlled-source and raw-gpu-geometry.
# The Pauli routes reuse the same shaders. Their checked grid and separate
# pair launch leave the captured single-qubit and permutation launches intact.
# Shared Pauli dispatch does not change the captured single-qubit, unitary
# or permutation launch operands. Preserve the original compiler receipts.
_SHOT_OUTCOME_ABI = {
    "simulator/runtime.rs": (
        ("61b5f64b2242527bab9a0ee1c5e1f36f4f7468d16bb3dc224bd7eb271fa0fbbc",),
        ("3f5505b8a6f8074b517e53e2049651384264b1519b2ffeda6f886a02cbfdbc75",),
    ),
    "simulator/metal/runtime.rs": (
        ("c7a75da64956f663f4315afaa44479778b329d8fbaf72bae7bb4f71424ea20c0",),
        ("233599783b943cae01608cc1cb6da62c25e4bb396922623d36b4dc7deb9082b7",),
    ),
    "simulator/metal/execution.rs": (
        ("b45279b68c2e49bf063069e555ebbed0fa26a07255e5cc46c8261576c9779981",),
        (
            "f0e19b28b9c646c258ac5689557c31431d9e6e0cc438b181e48eda1608371afe",
            "5a708012778610ff0808c5f166c16d47073e446772ad9671dd70137c60b6f193",
        ),
    ),
    "simulator/metal/resource.rs": (
        ("99f534e318eeae5322479fb23bd2e2262aea208fa47bfd0e1208951206aecca5",),
        ("63d3f99510b736f9076ddfe1ca2e89beda92c4a8e0b31443832c504d0b94bab4",),
    ),
    "simulator/runtime/cuda/execution.rs": (
        ("597fc4bc0fce2d778d0d0c92fb9b3666494ee30848bf8977e1282fa490fabe6c",),
        (
            "669279816685bf1b8604ae64a01db4cee8e7715e527f5c4625c772d9ef6844ad",
            "ef7b44ab43616d3ad80cfc0565bedf9ee1b27a6417f2f96f93056888e4ee6199",
            "77a681b9e1079e9c4d154aa30cead382326149df69b2f929e21a3df4a1507d95",
            "c23551078073366cfdef3a23f01b602734f7ec6a164189310510b654f3f6ef30",
        ),
    ),
    "simulator/runtime/cuda/kernels.rs": (
        (
            "642439e6cfc2ad5c43a350efc48f7347bc71ee6e37529857c825b81e63d723c6",
            "d6e3a78eca6ca15e8e9cec16d0918e77a2634ce449941a71a032ab8c311a6c5e",
        ),
        (
            "e221b2d62983f5c72ecc076bd628b9e814cb7c00e8254d978dd4ea5ad6c31a27",
            "cf99ab562972542231524c04e8b7608680df45d5c79850bcd32d9c5a85d5df11",
            "371b2b2b41da709e79129da0286a54b449cdc57dc3df1aacf99b803184e1c76a",
            "d94868af75a1856fe95a6ad3843c8265eba7d5864845df3bde9ebbb0fa0b83fb",
            "c3a923355100d17987a26e4596b2b4e3df4399cfe75dbaf88518b454bf6ab834",
        ),
    ),
}


def same_producer_with_shot_changes(relative: str, expected: str, actual: str) -> bool:
    """Accept only exact reviewed source variants preserving the captured producer."""
    variant = _SHOT_OUTCOME_ABI.get(relative.removeprefix("crates/qulomb-core/src/"))
    return variant is not None and expected in variant[0] and actual in variant[1]


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    for line in args.manifest.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        expected, relative = line.split()
        actual = hashlib.sha256((args.root / relative).read_bytes()).hexdigest()
        if actual != expected and not same_producer_with_shot_changes(relative, expected, actual):
            raise SystemExit(f"{relative}: source differs from the captured producer")


if __name__ == "__main__":
    _main()
