"""Project the imaginary plane index used by the CPU terminal probability kernel."""

import hashlib
import re
import sys
from pathlib import Path

from extract_terminal_payload import _slice

sampling = Path(sys.argv[1])
core = sampling.parents[2]
kernel = Path(sys.argv[2]) if len(sys.argv) == 3 else core / "kernels/probability.rs"
# Keep the complete caller, cursor and checked increment, the precision dispatch
# and both upload operands fixed. Only the imaginary index is interpreted below.
parts = [sampling.read_text()]
parts.extend(
    _slice(sampling.with_name("reduction.rs"), name)
    for name in ("probabilities", "reduce", "reduce_parts", "reduce_on_client")
)
parts.append(_slice(core / "kernels/measurement.rs", "amplitude_weight"))
body = _slice(kernel, "probabilities_kernel")
pattern = r"let imag = A::cast_from\(im\[(ABSOLUTE_POS|len - 1 - ABSOLUTE_POS)\]\);"
(index,) = re.findall(pattern, body)
parts.append(re.sub(pattern, "AUDITED_IMAGINARY_INDEX", body))
if hashlib.sha256("\n".join(parts).encode()).hexdigest() != (
    "09b662235cab74284592170cf3b9df0df25a0adf28d4459345d914b8fd5168fb"
):
    raise ValueError("unreviewed CPU terminal sampling source")
imag = "i" if index == "ABSOLUTE_POS" else "i.rev"
print(f"""
def sourcePairs {{n : Nat}} {{A : Type}} (read : Fin n → Bool → A) : List (Prod A A) :=
  List.ofFn fun i => (read i false, read {imag} true)
""")
