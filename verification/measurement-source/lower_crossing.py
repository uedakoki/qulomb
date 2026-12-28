"""Read the ordinary CPU sampler comparison under the existing whole-file pin."""

import hashlib
import re
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
(operator,) = re.findall(r"positive && \*threshold (<=?) probability", source)
canonical = source.replace(
    f"positive && *threshold {operator} probability", "positive && *threshold < probability"
)
manifest = (Path(__file__).parents[1] / "noise-source/trajectory-state-live.sha256").read_text()
(digest,) = re.findall(
    r"^(\w+)  crates/qulomb-core/src/simulator/cpu/measurement\.rs$", manifest, re.M
)
if hashlib.sha256(canonical.encode()).hexdigest() != digest:
    raise ValueError("unreviewed CPU measurement scan")
print(f"def crossing (t p : Nat) := decide (t {'≤' if operator == '<=' else '<'} p)")
