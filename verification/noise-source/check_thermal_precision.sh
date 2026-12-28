#!/usr/bin/env bash
# Exact model and a small offline observation of the locked thermal generator.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib dependencies}"
out="${1:?Specify a new evidence directory}"
mkdir "$out"
out=$(cd "$out" && pwd)
if [[ $# -ge 2 ]]; then py=("$2"); else py=(bash "$here/../quri-proof/python"); fi
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
(cd "$root"; sha256sum --check --strict "$here/thermal_native.sha256")
lean -DwarningAsError=true "$here/ThermalIdeal.lean"
lean -DwarningAsError=true "$here/ThermalPropagation.lean"
# A laboratory import must be from the candidate source/build, not a public
# wheel. Capture the selected native file bytes to make that check repeatable.
"${py[@]}" -B - <<'PY' > "$out/native.txt"
from hashlib import sha256
from pathlib import Path
from qulomb import _native

path = Path(_native.__file__).resolve()
print(path, sha256(path.read_bytes()).hexdigest())
PY
QULOMB_FORCE_METAL_UNAVAILABLE=1 "${py[@]}" -B "$here/thermal_precision_probe.py" > "$out/thermal.jsonl"
wc -l "$out/thermal.jsonl"
