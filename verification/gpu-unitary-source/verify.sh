#!/usr/bin/env bash
set -euo pipefail
umask 077

(($# == 1 || $# == 2)) || {
    echo "usage: $0 NEW_OUTPUT_DIRECTORY [PRIVATE_COMPILER_OUTPUT]" >&2
    exit 2
}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
version=$(lean --version)
[[ $version == 'Lean (version 4.36.0,'* ]] || { echo "Lean 4.36.0 required" >&2; exit 1; }
out=$1
mkdir -- "$out"
out=$(cd -- "$out" && pwd)
printf '%s\n' "$version" > "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
manifest="$here/host.sha256"
# The update added a control guard in the Pauli/PauliRotation branch only. The
# original manifest and capture retain their historical producer hashes;
# only this exact audited conversion file is an alternative on current main.
adapter=python/qulomb_quri/convert.py
adapter_hash=$(sha256sum "$root/$adapter")
adapter_hash=${adapter_hash%% *}
if [[ "$adapter_hash" == "08c529f3a1542ef19de97764185076a578a93d82795d1921fa242e233df82a67" ]]; then
    awk -v file="$adapter" -v sha="$adapter_hash" '$2==file {$1=sha} {print}' \
        "$manifest" > "$out/host-reviewed-pauli-change.sha256"
    manifest="$out/host-reviewed-pauli-change.sha256"
fi
python3 -B "$root/verification/check_capture_source.py" "$root" "$manifest"
bash "$here/check-ordered-kernel.sh" "$out"

if (($# == 2)); then
    compiler_output=$(cd -- "$2" && pwd)
    (cd "$compiler_output"; sha256sum --strict --quiet -c "$here/offline.sha256")
    python3 -B "$here/check_emitted.py" "$compiler_output" | tee "$out/emitted.log"
fi
