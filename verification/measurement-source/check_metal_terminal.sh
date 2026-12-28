#!/usr/bin/env bash
# Read-only replay of the audited M4 terminal captures. No driver or SDK.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: $0 CAPTURE_DIR" >&2; exit 2; }
stage=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$stage/../.." && pwd)
input=$(cd -- "$1" && pwd)
out=$(mktemp -d "${TMPDIR:-/tmp}/qulomb-metal-terminal.XXXXXXXX")
echo "Evidence directory: $out"
lean --version | grep -F 'Lean (version 4.36.0,'
git -C "$root" log -1 --format='%H %T %P' > "$out/source.txt"
(cd "$root"; sha256sum -c "$stage/terminal_source.sha256")
while read -r _ file; do cp -- "$input/$file" "$out/"; done < "$stage/terminal_capture.sha256"
cd "$out"
sha256sum -c "$stage/terminal_capture.sha256"
python3 -B "$stage/extract_terminal_routes.py" "$root/python/qulomb_quri" \
    "$root/crates/qulomb-core/src/simulator/cpu/sampling.rs" > TerminalRouteSource.lean
python3 -B "$stage/lower_terminal_msl.py" "$out" > ActualRace.lean
cp "$stage"/{TerminalRoutes,TerminalHistogram,MetalRaceHash,MetalTerminal}.lean .
cp "$root/verification/compact-boundary/CompactCounts.lean" .
export LEAN_PATH="$out"
for f in TerminalRouteSource TerminalRoutes TerminalHistogram CompactCounts MetalRaceHash ActualRace MetalTerminal; do
    lean -DwarningAsError=true -o "$f.olean" "$f.lean" | tee "$f.log"
    while IFS= read -r used; do
        allowed='propext|Classical\.choice|Quot\.sound'
        [[ "$used" =~ ^($allowed)(,\ ($allowed))*$ ]] || { echo "Unexpected axiom: $used" >&2; exit 1; }
    done < <(sed -n 's/^.* depends on axioms: \[\(.*\)\]$/\1/p' "$f.log")
done
# Re-lower each same-grammar fault after the positive replay, bypassing
# capture authentication only on isolated copies. Require Lean to reject it.
mkdir changed
cp ./*.metadata.txt changed/
reject() {
    local family=$1 old=$2 new=$3 log="$1-${BASH_LINENO[0]}.log"
    cp ./*.msl changed/
    sed -i "s/$old/$new/g" changed/"$family"_kernel-*.msl
    python3 -B "$stage/lower_terminal_msl.py" changed > changed/ActualRace.lean
    (cd changed; lean -DwarningAsError=true -o ActualRace.olean ActualRace.lean)
    if LEAN_PATH="$out/changed:$out" lean -DwarningAsError=true MetalTerminal.lean > "$log"; then
        echo "Unexpected pass: $old" >&2; exit 1
    fi
    grep -Eq 'MetalTerminal\.lean:.*error: (unsolved goals|Not a definitional equality|Type mismatch|omega could not prove|.grind. failed)' "$log"
    echo "Lean rejected $family: $old -> $new"
}
reject sample_counts 'v244 >= v203;' 'v244 > v203;'
reject sample_counts 'v128 = 1;' 'v128 = 2;'
reject sample_counts 'v180 < v187;' 'v180 <= v187;'
reject sample_counts 'v198 = 1;' 'v198 = 2;'
reject compact_sample_counts 'v40 >= v96;' 'v40 > v96;'
reject compact_sample_counts 'v57 = v37;' 'v57 = v47;'
reject ideal_counts 'v30 \* v30;' 'v24 * v30;'
