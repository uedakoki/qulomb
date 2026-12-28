#!/usr/bin/env bash
# Run the host proofs independently of optional GPU capture files.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --lean-only ]]; then
    echo "usage: $0 [--lean-only]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
m=verification/measurement-source
python3 -B "$m/extract_terminal_routes.py" python/qulomb_quri \
    crates/qulomb-core/src/simulator/cpu/sampling.rs > "$out/TerminalRouteSource.lean"
python3 -B "$m/extract_terminal_payload.py" "$PWD" --concurrent > "$out/TerminalPayloadSource.lean"
cp verification/pair-index/Measurement.lean "$m/"{ConcurrentSampler,TerminalRoutes,TerminalPayload}.lean "$out/"
(
    cd "$out"
    export LEAN_PATH="$out"
    for module in Measurement TerminalRouteSource TerminalRoutes TerminalPayloadSource TerminalPayload ConcurrentSampler; do
        lean -j1 -DwarningAsError=true -o "$module.olean" "$module.lean"
    done
    lean -j1 -DwarningAsError=true "$here/Publication.lean"
)
if [[ $# == 0 ]]; then
    PYTHONPATH="$PWD/python" "${QURI_PYTHON:-.venv/bin/python}" -B "$here/observe.py"
fi
