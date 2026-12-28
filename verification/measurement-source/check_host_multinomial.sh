#!/usr/bin/env bash
# Actual fixed-source QURI -> NumPy host counts, no install or device work.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 NEW_OUTPUT_DIR LOCKED_NUMPY_SDIST" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
archive=$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")
# The QURI bridge imports Simulator via the public facade. A late method
# replacement escapes a named-body check, so reuse the whole reviewed files.
for name in __init__ simulator; do
    row=$(grep -E "^[[:xdigit:]]{64}  python/qulomb/$name\\.py$" "$here/cpu-shot-abi.sha256")
    [[ $row != *$'\n'* ]] || exit 1
    (cd "$root"; sha256sum --check --strict <<< "$row")
done
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
lean --version | grep -F 'Lean (version 4.36.0,'
export LEAN_PATH="$out"
python3 -B "$here/lower_host_multinomial.py" "$root/uv.lock" "$archive" "$out" | tee "$out/numpy-source.sha256"
python3 -B "$here/extract_terminal_routes.py" "$root/python/qulomb_quri" \
    "$root/crates/qulomb-core/src/simulator/cpu/sampling.rs" > "$out/TerminalRouteSource.lean"
python3 -B "$here/extract_terminal_payload.py" "$root" > "$out/TerminalPayloadSource.lean"
cp -- "$here/"{TerminalRoutes,TerminalPayload,HostMultinomial}.lean "$out/"
cd "$out"
for file in TerminalRouteSource TerminalRoutes TerminalPayloadSource TerminalPayload HostMultinomialSource; do
    lean -DwarningAsError=true -o "$file.olean" "$file.lean" > "$file.log"
done
lean -DwarningAsError=true HostMultinomial.lean | tee stock.log
echo 0 > stock.exit
(cd wrong; lean -DwarningAsError=true -o HostMultinomialSource.olean HostMultinomialSource.lean)
rc=0
LEAN_PATH="$out/wrong:$out" lean -DwarningAsError=true HostMultinomial.lean > wrong/proof.log 2>&1 || rc=$?
echo "$rc" > wrong/proof.exit
[[ $rc == 1 ]] || { echo "Wrong residual basis did not produce the expected Lean failure" >&2; exit 1; }
grep -F "'HostMultinomial.store_fills_last' depends on axioms:" wrong/proof.log | grep -F sorryAx
lean -DwarningAsError=true HostMultinomial.lean > restored.log
echo 0 > restored.exit
cmp stock.log restored.log

# The actual reviewed C loop, with a recording binomial seam. On |11⟩ the
# first three conditional masses are zero, so this is not an RNG-quality test.
cat > probe.c <<'C'
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#define RAND_INT_TYPE int64_t
typedef intptr_t npy_intp;
typedef struct { int calls; } bitgen_t;
typedef struct { int unused; } binomial_t;

static int64_t random_binomial(bitgen_t *gen, double p, int64_t n, binomial_t *cache) {
    (void)cache;
    assert(p == 0 && n == 3);
    ++gen->calls;
    return 0;
}

#include "draw.inc"

int main(void) {
    bitgen_t gen = {0};
    binomial_t cache = {0};
    double probs[4] = {0, 0, 0, 1};
    int64_t hits[4] = {0};
    random_multinomial(&gen, 3, hits, probs, 4, &cache);
    assert(gen.calls == 3 && hits[0] + hits[1] + hits[2] + hits[3] == 3);
    printf("width=4 draws=%d counts=%lld,%lld,%lld,%lld\n", gen.calls,
        (long long)hits[0], (long long)hits[1], (long long)hits[2], (long long)hits[3]);
    int64_t single[1] = {0};
    random_multinomial(&gen, 3, single, probs + 3, 1, &cache);
    assert(gen.calls == 3 && single[0] == 3);
}
C
for stage in stock wrong restored; do
    source_dir=$out
    if [[ $stage == wrong ]]; then source_dir=$out/wrong; fi
    # Place the probe in its source directory so the literal include selects the
    # corresponding real or isolated mutated C function rather than -I order.
    if [[ $stage == wrong ]]; then cp probe.c wrong/probe.c; fi
    "${CC:-cc}" -std=c11 -Wall -Wextra -Werror "$source_dir/probe.c" -o "$out/$stage.probe"
    "$out/$stage.probe" | tee "$out/$stage.c.log"
done
grep -Fx 'width=4 draws=3 counts=0,0,0,3' stock.c.log
grep -Fx 'width=4 draws=3 counts=0,0,3,0' wrong.c.log
cmp stock.c.log restored.c.log
