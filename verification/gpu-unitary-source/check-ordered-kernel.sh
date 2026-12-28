#!/usr/bin/env bash
# Check CPU gather order and the shared kernel's exact matrix action. The caller
# owns the fresh evidence directory and checks its own source custody.
set -euo pipefail
umask 077
[[ $# == 1 || ( $# == 2 && $2 == --shared-host ) ]]
[[ -d $1 ]]
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
out=$(cd -- "$1" && pwd)
density="$root/verification/noise-source"
export PYTHONPATH="$density"
python3 -B "$here/check_host.py" "$root" "${@:2}"

lower_unitary() {
    if [[ ${2:-} == --shared-host ]]; then
        python3 -B "$here/lower_unitary.py" "$1"
    else
        python3 -B "$here/lower_unitary.py" "$1" --captured-f32
    fi
}
kernel="$root/crates/qulomb-core/src/kernels/unitary.rs"
lower_unitary "$kernel" "${@:2}" > "$out/NativeUnitary.lean"
python3 -B "$density/lower_gpu_density.py" "$root/crates/qulomb-core/src/kernels/density.rs" \
    > "$out/NativeDensityCell.lean"
cp "$density/GpuDensityLayout.lean" "$here/UnitaryProof.lean" "$out/"
(
    cd -- "$out"
    for module in NativeDensityCell GpuDensityLayout NativeUnitary UnitaryProof; do
        LEAN_PATH="$out" lean -DwarningAsError=true -o "$module.olean" "$module.lean"
    done
    cat <<'LEAN' > Axioms.lean
import UnitaryProof

-- Require the full action at the reached output, with indices independent of the kernel.
example : ∀ {R : Type} [Lean.Grind.CommSemiring R] (re im : R → Rat),
    re 0 = 0 → im 0 = 0 →
    (∀ a b, re (a+b) = re a + re b) → (∀ a b, im (a+b) = im a + im b) →
    (∀ a b, re (a*b) = re a * re b - im a * im b) →
    (∀ a b, im (a*b) = re a * im b + im a * re b) →
    ∀ (u : Nat → Nat → R) (ψ : Nat → R) (n k : Nat) (qs : List Nat), k < 2^n →
    let d := 2^qs.length
    let y := (List.range d).foldl (fun z j =>
      z + u (NativeDensityCell.extractBits k qs) j * ψ (NativeDensityCell.replaceBits k j qs)) 0
    NativeUnitary.execute (2^n) d k (qs.map (1 <<< ·)) 0 (·+·) (·-·) (·*·)
      (fun p => (re (u (p/d) (p%d)), im (u (p/d) (p%d)))) (fun j => (re (ψ j), im (ψ j))) =
      some (k, (re y, im y)) :=
  @UnitaryProof.gpu_exact_action

#print axioms UnitaryProof.width_keeps_offsets
#print axioms UnitaryProof.row_column_offsets
#print axioms UnitaryProof.no_duplicate_columns
#print axioms UnitaryProof.gpu_exact_action
#print axioms UnitaryProof.generic_cpu_gpu_match_model
#print axioms UnitaryProof.arity_16_storage_widens
#print axioms UnitaryProof.arity_17_element_wraps
LEAN
    LEAN_PATH="$out" lean -DwarningAsError=true Axioms.lean | tee axioms.log
)

negative="$out/negative"
mkdir -- "$negative"
sed 's/coefficient_re \* value_im + coefficient_im/coefficient_re * value_im - coefficient_im/' \
    "$kernel" > "$negative/unitary-wrong-sign.rs"
lower_unitary "$negative/unitary-wrong-sign.rs" "${@:2}" > "$negative/NativeUnitary.lean"
cp "$here/UnitaryProof.lean" "$negative/"
(
    cd -- "$negative"
    LEAN_PATH="$negative:$out" lean -DwarningAsError=true -o NativeUnitary.olean NativeUnitary.lean
    if LEAN_PATH="$negative:$out" lean -DwarningAsError=true UnitaryProof.lean > wrong-sign.log 2>&1; then
        echo "Incorrect imaginary sign passed Lean" >&2
        exit 1
    fi
    grep -m 1 'error: unsolved goals' wrong-sign.log
)
for changes in 'output_local \* dim + source_local/source_local * dim + output_local' \
               'input_im\[source_index\]/input_im[output_index]'; do
    sed "s/$changes/" "$kernel" > "$negative/unitary-wrong-layout.rs"
    if lower_unitary "$negative/unitary-wrong-layout.rs" "${@:2}" \
        >"$negative/wrong-layout.log" 2>&1; then
        echo "Incorrect column layout passed the source check" >&2
        exit 1
    fi
    grep -m 1 'unsupported unitary guard, upload identifiers or loop body' "$negative/wrong-layout.log"
done
