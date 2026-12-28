#!/usr/bin/env bash
set -euo pipefail
initial=$PWD
umask 077
if (($# != 1 && $# != 2)); then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY [OFFLINE_EMIT_DIRECTORY]" >&2
    exit 2
fi
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$stage/../.." && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
numerical=("$root")
if [[ $# == 2 ]]; then
    case "$2" in
        /*) emission=$2 ;;
        *) emission="$initial/$2" ;;
    esac
    numerical+=("$emission")
fi
echo "Evidence directory: $out"
lean --version | tee "$out/lean-version.txt"
grep -q 'Lean (version 4\.36\.0,' "$out/lean-version.txt"
git -C "$root" log -1 --format='%H %T %P' >"$out/source.txt"
sourcepath=crates/qulomb-core/src/kernels/measurement.rs
keypath="$root/verification/pair-index/ShotCountKey.lean"
script="$root/verification/measurement-source/lower_mid_measurement.py"
cd "$out"
cp "$root/verification/pair-index/"{Measurement,MeasurementProbability}.lean .
cp "$root/verification/measurement-source/"{MidMeasurement,MidMeasurementSource,MetalRaceHash}.lean .
export LEAN_PATH="$out"
lean -DwarningAsError=true -o Measurement.olean Measurement.lean
lean -DwarningAsError=true -o MidMeasurement.olean MidMeasurement.lean
cp "$stage/"{MidFloat,MidSamplingLaw}.lean .
lean -DwarningAsError=true -o MidFloat.olean MidFloat.lean
lean -DwarningAsError=true -o MeasurementProbability.olean MeasurementProbability.lean
lean -DwarningAsError=true -o MidSamplingLaw.olean MidSamplingLaw.lean
python3 -B "$stage/check_mid_float_source.py" "${numerical[@]}"
lean -DwarningAsError=true -o MetalRaceHash.olean MetalRaceHash.lean
{
  head -n 1 "$keypath"
  python3 -B "$root/verification/pair-index/extract_shot_boundary.py" "$root/python/qulomb/simulator.py"
  tail -n +2 "$keypath"
  python3 -B "$root/verification/measurement-source/lower_metal_wire.py" "$root"
  cat "$root/verification/measurement-source/MetalWire.lean"
} >ShotCountKey.lean
lean -DwarningAsError=true -o ShotCountKey.olean ShotCountKey.lean
python3 -B "$script" "$root" >ActualMidMeasurement.lean
lean -DwarningAsError=true -o ActualMidMeasurement.olean ActualMidMeasurement.lean
lean -DwarningAsError=true -o MidMeasurementSource.olean MidMeasurementSource.lean
schedule="$stage/lower_shot_schedule.py"
cp "$stage/ShotSchedule.lean" .
python3 -B "$schedule" "$root" >ActualShotSchedule.lean
lean -DwarningAsError=true -o ActualShotSchedule.olean ActualShotSchedule.lean
lean -DwarningAsError=true ShotSchedule.lean
width_script="$stage/lower_shot_outcome_width.py"
cp "$stage/ShotOutcomeWidth.lean" .
python3 -B "$width_script" "$root" >ActualShotOutcomeWidth.lean
lean -DwarningAsError=true -o ActualShotOutcomeWidth.olean ActualShotOutcomeWidth.lean
lean -DwarningAsError=true ShotOutcomeWidth.lean
mkdir badroot mutant
for f in \
    Cargo.lock "$sourcepath" crates/qulomb-core/src/kernels/{sampler,measurement_wide,pauli_expectation,probability}.rs \
    crates/qulomb-core/src/simulator/cpu/{measurement,sampling,reduction}.rs crates/qulomb-core/src/simulator/runtime/host.rs \
    crates/qulomb-core/src/simulator/metal/{device,dispatch,readback,resource,sampling}.rs \
    crates/qulomb-core/src/simulator/runtime/shots.rs crates/qulomb-core/src/simulator/runtime/cuda/{execution,kernels,resource}.rs \
    crates/qulomb-core/src/simulator/{dispatch,gpu/shots,plan,resource,runtime,wide_measurement}.rs \
    crates/qulomb-core/src/{error,statevector}.rs \
    crates/qulomb-python/src/{error,simulator,simulator/core}.rs \
    python/qulomb/{simulator,_error_translation}.py python/qulomb_quri/{sampler,convert}.py; do
    mkdir -p "badroot/$(dirname "$f")"
    cp "$root/$f" "badroot/$f"
done
function reject() {
    local input=${3:-$sourcepath}
    sed -e "$1" "$root/$input" >"badroot/$input"
    python3 -B "$script" "$out/badroot" >mutant/ActualMidMeasurement.lean
    (cd mutant && lean -DwarningAsError=true -o ActualMidMeasurement.olean ActualMidMeasurement.lean)
    if LEAN_PATH="$out/mutant:$out" lean -DwarningAsError=true MidMeasurementSource.lean > "$2.log"; then
        echo "$2 incorrectly passed"
        return 1
    fi
    grep -qm 1 -E 'error: (unsolved goals|omega could not prove|Type mismatch|Application type mismatch|Not a definitional equality|Tactic .rfl. failed|Tactic .rewrite. failed)' "$2.log"
    echo "$2 rejected"
    cp "$root/$input" "badroot/$input"
}
reject 's/random \& 0xffu32/random \& 0xfeu32/' drop-raw-draw-bit
reject 's/!found \&\& threshold < cumulative/!found \&\& threshold <= cumulative/' tie-at-boundary
reject 's/(targets\[target_index\] as usize)) \& 1usize/(targets[target_index] as usize)) \& 3usize/' bit-mask
reject 's/if projected != selected/if projected == selected/' collapse-inverted
reject 's/state_im\[row + basis\] = state_im\[row + basis\] \* scale;/state_im[row + basis] = state_re[row + basis] * scale;/' collapse-imaginary
reject 's/!found \&\& status\[shot\] == 0u32/!found \&\& status[shot] == 1u32/' overwrite-error
reject 's/outcomes\[shot\] = u32::cast_from/outcomes[shot] = u16::cast_from/' narrowed-result
reject 's/0xffffffffu32 \^ mask/0xfffffffeu32 ^ mask/' bad-clear-mask
reject 's/classical\[word\] = classical\[word\] | mask;/classical[word] = classical[word] \& mask;/' cannot-set-selected-bit

reject '0,/if metadata\[0\] != 0 {/s//if metadata[0] != 1 {/' metal-accept-error crates/qulomb-core/src/simulator/metal/readback.rs
reject 's/|\&status| status != 0/|\&status| status != 1/' cuda-accept-error crates/qulomb-core/src/simulator/runtime/cuda/execution.rs
reject 's/ != classical\[shot \* classical_words + limb\]/ == classical[shot * classical_words + limb]/' metal-row-comparison crates/qulomb-core/src/kernels/sampler.rs
reject 's/rows\[count_index\] = old + 1u32;/rows[count_index] = old + 2u32;/' metal-counter-increment crates/qulomb-core/src/kernels/sampler.rs
reject 's/\*count = count.checked_add(1).ok_or_else/*count = count.checked_add(2).ok_or_else/' cuda-counter-increment crates/qulomb-core/src/simulator/runtime/cuda/execution.rs

reject 's/rows\[count_index\] == 0u32/rows[count_index] == 2u32/' metal-carry-threshold crates/qulomb-core/src/kernels/sampler.rs

# A valid-looking builder call is insufficient if upstream validation changed
# the pairs. Same Python grammar, rejected by the explicit audited glue pin.
convert=python/qulomb_quri/convert.py
sed 's/validated\[circuit_gate_index\] = (targets, cbits)/validated[circuit_gate_index] = (targets[::-1], cbits)/' \
    "$root/$convert" > "badroot/$convert"
if python3 -B "$script" "$out/badroot" >quri-reversal.log 2>&1; then
    echo "reversed targets incorrectly passed"
    exit 1
fi
grep -q 'unreviewed QURI ordered input glue: _validate_shot_measurements' quri-reversal.log
cp "$root/$convert" "badroot/$convert"
echo "quri-reversal rejected"

# A last collapse can fail with a valid key, leaving only the state dirty.
# Omitting both planes still lowers successfully; it breaks the Lean proof.
probe_metal_wrapper() (
    local source=$1 name=$2 binary
    {
        cat <<'EOF'
mod simulator {
    pub mod cpu { pub type ShotCounts = Vec<(Vec<u64>, usize)>; }
}
type Circuit = ();
type Precision = ();
type CoreError = &'static str;
struct Metrics { counts: simulator::cpu::ShotCounts }
fn run_shots_with_metrics(_: &Circuit, shots: usize, _: Precision, _: Option<u64>)
    -> Result<Metrics, CoreError>
{
    if shots == 1 {
        Ok(Metrics { counts: vec![(vec![9], 1)] })
    } else {
        Err("final state synchronization failed")
    }
}
#[test]
fn forwards_inner_result() {
    assert_eq!(run_shots(&(), 1, (), Some(7)), Ok(vec![(vec![9], 1)]));
    assert_eq!(run_shots(&(), 2, (), Some(7)), Err("final state synchronization failed"));
}
EOF
        sed -n '/^pub fn run_shots(/,/^}/p' "$source"
    } >"$name.rs"
    # Nix's linker rejects home-directory object paths; evidence may live there.
    binary=$(mktemp /tmp/qulomb-shot-wrapper.XXXXXXXX)
    trap 'rm -f -- "$binary"' EXIT
    rustc --edition=2021 --test "$name.rs" -o "$binary"
    mv -- "$binary" "$name.bin"
)

reject_schedule() {
    local edits=$1 name=$2 source=$3 stage=$4
    sed -e "$edits" "$root/$source" >"badroot/$source"
    if cmp -s "$root/$source" "badroot/$source"; then
        echo "$name did not change the source"
        return 1
    fi
    if [[ $stage == wrapper ]]; then
        probe_metal_wrapper "badroot/$source" metal_wrapper_mutant
        if ./metal_wrapper_mutant.bin --exact forwards_inner_result >"$name.rust.log" 2>&1; then
            echo "$name did not turn the injected error into empty counts"
            return 1
        fi
        grep -Fq 'left: Ok([])' "$name.rust.log"
        grep -Fq 'right: Err("final state synchronization failed")' "$name.rust.log"
    fi
    if [[ $stage == lean ]]; then
        python3 -B "$schedule" "$out/badroot" >mutant/ActualShotSchedule.lean
        (cd mutant && lean -DwarningAsError=true -o ActualShotSchedule.olean ActualShotSchedule.lean)
        if LEAN_PATH="$out/mutant:$out" lean -DwarningAsError=true ShotSchedule.lean >"$name.log"; then
            echo "$name incorrectly passed"
            return 1
        fi
        grep -E -q 'error: unsolved goals|error: Tactic .decide.' "$name.log"
    else
        if python3 -B "$schedule" "$out/badroot" >"$name.log" 2>&1; then
            echo "$name incorrectly passed"
            return 1
        fi
        grep -E -q 'unreviewed (shot schedule glue|measurement status write)|expected a fallible final buffer fence' "$name.log"
    fi
    cp "$root/$source" "badroot/$source"
    echo "$name rejected"
}
metal_schedule=crates/qulomb-core/src/simulator/metal/sampling.rs
batch_schedule=crates/qulomb-core/src/simulator/runtime/shots.rs
cuda_schedule=crates/qulomb-core/src/simulator/runtime/cuda/execution.rs
probe_metal_wrapper "$root/$metal_schedule" metal_wrapper
./metal_wrapper.bin --exact forwards_inner_result >metal-wrapper.rust.log
reject_schedule 's/Ok(run_shots_with_metrics(circuit, shots, precision, seed)?.counts)/Ok(run_shots_with_metrics(circuit, shots, precision, seed).map(|result| result.counts).unwrap_or_default())/' \
    metal-wrapper-masks-error "$metal_schedule" wrapper
reject_schedule 's/Precision::F32 => runtime::run_cuda_shots(circuit, shots, precision, seed),/Precision::F32 => Ok(runtime::run_cuda_shots(circuit, shots, precision, seed).unwrap_or_default()),/' \
    cuda-wrapper-masks-error crates/qulomb-core/src/simulator/dispatch.rs source
reject_schedule '/^    fn run_shots(/,/^    }/s/\.map_err(to_py_err)/.or_else(|_| Ok(Vec::new()))/' \
    pyo3-shot-wrapper-masks-error crates/qulomb-python/src/simulator.rs source
reject_schedule '/^    def run_shots(/,/^    def _run_trajectory(/s/^            _raise_public_native_error(exc)$/            return {}/' \
    public-python-shot-wrapper-masks-error python/qulomb/simulator.py source
reject_schedule '/im\[basis\] = F::cast_from/s/, scale, keep/, -scale, keep/' \
    cpu-conjugates-retained-amplitude "$sourcepath" source
reject_schedule 's/let keep = projected_outcome(basis, targets, target_count) == outcome;/let keep = projected_outcome(basis, targets, target_count) != outcome;/' \
    cpu-inverted-projection "$sourcepath" source
reject_schedule 's/norm\[0\] = sum + correction;/norm[0] = sum;/' \
    cpu-ignores-norm-correction "$sourcepath" source
reject_schedule 's/host::sync(self.client, \&\[\&self.re, \&self.im\])/host::sync(self.client, \&[\&self.re])/' \
    cpu-missing-imaginary-fence crates/qulomb-core/src/simulator/cpu/measurement.rs lean
# Rust macro metavariables must stay literal in the mutant.
# shellcheck disable=SC2016
reject_schedule 's/\$collapse(\$state, descriptor, outcome)?;/let _ = $collapse($state, descriptor, outcome);/' \
    cpu-continues-after-collapse-error crates/qulomb-core/src/simulator/cpu/sampling.rs source
reject_schedule 's/\[\&metadata, \&rows, \&state.real, \&state.imag\]/[\&metadata, \&rows]/' \
    metal-missing-active-state-fence "$metal_schedule" lean
reject_schedule 's/\[status, classical, \&state.real, \&state.imag\]/[status, classical]/' \
    cuda-missing-active-state-fence "$cuda_schedule" lean
reject_schedule 's/    sync_client(client, \&\[\&metadata, \&rows, \&state.real, \&state.imag\])?;/    let _ = sync_client(client, \&[\&metadata, \&rows, \&state.real, \&state.imag]);/' \
    metal-ignores-fence-error "$metal_schedule" source
reject_schedule 's/\&mut state.imag,/\&mut state.real,/' \
    metal-unitary-swaps-wrong-state "$metal_schedule" source
reject_schedule '/^                    shot_offset,$/s/shot_offset,/shot_offset: 0,/' \
    metal-wide-local-shot-not-global "$batch_schedule" source
reject_schedule 's/next.start,/previous.start,/' \
    wide-parent-overwrites-child crates/qulomb-core/src/simulator/wide_measurement.rs source

reject_schedule 's/\.get(measurement_ordinal)/.get(0)/' \
    cuda-reuses-first-measurement-descriptor "$batch_schedule" source
reject_schedule '/^    metadata\[0\] = failed;$/a\    metadata[0] = 0u32;' \
    metal-overwrites-failed-status crates/qulomb-core/src/kernels/sampler.rs source
reject_schedule '/^    let class_base = shot \* classical_words;$/i\    status[shot] = 0u32;' \
    sample-clears-status-after-latch "$sourcepath" source
reject_schedule '/if (!(selected_norm/s/status\[shot\] == 0u32/status[shot] == 5u32/' \
    sample-overwrites-first-error "$sourcepath" lean

# Alter an actually consumed operand rather than the mathematical oracle.
cuda_host=crates/qulomb-core/src/simulator/runtime/cuda/execution.rs
sed 's/let outcome_count = 1usize.checked_shl/let outcome_count = 2usize.checked_shl/' \
    "$root/$cuda_host" >"badroot/$cuda_host"
python3 -B "$width_script" "$out/badroot" >mutant/ActualShotOutcomeWidth.lean
(cd mutant && lean -DwarningAsError=true -o ActualShotOutcomeWidth.olean ActualShotOutcomeWidth.lean)
if LEAN_PATH="$out/mutant:$out" lean -DwarningAsError=true ShotOutcomeWidth.lean >cuda-width-radix.log; then
    echo "wrong CUDA outcome count incorrectly passed"
    exit 1
fi
grep -q 'error: unsolved goals' cuda-width-radix.log
cp "$root/$cuda_host" "badroot/$cuda_host"
echo "cuda-width-radix rejected"

sed 's/work.max(operands).max(launched - 1)/work.max(launched - 1)/' \
    "$root/crates/qulomb-core/src/simulator/runtime/cuda/kernels.rs" \
    >badroot/crates/qulomb-core/src/simulator/runtime/cuda/kernels.rs
if python3 -B "$width_script" "$out/badroot" >cuda-state-address-bypass.log 2>&1; then
    echo "CUDA probability width without state extent incorrectly passed"
    exit 1
fi
grep -q 'expected a single audited measurement operand' cuda-state-address-bypass.log
cp "$root/crates/qulomb-core/src/simulator/runtime/cuda/kernels.rs" \
    badroot/crates/qulomb-core/src/simulator/runtime/cuda/kernels.rs
echo "cuda-state-address-bypass rejected"

if [[ $# == 2 ]]; then
    (cd "$emission"; sha256sum mid-*.{ll,meta,msl,ptx}) >"$out/offline-observed.sha256"
    emitted="$root/verification/measurement-source/lower_mid_emitted.py"
    python3 -B "$emitted" "$emission" >MidEmission.lean
    lean -DwarningAsError=true MidEmission.lean
    python3 -B "$emitted" "$emission" --wide
    echo "Metal and CUDA wide result transport checked"
    mkdir artifact-mutant
    function reject_wide() {
        cp "$emission"/mid-*.{ll,meta,msl,ptx} artifact-mutant/
        sed -i "$1" "artifact-mutant/$2"
        if python3 -B "$emitted" artifact-mutant --wide >"$3.log" 2>&1; then
            echo "$3 incorrectly passed"
            return 1
        fi
        grep -q 'missing/ambiguous generated branch' "$3.log"
        echo "$3 rejected"
    }
    reject_wide 's/store i32 %v750, ptr addrspace(1) %v753/store i32 %v744, ptr addrspace(1) %v753/' \
        mid-select-U64-wide.ll wide-llvm-high-word-lost
    reject_wide 's/%v746 = mul i64 %v514, 2/%v746 = mul i64 %v514, 1/' \
        mid-select-U64-wide.ll wide-llvm-shot-stride
    reject_wide 's/%v296 = or i64 %v288, %v295/%v296 = or i64 %v288, %v293/' \
        mid-collapse-U64-wide.ll wide-llvm-join-without-shift
    reject_wide 's/uint64_t const v315 = 2;/uint64_t const v315 = 1;/' \
        mid-select-U64-wide.msl wide-msl-shot-stride
    reject_wide 's/\*v331 = v323;/\*v331 = v314;/' mid-select-U64-wide.msl wide-msl-high-word-lost
    reject_wide 's/bool const v82 = v81 != v54;/bool const v82 = v81 != v40;/' \
        mid-collapse-U64-wide.msl wide-msl-low-only-comparison
    reject_wide 's/\*v163 = v3;/\*v163 = 1;/' \
        mid-collapse-U64-wide.msl wide-msl-skips-first-projection-target
    reject_wide 's/bool const v34 = v447 >= v389;/bool const v34 = v447 > v389;/' \
        mid-select-U64-wide.msl wide-msl-allows-one-padded-shot
    reject_wide 's/bool const v28 = false;/bool const v28 = true;/' \
        mid-collapse-U64-wide.msl wide-msl-ignores-padded-lane
    reject_wide 's/setp.ne.b64\([[:space:]]*%p2, %rd26, 0;\)/setp.eq.b64\1/' \
        mid-collapse-U64-wide.ptx wide-ptx-truncates-divisor
    reject_wide 's/%r19, \[%rd73\]/%r19, [%rd14]/' \
        mid-collapse-U64-wide.ptx wide-ptx-reuses-first-projection-target
    reject_wide 's/%rd39+4\], %rd40;/%rd39+4], %rd64;/' \
        mid-select-U64-wide.ptx wide-ptx-high-word-lost

    reject_emission() {
        cp "$emission"/mid-*.{ll,meta,msl} artifact-mutant/
        sed -i "$1" "artifact-mutant/$2"
        python3 -B "$emitted" artifact-mutant >MidEmission.lean
        if lean -DwarningAsError=true MidEmission.lean >"$3.log"; then
            echo "$3 incorrectly passed"
            return 1
        fi
        grep -qm 1 -E 'error: (Application type mismatch|Type mismatch)' "$3.log"
        echo "$3 rejected"
    }
    reject_emission 's/v258 = v256 < v257;/v258 = v256 <= v257;/' mid-select-U32.msl msl-strict-compare
    reject_emission 's/v696 = fcmp olt float/v696 = fcmp ole float/' mid-select-U64.ll llvm-strict-compare
    reject_bad_operand() {
        cp "$emission"/mid-*.{ll,meta,msl} artifact-mutant/
        sed -i "$1" "artifact-mutant/$2"
        if python3 -B "$emitted" artifact-mutant >"$3.log" 2>&1; then
            echo "$3 incorrectly passed"
            return 1
        fi
        grep -q 'missing/ambiguous generated branch' "$3.log"
        echo "$3 rejected"
    }

    # Exercise the actually consumed fields, not just hash-shaped operations.
    for width in 32 64; do
        reject_bad_operand 's/v105 = uint32_t(v433);/v105 = uint32_t(v379);/' \
            "mid-select-U$width.msl" "msl$width-shot-from-seed"
        reject_bad_operand 's/v382 = info_v373.scalars_u32\[3\];/v382 = info_v373.scalars_u32[0];/' \
            "mid-select-U$width.msl" "msl$width-ordinal-from-seed"
        reject_bad_operand 's/v203 = v201 >> v202;/v203 = v379 >> v202;/' \
            "mid-select-U$width.msl" "msl$width-draw-bypasses-hash"
    done
    reject_bad_operand 's/%v583 = add i32 %v525, %v493/%v583 = add i32 %v525, %v517/' \
        mid-select-U32.ll llvm32-shot-from-seed
    reject_bad_operand 's/%v577 = trunc i64 %v500 to i32/%v577 = add i32 %v519, 0/' \
        mid-select-U64.ll llvm64-shot-from-seed
    reject_bad_operand 's/%v657 = lshr i32 %v655, 8/%v657 = lshr i32 %v517, 8/' \
        mid-select-U32.ll llvm32-draw-bypasses-hash
    reject_bad_operand 's/%v652 = lshr i32 %v650, 8/%v652 = lshr i32 %v519, 8/' \
        mid-select-U64.ll llvm64-draw-bypasses-hash
    for width in 32 64; do
        reject_bad_operand 's/v56 = v55 >> v54;/v56 = v55 >> v50;/' \
            "mid-prob-U$width.msl" "msl$width-prob-shift-cursor"
        reject_bad_operand 's/v55 = v31 >> v54;/v55 = v31 >> v50;/' \
            "mid-collapse-U$width.msl" "msl$width-collapse-shift-cursor"
    done
    reject_bad_operand 's/v254 = lshr i32 %v284, %v252/v254 = lshr i32 %v284, %v280/' \
        mid-prob-U32.ll llvm32-prob-shift-cursor
    reject_bad_operand 's/v256 = lshr i64 %v283, %v254/v256 = lshr i64 %v283, %v279/' \
        mid-prob-U64.ll llvm64-prob-shift-cursor
    reject_bad_operand 's/v278 = lshr i32 %v263, %v277/v278 = lshr i32 %v263, %v319/' \
        mid-collapse-U32.ll llvm32-collapse-shift-cursor
    reject_bad_operand 's/v281 = lshr i64 %v266, %v280/v281 = lshr i64 %v266, %v315/' \
        mid-collapse-U64.ll llvm64-collapse-shift-cursor
    reject_bad_operand 's/v696 = fcmp olt float %v778, %v690/v696 = fcmp olt float %v690, %v690/' \
        mid-select-U64.ll llvm64-compares-prefix-to-itself
    reject_bad_operand 's/v702 = fcmp olt float %v789, %v696/v702 = fcmp olt float %v696, %v696/' \
        mid-select-U32.ll llvm32-compares-prefix-to-itself
    for width in 32 64; do
        reject_bad_operand 's/v258 = v256 < v257;/v258 = v257 < v257;/' \
            "mid-select-U$width.msl" "msl$width-compares-prefix-to-itself"
    done

    reject_bad_operand 's/store i32 %v786, ptr addrspace(1) %v742/store i32 %v493, ptr addrspace(1) %v742/' \
        mid-select-U32.ll llvm32-stores-shot-not-outcome
    reject_bad_operand 's/trunc i64 %v775 to i32/trunc i64 %v500 to i32/' \
        mid-select-U64.ll llvm64-stores-shot-not-outcome

fi
