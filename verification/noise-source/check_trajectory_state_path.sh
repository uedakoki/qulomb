#!/usr/bin/env bash
# Connect selected native branch components through the actual terminal path.
set -euo pipefail
[[ $# == 1 || ( $# == 2 && $2 == --tree ) ]] || { echo "usage: $0 NEW_OUTPUT [--tree]" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib packages used by noise-source}"
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
# Reuse reviewed direct GPU dispatch/launch/fence and public Kraus bridge sources,
# and the CPU compensated accumulator, without unrelated density proofs.
awk '
  $2 == "crates/qulomb-core/src/simulator/reduction.rs" ||
  $2 ~ "^crates/qulomb-core/src/simulator/(metal[.]rs|metal/(runtime|readback)[.]rs|runtime[.]rs|runtime/cuda[.]rs|runtime/cuda/(execution|kernels)[.]rs)$" ||
  $2 ~ "^python/(qulomb/(__init__|simulator)|qulomb_quri/(__init__|_density_noise))[.]py$" {
      if (seen[$2]++) duplicate = 1
      count++
      print
  }
  END { exit duplicate || count != 12 }
' "$root/verification/raw-gpu-geometry/admission.sha256" "$here/bounded-kraus-source.sha256" \
    > "$out/shared-source.sha256" || {
    echo 'expected exactly one of each reviewed dispatch/launch/fence, CPU accumulator and public Kraus entry' >&2
    exit 1
}
python3 -B "$root/verification/check_capture_source.py" "$root" "$out/shared-source.sha256"
python3 -B "$root/verification/check_capture_source.py" "$root" "$here/trajectory-state-live.sha256"
bash "$here/check_gpu_trajectory.sh" "$out/action" | tee "$out/action.log"
bash "$here/check_trajectory_terminal.sh" "$out/terminal" | tee "$out/terminal.log"
export LEAN_PATH="$out:$out/action:$out/terminal:$LEAN_PATH"
cp "$here/"{TrajectoryNormalizationBound,TrajectoryStatePath,TrajectorySpec,TrajectoryRefinement,TrajectoryChoiceRefinement,TrajectoryBranchLive,TrajectoryHeapSpec,TrajectoryHeapSource,TrajectoryCommittedBorn,CpuTrajectory}.lean "$out/"
python3 -B "$here/lower_trajectory_selector.py" "$root" > "$out/NativeTrajectorySelector.lean"
python3 -B "$here/lower_cpu_trajectory.py" "$root/crates/qulomb-core/src/simulator/trajectory.rs" \
    > "$out/NativeCpuTrajectory.lean"
(
    cd -- "$out/action"
    lean -DwarningAsError=true -o GpuTrajectoryProtocol.olean GpuTrajectoryProtocol.lean
)
(
    cd -- "$out"
    for module in TrajectoryNormalizationBound TrajectoryStatePath TrajectorySpec TrajectoryRefinement \
        NativeTrajectorySelector TrajectoryChoiceRefinement TrajectoryBranchLive \
        TrajectoryHeapSpec TrajectoryHeapSource TrajectoryCommittedBorn NativeCpuTrajectory CpuTrajectory; do
        lean -DwarningAsError=true -o "$module.olean" "$module.lean"
    done
    # Check the actual public shapes, not just that names are present.
    lean -DwarningAsError=true --stdin TrajectoryContractCheck.lean <<'LEAN'
import TrajectoryCommittedBorn
import CpuTrajectory

open TrajectorySpec TrajectoryChoiceRefinement CpuTrajectory in
example {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}
    (ops : List (Operation n F)) (initial ideal actualInitial actual : State n F)
    (draws : List F) (draw : F) (j : Fin n)
    (run : Run ops (draws,initial) ([draw],ideal))
    (reference : TrajectorySpec.terminal ideal draw j)
    (reset : Except E (State n F)) (schedule : State n F → Except E (State n F))
    (start : reset = .ok actualInitial) (steps : schedule actualInitial = .ok actual)
    (read : State n F → Fin n → F)
    (δ mag leafError subError sumRound mulRound : F)
    (state : ∀ i, TrajectoryNormalizationBound.close δ (actual i) (ideal i))
    (fits : ∀ i, |(ideal i).1| ≤ mag ∧ |(ideal i).2| ≤ mag)
    (roundLeaf : ∀ i, |read actual i-born actual i| ≤ leafError)
    (leafNonneg : 0 ≤ leafRadius δ mag leafError) (subNonneg : 0 ≤ subError)
    (finite : F → Bool) (sum : List F → F) (mul sub : F → F → F)
    (invalidLeaf invalidRoot noPositive overflow : E)
    (allValid : ∀ i, finite (read actual i) = true ∧ 0 ≤ read actual i)
    (totalValid : let total := sum (List.ofFn (read actual))
      finite total = true ∧ 0 < total)
    (sumLocal : let a := List.ofFn (read actual); |sum a-a.sum| ≤ sumRound)
    (startLocal : let total := sum (List.ofFn (read actual)); |mul draw total-draw*total| ≤ mulRound)
    (width : n ≤ 2^64)
    (checks : ∀ i ≤ j.val, let a := List.ofFn (read actual)
      checkedUpdates .cuda sub subError (mul draw (sum a)) (a.take i))
    (leftMargin : let ws := List.ofFn (born ideal)
      let w := leafRadius δ mag leafError
      (ws.take j.val).sum + (thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) ≤ draw*ws.sum)
    (rightMargin : let ws := List.ofFn (born ideal)
      let w := leafRadius δ mag leafError
      draw*ws.sum + (thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) <
        (ws.take (j.val+1)).sum)
    (positiveMass : leafRadius δ mag leafError < born ideal j) :
    let observe := fun stored => NativeCpuTrajectory.terminal finite (fun p => decide (0 ≤ p))
      (fun p => decide (0 < p)) mul sub (fun a b => decide (a < b)) (fun a b => decide (a ≤ b))
      sum invalidLeaf invalidRoot noPositive overflow draw (List.ofFn (read stored))
    shotOutcome ops initial (.ok draws) (NativeCpuTrajectory.shot schedule observe reset) := by
  refine CpuTrajectory.shot_from_schedule ops initial ideal actualInitial actual
    draws draw j run reference reset schedule _ start steps ?_
  exact CpuTrajectory.terminal_key actual ideal (read actual) δ mag leafError subError sumRound mulRound
    state fits roundLeaf leafNonneg subNonneg draw j reference finite sum mul sub
    invalidLeaf invalidRoot noPositive overflow allValid totalValid sumLocal startLocal
    width checks leftMargin rightMargin positiveMass

open TrajectorySpec in
example {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}
    (ops : List (Operation n F)) (initial : State n F)
    (input : Nat → Except E (List F)) (actual reference : Nat → Except E Nat) (ids : List Nat)
    (insert : TrajectoryTerminal.Rows → Nat → Except E TrajectoryTerminal.Rows)
    (fits : CpuTrajectory.InsertsFit actual insert [] ids)
    (observed : ∀ i ∈ ids, shotOutcome ops initial (input i) (actual i))
    (spec : ∀ i ∈ ids, shotOutcome ops initial (input i) (reference i)) :
    (NativeCpuTrajectory.collect actual insert [] ids).map TrajectoryRefinement.visible =
      observations (ids.map reference) :=
  CpuTrajectory.public_batch ops initial input actual reference ids insert fits observed spec

example {E Rows : Type} (shotAt : Nat → Except E Nat)
    (insert : Rows → Nat → Except E Rows) (rows current : Rows) (before after : List Nat)
    (i : Nat) (e : E) (reached : NativeCpuTrajectory.collect shotAt insert rows before = .ok current)
    (failed : shotAt i = .error e ∨ ∃ k, shotAt i = .ok k ∧ insert current k = .error e) :
    NativeCpuTrajectory.collect shotAt insert rows (before ++ i :: after) = .error e :=
  CpuTrajectory.first_error shotAt insert rows current before after i e reached failed

example (len i : Nat) : NativeTrajectory.terminalLeafSlot len i = len+i := rfl

example (len i : Nat) : NativeTrajectory.terminalKey (len+i) len = i :=
  Nat.add_sub_cancel_left len i

example (node len : Nat) : NativeTrajectory.terminalActive node len = decide (node < len) := rfl

example {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (sub : F → F → F) (read : Nat → F) (threshold : F) (depth k : Nat) :
    let node := (TrajectoryCommittedBorn.walk (TrajectoryStatePath.nextNode sub read) k (1,threshold)).1
    TrajectoryHeapSpec.AtDepth k node ∧
      NativeTrajectory.terminalActive node (2^depth) = decide (k < depth) := by
  refine ⟨?_, TrajectoryCommittedBorn.native_while sub read threshold depth k⟩
  simpa only [Nat.zero_add] using
    TrajectoryCommittedBorn.native_stops sub read k 1 threshold TrajectoryHeapSpec.root_depth

open TrajectorySpec in
example {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}
    (ops : List (Operation n F)) (v : State n F) (ds : List F) (key : Nat) :
    shotOutcome (E := E) ops v (.ok ds) (.ok key) ↔
      ∃ i : Fin n, i.val = key ∧ ∃ last draw,
        Run ops (ds,v) ([draw],last) ∧ 0 ≤ draw ∧ draw < 1 ∧
        i.val < (List.ofFn (born last)).length ∧
        ((List.ofFn (born last)).take i.val).sum ≤ draw*(List.ofFn (born last)).sum ∧
        draw*(List.ofFn (born last)).sum < ((List.ofFn (born last)).take (i.val+1)).sum := Iff.rfl

open TrajectorySpec in
example {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}
    (ops : List (Operation n F)) (v : State n F) (first reported : E) :
    shotOutcome ops v (.error first) (.error reported) ↔ first = reported := Iff.rfl

open TrajectorySpec in
example {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}
    (ops : List (Operation n F)) (initial : State n F)
    (input : Nat → Except E (List F)) (actual reference : Nat → Except E Nat) (ids : List Nat)
    (a : ∀ i ∈ ids, shotOutcome ops initial (input i) (actual i))
    (r : ∀ i ∈ ids, shotOutcome ops initial (input i) (reference i)) :
    (TrajectoryTerminal.collect actual [] ids).map TrajectoryRefinement.visible =
      ((ids.map reference).mapM id).map (fun keys query => keys.count query) :=
  TrajectoryRefinement.public_after_local_refinement ops initial input actual reference ids a r

open TrajectorySpec in
example {n : Nat} (ops : List (Operation n ℚ))
    (initial last : State n ℚ) (draws : List ℚ) (draw : ℚ)
    (run : Run ops (draws,initial) ([draw],last)) (tree : TrajectoryTerminal.Tree)
    (leaves : TrajectoryTerminal.leaves tree = List.ofFn (born last))
    (nonnegative : TrajectoryTerminal.nonnegative tree)
    (positive : 0 < TrajectoryTerminal.mass tree) (lower : 0 ≤ draw) (upper : draw < 1) :
    shotOutcome (E := Empty) ops initial (.ok draws)
      (.ok (TrajectoryTerminal.choose tree (draw*TrajectoryTerminal.mass tree))) :=
  TrajectoryRefinement.reference_shot ops initial last draws draw run tree leaves
    nonnegative positive lower upper

open TrajectorySpec in
example {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : Nat} (ks : List (Matrix n F)) (v : State n F) (j : Fin ks.length)
    (draw : F) (rest : List F) (picked : pick (weights ks v) draw j.val)
    (mul : F → F → F) (scratch : Nat → Cell F)
    {pRoot qRoot floor s massErr hostErr actionErr mag mulErr : F}
    (normalizeIdeal : mass (act ks[j] v) = pRoot^2)
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (massErrBound : |pRoot^2-qRoot^2| ≤ massErr) (host : |s-1/qRoot| ≤ hostErr)
    (action : ∀ i : Fin n, TrajectoryNormalizationBound.close actionErr (scratch i) (act ks[j] v i))
    (fits : ∀ i : Fin n, |(act ks[j] v i).1| ≤ mag ∧ |(act ks[j] v i).2| ≤ mag)
    (multiply : ∀ i : Fin n, let (re,im) := scratch i
      |mul re s-re*s| ≤ mulErr ∧ |mul im s-im*s| ≤ mulErr) :
    let error := mulErr+(hostErr+1/floor)*actionErr+mag*(hostErr+massErr/(2*floor^3))
    ∃ ideal : State n F, Step (.inr ks) (draw::rest,v) (rest,ideal) ∧
      ∀ i : Fin n, ∃ stored,
        NativeTrajectory.normalize n i mul s scratch = some (i.val,stored) ∧
        |stored.1-(ideal i).1| ≤ error ∧ |stored.2-(ideal i).2| ≤ error :=
  TrajectoryRefinement.selected_source_state ks v j draw rest picked mul scratch
    normalizeIdeal positive pFloor qFloor massErrBound host action fits multiply

open TrajectoryChoiceRefinement in
example {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (b : GpuTrajectoryProtocol.Backend) (update : F → F → F) (threshold : F) (stored : List F) :
    (match b with
      | .metal => NativeTrajectorySelector.metalFirst update (fun x => decide (0 < x))
          (fun x y => decide (x < y)) threshold 0 stored
      | .cuda => NativeTrajectorySelector.cudaFirst update (fun x => decide (0 < x))
          (fun x y => decide (x < y)) threshold stored)
      = firstCrossing (observed b update threshold stored) :=
  TrajectoryBranchLive.source_first_eq b update threshold stored

open TrajectoryChoiceRefinement in
example {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (stored exact : List F) {draw threshold : F} {j : Nat}
    (aligned : stored.length = exact.length)
    (nonnegative : ∀ w ∈ exact, 0 ≤ w)
    (picked : TrajectorySpec.pick exact draw j)
    {weightError roundError drawError : F}
    (thresholdBound : |threshold-draw*exact.sum| ≤ drawError)
    (nonnegativeWeight : 0 ≤ weightError) (nonnegativeRound : 0 ≤ roundError)
    (paired : ∀ i ≤ j,
      List.Forall₂ (fun a q => |a-q| ≤ weightError) (stored.take i) (exact.take i))
    (localChecks : ∀ i ≤ j,
      checkedUpdates b update roundError (exactCursor b threshold 0) (stored.take i))
    (weightBound : ∀ i ≤ j, ∀ hx : i < stored.length, ∀ hw : i < exact.length,
      |stored[i]'hx-exact[i]'hw| ≤ weightError)
    (localHit : ∀ i ≤ j, ∀ hx : i < stored.length, b = .metal →
      let before := (stored.take i).foldl update (exactCursor b threshold 0)
      |update before (stored[i]'hx)-exactUpdate b before (stored[i]'hx)| ≤ roundError)
    (leftGap : (exact.take j).sum + (drawError+((j : F)+1)*(weightError+roundError)) ≤ draw*exact.sum)
    (rightGap : draw*exact.sum + (drawError+((j : F)+1)*(weightError+roundError)) < (exact.take (j+1)).sum)
    (massGap : ∀ hj : j < exact.length, weightError < exact[j]'hj) :
    (match b with
      | .metal => NativeTrajectorySelector.metalFirst update (fun x => decide (0 < x))
          (fun x y => decide (x < y)) threshold 0 stored
      | .cuda => NativeTrajectorySelector.cudaFirst update (fun x => decide (0 < x))
          (fun x y => decide (x < y)) threshold stored) = some j := by
  have checked : TrajectoryBranchLive.CheckedComparison b update stored exact draw threshold j :=
    ⟨aligned,nonnegative,picked,weightError,roundError,drawError,thresholdBound,
      nonnegativeWeight,nonnegativeRound,paired,localChecks,weightBound,localHit,
      leftGap,rightGap,massGap⟩
  have predicted := TrajectoryBranchLive.source_picks_from_local checked
  cases b <;> exact predicted

open TrajectorySpec in
example {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}
    {b : GpuTrajectoryProtocol.Backend} {update : F → F → F} {stored : List F}
    {draw threshold : F} (ks : List (Matrix n F)) (v next : State n F)
    (j : Fin ks.length) (rest : List F)
    (checked : TrajectoryBranchLive.CheckedComparison b update stored (weights ks v) draw threshold j.val)
    (independent : Step (.inr ks) (draw::rest,v) (rest,next))
    (fallback : List F → Except E Nat)
    (prepare : GpuTrajectoryProtocol.State F → Nat → Except E (GpuTrajectoryProtocol.State F))
    (norm : GpuTrajectoryProtocol.State F → Except E F)
    (normalize : GpuTrajectoryProtocol.State F → F → Except E (GpuTrajectoryProtocol.State F))
    (original scratch output : GpuTrajectoryProtocol.State F) (mul : F → F → F) (invalid : E)
    (allWeights : GpuTrajectoryProtocol.weights prepare norm original (List.range ks.length) = .ok stored)
    (reapply : prepare original j.val = .ok scratch)
    {pRoot qRoot floor scale massErr hostErr actionErr mag mulErr : F}
    (normalizeIdeal : mass (act ks[j] v) = pRoot^2)
    (scalar : TrajectoryStatePath.usedMass b stored norm scratch j.val invalid = .ok (qRoot^2))
    (writes : normalize scratch (qRoot^2) = .ok output)
    (liveCells : ∀ i < n, NativeTrajectory.normalize n i mul scale scratch = some (i,output i))
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (massBound : |pRoot^2-qRoot^2| ≤ massErr) (host : |scale-1/qRoot| ≤ hostErr)
    (action : TrajectoryStatePath.stateClose n actionErr scratch (TrajectoryBranchLive.addressed (act ks[j] v)))
    (fits : ∀ i : Fin n, |(act ks[j] v i).1| ≤ mag ∧ |(act ks[j] v i).2| ≤ mag)
    (multiply : ∀ i < n, let (x,y) := scratch i
      |mul x scale-x*scale| ≤ mulErr ∧ |mul y scale-y*scale| ≤ mulErr)
    (depth : Nat) (dimension : n = 2^depth)
    (finalDraw storedDraw : F) (lo : 0 ≤ finalDraw) (hi : finalDraw < 1)
    (positiveMass : 0 < mass next)
    (tree : TrajectoryHeapSpec.Complete F depth)
    (leafOrder : TrajectoryHeapSpec.weights tree = List.ofFn (born next))
    (read : Nat → F) (mulf sub : F → F → F)
    (leafRound addRound subRound finalMag drawRound mulRound maxRoot : F)
    (nextFits : ∀ i : Fin n, |(next i).1| ≤ finalMag ∧ |(next i).2| ≤ finalMag)
    (leaves : ∀ i : Fin n, |read (n+i.val)-((output i).1^2+(output i).2^2)| ≤ leafRound)
    (adds : TrajectoryCommittedBorn.LocalAdds read addRound tree 1)
    (castDraw : |storedDraw-finalDraw| ≤ drawRound) (rootFits : |read 1| ≤ maxRoot)
    (launchPositive : 0 < read 1)
    (roundMul : |mulf storedDraw (read 1)-storedDraw*read 1| ≤ mulRound)
    (checks :
      let e := mulErr+(hostErr+1/floor)*actionErr+mag*(hostErr+massErr/(2*floor^3))
      let budget := TrajectoryCommittedBorn.heapBudget (leafRound+2*(e*(2*finalMag+e))) addRound
      TrajectoryCommittedBorn.CheckedPath sub read budget subRound tree 1
        (finalDraw*TrajectoryHeapSpec.mass tree) (mulf storedDraw (read 1))
        (mulRound+drawRound*maxRoot+budget depth)) :
    let pickLive := fun xs => match TrajectoryBranchLive.liveFirst b update threshold xs with
      | some index => Except.ok index
      | none => fallback xs
    let node := (TrajectoryCommittedBorn.walk (TrajectoryStatePath.nextNode sub read)
      depth (1,mulf storedDraw (read 1))).1
    GpuTrajectoryProtocol.commit original
      (GpuTrajectoryProtocol.step b prepare norm pickLive normalize invalid original ks.length)
        = (output,.ok ()) ∧
    0 < read 1 ∧ ∃ i : Fin n, terminal next finalDraw i ∧
      node = n+i.val ∧ NativeTrajectory.terminalKey node n = i.val ∧ node < 2*n := by
  have committed := TrajectoryBranchLive.source_commits_independent_state ks v next j rest checked independent
    fallback prepare norm normalize original scratch output mul invalid allWeights reapply
    normalizeIdeal scalar writes liveCells positive pFloor qFloor massBound host action fits multiply
  exact TrajectoryCommittedBorn.source_key_from_commit depth dimension next committed
    finalDraw storedDraw lo hi positiveMass tree leafOrder read mulf sub
    leafRound addRound subRound finalMag drawRound mulRound maxRoot
    nextFits leaves adds castDraw rootFits launchPositive roundMul checks
LEAN
) | tee "$out/lean.log"
if grep -q sorryAx "$out/lean.log"; then exit 1; fi
mkdir -- "$out/phase-probe"
(
    cd -- "$root" # Resolve the repository-pinned Rust toolchain, not a directory outside it.
    python3 -B "$here/trajectory_normalization_probe.py" "$root" "$out/phase-probe"
) | tee "$out/phase-probe.log"

# The separate Rust host replay already checks that the translated source
# with this off-by-one changes a basis key, not merely its SHA. Lower the
# same fixture to Lean and demand the ordinary decoder proof to reject it.
mkdir -- "$out/wrong-key"
(
    cd -- "$out/wrong-key"
    python3 -B "$here/lower_gpu_trajectory.py" "$out/terminal/wrong-key-kernel.rs" > NativeTrajectory.lean
    LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true -o NativeTrajectory.olean NativeTrajectory.lean
    if LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true "$here/TrajectoryCommittedBorn.lean" > lean.log 2>&1; then
        echo "GPU trajectory terminal proof accepted an off-by-one source key" >&2
        exit 1
    fi
    grep -m1 -E '^.*TrajectoryCommittedBorn.lean:[0-9]+:[0-9]+: error: unsolved goals' lean.log
)

# Reuse the earlier same-run, same-source branch and terminal modules.
if [[ $# == 2 ]]; then
    tree="$out/tree-geometry"
    mkdir -- "$tree"
    python3 -B "$here/lower_trajectory_tree_geometry.py" "$root" "$tree" --raw-grid
    cp "$root/verification/raw-gpu-geometry/Geometry.lean" "$tree/"
    (
        cd -- "$tree"
        export LEAN_PATH="$tree:$LEAN_PATH"
        for unit in NativeRawGrid Geometry NativeTrajectoryGeometry; do
            lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
        done
        lean -DwarningAsError=true "$here/TrajectoryTreeGeometry.lean" > stock.log
        mkdir -- wrong-first-parent
        python3 -B "$here/lower_trajectory_tree_geometry.py" "$root" wrong-first-parent --skip-metal-level
        diff -u NativeTrajectoryGeometry.lean wrong-first-parent/NativeTrajectoryGeometry.lean \
            > wrong-first-parent/source.diff || [[ $? == 1 ]]
        grep -Fq '+def metalFirst (len : Nat) : Nat := len / 4' wrong-first-parent/source.diff
        (
            cd -- wrong-first-parent
            LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true \
                -o NativeTrajectoryGeometry.olean NativeTrajectoryGeometry.lean
            if LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true \
                "$here/TrajectoryTreeGeometry.lean" > rejected.log 2>&1; then
                echo "terminal tree proof accepted a missing deepest parent launch" >&2
                exit 1
            fi
            grep -F 'halves depth' rejected.log
            grep -F 'first Backend.metal' rejected.log
        )
        mkdir -- wrong-fence
        python3 -B "$here/lower_trajectory_tree_geometry.py" "$root" wrong-fence \
            --move-metal-read-before-fence
        diff -u NativeTrajectoryGeometry.lean wrong-fence/NativeTrajectoryGeometry.lean \
            > wrong-fence/source.diff || [[ $? == 1 ]]
        grep -Fq '+def metalTail : List Phase := [.draw, .launch, .read, .fence, .validate, .insert]' \
            wrong-fence/source.diff
        (
            cd -- wrong-fence
            LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true \
                -o NativeTrajectoryGeometry.olean NativeTrajectoryGeometry.lean
            if LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true \
                "$here/TrajectoryTreeGeometry.lean" > rejected.log 2>&1; then
                echo "terminal tree proof accepted reading the outcome before fencing"
                exit 1
            fi
            grep -F 'sourceTail Backend.metal' rejected.log
        )
        mkdir -- restored
        python3 -B "$here/lower_trajectory_tree_geometry.py" "$root" restored
        cmp NativeTrajectoryGeometry.lean restored/NativeTrajectoryGeometry.lean
        lean -DwarningAsError=true "$here/TrajectoryTreeGeometry.lean" > restored.log
        cmp stock.log restored.log
    )
fi
