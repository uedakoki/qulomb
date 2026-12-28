import CpuKrausComposition

/-! These consumers require result shapes, not only that theorem names exist. -/

open Aeneas Aeneas.Std Block.simulator.trajectory
open TrajectorySpec CpuKrausSelect TrajectoryBranchLive CpuKrausComposition

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

-- A bounded, admitted CPU bit layout supplies address coverage without
-- asking the checker to trust a caller-provided permutation.
example {V E P : Type} {qubits : Nat} (targets : Slice Usize)
    (targetIn : ∀ q ∈ targets.val, q.val < qubits)
    (targetUnique : targets.val.Nodup) (wordRoom : qubits < NoiseActualSplit.WordWidth)
    (ks : List (Matrix (2^qubits) F)) (initial : OwnedKrausCallback.Frame (State (2^qubits) F))
    (j : Fin ks.length)
    (preview : ∀ i : Fin ks.length, Preview V (act ks[i] initial.live) (2^targets.val.length)
      (KrausAdmissionLayout.targetIndices targets) (KrausAdmissionLayout.place targets targetIn))
    (zero : V) (encode : F → V) (rowAdd : V → V → V)
    (rowProduct : (V × V) → (V × V) → (V × V))
    (coefficients : Fin ks.length → CpuKrausOrderedCommit.Frame V)
    (rowMatches : ∀ i, (preview i).eval =
      liveRow (KrausAdmissionLayout.place targets targetIn) (2^targets.val.length)
        zero encode rowAdd rowProduct (coefficients i) initial.live)
    (decode : V → F) (invalid : E) (rawScratch : State (2^qubits) F → CpuKrausOrderedCommit.Frame V)
    (weights : Slice F)
    (sized : weights.val.length = ks.length) (width : ks.length ≤ 2^UScalarTy.Usize.numBits)
    (seed : CpuTrajectorySeeded.Word) (rest : List F)
    (finite : F → Bool) (total : List F → F) (mul sub : F → F → F)
    (fallback : List F → Except E Nat)
    (w sumRound mulRound subErr : F)
    (picked : TrajectorySpec.pick (TrajectorySpec.weights ks initial.live)
      (decodeTick (NativeCpuSeed.sourceTick seed)) j.val)
    (previewRadius : ∀ i, (preview i).radius ≤ w) (roundNonneg : 0 ≤ subErr)
    (sumLocal : let a := List.ofFn fun i => (preview i).stored
      |total a-a.sum| ≤ sumRound)
    (mulLocal : let a := List.ofFn fun i => (preview i).stored
      let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
      |mul draw (total a)-draw*total a| ≤ mulRound)
    (checkedSub : ∀ i ≤ j.val, let a := List.ofFn fun i => (preview i).stored
      let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
      TrajectoryChoiceRefinement.checkedUpdates .cuda sub subErr (mul draw (total a)) (a.take i))
    (leftGap : let ideal := TrajectorySpec.weights ks initial.live
      let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
      (ideal.take j.val).sum +
        (CpuTrajectory.thresholdRadius ks.length w sumRound mulRound+((j.val : F)+1)*(w+subErr)) ≤
        draw*ideal.sum)
    (rightGap : let ideal := TrajectorySpec.weights ks initial.live
      let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
      draw*ideal.sum +
        (CpuTrajectory.thresholdRadius ks.length w sumRound mulRound+((j.val : F)+1)*(w+subErr)) <
        (ideal.take (j.val+1)).sum)
    (supportGap : w < mass (act ks[j] initial.live))
    (previewAccepted : ∀ i, finite (preview i).stored = true ∧ 0 ≤ (preview i).stored)
    (totalAccepted : let a := List.ofFn fun i => (preview i).stored
      finite (total a) = true ∧ 0 < total a)
    (mulCast : F → F → F)
    (p q floor sqrtErr recipErr : F) (rootAt recipAt : F → F)
    (normIdeal : p^2 = mass (act ks[j] initial.live)) (pNonneg : 0 ≤ p) (qNonneg : 0 ≤ q)
    (posFloor : 0 < floor)
    (ample : floor^2+w ≤ mass (act ks[j] initial.live))
    (actualNorm : q^2 = (preview j).stored)
    (sqrtLocal : |rootAt (q^2)-q| ≤ sqrtErr) (sqrtRoom : sqrtErr ≤ floor/2)
    (recipLocal : |recipAt (rootAt (q^2))-1/rootAt (q^2)| ≤ recipErr)
    (actionErr mag mulErr : F)
    (action : ∀ i, TrajectoryNormalizationBound.close actionErr ((preview j).decodeLanes decode i)
      (act ks[j] initial.live i))
    (fits : ∀ i, |(act ks[j] initial.live i).1| ≤ mag ∧ |(act ks[j] initial.live i).2| ≤ mag)
    (roundedStore : ∀ i, let (re,im) := (preview j).decodeLanes decode i
      let s := recipAt (rootAt (q^2))
      |mulCast re s-re*s| ≤ mulErr ∧ |mulCast im s-im*s| ≤ mulErr)
    (select : core.ops.function.FnOnce P (Slice F) (core.result.Result Usize E)) (branchState : P)
    (perform : core.ops.function.FnMut (OwnedKrausCallback.Frame (State (2^qubits) F))
      BranchVisit (core.result.Result F E))
    -- These are the open specialized closure equations, not a hypothesis
    -- about the selected output or an independently supplied callback model.
    (chosen : let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
      ∀ ws : Slice F, select.call_once branchState ws =
        .ok (coreResult (usizePick invalid (branch finite total mul sub invalid fallback draw ws.val))))
    (visits :
      let rowAt := fun (live : State (2^qubits) F) (i : Fin ks.length) =>
        liveRow (KrausAdmissionLayout.place targets targetIn) (2^targets.val.length)
          zero encode rowAdd rowProduct (coefficients i) live
      let apply := ownApply fun live s => reapplyAt ks initial.live preview rowAt decode invalid (rawScratch s) live
      let norm := ownNormalize (normGuard finite invalid rootAt recipAt mulCast)
      ∀ s (i : Usize),
        perform.call_mut s (.Weight i) = .ok (OwnedKrausCallback.visit apply norm false s i.val) ∧
        perform.call_mut s (.Collapse i) = .ok (OwnedKrausCallback.visit apply norm true s i.val)) :
    let a := List.ofFn fun i => (preview i).stored
    let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
    let rowAt := fun (live : State (2^qubits) F) (i : Fin ks.length) =>
      liveRow (KrausAdmissionLayout.place targets targetIn) (2^targets.val.length)
        zero encode rowAdd rowProduct (coefficients i) live
    let apply := ownApply fun live s => reapplyAt ks initial.live preview rowAt decode invalid (rawScratch s) live
    let norm := ownNormalize (normGuard finite invalid rootAt recipAt mulCast)
    let weigh := OwnedKrausCallback.visit apply norm false
    let commit := OwnedKrausCallback.visit apply norm true
    select_and_collapse select perform weights branchState initial ⦃ native =>
      ∃ (ready : OwnedKrausCallback.Frame (State (2^qubits) F)) (next : State (2^qubits) F),
        previewPrefix weigh weights.val initial (List.range' 0 weights.val.length) = (.Ok (),a,ready) ∧
        ready.live = initial.live ∧
        native.1 = .Ok () ∧ native.2.1.val = a ∧ native.2.2.live = native.2.2.scratch ∧
        seededChannel finite total mul sub invalid fallback weigh commit weights.val initial seed =
          (.Ok (), (native.2.2, NativeCpuSeed.sourceAdvance seed)) ∧
        Step (.inr ks) (draw::rest,initial.live) (rest,next) ∧
        ∀ i, TrajectoryNormalizationBound.close
          (mulErr+((recipErr+2*sqrtErr/floor^2)+1/floor)*actionErr+
            mag*((recipErr+2*sqrtErr/floor^2)+w/(2*floor^3)))
          (native.2.2.live i) (next i) ⦄ := by
  have targetCount : targets.val.length ≤ qubits := by
    simpa using Fintype.card_le_of_injective (NoiseMachineReindex.orderedTargets targets targetIn)
      (NoiseMachineReindex.unique_orderedTargets targets targetIn targetUnique)
  have cover := KrausAdmissionLayout.admitted_visit_permutation targets targetIn wordRoom.le
    (targetCount.trans wordRoom.le) targetUnique
  let a := List.ofFn fun i => (preview i).stored
  let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
  let comparison : CheckedComparison .cuda sub a (TrajectorySpec.weights ks initial.live) draw
      (mul draw (total a)) j.val :=
    comparison_of_ordered_previews ks initial.live (2^targets.val.length) (KrausAdmissionLayout.targetIndices targets)
      (KrausAdmissionLayout.place targets targetIn) cover preview draw j total mul sub w sumRound
      mulRound subErr picked previewRadius roundNonneg sumLocal mulLocal checkedSub leftGap rightGap supportGap
  let rowAt := fun (live : State (2^qubits) F) (i : Fin ks.length) =>
    liveRow (KrausAdmissionLayout.place targets targetIn) (2^targets.val.length)
      zero encode rowAdd rowProduct (coefficients i) live
  let apply := ownApply fun live s => reapplyAt ks initial.live preview rowAt decode invalid (rawScratch s) live
  let norm := ownNormalize (normGuard (n := 2^qubits) finite invalid rootAt recipAt mulCast)
  let pick := fun ws => coreResult (usizePick invalid (branch finite total mul sub invalid fallback draw ws))
  obtain ⟨ready,out,next,prepared,live,modeled,seeded,step,bound⟩ :=
    conditional_selected_event ks initial j preview rowAt rowMatches cover decode invalid rawScratch weights.val
      sized width seed rest finite total mul sub fallback comparison previewAccepted totalAccepted mulCast
      p q floor sqrtErr recipErr rootAt recipAt normIdeal pNonneg qNonneg posFloor ample actualNorm sqrtLocal
      sqrtRoom recipLocal actionErr mag mulErr action fits roundedStore
  apply WP.spec_mono (OwnedKrausCallback.source_protocol select perform pick branchState apply norm chosen
    (fun s i => (visits s i).1) (fun s i => (visits s i).2) weights initial)
  intro native h
  have same := h.trans modeled
  have frame : native.2.2 = ⟨out,out⟩ := congrArg (fun x => x.2.2) same
  refine ⟨ready,next,prepared,live,congrArg Prod.fst same,congrArg (fun x => x.2.1) same,?_,?_,step,?_⟩
  · rw [frame]
  · rw [frame]
    exact seeded
  · rw [frame]
    exact bound

omit [IsStrictOrderedRing F] in
example {S E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S)
    (weights : List F) (initial : S) (seed : CpuTrajectorySeeded.Word)
    (front pending : List Nat) (i : Nat) (e : E) (prior : List F) (ready after : S)
    (split : List.range' 0 weights.length = front ++ i::pending)
    (prev : previewPrefix weigh weights initial front = (.Ok (),prior,ready))
    (bad : weigh ready i = (.Err e,after)) :
    seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
      (.Err e,(after,seed)) := by
  exact seeded_first_preview_error finite total mul sub invalid fallback weigh
    commit weights initial seed front pending i e prior ready after split prev bad

omit [IsStrictOrderedRing F] in
example {S E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S) (weights : List F) (initial ready : S)
    (seed : CpuTrajectorySeeded.Word) (a : List F)
    (prep : previewPrefix weigh weights initial (List.range' 0 weights.length) = (.Ok (),a,ready))
    (rejected : a.any (fun w => !finite w || !decide (0 ≤ w)) = true ∨
      (!finite (total a) || !decide (0 < total a)) = true) :
    seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
      (.Err invalid,(ready,seed)) := by
  exact seeded_failed_guard finite total mul sub invalid fallback weigh
    commit weights initial ready seed a prep rejected

omit [IsStrictOrderedRing F] in
example {S E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S) (weights : List F)
    (initial ready after : S) (seed : CpuTrajectorySeeded.Word) (a : List F) (e : E)
    (prep : previewPrefix weigh weights initial (List.range' 0 weights.length) = (.Ok (),a,ready))
    (previewAccepted : ∀ x ∈ a, finite x = true ∧ 0 ≤ x)
    (totalAccepted : finite (total a) = true ∧ 0 < total a)
    (failed :
      let threshold := mul (decodeTick (NativeCpuSeed.sourceTick seed)) (total a)
      let picked := coreResult (usizePick invalid (firstOr .cuda sub threshold fallback a))
      (picked = .Err e ∧ after = ready) ∨
        ∃ j, picked = .Ok j ∧ (commit ready j.val).1 = .Err e ∧ (commit ready j.val).2 = after) :
    seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
      (.Err e,(after,NativeCpuSeed.sourceAdvance seed)) := by
  exact seeded_first_post_draw_error finite total mul sub invalid fallback
    weigh commit weights initial ready after seed a e prep previewAccepted totalAccepted failed
