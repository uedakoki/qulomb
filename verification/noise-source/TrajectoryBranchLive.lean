import NativeTrajectorySelector
import TrajectoryChoiceRefinement

/-! The checked Rust hosts compare different operands, but for admitted
finite weights those first positive hits refine the same independent flat
Born interval when the reached comparison margins hold. This projection
is of the hit, before the host fallback; it does not model exceptional
allocation, RNG sampling laws, or the device work that supplied the weights. -/
namespace TrajectoryBranchLive

open TrajectoryChoiceRefinement

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

private theorem metal_source (add : F → F → F) (threshold cumulative : F) (stored : List F) :
    NativeTrajectorySelector.metalFirst add (fun x => decide (0 < x))
      (fun x y => decide (x < y)) threshold cumulative stored =
    firstCrossing (visits .metal add threshold cumulative stored) := by
  induction stored generalizing cumulative with
  | nil => rfl
  | cons x xs ih =>
    by_cases p : 0 < x <;> by_cases h : threshold < add cumulative x <;>
      simp [NativeTrajectorySelector.metalFirst, firstCrossing, visits, comparisonScore,
        List.findIdx?_cons, sub_pos, p, h, ih]

private theorem cuda_source (sub : F → F → F) (threshold residual : F) (stored : List F) :
    NativeTrajectorySelector.cudaFirst sub (fun x => decide (0 < x))
      (fun x y => decide (x < y)) residual stored =
    firstCrossing (visits .cuda sub threshold residual stored) := by
  induction stored generalizing residual with
  | nil => rfl
  | cons x xs ih =>
    by_cases p : 0 < x <;> by_cases h : residual < x <;>
      simp [NativeTrajectorySelector.cudaFirst, firstCrossing, visits, comparisonScore,
        List.findIdx?_cons, sub_pos, p, h, ih]

def liveFirst (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold : F) (stored : List F) : Option Nat :=
  match b with
  | .metal => NativeTrajectorySelector.metalFirst update (fun x => decide (0 < x))
      (fun x y => decide (x < y)) threshold 0 stored
  | .cuda => NativeTrajectorySelector.cudaFirst update (fun x => decide (0 < x))
      (fun x y => decide (x < y)) threshold stored

theorem source_first_eq (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold : F) (stored : List F) :
    liveFirst b update threshold stored = firstCrossing (observed b update threshold stored) := by
  cases b
  · exact metal_source update threshold 0 stored
  · exact cuda_source update threshold threshold stored

-- The same reached-prefix certificate is consumed by selection and by
-- its state-handoff theorem. It contains bounds, never a claimed key.
structure CheckedComparison (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (stored exact : List F) (draw threshold : F) (j : Nat) where
  aligned : stored.length = exact.length
  nonnegative : ∀ w ∈ exact, 0 ≤ w
  picked : TrajectorySpec.pick exact draw j
  weightError : F
  roundError : F
  drawError : F
  thresholdBound : |threshold-draw*exact.sum| ≤ drawError
  nonnegativeWeight : 0 ≤ weightError
  nonnegativeRound : 0 ≤ roundError
  paired : ∀ i ≤ j,
    List.Forall₂ (fun a q => |a-q| ≤ weightError) (stored.take i) (exact.take i)
  localChecks : ∀ i ≤ j,
    checkedUpdates b update roundError (exactCursor b threshold 0) (stored.take i)
  weightBound : ∀ i ≤ j, ∀ hx : i < stored.length, ∀ hw : i < exact.length,
    |stored[i]'hx-exact[i]'hw| ≤ weightError
  localHit : ∀ i ≤ j, ∀ hx : i < stored.length, b = .metal →
    let before := (stored.take i).foldl update (exactCursor b threshold 0)
    |update before (stored[i]'hx)-exactUpdate b before (stored[i]'hx)| ≤ roundError
  leftGap : (exact.take j).sum + (drawError+((j : F)+1)*(weightError+roundError)) ≤ draw*exact.sum
  rightGap : draw*exact.sum + (drawError+((j : F)+1)*(weightError+roundError)) < (exact.take (j+1)).sum
  massGap : ∀ hj : j < exact.length, weightError < exact[j]'hj

theorem source_picks_from_local {b : GpuTrajectoryProtocol.Backend} {update : F → F → F}
    {stored exact : List F} {draw threshold : F} {j : Nat}
    (checked : CheckedComparison b update stored exact draw threshold j) :
    liveFirst b update threshold stored = some j := by
  rw [source_first_eq]
  exact firstCrossing_from_checked b update stored exact checked.aligned checked.nonnegative
    checked.picked checked.thresholdBound checked.nonnegativeWeight checked.nonnegativeRound
    checked.paired checked.localChecks checked.weightBound checked.localHit checked.leftGap
    checked.rightGap checked.massGap

-- A certified first hit does not enter fallback. We make no claim about
-- what the supplied native fallback does outside the certified range.
def firstOr {E : Type} (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold : F) (fallback : List F → Except E Nat) (stored : List F) : Except E Nat :=
  match liveFirst b update threshold stored with
  | some index => .ok index
  | none => fallback stored

-- Extend an independent finite register with irrelevant padded lanes.
def addressed {n : Nat} (v : TrajectorySpec.State n F) (i : Nat) : TrajectorySpec.Cell F :=
  if h : i < n then v ⟨i,h⟩ else (0,0)

omit [LinearOrder F] [IsStrictOrderedRing F] in
@[simp] theorem addressed_fin {n : Nat} (v : TrajectorySpec.State n F) (i : Fin n) :
    addressed v i = v i := by
  simp [addressed,i.isLt]

-- The checked live choice feeds the selected read/get and commit. Callbacks
-- and generated lane writes are still transport premises, not driver proofs.
theorem source_commits_independent_state {E : Type} {n : Nat}
    {b : GpuTrajectoryProtocol.Backend} {update : F → F → F}
    {stored : List F} {draw threshold : F}
    (ks : List (TrajectorySpec.Matrix n F)) (v next : TrajectorySpec.State n F)
    (j : Fin ks.length) (rest : List F)
    (checked : CheckedComparison b update stored (TrajectorySpec.weights ks v) draw threshold j.val)
    (independent : TrajectorySpec.Step (.inr ks) (draw::rest,v) (rest,next))
    (fallback : List F → Except E Nat)
    (prepare : GpuTrajectoryProtocol.State F → Nat → Except E (GpuTrajectoryProtocol.State F))
    (norm : GpuTrajectoryProtocol.State F → Except E F)
    (normalize : GpuTrajectoryProtocol.State F → F → Except E (GpuTrajectoryProtocol.State F))
    (original scratch output : GpuTrajectoryProtocol.State F)
    (mul : F → F → F) (invalid : E)
    (allWeights : GpuTrajectoryProtocol.weights prepare norm original (List.range ks.length) = .ok stored)
    (reapply : prepare original j.val = .ok scratch)
    {pRoot qRoot floor scale massErr hostErr actionErr mag mulErr : F}
    (normalizeIdeal : TrajectorySpec.mass (TrajectorySpec.act ks[j] v) = pRoot^2)
    (scalar : TrajectoryStatePath.usedMass b stored norm scratch j.val invalid = .ok (qRoot^2))
    (writes : normalize scratch (qRoot^2) = .ok output)
    (liveCells : ∀ i < n, NativeTrajectory.normalize n i mul scale scratch = some (i,output i))
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (mass : |pRoot^2-qRoot^2| ≤ massErr) (host : |scale-1/qRoot| ≤ hostErr)
    (action : TrajectoryStatePath.stateClose n actionErr scratch (addressed (TrajectorySpec.act ks[j] v)))
    (fits : ∀ i : Fin n, |(TrajectorySpec.act ks[j] v i).1| ≤ mag ∧
      |(TrajectorySpec.act ks[j] v i).2| ≤ mag)
    (multiply : ∀ i < n, let (x,y) := scratch i
      |mul x scale-x*scale| ≤ mulErr ∧ |mul y scale-y*scale| ≤ mulErr) :
    GpuTrajectoryProtocol.commit original
      (GpuTrajectoryProtocol.step b prepare norm (firstOr b update threshold fallback)
        normalize invalid original ks.length) = (output,.ok ()) ∧
    ∀ i : Fin n, TrajectoryNormalizationBound.close
      (mulErr+(hostErr+1/floor)*actionErr+mag*(hostErr+massErr/(2*floor^3))) (output i) (next i) := by
  have selection : firstOr b update threshold fallback stored = .ok j.val := by
    simp [firstOr,source_picks_from_local checked]
  let ideal := TrajectorySpec.act ks[j] v
  have fitsP : ∀ i < n, |(addressed ideal i).1| ≤ mag ∧ |(addressed ideal i).2| ≤ mag := by
    intro i h
    simpa [addressed,h,ideal] using fits ⟨i,h⟩
  obtain ⟨committed,close⟩ := TrajectoryStatePath.committed_normalized_components b prepare norm
    (firstOr b update threshold fallback) normalize original scratch output (addressed ideal)
    mul invalid n ks.length j.val stored allWeights selection j.isLt reapply scalar writes
    liveCells positive pFloor qFloor mass host action fitsP multiply
  have pos := positive.trans_le pFloor
  have unit : TrajectorySpec.mass ideal*(1/pRoot)^2 = 1 := by
    rw [show TrajectorySpec.mass ideal = pRoot^2 from normalizeIdeal,
      ← mul_pow, mul_one_div, div_self pos.ne', one_pow]
  have model := TrajectorySpec.Step.channel ks draw rest v j (1/pRoot) checked.picked
    (one_div_pos.mpr pos) unit
  have same : TrajectorySpec.scale (1/pRoot) ideal = next :=
    congrArg Prod.snd (TrajectorySpec.step_deterministic model independent)
  refine ⟨committed,fun i => ?_⟩
  rw [← same]
  simpa [TrajectorySpec.scale] using close i i.isLt

#print axioms source_first_eq
#print axioms source_picks_from_local
#print axioms source_commits_independent_state

end TrajectoryBranchLive
