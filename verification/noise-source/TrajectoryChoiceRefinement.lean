import TrajectoryRefinement

/-! Connect an independently selected Kraus branch to the guarded host scan
and positive-root normalization. The finite stored operands are interpreted
in the same ordered field as the ideal quantities, which permits irrational
ideal states. A callback (`update`) represents the actual rounded operation.
No backend-independent RNG or endpoint/fallback policy is assumed. -/
namespace TrajectoryChoiceRefinement

open TrajectorySpec

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

def comparisonScore (b : GpuTrajectoryProtocol.Backend) (threshold before after weight : F) : F :=
  match b with
  | .metal => after-threshold
  | .cuda => weight-before

-- Record the two operands that the checked host compares. The score is a
-- mathematical signed difference of those operands, not an extra machine
-- subtraction. Only the reached prefix through the first hit is relevant.
def visits (backend : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold cursor : F) : List F → List (F × F)
  | [] => []
  | x::xs =>
    let next := update cursor x
    (x,comparisonScore backend threshold cursor next x)::visits backend update threshold next xs

def observed (backend : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold : F) (weights : List F) : List (F × F) :=
  visits backend update threshold (match backend with | .metal => 0 | .cuda => threshold) weights

def firstCrossing (rows : List (F × F)) : Option Nat :=
  rows.findIdx? (fun r => decide (0 < r.1 ∧ 0 < r.2))

omit [LinearOrder F] [IsStrictOrderedRing F] in
private theorem visits_weights (backend : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold cursor : F) (xs : List F) :
    (visits backend update threshold cursor xs).map Prod.fst = xs := by
  induction xs generalizing cursor with
  | nil => rfl
  | cons x xs ih => simp [visits, ih]

omit [LinearOrder F] [IsStrictOrderedRing F] in
theorem observed_weights (backend : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold : F) (xs : List F) : (observed backend update threshold xs).map Prod.fst = xs :=
  visits_weights _ _ _ _ _

def exactUpdate (b : GpuTrajectoryProtocol.Backend) (cursor weight : F) : F :=
  match b with
  | .metal => cursor+weight
  | .cuda => cursor-weight

def exactCursor (b : GpuTrajectoryProtocol.Backend) (threshold before : F) : F :=
  match b with
  | .metal => before
  | .cuda => threshold-before

-- The local residual is checked at the reached inputs, not over an
-- unbounded field or at arbitrary f64 operand combinations.
def checkedUpdates (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (roundError cursor : F) : List F → Prop
  | [] => True
  | p::ps =>
    |update cursor p-exactUpdate b cursor p| ≤ roundError ∧
    checkedUpdates b update roundError (update cursor p) ps

private theorem update_error (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    {a p ai pi cursorError weightError roundError : F}
    (start : |a-ai| ≤ cursorError) (weight : |p-pi| ≤ weightError)
    (localError : |update a p-exactUpdate b a p| ≤ roundError) :
    |update a p-exactUpdate b ai pi| ≤ cursorError+weightError+roundError := by
  have rounded : |update a p-exactUpdate b ai pi| ≤
      |update a p-exactUpdate b a p|+|exactUpdate b a p-exactUpdate b ai pi| := by
    rw [show update a p - exactUpdate b ai pi =
      (update a p-exactUpdate b a p)+(exactUpdate b a p-exactUpdate b ai pi) by ring]
    exact abs_add_le ..
  have delta : |exactUpdate b a p-exactUpdate b ai pi| ≤ cursorError+weightError := by
    cases b
    · change |a+p-(ai+pi)| ≤ _
      rw [show a+p-(ai+pi) = (a-ai)+(p-pi) by ring]
      exact (abs_add_le ..).trans (add_le_add start weight)
    · change |a-p-(ai-pi)| ≤ _
      rw [show a-p-(ai-pi) = (a-ai)-(p-pi) by ring]
      exact (abs_sub ..).trans (add_le_add start weight)
  exact rounded.trans (by linarith)

-- Compose local rounded arithmetic along any reached prefix. The exact
-- fold is mathematical; the actual fold is the recorded launch-side update.
theorem folded_prefix_error (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    {xs ys : List F} {a e weightError roundError cursorError : F}
    (init : |a-e| ≤ cursorError)
    (weightsClose : List.Forall₂ (fun x y => |x-y| ≤ weightError) xs ys)
    (localChecks : checkedUpdates b update roundError a xs) :
    |xs.foldl update a-ys.foldl (exactUpdate b) e| ≤
      cursorError+(xs.length : F)*(weightError+roundError) := by
  induction weightsClose generalizing a e cursorError with
  | nil => simpa using init
  | @cons x y rest exactRest item _ ih =>
    have step := update_error b update init item localChecks.1
    have result := ih step localChecks.2
    simpa only [List.foldl_cons, List.length_cons, Nat.cast_add, Nat.cast_one, add_mul] using
      result.trans_eq (by ring : cursorError+weightError+roundError+((rest.length : F)*(weightError+roundError)) =
        cursorError+((rest.length : F)+1)*(weightError+roundError))

omit [LinearOrder F] [IsStrictOrderedRing F] in
theorem exact_prefix_cursor (b : GpuTrajectoryProtocol.Backend) (threshold before : F) (weights : List F) :
    weights.foldl (exactUpdate b) (exactCursor b threshold before) =
      exactCursor b threshold (before+weights.sum) := by
  induction weights generalizing before with
  | nil => simp
  | cons w ws ih =>
    have step : exactUpdate b (exactCursor b threshold before) w = exactCursor b threshold (before+w) := by
      cases b
      · rfl
      · change threshold-before-w = threshold-(before+w)
        ring
    rw [List.foldl_cons, step, ih, List.sum_cons, add_assoc]

-- An entry in the observed trace is exactly the source comparison after
-- the bounded prefix fold. In CUDA the compared residual is before this
-- branch's subtraction; for Metal the accumulated value is after its add.
omit [LinearOrder F] [IsStrictOrderedRing F] in
theorem visits_score_at (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (threshold cursor : F) (xs : List F) {i : Nat}
    (hi : i < (visits b update threshold cursor xs).length) (hx : i < xs.length) :
    let before := (xs.take i).foldl update cursor
    let p := xs[i]'hx
    ((visits b update threshold cursor xs)[i]'hi).2 =
      comparisonScore b threshold before (update before p) p := by
  induction xs generalizing cursor i with
  | nil => simp at hx
  | cons x xs ih =>
    cases i with
    | zero => simp [visits]
    | succ i =>
      have h : i < (visits b update threshold (update cursor x) xs).length := by
        simpa only [visits, List.length_cons, Nat.succ_lt_succ_iff] using hi
      have h' : i < xs.length := Nat.lt_of_succ_lt_succ hx
      simpa only [visits, List.getElem_cons_succ, List.take_succ_cons, List.foldl_cons] using
        ih (update cursor x) h h'

-- After obtaining the cursor radius from folded_prefix_error, compare
-- the machine score at this branch to one independent exact prefix.
theorem bounded_visit_score (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    {threshold referenceThreshold cursor before x p cursorError weightError roundError drawError : F}
    (cursorBound : |cursor-exactCursor b referenceThreshold before| ≤ cursorError)
    (weightBound : |x-p| ≤ weightError)
    (roundBound : b = .metal → |update cursor x-exactUpdate b cursor x| ≤ roundError)
    (thresholdBound : |threshold-referenceThreshold| ≤ drawError) :
    let actual := comparisonScore b threshold cursor (update cursor x) x
    let error := match b with
      | .metal => cursorError+weightError+roundError+drawError
      | .cuda => cursorError+weightError
    |actual-(before+p-referenceThreshold)| ≤ error := by
  cases b with
  | metal =>
    have r := update_error .metal update cursorBound weightBound (roundBound rfl)
    change |update cursor x-(before+p)| ≤ _ at r
    change |(update cursor x-threshold)-(before+p-referenceThreshold)| ≤ _
    rw [show (update cursor x-threshold)-(before+p-referenceThreshold) =
      (update cursor x-(before+p))-(threshold-referenceThreshold) by ring]
    exact (abs_sub ..).trans (add_le_add r thresholdBound)
  | cuda =>
    change |cursor-(referenceThreshold-before)| ≤ _ at cursorBound
    change |(x-cursor)-(before+p-referenceThreshold)| ≤ _
    rw [show (x-cursor)-(before+p-referenceThreshold) = (x-p)-(cursor-(referenceThreshold-before)) by ring]
    exact (abs_sub ..).trans (by linarith)

-- Derive the comparison radius rather than assuming a completed score
-- matches the reference. Each piece is local to the reached prefix.
-- CUDA need not subtract the selected weight after a successful hit.
theorem score_from_local_prefix (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    {threshold target x p weightError roundError drawError : F} {xs ys : List F}
    (thresholdBound : |threshold-target| ≤ drawError)
    (nonnegativeRound : 0 ≤ roundError)
    (paired : List.Forall₂ (fun a q => |a-q| ≤ weightError) xs ys)
    (localChecks : checkedUpdates b update roundError (exactCursor b threshold 0) xs)
    (weightBound : |x-p| ≤ weightError)
    (localHit : b = .metal →
      let before := xs.foldl update (exactCursor b threshold 0)
      |update before x-exactUpdate b before x| ≤ roundError) :
    let before := xs.foldl update (exactCursor b threshold 0)
    |comparisonScore b threshold before (update before x) x-(ys.sum+p-target)| ≤
      drawError+((xs.length : F)+1)*(weightError+roundError) := by
  let δ := match b with | .metal => 0 | .cuda => drawError
  have start : |exactCursor b threshold 0-exactCursor b target 0| ≤ δ := by
    cases b with
    | metal => simp [δ,exactCursor]
    | cuda => simpa [δ,exactCursor] using thresholdBound
  have prefixError := folded_prefix_error b update start paired localChecks
  rw [exact_prefix_cursor, zero_add] at prefixError
  have observedBound := bounded_visit_score b update prefixError weightBound localHit thresholdBound
  cases b with
  | metal =>
    dsimp [δ] at observedBound
    exact observedBound.trans (by ring_nf; rfl)
  | cuda =>
    dsimp [δ] at observedBound
    apply observedBound.trans
    nlinarith only [nonnegativeRound]

-- Discharge the score premise using the actual trace at an arbitrary
-- reached index and explicit per-update residuals, not a final-score oracle.
theorem observed_score_from_local (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (stored exact : List F) {i : Nat} (hx : i < stored.length) (hw : i < exact.length)
    {threshold target weightError roundError drawError : F}
    (hr : i < (observed b update threshold stored).length)
    (thresholdBound : |threshold-target| ≤ drawError)
    (nonnegativeRound : 0 ≤ roundError)
    (paired : List.Forall₂ (fun a q => |a-q| ≤ weightError) (stored.take i) (exact.take i))
    (localChecks : checkedUpdates b update roundError (exactCursor b threshold 0) (stored.take i))
    (weightBound : |stored[i]'hx-exact[i]'hw| ≤ weightError)
    (localHit : b = .metal →
      let before := (stored.take i).foldl update (exactCursor b threshold 0)
      |update before (stored[i]'hx)-exactUpdate b before (stored[i]'hx)| ≤ roundError) :
    |((observed b update threshold stored)[i]'hr).2-((exact.take (i+1)).sum-target)| ≤
      drawError+((i : F)+1)*(weightError+roundError) := by
  have same : observed b update threshold stored =
      visits b update threshold (exactCursor b threshold 0) stored := by
    cases b <;> simp [observed,exactCursor]
  have hr' : i < (visits b update threshold (exactCursor b threshold 0) stored).length := same ▸ hr
  have there := visits_score_at b update threshold (exactCursor b threshold 0) stored hr' hx
  have obs : ((observed b update threshold stored)[i]'hr).2 =
      comparisonScore b threshold ((stored.take i).foldl update (exactCursor b threshold 0))
        (update ((stored.take i).foldl update (exactCursor b threshold 0)) (stored[i]'hx)) (stored[i]'hx) := by
    rw [show (observed b update threshold stored)[i]'hr =
      (visits b update threshold (exactCursor b threshold 0) stored)[i]'hr' from by simp [same]]
    exact there
  rw [obs,List.take_succ_eq_append_getElem hw,List.sum_append]
  simp only [List.sum_cons,List.sum_nil,add_zero]
  simpa only [List.length_take, Nat.min_eq_left hx.le] using
    score_from_local_prefix b update thresholdBound nonnegativeRound paired localChecks weightBound localHit

-- The uniform radius used by the crossing result follows from local
-- certificates through j. Nothing is required of a hypothetical later update.
theorem scores_through (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (stored exact : List F) {j : Nat} (js : j < stored.length) (je : j < exact.length)
    {threshold target weightError roundError drawError : F}
    (thresholdBound : |threshold-target| ≤ drawError)
    (nonnegativeWeight : 0 ≤ weightError) (nonnegativeRound : 0 ≤ roundError)
    (paired : ∀ i ≤ j,
      List.Forall₂ (fun a q => |a-q| ≤ weightError) (stored.take i) (exact.take i))
    (localChecks : ∀ i ≤ j,
      checkedUpdates b update roundError (exactCursor b threshold 0) (stored.take i))
    (weightBound : ∀ i ≤ j, ∀ hx : i < stored.length, ∀ hw : i < exact.length,
      |stored[i]'hx-exact[i]'hw| ≤ weightError)
    (localHit : ∀ i ≤ j, ∀ hx : i < stored.length, b = .metal →
      let before := (stored.take i).foldl update (exactCursor b threshold 0)
      |update before (stored[i]'hx)-exactUpdate b before (stored[i]'hx)| ≤ roundError) :
    ∀ i ≤ j, ∀ hr : i < (observed b update threshold stored).length,
      |((observed b update threshold stored)[i]'hr).2-((exact.take (i+1)).sum-target)| ≤
        drawError+((j : F)+1)*(weightError+roundError) := by
  intro i hi hr
  have hx := hi.trans_lt js
  have hw := hi.trans_lt je
  have near := observed_score_from_local b update stored exact hx hw hr thresholdBound nonnegativeRound
    (paired i hi) (localChecks i hi) (weightBound i hi hx hw) (localHit i hi hx)
  have cast : (i : F) ≤ (j : F) := by exact_mod_cast hi
  have grows : ((i : F)+1)*(weightError+roundError) ≤ ((j : F)+1)*(weightError+roundError) :=
    mul_le_mul_of_nonneg_right (by linarith) (add_nonneg nonnegativeWeight nonnegativeRound)
  exact near.trans (by linarith)

-- Same branch for any finite reached list, not just a fixed seed or test.
-- Strictness is used only at the admitted crossing. Earlier signs may be
-- exactly zero, which still cannot cross the source's strict comparison.
theorem firstCrossing_refines_pick {weights : List F} {draw : F} {j : Nat} (rows : List (F × F))
    (alignment : rows.length = weights.length)
    (nonnegative : ∀ w ∈ weights, 0 ≤ w)
    (picked : pick weights draw j)
    {radius massRadius : F}
    (leftGap : (weights.take j).sum + radius ≤ draw*weights.sum)
    (rightGap : draw*weights.sum + radius < (weights.take (j+1)).sum)
    (massGap : ∀ hj : j < weights.length, massRadius < weights[j]'hj)
    (scores : ∀ i ≤ j, ∀ hi : i < rows.length,
      |(rows[i]'hi).2 - ((weights.take (i+1)).sum-draw*weights.sum)| ≤ radius)
    (weight : ∀ hj : j < rows.length, ∀ hw : j < weights.length,
      |(rows[j]'hj).1 - weights[j]'hw| ≤ massRadius) :
    firstCrossing rows = some j := by
  have hj := picked.2.2.1
  have hr : j < rows.length := alignment.symm ▸ hj
  unfold firstCrossing
  rw [List.findIdx?_eq_some_iff_getElem]
  refine ⟨hr, ?_, ?_⟩
  · simp only [decide_eq_true_eq]
    have p := (abs_le.mp (weight hr hj)).1
    have s := (abs_le.mp (scores j le_rfl hr)).1
    exact ⟨by linarith [massGap hj], by linarith⟩
  · intro i hi
    simp only [decide_eq_true_eq]
    rintro ⟨_, crossed⟩
    have before := prefix_mono weights nonnegative (show i+1 ≤ j by omega)
    have s := (abs_le.mp (scores i (Nat.le_of_lt hi) (hi.trans hr))).2
    linarith

-- The selected branch follows from checked prefix updates and threshold
-- and branch-mass budgets, without assuming a final score or branch match.
theorem firstCrossing_from_checked (b : GpuTrajectoryProtocol.Backend) (update : F → F → F)
    (stored exact : List F) {draw threshold : F} {j : Nat}
    (aligned : stored.length = exact.length)
    (nonnegative : ∀ w ∈ exact, 0 ≤ w)
    (picked : pick exact draw j)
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
    firstCrossing (observed b update threshold stored) = some j := by
  have je := picked.2.2.1
  have js : j < stored.length := aligned.symm ▸ je
  have rowLen : (observed b update threshold stored).length = exact.length := by
    simpa [aligned] using congrArg List.length (observed_weights b update threshold stored)
  refine firstCrossing_refines_pick _ rowLen nonnegative picked leftGap rightGap massGap
    (scores_through b update stored exact js je thresholdBound nonnegativeWeight nonnegativeRound
      paired localChecks weightBound localHit) ?_
  intro hr hw
  have a := congrArg (fun ws : List F => ws[j]?) (observed_weights b update threshold stored)
  rw [List.getElem?_map, List.getElem?_eq_getElem hr, Option.map_some, List.getElem?_eq_getElem js] at a
  rw [Option.some.inj a]
  exact weightBound j le_rfl js hw

#print axioms folded_prefix_error
#print axioms exact_prefix_cursor
#print axioms bounded_visit_score
#print axioms score_from_local_prefix
#print axioms observed_score_from_local
#print axioms scores_through
#print axioms firstCrossing_refines_pick
#print axioms firstCrossing_from_checked
end TrajectoryChoiceRefinement
