import CpuKrausWeight
import CpuTrajectory

/-! Conditional CPU Kraus row writes, ordered preview weights and selected normalization.
    The actual admitted operator/read/cast primitives remain explicit seams. -/

namespace CpuKrausOrderedCommit
open Accumulation

abbrev Cell (V : Type) := V × V
abbrev Frame (V : Type) := Nat → Cell V

def coordinates (len dim : Nat) (targets : List Nat) : List (Nat × Nat) :=
  (List.range len).flatMap fun base =>
    if targets.any (fun target => base.testBit target) then []
    else (List.range dim).map fun row => (base,row)

def values {V : Type} (coordinates : List (Nat × Nat)) (place : Nat → Nat → Nat)
    (eval : Nat → Nat → CpuKrausOrderedCommit.Cell V) : List (Nat × Cell V) :=
  coordinates.map fun (base,row) => (place base row,eval base row)

theorem coordinates_agree (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    {V : Type} (eval : Nat → Nat → CpuKrausOrderedCommit.Cell V) :
    (values (coordinates len dim targets) place eval).map Prod.fst =
      NativeCpuKrausWeight.addresses len dim targets place := by
  unfold values coordinates NativeCpuKrausWeight.addresses
  rw [List.map_map,List.map_flatMap]
  congr 1
  funext base
  split <;> simp [Function.comp_def]

def write {V : Type} (frame : Frame V) (entry : Nat × Cell V) : Frame V :=
  fun i => if i = entry.1 then entry.2 else frame i

def writes {V : Type} (rows : List (Nat × Cell V)) (initial : Frame V) : Frame V :=
  rows.foldl write initial

private theorem skips {V : Type} (rows : List (Nat × Cell V)) (initial : Frame V) (i : Nat)
    (absent : i ∉ rows.map Prod.fst) :
    writes rows initial i = initial i := by
  induction rows generalizing initial with
  | nil => rfl
  | cons item rest ih =>
    simp only [List.map_cons,List.mem_cons,not_or] at absent
    change writes rest (write initial item) i = initial i
    rw [ih _ absent.2]
    simp [write,absent.1]

theorem writes_visited {V : Type} (rows : List (Nat × Cell V)) (initial : Frame V)
    (once : (rows.map Prod.fst).Nodup) (item : Nat × Cell V) (hit : item ∈ rows) :
    writes rows initial item.1 = item.2 := by
  induction rows generalizing initial with
  | nil => cases hit
  | cons x xs ih =>
    have facts := List.nodup_cons.mp once
    change writes xs (write initial x) item.1 = item.2
    rcases List.mem_cons.mp hit with same | more
    · subst item
      rw [skips xs (write initial x) _ facts.1]
      simp [write]
    · exact ih (write initial x) facts.2 more

def sample {V : Type} (leaf : Cell V → Int) (budget : Nat → Contribution)
    (entry : Nat × Cell V) : Contribution :=
  { budget entry.1 with stored := leaf entry.2 }

-- The accumulator reads the just-computed lane before replacing the next.
-- This is one source-ordered loop, not a second flat re-read of the vector.
def staged {V : Type} (round : Int → Int) (leaf : Cell V → Int)
    (budget : Nat → Contribution) (rows : List (Nat × Cell V)) (initial : Frame V) :
    Frame V × Int :=
  let out := rows.foldl (fun previous entry =>
    (write previous.1 entry,sourceStep round previous.2 (sample leaf budget entry))) (initial,⟨0,0⟩)
  (out.1,sourceFinish round out.2)

private theorem staged_projections {V : Type} (round : Int → Int) (leaf : Cell V → Int)
    (budget : Nat → Contribution) (rows : List (Nat × Cell V)) (initial : Frame V) (s : Sum) :
    rows.foldl (fun previous entry =>
      (write previous.1 entry, sourceStep round previous.2 (sample leaf budget entry))) (initial,s) =
      (writes rows initial, (rows.map (sample leaf budget)).foldl (sourceStep round) s) := by
  induction rows generalizing initial s with
  | nil => rfl
  | cons item rest ih =>
    simp only [List.foldl_cons,List.map_cons]
    exact ih (write initial item) (sourceStep round s (sample leaf budget item))

-- Every valid lane is written once with its own newly computed row; the
-- norm is exactly the ordered fold of those SAME represented lanes.
theorem staged_same_lanes_weight {V : Type} (round : Int → Int) (leaf : Cell V → Int)
    (budget : Nat → Contribution) (len dim : Nat) (targets : List Nat)
    (place : Nat → Nat → Nat) (eval : Nat → Nat → CpuKrausOrderedCommit.Cell V) (initial : Frame V)
    (covered : (NativeCpuKrausWeight.addresses len dim targets place).Perm (List.range len)) :
    let rows := values (coordinates len dim targets) place eval
    let run := staged round leaf budget rows initial
    (∀ item ∈ rows, run.1 item.1 = item.2) ∧
      run.2 = NativeCpuKrausWeight.reduce round
        (NativeCpuKrausWeight.terms len dim targets place
          (NativeCpuKrausWeight.fromLeaf (fun i => leaf (run.1 i)) budget)) := by
  let rows := values (coordinates len dim targets) place eval
  let run := staged round leaf budget rows initial
  have indices : rows.map Prod.fst = NativeCpuKrausWeight.addresses len dim targets place :=
    coordinates_agree len dim targets place eval
  have once : (rows.map Prod.fst).Nodup := by rw [indices]; exact covered.nodup_iff.mpr List.nodup_range
  have output : run = (writes rows initial,
      NativeCpuKrausWeight.reduce round (rows.map (sample leaf budget))) := by
    show staged round leaf budget rows initial = _
    unfold staged
    rw [staged_projections]
    rfl
  have matched (item : Nat × Cell V) (hit : item ∈ rows) : run.1 item.1 = item.2 := by
    rw [output]
    exact writes_visited rows initial once item hit
  refine ⟨matched,?_⟩
  change run.2 = _
  have same : rows.map (sample leaf budget) = NativeCpuKrausWeight.terms len dim targets place
      (NativeCpuKrausWeight.fromLeaf (fun i => leaf (run.1 i)) budget) := by
    rw [NativeCpuKrausWeight.terms, ← indices, List.map_map]
    apply List.map_congr_left
    intro item hit
    change sample leaf budget item = { budget item.1 with stored := leaf (run.1 item.1) }
    rw [matched item hit]
    rfl
  calc
    run.2 = NativeCpuKrausWeight.reduce round (rows.map (sample leaf budget)) := congrArg Prod.snd output
    _ = _ := congrArg (NativeCpuKrausWeight.reduce round) same

-- Reapplying the same selected operator to the same input is independent of
-- what subsequent previews left in scratch. This uses the actual write
-- domain and row's immutable input/coeff, not equality of callback results.
theorem previous_scratch_irrelevant {V : Type} (round : Int → Int) (leaf : Cell V → Int)
    (budget : Nat → Contribution) (len dim : Nat) (targets : List Nat)
    (place : Nat → Nat → Nat) (eval : Nat → Nat → CpuKrausOrderedCommit.Cell V) (before later : Frame V)
    (covered : (NativeCpuKrausWeight.addresses len dim targets place).Perm (List.range len)) :
    let rows := values (coordinates len dim targets) place eval
    let a := staged round leaf budget rows before
    let b := staged round leaf budget rows later
    (∀ i < len, a.1 i = b.1 i) ∧ a.2 = b.2 := by
  let rows := values (coordinates len dim targets) place eval
  have align : rows.map Prod.fst = NativeCpuKrausWeight.addresses len dim targets place :=
    coordinates_agree len dim targets place eval
  have earlier := (staged_same_lanes_weight round leaf budget len dim targets place eval before covered).1
  have afterward := (staged_same_lanes_weight round leaf budget len dim targets place eval later covered).1
  refine ⟨?_,?_⟩
  · intro i hi
    have occurs : i ∈ rows.map Prod.fst := by
      rw [align,covered.mem_iff]
      exact List.mem_range.mpr hi
    obtain ⟨item, member, rfl⟩ := List.mem_map.mp occurs
    exact (earlier item member).trans (afterward item member).symm
  · change (staged round leaf budget rows before).2 = (staged round leaf budget rows later).2
    unfold staged
    rw [staged_projections,staged_projections]

end CpuKrausOrderedCommit

namespace CpuKrausSelect

open Accumulation MeasurementRoundoff
open CpuKrausOrderedCommit TrajectorySpec TrajectoryBranchLive TrajectoryChoiceRefinement
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

-- Connect the norm emitted by the interleaved row-write loop to the same
-- lanes' ordered accumulator. Do not require every branch to be positive.
theorem ordered_preview_bound {V : Type}
    (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (eval : Nat → Nat → CpuKrausOrderedCommit.Cell V) (before : Frame V)
    (leaf : CpuKrausOrderedCommit.Cell V → Int) (budget : Nat → Contribution) (round : Int → Int)
    (cover : (NativeCpuKrausWeight.addresses len dim targets place).Perm (List.range len))
    (ideal : Nat → F) (unit leafErr : F) (last : Int) (posUnit : 0 < unit)
    (localLeaf : ∀ i < len, |unit * ((budget i).exact : F)-ideal i| ≤ leafErr)
    (localTrace :
      let rows := CpuKrausOrderedCommit.values (coordinates len dim targets) place eval
      let native := staged round leaf budget rows before
      let reads := NativeCpuKrausWeight.fromLeaf (fun i => leaf (native.1 i)) budget
      let ordered := NativeCpuKrausWeight.terms len dim targets place reads
      traceBound round ordered ⟨0,0⟩ ∧
        (let s := ordered.foldl (sourceStep round) ⟨0,0⟩
         within (sourceFinish round s) (s.main+s.correction) last)) :
    let rows := CpuKrausOrderedCommit.values (coordinates len dim targets) place eval
    let native := staged round leaf budget rows before
    let reads := NativeCpuKrausWeight.fromLeaf (fun i => leaf (native.1 i)) budget
    let ordered := NativeCpuKrausWeight.terms len dim targets place reads
    |unit * (native.2 : F)-((List.range len).map ideal).sum| ≤
      unit * ((errorTotal ordered+last : Int) : F)+(len : F)*leafErr := by
  let rows := CpuKrausOrderedCommit.values (coordinates len dim targets) place eval
  let native := staged round leaf budget rows before
  let reads := NativeCpuKrausWeight.fromLeaf (fun i => leaf (native.1 i)) budget
  have h := (staged_same_lanes_weight round leaf budget len dim targets place eval before cover).2
  change |unit*(native.2 : F)-((List.range len).map ideal).sum| ≤ _
  rw [h]
  exact CpuKrausWeightLink.ordered_fold_bound len dim targets place reads ideal unit leafErr round cover
    posUnit localLeaf localTrace.1 last localTrace.2

-- The finite callback carries bounded primitive errors only. The ideal
-- vector is K_j v; no exact representation of its irrational lanes is required.
omit [LinearOrder F] [IsStrictOrderedRing F] in
theorem mass_visit {n : Nat} (v : State n F) :
    ((List.range n).map fun i => if h : i < n then born v ⟨i,h⟩ else 0).sum = mass v := by
  rw [mass]
  congr 1
  apply List.ext_getElem (by simp)
  intro i hi _
  have hit : i < n := by simpa using hi
  simp [List.getElem_ofFn,List.getElem_range,hit]

def rejectsBranch (finite : F → Bool) (total : List F → F) (stored : List F) : Bool :=
  stored.any (fun w => !finite w || !decide (0 ≤ w)) ||
    (!finite (total stored) || !decide (0 < total stored))

omit [IsStrictOrderedRing F] in
theorem acceptsBranch (finite : F → Bool) (total : List F → F) (stored : List F)
    (weights : ∀ w ∈ stored, finite w = true ∧ 0 ≤ w)
    (mass : finite (total stored) = true ∧ 0 < total stored) :
    rejectsBranch finite total stored = false := by
  have pass : stored.any (fun w => !finite w || !decide (0 ≤ w)) = false :=
    List.any_eq_false.mpr fun w hw => by simp [weights w hw]
  simp [rejectsBranch,pass,mass]

-- CPU select_branch guards the weights and total, computes `draw*total`,
-- then calls the existing strict residual scanner. First-hit success
-- cannot enter the supplied fallback. Finiteness/decoded arithmetic remain explicit.
def branch {E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (draw : F) (stored : List F) : Except E Nat :=
  if rejectsBranch finite total stored then .error invalid
  else firstOr .cuda sub (mul draw (total stored)) fallback stored

-- The mass margins refer only to the independent ideal interval and
-- machine error radii; equality of the selected outcome is not a premise.
def checked_from_previews {n : Nat} (ks : List (Matrix n F)) (v : State n F)
    (stored : Fin ks.length → F) (draw : F) (j : Fin ks.length)
    (total : List F → F) (mul sub : F → F → F) (w sumRound mulRound subErr : F)
    (picked : pick (weights ks v) draw j.val)
    (previews : ∀ i, |stored i-mass (act ks[i] v)| ≤ w)
    (weightNonneg : 0 ≤ w) (roundNonneg : 0 ≤ subErr)
    (sumLocal : |total (List.ofFn stored)-(List.ofFn stored).sum| ≤ sumRound)
    (mulLocal : |mul draw (total (List.ofFn stored))-draw*total (List.ofFn stored)| ≤ mulRound)
    (checks : ∀ i ≤ j.val, let a := List.ofFn stored
      checkedUpdates .cuda sub subErr (mul draw (total a)) (a.take i))
    (left : let ideal := weights ks v
      (ideal.take j.val).sum + (CpuTrajectory.thresholdRadius ks.length w sumRound mulRound+((j.val : F)+1)*(w+subErr))
        ≤ draw*ideal.sum)
    (right : let ideal := weights ks v
      draw*ideal.sum + (CpuTrajectory.thresholdRadius ks.length w sumRound mulRound+((j.val : F)+1)*(w+subErr))
        < (ideal.take (j.val+1)).sum)
    (supported : w < mass (act ks[j] v)) :
    CheckedComparison .cuda sub (List.ofFn stored) (weights ks v) draw
      (mul draw (total (List.ofFn stored))) j.val := by
  let a := List.ofFn stored
  let p := weights ks v
  let start := mul draw (total a)
  have lenP : p.length = ks.length := by simp [p,weights]
  have relation : List.Forall₂ (fun x y => |x-y| ≤ w) a p := by
    apply List.forall₂_iff_get.mpr
    refine ⟨by simp [a,lenP],?_⟩
    intro i hi hp
    let k : Fin ks.length := ⟨i, by simpa [lenP] using hp⟩
    simpa [a,p,weights,k,List.get_eq_getElem,List.getElem_ofFn] using previews k
  have sumNear : |total a-p.sum| ≤ sumRound+(ks.length : F)*w := by
    rw [show total a-p.sum = (total a-a.sum)+(a.sum-p.sum) by ring]
    have h := CpuTrajectory.sum_near relation
    simp [a] at h
    exact (abs_add_le ..).trans (add_le_add sumLocal h)
  have drawLe : |draw| ≤ 1 := by simpa [abs_of_nonneg picked.1] using picked.2.1.le
  have threshold : |start-draw*p.sum| ≤ CpuTrajectory.thresholdRadius ks.length w sumRound mulRound := by
    rw [show start-draw*p.sum = (start-draw*total a)+draw*(total a-p.sum) by ring]
    have scaled : |draw*(total a-p.sum)| ≤ sumRound+(ks.length : F)*w := by
      rw [abs_mul, ← one_mul (sumRound+(ks.length : F)*w)]
      exact mul_le_mul drawLe sumNear (abs_nonneg _) zero_le_one
    exact (abs_add_le ..).trans (add_le_add mulLocal scaled)
  exact {
    aligned := relation.length_eq
    nonnegative := weights_nonnegative ks v
    picked := picked
    weightError := w
    roundError := subErr
    drawError := CpuTrajectory.thresholdRadius ks.length w sumRound mulRound
    thresholdBound := threshold
    nonnegativeWeight := weightNonneg
    nonnegativeRound := roundNonneg
    paired := fun i _ => List.forall₂_take i relation
    localChecks := by simpa [exactCursor] using checks
    weightBound := fun i _ hx hp => (List.forall₂_iff_get.mp relation).2 i hx hp
    localHit := by intro _ _ _ impossible; cases impossible
    leftGap := left
    rightGap := right
    massGap := fun _ => by simpa [p,weights] using supported }

-- The guard and actual generated residual-first hit both use the same weights.
theorem branch_hits {E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (draw : F) (stored ideal : List F) (j : Nat)
    (checked : CheckedComparison .cuda sub stored ideal draw (mul draw (total stored)) j)
    (previewAccepted : ∀ w ∈ stored, finite w = true ∧ 0 ≤ w)
    (totalAccepted : finite (total stored) = true ∧ 0 < total stored) :
    branch finite total mul sub invalid fallback draw stored = .ok j := by
  simp [branch,acceptsBranch finite total stored previewAccepted totalAccepted,firstOr,
    source_picks_from_local checked]

-- A per-operator certificate retains the local row writes and their own
-- ordered numerical trace, not a claim about which operator will win.
structure Preview (V : Type) (v : State n F) (dim : Nat) (targets : List Nat)
    (place : Nat → Nat → Nat) where
  eval : Nat → Nat → CpuKrausOrderedCommit.Cell V
  before : Frame V
  leaf : CpuKrausOrderedCommit.Cell V → Int
  budget : Nat → Contribution
  round : Int → Int
  unit : F
  leafErr : F
  last : Int
  posUnit : 0 < unit
  localLeaf : ∀ i < n, |unit * ((budget i).exact : F) -
    (if h : i < n then born v ⟨i,h⟩ else 0)| ≤ leafErr
  localTrace :
    let rows := CpuKrausOrderedCommit.values (coordinates n dim targets) place eval
    let native := staged round leaf budget rows before
    let reads := NativeCpuKrausWeight.fromLeaf (fun i => leaf (native.1 i)) budget
    let terms := NativeCpuKrausWeight.terms n dim targets place reads
    traceBound round terms ⟨0,0⟩ ∧
      (let s := terms.foldl (sourceStep round) ⟨0,0⟩
       within (sourceFinish round s) (s.main+s.correction) last)

def Preview.stage {V : Type} {n dim : Nat} {v : State n F}
    {targets : List Nat} {place : Nat → Nat → Nat} (p : Preview V v dim targets place) : Frame V × Int :=
  staged p.round p.leaf p.budget
    (CpuKrausOrderedCommit.values (coordinates n dim targets) place p.eval) p.before

def Preview.stored {V : Type} {n dim : Nat} {v : State n F}
    {targets : List Nat} {place : Nat → Nat → Nat} (p : Preview V v dim targets place) : F :=
  p.unit * (p.stage.2 : F)

def Preview.radius {V : Type} {n dim : Nat} {v : State n F}
    {targets : List Nat} {place : Nat → Nat → Nat} (p : Preview V v dim targets place) : F :=
  let reads := NativeCpuKrausWeight.fromLeaf (fun i => p.leaf (p.stage.1 i)) p.budget
  let terms := NativeCpuKrausWeight.terms n dim targets place reads
  p.unit * ((errorTotal terms+p.last : Int) : F)+(n : F)*p.leafErr

theorem Preview.bound {V : Type} {n dim : Nat} {v : State n F}
    {targets : List Nat} {place : Nat → Nat → Nat} (p : Preview V v dim targets place)
    (cover : (NativeCpuKrausWeight.addresses n dim targets place).Perm (List.range n)) :
    |p.stored-mass v| ≤ p.radius := by
  rw [← mass_visit v]
  exact ordered_preview_bound n dim targets place p.eval p.before p.leaf p.budget p.round cover
    _ p.unit p.leafErr p.last p.posUnit p.localLeaf p.localTrace

-- The independently evaluated local branch enclosures, not premises about
-- agreement of a preselected index, drive the selector. A zero preview is
-- allowed if its decoded value is nonnegative; only j needs positive margin.
def comparison_of_ordered_previews {V : Type} {n : Nat} (ks : List (Matrix n F))
    (v : State n F) (dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (cover : (NativeCpuKrausWeight.addresses n dim targets place).Perm (List.range n))
    (preview : ∀ i : Fin ks.length, Preview V (act ks[i] v) dim targets place)
    (draw : F) (j : Fin ks.length) (total : List F → F) (mul sub : F → F → F)
    (w sumRound mulRound subErr : F)
    (picked : pick (weights ks v) draw j.val)
    (radius : ∀ i, (preview i).radius ≤ w) (roundNonneg : 0 ≤ subErr)
    (sumLocal : let a := List.ofFn fun i => (preview i).stored
      |total a-a.sum| ≤ sumRound)
    (mulLocal : let a := List.ofFn fun i => (preview i).stored
      |mul draw (total a)-draw*total a| ≤ mulRound)
    (checks : ∀ i ≤ j.val, let a := List.ofFn fun i => (preview i).stored
      checkedUpdates .cuda sub subErr (mul draw (total a)) (a.take i))
    (left : let ideal := weights ks v
      (ideal.take j.val).sum + (CpuTrajectory.thresholdRadius ks.length w sumRound mulRound+((j.val : F)+1)*(w+subErr))
        ≤ draw*ideal.sum)
    (right : let ideal := weights ks v
      draw*ideal.sum + (CpuTrajectory.thresholdRadius ks.length w sumRound mulRound+((j.val : F)+1)*(w+subErr))
        < (ideal.take (j.val+1)).sum)
    (supported : w < mass (act ks[j] v)) :
    let a := List.ofFn fun i => (preview i).stored
    CheckedComparison .cuda sub a (weights ks v) draw (mul draw (total a)) j.val := by
  have bound (i : Fin ks.length) := ((preview i).bound cover).trans (radius i)
  exact checked_from_previews ks v (fun i => (preview i).stored) draw j total mul sub w sumRound
    mulRound subErr picked bound ((abs_nonneg _).trans (bound j)) roundNonneg
    sumLocal mulLocal checks left right supported

-- Re-evaluate the same selected row function into the current, possibly
-- stale scratch. The integer domain here is the already finite decoding.
def reapplyPreview {V E : Type} {n dim : Nat} {ideal : State n F}
    {targets : List Nat} {place : Nat → Nat → Nat}
    (p : Preview V ideal dim targets place) (eval : Nat → Nat → CpuKrausOrderedCommit.Cell V)
    (scratch : Frame V) (decode : V → F) (bad : E) :
    Except E (State n F × F) := do
  let merged := staged p.round p.leaf p.budget
    (CpuKrausOrderedCommit.values (coordinates n dim targets) place eval) scratch
  let norm ← NativeCpuKrausWeight.preview bad (some merged.2)
  return (fun i => (decode (merged.1 i.val).1,decode (merged.1 i.val).2), p.unit*(norm : F))

theorem reapply_same_preview {V E : Type} {n dim : Nat} {ideal : State n F}
    {targets : List Nat} {place : Nat → Nat → Nat}
    (p : Preview V ideal dim targets place) (scratch : Frame V) (decode : V → F) (bad : E)
    (cover : (NativeCpuKrausWeight.addresses n dim targets place).Perm (List.range n))
    (nonnegative : 0 ≤ p.stored) :
    reapplyPreview p p.eval scratch decode bad =
      .ok ((fun i : Fin n => (decode (p.stage.1 i.val).1,decode (p.stage.1 i.val).2)),p.stored) := by
  let again := staged p.round p.leaf p.budget
    (CpuKrausOrderedCommit.values (coordinates n dim targets) place p.eval) scratch
  have same := previous_scratch_irrelevant p.round p.leaf p.budget n dim targets place p.eval
    p.before scratch cover
  have normSame : p.stage.2 = again.2 := same.2
  have normNonneg : 0 ≤ (p.stage.2 : F) :=
    nonneg_of_mul_nonneg_right nonnegative p.posUnit
  have signed : 0 ≤ p.stage.2 := by exact_mod_cast normNonneg
  have lanes : (fun i : Fin n => (decode (again.1 i.val).1,decode (again.1 i.val).2)) =
      fun i : Fin n => (decode (p.stage.1 i.val).1,decode (p.stage.1 i.val).2) := by
    funext i
    have cell : p.stage.1 i.val = again.1 i.val := same.1 i.val i.isLt
    rw [cell]
  unfold reapplyPreview
  change (do
    let norm ← NativeCpuKrausWeight.preview bad (some again.2)
    pure ((fun i : Fin n => (decode (again.1 i.val).1, decode (again.1 i.val).2)),p.unit*(norm : F))) = _
  simp [NativeCpuKrausWeight.preview, not_lt_of_ge signed, Bind.bind, Except.bind, Pure.pure,
    Except.pure, lanes, ← normSame, Preview.stored]

-- Decoded runtime seam, not a proof of allocation, machine transcendental
-- instructions, or the real mutable closure binding. The freshly recomputed
-- scratch/weight will need the actual row evaluator and no-alias proof.
def Preview.decodeLanes {n dim : Nat} {V : Type} {ideal : State n F}
    {targets : List Nat} {place : Nat → Nat → Nat}
    (p : Preview V ideal dim targets place) (decode : V → F) : State n F :=
  fun i => (decode (p.stage.1 i.val).1,decode (p.stage.1 i.val).2)

theorem selected_event {V E : Type} {n dim : Nat}
    {targets : List Nat} {place : Nat → Nat → Nat}
    (ks : List (Matrix n F)) (v : State n F) (j : Fin ks.length)
    (preview : ∀ i : Fin ks.length, Preview V (act ks[i] v) dim targets place)
    (cover : (NativeCpuKrausWeight.addresses n dim targets place).Perm (List.range n))
    (late : Frame V) (decode : V → F)
    (draw : F) (rest : List F)
    (finite : F → Bool) (total : List F → F) (mul sub : F → F → F)
    (invalid : E) (fallback : List F → Except E Nat)
    (comparison : let a := List.ofFn fun i => (preview i).stored
      CheckedComparison .cuda sub a (weights ks v) draw (mul draw (total a)) j.val)
    (previewAccepted : ∀ i, finite (preview i).stored = true ∧ 0 ≤ (preview i).stored)
    (totalAccepted : let a := List.ofFn fun i => (preview i).stored
      finite (total a) = true ∧ 0 < total a)
    (mulCast : F → F → F)
    (p q floor sqrtErr recipErr : F) (rootAt recipAt : F → F)
    (normIdeal : p^2 = mass (act ks[j] v)) (pNonneg : 0 ≤ p) (qNonneg : 0 ≤ q)
    (posFloor : 0 < floor)
    (ample : floor^2+comparison.weightError ≤ mass (act ks[j] v))
    (actualNorm : q^2 = (preview j).stored)
    (sqrtLocal : |rootAt (q^2)-q| ≤ sqrtErr) (sqrtRoom : sqrtErr ≤ floor/2)
    (recipLocal : |recipAt (rootAt (q^2))-1/rootAt (q^2)| ≤ recipErr)
    (actionErr mag mulErr : F)
    (action : ∀ i, TrajectoryNormalizationBound.close actionErr ((preview j).decodeLanes decode i)
      (act ks[j] v i))
    (fits : ∀ i, |(act ks[j] v i).1| ≤ mag ∧ |(act ks[j] v i).2| ≤ mag)
    (roundedStore : ∀ i, let (re,im) := (preview j).decodeLanes decode i
      let s := recipAt (rootAt (q^2))
      |mulCast re s-re*s| ≤ mulErr ∧ |mulCast im s-im*s| ≤ mulErr) :
    let a := List.ofFn fun i => (preview i).stored
    let reapply := fun i => if h : i < ks.length then
      reapplyPreview (preview ⟨i,h⟩) (preview ⟨i,h⟩).eval late decode invalid
      else .error invalid
    let output : State n F := fun i =>
      NativeCpuTrajectory.lanes mulCast (recipAt (rootAt (q^2))) ((preview j).decodeLanes decode i)
    NativeCpuTrajectory.collapse reapply
      (fun cells norm =>
        if !finite norm || !decide (0 < norm) then .error invalid
        else .ok (fun i => NativeCpuTrajectory.lanes mulCast (recipAt (rootAt norm)) (cells i)))
      (branch finite total mul sub invalid fallback draw a) = .ok output ∧
      ∃ next, Step (.inr ks) (draw::rest,v) (rest,next) ∧
        ∀ i, TrajectoryNormalizationBound.close
          (mulErr+((recipErr+2*sqrtErr/floor^2)+1/floor)*actionErr+
            mag*((recipErr+2*sqrtErr/floor^2)+comparison.weightError/(2*floor^3)))
          (output i) (next i) := by
  let a := List.ofFn fun i => (preview i).stored
  let scratch := (preview j).decodeLanes decode
  let reapply := fun i => if h : i < ks.length then
      reapplyPreview (preview ⟨i,h⟩) (preview ⟨i,h⟩).eval late decode invalid
    else .error invalid
  have inIdeal : j.val < (weights ks v).length := by simp [weights]
  have inStored : j.val < a.length := by simp [a]
  have applied : reapply j.val = .ok (scratch,q^2) := by
    have proof := reapply_same_preview (preview j) late decode invalid cover (previewAccepted j).2
    simp only [reapply,j.isLt,dite_true]
    rw [actualNorm]
    exact proof
  have massBound : |q^2-mass (act ks[j] v)| ≤ comparison.weightError := by
    rw [actualNorm]
    simpa [a,weights] using comparison.weightBound j.val le_rfl inStored inIdeal
  have finiteQ : finite (q^2) = true := by
    rw [actualNorm]
    exact (previewAccepted j).1
  have accepted : ∀ w ∈ a, finite w = true ∧ 0 ≤ w := by
    intro w hw
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hw
    exact previewAccepted i
  obtain ⟨pFloor,qFloor,positive⟩ := CpuKrausPilot.roots_from_mass_margin normIdeal rfl
    pNonneg qNonneg posFloor massBound ample
  obtain ⟨_,scaleBound⟩ :=
    CpuKrausPilot.host_error_from_two_rounds posFloor qFloor sqrtLocal sqrtRoom recipLocal
  have found := branch_hits finite total mul sub invalid fallback draw a (weights ks v) j.val
    comparison accepted totalAccepted
  have flipped : |p^2-q^2| ≤ comparison.weightError := by
    rw [normIdeal,abs_sub_comm]; exact massBound
  let s := recipAt (rootAt (q^2))
  let read := addressed scratch
  obtain ⟨next,step,lanes⟩ := TrajectoryRefinement.selected_source_state ks v j draw rest
    comparison.picked mulCast read normIdeal.symm posFloor pFloor qFloor flipped scaleBound
    (fun i => by simpa [read] using action i) fits (fun i => by simpa [read,s] using roundedStore i)
  refine ⟨?_,next,step,?_⟩
  · change NativeCpuTrajectory.collapse reapply _ (branch finite total mul sub invalid fallback draw a) = _
    simp [NativeCpuTrajectory.collapse,found,applied,Bind.bind,Except.bind,finiteQ,positive,scratch]
  · intro i
    obtain ⟨stored,store,error⟩ := lanes i
    have value : NativeCpuTrajectory.lanes mulCast s (scratch i) = stored := by
      simpa [NativeCpuTrajectory.lanes,NativeTrajectory.normalize,i.isLt,read] using store
    simpa [← value,s] using error

#print axioms ordered_preview_bound
#print axioms mass_visit
#print axioms checked_from_previews
#print axioms branch_hits
#print axioms Preview.bound
#print axioms comparison_of_ordered_previews
#print axioms reapply_same_preview
#print axioms selected_event

end CpuKrausSelect
