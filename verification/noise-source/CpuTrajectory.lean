import NativeCpuTrajectory
import TrajectoryBranchLive
import Mathlib.Data.List.Forall2

/-! CPU refinement of the existing independent ordered Kraus/Born model.
The source path uses the shared residual branch scan and recalculates the
selected norm; the second terminal scan reads the same committed lanes.
Represented arithmetic, admitted draws and resources are explicit seams. -/
namespace CpuTrajectory

open TrajectorySpec TrajectoryChoiceRefinement
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

omit [IsStrictOrderedRing F] in
private theorem first_source (sub : F → F → F) (t : F) (xs : List F) :
    NativeCpuTrajectory.first sub (fun p => decide (0 < p))
      (fun a b => decide (a < b)) (fun a b => decide (a ≤ b)) t xs =
    TrajectoryBranchLive.liveFirst .cuda sub t xs := by
  induction xs generalizing t with
  | nil => rfl
  | cons p ps ih =>
    simp only [NativeCpuTrajectory.first,TrajectoryBranchLive.liveFirst,
      NativeTrajectorySelector.cudaFirst]
    split
    · rfl
    · exact congrArg (Option.map Nat.succ) (ih (sub t p))

theorem sum_near {xs ys : List F} {δ : F}
    (paired : List.Forall₂ (fun x y => |x-y| ≤ δ) xs ys) :
    |xs.sum-ys.sum| ≤ (xs.length : F)*δ := by
  induction paired with
  | nil => simp
  | @cons x y xs ys h _ ih =>
    rw [List.sum_cons,List.sum_cons,show x+xs.sum-(y+ys.sum) = (x-y)+(xs.sum-ys.sum) by ring]
    exact (abs_add_le ..).trans ((add_le_add h ih).trans_eq (by simp; ring))

def leafRadius (δ mag localError : F) : F := localError+2*(δ*(2*mag+δ))

-- The f32 source widens before squaring, and the f64 source reads the
-- f64 planes directly. Both reductions see the same represented leaf
-- values twice; their local arithmetic error is not a fresh state error.
theorem leaf_weights {n : Nat} (actual ideal : State n F) (read : Fin n → F)
    {δ mag localError : F}
    (state : ∀ i, TrajectoryNormalizationBound.close δ (actual i) (ideal i))
    (fits : ∀ i, |(ideal i).1| ≤ mag ∧ |(ideal i).2| ≤ mag)
    (rounded : ∀ i, |read i-born actual i| ≤ localError) :
    List.Forall₂ (fun a p => |a-p| ≤ leafRadius δ mag localError)
      (List.ofFn read) (List.ofFn (born ideal)) := by
  apply List.forall₂_iff_get.mpr
  constructor
  · simp
  · intro i ha hi
    have index : i < n := by simpa using hi
    let j : Fin n := ⟨i,index⟩
    have eq := TrajectoryStatePath.terminal_leaf (state j) (fits j) (rounded j)
    simpa [List.get_eq_getElem,List.getElem_ofFn,j,leafRadius,born] using eq

def thresholdRadius (n : Nat) (weightErr sumRound mulRound : F) : F :=
  mulRound+(sumRound+(n : F)*weightErr)

-- The stored front cursor is reached with exactly the checked subtractions.
-- A successful terminal result is proved without presupposing the key, and
-- the fallback is only left untouched outside these sufficient margins.
theorem terminal_key {E : Type} {n : Nat}
    (actual ideal : State n F) (read : Fin n → F)
    (δ mag leafError subError sumRound mulRound : F)
    (state : ∀ i, TrajectoryNormalizationBound.close δ (actual i) (ideal i))
    (fits : ∀ i, |(ideal i).1| ≤ mag ∧ |(ideal i).2| ≤ mag)
    (roundLeaf : ∀ i, |read i-born actual i| ≤ leafError)
    (leafErrorNonneg : 0 ≤ leafRadius δ mag leafError) (subErrorNonneg : 0 ≤ subError)
    (draw : F) (j : Fin n) (reference : TrajectorySpec.terminal ideal draw j)
    (finite : F → Bool) (sum : List F → F) (mul sub : F → F → F)
    (invalidLeaf invalidRoot noPositive overflow : E)
    (allValid : ∀ i, finite (read i) = true ∧ 0 ≤ read i)
    (totalValid : finite (sum (List.ofFn read)) = true ∧ 0 < sum (List.ofFn read))
    (sumLocal : |sum (List.ofFn read)-(List.ofFn read).sum| ≤ sumRound)
    (startLocal : |mul draw (sum (List.ofFn read))-draw*sum (List.ofFn read)| ≤ mulRound)
    (width : n ≤ 2^64)
    (checks : ∀ i ≤ j.val,
      checkedUpdates .cuda sub subError (mul draw (sum (List.ofFn read))) ((List.ofFn read).take i))
    (leftMargin : let ws := List.ofFn (born ideal)
      let w := leafRadius δ mag leafError
      (ws.take j.val).sum + (thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) ≤ draw*ws.sum)
    (rightMargin : let ws := List.ofFn (born ideal)
      let w := leafRadius δ mag leafError
      draw*ws.sum + (thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) <
        (ws.take (j.val+1)).sum)
    (positiveMass : leafRadius δ mag leafError < born ideal j) :
    NativeCpuTrajectory.terminal finite (fun p => decide (0 ≤ p)) (fun p => decide (0 < p))
      mul sub (fun a b => decide (a < b)) (fun a b => decide (a ≤ b)) sum
      invalidLeaf invalidRoot noPositive overflow draw (List.ofFn read) = .ok j.val := by
  let a := List.ofFn read
  let b := List.ofFn (born ideal)
  let w := leafRadius δ mag leafError
  let R := thresholdRadius n w sumRound mulRound
  have rel : List.Forall₂ (fun x y => |x-y| ≤ w) a b :=
    leaf_weights actual ideal read state fits roundLeaf
  have totalNear : |sum a-b.sum| ≤ sumRound+(n : F)*w := by
    rw [show sum a-b.sum = (sum a-a.sum)+(a.sum-b.sum) by ring]
    have h := sum_near rel
    simp [a] at h
    exact (abs_add_le ..).trans (add_le_add sumLocal h)
  have drawUnit : |draw| ≤ 1 := by simpa [abs_of_nonneg reference.1] using reference.2.1.le
  have startNear : |mul draw (sum a)-draw*b.sum| ≤ R := by
    rw [show mul draw (sum a)-draw*b.sum =
      (mul draw (sum a)-draw*sum a)+draw*(sum a-b.sum) by ring]
    have scaled : |draw*(sum a-b.sum)| ≤ sumRound+(n : F)*w := by
      rw [abs_mul, ← one_mul (sumRound+(n : F)*w)]
      exact mul_le_mul drawUnit totalNear (abs_nonneg _) zero_le_one
    exact (abs_add_le ..).trans (add_le_add startLocal scaled)
  have nonneg : ∀ x ∈ b, 0 ≤ x := by
    intro x hx
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
    exact born_nonnegative ideal i
  have positional := (List.forall₂_iff_get.mp rel).2
  have pair := TrajectoryBranchLive.CheckedComparison.mk
    (b := .cuda) (update := sub) (stored := a) (exact := b)
    (draw := draw) (threshold := mul draw (sum a)) (j := j.val)
    rel.length_eq nonneg reference w subError R startNear leafErrorNonneg subErrorNonneg
    (fun i _ => List.forall₂_take i rel) (by simpa [a,exactCursor] using checks)
    (fun i _ ha hb => positional i ha hb)
    (by intro _ _ _ impossible; cases impossible) leftMargin rightMargin
    (fun h => by simpa [b,List.getElem_ofFn] using positiveMass)
  have found := TrajectoryBranchLive.source_picks_from_local pair
  have accepted : a.any (fun p => !finite p || !decide (0 ≤ p)) = false := by
    apply List.any_eq_false.mpr
    intro p hp
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hp
    simp [allValid i]
  have room : j.val < 2^64 := j.isLt.trans_le width
  have finTotal : finite (sum a) = true := totalValid.1
  have posTotal : 0 < sum a := totalValid.2
  change NativeCpuTrajectory.terminal finite _ _ mul sub _ _ sum
    invalidLeaf invalidRoot noPositive overflow draw a = _
  simp only [NativeCpuTrajectory.terminal,accepted,Bool.false_eq_true,ite_false,finTotal,Bool.not_true,
    decide_eq_true posTotal,Bool.false_or,first_source,found,NativeCpuTrajectory.resolve,
    Option.orElse,NativeCpuTrajectory.key,ite_eq_left room]

-- CPU re-applies the selected operator and scales the freshly measured
-- scratch lanes. The mixed-precision multiply/cast is supplied as the
-- operation used by those two writes, rather than as an exact normalizer.
theorem commit_selected {E : Type} {n : Nat}
    (ks : List (Matrix n F)) (v next : State n F) (j : Fin ks.length)
    (draw threshold : F) (rest : List F) (weights : List F) (sub : F → F → F)
    (choice : TrajectoryBranchLive.CheckedComparison .cuda sub weights (TrajectorySpec.weights ks v)
      draw threshold j.val)
    (independent : Step (.inr ks) (draw::rest,v) (rest,next))
    (fallback : List F → Except E Nat)
    (reapply : Nat → Except E (State n F × F)) (normalize : State n F → F → Except E (State n F))
    (scratch output : State n F) (mulCast : F → F → F)
    {p q floor s massErr hostErr actionErr mag mulErr : F}
    (applied : reapply j.val = .ok (scratch,q^2))
    (normalized : normalize scratch (q^2) = .ok output)
    (stores : ∀ i, output i = NativeCpuTrajectory.lanes mulCast s (scratch i))
    (normIdeal : mass (act ks[j] v) = p^2)
    (positive : 0 < floor) (pFloor : floor ≤ p) (qFloor : floor ≤ q)
    (massError : |p^2-q^2| ≤ massErr) (scaleError : |s-1/q| ≤ hostErr)
    (action : ∀ i, TrajectoryNormalizationBound.close actionErr (scratch i) (act ks[j] v i))
    (fits : ∀ i, |(act ks[j] v i).1| ≤ mag ∧ |(act ks[j] v i).2| ≤ mag)
    (roundStores : ∀ i, let (re,im) := scratch i
      |mulCast re s-re*s| ≤ mulErr ∧ |mulCast im s-im*s| ≤ mulErr) :
    NativeCpuTrajectory.collapse reapply normalize
      (TrajectoryBranchLive.firstOr .cuda sub threshold fallback weights) = .ok output ∧
    ∀ i, TrajectoryNormalizationBound.close
      (mulErr+(hostErr+1/floor)*actionErr+mag*(hostErr+massErr/(2*floor^3))) (output i) (next i) := by
  have selected := TrajectoryBranchLive.source_picks_from_local choice
  let read := TrajectoryBranchLive.addressed scratch
  obtain ⟨vNext,step,lanes⟩ := TrajectoryRefinement.selected_source_state ks v j draw rest
    choice.picked mulCast read normIdeal positive pFloor qFloor massError scaleError
    (fun i => by simpa [read] using action i) fits (fun i => by simpa [read] using roundStores i)
  have same : vNext = next := congrArg Prod.snd (step_deterministic step independent)
  refine ⟨?_,?_⟩
  · simp [NativeCpuTrajectory.collapse,TrajectoryBranchLive.firstOr,selected,applied,normalized,
      Bind.bind,Except.bind]
  · intro i
    obtain ⟨actual,store,error⟩ := lanes i
    have cell : actual = output i := by
      rw [stores i]
      simp [NativeTrajectory.normalize,NativeCpuTrajectory.lanes,i.isLt,read] at store ⊢
      exact store.symm
    simpa [cell,same] using error

-- The schedule interface consumes the actual reset and selected mutable
-- state, not a prior shot's output. A source-bound successful schedule
-- and its independent Run are separate premises (e.g. each admitted
-- Kraus step via commit_selected); the final accepted key refines a shot.
omit [IsStrictOrderedRing F] in
theorem shot_from_schedule {E : Type} {n : Nat}
    (ops : List (Operation n F)) (initial idealFinal actualInitial actualFinal : State n F)
    (draws : List F) (draw : F) (j : Fin n)
    (run : Run ops (draws,initial) ([draw],idealFinal))
    (picked : TrajectorySpec.terminal idealFinal draw j)
    (reset : Except E (State n F)) (schedule : State n F → Except E (State n F))
    (terminal : State n F → Except E Nat)
    (start : reset = .ok actualInitial) (steps : schedule actualInitial = .ok actualFinal)
    (key : terminal actualFinal = .ok j.val) :
    shotOutcome ops initial (.ok draws) (NativeCpuTrajectory.shot schedule terminal reset) := by
  rw [NativeCpuTrajectory.shot, start]
  simp only [Bind.bind,Except.bind,steps,key]
  exact ⟨j,rfl,idealFinal,draw,run,picked⟩

-- Checked row inserts can have their own resource failure. No arbitrary
-- allocator or count-overflow behavior is manufactured by this model.
def InsertsFit {E : Type} (shotAt : Nat → Except E Nat)
    (insert : TrajectoryTerminal.Rows → Nat → Except E TrajectoryTerminal.Rows) :
    TrajectoryTerminal.Rows → List Nat → Prop
  | _, [] => True
  | rows, id :: tail =>
    match shotAt id with
    | .error _ => True -- no insert or later shot is visited
    | .ok k => insert rows k = .ok (TrajectoryTerminal.addRow k rows) ∧
      InsertsFit shotAt insert (TrajectoryTerminal.addRow k rows) tail

private theorem source_collect {E : Type} (shotAt : Nat → Except E Nat)
    (insert : TrajectoryTerminal.Rows → Nat → Except E TrajectoryTerminal.Rows)
    (rows : TrajectoryTerminal.Rows) (ids : List Nat) (safe : InsertsFit shotAt insert rows ids) :
    NativeCpuTrajectory.collect shotAt insert rows ids = TrajectoryTerminal.collect shotAt rows ids := by
  induction ids generalizing rows with
  | nil => rfl
  | cons id tail ih =>
    cases h : shotAt id with
    | error e => simp [NativeCpuTrajectory.collect,TrajectoryTerminal.collect,h,Bind.bind,Except.bind]
    | ok k =>
      simp only [InsertsFit,h] at safe
      simp only [NativeCpuTrajectory.collect,TrajectoryTerminal.collect,h,Bind.bind,Except.bind,
        safe.1,ih _ safe.2]

-- Any number of reached successful shots counts the same observable keys.
-- The first certified shot failure discards earlier rows. A failing
-- checked insert is accounted for by the separate first_error theorem.
theorem public_batch {E : Type} {n : Nat} (ops : List (Operation n F)) (initial : State n F)
    (input : Nat → Except E (List F)) (actual reference : Nat → Except E Nat) (ids : List Nat)
    (insert : TrajectoryTerminal.Rows → Nat → Except E TrajectoryTerminal.Rows)
    (safe : InsertsFit actual insert [] ids)
    (observed : ∀ i ∈ ids, shotOutcome ops initial (input i) (actual i))
    (spec : ∀ i ∈ ids, shotOutcome ops initial (input i) (reference i)) :
    (NativeCpuTrajectory.collect actual insert [] ids).map TrajectoryRefinement.visible =
      observations (ids.map reference) := by
  rw [source_collect actual insert [] ids safe]
  exact TrajectoryRefinement.public_after_local_refinement ops initial input actual reference ids observed spec

private theorem collect_append {E Rows : Type} (shotAt : Nat → Except E Nat)
    (insert : Rows → Nat → Except E Rows) (rows : Rows) (front tail : List Nat) :
    NativeCpuTrajectory.collect shotAt insert rows (front ++ tail) =
      (NativeCpuTrajectory.collect shotAt insert rows front).bind
        (fun next => NativeCpuTrajectory.collect shotAt insert next tail) := by
  induction front generalizing rows with
  | nil => rfl
  | cons i rest ih =>
    cases h : shotAt i with
    | error e => simp [NativeCpuTrajectory.collect,h,Bind.bind,Except.bind]
    | ok k =>
      cases h' : insert rows k <;>
        simp [NativeCpuTrajectory.collect,h,h',Bind.bind,Except.bind,ih]

-- The first reached typed error can be either a shot stage (including
-- reset or collapse) or the checked count insert. No evaluation of the
-- pending suffix and no partial histogram is required to identify it.
theorem first_error {E Rows : Type} (shotAt : Nat → Except E Nat)
    (insert : Rows → Nat → Except E Rows) (rows restRows : Rows) (front tail : List Nat)
    (i : Nat) (e : E)
    (before : NativeCpuTrajectory.collect shotAt insert rows front = .ok restRows)
    (failure : shotAt i = .error e ∨ ∃ k, shotAt i = .ok k ∧ insert restRows k = .error e) :
    NativeCpuTrajectory.collect shotAt insert rows (front ++ i :: tail) = .error e := by
  rw [collect_append, before]
  rcases failure with h | ⟨k,h,h'⟩ <;>
    simp_all [NativeCpuTrajectory.collect, Bind.bind, Except.bind]

#print axioms shot_from_schedule
#print axioms public_batch
#print axioms first_error
#print axioms commit_selected
#print axioms leaf_weights
#print axioms terminal_key

end CpuTrajectory
