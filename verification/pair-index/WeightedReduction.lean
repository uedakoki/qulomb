namespace WeightedReduction
open ScalarAngle
abbrev C := Rat × Rat

def reference (scores : List C) (weights : List C) : C :=
  let pairs := weights.zip scores
  ((pairs.map (fun (w, z) => w.1*z.1 - w.2*z.2)).sum,
   (pairs.map (fun (w, z) => w.1*z.2 + w.2*z.1)).sum)

def coordinateSum (operation : C → C → C) (rows : List (C × C)) (acc : C) : C :=
  rows.foldl (fun a (w, z) =>
    let value := operation w z
    (a.1 + value.1, a.2 + value.2)) acc

private theorem fold_lemma (rows : List (C × C)) (init : C) :
    coordinateSum phaseMul rows init =
      (init.1 + (rows.map (fun (w, z) => w.1*z.1 - w.2*z.2)).sum,
       init.2 + (rows.map (fun (w, z) => w.1*z.2 + w.2*z.1)).sum) := by
  induction rows generalizing init with
  | nil => simp [coordinateSum, Rat.add_zero]
  | cons wz rows ih =>
    simp only [coordinateSum, List.foldl_cons]
    rw [← coordinateSum, ih]
    rcases wz with ⟨w,z⟩
    simp only [phaseMul, List.map_cons, List.sum_cons]
    congr 1 <;> grind

def run (operation : C → C → C) (scores weights : List C) : Option C :=
  if scores.length = weights.length then
    some (coordinateSum operation (weights.zip scores) (0,0))
  else none

theorem source_matches (scores weights : List C) (lengths : scores.length = weights.length) :
    run sourceOperation scores weights = some (reference scores weights) := by
  simp [run, lengths, reference, sourceOperation, fold_lemma, Rat.zero_add]

theorem unequal (operation : C → C → C) (scores weights : List C)
    (n : scores.length ≠ weights.length) :
    run operation scores weights = none := by simp [run, n]

-- Error bookkeeping for a reduction of rounded terms. Each list element
-- supplies the error of a term and of the corresponding addition.
structure Row where
  rounded : Rat
  ideal : Rat
  termError : Rat
  addError : Rat
  termBound : close rounded ideal termError

def errorBudget (rows : List Row) : Rat :=
  (rows.map fun row => row.termError + row.addError).sum

theorem fold_error (add : Rat → Rat → Rat) (rows : List Row) (actual exact e : Rat)
    (initial : close actual exact e)
    (round : ∀ row ∈ rows, ∀ acc, close (add acc row.rounded) (acc+row.rounded) row.addError) :
    close (rows.foldl (fun acc row => add acc row.rounded) actual)
      (rows.foldl (fun acc row => acc + row.ideal) exact) (e + errorBudget rows) := by
  induction rows generalizing actual exact e with
  | nil => simpa [errorBudget, Rat.add_zero] using initial
  | cons row rows ih =>
    have hr := round row List.mem_cons_self actual
    have first : close (add actual row.rounded) (exact + row.ideal)
        (e + (row.termError + row.addError)) := by
      have h := row.termBound
      unfold close at *
      grind
    simp only [List.foldl_cons]
    have rest := ih _ _ _ first (fun r h => round r (List.mem_cons_of_mem _ h))
    unfold errorBudget at *
    simp only [List.map_cons, List.sum_cons]
    rw [← Rat.add_assoc]
    exact rest

#print axioms source_matches
#print axioms fold_error
end WeightedReduction
