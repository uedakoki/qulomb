namespace Overlap
abbrev Entry := C × C

-- The launch pairs lane i with i + pitch. Each pair contributes to both rows.
theorem components (a b : Entry) :
    gpuLane a b = (realPart a + realPart b, imagPart a + imagPart b) := by
  rfl

theorem row_sum (f : Entry → Rat) (lo hi : Pair) (same : lo.length = hi.length) :
    ((lo.zip hi).map fun x => f x.1 + f x.2).sum = ((lo ++ hi).map f).sum := by
  induction lo generalizing hi with
  | nil => cases hi <;> simp_all
  | cons x xs ih =>
    cases hi with
    | nil => simp at same
    | cons y ys =>
      have rest := ih ys (by simpa using same)
      simp only [List.map_append, List.sum_append] at rest
      simp only [List.zip_cons_cons, List.map_cons, List.sum_cons, rest,
        List.map_append, List.sum_append]
      grind

-- Exact arithmetic only. This assumes a complete sum over each scratch row.
def gpuRows (lo hi : Pair) : C :=
  let lanes := lo.zipWith gpuLane hi
  ((lanes.map Prod.fst).sum, (lanes.map Prod.snd).sum)

theorem contraction (lo hi : Pair) (same : lo.length = hi.length) :
    gpuRows lo hi =
    (((lo ++ hi).map realPart).sum, ((lo ++ hi).map imagPart).sum) := by
  rw [← row_sum realPart lo hi same, ← row_sum imagPart lo hi same]
  unfold gpuRows
  rw [← List.map_uncurry_zip_eq_zipWith]
  simp [List.map_map, Function.comp_def, Function.uncurry, components]

theorem score (lo hi : Pair) (same : lo.length = hi.length) :
    ScalarAngle.normSquared (gpuRows lo hi) = pyValue (lo ++ hi) := by
  rw [contraction lo hi same, single]
  rfl

-- Ordered public accumulation, once per validated pair, including zero weights.
theorem weighted_rows (jobs : List ((Pair × Pair) × C)) (initial : C)
    (sizes : ∀ j ∈ jobs, j.1.1.length = j.1.2.length) :
    jobs.foldl (fun z j =>
      add z (ScalarAngle.scale (ScalarAngle.normSquared (gpuRows j.1.1 j.1.2)) j.2)) initial =
      pySum (jobs.map fun j => (j.1.1 ++ j.1.2, j.2)) initial := by
  induction jobs generalizing initial with
  | nil => rfl
  | cons job rest ih =>
    rw [List.foldl_cons, score _ _ (sizes job (by simp)), ih _ (by
      intro j member
      exact sizes j (List.mem_cons_of_mem _ member))]
    rfl

#print axioms weighted_rows
#print axioms components
#print axioms contraction
#print axioms score
end Overlap

namespace Overlap
open FoldedPauli

private def plus (_ _ : Nat) (a b : Rat) := a + b

private theorem sum_pair (xs : List Nat) (f g : Nat → Rat) :
    (xs.map (fun i => f i + g i)).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => simp [Rat.add_zero]
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; grind

private theorem tree_sum (n : Nat) (v : Nat → Rat) :
    tree plus n v = ((List.range (2^n)).map v).sum := by
  induction n generalizing v with
  | zero => simp [tree, List.range_succ, Rat.add_zero]
  | succ n ih =>
    rw [tree, ih, Nat.pow_succ, Nat.mul_two, List.range_add, List.map_append,
      List.sum_append, List.map_map]
    simp only [Function.comp_def, Nat.add_comm (2^n)]
    exact sum_pair _ v (fun i => v (i + 2^n))

-- The active per-row pitch is half the basis count. The same data store
-- carries both components; no assumptions are made about other addresses.
theorem folded_score (n : Nat) (entries : Nat → Entry) (data : Nat → Rat)
    (written : ∀ i < 2^n,
      (data (slot (2^n) 0 i), data (slot (2^n) 1 i)) =
        gpuLane (entries i) (entries (i + 2^n))) :
    ScalarAngle.normSquared (folded plus (2^n) 0 n data, folded plus (2^n) 1 n data) =
      pyValue ((List.range (2^(n+1))).map entries) := by
  rw [folded_tree _ _ _ _ _ (Nat.le_refl _), folded_tree _ _ _ _ _ (Nat.le_refl _)]
  have row (k : Nat) (part : Entry → Rat)
      (ok : ∀ i < 2^n, data (slot (2^n) k i) = part (entries i) + part (entries (i + 2^n))) :
      tree plus n (data ∘ slot (2^n) k) = tree plus (n+1) (part ∘ entries) := by
    rw [tree]
    exact tree_congr _ _ _ _ ok
  rw [row 0 realPart (fun i h => congrArg Prod.fst ((written i h).trans (components _ _))),
      row 1 imagPart (fun i h => congrArg Prod.snd ((written i h).trans (components _ _))),
      tree_sum, tree_sum, single]
  simp only [reference, List.map_map, ScalarAngle.normSquared]

#print axioms folded_score
end Overlap
