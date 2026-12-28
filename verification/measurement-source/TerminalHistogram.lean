import Std

namespace TerminalHistogram

def counts (width : Nat) (history : List Nat) : List Nat :=
  List.ofFn fun i : Fin width => history.count i.val

theorem counts_length (w : Nat) (h : List Nat) : (counts w h).length = w := by
  simp [counts]

theorem one_more (w : Nat) (h : List Nat) (k : Nat) :
    counts w (k :: h) = (counts w h).set k (h.count k + 1) := by
  apply List.ext_getElem
  · simp [counts]
  · intro i left right
    rw [counts_length] at left
    by_cases same : i = k
    · subst i
      simp [counts]
    · simp [counts, Ne.symm same]

theorem any_count_has_room (h : List Nat) (k shots maximum : Nat)
    (unfinished : h.length < shots) (allowed : shots ≤ maximum) :
    h.count k + 1 ≤ maximum := by
  have bound := List.count_le_length (a := k) (l := h)
  omega

theorem emitted_key_in_range (w : Nat) (history : List Nat) (i : Nat)
    (entry : i ∈ (List.range w).filter fun n => history.count n > 0) :
    i < w ∧ 0 < history.count i := by
  simpa using entry

private theorem bump_sum (counts : List Nat) (i : Nat) (valid : i < counts.length) :
    (counts.set i (counts[i] + 1)).sum = counts.sum + 1 := by
  induction counts generalizing i with
  | nil => simp at valid
  | cons x rest ih =>
    cases i with
    | zero => simp; omega
    | succ k =>
      have inside : k < rest.length := by simpa using valid
      simp [List.set, ih k inside]
      omega

theorem preserves_shots (w : Nat) (h : List Nat)
    (valid : ∀ basis ∈ h, basis < w) : (counts w h).sum = h.length := by
  induction h with
  | nil =>
    clear valid
    induction w with
    | zero => simp [counts]
    | succ w ihw =>
      simp only [counts, List.count_nil, List.ofFn_succ, List.sum_cons, Nat.zero_add] at ihw ⊢
      exact ihw
  | cons k tail ih =>
    have key : k < w := valid k (by simp)
    have here : k < (counts w tail).length := by simpa [counts_length] using key
    have before : (counts w tail)[k] = tail.count k := by simp [counts]
    have remaining : ∀ basis ∈ tail, basis < w := fun b hb => valid b (by simp [hb])
    rw [one_more, ← before, bump_sum _ _ here, ih remaining]
    rfl

theorem emits_sorted_unique_support (w : Nat) (h : List Nat) :
    ((List.range w).filter fun n => h.count n > 0).Pairwise (· < ·) :=
  List.pairwise_lt_range.filter _

#print axioms preserves_shots
#print axioms emits_sorted_unique_support

#print axioms one_more
#print axioms any_count_has_room
#print axioms emitted_key_in_range
end TerminalHistogram
