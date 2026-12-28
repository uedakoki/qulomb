import Std
open Lean.Grind

namespace ConditionalPath

-- Use squared norms of the successive *unnormalized* prefixes. Prefixes on a
-- reachable path are positive, but the terminal effect's mass may be zero.
def countPath (parent : Rat) (prefixes : List Rat) (terminal : Rat) : Rat :=
  match prefixes with
  | [] => terminal / parent
  | branch :: rest => (branch / parent) * countPath branch rest terminal

theorem divide_compose (parent branch terminal : Rat) (positive : 0 < branch) :
    (branch / parent) * (terminal / branch) = terminal / parent := by
  simp only [Rat.div_def]
  calc
    _ = (branch * branch⁻¹) * (terminal * parent⁻¹) := by grind
    _ = _ := by rw [Rat.mul_inv_cancel branch (Rat.ne_of_gt positive), Rat.one_mul]

-- Multiplying each conditional branch probability and the final Born effect
-- yields *one* unnormalized path contribution, not a product of absolute
-- branch norms. With a unit initial state the denominator is exactly one.
theorem conditional_telescope (parent : Rat) (prefixes : List Rat) (terminal : Rat)
    (positive : ∀ m ∈ prefixes, 0 < m) :
    countPath parent prefixes terminal = terminal / parent := by
  induction prefixes generalizing parent with
  | nil => rfl
  | cons branch rest ih =>
    have hb := positive branch List.mem_cons_self
    have restPositive : ∀ m ∈ rest, 0 < m :=
      fun m hm => positive m (List.mem_cons_of_mem _ hm)
    rw [countPath, ih branch restPositive, divide_compose parent branch terminal hb]

theorem zero_terminal (parent : Rat) (prefixes : List Rat)
    (positive : ∀ m ∈ prefixes, 0 < m) :
    countPath parent prefixes 0 = 0 := by
  rw [conditional_telescope _ _ _ positive]
  simp [Rat.div_def]

#print axioms conditional_telescope
#print axioms zero_terminal
end ConditionalPath
