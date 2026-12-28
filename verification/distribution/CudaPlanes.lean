import CudaSchedule

namespace DistributionCuda
open CudaSchedule

abbrev Components (n : Nat) (A : Type) := Fin (2^n) → A × A

def swaps : Dispatch G → Bool
  | .inPlace _ => false
  | .outOfPlace _ => true

def next (o : Owner) (d : Dispatch G) := sourcePlaneStep (swaps d) o

-- CUDA reuses the live handles across shots. A collapse is in-place.
-- The state clock counts one reset and one step per issued instruction.
def shotOwner (ds : List (Dispatch G)) : Nat → Owner
  | 0 => (false,false)
  | j+1 => ds.foldl next (shotOwner ds j)

theorem shot_aligned (ds : List (Dispatch G)) (k : Nat) :
    (shotOwner ds k).1 = (shotOwner ds k).2 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have paired := same_bank (shotOwner ds k) (ds.map swaps) ih
    simp only [List.foldl_map] at paired
    exact paired

def shotDispatch : Dispatch G ⊕ M → Dispatch (G ⊕ M)
  | .inl (.inPlace g) => .inPlace (.inl g)
  | .inl (.outOfPlace g) => .outOfPlace (.inl g)
  | .inr measurement => .inPlace (.inr measurement)

end DistributionCuda
