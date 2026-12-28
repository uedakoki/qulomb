import Captured
import U64Geometry

namespace BasisPermutation

-- These equalities make the actual decoded effect trace a premise of the
-- local theorem; the parser neither declares effects trusted nor limits V.
theorem captured_swaps_two_planes {V : Type} (mem regs : Fin 4 → V) :
    (captured.foldl step (mem, regs)).1 = fun s => mem (s + 2) := by
  have schedule : captured = emittedInterleaving := by rfl
  rw [schedule, emitted_local_swap]

theorem covered_thread_once {j count nx ny nz lanes : Nat}
    (hx : 0 < nx) (hy : 0 < ny) (hl : 0 < lanes)
    (active : j < count) (grid : count ≤ nx*ny*nz*lanes) :
    ∃ x < nx, ∃ y < ny, ∃ z < nz, ∃ lane < lanes,
      GpuPairU64.linear nx ny x y z lanes lane = j ∧
      (∀ x' < nx, ∀ y' < ny, ∀ z' < nz, ∀ lane' < lanes,
       GpuPairU64.linear nx ny x' y' z' lanes lane' = j →
       x=x' ∧ y=y' ∧ z=z' ∧ lane=lane') := by
  obtain ⟨x, xh, y, yh, z, zh, lane, lh, eq⟩ :=
    GpuPairU64.gridCovers hx hy hl (Nat.lt_of_lt_of_le active grid)
  refine ⟨x, xh, y, yh, z, zh, lane, lh, eq, ?_⟩
  intro x' xh' y' yh' z' _ lane' lh' eq'
  exact GpuPairU64.gridUnique xh xh' yh yh' lh lh' (eq.trans eq'.symm)

theorem controlled_observation {V : Type} {cs : List Nat} {target : Nat}
    (valid : target ∉ cs) (input : Nat → V) :
    scheduledValue (controlled cs target) (owner cs target) input =
    fun x => input (controlled cs target x) :=
  schedule_observable _ _ _ (fun _ h => controlled_cover valid h)

theorem swap_observation {V : Type} {a b : Nat}
    (distinct : a ≠ b) (input : Nat → V) :
    scheduledValue (swap a b) (swapOwner a b) input =
    fun x => input (swap a b x) :=
  schedule_observable _ _ _ (fun _ h => swap_cover distinct h)

end BasisPermutation
