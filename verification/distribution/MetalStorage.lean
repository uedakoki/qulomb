import MetalRun

namespace DistributionMetalBorrow
open MetalEntry MetalNumeric MetalInterval MetalOrigin

-- IDs name allocations within one client and registration generation.
-- The clock counts launches first, then local steps of the live borrow.
structure Storage where
  client : Nat
  id : Handle ↪ Nat
  cell : Nat → Nat → Nat → Nat → Nat → Rat

def Storage.execution (s : Storage) (g time : Nat) : MetalNumeric.Memory :=
  fun h => s.cell time g s.client (s.id h)

-- Only adjacent device steps on these two live allocations are constrained.
def Quiet (s : Storage) (g start ticks len : Nat) (pair : Handle × Handle) :=
  ∀ j < ticks, ∀ im, ∀ i < len,
    s.execution g (start+j+1) (selectPlane im pair) i =
      s.execution g (start+j) (selectPlane im pair) i

theorem stable (s : Storage) (g start ticks len : Nat) (pair : Handle × Handle)
    (quiet : Quiet s g start ticks len pair) (i : Nat) (hi : i < len) :
    snapshot (s.execution g (start+ticks)) pair i = snapshot (s.execution g start) pair i := by
  induction ticks with
  | zero => rfl
  | succ j ih =>
    refine Eq.trans ?_ (ih (fun k hk => quiet k (by omega)))
    exact Prod.ext (quiet j (by omega) false i hi) (quiet j (by omega) true i hi)

end DistributionMetalBorrow
