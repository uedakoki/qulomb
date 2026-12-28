import Std

namespace NativeHost

-- Marginal.shared_sweep supplies this ordered list for the masked carry loop.
def gather (r : Int → Int) (dst : Nat → Nat) (leaf : Nat → Int) (len key : Nat) :=
  ((List.range len).filter (fun i => dst i == key)).foldl (fun a i => r (a + leaf i)) 0

-- Compare each output with the old scatter even when addition is inexact.
def scatterStep (r : Int → Int) (dst : Nat → Nat) (leaf : Nat → Int)
    (bins : Nat → Int) (i key : Nat) :=
  if dst i = key then r (bins (dst i) + leaf i) else bins key

private theorem ordered (r : Int → Int) (dst : Nat → Nat) (leaf : Nat → Int)
    (indices : List Nat) (bins : Nat → Int) (key : Nat) :
    (indices.foldl (scatterStep r dst leaf) bins) key =
      (indices.filter (fun i => dst i == key)).foldl (fun a i => r (a + leaf i)) (bins key) := by
  induction indices generalizing bins with
  | nil => rfl
  | cons i rest ih =>
    rw [List.foldl_cons, ih]
    by_cases h : dst i = key <;> simp [scatterStep, h]

theorem gather_eq_scatter (r : Int → Int) (dst : Nat → Nat) (leaf : Nat → Int) (len key : Nat) :
    gather r dst leaf len key =
      ((List.range len).foldl (scatterStep r dst leaf) (fun _ => 0)) key :=
  (ordered r dst leaf (List.range len) (fun _ => 0) key).symm

#print axioms gather_eq_scatter

end NativeHost
