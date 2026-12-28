import Std

-- The producer and both consumers import this same state and traversal.
namespace DistributionImage
abbrev State (n : Nat) := Fin (2^n) × Bool → Rat
variable {n : Nat}

def input (v : Fin (2^n) → Rat × Rat) : State n :=
  fun i => if i.2 then (v i.1).2 else (v i.1).1

def decode {A : Type} (n : Nat) (pair : A × A → Option (Rat × Rat))
    (p : List A × List A) (i : Fin (2^n)) :=
  (((p.1.zip p.2).map pair)[i.val]?.join).getD (0,0)

def execute {G E : Type} (step : State n → G → Except E (State n)) (gs : List G)
    (v : Fin (2^n) → Rat × Rat) := gs.foldlM step (input v)

def banks (x : State n) :=
  (List.ofFn fun i => x (i,false), List.ofFn fun i => x (i,true))

theorem indexed (x : State n) (i : Fin (2^n)) :
    (banks x).1[i.val]? = some (x (i,false)) ∧
    (banks x).2[i.val]? = some (x (i,true)) := by
  simp [banks,i.isLt]

-- A grid observation is only available when *each* represented magnitude
-- has the exact code used by the terminal theorem.
def code (a : Rat) := (a.num.natAbs * 2^26) / a.den
def grid (x : State n) (i : Fin (2^n)) (b : Bool) := code (x (i,b))

def ExactGrid (x : State n) : Prop :=
  ∀ i, (x i).den ∣ (x i).num.natAbs * 2^26

theorem grid_value (x : State n) (exact : ExactGrid x) (i : Fin (2^n)) (b : Bool) :
    grid x i b * (x (i,b)).den = (x (i,b)).num.natAbs * 2^26 :=
  Nat.div_mul_cancel (exact (i,b))
#print axioms indexed
#print axioms grid_value
end DistributionImage
