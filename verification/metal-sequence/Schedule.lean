import Std
import ActualMetalSchedule

namespace MetalSchedule
open NativeMetal

inductive Stage where
  | inPlace | fused | unitary
  deriving DecidableEq

structure Banks (H : Type) where
  active : H
  fused : H
  unitary : H
  deriving DecidableEq

def Banks.run (b : Banks H) (s : Stage) (swap : Bool) : Banks H :=
  if swap then
    match s with
    | .inPlace => b
    | .fused => ⟨b.fused, b.active, b.unitary⟩
    | .unitary => ⟨b.unitary, b.fused, b.active⟩
  else b

def Banks.distinct (b : Banks H) : Prop :=
  b.active ≠ b.fused ∧ b.active ≠ b.unitary ∧ b.fused ≠ b.unitary

theorem Banks.run_distinct (b : Banks H) (s : Stage) (swap : Bool)
    (h : b.distinct) : (b.run s swap).distinct := by
  cases s <;> cases swap <;> simp_all [Banks.run, Banks.distinct, ne_comm]

def realSwap : Stage → Bool
  | .inPlace => false
  | .fused => nativeFusedReal
  | .unitary => nativeUnitaryReal

def imagSwap : Stage → Bool
  | .inPlace => false
  | .fused => nativeFusedImag
  | .unitary => nativeUnitaryImag

-- These are separate source-derived choices. Do not assume at the
-- definition that both plane updates move together.
def advance (p : Banks H × Banks H) (s : Stage) : Banks H × Banks H :=
  (p.1.run s (realSwap s), p.2.run s (imagSwap s))

def paired (p : Banks H × Banks H) := p.1 = p.2 ∧ p.1.distinct

theorem source_moves_in_pairs (p : Banks H × Banks H) (s : Stage)
    (h : paired p) : paired (advance p s) := by
  refine ⟨?_, p.1.run_distinct s _ h.2⟩
  have same : realSwap s = imagSwap s := by cases s <;> decide
  simp [advance, h.1, same]

theorem live_owner (b : Banks H) (s : Stage) :
    ((advance (b, b) s).1.active, (advance (b, b) s).2.active) =
      match s with
      | .inPlace => (b.active, b.active)
      | .fused => (b.fused, b.fused)
      | .unitary => (b.unitary, b.unitary) := by
  cases s <;> rfl

theorem every_prefix (initial : Banks H × Banks H) (stages : List Stage)
    (valid : paired initial) : paired (stages.foldl advance initial) := by
  induction stages generalizing initial with
  | nil => exact valid
  | cons first rest ih => exact ih _ (source_moves_in_pairs _ _ valid)

-- Standard slice chunks preserve their ordered concatenation; a successful
-- local launch denotes the fold of the source matrices in that chunk.
def staged (apply : V → A → V) (v : V) (chunks : List (List A)) : V :=
  chunks.foldl (fun st items => items.foldl apply st) v

theorem checked_chunk_composition (apply : V → A → V) (v : V) (chunks : List (List A)) :
    staged apply v chunks = chunks.flatten.foldl apply v := by
  induction chunks generalizing v with
  | nil => rfl
  | cons chunk rest ih =>
    simpa [staged, List.foldl_append] using ih (chunk.foldl apply v)

-- The coordinator treats successful enqueue/observation as a transition
-- and rejects at the first marked error, with no return of a partial value.
def tryStages (r : V) : List (V → Except E V) → Except E V
  | [] => .ok r
  | next :: tail => (next r).bind fun out => tryStages out tail

theorem terminal_error (r s : V) (before after : List (V → Except E V))
    (failure : E) (f : V → Except E V)
    (prefixOk : tryStages r before = .ok s) (fails : f s = .error failure) :
    tryStages r (before ++ f :: after) = .error failure := by
  induction before generalizing r with
  | nil =>
    have result : r = s := by simpa [tryStages] using prefixOk
    simp [tryStages, result, fails, Except.bind]
  | cons step rest ih =>
    cases h : step r with
    | ok out =>
      simp only [tryStages, h, Except.bind] at prefixOk
      simpa [tryStages, h, Except.bind] using ih out prefixOk
    | error e => simp [tryStages, h, Except.bind] at prefixOk

#print axioms source_moves_in_pairs
#print axioms live_owner
#print axioms every_prefix
#print axioms checked_chunk_composition
#print axioms terminal_error
end MetalSchedule
