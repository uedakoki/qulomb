import Std
import Lean.Elab.Command
import Lean.Util.CollectAxioms
open Lean.Grind

namespace MixedUnitary

-- Work with the ideal weights, not binary sums or sampling cutpoints. A term
-- acts on the whole state, so a joint operation is one term, not independent
-- choices per qubit.
abbrev Term (State : Type) := Rat × (State → State)

def mass (terms : List (Term S)) : Rat :=
  terms.foldr (fun t acc => t.1 + acc) 0

def complete (terms : List (Term S)) : List (Term S) :=
  if mass terms < 1 then terms ++ [(1 - mass terms, id)] else terms

theorem mass_append (a b : List (Term S)) :
    mass (a ++ b) = mass a + mass b := by
  induction a with
  | nil => simp [mass, Rat.zero_add]
  | cons t rest ih =>
    change t.1 + mass (rest ++ b) = (t.1 + mass rest) + mass b
    rw [ih]; grind

theorem exact_completion (a : List (Term S)) (legal : mass a ≤ 1) :
    mass (complete a) = 1 := by
  unfold complete
  split
  · rw [mass_append]
    change mass a + (1 - mass a + 0) = 1
    grind
  · rename_i h
    grind

theorem residual_nonnegative (a : List (Term S))
    (weights : ∀ t ∈ a, 0 ≤ t.1) : ∀ t ∈ complete a, 0 ≤ t.1 := by
  unfold complete
  split
  · intro t ht
    rcases List.mem_append.mp ht with orig | residual
    · exact weights t orig
    · rcases List.mem_singleton.mp residual with rfl
      grind
  · exact weights

def expect (terms : List (Term S)) (observe : S → Rat) (s : S) : Rat :=
  terms.foldr (fun t acc => t.1 * observe (t.2 s) + acc) 0

def path (earlier later : List (Term S)) : List (Term S) :=
  earlier.flatMap (fun (p, f) => later.map (fun (q, g) => (p*q, g ∘ f)))

theorem expect_append (a b : List (Term S)) (observe : S → Rat) (s : S) :
    expect (a ++ b) observe s = expect a observe s + expect b observe s := by
  induction a with
  | nil => simp [expect, Rat.zero_add]
  | cons t rest ih =>
    change t.1 * observe (t.2 s) + expect (rest ++ b) observe s =
      (t.1 * observe (t.2 s) + expect rest observe s) + expect b observe s
    rw [ih]; grind

-- The earlier term acts first even when operations do not commute. Its
-- single weight multiplies the later term weight, not one weight per wire.
theorem composed_expectation (earlier later : List (Term S)) (observe : S → Rat) (s : S) :
    expect (path earlier later) observe s =
      expect earlier (expect later observe) s := by
  have fixed (t : Term S) :
      expect (later.map (fun (q, g) => (t.1*q, g ∘ t.2))) observe s =
        t.1 * expect later observe (t.2 s) := by
    induction later with
    | nil => simp [expect]
    | cons u rest ih =>
      change t.1*u.1 * observe (u.2 (t.2 s)) +
        expect (rest.map (fun (q,g) => (t.1*q, g ∘ t.2))) observe s =
        t.1 * (u.1 * observe (u.2 (t.2 s)) + expect rest observe (t.2 s))
      rw [ih]
      grind
  induction earlier with
  | nil => rfl
  | cons t rest ih =>
    simp only [path, List.flatMap_cons, expect_append]
    change expect (later.map (fun (q,g) => (t.1*q, g ∘ t.2))) observe s +
      expect (path rest later) observe s = _
    rw [fixed, ih]
    rfl

theorem preserved_observable (terms : List (Term S)) (observe : S → Rat)
    (inv : ∀ t ∈ terms, ∀ s, observe (t.2 s) = observe s) (s : S) :
    expect terms observe s = mass terms * observe s := by
  induction terms with
  | nil => simp [expect,mass]
  | cons t rest ih =>
    have tail : ∀ u ∈ rest, ∀ s, observe (u.2 s) = observe s :=
      fun u hu => inv u (List.mem_cons_of_mem _ hu)
    change t.1 * observe (t.2 s) + expect rest observe s =
      (t.1 + mass rest) * observe s
    rw [inv t (List.mem_cons_self) s, ih tail]
    grind

-- Use trace as the observable when each individual operation is known to
-- preserve trace. This is sufficient, not an admission test for all Kraus.
theorem composed_preservation (earlier later : List (Term S)) (observe : S → Rat)
    (first : mass earlier = 1) (second : mass later = 1)
    (inv1 : ∀ t ∈ earlier, ∀ s, observe (t.2 s) = observe s)
    (inv2 : ∀ t ∈ later, ∀ s, observe (t.2 s) = observe s) (s : S) :
    expect (path earlier later) observe s = observe s := by
  have laterPreserves : expect later observe = observe := by
    funext atState
    rw [preserved_observable later observe inv2, second, Rat.one_mul]
  rw [composed_expectation, laterPreserves, preserved_observable earlier observe inv1, first, Rat.one_mul]

-- The single-axis I/X/Y/Z conjugate sum on a 2-by-2 block. Y can
-- be taken as the real signed permutation times a global phase; the phase
-- cancels in conjugation. The block may be a spectator cross block, and
-- the same componentwise identity applies to real and imaginary parts.
def localPauliSum (rho : Bool → Bool → Rat) (row col : Bool) : Rat :=
  rho row col + rho (!row) (!col) +
    (if row == col then rho (!row) (!col) else -rho (!row) (!col)) +
    (if row == col then rho row col else -rho row col)

theorem local_pauli_twirl (rho : Bool → Bool → Rat) (row col : Bool) :
    localPauliSum rho row col =
      if row == col then 2 * (rho false false + rho true true) else 0 := by
  cases row <;> cases col <;> simp [localPauliSum] <;> grind

-- Total Pauli count n, weight w per nonidentity, and the uniform average.
-- No special literal size is assumed. For k target wires, n = 4^k.
theorem depolarizing_isotropic (n w identityResult average : Rat) :
    (1 - (n-1)*w)*identityResult + w*(n*average-identityResult) =
      (1-n*w)*identityResult + (n*w)*average := by grind

#print axioms exact_completion
#print axioms residual_nonnegative
#print axioms composed_expectation
#print axioms composed_preservation
#print axioms local_pauli_twirl
#print axioms depolarizing_isotropic
end MixedUnitary
