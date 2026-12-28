-- Conditional post-cast L2 guard for QURI state reuse.
-- The component list is interleaved re/im; no branch relies on a presumed cause
-- for the correction. Rounded operations with NaN/overflow are rejected first.
namespace Reusable
abbrev Component := Rat × Rat

def exactChange (p : Component) : Rat := (p.1-p.2)*(p.1-p.2)

-- Only require outward rounding contracts on actually performed finite steps.
structure Upper where
  gap : Component → Rat
  square : Rat → Rat
  accumulate : Rat → Rat → Rat
  encloses : ∀ p, -(gap p) ≤ p.1-p.2 ∧ p.1-p.2 ≤ gap p
  square_up : ∀ d, d*d ≤ square d
  sum_up : ∀ a b, a+b ≤ accumulate a b

def step (u : Upper) (total : Rat) (p : Component) :=
  u.accumulate total (u.square (u.gap p))

theorem upper (u : Upper) (ps : List Component) (s : Rat) :
    s + (ps.map exactChange).sum ≤ ps.foldl (step u) s := by
  induction ps generalizing s with
  | nil => simp [Rat.add_zero]
  | cons p ps ih =>
    have he := u.encloses p
    have h1 : 0 ≤ u.gap p - (p.1 - p.2) := by grind
    have h2 : 0 ≤ u.gap p + (p.1 - p.2) := by grind
    have hsq := Rat.mul_nonneg h1 h2
    have hnext := u.square_up (u.gap p)
    have hsum := u.sum_up s (u.square (u.gap p))
    have h := ih (step u s p)
    simp only [List.map_cons, List.sum_cons, List.foldl_cons, exactChange]
    unfold step at *
    grind

theorem bound (u : Upper) (ps : List Component) (limit δ : Rat)
    (roundedDown : limit ≤ δ*δ) (check : ps.foldl (step u) 0 ≤ limit) :
    (ps.map exactChange).sum ≤ δ*δ := by
  have h := upper u ps 0
  grind

#print axioms bound

variable {n : Nat}
abbrev State (n : Nat) := Fin (2*n) → Rat

def coords (x y : State n) := List.ofFn (fun i => (x i, y i))

-- ok is the unchanged re-entry predicate. The repair function may fail;
-- no assumption that a proposed scale is exact or the input is unitary.
def checked (ok : State n → Bool) (repair : State n → Option (State n))
    (u : Upper) (limit : Rat) (x : State n) : Option (State n) :=
  if ok x then some x
  else match repair x with
       | none => none
       | some y =>
         if (coords x y).foldl (step u) 0 ≤ limit && ok y then some y else none

theorem accepted_fixed (ok : State n → Bool) (repair : State n → Option (State n))
    (u : Upper) (limit δ : Rat) (x y : State n)
    (nonneg : 0 ≤ δ) (roundedDown : limit ≤ δ*δ)
    (success : checked ok repair u limit x = some y) :
    ok y = true ∧ checked ok repair u limit y = some y ∧
      (ok x = true → x = y) ∧ (((coords x y).map exactChange).sum ≤ δ*δ) := by
  by_cases h : ok x
  · simp [checked, h] at success
    subst y
    have zero : ∀ ps : List (Fin (2*n)),
        (ps.map (fun i => exactChange (x i, x i))).sum = 0 := by
      intro ps
      induction ps <;> simp_all [exactChange] <;> grind
    have hz := zero (List.ofFn id)
    have hs : (List.ofFn (@id (Fin (2*n)))).map (fun i => exactChange (x i,x i)) =
        ((coords x x).map exactChange) := by simp [coords, Function.comp_def]
    rw [hs] at hz
    have hp := Rat.mul_nonneg nonneg nonneg
    simp [h, checked, hz, hp]
  · cases hr : repair x with
    | none => simp [checked, h, hr] at success
    | some z =>
      have hgood : (coords x z).foldl (step u) 0 ≤ limit ∧ ok z = true ∧ z = y := by
        simpa [checked, h, hr, and_assoc] using success
      obtain ⟨hc,ho,rfl⟩ := hgood
      exact ⟨ho, by simp [checked, ho], by simp [h], bound u _ _ _ roundedDown hc⟩
#print axioms accepted_fixed
end Reusable
