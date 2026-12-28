namespace Reusable

-- The source gate decodes the predecessor of each actually selected literal.
theorem source_threshold_f32 : sourceLimit32 ≤ (Rat.divInt 1 100000)^2 := by
  rw [Rat.pow_succ, Rat.pow_one, Rat.divInt_mul_divInt]
  decide

theorem source_threshold_f64 : sourceLimit64 ≤ (Rat.divInt 1 1000000000000)^2 := by
  rw [Rat.pow_succ, Rat.pow_one, Rat.divInt_mul_divInt]
  decide

theorem source_upper_bits (bits : Nat) (finite : bits < sourceInfinity64) :
    bits < sourceUpperBits bits ∧ sourceUpperBits bits ≤ sourceInfinity64 ∧
    sourceUpperBits bits < 2^64 := by
  have hMin : sourceMinimum64 < sourceInfinity64 := by decide
  have hInf : sourceInfinity64 < 2^64 := by decide
  unfold sourceUpperBits
  omega

-- Binary64 positive finite codes are ordered. RN gives a finite code no
-- farther from x than any finite competitor; parity is irrelevant for a
-- one-sided successor bound. A rounded (negative) zero has magnitude code 0.
def absRat (x : Rat) := if 0 ≤ x then x else -x
def orderedFinite (decode : Nat → Rat) :=
  ∀ a b, a < b → b < sourceInfinity64 → decode a < decode b
def nearestCode (decode : Nat → Rat) (x : Rat) (r : Nat) :=
  r < sourceInfinity64 ∧ ∀ j, j < sourceInfinity64 →
    absRat (x - decode r) ≤ absRat (x - decode j)

-- x is the exact nonnegative rational argument; bits is its unsigned
-- nearest binary64 code. If the successor is finite, a nearest result cannot
-- lie below that successor while x is above it. Ties need no special case.
theorem source_upper_encloses (decode : Nat → Rat) (x : Rat) (bits : Nat)
    (order : orderedFinite decode) (near : nearestCode decode x bits)
    (finite : sourceUpperBits bits < sourceInfinity64) :
    x ≤ decode (sourceUpperBits bits) := by
  have low := order bits _ (source_upper_bits bits near.1).1 finite
  have closer := near.2 _ finite
  by_cases inside : x ≤ decode (sourceUpperBits bits)
  · exact inside
  exfalso
  have h1 : 0 ≤ x - decode bits := by grind
  have h2 : 0 ≤ x - decode (sourceUpperBits bits) := by grind
  simp only [absRat, ite_eq_left h1, ite_eq_left h2] at closer
  grind

def bumped (decode : Nat → Rat) (round : Rat → Nat) (x : Rat) : Option Rat :=
  let r := round x
  let u := sourceUpperBits r
  if u < sourceInfinity64 then some (decode u) else none

theorem bumped_sound (decode : Nat → Rat) (round : Rat → Nat) (x u : Rat)
    (order : orderedFinite decode)
    (nearest : ∀ q, round q < sourceInfinity64 → nearestCode decode q (round q))
    (success : bumped decode round x = some u) : x ≤ u := by
  by_cases h : sourceUpperBits (round x) < sourceInfinity64
  · simp [bumped, h] at success
    have upper := source_upper_encloses decode x (round x) order
      (nearest x (by
        simp only [sourceUpperBits] at h
        omega)) h
    simpa [success] using upper
  · simp [bumped, h] at success

-- The subtraction magnitude, square, then addition are performed on the
-- previous stage's machine result. None models infinity (or invalid input),
-- which cannot pass the final finite cutoff in the live Rust implementation.
def roundedStep (decode : Nat → Rat) (round : Rat → Nat) (s : Rat) (p : Component) :
    Option Rat := do
  let gap ← bumped decode round (absRat (p.1 - p.2))
  let square ← bumped decode round (gap * gap)
  bumped decode round (s + square)

theorem rounded_step_sound (decode : Nat → Rat) (round : Rat → Nat)
    (order : orderedFinite decode)
    (nearest : ∀ q, round q < sourceInfinity64 → nearestCode decode q (round q))
    (s t : Rat) (p : Component) (success : roundedStep decode round s p = some t) :
    s + exactChange p ≤ t := by
  cases h₁ : bumped decode round (absRat (p.1 - p.2)) with
  | none => simp [roundedStep, h₁] at success
  | some gap =>
    cases h₂ : bumped decode round (gap * gap) with
    | none => simp [roundedStep, h₁, h₂] at success
    | some square =>
      have gapBound := bumped_sound decode round _ _ order nearest h₁
      have squareBound := bumped_sound decode round _ _ order nearest h₂
      have sumBound := bumped_sound decode round (s + square) t order nearest
        (by simpa [roundedStep, h₁, h₂] using success)
      have exactBound : exactChange p ≤ gap * gap := by
        have hg1 : 0 ≤ gap - (p.1 - p.2) := by
          unfold absRat at gapBound
          split at gapBound <;> grind
        have hg2 : 0 ≤ gap + (p.1 - p.2) := by
          unfold absRat at gapBound
          split at gapBound <;> grind
        have mul := Rat.mul_nonneg hg1 hg2
        unfold exactChange
        grind
      grind

theorem rounded_fold_sound (decode : Nat → Rat) (round : Rat → Nat)
    (order : orderedFinite decode)
    (nearest : ∀ q, round q < sourceInfinity64 → nearestCode decode q (round q))
    (ps : List Component) (s t : Rat)
    (success : ps.foldlM (roundedStep decode round) s = some t) :
    s + (ps.map exactChange).sum ≤ t := by
  induction ps generalizing s with
  | nil => simp at success; simp [success, Rat.add_zero]
  | cons p ps ih =>
    cases h : roundedStep decode round s p with
    | none => simp [List.foldlM, h] at success
    | some next =>
      have hstep := rounded_step_sound decode round order nearest s next p h
      have rest := ih next (by simpa [List.foldlM, h] using success)
      simp only [List.map_cons, List.sum_cons]
      grind

theorem source_budget_sound (decode : Nat → Rat) (round : Rat → Nat)
    (order : orderedFinite decode)
    (nearest : ∀ q, round q < sourceInfinity64 → nearestCode decode q (round q))
    (ps : List Component) (final limit δ : Rat)
    (success : ps.foldlM (roundedStep decode round) 0 = some final)
    (passes : final ≤ limit) (roundedDown : limit ≤ δ * δ) :
    (ps.map exactChange).sum ≤ δ * δ := by
  have closed := rounded_fold_sound decode round order nearest ps 0 final success
  grind

def sourcePlanes (xs : List (A × A)) : List A :=
  if sourceRealFirst then xs.map Prod.fst ++ xs.map Prod.snd
  else xs.map Prod.snd ++ xs.map Prod.fst

theorem source_cuda_order (xs : List (A × A)) :
    sourcePlanes xs = xs.map Prod.fst ++ xs.map Prod.snd := by
  simp [sourcePlanes, sourceRealFirst]

-- A bit token here includes its zero sign. The QSV widen and selected-precision
-- copy must be inverses on these finite components; no Rat equality proves that.
theorem empty_roundtrip_bits (xs : List (A × A)) (widen : A → B) (narrow : B → A)
    (roundtrip : ∀ a, narrow (widen a) = a) :
    (xs.map fun p => (narrow (widen p.1), narrow (widen p.2))) = xs := by
  induction xs with
  | nil => rfl
  | cons p ps ih => simp [roundtrip]

theorem cuda_predicate_roundtrip (xs : List (A × A)) (widen : A → B) (narrow : B → A)
    (roundtrip : ∀ a, narrow (widen a) = a) (test : List A → Bool) :
    test (sourcePlanes (xs.map fun p => (narrow (widen p.1), narrow (widen p.2)))) =
      test (xs.map Prod.fst ++ xs.map Prod.snd) := by
  rw [empty_roundtrip_bits xs widen narrow roundtrip, source_cuda_order]

-- Transfer and an empty backend action are not modeled as a new matrix
-- calculation. They must return the same ordered bits if they succeed.
theorem returned_reentry {n : Nat} (ok : State n → Bool)
    (repair : State n → Option (State n)) (u : Upper) (limit δ : Rat)
    (x y : State n) (carry : State n → State n) (same : ∀ x, carry x = x)
    (nonneg : 0 ≤ δ) (roundedDown : limit ≤ δ*δ)
    (success : checked ok repair u limit x = some y) :
    ok (carry y) = true ∧ checked ok repair u limit (carry y) = some y ∧
      (ok x = true → x = y) ∧ (((coords x y).map exactChange).sum ≤ δ*δ) := by
  rw [same]
  exact accepted_fixed ok repair u limit δ x y nonneg roundedDown success

#print axioms source_upper_bits
#print axioms source_budget_sound
#print axioms source_threshold_f32
#print axioms source_threshold_f64
#print axioms source_cuda_order
#print axioms cuda_predicate_roundtrip
#print axioms returned_reentry
end Reusable
