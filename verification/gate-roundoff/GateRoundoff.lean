import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Rat.BigOperators
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace GateRoundoff

/-- The machine operation may fail outside its certified range. The error
    allowance includes any verified absolute underflow allowance. -/
structure Format where
  round : ℚ → Option ℚ
  radius : ℚ
  quantum : ℚ
  error_nonnegative : 0 ≤ quantum
  round_checked : ∀ x, |x| ≤ radius → ∃ y, round x = some y ∧ |y - x| ≤ quantum

/-- A relative normal-range and absolute small-value allowance yields
    a uniform allowance over an independently checked finite interval.
    The premise excludes rounding overflow as well as intermediate overflow;
    a bound on the final stored value alone is not sufficient. -/
def ofEnvelope (r : ℚ → Option ℚ) (B u tiny maxFinite : ℚ)
    (u₀ : 0 ≤ u) (tiny₀ : 0 ≤ tiny) (B₀ : 0 ≤ B)
    (headroom : B + (u * B + tiny) ≤ maxFinite)
    (spec : ∀ x, |x| + (u * |x| + tiny) ≤ maxFinite →
      ∃ y, r x = some y ∧ |y - x| ≤ u * |x| + tiny) : Format where
  round := r
  radius := B
  quantum := u * B + tiny
  error_nonnegative := add_nonneg (mul_nonneg u₀ B₀) tiny₀
  round_checked := by
    intro x hx
    have h := mul_le_mul_of_nonneg_left hx u₀
    have g : |x| + (u * |x| + tiny) ≤ maxFinite := by linarith
    obtain ⟨y, hy, hErr⟩ := spec x g
    exact ⟨y, hy, hErr.trans (by linarith)⟩

/-- K is an upper bound on the magnitude of the exact subexpression, counting
    all its terms before cancellations. N bounds its number of rounded steps. -/
structure Value (f : Format) (exact actual K : ℚ) (N : ℕ) : Prop where
  magnitude : |exact| ≤ K
  error : |actual - exact| ≤ N * f.quantum

theorem rounded (f : Format) {exact actual K : ℚ} {N : ℕ}
    (v : Value f exact actual K N) (fits : K + N * f.quantum ≤ f.radius) :
    ∃ y, f.round actual = some y ∧ Value f exact y K (N + 1) := by
  have hr : |actual| ≤ f.radius := by
    calc
      |actual| = |(actual - exact) + exact| := by ring_nf
      _ ≤ |actual - exact| + |exact| := abs_add_le _ _
      _ ≤ N * f.quantum + K := add_le_add v.error v.magnitude
      _ ≤ f.radius := by linarith
  obtain ⟨y, hy, hq⟩ := f.round_checked actual hr
  refine ⟨y, hy, v.magnitude, ?_⟩
  calc
    |y - exact| = |(y - actual) + (actual - exact)| := by ring_nf
    _ ≤ |y - actual| + |actual - exact| := abs_add_le _ _
    _ ≤ f.quantum + N * f.quantum := add_le_add hq v.error
    _ = (↑(N + 1) : ℚ) * f.quantum := by push_cast; ring

theorem exactValue (f : Format) {x K : ℚ} (h : |x| ≤ K) : Value f x x K 0 := by
  exact ⟨h, by simp⟩

theorem addValue {f : Format} {x y a b K L : ℚ} {N P : ℕ}
    (vx : Value f x a K N) (vy : Value f y b L P) :
    Value f (x + y) (a + b) (K + L) (N + P) := by
  refine ⟨(abs_add_le _ _).trans (add_le_add vx.magnitude vy.magnitude), ?_⟩
  calc
    |a + b - (x + y)| = |(a - x) + (b - y)| := by ring_nf
    _ ≤ |a - x| + |b - y| := abs_add_le _ _
    _ ≤ N * f.quantum + P * f.quantum := add_le_add vx.error vy.error
    _ = (↑(N + P) : ℚ) * f.quantum := by push_cast; ring

theorem roundedProduct (f : Format) {a b K : ℚ} (h : |a * b| ≤ K)
    (fits : K ≤ f.radius) :
    ∃ y, f.round (a * b) = some y ∧ Value f (a * b) y K 1 := by
  simpa using rounded f (exactValue f h) (by simpa using fits)

theorem roundedAdd {f : Format} {x y a b K L : ℚ} {N P : ℕ}
    (vx : Value f x a K N) (vy : Value f y b L P)
    (fits : (K + L) + (↑(N + P) : ℚ) * f.quantum ≤ f.radius) :
    ∃ z, f.round (a + b) = some z ∧ Value f (x + y) z (K + L) (N + P + 1) :=
  rounded f (addValue vx vy) fits

/-- For an FMA, the product is exact inside the operation. Its standalone
    product does not consume a rounding or need to be representable. -/
theorem roundedFma {f : Format} {a b x c K L : ℚ} {N : ℕ}
    (product : |a * b| ≤ K) (v : Value f x c L N)
    (fits : (K + L) + (N : ℚ) * f.quantum ≤ f.radius) :
    ∃ z, f.round (a * b + c) = some z ∧ Value f (a * b + x) z (K + L) (N + 1) := by
  simpa using roundedAdd (exactValue f product) v (by simpa using fits)

/-- Each real output of a complex 2x2 action is four signed real products.
    This is the actual CPU left-associated shape, also covering the
    sign-symmetric use of subtraction. -/
def row (r : ℚ → Option ℚ) (a b c d e g h i : ℚ) : Option ℚ := do
  let p ← r (a*b)
  let q ← r (c*d)
  let t ← r (p+q)
  let v ← r (e*g)
  let w ← r (t+v)
  let u ← r (h*i)
  r (w+u)

theorem row_bound (f : Format) {a b c d e g h i K : ℚ}
    (ab : |a*b| ≤ K) (cd : |c*d| ≤ K) (eg : |e*g| ≤ K) (hi : |h*i| ≤ K)
    (fits : 4*K + 6*f.quantum ≤ f.radius) :
    ∃ y, row f.round a b c d e g h i = some y ∧
      Value f (a*b+c*d+e*g+h*i) y (4*K) 7 := by
  have hk : 0 ≤ K := (abs_nonneg _).trans ab
  have hq := f.error_nonnegative
  obtain ⟨p, hp, pV⟩ := roundedProduct f ab (by linarith)
  obtain ⟨q, hq', qV⟩ := roundedProduct f cd (by linarith)
  obtain ⟨t, ht, tV⟩ := roundedAdd pV qV (by norm_num; linarith)
  obtain ⟨v, hv, vV⟩ := roundedProduct f eg (by linarith)
  obtain ⟨w, hw, wV⟩ := roundedAdd tV vV (by norm_num; linarith)
  obtain ⟨u, hu, uV⟩ := roundedProduct f hi (by linarith)
  obtain ⟨y, hy, yV⟩ := roundedAdd wV uV (by norm_num; linarith)
  refine ⟨y, by simp [row, hp, hq', ht, hv, hw, hu, hy], ?_⟩
  convert yV using 1
  ring

/-- Captured CUDA/Metal pair kernels: one rounded product and three FMAs.
    The signed terms are in each emitted row's actual order. -/
def fusedRow (r : ℚ → Option ℚ) (a b c d e g h i : ℚ) : Option ℚ := do
  let p ← r (a*b)
  let t ← r (c*d+p)
  let w ← r (e*g+t)
  r (h*i+w)

theorem fusedRow_bound (f : Format) {a b c d e g h i K : ℚ}
    (ab : |a*b| ≤ K) (cd : |c*d| ≤ K) (eg : |e*g| ≤ K) (hi : |h*i| ≤ K)
    (fits : 4*K + 3*f.quantum ≤ f.radius) :
    ∃ y, fusedRow f.round a b c d e g h i = some y ∧
      Value f (a*b+c*d+e*g+h*i) y (4*K) 4 := by
  have hk : 0 ≤ K := (abs_nonneg _).trans ab
  have hq := f.error_nonnegative
  obtain ⟨p, hp, pV⟩ := roundedProduct f ab (by linarith)
  obtain ⟨t, ht, tV⟩ := roundedFma cd pV (by norm_num; linarith)
  obtain ⟨w, hw, wV⟩ := roundedFma eg tV (by norm_num; linarith)
  obtain ⟨y, hy, yV⟩ := roundedFma hi wV (by norm_num; linarith)
  refine ⟨y, by simp [fusedRow, hp, ht, hw, hy], ?_⟩
  convert yV using 1
  all_goals ring

/-- Diagonal kernels (and each complex multiplication in a fused Metal
    stage) take two terms. Contraction skips the second product rounding. -/
theorem phase_bound (f : Format) {a b c d K : ℚ}
    (ab : |a*b| ≤ K) (cd : |c*d| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius) :
    ∃ p q y, f.round (a*b) = some p ∧ f.round (c*d) = some q ∧
      f.round (p+q) = some y ∧ Value f (a*b+c*d) y (2*K) 3 := by
  have hk : 0 ≤ K := (abs_nonneg _).trans ab
  have hq := f.error_nonnegative
  obtain ⟨p, hp, pV⟩ := roundedProduct f ab (by linarith)
  obtain ⟨q, hr, qV⟩ := roundedProduct f cd (by linarith)
  obtain ⟨y, hy, yV⟩ := roundedAdd pV qV (by norm_num; linarith)
  refine ⟨p, q, y, hp, hr, hy, ?_⟩
  convert yV using 1
  ring

theorem phaseFused_bound (f : Format) {a b c d K : ℚ}
    (ab : |a*b| ≤ K) (cd : |c*d| ≤ K)
    (fits : 2*K + f.quantum ≤ f.radius) :
    ∃ p y, f.round (a*b) = some p ∧ f.round (c*d+p) = some y ∧
      Value f (a*b+c*d) y (2*K) 2 := by
  have hk : 0 ≤ K := (abs_nonneg _).trans ab
  have hq := f.error_nonnegative
  obtain ⟨p, hp, pV⟩ := roundedProduct f ab (by linarith)
  obtain ⟨y, hy, yV⟩ := roundedFma cd pV (by norm_num; linarith)
  refine ⟨p, y, hp, hy, ?_⟩
  convert yV using 1
  all_goals ring

/-- Reround the real dot-product of two complex pairs in the order of the
    host fusion loop. Two per-pair changes to the accumulator are retained. -/
def assembly (r : ℚ → Option ℚ) (a b c d e g h i : ℚ) : Option ℚ := do
  let p ← r (a*b)
  let q ← r (c*d)
  let t ← r (p+q)
  let z ← r (0+t)
  let v ← r (e*g)
  let w ← r (h*i)
  let u ← r (v+w)
  r (z+u)

theorem assembly_bound (f : Format) {a b c d e g h i K : ℚ}
    (ab : |a*b| ≤ K) (cd : |c*d| ≤ K) (eg : |e*g| ≤ K) (hi : |h*i| ≤ K)
    (fits : 4*K + 7*f.quantum ≤ f.radius) :
    ∃ y, assembly f.round a b c d e g h i = some y ∧
      Value f (a*b+c*d+e*g+h*i) y (4*K) 8 := by
  have hk : 0 ≤ K := (abs_nonneg _).trans ab
  have hq := f.error_nonnegative
  obtain ⟨p, hp, pV⟩ := roundedProduct f ab (by linarith)
  obtain ⟨q, hq', qV⟩ := roundedProduct f cd (by linarith)
  obtain ⟨t, ht, tV⟩ := roundedAdd pV qV (by norm_num; linarith)
  let zero : Value f 0 0 0 0 := exactValue f (by simp)
  obtain ⟨z, hz, zV⟩ := roundedAdd zero tV (by norm_num; linarith)
  obtain ⟨v, hv, vV⟩ := roundedProduct f eg (by linarith)
  obtain ⟨w, hw, wV⟩ := roundedProduct f hi (by linarith)
  obtain ⟨u, hu, uV⟩ := roundedAdd vV wV (by norm_num; linarith)
  obtain ⟨y, hy, yV⟩ := roundedAdd zV uV (by norm_num; linarith)
  rw [zero_add] at hz
  refine ⟨y, by simp [assembly, hp, hq', ht, hz, hv, hw, hu, hy], ?_⟩
  convert yV using 1
  all_goals ring

/-- Left-to-right accumulation used by the captured fused Metal output.
    It propagates the error of each previously rounded contribution. -/
def serialSum (r : ℚ → Option ℚ) (start : ℚ) : List (ℚ × ℚ) → Option ℚ
  | [] => some start
  | (_, actual)::rest => (r (start + actual)).bind (fun x => serialSum r x rest)

theorem serial_sum_bound (f : Format) (terms : List (ℚ × ℚ))
    {exact actual K L : ℚ} {N J : ℕ}
    (v : Value f exact actual K N) (hL : 0 ≤ L)
    (each : ∀ xy ∈ terms, Value f xy.1 xy.2 L J)
    (fits : K + terms.length * L + (↑(N + terms.length * (J+1)) : ℚ) * f.quantum
      ≤ f.radius) :
    ∃ y, serialSum f.round actual terms = some y ∧
      Value f (exact + (terms.map Prod.fst).sum) y
        (K + terms.length * L) (N + terms.length * (J+1)) := by
  induction terms generalizing exact actual K N with
  | nil => exact ⟨actual, rfl, by simpa using v⟩
  | cons xy rest ih =>
    have vx := each xy (by simp)
    have hq := f.error_nonnegative
    have rlen : (0 : ℚ) ≤ rest.length := by positivity
    have scale : 0 ≤ ↑rest.length * L := mul_nonneg rlen hL
    have scale2 : 0 ≤ (↑rest.length * ((J : ℚ) + 1)) * f.quantum := by positivity
    simp only [List.length_cons, Nat.cast_add, Nat.cast_mul, Nat.cast_one] at fits
    obtain ⟨m, hm, mv⟩ := roundedAdd v vx (by push_cast; nlinarith)
    obtain ⟨y, hy, hV⟩ := ih mv (fun term h => each term (by simp [h]))
      (by push_cast; nlinarith)
    refine ⟨y, by simp [serialSum, hm, hy], ?_⟩
    convert hV using 1 <;> simp [List.sum_cons] <;> ring

def total (gain budget : ℕ → ℚ) (initial : ℚ) : ℕ → ℚ
  | 0 => initial
  | k+1 => gain k * total gain budget initial k + budget k

open scoped BigOperators

/-- A stored operator need not be unitary. Its maximum absolute real-row
    sum controls propagation, including non-unitary quantized coefficients. -/
def act {I : Type*} [Fintype I] (matrix : I → I → ℚ) (x : I → ℚ) (i : I) : ℚ :=
  ∑ j, matrix i j * x j

theorem row_gain {I : Type*} [Fintype I] (matrix : I → I → ℚ) (x x' : I → ℚ)
    {gain error : ℚ} (error₀ : 0 ≤ error)
    (mass : ∀ i, ∑ j, |matrix i j| ≤ gain)
    (diff : ∀ i, |x' i - x i| ≤ error) (i : I) :
    |act matrix x' i - act matrix x i| ≤ gain * error := by
  have split :
      act matrix x' i - act matrix x i = ∑ j, matrix i j * (x' j - x j) := by
    simp only [act, mul_sub, Finset.sum_sub_distrib]
  rw [split]
  calc
    |∑ j, matrix i j * (x' j - x j)| ≤ ∑ j, |matrix i j * (x' j - x j)| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, |matrix i j| * error := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (diff j) (abs_nonneg _)
    _ = (∑ j, |matrix i j|) * error := by rw [Finset.sum_mul]
    _ ≤ gain * error := mul_le_mul_of_nonneg_right (mass i) error₀

/-- Difference introduced by rounding assembled coefficients or by a
    checked cast at a lowering boundary. The *stored* input magnitude is
    used, so error in the preceding state cannot disappear from this term. -/
theorem row_coefficient_gain {I : Type*} [Fintype I] (matrix packed : I → I → ℚ)
    (stored : I → ℚ) {delta magn : ℚ} (magn₀ : 0 ≤ magn)
    (change : ∀ i, ∑ j, |packed i j - matrix i j| ≤ delta)
    (bounded : ∀ j, |stored j| ≤ magn) (i : I) :
    |act packed stored i - act matrix stored i| ≤ delta * magn := by
  have split :
      act packed stored i - act matrix stored i = ∑ j, (packed i j - matrix i j) * stored j := by
    simp only [act, sub_mul, Finset.sum_sub_distrib]
  rw [split]
  calc
    |∑ j, (packed i j - matrix i j) * stored j| ≤
        ∑ j, |(packed i j - matrix i j) * stored j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, |packed i j - matrix i j| * magn := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (bounded j) (abs_nonneg _)
    _ = (∑ j, |packed i j - matrix i j|) * magn := by rw [Finset.sum_mul]
    _ ≤ delta * magn := mul_le_mul_of_nonneg_right (change i) magn₀

/-- Reuse the same finite row model at every real plan boundary. The gain can
    instead be supplied by a proven permutation/selector with gain one. -/
theorem stored_schedule {I : Type*} [Fintype I]
    (matrix : ℕ → I → I → ℚ) (ref stored : ℕ → I → ℚ)
    (gain budget : ℕ → ℚ) (initial : ℚ)
    (initial₀ : 0 ≤ initial)
    (positive : ∀ k, 0 ≤ gain k) (budget₀ : ∀ k, 0 ≤ budget k)
    (start : ∀ i, |stored 0 i - ref 0 i| ≤ initial)
    (reference : ∀ k i, ref (k+1) i = act (matrix k) (ref k) i)
    (mass : ∀ k i, ∑ j, |matrix k i j| ≤ gain k)
    (rounded : ∀ k i, |stored (k+1) i - act (matrix k) (stored k) i| ≤ budget k) :
    ∀ k i, |stored k i - ref k i| ≤ total gain budget initial k := by
  have q₀ : ∀ k, 0 ≤ total gain budget initial k := by
    intro k
    induction k with
    | zero => exact initial₀
    | succ k h => exact add_nonneg (mul_nonneg (positive k) h) (budget₀ k)
  intro k
  induction k with
  | zero => exact start
  | succ k ih =>
    intro i
    rw [reference k i]
    have h := row_gain (matrix k) (ref k) (stored k) (q₀ k) (mass k) ih i
    calc
      |stored (k+1) i - act (matrix k) (ref k) i| =
          |(stored (k+1) i - act (matrix k) (stored k) i) +
            (act (matrix k) (stored k) i - act (matrix k) (ref k) i)| := by ring_nf
      _ ≤ |stored (k+1) i - act (matrix k) (stored k) i| +
            |act (matrix k) (stored k) i - act (matrix k) (ref k) i| := abs_add_le _ _
      _ ≤ total gain budget initial (k+1) := by
        change _ ≤ gain k * total gain budget initial k + budget k
        linarith [rounded k i]

/-- Exact decoded layout and fusion order let us compare *the same*
    semantic stages. A checked matrix-column schedule supplies the packed
    coefficient discrepancy for the state schedule; zero is allowed for
    routes with no coefficient change at the selected boundary. -/
theorem checked_schedule {I : Type*} [Fintype I]
    (matrix packed : ℕ → I → I → ℚ) (ref stored : ℕ → I → ℚ)
    (gain head delta magn : ℕ → ℚ) (steps : ℕ → ℕ) (formats : ℕ → Format) (initial : ℚ)
    (initial₀ : 0 ≤ initial) (positive : ∀ k, 0 ≤ gain k)
    (delta₀ : ∀ k, 0 ≤ delta k) (magn₀ : ∀ k, 0 ≤ magn k)
    (start : ∀ i, |stored 0 i - ref 0 i| ≤ initial)
    (reference : ∀ k i, ref (k+1) i = act (matrix k) (ref k) i)
    (mass : ∀ k i, ∑ j, |matrix k i j| ≤ gain k)
    (change : ∀ k i, ∑ j, |packed k i j - matrix k i j| ≤ delta k)
    (bounded : ∀ k j, |stored k j| ≤ magn k)
    (checked : ∀ k i, Value (formats k) (act (packed k) (stored k) i)
      (stored (k+1) i) (head k) (steps k)) :
    ∀ k i, |stored k i - ref k i| ≤
      total gain (fun n => steps n * (formats n).quantum + delta n * magn n) initial k := by
  apply stored_schedule matrix ref stored gain _ initial initial₀ positive
    (fun k => add_nonneg (mul_nonneg (by positivity) (formats k).error_nonnegative)
      (mul_nonneg (delta₀ k) (magn₀ k))) start reference mass
  intro k i
  have d := row_coefficient_gain (matrix k) (packed k) (stored k) (magn₀ k)
    (change k) (bounded k) i
  calc
    |stored (k+1) i - act (matrix k) (stored k) i| =
        |(stored (k+1) i - act (packed k) (stored k) i) +
          (act (packed k) (stored k) i - act (matrix k) (stored k) i)| := by ring_nf
    _ ≤ |stored (k+1) i - act (packed k) (stored k) i| +
        |act (packed k) (stored k) i - act (matrix k) (stored k) i| := abs_add_le _ _
    _ ≤ _ := add_le_add (checked k i).error d

#print axioms ofEnvelope
#print axioms serial_sum_bound
#print axioms row_bound
#print axioms fusedRow_bound
#print axioms phase_bound
#print axioms phaseFused_bound
#print axioms assembly_bound
#print axioms stored_schedule
#print axioms checked_schedule

end GateRoundoff
