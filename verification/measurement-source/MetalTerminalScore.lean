import ActualTerminalScore
import MetalRaceHash
import TerminalSelected
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Rust-source refinement for finite, separated exponential clocks.
    The supplied scalar operations denote reached operations, not Metal's
    implementation. Neither IID codes nor a physical-device score is assumed. -/
namespace MetalTerminalScore
open ActualTerminalScore
noncomputable section

abbrev Near (e a b : ℚ) : Prop := |a-b| ≤ e

theorem same_word (seed shot key : Lane) :
    word seed shot key = MetalRaceHash.code (MetalRaceHash.raw seed shot key) := rfl

def referenceUnit (code : Nat) : ℚ := (code : ℚ) / 2^32
def referenceMass (x y : ℚ) : ℚ := x^2 + y^2

theorem source_split (d : Nat) : split d = referenceUnit d := by
  have bits : (d / 256 : Nat) * 256 + d % 256 = d := by omega
  have bits' : (↑(d / 256) : ℚ) * 256 + ↑(d % 256) = d := by exact_mod_cast bits
  unfold split referenceUnit
  norm_num
  linarith only [bits']

private theorem chain {A B C E F : ℚ} (left : Near E A B) (right : Near F B C) :
    Near (E+F) A C := by
  unfold Near at *
  calc
    |A-C| = |(A-B) + (B-C)| := by congr 1; ring
    _ ≤ |A-B| + |B-C| := abs_add_le ..
    _ ≤ E+F := add_le_add left right

def unitError (d : Nat) (ε : ℚ) : ℚ := ε + max (referenceUnit d - upper) 0

theorem unit_bounds (r : ℚ → ℚ) (d : Nat) (ε : ℚ)
    (positive : ε < referenceUnit d) (oneRound : Near ε (r (split d)) (split d)) :
    0 < unit r d ∧ unit r d < 1 ∧ Near (unitError d ε) (unit r d) (referenceUnit d) := by
  have h := abs_le.mp oneRound
  rw [source_split] at h
  by_cases clipped : 1 ≤ r (split d)
  · rw [source_split] at clipped
    simp only [unit, unitError, source_split, ite_eq_left clipped]
    constructor
    · norm_num [upper]
    constructor
    · norm_num [upper]
    apply abs_le.mpr
    have e : 0 ≤ ε := (abs_nonneg _).trans oneRound
    have lo := le_max_left (referenceUnit d - upper) (0:ℚ)
    have hi := le_max_right (referenceUnit d - upper) (0:ℚ)
    have top : upper < 1 := by norm_num [upper]
    constructor <;> linarith
  · rw [source_split] at clipped
    simp only [unit, unitError, source_split, ite_eq_right clipped]
    refine ⟨by linarith [h.1], lt_of_not_ge clipped, ?_⟩
    rw [source_split] at oneRound
    exact oneRound.trans (le_add_of_nonneg_right (le_max_right _ _))

def exactCoefficients : List ℚ := [1/2, 1/3, 1/4, 1/5]
def exactLast : ℚ := 1/6
def coefficientError : ℚ := 1 / 2^24

-- A predicate on just the operands evaluated in this Horner tree.
def HornerLocal (r : ℚ → ℚ) (x last δ : ℚ) : List ℚ → Prop
  | [] => True
  | c :: cs =>
    let t := x * horner r x last cs
    Near δ (r t) t ∧ Near δ (r (c + r t)) (c + r t) ∧ HornerLocal r x last δ cs

private theorem horner_bound (r : ℚ → ℚ) (x a b δ η : ℚ) (cs ds : List ℚ)
    (x0 : 0 ≤ x) (x1 : x ≤ 1)
    (initial : Near η a b) (pairs : List.Forall₂ (Near η) cs ds)
    (localSteps : HornerLocal r x a δ cs) :
    Near (cs.length * (2*δ+η) + η) (horner r x a cs) (horner id x b ds) := by
  induction pairs with
  | nil => simpa [horner] using initial
  | @cons c d cs ds same rest ih =>
    obtain ⟨mulStep, addStep, tail⟩ := localSteps
    have acc := ih tail
    have mult : Near (cs.length * (2*δ+η) + η)
        (x * horner r x a cs) (x * horner id x b ds) := by
      unfold Near at *
      rw [← mul_sub, abs_mul, abs_of_nonneg x0]
      exact (mul_le_of_le_one_left (abs_nonneg _) x1).trans acc
    have sr : Near η (c + r (x * horner r x a cs)) (d + r (x * horner r x a cs)) := by
      simpa only [Near, add_sub_add_right_eq_sub] using same
    have sm : Near (δ + (cs.length * (2*δ+η) + η))
        (d + r (x * horner r x a cs)) (d + x * horner id x b ds) := by
      simpa only [Near, add_sub_add_left_eq_sub] using chain mulStep mult
    have all := chain (chain addStep sr) sm
    change Near ((↑(c :: cs).length : ℚ) * (2*δ+η) + η)
      (r (c + r (x * horner r x a cs))) (d + x * horner id x b ds)
    convert all using 1
    simp only [List.length_cons, Nat.cast_add, Nat.cast_one]
    ring

def hornerError (δ : ℚ) : ℚ := 8*δ + 5*coefficientError

theorem source_horner (r : ℚ → ℚ) (x δ : ℚ)
    (x0 : 0 ≤ x) (x1 : x ≤ 1)
    (steps : HornerLocal r x constant δ coefficients) :
    Near (hornerError δ) (horner r x constant coefficients)
      (horner id x exactLast exactCoefficients) := by
  have terms : List.Forall₂ (Near coefficientError) coefficients exactCoefficients := by
    repeat' constructor
    all_goals norm_num [Near, coefficientError, coefficients, exactCoefficients]
  have last : Near coefficientError constant exactLast := by
    norm_num [Near, coefficientError, constant, exactLast, abs_le]
  have h := horner_bound r x constant exactLast δ coefficientError coefficients exactCoefficients
    x0 x1 last terms steps
  convert h using 1
  norm_num [coefficients, hornerError]
  ring

def idealSmall (x : ℚ) : ℚ := x + x*x*horner id x exactLast exactCoefficients
def taylorError (x : ℚ) : ℚ := x^7/(1-x)

-- All radii are for named operations at their actual inputs, not for clocks
-- or final winners. Zero/positive mass is handled separately at the fold.
def SmallLocal (r : ℚ → ℚ) (x δ : ℚ) : Prop :=
  let s := x*x
  let v := r s * horner r x constant coefficients
  HornerLocal r x constant δ coefficients ∧ Near δ (r s) s ∧
    Near δ (r v) v ∧ Near δ (r (x + r v)) (x + r v)

def smallError (x δ : ℚ) : ℚ :=
  δ * (|horner id x exactLast exactCoefficients| + hornerError δ) +
    x*x * hornerError δ + 2*δ

private theorem finish_polynomial (r : ℚ → ℚ) (x δ η H I : ℚ)
    (δ0 : 0 ≤ δ) (nearH : |H-I| ≤ η)
    (sq : Near δ (r (x*x)) (x*x))
    (mulStep : Near δ (r (r (x*x)*H)) (r (x*x)*H))
    (addStep : Near δ (r (x+r (r (x*x)*H))) (x+r (r (x*x)*H))) :
    Near (δ * (|I|+η) + x*x*η + 2*δ) (r (x+r (r (x*x)*H))) (x+x*x*I) := by
  have absH : |H| ≤ |I|+η := by
    calc
      |H| = |I+(H-I)| := by congr 1; ring
      _ ≤ |I|+|H-I| := abs_add_le ..
      _ ≤ |I|+η := add_le_add_right nearH |I|
  have left : Near (δ * (|I|+η)) (r (x*x)*H) ((x*x)*H) := by
    change |r (x*x)*H - (x*x)*H| ≤ _
    rw [← sub_mul, abs_mul]
    exact (mul_le_mul_of_nonneg_right sq (abs_nonneg H)).trans (mul_le_mul_of_nonneg_left absH δ0)
  have right : Near (x*x*η) ((x*x)*H) ((x*x)*I) := by
    change |(x*x)*H - (x*x)*I| ≤ _
    rw [← mul_sub, abs_mul, abs_of_nonneg (mul_self_nonneg x)]
    exact mul_le_mul_of_nonneg_left nearH (mul_self_nonneg x)
  have inside := chain mulStep (chain left right)
  have added : Near (δ + (δ * (|I|+η) + x*x*η))
      (x+r (r (x*x)*H)) (x+x*x*I) := by
    simpa only [Near, add_sub_add_left_eq_sub] using inside
  rw [show δ * (|I|+η) + x*x*η + 2*δ =
    δ + (δ + (δ * (|I|+η) + x*x*η)) by ring]
  exact chain addStep added

theorem small_bound (r : ℚ → ℚ) (x δ : ℚ) (x0 : 0 ≤ x) (x1 : x ≤ 1)
    (δ0 : 0 ≤ δ) (steps : SmallLocal r x δ) :
    Near (smallError x δ) (small r x) (idealSmall x) := by
  obtain ⟨h, sq, mulStep, addStep⟩ := steps
  exact finish_polynomial r x δ (hornerError δ) (horner r x constant coefficients)
    (horner id x exactLast exactCoefficients) δ0 (source_horner r x δ x0 x1 h) sq mulStep addStep

-- Rational partial sums give independent finite enclosures. Their
-- interpretation as the exact transcendental log (and the vendor log itself)
-- is not asserted by this rational kernel.
def clockTail (x : ℚ) (n : Nat) : Nat → ℚ
  | 0 => 0
  | m+1 => x^(n+1)/(↑n+1) + clockTail x (n+1) m

theorem finite_tail (x : ℚ) (x0 : 0 ≤ x) (x1 : x < 1) (n m : Nat) :
    0 ≤ clockTail x n m ∧ clockTail x n m ≤ x^(n+1)/(1-x) := by
  induction m generalizing n with
  | zero => exact ⟨le_rfl, div_nonneg (pow_nonneg x0 _) (by linarith)⟩
  | succ m ih =>
    have hd : 0 < 1-x := by linarith
    have hb : 1 ≤ (↑n : ℚ) + 1 := by have : 0 ≤ (↑n : ℚ) := Nat.cast_nonneg _; linarith
    have term : x^(n+1)/(↑n+1) ≤ x^(n+1) :=
      (div_le_iff₀ (by linarith : 0 < (↑n : ℚ)+1)).mpr
        (le_mul_of_one_le_right (pow_nonneg x0 _) hb)
    have b := ih (n+1)
    constructor
    · exact add_nonneg (div_nonneg (pow_nonneg x0 _) (by linarith)) b.1
    · dsimp only [clockTail]
      calc
        _ ≤ x^(n+1) + x^(n+1+1)/(1-x) := add_le_add term b.2
        _ = _ := (eq_div_iff hd.ne').mpr (by
          rw [add_mul, div_mul_cancel₀ _ hd.ne', pow_succ _ (n+1)]
          ring)

theorem six_terms (x : ℚ) : clockTail x 0 6 = idealSmall x := by
  simp [clockTail, idealSmall, horner, exactLast, exactCoefficients]
  ring

structure Budgets where
  grid : ℚ
  mass : ℚ
  horner : ℚ
  subtraction : ℚ
  library : ℚ
  quotient : ℚ

def point (r : ℚ → ℚ) (d : Nat) : ℚ := unit r d
def complement (r : ℚ → ℚ) (x : ℚ) : ℚ := 1-r (1-x)
def localLog (r log : ℚ → ℚ) (x : ℚ) (b : Budgets) : Prop :=
  let v := complement r x
  Near b.subtraction (r (1-x)) (1-x) ∧ b.subtraction < min x (1-x) ∧
    idealSmall v - b.library ≤ -log (r (1-x)) ∧
    -log (r (1-x)) ≤ idealSmall v + taylorError v + b.library

def clockError (r : ℚ → ℚ) (x : ℚ) (b : Budgets) : ℚ :=
  (if x < cutoff then smallError x b.horner else
    let v := complement r x
    |idealSmall v - idealSmall x| + taylorError v + b.library) + taylorError x

theorem clock_bounds (r log : ℚ → ℚ) (x : ℚ) (b : Budgets)
    (x0 : 0 < x) (x1 : x < 1) (h0 : 0 ≤ b.horner)
    (smallSteps : x < cutoff → SmallLocal r x b.horner)
    (logStep : cutoff ≤ x → localLog r log x b) :
    Near (clockError r x b) (clock r log x) (idealSmall x) := by
  have tail0 : 0 ≤ taylorError x := div_nonneg (pow_nonneg x0.le _) (by linarith)
  by_cases small : x < cutoff
  · simp only [clockError, clock, ite_eq_left small]
    exact (small_bound r x b.horner x0.le x1.le h0 (smallSteps small)).trans
      (le_add_of_nonneg_right tail0)
  · simp only [clockError, clock, ite_eq_right small]
    obtain ⟨subStep, away, lower, upper⟩ := logStep (le_of_not_gt small)
    let v := complement r x
    have sub := abs_le.mp subStep
    have v0 : 0 ≤ v := by
      have h := away.trans_le (min_le_left x (1-x))
      unfold v complement
      linarith [sub.2]
    have v1 : v < 1 := by
      have h := away.trans_le (min_le_right x (1-x))
      unfold v complement
      linarith [sub.1]
    have tailv : 0 ≤ taylorError v := div_nonneg (pow_nonneg v0 _) (by linarith)
    have leaf : Near (taylorError v+b.library) (-log (r (1-x))) (idealSmall v) :=
      abs_le.mpr ⟨by linarith, by linarith⟩
    have own : Near |idealSmall v-idealSmall x| (idealSmall v) (idealSmall x) := le_rfl
    exact (chain leaf own).trans (by linarith)

def localMass (r : ℚ → ℚ) (x y δ : ℚ) : Prop :=
  Near δ (r (x*x)) (x*x) ∧ Near δ (r (y*y)) (y*y) ∧
    Near δ (r (r (x*x)+r (y*y))) (r (x*x)+r (y*y))

theorem mass_bounds (r : ℚ → ℚ) (x y δ : ℚ) (h : localMass r x y δ) :
    Near (3*δ) (mass r x y) (referenceMass x y) := by
  obtain ⟨re, im, add⟩ := h
  have pair : Near (δ+δ) (r (x*x)+r (y*y)) (x*x+y*y) := by
    change |r (x*x) + r (y*y) - (x*x+y*y)| ≤ δ+δ
    rw [show r (x*x) + r (y*y) - (x*x+y*y) =
      (r (x*x)-x*x)+(r (y*y)-y*y) by ring]
    exact (abs_add_le ..).trans (add_le_add re im)
  rw [show referenceMass x y = x*x+y*y by unfold referenceMass; ring, show 3*δ=δ+(δ+δ) by ring]
  exact chain add pair

theorem native_quotient (r : ℚ → ℚ) (a p : ℚ) :
    score r a p = r (a/p) := rfl

theorem quotient_bound (r : ℚ → ℚ) (a c q p ε γ δ : ℚ)
    (p0 : 0 < p-γ) (γ0 : 0 ≤ γ) (ha : Near ε a c) (hq : Near γ q p)
    (division : Near δ (r (a/q)) (a/q)) :
    Near (δ + (ε + |c/p| *γ)/(p-γ)) (score r a q) (c/p) := by
  have qp : p-γ ≤ q := by linarith [(abs_le.mp hq).1]
  have q0 := p0.trans_le qp
  have pos : 0 < p := by linarith
  have algebra : a/q - c/p = ((a-c)-(c/p)*(q-p))/q := by
    have recover : (c/p)*p = c := div_mul_cancel₀ _ pos.ne'
    have ringEq : a - (c/p)*q = (a-c) - (c/p)*(q-p) := by
      rw [mul_sub, recover]
      ring
    rw [← ringEq, sub_div, mul_div_cancel_right₀ _ q0.ne']
  have num : |(a-c)-(c/p)*(q-p)| ≤ ε + |c/p| *γ := by
    have h := abs_sub (a-c) ((c/p)*(q-p))
    rw [abs_mul] at h
    exact h.trans (add_le_add ha (mul_le_mul_of_nonneg_left hq (abs_nonneg _)))
  have n0 := (abs_nonneg _).trans num
  have pure : Near ((ε + |c/p| *γ)/(p-γ)) (a/q) (c/p) := by
    change |a/q-c/p| ≤ _
    rw [algebra]
    have radius0 : 0 ≤ (ε + |c/p| * γ)/(p-γ) := div_nonneg n0 p0.le
    have denom := mul_le_mul_of_nonneg_left qp radius0
    rw [div_mul_cancel₀ _ p0.ne'] at denom
    apply abs_le.mpr
    constructor
    · apply (le_div_iff₀ q0).mpr
      rw [neg_mul]
      linarith [(abs_le.mp num).1]
    · apply (div_le_iff₀ q0).mpr
      linarith [(abs_le.mp num).2]
  -- The genuine quotient is a consumed operand, not a fixed fixture.
  rw [native_quotient]
  exact chain division pure


def codeFor (seed : Lane) (shot key : Nat) : Nat :=
  (word seed (.ofNat 32 shot) (.ofNat 32 key)).toNat

def modelCenter (r : ℚ → ℚ) (d : Nat) (x y : ℚ) : ℚ :=
  idealSmall (point r d) / referenceMass x y

def scoreError (r : ℚ → ℚ) (d : Nat) (x y : ℚ) (b : Budgets) : ℚ :=
  b.quotient + (clockError r (point r d) b + |modelCenter r d x y| * (3*b.mass)) /
    (referenceMass x y - 3*b.mass)

structure Local (r log : ℚ → ℚ) (d : Nat) (x y : ℚ) (b : Budgets) : Prop where
  grid : b.grid < referenceUnit d ∧ Near b.grid (r (split d)) (split d)
  mass : 0 ≤ b.mass ∧ 3*b.mass < referenceMass x y ∧ localMass r x y b.mass
  clock : 0 ≤ b.horner ∧
    (point r d < cutoff → SmallLocal r (point r d) b.horner) ∧
    (cutoff ≤ point r d → localLog r log (point r d) b)
  division : 0 ≤ b.quotient ∧
    let raw := ActualTerminalScore.clock r log (point r d) / ActualTerminalScore.mass r x y
    Near b.quotient (r raw) raw

theorem row_bounds (r log : ℚ → ℚ) (d : Nat) (x y : ℚ) (b : Budgets)
    (valid : Local r log d x y b) :
    0 < mass r x y ∧ Near (scoreError r d x y b)
      (score r (clock r log (point r d)) (mass r x y)) (modelCenter r d x y) := by
  obtain ⟨pos, rounded⟩ := valid.grid
  obtain ⟨mass0, headroom, massOps⟩ := valid.mass
  obtain ⟨horner0, tiny, large⟩ := valid.clock
  obtain ⟨_, divOp⟩ := valid.division
  have u := unit_bounds r d b.grid pos rounded
  have p := mass_bounds r x y b.mass massOps
  have c := clock_bounds r log (point r d) b u.1 u.2.1 horner0 tiny large
  refine ⟨by linarith [(abs_le.mp p).1], ?_⟩
  exact quotient_bound r _ _ _ _ _ _ _ (by linarith) (by linarith) c p divOp

private def scan (p s : Nat → ℚ) (keys : List Nat) (state : Option (Nat × ℚ)) :=
  keys.foldl (fun best key => step best key (p key) (s key)) state

-- Once the independently certified choice is seen, no later scanned row can
-- replace it. Strict separation also excludes the source's earlier-key tie.
private theorem winner_stays (p s : Nat → ℚ) (w : Nat) (keys : List Nat)
    (strongest : ∀ k ∈ keys, k ≠ w → 0 < p k → s w < s k) :
    scan p s keys (some (w,s w)) = some (w,s w) := by
  induction keys with
  | nil => rfl
  | cons k tail ih =>
    have carry : step (some (w,s w)) k (p k) (s k) = some (w,s w) := by
      by_cases positive : 0 < p k
      · by_cases same : k = w
        · subst k
          simp [step, positive]
        · have greater := strongest k (by simp) same positive
          simp [step, positive, not_lt.mpr greater.le]
      · simp [step, positive]
    change scan p s tail (step (some (w,s w)) k (p k) (s k)) = _
    rw [carry]
    exact ih (fun k hk => strongest k (by simp [hk]))

private theorem scan_winner (p s : Nat → ℚ) (w : Nat) (keys : List Nat)
    (existsKey : w ∈ keys) (positive : 0 < p w)
    (strongest : ∀ k ∈ keys, k ≠ w → 0 < p k → s w < s k)
    (init : Option (Nat × ℚ))
    (earlier : ∀ old, init = some old → s w < old.2) :
    scan p s keys init = some (w,s w) := by
  induction keys generalizing init with
  | nil => simp at existsKey
  | cons k tail ih =>
    change scan p s tail (step init k (p k) (s k)) = _
    have stronger : ∀ j ∈ tail, j ≠ w → 0 < p j → s w < s j :=
      fun j hj => strongest j (by simp [hj])
    by_cases same : k = w
    · subst k
      have first : step init w (p w) (s w) = some (w,s w) := by
        cases init with
        | none => simp [step, positive]
        | some old => simp [step, positive, earlier old rfl]
      rw [first]
      exact winner_stays p s w tail stronger
    · apply ih ((List.mem_cons.mp existsKey).resolve_left (Ne.symm same)) stronger
      intro chosen h
      unfold step at h
      split at h
      · rename_i live
        cases init with
        | none =>
          cases h
          exact strongest k (by simp) same live
        | some old =>
          by_cases beats : s k < old.2
          · simp [beats] at h
            rw [← h]
            exact strongest k (by simp) same live
          · exact earlier chosen (by simpa [beats] using h)
      · exact earlier chosen h

def centerAt (r : ℚ → ℚ) (seed : Lane) (shot : Nat) (re im : Nat → ℚ) (k : Nat) : ℚ :=
  modelCenter r (codeFor seed shot k) (re k) (im k)
def radiusAt (r : ℚ → ℚ) (seed : Lane) (shot : Nat) (re im : Nat → ℚ)
    (budgets : Nat → Budgets) (k : Nat) : ℚ :=
  scoreError r (codeFor seed shot k) (re k) (im k) (budgets k)

structure Certified (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat)
    (re im : Nat → ℚ) (budgets : Nat → Budgets) (w : Nat) : Prop where
  inside : w < width
  positive : 0 < referenceMass (re w) (im w)
  localSteps : ∀ k < width, 0 < referenceMass (re k) (im k) →
    Local r log (codeFor seed shot k) (re k) (im k) (budgets k)
  separated : ∀ k < width, k ≠ w → 0 < referenceMass (re k) (im k) →
    centerAt r seed shot re im w + radiusAt r seed shot re im budgets w <
      centerAt r seed shot re im k - radiusAt r seed shot re im budgets k

theorem selected_key (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat)
    (re im : Nat → ℚ) (budgets : Nat → Budgets) (winner : Nat) (zero : r 0 = 0)
    (valid : Certified r log seed shot width re im budgets winner) :
    selected r log seed shot width re im = winner := by
  let p := fun k => mass r (re k) (im k)
  let s := fun k => score r (clock r log (point r (codeFor seed shot k))) (p k)
  have rowAt (k : Nat) (inside : k < width) (live : 0 < referenceMass (re k) (im k)) :
      0 < p k ∧ Near (radiusAt r seed shot re im budgets k)
        (s k) (centerAt r seed shot re im k) :=
    row_bounds r log _ _ _ _ (valid.localSteps k inside live)
  have ww := rowAt winner valid.inside valid.positive
  have strongest : ∀ k ∈ List.range width, k ≠ winner → 0 < p k → s winner < s k := by
    intro k keys other live
    have bounds := List.mem_range.mp keys
    have exactLive : 0 < referenceMass (re k) (im k) := by
      by_contra! dead
      have both : re k = 0 ∧ im k = 0 := by
        unfold referenceMass at dead
        constructor <;> by_contra this <;> nlinarith [sq_nonneg (re k), sq_nonneg (im k),
          sq_pos_of_ne_zero this]
      simp [p, mass, both.1, both.2, zero] at live
    have bound := rowAt k bounds exactLive
    have gap := valid.separated k bounds other exactLive
    linarith [(abs_le.mp ww.2).2, (abs_le.mp bound.2).1]
  have scanEq := scan_winner p s winner (List.range width) (List.mem_range.mpr valid.inside)
    ww.1 strongest none (by simp)
  change (scan p s (List.range width) none |>.map Prod.fst |>.getD (width-1)) = winner
  simp [scanEq]


-- This law needs no ideal score bands: equality is equality of the two
-- represented scores, not overlap of intervals.
def finiteMinimum (p s : Nat → ℚ) (keys : List Nat) (w : Nat) : Prop :=
  w ∈ keys ∧ 0 < p w ∧ ∀ key ∈ keys, 0 < p key →
    s w < s key ∨ (s w = s key ∧ w ≤ key)

private def scanned (p s : Nat → ℚ) (keys : List Nat) : Option (Nat × ℚ) → Prop
  | none => ∀ k ∈ keys, ¬ 0 < p k
  | some (i, v) => v = s i ∧ finiteMinimum p s keys i

theorem equal_score_retains_earlier (earlier current : Nat) (p value : ℚ) (live : 0 < p) :
    step (some (earlier, value)) current p value = some (earlier, value) := by
  simp [step, live]

private theorem extend_minimum (p s : Nat → ℚ) (prior : List Nat) (k : Nat)
    (ordered : ∀ i ∈ prior, i < k) (acc : Option (Nat × ℚ))
    (before : scanned p s prior acc) :
    scanned p s (prior ++ [k]) (step acc k (p k) (s k)) := by
  cases acc with
  | none =>
    by_cases live : 0 < p k
    · simp [step, live, scanned]
      refine ⟨by simp, live, ?_⟩
      intro i member viable
      rcases List.mem_append.mp member with old | newKey
      · exact False.elim (before i old viable)
      · simp only [List.mem_singleton] at newKey
        subst i
        exact Or.inr ⟨rfl, le_rfl⟩
    · simp [step, live, scanned]
      intro i member
      rcases member with old | rfl
      · exact le_of_not_gt (before i old)
      · exact le_of_not_gt live
  | some old =>
    rcases old with ⟨i,v⟩
    obtain ⟨rfl, inside, hasMass, minimal⟩ := before
    by_cases live : 0 < p k
    · by_cases better : s k < s i
      · simp [step, live, better, scanned]
        refine ⟨by simp, live, ?_⟩
        intro j member viable
        rcases List.mem_append.mp member with old | newKey
        · have bound : s i ≤ s j :=
            (minimal j old viable).elim le_of_lt (fun h => h.1.le)
          exact Or.inl (better.trans_le bound)
        · simp only [List.mem_singleton] at newKey
          subst j
          exact Or.inr ⟨rfl, le_rfl⟩
      · simp [step, live, better, scanned]
        refine ⟨List.mem_append_left _ inside, hasMass, ?_⟩
        intro j member viable
        rcases List.mem_append.mp member with old | newKey
        · exact minimal j old viable
        · simp only [List.mem_singleton] at newKey
          subst j
          exact (lt_or_eq_of_le (le_of_not_gt better)).imp_right
            (fun eq => ⟨eq, (ordered i inside).le⟩)
    · simp [step, live, scanned]
      refine ⟨List.mem_append_left _ inside, hasMass, ?_⟩
      intro j member viable
      rcases List.mem_append.mp member with old | newKey
      · exact minimal j old viable
      · simp only [List.mem_singleton] at newKey
        subst j
        exact False.elim (live viable)

private theorem scan_range_minimum (p s : Nat → ℚ) (n : Nat) :
    scanned p s (List.range n) (scan p s (List.range n) none) := by
  induction n with
  | zero => simp [scan, scanned]
  | succ n ih =>
    rw [List.range_succ]
    change scanned p s (List.range n ++ [n])
      (List.foldl (fun best key => step best key (p key) (s key)) none (List.range n ++ [n]))
    rw [List.foldl_append]
    exact extend_minimum p s (List.range n) n (fun i hi => List.mem_range.mp hi) _ ih

def representedMass (r : ℚ → ℚ) (re im : Nat → ℚ) (key : Nat) : ℚ :=
  mass r (re key) (im key)

def representedScore (r log : ℚ → ℚ) (seed : Lane) (shot : Nat)
    (re im : Nat → ℚ) (key : Nat) : ℚ :=
  score r (clock r log (point r (codeFor seed shot key))) (representedMass r re im key)

theorem represented_selected (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat)
    (re im : Nat → ℚ) :
    let p := representedMass r re im
    let s := representedScore r log seed shot re im
    let k := selected r log seed shot width re im
    finiteMinimum p s (List.range width) k ∨
      ((∀ j < width, ¬ 0 < p j) ∧ k = width-1) := by
  dsimp only
  let p := representedMass r re im
  let s := representedScore r log seed shot re im
  let rows := scan p s (List.range width) none
  have law : scanned p s (List.range width) rows := scan_range_minimum p s width
  change finiteMinimum p s (List.range width) ((rows.map Prod.fst).getD (width-1)) ∨
    ((∀ j < width, ¬ 0 < p j) ∧ (rows.map Prod.fst).getD (width-1) = width-1)
  cases h : rows with
  | none =>
    right
    rw [h] at law
    exact ⟨fun j hj => law j (List.mem_range.mpr hj), rfl⟩
  | some row =>
    left
    rw [h] at law
    exact law.2

private theorem minimum_unique (p s : Nat → ℚ) (keys : List Nat) (i j : Nat)
    (left : finiteMinimum p s keys i) (right : finiteMinimum p s keys j) : i = j := by
  have a := left.2.2 j right.1 right.2.1
  have b := right.2.2 i left.1 left.2.1
  rcases a with less | ⟨same, le⟩
  · exact False.elim ((b.elim le_of_lt (fun h => h.1.le)).not_gt less)
  · rcases b with more | ⟨_, ge⟩
    · exact False.elim (more.ne same.symm)
    · exact le_antisymm le ge

theorem raw_fallback (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat) (re im : Nat → ℚ)
    (nonempty : 0 < width) (noSupport : ∀ j < width, ¬ 0 < representedMass r re im j) :
    selected r log seed shot width re im = width-1 ∧ width-1 < width := by
  have actual := represented_selected r log seed shot width re im
  refine ⟨actual.elim (fun h => ?_) And.right, by omega⟩
  exact False.elim (noSupport _ (List.mem_range.mp h.1) h.2.1)


open CompactProducer CompactBoundary FrameRows

theorem public_counts (r log : ℚ → ℚ) (seed : Lane) (request : Metadata) (checksum : Checksum)
    (schedule : List Nat) (re im : Nat → ℚ) (budgets : Nat → Nat → Budgets) (winner : Nat → Nat)
    (zero : r 0 = 0) (covered : (schedule.filter fun s => sourceTerminalActive s request.shots).Perm
      (List.range request.shots))
    (positive : 0 < request.shots) (limit : request.shots < 2^32) (width : request.qubits ≤ 32)
    (valid : ∀ s < request.shots,
      Certified r log seed s (2^request.qubits) re im (budgets s) (winner s)) :
    let choose := fun s => selected r log seed s (2^request.qubits) re im
    let counts := terminalCounters (2^request.qubits)
      ((schedule.filter fun s => sourceTerminalActive s request.shots).map choose)
    let cap := sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit
    let packed := terminalPacked counts cap
    let reply := terminalMetadataReply cap sourceEntryLimit request.shots
      (sourceTerminalMetadata packed.2 packed.1.length)
    let expected := (List.range request.shots).map winner
    let canonical := denseRows 0 (TerminalHistogram.counts (2^request.qubits) expected)
    if canonical.length ≤ sourceEntryLimit then
      reply = .ok canonical.length ∧
      let observed := terminalObserved checksum request (terminalRows packed)
      (dense (2^request.qubits) observed).sum = request.shots ∧
      ∀ k, publicCount (2^request.qubits) observed k =
        if expected.count k = 0 then none else some (expected.count k)
    else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit) := by
  dsimp only
  let choose := fun s => selected r log seed s (2^request.qubits) re im
  have same (s : Nat) (active : s < request.shots) : choose s = winner s :=
    selected_key r log seed s _ re im (budgets s) (winner s) zero (valid s active)
  have hist : (List.range request.shots).map choose = (List.range request.shots).map winner :=
    List.map_congr_left fun s active => same s (List.mem_range.mp active)
  have inRange (s : Nat) (active : s < request.shots) : choose s < 2^request.qubits :=
    same s active ▸ (valid s active).inside
  have result := terminal_selected_result checksum request schedule choose covered inRange
    positive limit width
  dsimp only at result
  rw [hist] at result
  exact result


-- A comparator-side reference winner is given by the independent minimum
-- law, not by a presumed equality with the key consumed by compaction.
theorem public_finite_counts (r log : ℚ → ℚ) (seed : Lane) (request : Metadata) (checksum : Checksum)
    (schedule : List Nat) (re im : Nat → ℚ) (winner : Nat → Nat)
    (covered : (schedule.filter fun s => sourceTerminalActive s request.shots).Perm
      (List.range request.shots))
    (positive : 0 < request.shots) (limit : request.shots < 2^32) (width : request.qubits ≤ 32)
    (valid : ∀ s < request.shots,
      finiteMinimum (representedMass r re im) (representedScore r log seed s re im)
        (List.range (2^request.qubits)) (winner s)) :
    let choose := fun s => selected r log seed s (2^request.qubits) re im
    let counts := terminalCounters (2^request.qubits)
      ((schedule.filter fun s => sourceTerminalActive s request.shots).map choose)
    let cap := sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit
    let packed := terminalPacked counts cap
    let reply := terminalMetadataReply cap sourceEntryLimit request.shots
      (sourceTerminalMetadata packed.2 packed.1.length)
    let expected := (List.range request.shots).map winner
    let canonical := denseRows 0 (TerminalHistogram.counts (2^request.qubits) expected)
    if canonical.length ≤ sourceEntryLimit then
      reply = .ok canonical.length ∧
      let observed := terminalObserved checksum request (terminalRows packed)
      (dense (2^request.qubits) observed).sum = request.shots ∧
      ∀ k, publicCount (2^request.qubits) observed k =
        if expected.count k = 0 then none else some (expected.count k)
    else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit) := by
  dsimp only
  let choose := fun s => selected r log seed s (2^request.qubits) re im
  have same (s : Nat) (active : s < request.shots) : choose s = winner s := by
    have candidate := valid s active
    rcases represented_selected r log seed s (2^request.qubits) re im with actual | fallback
    · exact minimum_unique _ _ _ _ _ actual candidate
    · exact False.elim (fallback.1 _ (List.mem_range.mp candidate.1) candidate.2.1)
  have hist : (List.range request.shots).map choose = (List.range request.shots).map winner :=
    List.map_congr_left fun s active => same s (List.mem_range.mp active)
  have inRange (s : Nat) (active : s < request.shots) : choose s < 2^request.qubits :=
    same s active ▸ List.mem_range.mp (valid s active).1
  have result := terminal_selected_result checksum request schedule choose covered inRange
    positive limit width
  dsimp only at result
  rw [hist] at result
  exact result


end
end MetalTerminalScore
