namespace CDF

-- Exact unnormalised masses in common integer units.
def select : List Nat → Nat → Nat
  | [], _ => 0
  | w :: ws, t => if t < w then 0 else (select ws (t - w)).succ

theorem in_range (ws : List Nat) (t : Nat) :
    select ws t < ws.length ↔ t < ws.sum := by
  induction ws generalizing t with
  | nil => simp
  | cons w ws ih =>
    simp only [select, List.length_cons, List.sum_cons]
    split
    · omega
    · rw [Nat.succ_lt_succ_iff, ih]; omega

theorem interval (pre : List Nat) (w : Nat) (post : List Nat) (t : Nat) :
    select (pre ++ w :: post) t = pre.length ↔ pre.sum ≤ t ∧ t < pre.sum + w := by
  induction pre generalizing t with
  | nil =>
    simp only [List.nil_append, select, List.length_nil, List.sum_nil]
    split <;> omega
  | cons x xs ih =>
    simp only [List.cons_append, List.length_cons, List.sum_cons, select]
    split
    · omega
    · rw [Nat.succ.injEq, ih]; omega

theorem scale_sum (d : Nat) (ws : List Nat) :
    (ws.map (d * ·)).sum = d * ws.sum := by
  induction ws <;> simp_all [Nat.mul_add]

theorem weighted (pre : List Nat) (w : Nat) (post : List Nat) (q d : Nat) :
    let ws := pre ++ w :: post
    select (ws.map (d * ·)) (q * ws.sum) = pre.length ↔
      d * pre.sum ≤ q * ws.sum ∧ q * ws.sum < d * (pre.sum + w) := by
  dsimp
  rw [List.map_append, List.map_cons, ← List.length_map (f := (d * ·)) (as := pre),
    interval, scale_sum, Nat.mul_add]

theorem weighted_in_range (ws : List Nat) (q d : Nat) (h : q < d) (m : 0 < ws.sum) :
    select (ws.map (d * ·)) (q * ws.sum) < ws.length := by
  rw [← List.length_map (f := (d * ·)) (as := ws), in_range, scale_sum]
  exact Nat.mul_lt_mul_of_pos_right h m

#print axioms weighted
#print axioms weighted_in_range
end CDF
namespace CDF
def ceilDiv (n s : Nat) : Nat := (n + s - 1) / s

theorem tick_lt_ceil {q n s : Nat} (hs : 0 < s) :
    q < ceilDiv n s ↔ q * s < n := by
  unfold ceilDiv
  rw [← Nat.succ_le_iff, Nat.le_div_iff_mul_le hs, Nat.succ_mul]
  omega

theorem grid_interval {q a b s : Nat} (hs : 0 < s) :
    a ≤ q * s ∧ q * s < b ↔ ceilDiv a s ≤ q ∧ q < ceilDiv b s := by
  simp only [← Nat.not_lt (a := q * s) (b := a), ← Nat.not_lt (a := q) (b := ceilDiv a s), tick_lt_ceil hs]

-- The interval is in bijection with ticks numbered 0 through count-1.
theorem grid_interval_numbered {j a b s : Nat} (hs : 0 < s) :
    a ≤ (j + ceilDiv a s) * s ∧ (j + ceilDiv a s) * s < b ↔
      j < ceilDiv b s - ceilDiv a s := by
  rw [grid_interval hs]
  omega

theorem ceil_grid_error {x s : Nat} (hs : 0 < s) :
    x ≤ ceilDiv x s * s ∧ ceilDiv x s * s < x + s := by
  constructor
  · exact Nat.not_lt.mp (fun h => (Nat.lt_irrefl _) ((tick_lt_ceil hs).2 h))
  · unfold ceilDiv
    have h : (x + s - 1) / s * s ≤ x + s - 1 := Nat.div_mul_le_self _ _
    omega

-- In q/d sampling, a and b are d times the cumulative endpoints and s is total.
-- The exact discrete mass differs by < 1/d from its continuous counterpart.
theorem grid_count_error {a b s : Nat} (hs : 0 < s) (hab : a ≤ b) :
    let mass := b-a
    let count := ceilDiv b s - ceilDiv a s
    count * s < mass + s ∧ mass < count * s + s := by
  dsimp
  rw [Nat.sub_mul]
  obtain ⟨ha₁,ha₂⟩ := ceil_grid_error (x := a) hs
  obtain ⟨hb₁,hb₂⟩ := ceil_grid_error (x := b) hs
  have hab' : ceilDiv a s ≤ ceilDiv b s := by
    unfold ceilDiv
    apply Nat.div_le_div_right
    omega
  have h := Nat.mul_le_mul_right s hab'
  omega

#print axioms grid_count_error
end CDF
namespace MeasurementRoundoff

-- All exact and rounded quantities here are written in one common dyadic unit.
-- Errors are signed. Bounds are integer counts of that unit.
def within (x y e : Int) : Prop := y - e ≤ x ∧ x ≤ y + e

-- Conservative lower+upper bounds are accumulated in execution order;
-- preceding mass is calculated separately in exact arithmetic.
theorem residual_bound {r t preceding newPrefix w next eo es : Int}
    (hr : within r (t-preceding) eo) (hsub : within next (r-w) es)
    (hp : newPrefix = preceding+w) :
    within next (t-newPrefix) (eo+es) := by
  unfold within at *
  omega

theorem comparison_agrees {r t preceding w e : Int}
    (hr : within r (t-preceding) e)
    (margin : t < preceding+w-e ∨ preceding+w+e ≤ t) :
    (r < w ↔ t < preceding+w) := by
  unfold within at hr
  omega

-- One Neumaier update in either magnitude branch (roles of x and y symmetric).
-- e1/e2: rounded local correction; e3: rounded addition into the correction.
-- The principal rounding error in next cancels; a final correction add is separate.
theorem compensated_step {x y c next after e1 e2 e3 : Int}
    (ha : within after (c+((x-next)+y)) (e1+e2+e3)) :
    within (next+after) ((x+c)+y) (e1+e2+e3) := by
  unfold within at *
  omega

theorem correction_bound {x y c next a d after ea ed ec : Int}
    (ha : within a (x-next) ea)
    (hd : within d (a+y) ed)
    (hc : within after (c+d) ec) :
    within (next+after) ((x+c)+y) (ea+ed+ec) := by
  unfold within at *
  omega


-- Floating sqrt never appears in the CDF recurrence. Encode the rational draw
-- q/d exactly by multiplying both sides of each bound by d.
theorem initial_threshold {machine mean exactSum q d E eta : Int}
    (hq : 0 ≤ q) (hqd : q ≤ d)
    (hSum : within mean exactSum E)
    (hMul : within (d*machine) (q*mean) eta) :
    within (d*machine) (q*exactSum) (d*E+eta) := by
  obtain ⟨hlo,hhi⟩ := hSum
  have he : 0 ≤ E := by omega
  have qa := Int.mul_le_mul_of_nonneg_left hlo hq
  have qb := Int.mul_le_mul_of_nonneg_left hhi hq
  have qE := Int.mul_le_mul_of_nonneg_right hqd he
  rw [Int.mul_sub] at qa
  rw [Int.mul_add] at qb
  unfold within at *
  omega

-- A successful, independently checked rounded subtraction is enough to extend
-- a proof to the next candidate. Termination and the final fallback are separate.
theorem cdf_step {threshold exactTotal q d P w E : Int}
    (r : within (d*threshold) (q*exactTotal-d*P) E)
    (outside : q*exactTotal < d*P+d*w-E ∨ d*P+d*w+E ≤ q*exactTotal)
    (scale : 0 < d) :
    (threshold < w ↔ q*exactTotal < d*(P+w)) := by
  have hscaled : threshold < w ↔ d*threshold < d*w := by
    rw [Int.mul_lt_mul_left scale]
  rw [hscaled, Int.mul_add]
  simpa [Int.add_assoc] using
    (@comparison_agrees (d*threshold) (q*exactTotal) (d*P) (d*w) E r outside)


def firstExceed (round : Int → Int) : List Int → Int → Option Nat
  | [], _ => none
  | w::ws, t => if w > 0 ∧ t < w then some 0
                  else (firstExceed round ws (round (t-w))).map Nat.succ

def stableMargins (step : Int) : List Int → Int → Int → Prop
  | [], _, _ => True
  | w::ws, t, e =>
      (w > 0 → t < w-e ∨ w+e ≤ t) ∧
      stableMargins step ws (t-w) (e+step)
theorem firstExceed_refines {round : Int → Int} (step : Int)
    (roundErr : ∀ x, within (round x) x step)
    (weights : List Int) {exact computed err : Int}
    (h : within computed exact err) (away : stableMargins step weights exact err) :
    firstExceed round weights computed = firstExceed id weights exact := by
  induction weights generalizing computed exact err with
  | nil => rfl
  | cons w ws ih =>
    rcases away with ⟨hmargin, htail⟩
    have compares :
        (w > 0 ∧ computed < w) ↔ (w > 0 ∧ exact < w) := by
      by_cases hw : w > 0
      · simp only [hw, true_and]
        simpa using (comparison_agrees (preceding := 0) (by simpa using h) (by simpa using hmargin hw))
      · simp [hw]
    simp only [firstExceed, compares, id_eq]
    split
    · rfl
    · exact congrArg (Option.map Nat.succ)
          (ih (by simpa using (residual_bound (preceding := 0) (by simpa using h) (roundErr (computed-w)) (show w = 0+w by simp))) htail)

#print axioms firstExceed_refines

#print axioms cdf_step
#print axioms comparison_agrees
#print axioms correction_bound
end MeasurementRoundoff
namespace MeasurementProjection

-- Each label is the measurement outcome assigned by basis indexing.
-- Projection kills the other labels; it is independent of the scale.
def project {α : Type} (zero : α) (outcome : Nat) (basis : List (Nat × α)) : List (Nat × α) :=
  basis.map (fun (label, value) => (label, if label = outcome then value else zero))

def scale {α : Type} (multiply : α → α) (basis : List (Nat × α)) : List (Nat × α) :=
  basis.map (fun (label, value) => (label, multiply value))

def mass {α : Type} (weight : α → Nat) (outcome : Nat) (basis : List (Nat × α)) : Nat :=
  (basis.map (fun (label, value) => if label = outcome then weight value else 0)).sum

theorem project_idempotent {α : Type} (zero : α) (k : Nat) (basis : List (Nat × α)) :
    project zero k (project zero k basis) = project zero k basis := by
  induction basis with
  | nil => rfl
  | cons a bs ih =>
    obtain ⟨label,value⟩ := a
    by_cases h : label = k <;> simp [project, h] at * <;> exact ih

theorem projected_mass {α : Type} (zero : α) (weight : α → Nat) (hz : weight zero = 0)
    (basis : List (Nat × α)) (selected queried : Nat) :
    mass weight queried (project zero selected basis) =
      (if queried = selected then mass weight queried basis else 0) := by
  induction basis with
  | nil => simp [mass, project]
  | cons a bs ih =>
    obtain ⟨label,value⟩ := a
    by_cases he : queried = selected
    · subst queried
      by_cases h : label = selected <;> simp [project, mass, h] at * <;> omega
    · by_cases hq : label = queried
      · subst label
        simp [project,mass,he,hz] at *
        exact ih
      · simp [project,mass,hq,he] at *
        exact ih

-- A rescaling that preserves exactly which elements have zero mass cannot create
-- another outcome, nor erase all mass for a previously positive outcome.
theorem rescale_preserves_support {α : Type} (weight : α → Nat) (multiply : α → α)
    (hm : ∀ value, weight (multiply value) = 0 ↔ weight value = 0)
    (basis : List (Nat × α)) (k : Nat) :
    mass weight k (scale multiply basis) = 0 ↔ mass weight k basis = 0 := by
  induction basis with
  | nil => rfl
  | cons a bs ih =>
    obtain ⟨label,value⟩ := a
    by_cases h : label = k <;> simp [mass, scale, h, Nat.add_eq_zero_iff, hm] at *
    · intro _; exact ih
    · exact ih

theorem unique_support_after_projection {α : Type} (zero : α) (weight : α → Nat)
    (multiply : α → α) (hz : weight zero = 0)
    (hm : ∀ value, weight (multiply value) = 0 ↔ weight value = 0)
    (basis : List (Nat × α)) {k j : Nat} (hk : 0 < mass weight k basis) :
    0 < mass weight j (scale multiply (project zero k basis)) ↔ j = k := by
  rw [Nat.pos_iff_ne_zero, show mass weight j (scale multiply (project zero k basis)) ≠ 0 ↔
      mass weight j (project zero k basis) ≠ 0 from
      not_congr (rescale_preserves_support weight multiply hm _ j),
      projected_mass zero weight hz basis k j]
  by_cases h : j=k
  · cases h
    simp [Nat.ne_of_gt hk]
  · simp [h]

#print axioms unique_support_after_projection
end MeasurementProjection
