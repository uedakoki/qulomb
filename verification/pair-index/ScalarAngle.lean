import Std

namespace ScalarAngle

def phaseMul (a b : Rat × Rat) : Rat × Rat :=
  (a.1 * b.1 - a.2 * b.2, a.2 * b.1 + a.1 * b.2)

def normSquared (z : Rat × Rat) : Rat := z.1 * z.1 + z.2 * z.2

-- Exact polynomial identities; actual sine/cosine values need a separate bridge.
theorem phase_product_norm (a b : Rat × Rat) :
    normSquared (phaseMul a b) = normSquared a * normSquared b := by
  obtain ⟨ar, ai⟩ := a
  obtain ⟨br, bi⟩ := b
  simp only [normSquared, phaseMul]
  grind

-- Compute the columns as [c, s*p] and [-s*l, c*(p*l)], where c,s are
-- cos/sin of theta/2 and p,l are the separate unit phases.
def scale (x : Rat) (z : Rat × Rat) : Rat × Rat := (x*z.1, x*z.2)
def inner (a b : Rat × Rat) : Rat × Rat := phaseMul (a.1, -a.2) b

theorem phase_columns_first (c s : Rat) (p : Rat × Rat) :
    normSquared (c, 0) + normSquared (scale s p) =
      c*c + s*s*normSquared p := by
  obtain ⟨pr, pi⟩ := p
  simp only [normSquared, scale]
  grind

theorem phase_columns_second (c s : Rat) (p l : Rat × Rat) :
    normSquared (scale (-s) l) + normSquared (scale c (phaseMul p l)) =
      (s*s + c*c*normSquared p)*normSquared l := by
  obtain ⟨pr, pi⟩ := p
  obtain ⟨lr, li⟩ := l
  simp only [normSquared, scale, phaseMul]
  grind

theorem phase_columns_orthogonality (c s : Rat) (p l : Rat × Rat) :
    let a := inner (c, 0) (scale (-s) l)
    let b := inner (scale s p) (scale c (phaseMul p l))
    (a.1+b.1, a.2+b.2) = scale (c*s*(normSquared p-1)) l := by
  obtain ⟨pr, pi⟩ := p
  obtain ⟨lr, li⟩ := l
  simp only [inner, phaseMul, normSquared, scale]
  congr 1 <;> grind


def close (a b e : Rat) : Prop := b-e ≤ a ∧ a ≤ b+e

theorem times_bounded {x c e : Rat} (hx : -e ≤ x ∧ x ≤ e)
    (hc : -1 ≤ c ∧ c ≤ 1) (he : 0 ≤ e) : -e ≤ c*x ∧ c*x ≤ e := by
  by_cases h : 0 ≤ c
  · have a := Rat.mul_le_mul_of_nonneg_left hx.1 h
    have b := Rat.mul_le_mul_of_nonneg_left hx.2 h
    have d := Rat.mul_le_mul_of_nonneg_right hc.2 he
    grind
  · have h' : 0 ≤ -c := by grind
    have a := Rat.mul_le_mul_of_nonneg_left hx.1 h'
    have b := Rat.mul_le_mul_of_nonneg_left hx.2 h'
    have d := Rat.mul_le_mul_of_nonneg_right (show -c ≤ 1 by grind) he
    grind

theorem real_product_error {u v a b e f : Rat}
    (hu : -1 ≤ u ∧ u ≤ 1) (hb : -1 ≤ b ∧ b ≤ 1)
    (ha : close u a e) (hv : close v b f) :
    close (u*v) (a*b) (e+f) := by
  unfold close at *
  have h₁ := times_bounded (x := v-b) (e := f)
       (by grind : -f ≤ v-b ∧ v-b ≤ f) hu (by grind)
  have h₂ := times_bounded (x := u-a) (e := e)
       (by grind : -e ≤ u-a ∧ u-a ≤ e) hb (by grind)
  grind

theorem combine_product_errors {p q x y actual ep eqp eta : Rat}
    (hp : close p x ep) (hq : close q y eqp)
    (he : close actual (p-q) eta) :
    close actual (x-y) (ep+eqp+eta) := by
  unfold close at *
  grind

#print axioms real_product_error


theorem phase_scaled_columns_unitary {c s : Rat} {p l : Rat × Rat}
    (rotation : c*c+s*s=1) (pUnit : normSquared p=1) (lUnit : normSquared l=1) :
    let left := ((c, 0), scale s p)
    let right := (scale (-s) l, scale c (phaseMul p l))
    let firstInner := inner left.1 right.1
    let secondInner := inner left.2 right.2
    normSquared left.1 + normSquared left.2 = 1 ∧
      normSquared right.1 + normSquared right.2 = 1 ∧
      (firstInner.1 + secondInner.1, firstInner.2 + secondInner.2) = (0, 0) := by
  dsimp
  refine ⟨?_,?_,?_⟩
  · rw [phase_columns_first, pUnit]
    grind
  · rw [phase_columns_second, pUnit, lUnit]
    grind
  · have h := phase_columns_orthogonality c s p l
    simp only [pUnit] at h
    rw [h]
    simp [scale] <;> grind

#print axioms phase_scaled_columns_unitary

#print axioms phase_product_norm
#print axioms phase_columns_orthogonality

-- Separate errors in the coefficient and incoming state. M bounds the
-- approximate input component, not the exact unitary state.
theorem coefficient_action_product_error {k k' x x' dc dx M : Rat}
    (coef : close k' k dc) (input : close x' x dx)
    (bounded : -1 ≤ k ∧ k ≤ 1) (magnitude : -M ≤ x' ∧ x' ≤ M) :
    close (k' * x') (k * x) (dc * M + dx) := by
  have nonneg : 0 ≤ M := by grind
  have reverse : -dc ≤ k' - k ∧ k' - k ≤ dc := by unfold close at coef; grind
  have hx : -dx ≤ x' - x ∧ x' - x ≤ dx := by unfold close at input; grind
  have first : -(dc * M) ≤ (k' - k) * x' ∧ (k' - k) * x' ≤ dc * M := by
    have hd : 0 ≤ dc := by grind
    by_cases sign : 0 ≤ x'
    · have vlo := Rat.mul_le_mul_of_nonneg_right reverse.1 sign
      have vhi := Rat.mul_le_mul_of_nonneg_right reverse.2 sign
      have span := Rat.mul_le_mul_of_nonneg_left magnitude.2 hd
      grind
    · have hsign : 0 ≤ -x' := by grind
      have vlo := Rat.mul_le_mul_of_nonneg_right reverse.1 hsign
      have vhi := Rat.mul_le_mul_of_nonneg_right reverse.2 hsign
      have span := Rat.mul_le_mul_of_nonneg_left (show -x' ≤ M by grind) hd
      grind
  have second := times_bounded hx bounded (show 0 ≤ dx by grind)
  unfold close
  grind

private theorem add_close {a b x y e f : Rat}
    (h : close a x e) (g : close b y f) :
    close (a + b) (x + y) (e + f) := by
  unfold close at *
  grind

-- One scalar output component has four signed products in a complex 2x2
-- action. Give the implementation its own total arithmetic rounding budget.
theorem complex_row_error {a b c d w x y z actual ec ex M r : Rat}
    (h1 : close a w (ec * M + ex)) (h2 : close b x (ec * M + ex))
    (h3 : close c y (ec * M + ex)) (h4 : close d z (ec * M + ex))
    (arithmetic : close actual (a + b + (c + d)) r) :
    close actual (w + x + (y + z)) (4 * (ec * M + ex) + r) := by
  have h := add_close (add_close h1 h2) (add_close h3 h4)
  unfold close at *
  grind

/-- info: 'ScalarAngle.coefficient_action_product_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coefficient_action_product_error
/-- info: 'ScalarAngle.complex_row_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms complex_row_error
end ScalarAngle
