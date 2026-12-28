import Pair.ScalarAngle

namespace PauliAngle

open ScalarAngle

def minusI : Rat × Rat := (0, -1)

def add (u v : Rat × Rat) : Rat × Rat := (u.1 + v.1, u.2 + v.2)

-- One paired amplitude receives the adjacent original amplitude times its
-- Pauli phase and -i sin(theta/2). The other uses the conjugate phase.
def mix (c s : Rat) (a b p : Rat × Rat) : Rat × Rat :=
  add (scale c a) (scale s (phaseMul minusI (phaseMul p b)))

theorem paired_norm (c s : Rat) (a b p : Rat × Rat)
    (unit : normSquared p = 1) :
    normSquared (mix c s a b (p.1, -p.2)) + normSquared (mix c s b a p) =
      (c*c + s*s) * (normSquared a + normSquared b) := by
  obtain ⟨ar, ai⟩ := a
  obtain ⟨br, bi⟩ := b
  obtain ⟨pr, pi⟩ := p
  simp only [normSquared, mix, add, scale, phaseMul, minusI] at *
  grind

-- Component error for a sum/difference in the pair update. Input component
-- magnitudes, coefficient errors and arithmetic rounding error are explicit
-- assumptions, not claims about the standard library's argument reduction.
theorem component_error {c s c' s' x y e₁ e₂ r actual : Rat}
    (cx : close c' c e₁) (sx : close s' s e₂)
    (hc : -1 ≤ c' ∧ c' ≤ 1) (hs : -1 ≤ s' ∧ s' ≤ 1)
    (hx : -1 ≤ x ∧ x ≤ 1) (hy : -1 ≤ y ∧ y ≤ 1)
    (arithmetic : close actual (c'*x-s'*y) r) :
    close actual (c*x-s*y) (e₁+e₂+r) := by
  have first : close (c'*x) (c*x) e₁ := by
    have h := real_product_error hc hx cx (show close x x 0 by unfold close; grind)
    unfold close at h ⊢
    grind
  have second : close (s'*y) (s*y) e₂ := by
    have h := real_product_error hs hy sx (show close y y 0 by unfold close; grind)
    unfold close at h ⊢
    grind
  exact combine_product_errors first second arithmetic

/-- info: 'PauliAngle.paired_norm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms paired_norm
/-- info: 'PauliAngle.component_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms component_error

end PauliAngle
