import Std

namespace BranchRoundoff

-- Signed intervals avoid assuming relative error at zero or at a subnormal.
def Within (actual ideal radius : Rat) : Prop :=
  ideal - radius ≤ actual ∧ actual ≤ ideal + radius

theorem add_error {a b x y dx dy add e : Rat}
    (ha : Within a x dx) (hb : Within b y dy)
    (rounded : Within add (a + b) e) :
    Within add (x + y) (dx + dy + e) := by
  unfold Within at *
  grind

theorem fixed_draw_error {total actualTotal threshold draw massError roundError : Rat}
    (lo : 0 ≤ draw)
    (totalBound : Within actualTotal total massError)
    (rounded : Within threshold (draw * actualTotal) roundError) :
    Within threshold (draw * total) (draw * massError + roundError) := by
  unfold Within at *
  obtain ⟨hl, hr⟩ := totalBound
  have l := Rat.mul_le_mul_of_nonneg_left (c := draw) hl lo
  have r := Rat.mul_le_mul_of_nonneg_left (c := draw) hr lo
  have le : draw * (total - massError) = draw * total - draw * massError := by grind
  have re : draw * (total + massError) = draw * total + draw * massError := by grind
  rw [le] at l
  rw [re] at r
  grind

-- prefix is the exact partial sum up to the current branch. On Metal the
-- machine score is accumulatedPrefix-threshold; on CPU/CUDA it is the
-- current weight minus the *rounded* residual. Different residual radii
-- can be supplied for the two implementations.
theorem score_error {actual ideal observedPrefix exactPrefix observedThreshold exactThreshold
    prefixError thresholdError scanError : Rat}
    (prefixBound : Within observedPrefix exactPrefix prefixError)
    (threshold : Within observedThreshold exactThreshold thresholdError)
    (scan : Within actual (observedPrefix - observedThreshold) scanError)
    (spec : ideal = exactPrefix - exactThreshold) :
    Within actual ideal (prefixError + thresholdError + scanError) := by
  unfold Within at *
  grind

theorem selected_safe {a p z d ep ez : Rat}
    (weight : Within a p ep) (score : Within z d ez)
    (positive : ep < p) (interior : ez < d) :
    0 < a ∧ 0 < z := by
  unfold Within at *
  grind

theorem passed_safe {z d e : Rat}
    (score : Within z d e) (outside : d < -e) :
    ¬ 0 < z := by
  unfold Within at *
  grind

-- The index of the first strictly crossing, positive stored bin.
def firstCrossing : List (Rat × Rat) → Option Nat
  | [] => none
  | (mass, score) :: tail =>
    if 0 < mass ∧ 0 < score then some 0
    else (firstCrossing tail).map Nat.succ

theorem first_safe (earlier later : List (Rat × Rat)) (chosen : Rat × Rat)
    (pass : ∀ v ∈ earlier, ¬ 0 < v.2) (hit : 0 < chosen.1 ∧ 0 < chosen.2) :
    firstCrossing (earlier ++ chosen :: later) = some earlier.length := by
  induction earlier with
  | nil =>
    cases chosen
    simp_all [firstCrossing]
  | cons x xs ih =>
    obtain ⟨mass, score⟩ := x
    have no := pass (mass, score) (by simp)
    have rest := ih (fun v hv => pass v (by simp [hv]))
    simp [firstCrossing, no, rest]

theorem margin_select (earlier later : List (Rat × Rat)) (chosen : Rat × Rat)
    (before : ∀ v ∈ earlier, ∃ ideal radius, Within v.2 ideal radius ∧ ideal < -radius)
    (p score massRadius scoreRadius : Rat)
    (mass : Within chosen.1 p massRadius) (gap : Within chosen.2 score scoreRadius)
    (nonzero : massRadius < p) (inside : scoreRadius < score) :
    firstCrossing (earlier ++ chosen :: later) = some earlier.length := by
  apply first_safe
  · intro v hv
    obtain ⟨_, _, bounded, outside⟩ := before v hv
    exact passed_safe bounded outside
  · exact selected_safe mass gap nonzero inside

-- Each independent leaf or reduction step contributes an absolute error.
-- The supplied tree sum uses non-aliasing, correctly ordered device reads.
inductive Reduction where
  | leaf (actual ideal error : Rat)
  | add (left right : Reduction) (actual error : Rat)

def Reduction.actual : Reduction → Rat
  | .leaf actual _ _ | .add _ _ actual _ => actual

def Reduction.ideal : Reduction → Rat
  | .leaf _ ideal _ => ideal
  | .add l r _ _ => l.ideal + r.ideal

def Reduction.radius : Reduction → Rat
  | .leaf _ _ error => error
  | .add l r _ error => l.radius + r.radius + error

def Reduction.valid : Reduction → Prop
  | .leaf actual ideal error => Within actual ideal error
  | .add l r actual error => l.valid ∧ r.valid ∧ Within actual (l.actual + r.actual) error

theorem reduction_error (t : Reduction) (bounds : t.valid) :
    Within t.actual t.ideal t.radius := by
  induction t with
  | leaf => exact bounds
  | add l r actual error ihl ihr =>
    obtain ⟨hl, hr, ha⟩ := bounds
    exact add_error (ihl hl) (ihr hr) ha


-- Absolute squared-component error, allowing either sign and zero. The
-- addition and square themselves can have separate rounded residuals.
theorem square_error {actual ideal rounded d magnitude residual : Rat}
    (nonnegative : 0 ≤ d)
    (component : Within actual ideal d)
    (size : Within (actual + ideal) 0 magnitude)
    (rounding : Within rounded (actual * actual) residual) :
    Within rounded (ideal * ideal) (d * magnitude + residual) := by
  unfold Within at *
  let x := actual - ideal
  let y := actual + ideal
  have hx : -d ≤ x ∧ x ≤ d := by dsimp [x]; grind
  have hy : -magnitude ≤ y ∧ y ≤ magnitude := by dsimp [y]; grind
  have factor : actual * actual - ideal * ideal = x * y := by dsimp [x, y]; grind
  suffices bound : -(d * magnitude) ≤ x * y ∧ x * y ≤ d * magnitude from by grind
  by_cases pos : 0 ≤ y
  · have lo := Rat.mul_le_mul_of_nonneg_right (c := y) hx.1 pos
    have hi := Rat.mul_le_mul_of_nonneg_right (c := y) hx.2 pos
    have upper := Rat.mul_le_mul_of_nonneg_left (c := d) hy.2 nonnegative
    grind
  · have pos' : 0 ≤ -y := by grind
    have lo := Rat.mul_le_mul_of_nonneg_right (c := -y) hx.1 pos'
    have hi := Rat.mul_le_mul_of_nonneg_right (c := -y) hx.2 pos'
    have lower : -y ≤ magnitude := by grind
    have upper := Rat.mul_le_mul_of_nonneg_left (c := d) lower nonnegative
    grind

theorem source_leaf_error (mul add : Rat → Rat → Rat) (r i idealR idealI er ei ea : Rat)
    (realSquare : Within (mul r r) idealR er)
    (imagSquare : Within (mul i i) idealI ei)
    (rounded : Within (add (mul r r) (mul i i)) (mul r r + mul i i) ea) :
    Within (NativeBranchMass.leaf mul add r i) (idealR + idealI) (er + ei + ea) :=
  add_error realSquare imagSquare rounded

theorem source_pair_error (add : Rat → Rat → Rat) (current : Nat → Rat) (pos stride : Nat)
    (left right el er ea : Rat)
    (hl : Within (current pos) left el)
    (hr : Within (current (pos + stride)) right er)
    (rounded : Within (add (current pos) (current (pos + stride)))
      (current pos + current (pos + stride)) ea) :
    Within (NativeBranchMass.pair add current pos stride) (left + right) (el + er + ea) :=
  add_error hl hr rounded

-- Compare the selected norm (fresh in CPU/Metal, saved in CUDA) to the
-- mass of the scratch actually being committed. No identical reapplication
-- or exact sqrt/cast is implicit; the caller supplies both error margins.
theorem scale_mass_error {scratchMass divisor scaleSquare stored idealRounding err eScale : Rat}
    (nonnegative : 0 ≤ scaleSquare)
    (mass : Within scratchMass divisor err)
    (scale : Within (divisor * scaleSquare) 1 eScale)
    (store : Within stored (scratchMass * scaleSquare) idealRounding) :
    Within stored 1 (err * scaleSquare + eScale + idealRounding) := by
  unfold Within at *
  obtain ⟨lo, hi⟩ := mass
  have l := Rat.mul_le_mul_of_nonneg_right (c := scaleSquare) lo nonnegative
  have h := Rat.mul_le_mul_of_nonneg_right (c := scaleSquare) hi nonnegative
  have dl : (divisor - err) * scaleSquare = divisor * scaleSquare - err * scaleSquare := by grind
  have dh : (divisor + err) * scaleSquare = divisor * scaleSquare + err * scaleSquare := by grind
  rw [dl] at l
  rw [dh] at h
  grind

#print axioms first_safe
#print axioms fixed_draw_error
#print axioms score_error

end BranchRoundoff
