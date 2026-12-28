namespace QuriPhase

def near (x y e : Rat) : Prop := -e ≤ x - y ∧ x - y ≤ e

theorem chain {x y z a b : Rat} (h : near x y a) (k : near y z b) :
    near x z (a+b) := by unfold near at *; grind

private theorem scaled {x u e : Rat} (h : near x 0 e) (unit : near u 0 1) :
    near (x*u) 0 e := by
  unfold near at *
  by_cases hx : 0 ≤ x
  · have lo := Rat.mul_le_mul_of_nonneg_left (show -1 ≤ u by grind) hx
    have hi := Rat.mul_le_mul_of_nonneg_left (show u ≤ 1 by grind) hx
    grind
  · have lo := Rat.mul_le_mul_of_nonneg_left (show -1 ≤ u by grind) (show 0 ≤ -x by grind)
    have hi := Rat.mul_le_mul_of_nonneg_left (show u ≤ 1 by grind) (show 0 ≤ -x by grind)
    grind

theorem accepted {m : Rat} (guard : near m 1 sourceTolerance) :
    1/2 ≤ m ∧ m ≤ 3/2 := by
  have : sourceTolerance ≤ 1/2 := by unfold sourceTolerance; grind
  unfold near at *
  grind

theorem normalization {m r u x d a : Rat}
    (guard : near m 1 sourceTolerance) (radius : near r m d)
    (unit : near u 0 1) (input : near x (r*u) a) :
    near (sourceQuotient x m) u (2*(a+d)) := by
  have half := (accepted guard).1
  have pos : 0 < m := by grind
  have shift := scaled (x := r-m) (e := d) (by unfold near at *; grind) unit
  unfold sourceQuotient
  have undo : x / m * m = x := Rat.div_mul_cancel (by grind)
  unfold near at *
  have scale := Rat.mul_le_mul_of_nonneg_left half (show 0 ≤ 2*(a+d) by grind)
  constructor
  · apply Rat.le_of_mul_le_mul_right _ pos
    grind
  · apply Rat.le_of_mul_le_mul_right _ pos
    grind

def halfGap (bits : Nat) : Rat := 1 / (2^bits : Rat)
def castCost (narrow : Bool) : Rat := if narrow then halfGap 24 else 0

/-- A finite rounding between consecutive floats is no worse than the nearer
    endpoint. This also covers ties and gradual underflow. -/
def nearest (x y gap : Rat) : Prop :=
  ∃ lo hi, lo ≤ x ∧ x ≤ hi ∧ hi - lo ≤ 2*gap ∧
    near y x (x-lo) ∧ near y x (hi-x)

theorem half_spacing {x y gap : Rat} (round : nearest x y gap) : near y x gap := by
  obtain ⟨lo, hi, _, _, _, l, h⟩ := round
  unfold near at *
  grind

theorem original {m r u x d a : Rat}
    (guard : near m 1 sourceTolerance) (radius : near r m d)
    (unit : near u 0 1) (input : near x (r*u) a) :
    near x u (a+(d+sourceTolerance)) := by
  have displacement := chain radius guard
  have h := scaled (x := r-1) (e := d+sourceTolerance) (by unfold near at *; grind) unit
  apply chain input
  unfold near at *
  grind

theorem permutation {m r u x q d a : Rat} (narrow : Bool) (cast : Rat → Rat)
    (guard : near m 1 sourceTolerance) (radius : near r m d)
    (unit : near u 0 1) (input : near x (r*u) a)
    (division : nearest (sourceQuotient x m) q (halfGap 53))
    (store : narrow = true → nearest q (cast q) (halfGap 24)) :
    near (sourceStore narrow cast q) u (castCost narrow + (halfGap 53 + 2*(a+d))) := by
  have h := chain (half_spacing division) (normalization guard radius unit input)
  cases narrow
  · simpa [sourceStore, castCost, Rat.zero_add] using h
  · exact chain (half_spacing (store rfl)) h

theorem global_phase {angle ref e : Rat} (expLane cast : Rat → Rat) (narrow : Bool)
    (lib : near (expLane angle) ref e)
    (store : narrow = true → nearest (expLane angle) (cast (expLane angle)) (halfGap 24)) :
    let (a,b,c,d) := sourceDiagonal expLane angle
    b = 0 ∧ c = 0 ∧ ∀ lane ∈ [a,d],
      near (sourceStore narrow cast lane) ref (castCost narrow + e) := by
  simp only [sourceDiagonal, List.mem_cons, List.not_mem_nil, or_false, or_self, true_and]
  intro lane eq
  subst lane
  cases narrow
  · simpa [sourceStore, castCost, Rat.zero_add] using lib
  · exact chain (half_spacing (store rfl)) lib

/-- A real or imaginary row of a complex product. For a real output the
    second input is the negated imaginary component. -/
theorem phase_row {a b re im x y out e localError : Rat}
    (first : near a re e) (second : near b im e)
    (xBound : near x 0 1) (yBound : near y 0 1)
    (ops : near out (x*a+y*b) localError) :
    near out (x*re+y*im) (localError+2*e) := by
  have left := scaled (x := a-re) (e := e) (by unfold near at *; grind) xBound
  have right := scaled (x := b-im) (e := e) (by unfold near at *; grind) yBound
  unfold near at *
  grind

#print axioms QuriPhase.phase_row
#print axioms QuriPhase.accepted
#print axioms QuriPhase.original
#print axioms QuriPhase.permutation
#print axioms QuriPhase.global_phase
end QuriPhase
