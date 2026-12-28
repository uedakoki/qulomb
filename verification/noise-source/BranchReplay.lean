namespace BranchRoundoff

open NativeTrajectorySelector

def scan (sub : Rat → Rat → Rat) (threshold : Rat) (weights : List Reduction) :=
  cudaFirst sub (fun x => decide (0 < x)) (fun x y => decide (x < y))
    threshold (weights.map Reduction.actual)

-- Each miss contributes its own mass error and one rounded subtraction.
def separated (sub : Rat → Rat → Rat) (chosen : Reduction) :
    List Reduction → Rat → Rat → Rat → Prop
  | [], _, ideal, error =>
    chosen.valid ∧ chosen.radius < chosen.ideal ∧
    ideal + error < chosen.ideal - chosen.radius
  | t :: ts, actual, ideal, error =>
    t.valid ∧ t.ideal + t.radius ≤ ideal - error ∧
    ∃ e, Within (sub actual t.actual) (actual - t.actual) e ∧
      separated sub chosen ts (sub actual t.actual) (ideal - t.ideal) (error + t.radius + e)

def exactHit (earlier : List Reduction) (chosen : Reduction) (threshold : Rat) : Prop :=
  let lo := (earlier.map Reduction.ideal).sum
  lo ≤ threshold ∧ threshold < lo + chosen.ideal

theorem first_positive (sub : Rat → Rat → Rat) (chosen : Reduction)
    (earlier later : List Reduction) (actual ideal error : Rat)
    (lo : 0 ≤ ideal) (start : Within actual ideal error) (gap : separated sub chosen earlier actual ideal error) :
    scan sub actual (earlier ++ chosen :: later) = some earlier.length ∧ 0 < chosen.actual ∧
    exactHit earlier chosen ideal := by
  induction earlier generalizing actual ideal error with
  | nil =>
    obtain ⟨valid, nz, sep⟩ := gap
    have bound := reduction_error chosen valid
    unfold Within at *
    have pos : 0 < chosen.actual := by grind
    have hit : actual < chosen.actual := by grind
    refine ⟨by simp [scan, cudaFirst, pos, hit], pos, ?_⟩
    simp only [exactHit, List.map_nil, List.sum_nil]
    grind
  | cons t ts ih =>
    obtain ⟨valid, sep, e, round, rest⟩ := gap
    have bound := reduction_error t valid
    have miss : ¬ actual < t.actual := by unfold Within at *; grind
    have next : Within (sub actual t.actual) (ideal - t.ideal) (error + t.radius + e) := by
      unfold Within at *
      grind
    have lower : 0 ≤ ideal - t.ideal := by unfold Within at *; grind
    obtain ⟨hit, pos, exactHitTail⟩ := ih _ _ _ lower next rest
    refine ⟨?_, pos, ?_⟩
    unfold scan at hit ⊢
    simp only [List.map_append, List.map_cons] at hit
    simp [cudaFirst, miss, hit]
    simp only [exactHit, List.map_cons, List.sum_cons] at exactHitTail ⊢
    grind


def magnitude (x : Rat) := max x (-x)

theorem observed (actual ideal : Rat) : Within actual ideal (magnitude (actual-ideal)) := by
  unfold Within magnitude
  grind

-- Flatten the real and imaginary planes. The error is charged separately for
-- every store, so cancellation cannot make a bad per-lane bound look small.
structure Lane where
  reference : Rat
  before : Rat
  after : Rat

def mass (read : Lane → Rat) (ls : List Lane) : Rat :=
  (ls.map fun l => read l * read l).sum

def writeError (src dst : Lane → Rat) (ls : List Lane) (s : Rat) : Rat :=
  (ls.map fun l => magnitude ((dst l - src l * s) * (dst l + src l * s))).sum

theorem writes (src dst : Lane → Rat) (ls : List Lane) (s : Rat) :
    Within (mass dst ls) (mass src ls * (s*s)) (writeError src dst ls s) := by
  induction ls with
  | nil => simp [Within, mass, writeError]; grind
  | cons l rest ih =>
    have h := observed (dst l*dst l) (src l*src l*(s*s))
    have eq : dst l*dst l - src l*src l*(s*s) =
        (dst l-src l*s)*(dst l+src l*s) := by grind
    rw [eq] at h
    simp only [mass, writeError, List.map_cons, List.sum_cons] at *
    unfold Within at *
    grind

-- Split the error into the sqrt residual and the reciprocal (including
-- the coefficient cast). The exact positive square root need not be rational.
def scaleError (p root s : Rat) :=
  magnitude (p - root*root) * (s*s) + magnitude ((root*s-1)*(root*s+1))

theorem square_nonnegative (s : Rat) : 0 ≤ s*s := by
  by_cases h : 0 ≤ s
  · exact Rat.mul_nonneg h h
  · have hn : 0 ≤ -s := by grind
    have posneg := Rat.mul_nonneg hn hn
    have eq : -s * -s = s*s := by grind
    exact eq ▸ posneg

theorem inverse_error (p root s : Rat) : Within (p*(s*s)) 1 (scaleError p root s) := by
  have h := observed p (root*root)
  have h' := observed (root*root*(s*s)) 1
  have eq : root*root*(s*s)-1 = (root*s-1)*(root*s+1) := by grind
  rw [eq] at h'
  unfold Within at *
  have lo := Rat.mul_le_mul_of_nonneg_right h.1 (square_nonnegative s)
  have hi := Rat.mul_le_mul_of_nonneg_right h.2 (square_nonnegative s)
  unfold scaleError
  grind

-- One record per operator. The reduction at selection and the scratch at
-- collapse approximate the same ideal branch, with separate error budgets.
structure Branch where
  weight : Reduction
  fresh : Reduction
  lanes : List Lane
  root : Rat
  scale : Rat

inductive Divisor where
  | saved
  | recomputed

def denominator (mode : Divisor) (b : Branch) : Reduction :=
  match mode with
  | .saved => b.weight
  | .recomputed => b.fresh

def reapplyError (b : Branch) :=
  writeError Lane.reference Lane.before b.lanes 1

def bound (b : Branch) (mode : Divisor) : Rat :=
  let p := denominator mode b
  (reapplyError b + p.radius) * (b.scale*b.scale) +
    scaleError p.actual b.root b.scale + writeError Lane.before Lane.after b.lanes b.scale

def idealTotal (bs : List Branch) := (bs.map fun b => b.weight.ideal).sum

def storedTotal (bs : List Branch) := (bs.map fun b => b.weight.actual).sum

def totalRadius (bs : List Branch) := (bs.map fun b => b.weight.radius).sum

theorem total_bound (bs : List Branch) (valid : ∀ b ∈ bs, b.weight.valid) :
    Within (storedTotal bs) (idealTotal bs) (totalRadius bs) := by
  induction bs with
  | nil => simp [Within, storedTotal, idealTotal, totalRadius]; grind
  | cons b bs ih =>
    have h := reduction_error _ (valid b (by simp))
    have rest := ih (fun x hx => valid x (by simp [hx]))
    simp only [storedTotal, idealTotal, totalRadius, List.map_cons, List.sum_cons] at *
    unfold Within at *
    grind

def drawRadius (bs : List Branch) (u total threshold : Rat) :=
  u * (totalRadius bs + magnitude (total - storedTotal bs)) + magnitude (threshold - u*total)

theorem draw_bound (bs : List Branch) (u total threshold : Rat)
    (lo : 0 ≤ u) (valid : ∀ b ∈ bs, b.weight.valid) :
    Within threshold (u * idealTotal bs) (drawRadius bs u total threshold) := by
  apply fixed_draw_error lo _ (observed threshold (u*total))
  have h := total_bound bs valid
  have r := observed total (storedTotal bs)
  unfold Within at *
  grind

theorem replay_bound (sub : Rat → Rat → Rat) (mode : Divisor)
    (earlier later : List Branch) (chosen : Branch) (draw actualTotal threshold : Rat)
    (lo : 0 ≤ draw) (totalPos : 0 < idealTotal (earlier ++ chosen :: later))
    (admitted : ∀ b ∈ earlier ++ chosen :: later, b.weight.valid)
    (gap : separated sub chosen.weight (earlier.map Branch.weight) threshold
      (draw * idealTotal (earlier ++ chosen :: later))
      (drawRadius (earlier ++ chosen :: later) draw actualTotal threshold))
    (valid : (denominator mode chosen).valid)
    (same : (denominator mode chosen).ideal = chosen.weight.ideal)
    (nonzero : (denominator mode chosen).radius < chosen.weight.ideal)
    (reference : chosen.weight.ideal = mass Lane.reference chosen.lanes) :
    (scan sub threshold ((earlier ++ chosen :: later).map Branch.weight)).bind
      (fun i => (earlier ++ chosen :: later)[i]?) = some chosen ∧
    exactHit (earlier.map Branch.weight) chosen.weight (draw * idealTotal (earlier ++ chosen :: later)) ∧
    0 < chosen.weight.actual ∧ 0 < (denominator mode chosen).actual ∧
    Within (mass Lane.after chosen.lanes) 1 (bound chosen mode) := by
  obtain ⟨index, positive, exactIndex⟩ := first_positive sub chosen.weight (earlier.map Branch.weight)
    (later.map Branch.weight) _ _ _ (Rat.mul_nonneg lo (Rat.le_of_lt totalPos))
    (draw_bound _ draw actualTotal threshold lo admitted) gap
  have estimate := reduction_error _ valid
  rw [same] at estimate
  have pos : 0 < (denominator mode chosen).actual := by unfold Within at estimate; grind
  have reapply : Within (mass Lane.before chosen.lanes) chosen.weight.ideal (reapplyError chosen) := by
    rw [reference]
    simpa [reapplyError] using writes Lane.reference Lane.before chosen.lanes 1
  have mismatch : Within (mass Lane.before chosen.lanes) (denominator mode chosen).actual
      (reapplyError chosen + (denominator mode chosen).radius) := by unfold Within at *; grind
  refine ⟨?_, exactIndex, positive, pos, scale_mass_error (square_nonnegative chosen.scale) mismatch
    (inverse_error _ chosen.root chosen.scale) (writes Lane.before Lane.after chosen.lanes chosen.scale)⟩
  simp only [List.map_append, List.map_cons, index, List.length_map, Option.bind_some]
  simp

-- A draw on the moved boundary switches branches even with a positive total.
example :
    scan (· - ·) (1/2) [.leaf (1/2) (1/2+1/1099511627776) (1/1099511627776),
      .leaf (1/2) (1/2) 0] = some 1 ∧
    scan (· - ·) (1/2+1/2199023255552) [.leaf (1/2+1/1099511627776) (1/2+1/1099511627776) 0,
      .leaf (1/2) (1/2) 0] = some 0 := by decide +kernel

#print axioms first_positive
#print axioms replay_bound
end BranchRoundoff
