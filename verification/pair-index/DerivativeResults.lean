namespace DerivativeResults

open ScalarAngle

-- For either component of a complex expectation. Keys may be symbolic
-- shift vectors, or materialized tuples once equality of values at the
-- same tuple is known.
def evaluate (values : K → Rat) (row : List (K × Rat)) : Rat :=
  (row.map (fun (point, coefficient) => values point * coefficient)).sum

def update [DecidableEq K] (point : K) (coefficient : Rat) : List (K × Rat) → List (K × Rat)
  | [] => [(point, coefficient)]
  | (key, c) :: tail =>
    if key = point then (key, c + coefficient) :: tail
    else (key, c) :: update point coefficient tail

theorem update_keeps_weight [DecidableEq K] (values : K → Rat) (point : K) (coefficient : Rat)
    (row : List (K × Rat)) :
    evaluate values (update point coefficient row) =
      evaluate values row + values point * coefficient := by
  induction row with
  | nil => simp [update, evaluate, Rat.add_zero, Rat.zero_add]
  | cons entry tail ih =>
    obtain ⟨key, c⟩ := entry
    by_cases same : key = point
    · subst key
      simp [update, evaluate]; grind
    · simp [update, same, evaluate] at ih ⊢
      grind

def coalesce [DecidableEq K] (row : List (K × Rat)) : List (K × Rat) :=
  row.foldr (fun (point, coefficient) acc => update point coefficient acc) []

theorem coalescing_keeps_value [DecidableEq K] (values : K → Rat) (row : List (K × Rat)) :
    evaluate values (coalesce row) = evaluate values row := by
  induction row with
  | nil => rfl
  | cons entry tail ih =>
    obtain ⟨point, coefficient⟩ := entry
    change evaluate values (update point coefficient (coalesce tail)) = _
    rw [update_keeps_weight, ih]
    simp [evaluate]
    grind

-- QURI builds the dict with a zip of the *same* point list handed to the
-- estimator. This property is insensitive to the unspecified set order.
def get [DecidableEq K] (point : K) (row : List (K × V)) : Option V :=
  (row.find? fun p => p.1 == point).map Prod.snd

theorem zip_lookup [DecidableEq K] (points : List K) (values : K → V) (point : K)
    (present : point ∈ points) :
    get point (points.zip (points.map values)) = some (values point) := by
  induction points with
  | nil => simp at present
  | cons head tail ih =>
    by_cases same : head = point
    · subst head
      simp [get]
    · have tailPresent : point ∈ tail := (List.mem_cons.mp present).resolve_left (fun h => same h.symm)
      simpa [get, same] using ih tailPresent

def project (axes : List (G × Rat)) (raw : G → Rat) : Rat :=
  evaluate raw axes

def shifted (axes : List (G × Rat)) (plus minus : G → Rat) : Rat :=
  ((axes.map fun (axis, slope) =>
    DerivativeSource.accumulate (plus axis) (DerivativeSource.shiftedWeight 1 slope 1) 0 +
    DerivativeSource.accumulate (minus axis) (DerivativeSource.shiftedWeight 1 slope (-1)) 0).sum)

theorem first_row (axes : List (G × Rat)) (plus minus rawGradient : G → Rat)
    (gate : ∀ axis, (plus axis - minus axis) / 2 = rawGradient axis) :
    shifted axes plus minus = project axes rawGradient := by
  unfold shifted project evaluate
  congr 1
  apply List.map_congr_left
  rintro ⟨axis, slope⟩ _
  specialize gate axis
  simp [DerivativeSource.accumulate, DerivativeSource.shiftedWeight]
  grind

theorem second_row (outer inner : List (G × Rat)) (pp pm mp mm : G → G → Rat)
    (rawHessian : G → G → Rat)
    (gate : ∀ i j, ((pp i j - pm i j) / 2 - (mp i j - mm i j) / 2) / 2 = rawHessian i j) :
    shifted outer (fun i => shifted inner (pp i) (pm i)) (fun i => shifted inner (mp i) (mm i)) =
      project outer (fun i => project inner (rawHessian i)) := by
  have pull (xs : List (G × Rat)) (p m : G → Rat) :
      (project xs p - project xs m) / 2 = project xs (fun j => (p j - m j) / 2) := by
    induction xs with
    | nil => simp [project, evaluate] <;> grind
    | cons row rest ih =>
      obtain ⟨j, coefficient⟩ := row
      simp only [project, evaluate, List.map_cons, List.sum_cons] at ih ⊢
      grind
  have firstP i := first_row inner (pp i) (pm i) (fun j => (pp i j - pm i j) / 2) (fun _ => rfl)
  have firstM i := first_row inner (mp i) (mm i) (fun j => (mp i j - mm i j) / 2) (fun _ => rfl)
  apply first_row
  intro i
  rw [firstP, firstM, pull]
  simp only [project]
  congr 1
  funext j
  exact gate i j

theorem derivative_shape (axes : List (List (G × Rat))) (rawGradient : G → Rat)
    (rawHessian : G → G → Rat) :
    let gradient := DerivativeSource.gradientAxes (fun row => project row rawGradient) axes
    let hessian := DerivativeSource.hessianAxes (fun row col =>
      project row (fun i => project col (rawHessian i))) axes
    gradient.length = axes.length ∧ hessian.length = axes.length ∧
      ∀ entries ∈ hessian, entries.length = axes.length := by
  simp only [DerivativeSource.gradientAxes, DerivativeSource.hessianAxes, List.length_map,
    List.mem_map, true_and]
  rintro entries ⟨_, _, eq⟩
  rw [← eq, List.length_map]

-- An input-value error and a coefficient error are different parts of
-- each product. The caller supplies their scaled absolute bounds (for
-- instance from a coefficient magnitude or a leaf expectation bound).
theorem weighted_term_error {w c v z rounded weightedValue weightedCoefficient mulError : Rat}
    (value : close (w * (v - z)) 0 weightedValue)
    (coefficient : close ((w - c) * z) 0 weightedCoefficient)
    (product : close rounded (w * v) mulError) :
    close rounded (c * z) (weightedValue + weightedCoefficient + mulError) := by
  have split : w * v - c * z = w * (v - z) + (w - c) * z := by grind
  unfold close at *
  grind

-- Feed the product bounds above to the existing repeated-addition bound.
-- No recombination guarantee is assumed for statistical covariance.
theorem source_row_roundoff (add : Rat → Rat → Rat) (rows : List WeightedReduction.Row)
    (actual initial initialError : Rat)
    (first : close actual initial initialError)
    (round : ∀ row ∈ rows, ∀ acc,
      close (add acc row.rounded) (DerivativeSource.accumulate row.rounded 1 acc) row.addError) :
    close (rows.foldl (fun acc row => add acc row.rounded) actual)
      (rows.foldl (fun acc row => acc + row.ideal) initial)
      (initialError + WeightedReduction.errorBudget rows) := by
  apply WeightedReduction.fold_error add rows actual initial initialError first
  intro row member acc
  simpa [DerivativeSource.accumulate, Rat.mul_one] using round row member acc

-- True arithmetic derivative and finite-difference estimates are distinct.
-- Given endpoint value bounds, this part quantifies their propagation;
-- shifted angle/delta representation, quadrature and arithmetic errors
-- must enter separately from these two endpoint bounds.
theorem central_endpoint_error
    {p m exactP exactM ep em delta positiveScale rounded localError : Rat}
    (hp : close p exactP ep) (hm : close m exactM em)
    (nonnegative : 0 ≤ positiveScale) (inverseDelta : positiveScale * delta = 1)
    (nonzero : delta ≠ 0)
    (rounding : close rounded (DerivativeSource.central p m delta) localError) :
    close rounded (DerivativeSource.central exactP exactM delta)
      (positiveScale * (ep + em) + localError) := by
  have inv : delta⁻¹ = positiveScale := by
    calc
      _ = (positiveScale * delta) * delta⁻¹ := by rw [inverseDelta, Rat.one_mul]
      _ = positiveScale := by rw [Rat.mul_assoc, Rat.mul_inv_cancel delta nonzero, Rat.mul_one]
  unfold close DerivativeSource.central at *
  simp only [Rat.div_def, inv] at *
  have lo : exactP - exactM - (ep + em) ≤ p - m := by grind
  have hi : p - m ≤ exactP - exactM + (ep + em) := by grind
  have l := Rat.mul_le_mul_of_nonneg_right (c := positiveScale) lo nonnegative
  have h := Rat.mul_le_mul_of_nonneg_right (c := positiveScale) hi nonnegative
  grind

#print axioms coalescing_keeps_value
#print axioms zip_lookup
#print axioms first_row
#print axioms second_row
#print axioms weighted_term_error
#print axioms source_row_roundoff
#print axioms central_endpoint_error
end DerivativeResults

namespace AffineParameterShift

open DerivativeResults

abbrev Phase := Rat × Rat

-- In the orbit of a Pauli involution P, the second half of the
-- rotation can be written with only the columns v and P v. P(Pv)=v
-- determines the other column, not an assumption on the derivative.
theorem pauli_orbit_swap (P : V → V) (square : ∀ v, P (P v) = v) (v : V) :
    (P v, P (P v)) = (P v, v) := by rw [square]

def orbitAmplitude (c s : Rat) (v pv : Phase) : Phase :=
  (c*v.1 + s*pv.2, c*v.2 - s*pv.1)

def minusIHalf (v : Phase) : Phase := (v.2/2, -v.1/2)

-- On a Pauli orbit P²=I, differentiating the independent half-angle
-- coefficients gives (-i/2)P applied to the rotated amplitude. In
-- particular the local response uses only the v and Pv columns.
theorem tangent_on_pauli_orbit (P : V → V) (square : ∀ v, P (P v) = v)
    (read : V → Phase) (v : V) (c s : Rat) :
    orbitAmplitude (-s/2) (c/2) (read v) (read (P v)) =
      minusIHalf (orbitAmplitude c s (read (P v)) (read (P (P v)))) := by
  rw [square]
  unfold orbitAmplitude minusIHalf
  apply Prod.ext <;> grind

-- Fix every other occurrence. For a quadratic expectation, the two
-- columns v and -iPv yield the v/v, Pv/Pv and cross contributions.
-- The displayed equality is the half-angle expansion, not a
-- parameter-shift hypothesis. It applies componentwise to complex O.
theorem quadratic_rotation_harmonic (a b cross c s : Rat) (unit : c*c+s*s=1) :
    a*(c*c) + b*(s*s) + cross*(2*c*s) =
      EstimatorHelpers.harmonic ((a-b)/2) cross ((a+b)/2) (c*c-s*s) (2*c*s) := by
  unfold EstimatorHelpers.harmonic
  grind

inductive Mode
  | constant | cosine | sine

def Mode.value (p : Phase) : Mode → Rat
  | .constant => 1
  | .cosine => p.1
  | .sine => p.2

-- Independent local tangent on cosine/sine coordinates (and their
-- ordinary continuous realization): d(cos)/dt=-sin, d(sin)/dt=cos.
-- This definition never invokes a shifted estimate.
def Mode.derivative : Mode → Rat × Mode
  | .constant => (0, .constant)
  | .cosine => (-1, .sine)
  | .sine => (1, .cosine)

def rotate (p : Phase) (quarters : Int) : Phase :=
  match quarters % 4 with
  | 0 => p
  | 1 => (-p.2, p.1)
  | 2 => (-p.1, -p.2)
  | _ => (p.2, -p.1)

@[simp] theorem rotate_plus (p : Phase) : rotate p 1 = (-p.2,p.1) := rfl
@[simp] theorem rotate_minus (p : Phase) : rotate p (-1) = (p.2,-p.1) := rfl

private theorem quarter_cases (a : Int) :
    a % 4 = 0 ∨ a % 4 = 1 ∨ a % 4 = 2 ∨ a % 4 = 3 := by
  have low := Int.emod_nonneg a (show (4 : Int) ≠ 0 by decide)
  have high := Int.emod_lt_of_pos a (show (0 : Int) < 4 by decide)
  omega

theorem rotate_add (p : Phase) (a b : Int) :
    rotate (rotate p b) a = rotate p (a+b) := by
  have reduced : (a+b) % 4 = (a % 4 + b % 4) % 4 := Int.add_emod a b 4
  rcases quarter_cases a with ha | ha | ha | ha <;>
    rcases quarter_cases b with hb | hb | hb | hb <;>
    simp [rotate, reduced, ha, hb]

theorem mode_shift (m : Mode) (p : Phase) :
    (m.value (rotate p 1) - m.value (rotate p (-1))) / 2 =
      m.derivative.1 * m.derivative.2.value p := by
  cases m <;> simp [Mode.value, Mode.derivative] <;> grind

abbrev Angles G := G → Phase
abbrev Factors G := List (G × Mode)

def shiftedAngle [DecidableEq G] (g : G) (turn : Int) (p : Angles G) : Angles G :=
  fun i => if i = g then rotate (p i) turn else p i

def factorValue (p : Angles G) : Factors G → Rat
  | [] => 1
  | (g, m) :: tail => m.value (p g) * factorValue p tail

def differentiate [DecidableEq G] (pick : G) : Factors G → Rat × Factors G
  | [] => (0, [])
  | (g, m) :: tail =>
    if g = pick then (m.derivative.1, (g, m.derivative.2) :: tail)
    else
      let (c, rest) := differentiate pick tail
      (c, (g,m) :: rest)

private theorem derivative_keeps_occurrences [DecidableEq G] (pick : G) (factors : Factors G) :
    ((differentiate pick factors).2.map Prod.fst) = factors.map Prod.fst := by
  induction factors with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨g,m⟩ := head
    by_cases same : g = pick <;> simp [differentiate, same, ih]

private theorem off_axis [DecidableEq G] (pick : G) (t : Int) (p : Angles G)
    (factors : Factors G) (absent : pick ∉ factors.map Prod.fst) :
    factorValue (shiftedAngle pick t p) factors = factorValue p factors := by
  induction factors with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨g,m⟩ := head
    simp only [List.map_cons, List.mem_cons, not_or] at absent
    simp [factorValue, shiftedAngle, Ne.symm absent.1, ih absent.2]

-- There is at most one sinusoidal factor per *raw occurrence* here; a
-- user variable can feed arbitrarily many different factors.
theorem factor_shift [DecidableEq G] (pick : G) (p : Angles G)
    (factors : Factors G) (unique : (factors.map Prod.fst).Nodup) :
    (factorValue (shiftedAngle pick 1 p) factors -
      factorValue (shiftedAngle pick (-1) p) factors) / 2 =
    (differentiate pick factors).1 * factorValue p (differentiate pick factors).2 := by
  induction factors with
  | nil => simp [factorValue, differentiate] <;> grind
  | cons head tail ih =>
    obtain ⟨g,m⟩ := head
    simp only [List.map_cons, List.nodup_cons] at unique
    by_cases same : g = pick
    · subst g
      have left := off_axis pick 1 p tail unique.1
      have right := off_axis pick (-1) p tail unique.1
      have atLeft : shiftedAngle pick 1 p pick = rotate (p pick) 1 := by simp [shiftedAngle]
      have atRight : shiftedAngle pick (-1) p pick = rotate (p pick) (-1) := by simp [shiftedAngle]
      have rot := mode_shift m (p pick)
      simp at rot
      simp [factorValue, differentiate, atLeft, atRight, left, right] <;> grind
    · simp only [factorValue, differentiate, same, ite_false]
      have left : shiftedAngle pick 1 p g = p g := by simp [shiftedAngle, same]
      have right : shiftedAngle pick (-1) p g = p g := by simp [shiftedAngle, same]
      rw [left, right]
      have next := ih unique.2
      grind

abbrev Harmonics G := List (Rat × Factors G)

def valid (rows : Harmonics G) : Prop :=
  ∀ r ∈ rows, (r.2.map Prod.fst).Nodup

def value (p : Angles G) (rows : Harmonics G) : Rat :=
  (rows.map fun (c, factors) => c * factorValue p factors).sum

def rawPartial [DecidableEq G] (g : G) (rows : Harmonics G) : Harmonics G :=
  rows.map fun (c, factors) =>
    let (a, fs) := differentiate g factors
    (c*a, fs)

theorem partial_valid [DecidableEq G] (g : G) (rows : Harmonics G) (hv : valid rows) :
    valid (rawPartial g rows) := by
  intro row member
  obtain ⟨old, oldmem, eq⟩ := List.mem_map.mp member
  obtain ⟨c, factors⟩ := old
  subst row
  simpa [derivative_keeps_occurrences] using hv (c, factors) oldmem

theorem occurrence_shift [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (hv : valid rows) (g : G) :
    (value (shiftedAngle g 1 p) rows - value (shiftedAngle g (-1) p) rows) / 2 =
      value p (rawPartial g rows) := by
  induction rows with
  | nil => simp [value, rawPartial] <;> grind
  | cons head tail ih =>
    obtain ⟨c, fs⟩ := head
    have headShift := factor_shift g p fs (hv _ List.mem_cons_self)
    have tailShift := ih (fun row inside => hv row (List.mem_cons_of_mem _ inside))
    simp only [value, List.map_cons, List.sum_cons, rawPartial, List.map_map] at *
    grind

-- Reapply the first rule to the independently differentiated series.
-- This singular equation includes i=j: the two opposite shifts cancel
-- there, while the equal-sign paths move that occurrence by a half turn.
theorem occurrence_second_shift [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (hv : valid rows) (i j : G) :
    (((value (shiftedAngle i 1 (shiftedAngle j 1 p)) rows -
       value (shiftedAngle i (-1) (shiftedAngle j 1 p)) rows) / 2) -
     ((value (shiftedAngle i 1 (shiftedAngle j (-1) p)) rows -
       value (shiftedAngle i (-1) (shiftedAngle j (-1) p)) rows) / 2)) / 2 =
    value p (rawPartial j (rawPartial i rows)) := by
  rw [occurrence_shift _ rows hv i, occurrence_shift _ rows hv i]
  exact occurrence_shift p (rawPartial i rows) (partial_valid i rows hv) j

-- The recognized source materializes k*pi/2 at the selected raw
-- occurrence. It must take exactly one quarter turn for each sign.
theorem actual_occurrence_step (direction : Int) :
    DerivativeSource.occurrenceStep direction = direction := by
  simp [DerivativeSource.occurrenceStep]

def sourceMove [DecidableEq G] (g : G) (direction : Int) (p : Angles G) : Angles G :=
  shiftedAngle g (DerivativeSource.occurrenceStep direction) p

-- The source keeps one integer offset per occurrence, then applies it
-- once. Two visits to the same occurrence must add in that same slot.
def materializedPair [DecidableEq G] (i j : G) (a b : Int) (p : Angles G) : Angles G :=
  fun g =>
    if g = i then rotate (p g)
      (DerivativeSource.occurrenceStep a + if i = j then DerivativeSource.occurrenceStep b else 0)
    else if g = j then rotate (p g) (DerivativeSource.occurrenceStep b) else p g

theorem materialized_pair_moves [DecidableEq G] (i j : G) (a b : Int) (p : Angles G) :
    materializedPair i j a b p = sourceMove i a (sourceMove j b p) := by
  funext g
  by_cases first : g = i
  · subst g
    by_cases same : i = j <;>
      simp [materializedPair, sourceMove, shiftedAngle, same, rotate_add]
  · simp [materializedPair, sourceMove, shiftedAngle, first]

theorem same_occurrence_cancels [DecidableEq G] (g : G) (p : Angles G) :
    materializedPair g g 1 (-1) p = p := by
  funext q
  unfold materializedPair
  split
  · simp [actual_occurrence_step, rotate]
  · simp

theorem source_first_row [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (hv : valid rows) (slopes : List (G × Rat)) :
    shifted slopes (fun i => value (sourceMove i 1 p) rows)
      (fun i => value (sourceMove i (-1) p) rows) =
      project slopes (fun i => value p (rawPartial i rows)) := by
  apply first_row
  intro i
  simpa [sourceMove, actual_occurrence_step] using occurrence_shift p rows hv i

theorem source_second_row [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (hv : valid rows) (outer inner : List (G × Rat)) :
    shifted outer
      (fun i => shifted inner
        (fun j => value (materializedPair i j 1 1 p) rows)
        (fun j => value (materializedPair i j 1 (-1) p) rows))
      (fun i => shifted inner
        (fun j => value (materializedPair i j (-1) 1 p) rows)
        (fun j => value (materializedPair i j (-1) (-1) p) rows)) =
      project outer (fun i => project inner (fun j => value p (rawPartial j (rawPartial i rows)))) := by
  apply second_row
  intro i j
  simp only [materialized_pair_moves, sourceMove, actual_occurrence_step]
  have kernel := occurrence_second_shift p rows hv i j
  grind

-- One input-symbol row can contain both occurrences; its diagonal
-- needs both cross terms as well as the two same-occurrence terms.
theorem shared_symbol_diagonal (first second : G) (a b : Rat)
    (raw : G → G → Rat) :
    project [(first,a),(second,b)] (fun i =>
      project [(first,a),(second,b)] (raw i)) =
    a*a*raw first first + a*b*raw first second +
      b*a*raw second first + b*b*raw second second := by
  simp [project, evaluate] <;> grind

def sourceGradient [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (axes : List (List (G × Rat))) : List Rat :=
  DerivativeSource.gradientAxes
    (fun axis => shifted axis (fun i => value (sourceMove i 1 p) rows)
      (fun i => value (sourceMove i (-1) p) rows)) axes

def sourceHessian [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (axes : List (List (G × Rat))) : List (List Rat) :=
  DerivativeSource.hessianAxes
    (fun outer inner => shifted outer
      (fun i => shifted inner
        (fun j => value (materializedPair i j 1 1 p) rows)
        (fun j => value (materializedPair i j 1 (-1) p) rows))
      (fun i => shifted inner
        (fun j => value (materializedPair i j (-1) 1 p) rows)
        (fun j => value (materializedPair i j (-1) (-1) p) rows))) axes

def affineGradient [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (axes : List (List (G × Rat))) : List Rat :=
  axes.map fun axis => project axis (fun i => value p (rawPartial i rows))

def affineHessian [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (axes : List (List (G × Rat))) : List (List Rat) :=
  axes.map fun outer => axes.map fun inner =>
    project outer (fun i => project inner (fun j => value p (rawPartial j (rawPartial i rows))))

-- The expected axes come from the caller's list, not from a helper used
-- to enumerate the source rows. This is the affine chain rule on the
-- independent local tangent. The affine coefficients are constant.
theorem requested_affine_slots [DecidableEq G] (p : Angles G) (rows : Harmonics G)
    (hv : valid rows) (axes : List (List (G × Rat))) :
    sourceGradient p rows axes = affineGradient p rows axes ∧
      sourceHessian p rows axes = affineHessian p rows axes := by
  constructor
  · unfold sourceGradient affineGradient DerivativeSource.gradientAxes
    exact List.map_congr_left (fun axis _ => source_first_row p rows hv axis)
  · unfold sourceHessian affineHessian DerivativeSource.hessianAxes
    apply List.map_congr_left
    intro outer _
    exact List.map_congr_left (fun inner _ => source_second_row p rows hv outer inner)

-- One admitted shifted batch runs through the existing eager binder and
-- sequential vector estimator. A first leaf failure precludes even calling
-- the matrix/vector assembler; no replacement success is manufactured.
def deliver (noState : E) (bind : P → Except E S) (estimate : S → Except E Rat)
    (points : List P) (assemble : List (P × Rat) → R) : Except E R :=
  (EstimatorHelpers.afterBinding noState bind estimate points).map
    (fun values => assemble (points.zip values))

theorem first_shifted_leaf_error (noState err : E) (bind : P → Except E S)
    (estimate : S → Except E Rat) (points : List P) (assemble : List (P × Rat) → R)
    (earlierJobs suffix : List S) (reached : S)
    (bound : points.mapM bind = .ok (earlierJobs ++ reached :: suffix))
    (done : earlierJobs.mapM estimate = .ok earlier) (failed : estimate reached = .error err) :
    deliver noState bind estimate points assemble = .error err := by
  have loss := EstimatorHelpers.mapM_first_error estimate earlierJobs suffix reached done failed
  have nonempty : (earlierJobs ++ reached :: suffix).isEmpty = false := by simp
  simp only [deliver, EstimatorHelpers.afterBinding, bound, Bind.bind, Except.bind,
    nonempty, Bool.false_eq_true, ite_false, loss, Except.map]

-- Lookup is valid on the same tuple sequence sent to the estimator.
-- Its set enumeration may differ, but every cell referring to a requested
-- tuple receives the value of that tuple, not merely the value at an index.
theorem requested_point_result [DecidableEq P] (noState : E) (bind : P → S)
    (estimate : S → Rat) (points : List P) (present : point ∈ points) :
    deliver noState (fun q => .ok (bind q)) (fun s => .ok (estimate s))
      points (get point) = .ok (some (estimate (bind point))) := by
  have nonempty : points ≠ [] := by intro h; simp [h] at present
  unfold deliver
  rw [EstimatorHelpers.eager_success bind estimate points nonempty noState]
  simp only [Except.map]
  rw [zip_lookup points (estimate ∘ bind) point present]
  rfl

-- One actual cell uses the accumulated coefficients and the same joined
-- tuple table. An absent tuple is not assigned a default expectation.
def joinedCell [DecidableEq P] (table : List (P × Rat))
    (row : List (P × Rat)) : Option Rat := do
  let weighted ← row.mapM (fun (key,c) =>
    (get key table).map fun estimate => DerivativeSource.accumulate estimate c 0)
  pure weighted.sum

theorem joined_cell_value [DecidableEq P] (points : List P) (v : P → Rat)
    (row : List (P × Rat)) (covers : ∀ entry ∈ row, entry.1 ∈ points) :
    joinedCell (points.zip (points.map v)) row = some (evaluate v row) := by
  unfold joinedCell
  have collected : row.mapM (m := Option) (fun (key,c) =>
      (get key (points.zip (points.map v))).map
        (fun estimate => DerivativeSource.accumulate estimate c 0)) =
        some (row.map fun (key,c) => v key * c) := by
    induction row with
    | nil => rfl
    | cons entry tail ih =>
      obtain ⟨key,c⟩ := entry
      have head := zip_lookup points v key (covers _ List.mem_cons_self)
      have rest := ih (fun e h => covers e (List.mem_cons_of_mem _ h))
      simp only [List.mapM_cons, head, Option.map_some, Bind.bind, Option.bind, List.map_cons,
        DerivativeSource.accumulate, Rat.zero_add]
      simp [DerivativeSource.accumulate, Rat.zero_add] at rest
      rw [rest]
      rfl
  rw [collected]
  rfl

theorem public_cell_value [DecidableEq P] (noState : E) (bind : P → S)
    (estimate : S → Rat) (points : List P) (nonempty : points ≠ [])
    (row : List (P × Rat)) (covers : ∀ entry ∈ row, entry.1 ∈ points) :
    deliver noState (fun q => .ok (bind q)) (fun state => .ok (estimate state))
        points (fun table => joinedCell table row) =
      .ok (some (evaluate (estimate ∘ bind) row)) := by
  unfold deliver
  rw [EstimatorHelpers.eager_success bind estimate points nonempty noState]
  simp only [Except.map]
  rw [joined_cell_value points (estimate ∘ bind) row covers]

example [DecidableEq G] (p : Angles G) (rows : Harmonics G) (hv : valid rows)
    (axes : List (List (G × Rat))) :
    sourceGradient p rows axes = affineGradient p rows axes ∧
      sourceHessian p rows axes = affineHessian p rows axes :=
  requested_affine_slots p rows hv axes

example [DecidableEq P] (noState err : E) (bind : P → Except E S)
    (estimate : S → Except E Rat) (points : List P) (row : List (P × Rat))
    (earlierJobs suffix : List S) (failedJob : S)
    (bound : points.mapM bind = .ok (earlierJobs ++ failedJob :: suffix))
    (done : earlierJobs.mapM estimate = .ok earlier)
    (failed : estimate failedJob = .error err) :
    deliver noState bind estimate points (fun table => joinedCell table row) = .error err :=
  first_shifted_leaf_error noState err bind estimate points _ earlierJobs suffix failedJob
    bound done failed


example [DecidableEq P] (noState : E) (bind : P → S)
    (estimate : S → Rat) (points : List P) (nonempty : points ≠ [])
    (row : List (P × Rat)) (covers : ∀ entry ∈ row, entry.1 ∈ points) :
    deliver noState (fun q => .ok (bind q)) (fun state => .ok (estimate state))
        points (fun table => joinedCell table row) =
      .ok (some (evaluate (estimate ∘ bind) row)) :=
  public_cell_value noState bind estimate points nonempty row covers

#print axioms public_cell_value
#print axioms tangent_on_pauli_orbit
#print axioms actual_occurrence_step
#print axioms materialized_pair_moves
#print axioms requested_affine_slots
#print axioms first_shifted_leaf_error
#print axioms requested_point_result

#print axioms quadratic_rotation_harmonic
#print axioms occurrence_shift
#print axioms occurrence_second_shift

end AffineParameterShift
