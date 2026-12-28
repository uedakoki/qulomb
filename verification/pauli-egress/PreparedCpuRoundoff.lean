import ActualRetainedCpu
import PythonWeighted

namespace PreparedCpuRoundoff

open RetainedCpuPauli PythonWeighted
open PauliReduction (term)
open PreparedOwnership (Slot sourceHit)

/-- CPU f32 planes widen exactly to f64; all following operations are f64.
    The phase coefficients are ±1 or zero and their update is exact. This
    finite decoding disregards zero sign, not the selected plane/index. -/
def machineLeaf (round : R → R) (p : Planes) (r : Reduction) (i : Nat) : R :=
  let (re, im) := p.amplitude i
  match r with
  | .z qs =>
    let sign := retainedZSign (qs.foldl (parityStep i) false)
    let xr := round (round (sign * re) - round (0 * im))
    let xi := round (round (sign * im) + round (0 * re))
    round (round (re * xr) + round (im * xi))
  | .general word =>
    let (target, pr, pi) := word.foldl (direct i) (i, (1, 0))
    let (tr, ti) := p.amplitude target
    let xr := round (round (pr * re) - round (pi * im))
    let xi := round (round (pr * im) + round (pi * re))
    round (round (tr * xr) + round (ti * xi))

theorem z_leaf_from_source (round : R → R) (p : Planes) (qs : List Nat) (i : Nat) :
    machineLeaf round p (.z qs) i =
      let sign := retainedZSign (qs.foldl (parityStep i) false)
      let (re, im) := p.amplitude i
      retainedPauliRoundedLeaf round re im re im sign 0 := rfl

theorem general_leaf_from_source (round : R → R) (p : Planes)
    (word : PauliReduction.Word) (i : Nat) :
    machineLeaf round p (.general word) i =
      let (target, pr, pi) := word.foldl (direct i) (i, (1, 0))
      let (tr, ti) := p.amplitude target
      let (re, im) := p.amplitude i
      retainedPauliRoundedLeaf round tr ti re im pr pi := rfl

theorem same_leaf_without_rounding (p : Planes) (r : Reduction) (i : Nat) :
    machineLeaf id p r i = observedContribution p r i := by
  cases r with
  | z qs =>
    simp only [machineLeaf, observedContribution, observedZ, PauliReduction.sourceCpu,
      ScalarAngle.phaseMul, id]
    grind
  | general word =>
    have start : PauliReduction.finish i ⟨0,false,0⟩ = (i,(1,0)) := by
      simp [PauliReduction.finish, PauliReduction.phase]
    simp only [machineLeaf, observedContribution, PauliReduction.actions_agree, start, direct_word]
    generalize word.foldl (PauliReduction.advance i) (i,(1,0)) = address
    obtain ⟨target, pr, pi⟩ := address
    obtain ⟨re, im⟩ := p.amplitude i
    simp only [PauliReduction.sourceCpu, ScalarAngle.phaseMul, id]
    grind

/-- A representational certificate for each reached native row and
    accumulator operation, not a premise about the returned scalar. The
    FloatMeasurement trace supplies the forward local residual constraints. -/
structure ScalarTrace (round : R → R) (p : Planes) (r : Reduction) where
  unit : R
  positive : 0 < unit
  integerRound : Int → Int
  jobs : List Accumulation.Contribution
  ideal : jobs.map (fun job => unit * (job.exact : R)) = exactJobs p r
  stored : jobs.map (fun job => unit * (job.stored : R)) =
    (observedBasis p r).map (machineLeaf round p r)
  steps : Accumulation.traceBound integerRound jobs ⟨0, 0⟩
  finishRadius : Int
  finish : let s := jobs.foldl (Accumulation.step integerRound) ⟨0, 0⟩
    MeasurementRoundoff.within (integerRound (s.main + s.correction))
      (s.main + s.correction) finishRadius
  -- Only the integer operations reached in this trace are interpreted as
  -- these f64 operations. No uniform off-trace or overflow premise.
  representsStep : ∀ i (job : Accumulation.Contribution), jobs[i]? = some job →
    let s := (jobs.take i).foldl (Accumulation.step integerRound) ⟨0,0⟩
    let next := integerRound (s.main + job.stored)
    let big := if s.main.natAbs ≥ job.stored.natAbs then s.main else job.stored
    let small := if s.main.natAbs ≥ job.stored.natAbs then job.stored else s.main
    let residual := big - next
    let correction := integerRound residual + small
    ∀ x ∈ [s.main + job.stored, residual, correction, s.correction + integerRound correction],
      unit * (integerRound x : R) = round (unit * (x : R))
  representsFinish : let s := jobs.foldl (Accumulation.step integerRound) ⟨0,0⟩
    unit * (integerRound (s.main + s.correction) : R) = round (unit * ((s.main + s.correction : Int) : R))

def ScalarTrace.radius (tr : ScalarTrace round p r) : R :=
  tr.unit * ((Accumulation.errorTotal tr.jobs + tr.finishRadius : Int) : R)

def ScalarTrace.score (tr : ScalarTrace round p r) : R :=
  let s := tr.jobs.foldl (Accumulation.step tr.integerRound) ⟨0,0⟩
  tr.unit * (tr.integerRound (s.main + s.correction) : R)

private def representedLane (u : R) (s : Accumulation.Sum) : Lane :=
  ⟨u * (s.main : R), u * (s.correction : R)⟩

private theorem scale_abs (u : R) (hu : 0 < u) (n : Int) :
    |u * (n : R)| = u * (n.natAbs : R) := by
  rw [abs_mul, abs_of_pos hu, ← Int.cast_abs, Int.abs_eq_natAbs, Int.cast_natCast]

private theorem scale_step (u : R) (hu : 0 < u) (round : R → R) (ρ : Int → Int)
    (s : Accumulation.Sum) (job : Accumulation.Contribution)
    (fits : let next := ρ (s.main + job.stored)
      let big := if s.main.natAbs ≥ job.stored.natAbs then s.main else job.stored
      let small := if s.main.natAbs ≥ job.stored.natAbs then job.stored else s.main
      let residual := big - next
      let correction := ρ residual + small
      ∀ x ∈ [s.main + job.stored, residual, correction, s.correction + ρ correction],
        u * (ρ x : R) = round (u * (x : R))) :
    representedLane u (Accumulation.step ρ s job) =
      compensatedStep round (representedLane u s) (u * (job.stored : R)) := by
  have hi := fits (s.main + job.stored) (by simp)
  have plus (a b : Int) : u * ((a + b : Int) : R) = u * (a : R) + u * (b : R) := by
    rw [Int.cast_add, mul_add]
  have diff (a b : Int) : u * ((a - b : Int) : R) = u * (a : R) - u * (b : R) := by
    rw [Int.cast_sub, mul_sub]
  have cmp : |u * (job.stored : R)| ≤ |u * (s.main : R)| ↔
      job.stored.natAbs ≤ s.main.natAbs := by
    rw [scale_abs u hu, scale_abs u hu, mul_le_mul_iff_right₀ hu, Rat.natCast_le_natCast]
  unfold representedLane Accumulation.step Accumulation.operands compensatedStep
    SourceCPythonWeighted.correction
  simp only [cmp]
  by_cases order : job.stored.natAbs ≤ s.main.natAbs
  · have first := fits (s.main - ρ (s.main + job.stored)) (by simp [order])
    have second := fits (ρ (s.main - ρ (s.main + job.stored)) + job.stored) (by simp [order])
    have third := fits (s.correction + ρ (ρ (s.main - ρ (s.main + job.stored)) + job.stored))
      (by simp [order])
    simp only [order, ↓reduceIte]
    congr 1
    · simpa only [plus] using hi
    · rw [third, plus, second, plus, first, diff, hi, plus]
  · have first := fits (job.stored - ρ (s.main + job.stored)) (by simp [order])
    have second := fits (ρ (job.stored - ρ (s.main + job.stored)) + s.main) (by simp [order])
    have third := fits (s.correction + ρ (ρ (job.stored - ρ (s.main + job.stored)) + s.main))
      (by simp [order])
    simp only [order, ↓reduceIte]
    congr 1
    · simpa only [plus] using hi
    · rw [third, plus, second, plus, first, diff, hi, plus]

/-- The actual Rust finish is an unconditional addition (not CPython's
    optional finite-low finish). The two folds share only the local update. -/
def roundedScore (round : R → R) (p : Planes) (r : Reduction) : R :=
  round (((observedBasis p r).map (machineLeaf round p r)).foldl
    (compensatedStep round) ⟨0,0⟩).value

theorem from_machine_rows (tr : ScalarTrace round p r) :
    tr.score = roundedScore round p r := by
  let encode := fun job : Accumulation.Contribution => tr.unit * (job.stored : R)
  have correspondence (i : Nat) (h : i ≤ tr.jobs.length) :
      representedLane tr.unit ((tr.jobs.take i).foldl
        (Accumulation.step tr.integerRound) ⟨0,0⟩) =
      ((tr.jobs.take i).map encode).foldl (compensatedStep round) ⟨0,0⟩ := by
    induction i with
    | zero => simp [representedLane]
    | succ i ih =>
      have hi : i < tr.jobs.length := by omega
      have localStep := scale_step tr.unit tr.positive round tr.integerRound
        ((tr.jobs.take i).foldl (Accumulation.step tr.integerRound) ⟨0,0⟩)
        tr.jobs[i] (tr.representsStep i tr.jobs[i] (List.getElem?_eq_getElem hi))
      rw [List.take_succ_eq_append_getElem hi, List.map_append]
      simp only [List.map_cons, List.map_nil, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rw [localStep, ih (Nat.le_of_lt hi)]
  have all := correspondence tr.jobs.length (le_refl _)
  simp only [List.take_of_length_le (le_refl tr.jobs.length)] at all
  unfold ScalarTrace.score roundedScore
  rw [tr.representsFinish, Int.cast_add, mul_add, ← tr.stored]
  change round (representedLane tr.unit (tr.jobs.foldl
    (Accumulation.step tr.integerRound) ⟨0,0⟩)).value = _
  rw [all]

theorem scalar_close (width : Nat) (re : p.re.length = width) (im : p.im.length = width)
    (tr : ScalarTrace round p r) :
    |roundedScore round p r - term p.amplitude (List.range width) r.word| ≤ tr.radius := by
  rw [← from_machine_rows tr]
  have h := finite_score p width re im r tr.jobs tr.unit (le_of_lt tr.positive)
    tr.integerRound tr.ideal tr.steps tr.finishRadius tr.finish
  change _ - tr.radius ≤ tr.score ∧ tr.score ≤ _ + tr.radius at h
  exact abs_le.mpr ⟨by linarith [h.1], by linarith [h.2]⟩

/-- The visited native reducers, not the supplied reference, create the list
    consumed by the public Python strict zip. -/
def scores (round : R → R) (p : Planes) (b : Batch) : List R :=
  b.visitedTerms.map (roundedScore round p)

-- Per-index routing remains visible even if distinct Pauli terms have
-- equal scores (a final sum alone cannot certify the reply positions).
theorem same_slot (round : R → R) (p : Planes) (b : Batch) (i : Nat) :
    (b.visitedTerms[i]?.map Reduction.word, (scores round p b)[i]?) =
    (b.requestedWords[i]?, b.visitedTerms[i]?.map (roundedScore round p)) := by
  have slot := congrArg (fun words : List PauliReduction.Word => words[i]?)
    (visits_requested_words b)
  simp only [List.getElem?_map] at slot
  simp [slot, scores]

def laneResult (compensated : Bool) (round : R → R) (xs : List R) : R :=
  if compensated then finish round true (xs.foldl (compensatedStep round) ⟨0,0⟩)
  else roundedFold round 0 xs

def sumRadius (compensated : Bool) (round : R → R) (xs : List R) : R :=
  if compensated then
    let s := xs.foldl (compensatedStep round) ⟨0,0⟩
    compensationBudget round ⟨0,0⟩ xs + |round s.value - s.value|
  else |plainDrift round 0 xs|

theorem lane_bound (compensated : Bool) (round : R → R) (xs : List R) (ideal budget : R)
    (termError : |xs.sum - ideal| ≤ budget) :
    |laneResult compensated round xs - ideal| ≤ budget + sumRadius compensated round xs := by
  cases compensated
  · have hist : roundedFold round 0 xs = xs.sum + plainDrift round 0 xs := by
      simpa [roundedFold] using arbitrary_plain_history round 0 xs
    simp only [laneResult, sumRadius, Bool.false_eq_true, ↓reduceIte, hist]
    rw [show xs.sum + plainDrift round 0 xs - ideal =
        (xs.sum - ideal) + plainDrift round 0 xs by ring]
    exact (abs_add_le _ _).trans (add_le_add termError (le_refl _))
  · simp only [laneResult, sumRadius, ↓reduceIte]
    rw [← add_assoc]
    exact bounded_compensated_weighted_lane round xs ideal budget _ _ termError
      (le_refl _) (abs_nonneg _) (le_refl _)

def components (part : Bool) (w : Pair) := if part then w.2 else w.1

def products (round : R → R) (part : Bool) (weights : List Pair) (values : List R) : List R :=
  (weights.zip values).map (fun (c, s) => components part (finiteProduct round c s))

def publicWeighted {E : Type} (compensated : Bool) (round : R → R)
    (native : PreparedCallTrace.Native E) (weights : List Pair) (badCount : E) : Except E Pair :=
  match PreparedCallTrace.values native with
  | .error err => .error err
  | .ok values =>
    if values.length = weights.length then
      .ok (laneResult compensated round (products round false weights values),
           laneResult compensated round (products round true weights values))
    else .error badCount

def termRadius (c machine radius : R) (round : R → R) : R :=
  |c| * radius + |round (c * machine) - c * machine|

theorem one_product (c machine ideal radius : R) (round : R → R)
    (d : |machine - ideal| ≤ radius) :
    |round (c * machine) - c * ideal| ≤ termRadius c machine radius round := by
  rw [show round (c * machine) - c * ideal =
      c * (machine - ideal) + (round (c * machine) - c * machine) by ring]
  refine (abs_add_le _ _).trans ?_
  unfold termRadius
  rw [abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_left d (abs_nonneg c)) (le_refl _)


def exactLane (part : Bool) (weights : List Pair) (exact : List R) : R :=
  ((weights.zip exact).map fun (c, s) => components part c * s).sum

def productsRadius (round : R → R) (part : Bool) (weights : List Pair)
    (machine radii : List R) : R :=
  ((weights.zip (machine.zip radii)).map fun (c, s, ε) =>
    termRadius (components part c) s ε round).sum

theorem products_bound (round : R → R) (part : Bool) (weights : List Pair)
    (exact machine radii : List R) (agree : List.Forall₂ (fun x (s, ε) => |s - x| ≤ ε)
      exact (machine.zip radii))
    (sameLength : machine.length = radii.length)
    (zero : round 0 = 0) (idempotent : ∀ x, round (round x) = round x) :
    |(products round part weights machine).sum - exactLane part weights exact| ≤
      productsRadius round part weights machine radii := by
  induction weights generalizing exact machine radii with
  | nil => simp [products, exactLane, productsRadius]
  | cons w ws ih =>
    cases machine with
    | nil =>
      change List.Forall₂ _ exact [] at agree
      cases agree
      simp [products, exactLane, productsRadius]
    | cons m ms =>
      cases radii with
      | nil => simp at sameLength
      | cons e es =>
        cases exact with
        | nil => cases agree
        | cons x xs =>
          have hs : |m - x| ≤ e ∧ List.Forall₂ (fun x (s, ε) => |s - x| ≤ ε) xs (ms.zip es) :=
            List.forall₂_cons.mp agree
          have tail := ih xs ms es hs.2 (Nat.succ.inj sameLength)
          have head := one_product (components part w) m x e round hs.1
          have op : components part (finiteProduct round w m) = round (components part w * m) := by
            rw [builtins_real_score_product round zero idempotent]
            cases part <;> rfl
          simp only [products, exactLane, productsRadius, List.zip_cons_cons,
            List.map_cons, List.sum_cons] at tail ⊢
          rw [op]
          let remaining := (products round part ws ms).sum - exactLane part ws xs
          have split :
              round (components part w * m) + (products round part ws ms).sum -
                  (components part w * x + exactLane part ws xs) =
              (round (components part w * m) - components part w * x) + remaining := by
            dsimp [remaining]
            ring
          change |round (components part w * m) + (products round part ws ms).sum -
            (components part w * x + exactLane part ws xs)| ≤ _
          rw [split]
          exact (abs_add_le _ _).trans (add_le_add head tail)


def visitRadii (p : Planes) : (visits : List Reduction) →
    (∀ r ∈ visits, ScalarTrace round p r) → List R
  | [], _ => []
  | r :: rs, tr => (tr r List.mem_cons_self).radius ::
      visitRadii p rs (fun r h => tr r (List.mem_cons_of_mem _ h))

theorem visit_radii_length (p : Planes) (visits : List Reduction)
    (tr : ∀ r ∈ visits, ScalarTrace round p r) :
    (visitRadii p visits tr).length = visits.length := by
  induction visits with
  | nil => rfl
  | cons r rs ih => simp [visitRadii, ih]

theorem per_slot (p : Planes) (b : Batch)
    (tr : ∀ r ∈ b.visitedTerms, ScalarTrace round p r) (width : Nat)
    (re : p.re.length = width) (im : p.im.length = width) :
    List.Forall₂ (fun exact (s, eps) => |s - exact| ≤ eps)
      (b.requestedWords.map (term p.amplitude (List.range width)))
      ((scores round p b).zip (visitRadii p b.visitedTerms tr)) := by
  rw [← visits_requested_words b]
  simp only [scores, List.map_map, Function.comp_def]
  generalize b.visitedTerms = visits at tr ⊢
  induction visits with
  | nil => exact .nil
  | cons r rs ih =>
    exact .cons (scalar_close width re im (tr r List.mem_cons_self))
      (ih fun r h => tr r (List.mem_cons_of_mem _ h))

-- Accepted operands, including the asymmetric target of each general Pauli
-- contribution, are read inside both source planes. Native checked integer
-- bit/width agreement is the established fixed machine precondition.
theorem reached_target_in_planes (p : Planes) (b : Batch) (n : Nat)
    (re : p.re.length = 2^n) (im : p.im.length = 2^n)
    (legal : ∀ r ∈ b.visitedTerms, ∀ fq ∈ r.word, fq.2 < n)
    (word : PauliReduction.Word) (reached : Reduction.general word ∈ b.visitedTerms)
    (i : Nat) (li : i ∈ observedBasis p (.general word)) :
    let target := (word.foldl (direct i) (i, (1, 0))).1
    target < p.re.length ∧ target < p.im.length := by
  have hi : i < 2^n := by
    rw [retains_complete_basis p (2^n) re im _] at li
    exact List.mem_range.mp li
  have h := target_in_range n i (i,(1,0)) word hi (legal _ reached)
  simpa [re, im] using h

theorem weighting_reference (part : Bool) (weights : List Pair) (exact : List R) :
    exactLane part weights exact =
      components part (WeightedReduction.reference (exact.map (·, (0 : Rat))) weights) := by
  induction weights generalizing exact with
  | nil => cases part <;> rfl
  | cons w ws ih =>
    cases exact with
    | nil => cases part <;> rfl
    | cons x xs =>
      have tail := ih xs
      cases part <;>
        simp [exactLane, components, WeightedReduction.reference] at tail ⊢ <;>
        rw [← tail]

def mode (version : Fin 3) : Bool := (SourceCPythonWeighted.nativeModes[version.val]?).getD false

theorem checked_modes : (mode 0, mode 1, mode 2) = (false, false, true) := rfl

def native {E : Type} (b : Batch) (admission delivery : Except E Unit)
    (round : R → R) (input : Planes) : PreparedCallTrace.Native E :=
  match admission with
  | .error e => .rejected e
  | .ok () => .committed (delivery.map fun _ => scores round input b)

def result (round : R → R) (limit key : Nat) {E : Type} (closedError badCount : E)
    (before : Slot) (release : Except E Unit) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (b : Batch) (weights : List Pair) (version : Fin 3)
    (admission delivery cleanup wrap : Except E Unit) : PreparedCallTrace.PublicResult E :=
  PreparedCallTrace.invoke limit false closedError (.ok ()) before key release prepare
    account stored (native b admission delivery round) weights badCount cleanup wrap
    (publicWeighted (mode version) round)

/-- Index by the exact release in the authenticated producer, not merely
    by a boolean consistently reused in the result and in its error budget. -/
theorem lane_at_version (version : Fin 3) (round : R → R) (terms : List R) :
    some (laneResult (mode version) round terms) =
      versionedLane version.val round terms := by
  have exactIndex : ∀ v : Fin 3,
      SourceCPythonWeighted.nativeModes[v.val]? = some (mode v) := by decide
  simp [versionedLane, exactIndex, laneResult]

theorem accepted_value (limit key handle width : Nat) {E : Type} (closedError badCount : E)
    (before : Slot) (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (input : Planes) (sameOwner : stored handle = input)
    (select : before = ⟨some key, some handle⟩ ∨ before = ⟨none, none⟩ ∨
      ∃ previous old, before = ⟨some previous, some old⟩ ∧ previous ≠ key)
    (re : input.re.length = width) (im : input.im.length = width)
    (b : Batch) (weights : List Pair) (size : b.requestedWords.length = weights.length)
    (tr : ∀ r ∈ b.visitedTerms, ScalarTrace round input r)
    (version : Fin 3) (cleanup : Except E Unit) (zero : round 0 = 0)
    (idempotent : ∀ x, round (round x) = round x) :
    let machine := scores round input b
    let errs := visitRadii input b.visitedTerms tr
    let exact := b.requestedWords.map (term input.amplitude (List.range width))
    let answer := result round limit key closedError badCount before (.ok ()) (.ok handle) account stored
      b weights version (.ok ()) (.ok ()) cleanup (.ok ())
    answer.slot = ⟨some key, some handle⟩ ∧
      ∃ out, answer.value = .ok out ∧ ∀ part,
        some (components part out) =
          versionedLane version.val round (products round part weights machine) ∧
        |components part out - components part
          (WeightedReduction.reference (exact.map (·, (0 : Rat))) weights)| ≤
          productsRadius round part weights machine errs +
            sumRadius (SourceCPythonWeighted.nativeModes[version.val]?.getD false) round
              (products round part weights machine) := by
  intro machine errs exact answer
  have len : machine.length = weights.length := by
    have w := congrArg List.length (visits_requested_words b)
    simpa [machine, scores, ← size] using w
  have errsLen : machine.length = errs.length := by simp [machine, errs, scores, visit_radii_length]
  let out := (laneResult (mode version) round (products round false weights machine),
              laneResult (mode version) round (products round true weights machine))
  have scoreEq : scores round (stored handle) b = machine :=
    congrArg (fun p => scores round p b) sameOwner
  have same : answer.slot = ⟨some key, some handle⟩ ∧ answer.value = .ok out := by
    rcases select with h | h | ⟨previous, old, h, miss⟩
    all_goals
      simp [answer, result, PreparedCallTrace.invoke, h, PreparedOwnership.acquire, sourceHit,
        PreparedCallTrace.borrow, native, publicWeighted, PreparedCallTrace.values,
        out, scoreEq, len, PreparedOwnership.finishBorrowed, Except.bind, Except.toOption,
        Except.isOk, Except.toBool, Except.map]
    simp [miss, PreparedOwnership.detach, PreparedOwnership.sourceDetach, scoreEq, len]
  refine ⟨same.1, out, same.2, ?_⟩
  intro part
  constructor
  · cases part
    · exact lane_at_version version round _
    · exact lane_at_version version round _
  rw [← weighting_reference part weights exact]
  have bnd := products_bound round part weights exact machine errs
    (per_slot input b tr width re im) errsLen zero idempotent
  have h := lane_bound (mode version) round (products round part weights machine)
    (exactLane part weights exact) (productsRadius round part weights machine errs) bnd
  cases part <;> exact h

theorem first_native_refusal {E : Type} (limit key handle : Nat) (error badCount : E)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (b : Batch) (weights : List Pair) (version : Fin 3)
    (delivery cleanup wrap : Except E Unit) :
    let answer := result round limit key error badCount ⟨some key, some handle⟩ (.ok ()) (.ok handle)
      account stored b weights version (.error error) delivery cleanup wrap
    answer.slot = ⟨none, none⟩ ∧ answer.value = .error error := by
  simp [result, PreparedCallTrace.invoke, PreparedOwnership.acquire, sourceHit,
    PreparedCallTrace.borrow, native, publicWeighted, PreparedCallTrace.values,
    PreparedOwnership.failed_borrow_keeps_primary, Except.bind]

theorem first_readback_refusal {E : Type} (limit key handle : Nat) (error badCount : E)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (b : Batch) (weights : List Pair) (version : Fin 3) (cleanup wrap : Except E Unit) :
    let answer := result round limit key error badCount ⟨some key, some handle⟩ (.ok ()) (.ok handle)
      account stored b weights version (.ok ()) (.error error) cleanup wrap
    answer.slot = ⟨none, none⟩ ∧ answer.value = .error error := by
  simp [result, PreparedCallTrace.invoke, PreparedOwnership.acquire, sourceHit,
    PreparedCallTrace.borrow, native, publicWeighted, PreparedCallTrace.values,
    PreparedOwnership.failed_borrow_keeps_primary, Except.bind, Except.map]

open Lean Elab Command in
run_cmd do
  for name in [
      ``PreparedCpuRoundoff.z_leaf_from_source,
      ``PreparedCpuRoundoff.general_leaf_from_source,
      ``PreparedCpuRoundoff.same_leaf_without_rounding,
      ``PreparedCpuRoundoff.from_machine_rows,
      ``PreparedCpuRoundoff.same_slot,
      ``PreparedCpuRoundoff.reached_target_in_planes,
      ``PreparedCpuRoundoff.lane_at_version,
      ``PreparedCpuRoundoff.accepted_value,
      ``PreparedCpuRoundoff.first_native_refusal,
      ``PreparedCpuRoundoff.first_readback_refusal] do
    let axioms ← Lean.collectAxioms name
    for axiomName in axioms do
      unless axiomName == `propext || axiomName == `Quot.sound || axiomName == `Classical.choice do
        throwError "{name} has unexpected axiom {axiomName}"

end PreparedCpuRoundoff
