import DensityChannelResult
import PreparedCpuRoundoff
import GpuDensityObservable

namespace CpuDensityObservable

open PauliReduction (Factor Word advance)
open RetainedCpuPauli (Precision)
open PreparedCpuRoundoff (components products productsRadius laneResult sumRadius mode)
open PythonWeighted
open scoped BigOperators

structure Matrix where
  precision : Precision
  re : List R
  im : List R

def Matrix.atOffset (rho : Matrix) (i : Nat) : Pair :=
  (rho.re[i]?.getD 0, rho.im[i]?.getD 0)

def Matrix.cell (rho : Matrix) (d i j : Nat) : Pair := rho.atOffset (i*d+j)

def sourceAction (i : Nat) (word : Word) : Nat × Pair :=
  PauliReduction.finish i (word.foldl (PauliReduction.update i) ⟨0,false,0⟩)

def action (i : Nat) (w : Word) : Nat × Pair := w.foldl (advance i) (i,(1,0))

theorem source_action (i : Nat) (word : Word) :
    sourceAction i word = word.foldl (advance i) (i,(1,0)) := by
  unfold sourceAction
  rw [PauliReduction.actions_agree]
  simp [PauliReduction.finish, PauliReduction.phase]

theorem target_range (n i : Nat) (word : Word) (init : Nat × Pair)
    (valid : ∀ t ∈ word, t.2 < n) (src : init.1 < 2^n) :
    (word.foldl (advance i) init).1 < 2^n := by
  induction word generalizing init with
  | nil => exact src
  | cons fq tail ih =>
    refine ih _ (fun t h => valid t (List.mem_cons_of_mem fq h)) ?_
    have pow : 1 <<< fq.2 < 2^n := by
      simpa [Nat.shiftLeft_eq] using Nat.pow_lt_pow_right (by decide) (valid fq List.mem_cons_self)
    cases h : fq.1 <;> simp [advance, h, src, Nat.xor_lt_two_pow src pow]

def pauliOffset (p : Precision) (d i j : Nat) : Nat :=
  match p with
  | .f32 => NativeCpuKraus.pauliOffset32 d i j
  | .f64 => NativeCpuKraus.pauliOffset64 d i j

theorem source_address (p : Precision) (d i j : Nat) :
    pauliOffset p d i j = i*d+j := by cases p <;> rfl

theorem source_in_planes (rho : Matrix) (d i j : Nat) (hi : i < d) (hj : j < d)
    (real : rho.re.length = d*d) (imag : rho.im.length = d*d) :
    pauliOffset rho.precision d i j < rho.re.length ∧
      pauliOffset rho.precision d i j < rho.im.length := by
  have bound : i*d+j < d*d := by
    calc
      i*d+j < i*d+d := by omega
      _ = (i+1)*d := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ d*d := Nat.mul_le_mul_right d (by omega)
  simpa [source_address, real, imag] using bound

def multiplyRow (p : Precision) (round : R → R) (phase value : Pair) : R :=
  match p with
  | .f32 => NativeCpuKraus.pauliLeaf32 round phase.1 phase.2 value.1 value.2
  | .f64 => NativeCpuKraus.pauliLeaf64 round phase.1 phase.2 value.1 value.2

theorem source_row (p : Precision) (round : R → R) (phase value : Pair) :
    multiplyRow p round phase value =
      round (round (phase.1 * value.1) - round (phase.2 * value.2)) := by
  cases p <;> rfl

def machineRow (round : R → R) (rho : Matrix) (d : Nat) (word : Word) (i : Nat) : R :=
  let (target, phase) := sourceAction i word
  multiplyRow rho.precision round phase (rho.atOffset (pauliOffset rho.precision d i target))

theorem row_reads_committed_planes (round : R → R) (rho : Matrix) (d : Nat)
    (word : Word) (i : Nat) :
    machineRow round rho d word i =
      let (j, phase) := action i word
      let entry := rho.cell d i j
      round (round (phase.1 * entry.1) - round (phase.2 * entry.2)) := by
  unfold machineRow action
  rw [source_action]
  obtain ⟨j, phase⟩ := word.foldl (advance i) (i,(1,0))
  simp [source_address, Matrix.cell, source_row]

theorem trace_reads_committed_real (rho : Matrix) (d i : Nat) :
    (rho.atOffset (NativeCpuKraus.traceOffset d i)).1 = (rho.cell d i i).1 := rfl

def step (round : R → R) (s : Lane) (x : R) : Lane :=
  let result := NativeCpuKraus.realFoldStep round s.hi s.lo x
  ⟨result.1, result.2⟩

theorem update_order (round : R → R) (s : Lane) (x : R) :
    step round s x = compensatedStep round s x := by
  rfl

def reduce (round : R → R) (xs : List R) : R :=
  let s := xs.foldl (step round) ⟨0,0⟩
  NativeCpuKraus.realFoldFinish round s.hi s.lo

def reductionResidual (round : R → R) (xs : List R) : R :=
  let s := xs.foldl (compensatedStep round) ⟨0,0⟩
  compensationBudget round ⟨0,0⟩ xs + |round s.value - s.value|

theorem reduction_bound (round : R → R) (xs : List R) :
    |reduce round xs - xs.sum| ≤ reductionResidual round xs := by
  have update : step round = compensatedStep round := by
    funext s x
    exact update_order round s x
  rw [reduce, update, reductionResidual]
  let s := xs.foldl (compensatedStep round) ⟨0,0⟩
  have hist : s.value = xs.sum + compensationDrift round ⟨0,0⟩ xs := by
    have zero : (Lane.mk 0 0).value = 0 := by simp [Lane.value]
    simpa only [s, zero, zero_add] using arbitrary_compensated_history round ⟨0,0⟩ xs
  change |round s.value - xs.sum| ≤ compensationBudget round ⟨0,0⟩ xs +
    |round s.value - s.value|
  rw [show round s.value - xs.sum = (round s.value - s.value) +
      compensationDrift round ⟨0,0⟩ xs by rw [hist]; ring]
  exact (abs_add_le _ _).trans
    ((add_le_add (le_refl _) (compensated_drift_bounded round ⟨0,0⟩ xs)).trans_eq (add_comm _ _))

/-- Both native result requests use the same final matrix. Identity consumes
    the independently checked raw trace, not a Pauli slot or constant 1. -/
def nativeTrace (round : R → R) (rho : Matrix) (d : Nat) : R :=
  reduce round ((List.range d).map fun i => (rho.atOffset (NativeCpuKraus.traceOffset d i)).1)

def nativePauli (round : R → R) (rho : Matrix) (d : Nat) (word : Word) : R :=
  reduce round ((List.range d).map (machineRow round rho d word))

def idealPauli (rho : Nat → Nat → Pair) (d : Nat) (word : Word) : R :=
  GpuDensityObservable.rawTrace d rho (fun i => (action i word).1) (fun i => (action i word).2)

theorem raw_trace_identity (rho : Nat → Nat → Pair) (d : Nat) :
    idealPauli rho d [] = ∑ i ∈ Finset.range d, (rho i i).1 := by
  exact GpuDensityObservable.identity_is_raw_diagonal d rho


def rowRadius (round : R → R) (phase stored : Pair) (δ : R) : R :=
  let a := phase.1 * stored.1
  let b := phase.2 * stored.2
  let diff := round a - round b
  (|phase.1| + |phase.2|)*δ +
    (|round a - a| + |round b - b| + |round diff - diff|)

theorem rounded_entry (round : R → R) (phase stored ideal : Pair) (δ : R)
    (real : |stored.1 - ideal.1| ≤ δ) (imag : |stored.2 - ideal.2| ≤ δ) :
    |round (round (phase.1*stored.1) - round (phase.2*stored.2)) -
      GpuDensityObservable.realProduct phase ideal| ≤ rowRadius round phase stored δ := by
  let a := phase.1 * stored.1
  let b := phase.2 * stored.2
  let x := phase.1 * (stored.1 - ideal.1)
  let y := phase.2 * (stored.2 - ideal.2)
  have input : |x-y| ≤ (|phase.1| + |phase.2|)*δ := by
    exact (abs_sub _ _).trans
      (by rw [show |x| = |phase.1| * |stored.1-ideal.1| by exact abs_mul _ _,
             show |y| = |phase.2| * |stored.2-ideal.2| by exact abs_mul _ _, add_mul]
          exact add_le_add (mul_le_mul_of_nonneg_left real (abs_nonneg _))
            (mul_le_mul_of_nonneg_left imag (abs_nonneg _)))
  have operations :
      |(round a - a) - (round b - b) + (round (round a - round b) - (round a - round b))| ≤
        |round a - a| + |round b - b| + |round (round a - round b) - (round a - round b)| :=
    (abs_add_le _ _).trans (add_le_add (abs_sub _ _) (le_refl _))
  unfold rowRadius GpuDensityObservable.realProduct
  rw [show round (round (phase.1*stored.1) - round (phase.2*stored.2)) -
      (phase.1*ideal.1 - phase.2*ideal.2) =
      (x-y) + ((round a-a) - (round b-b) + (round (round a-round b) - (round a-round b)))
      by dsimp [x,y,a,b]; ring]
  exact (abs_add_le _ _).trans (add_le_add input operations)

private theorem range_gap (d : Nat) (machine exact radius : Nat → R)
    (eachBound : ∀ i < d, |machine i - exact i| ≤ radius i) :
    |((List.range d).map machine).sum - ∑ i ∈ Finset.range d, exact i| ≤
      ∑ i ∈ Finset.range d, radius i := by
  induction d with
  | zero => simp
  | succ d ih =>
    simp only [List.range_succ, List.map_append, List.map_cons, List.map_nil, List.sum_append,
      List.sum_cons, List.sum_nil, add_zero, Finset.sum_range_succ]
    rw [show ((List.range d).map machine).sum + machine d -
      ((∑ i ∈ Finset.range d, exact i) + exact d) =
      (((List.range d).map machine).sum - ∑ i ∈ Finset.range d, exact i) +
      (machine d - exact d) by ring]
    exact (abs_add_le _ _).trans (add_le_add (ih fun i hi => eachBound i (by omega))
      (eachBound d (by omega)))

def CellBound (stored : Matrix) (ideal : Nat → Nat → Pair) (d : Nat) (δ : R) : Prop :=
  ∀ i < d, ∀ j < d, |(stored.cell d i j).1 - (ideal i j).1| ≤ δ ∧
    |(stored.cell d i j).2 - (ideal i j).2| ≤ δ

def traceRadius (round : R → R) (rho : Matrix) (d : Nat) (δ : R) : R :=
  (∑ _i ∈ Finset.range d, δ) +
    reductionResidual round ((List.range d).map fun i => (rho.atOffset (NativeCpuKraus.traceOffset d i)).1)

def pauliRadius (round : R → R) (rho : Matrix) (d : Nat) (word : Word) (δ : R) : R :=
  (∑ i ∈ Finset.range d, let (j, phase) := action i word
    rowRadius round phase (rho.cell d i j) δ) +
    reductionResidual round ((List.range d).map (machineRow round rho d word))

theorem raw_trace_bound (round : R → R) (rho : Matrix) (ideal : Nat → Nat → Pair)
    (d : Nat) (δ : R) (cells : CellBound rho ideal d δ) :
    |nativeTrace round rho d - idealPauli ideal d []| ≤ traceRadius round rho d δ := by
  rw [raw_trace_identity]
  unfold nativeTrace traceRadius
  let xs := (List.range d).map fun i => (rho.atOffset (NativeCpuKraus.traceOffset d i)).1
  have bound := range_gap d (fun i => (rho.atOffset (NativeCpuKraus.traceOffset d i)).1)
    (fun i => (ideal i i).1) (fun _ => δ)
    (fun i hi => by rw [trace_reads_committed_real]; exact (cells i hi i hi).1)
  change |reduce round xs - _| ≤ _ + reductionResidual round xs
  rw [show reduce round xs - _ = (xs.sum - ∑ i ∈ Finset.range d, (ideal i i).1) +
      (reduce round xs - xs.sum) by ring]
  exact (abs_add_le _ _).trans (add_le_add bound (reduction_bound round xs))

theorem pauli_bound (round : R → R) (rho : Matrix) (ideal : Nat → Nat → Pair)
    (d : Nat) (word : Word) (δ : R) (cells : CellBound rho ideal d δ)
    (width : ∃ n, d = 2^n ∧ ∀ f ∈ word, f.2 < n) :
    |nativePauli round rho d word - idealPauli ideal d word| ≤ pauliRadius round rho d word δ := by
  have valid : ∀ i < d, (action i word).1 < d := by
    rcases width with ⟨n, hw, valid⟩
    subst d
    exact fun i h => target_range n i word (i,(1,0)) valid h
  unfold idealPauli
  rw [GpuDensityObservable.trace_as_leaves _ _ _ _ valid]
  let leaf := fun i => GpuDensityObservable.realProduct (action i word).2 (ideal i (action i word).1)
  let budget := fun i => rowRadius round (action i word).2 (rho.cell d i (action i word).1) δ
  have eachBound i (hi : i < d) : |machineRow round rho d word i - leaf i| ≤ budget i := by
    rw [row_reads_committed_planes]
    obtain ⟨a,b⟩ := cells i hi (action i word).1 (valid i hi)
    exact rounded_entry round (action i word).2 _ _ δ a b
  have entry := range_gap d (machineRow round rho d word) leaf budget eachBound
  let xs := (List.range d).map (machineRow round rho d word)
  change |reduce round xs - ∑ i ∈ Finset.range d, leaf i| ≤
    (∑ i ∈ Finset.range d, budget i) + reductionResidual round xs
  rw [show reduce round xs - _ = (xs.sum - ∑ i ∈ Finset.range d, leaf i) +
      (reduce round xs - xs.sum) by ring]
  exact (abs_add_le _ _).trans (add_le_add entry (reduction_bound round xs))


abbrev Terms := List (Option Word × Pair)

def requestWords (terms : Terms) : List Word := terms.filterMap Prod.fst

-- The public identity does not advance the native Pauli iterator.
def readSlots (trace : R) : Terms → List R → Option (List R)
  | [], _ => some []
  | (none, _) :: terms, values => (readSlots trace terms values).map (trace :: ·)
  | (some _, _) :: terms, x :: xs => (readSlots trace terms xs).map (x :: ·)
  | (some _, _) :: _, [] => none

theorem reads_requested (trace : R) (observe : Word → R) (terms : Terms) :
    readSlots trace terms ((requestWords terms).map observe) =
      some (terms.map fun t => t.1.elim trace observe) := by
  induction terms with
  | nil => rfl
  | cons t ts ih =>
    obtain ⟨term, _⟩ := t
    unfold requestWords at ih
    cases term <;> simp [requestWords, readSlots, ih]

def observedScores (round : R → R) (rho : Matrix) (d : Nat) (terms : Terms) : List R :=
  terms.map fun t => t.1.elim (nativeTrace round rho d) (nativePauli round rho d)

def referenceScores (rho : Nat → Nat → Pair) (d : Nat) (terms : Terms) : List R :=
  terms.map fun t => idealPauli rho d (t.1.getD [])

def scoreRadii (round : R → R) (rho : Matrix) (d : Nat) (δ : R) (terms : Terms) : List R :=
  terms.map fun t => t.1.elim (traceRadius round rho d δ) (fun w => pauliRadius round rho d w δ)

theorem slot_errors (round : R → R) (rho : Matrix) (ideal : Nat → Nat → Pair) (n : Nat)
    (terms : Terms) (δ : R) (cells : CellBound rho ideal (2^n) δ)
    (legal : ∀ word ∈ requestWords terms, ∀ f ∈ word, f.2 < n) :
    List.Forall₂ (fun x (y, ε) => |y-x| ≤ ε)
      (referenceScores ideal (2^n) terms)
      ((observedScores round rho (2^n) terms).zip (scoreRadii round rho (2^n) δ terms)) := by
  induction terms with
  | nil => exact .nil
  | cons t ts ih =>
    rcases t with ⟨word, w⟩
    cases word with
    | none =>
      exact .cons (raw_trace_bound round rho ideal (2^n) δ cells)
        (ih fun b hb => legal b (by simpa [requestWords] using hb))
    | some word =>
      have ok : ∀ f ∈ word, f.2 < n := legal word (by simp [requestWords])
      exact .cons (pauli_bound round rho ideal (2^n) word δ cells ⟨n, rfl, ok⟩)
        (ih fun b hb => legal b (by simp only [requestWords]; exact List.mem_cons_of_mem _ hb))

-- Each callback computes its own result; it is not given a public value
-- or a final-state equality. A successful channel moves its destination
-- into the live slot, whereas a checked gate updates the existing slot.
inductive Step (E : Type) where
  | gate (apply : Matrix → Except E Matrix)
  | channel (apply : Matrix → Except E Matrix)

def executeStep {E : Type} (rho : Matrix) : Step E → Except E Matrix
  | .gate apply => apply rho
  | .channel apply => (apply rho).map fun next =>
    match rho.precision with
    | .f32 => NativeCpuKraus.committed32 next
    | .f64 => NativeCpuKraus.committed64 next

def execute {E : Type} : Except E Matrix → List (Step E) → Except E Matrix
  | result, [] => result
  | result, head :: tail => execute (result.bind (executeStep · head)) tail

theorem execute_append {E : Type} (start : Except E Matrix) (pre suffix : List (Step E)) :
    execute start (pre ++ suffix) = execute (execute start pre) suffix := by
  induction pre generalizing start with
  | nil => rfl
  | cons head tail ih => exact ih (start.bind (executeStep · head))

theorem channel_handoff {E : Type} (before : Matrix) (apply : Matrix → Except E Matrix)
    (rest : List (Step E)) :
    execute (.ok before) (.channel apply :: rest) = execute (apply before) rest := by
  cases h : apply before <;> cases hp : before.precision <;>
    simp [execute, executeStep, Except.bind, Except.map, h, hp, NativeCpuKraus.committed32,
      NativeCpuKraus.committed64]

theorem execution_first_failure {E : Type} (e : E) (steps : List (Step E)) :
    execute (.error e) steps = .error e := by
  induction steps with
  | nil => rfl
  | cons _ _ ih => simpa only [execute, Except.bind] using ih

/-- Successful crossed slots are built from the single committed matrix. The
    opaque guards here carry typed failures, not externally supplied scores
    (nor an externally supplied rounded or ideal public result). -/
def publish {E : Type} (round : R → R) (version : Fin 3) (d : Nat) (terms : Terms)
    (committed : Except E Matrix) (traceOK : R → Except E Unit) (reserve : Except E Unit)
    (validate : List R → Except E Unit) : Except E (Option Pair) := do
  let rho ← committed
  let trace := nativeTrace round rho d
  let slots := (requestWords terms).map (nativePauli round rho d)
  let ready ← DensityChannelResult.finish ((traceOK trace).map fun _ => trace) false (.ok ())
    (reserve.bind fun _ => (validate slots).map fun _ => slots)
  let weights := terms.map Prod.snd
  return (readSlots ready.1 terms ready.2.2).map fun values =>
    (laneResult (mode version) round (products round false weights values),
     laneResult (mode version) round (products round true weights values))

theorem early_failure {E : Type} (round : R → R) (version : Fin 3) (d : Nat)
    (terms : Terms) (rho : Matrix) (err : E)
    (traceOK : R → Except E Unit) (reserve : Except E Unit)
    (validate : List R → Except E Unit)
    (traceError : traceOK (nativeTrace round rho d) = .error err) :
    publish round version d terms (.error err) traceOK reserve validate = .error err ∧
    publish round version d terms (.ok rho) traceOK reserve validate = .error err := by
  exact ⟨rfl, by simp [publish, traceError, DensityChannelResult.finish, Except.map, Except.bind,
    Bind.bind]⟩

theorem late_failure {E : Type} (round : R → R) (version : Fin 3) (d : Nat)
    (terms : Terms) (rho : Matrix) (err : E)
    (traceOK : R → Except E Unit) (validate : List R → Except E Unit)
    (traceGood : traceOK (nativeTrace round rho d) = .ok ())
    (bad : validate ((requestWords terms).map (nativePauli round rho d)) = .error err) :
    publish round version d terms (.ok rho) traceOK (.error err) validate = .error err ∧
    publish round version d terms (.ok rho) traceOK (.ok ()) validate = .error err := by
  simp [publish, traceGood, DensityChannelResult.finish, Except.map, Except.bind, Bind.bind,
    bad]

theorem same_matrix_public_value {E : Type} (round : R → R) (version : Fin 3) (n : Nat)
    (terms : Terms) (rho : Matrix) (ideal : Nat → Nat → Pair) (δ : R)
    (cells : CellBound rho ideal (2^n) δ)
    (legal : ∀ word ∈ requestWords terms, ∀ f ∈ word, f.2 < n)
    (traceOK : R → Except E Unit) (validate : List R → Except E Unit)
    (traceGood : traceOK (nativeTrace round rho (2^n)) = .ok ())
    (slotsGood : validate ((requestWords terms).map (nativePauli round rho (2^n))) = .ok ())
    (zero : round 0 = 0) (idem : ∀ x, round (round x) = round x) :
    let weights := terms.map Prod.snd
    let machine := observedScores round rho (2^n) terms
    let reference := WeightedReduction.reference ((referenceScores ideal (2^n) terms).map (·, 0)) weights
    ∃ out, publish round version (2^n) terms (.ok rho) traceOK (.ok ()) validate = .ok (some out) ∧
      ∀ part,
        some (components part out) = versionedLane version.val round (products round part weights machine) ∧
        |components part out - components part reference| ≤
          productsRadius round part weights machine (scoreRadii round rho (2^n) δ terms) +
          sumRadius (SourceCPythonWeighted.nativeModes[version.val]?.getD false) round
            (products round part weights machine) := by
  intro weights machine reference
  let out := (laneResult (mode version) round (products round false weights machine),
              laneResult (mode version) round (products round true weights machine))
  have read : readSlots (nativeTrace round rho (2^n)) terms
      ((requestWords terms).map (nativePauli round rho (2^n))) = some machine :=
    reads_requested _ _ _
  refine ⟨out, ?_, ?_⟩
  · simp [publish, traceGood, slotsGood, DensityChannelResult.finish, Except.map,
      Except.bind, Bind.bind, Pure.pure, Except.pure, read, out, weights]
  intro part
  constructor
  · cases part
    · exact PreparedCpuRoundoff.lane_at_version version round _
    · exact PreparedCpuRoundoff.lane_at_version version round _
  change |components part out - components part
    (WeightedReduction.reference ((referenceScores ideal (2^n) terms).map (·, 0)) weights)| ≤ _
  rw [← PreparedCpuRoundoff.weighting_reference]
  have shape : machine.length = (scoreRadii round rho (2^n) δ terms).length := by
    simp [machine, observedScores, scoreRadii]
  have productsBound := PreparedCpuRoundoff.products_bound round part weights
    (referenceScores ideal (2^n) terms) machine _ (slot_errors round rho ideal n terms δ cells legal)
    shape zero idem
  have h := PreparedCpuRoundoff.lane_bound (mode version) round _ _ _ productsBound
  cases part <;> exact h

/-- Model the source's single output-consuming tail after successful scheduling.
    Allocation/gate/channel effects remain explicit supplied typed primitives. -/
def observeRun {E : Type} (round : R → R) (version : Fin 3) (d : Nat) (terms : Terms)
    (initial : Except E Matrix) (steps : List (Step E)) (traceOK : R → Except E Unit)
    (reserve : Except E Unit) (validate : List R → Except E Unit) : Except E (Option Pair) :=
  publish round version d terms (execute initial steps) traceOK reserve validate

theorem run_first_failure {E : Type} (round : R → R) (version : Fin 3) (d : Nat)
    (terms : Terms) (before : Matrix) (apply : Matrix → Except E Matrix) (e : E)
    (steps : List (Step E)) (traceOK : R → Except E Unit) (reserve : Except E Unit)
    (validate : List R → Except E Unit) (failure : apply before = .error e) :
    observeRun round version d terms (.error e) steps traceOK reserve validate = .error e ∧
    observeRun round version d terms (.ok before) (.channel apply :: steps)
      traceOK reserve validate = .error e := by
  constructor
  · rw [observeRun, execution_first_failure]
    rfl
  · rw [observeRun, channel_handoff, failure, execution_first_failure]
    rfl

theorem consumed_channel_result {E : Type} (round : R → R) (version : Fin 3)
    (n : Nat) (terms : Terms) (start : Except E Matrix) (pre : List (Step E))
    (before dst : Matrix) (apply : Matrix → Except E Matrix)
    (ideal : Nat → Nat → Pair) (δ : R)
    (reached : execute start pre = .ok before) (applied : apply before = .ok dst)
    (cells : CellBound dst ideal (2^n) δ)
    (legal : ∀ word ∈ requestWords terms, ∀ f ∈ word, f.2 < n)
    (traceOK : R → Except E Unit) (validate : List R → Except E Unit)
    (traceGood : traceOK (nativeTrace round dst (2^n)) = .ok ())
    (slotsGood : validate ((requestWords terms).map (nativePauli round dst (2^n))) = .ok ())
    (zero : round 0 = 0) (idem : ∀ x, round (round x) = round x) :
    let weights := terms.map Prod.snd
    let machine := observedScores round dst (2^n) terms
    let reference := WeightedReduction.reference ((referenceScores ideal (2^n) terms).map (·, 0)) weights
    ∃ out, observeRun round version (2^n) terms start (pre ++ [.channel apply])
        traceOK (.ok ()) validate = .ok (some out) ∧
      ∀ part,
        some (components part out) = versionedLane version.val round (products round part weights machine) ∧
        |components part out - components part reference| ≤
          productsRadius round part weights machine (scoreRadii round dst (2^n) δ terms) +
          sumRadius (SourceCPythonWeighted.nativeModes[version.val]?.getD false) round
            (products round part weights machine) := by
  unfold observeRun
  rw [execute_append, reached, channel_handoff, applied]
  exact same_matrix_public_value round version n terms dst ideal δ cells legal traceOK validate
    traceGood slotsGood zero idem

end CpuDensityObservable
