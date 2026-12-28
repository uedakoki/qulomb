namespace RetainedCpuPauli

open PauliReduction ScalarAngle PreparedOwnership

abbrev Precision := PreparedAccounting.Precision

-- These are the decoded *stored* planes. Conversion to exact rationals
-- forgets signed zero, not a basis index or a component.
structure Planes where
  precision : Precision
  re : List Rat
  im : List Rat

def Planes.amplitude (p : Planes) (i : Nat) : C :=
  (p.re[i]?.getD 0, p.im[i]?.getD 0)

inductive Reduction
  | z (qubits : List Nat)
  | general (word : Word)

def Reduction.word : Reduction → Word
  | .z qs => qs.map (.z, ·)
  | .general word => word

-- Both precision routes use the real-plane length and one shared basis loop.
def observedBasis (p : Planes) : Reduction → List Nat
  | .z _ => match p.precision with
    | .f32 => retainedZBasis32 p.re.length
    | .f64 => retainedZBasis64 p.re.length
  | .general _ => retainedPauliBasis p.re.length

theorem retains_complete_basis (p : Planes) (width : Nat)
    (re : p.re.length = width) (_im : p.im.length = width) (r : Reduction) :
    observedBasis p r = List.range width := by
  rcases p with ⟨precision, real, imag⟩
  cases precision <;> cases r <;>
    simp_all [observedBasis, retainedZBasis32, retainedZBasis64, retainedPauliBasis]

-- Mirrors the checked shift/xor parity leaf, not a contraction supplied by
-- the caller. The sign is exact in either native precision.
def sign (odd : Bool) : Rat := if odd then -1 else 1

def parityStep (source : Nat) (odd : Bool) (q : Nat) : Bool := odd ^^ source.testBit q

def observedZ (p : Planes) (qs : List Nat) (i : Nat) : Rat :=
  let a := p.amplitude i
  sourceCpu a a (retainedZSign (qs.foldl (parityStep i) false), 0)

-- The matrix action is an independent reference for the shared mask producer.
def direct (source : Nat) (acc : Nat × C) : Factor × Nat → Nat × C
  | (.x,q) => (acc.1 ^^^ (1 <<< q), acc.2)
  | (.y,q) => (acc.1 ^^^ (1 <<< q),
      (-acc.2.2 * sign (source.testBit q), acc.2.1 * sign (source.testBit q)))
  | (.z,q) =>
    if source.testBit q then (acc.1, (-acc.2.1,-acc.2.2)) else acc

private theorem direct_is_action (source target : Nat) (r i : Rat) (f : Factor) (q : Nat) :
    direct source (target,(r,i)) (f,q) = advance source (target,(r,i)) (f,q) := by
  cases f <;> cases h : source.testBit q <;>
    simp [direct, advance, sign, localPhase, phaseMul, h] <;> grind

theorem direct_word (source : Nat) (acc : Nat × C) (word : Word) :
    word.foldl (direct source) acc = word.foldl (advance source) acc := by
  induction word generalizing acc with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨target,r,i⟩ := acc
    obtain ⟨factor,q⟩ := head
    simp only [List.foldl_cons, direct_is_action, ih]

-- Every position in the compiled loop can be read from both admitted
-- planes. A legal Pauli target flip cannot leave the same basis.
theorem target_in_range (n source : Nat) (acc : Nat × C) (word : Word)
    (start : acc.1 < 2^n) (legal : ∀ fq ∈ word, fq.2 < n) :
    (word.foldl (direct source) acc).1 < 2^n := by
  induction word generalizing acc with
  | nil => exact start
  | cons head tail ih =>
    obtain ⟨f, q⟩ := head
    simp only [List.foldl_cons]
    apply ih
    · have mask : 1 <<< q < 2^n := by
        rw [Nat.shiftLeft_eq, Nat.one_mul]
        exact Nat.pow_lt_pow_right (by decide) (legal _ List.mem_cons_self)
      have flipped := Nat.xor_lt_two_pow start mask
      cases f <;> simp_all [direct]
      split <;> exact start
    · exact fun fq h => legal fq (List.mem_cons_of_mem _ h)

private theorem z_word (source : Nat) (odd : Bool) (qs : List Nat) :
    (qs.map (Factor.z, ·)).foldl (advance source) (source,(sign odd,0)) =
      (source,(sign (qs.foldl (parityStep source) odd),0)) := by
  induction qs generalizing odd with
  | nil => rfl
  | cons q tail ih =>
    simp only [List.map_cons, List.foldl_cons]
    have one : advance source (source,(sign odd,0)) (.z,q) =
        (source,(sign (parityStep source odd q),0)) := by
      cases odd <;> cases h : source.testBit q <;>
        simp [advance, localPhase, phaseMul, sign, parityStep, h] <;> decide +kernel
    rw [one, ih]

def observedContribution (p : Planes) (r : Reduction) (i : Nat) : Rat :=
  match r with
  | .z qs => observedZ p qs i
  | .general word =>
    let (target, phase) := finish i (word.foldl (update i) ⟨0,false,0⟩)
    sourceCpu (p.amplitude target) (p.amplitude i) phase

theorem same_contribution (p : Planes) (r : Reduction) (i : Nat) :
    observedContribution p r i =
      let (target, phase) := r.word.foldl (advance i) (i,(1,0))
      (inner (p.amplitude target) (phaseMul phase (p.amplitude i))).1 := by
  cases r with
  | general word =>
    simp only [observedContribution, Reduction.word, actions_agree]
    have start : finish i ⟨0,false,0⟩ = (i,(1,0)) := by simp [PauliReduction.finish, phase]
    rw [start]
    exact cpu_contraction _ _ _
  | z qs =>
    simp only [observedContribution, Reduction.word]
    have phase := z_word i false qs
    change (qs.map (Factor.z, ·)).foldl (advance i) (i,(1,0)) = _ at phase
    rw [phase]
    rcases h : p.amplitude i with ⟨real,imag⟩
    have sourceSign (odd : Bool) : retainedZSign odd = sign odd := by
      cases odd <;> rfl
    simp [observedZ, sourceSign, sourceCpu, inner, phaseMul, h] <;> grind

def exactJobs (p : Planes) (r : Reduction) : List Rat :=
  (observedBasis p r).map (observedContribution p r)

theorem exact_score (p : Planes) (width : Nat)
    (re : p.re.length = width) (im : p.im.length = width) (r : Reduction) :
    (exactJobs p r).sum = term p.amplitude (List.range width) r.word := by
  rw [exactJobs, retains_complete_basis p width re im r, term]
  congr 1
  apply List.map_congr_left
  intro i _
  rw [same_contribution, contraction]

private theorem unit_total (unit : Rat) (rows : List Accumulation.Contribution) :
    (rows.map (fun row => unit * (row.exact : Rat))).sum =
      unit * (Accumulation.exactTotal rows : Rat) := by
  induction rows with
  | nil => simp [Accumulation.exactTotal]
  | cons row tail ih =>
    simp only [Accumulation.exactTotal, List.map_cons, List.sum_cons, Rat.intCast_add,
      Rat.mul_add] at *
    rw [ih]

-- Reuse the signed Neumaier bound on the actual ascending work list.
-- A common positive dyadic unit represents exact/stored finite operands.
-- The row equality connects every exact contribution in order, not a
-- supplied final score. Hardware rounding/representability remain premises.
theorem finite_score (p : Planes) (width : Nat)
    (re : p.re.length = width) (im : p.im.length = width) (r : Reduction)
    (rows : List Accumulation.Contribution) (unit : Rat) (unitNonnegative : 0 ≤ unit)
    (round : Int → Int)
    (inputs : rows.map (fun row => unit * (row.exact : Rat)) = exactJobs p r)
    (bounds : Accumulation.traceBound round rows ⟨0, 0⟩)
    (finishRadius : Int)
    (finish : let out := rows.foldl (Accumulation.step round) ⟨0, 0⟩
      MeasurementRoundoff.within (round (out.main + out.correction))
        (out.main + out.correction) finishRadius) :
    let out := rows.foldl (Accumulation.step round) ⟨0, 0⟩
    close (unit * (round (out.main + out.correction) : Rat))
      (term p.amplitude (List.range width) r.word)
      (unit * ((Accumulation.errorTotal rows + finishRadius : Int) : Rat)) := by
  have exactSum := (unit_total unit rows).symm.trans
    ((congrArg List.sum inputs).trans (exact_score p width re im r))
  have actual := Accumulation.finish_error round rows bounds finishRadius finish
  dsimp only at actual ⊢
  rw [← exactSum]
  unfold MeasurementRoundoff.within at actual
  unfold close
  have sub (a b : Rat) : unit * a - unit * b = unit * (a-b) := by grind
  rw [sub, ← Rat.mul_add, ← Rat.intCast_sub, ← Rat.intCast_add]
  exact ⟨Rat.mul_le_mul_of_nonneg_left (Rat.intCast_le_intCast.mpr actual.1) unitNonnegative,
    Rat.mul_le_mul_of_nonneg_left (Rat.intCast_le_intCast.mpr actual.2) unitNonnegative⟩

inductive Batch
  | singleZ (qubits : List Nat)
  | multiZ (terms : List (List Nat))
  | general (terms : List Word)

def Batch.terms : Batch → List Reduction
  | .singleZ qubits => [.z qubits]
  | .multiZ terms => terms.map .z
  | .general terms => terms.map .general

-- The specification refers to the argument in the caller's original order,
-- not to the prepared adapter's conversion or the native visits.
def Batch.requestedWords : Batch → List Word
  | .singleZ qubits => [qubits.map (Factor.z, ·)]
  | .multiZ terms => terms.map (List.map (Factor.z, ·))
  | .general words => words

def Batch.visitedTerms (b : Batch) : List Reduction :=
  match b with
  | .singleZ _ => b.terms
  | .multiZ _ => cpuZ b.terms
  | .general _ => cpuPauli b.terms

theorem visits_requested_words (b : Batch) :
    b.visitedTerms.map Reduction.word = b.requestedWords := by
  cases b with
  | singleZ qs => rfl
  | multiZ terms => simp [Batch.visitedTerms, Batch.terms, Batch.requestedWords, Reduction.word, cpuZ]
  | general terms =>
    simp [Batch.visitedTerms, Batch.terms, Batch.requestedWords, Reduction.word, cpuPauli,
      Function.comp_def]

def exactScores (p : Planes) (batch : Batch) : List Rat :=
  batch.visitedTerms.map fun r => (exactJobs p r).sum

theorem scores_for_requested_words (p : Planes) (width : Nat)
    (re : p.re.length = width) (im : p.im.length = width) (batch : Batch) :
    exactScores p batch = batch.requestedWords.map (term p.amplitude (List.range width)) := by
  rw [← visits_requested_words batch, List.map_map]
  unfold exactScores
  apply List.map_congr_left
  intro r _
  exact exact_score p width re im r

-- The checked CPU branch uses the selected stored planes only after the
-- native preflight/reserve succeeds. The wrapper can fail after commitment;
-- it does not introduce another acquisition or native execution.
def nativeReply {E : Type} (preflight handoff : Except E Unit)
    (batch : Batch) (p : Planes) : PreparedCallTrace.Native E :=
  match preflight with
  | .error err => .rejected err
  | .ok _ => .committed (handoff.map fun _ => exactScores p batch)

theorem retained_native_rejection (limit : Nat) {E : Type} (slot : Slot)
    (accounting : PreparedAccounting.Owner) (err badCount : E)
    (batch : Batch) (p : Planes) (weights : List WeightedReduction.C)
    (handoff cleanup wrap : Except E Unit) :
    let result := PreparedCallTrace.borrow limit slot accounting
      (nativeReply (.error err) handoff batch p) weights badCount cleanup wrap
      PreparedCallTrace.weighted p.precision
    result.slot = ⟨none, none⟩ ∧ result.actions = closeActions slot.handle ∧
      result.charged = 0 ∧ result.value = .error err := by
  have loss := PreparedCallTrace.native_rejection limit slot accounting err
    weights badCount cleanup wrap p.precision
  exact ⟨loss.1, loss.2.1, loss.2.2.2.2⟩

theorem retained_native_charge (limit : Nat) {E : Type} (slot : Slot)
    (accounting : PreparedAccounting.Owner) (badCount : E)
    (batch : Batch) (p : Planes) (weights : List WeightedReduction.C)
    (handoff cleanup wrap : Except E Unit)
    (shape : weights.length = batch.requestedWords.length)
    (live : accounting.live = true)
    (fits : accounting.counters.estimate + p.precision.bytes * weights.length ≤ limit ∧
      accounting.counters.actual + p.precision.bytes * weights.length ≤ limit) :
    let result := PreparedCallTrace.borrow limit slot accounting
      (nativeReply (.ok ()) handoff batch p) weights badCount cleanup wrap
      PreparedCallTrace.weighted p.precision
    let charge := p.precision.bytes * batch.requestedWords.length
    result.charged = batch.requestedWords.length ∧ result.owner.counters =
      ⟨accounting.counters.estimate + charge, accounting.counters.actual + charge⟩ := by
  rw [← shape]
  exact PreparedCallTrace.committed_charge p.precision limit slot accounting
    (handoff.map fun _ => exactScores p batch) weights badCount cleanup wrap live fits

#print axioms retained_native_charge

-- In the exact arithmetic interpretation the selected stored planes
-- construct the scores; they are not an already-correct callback input.
theorem retained_hit_exact (limit key handle width : Nat) {E : Type}
    (closedError badCount : E) (release : Except E Unit) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes) (prepared current : Planes)
    (re : current.re.length = width) (im : current.im.length = width)
    (sameOwner : stored handle = prepared) (immutablePayload : prepared = current)
    (batch : Batch) (weights : List WeightedReduction.C)
    (shape : batch.requestedWords.length = weights.length) (cleanup wrap : Except E Unit) :
    PreparedCallTrace.invoke limit false closedError (.ok ()) ⟨some key, some handle⟩ key
      release prepare account stored (nativeReply (.ok ()) (.ok ()) batch)
      weights badCount cleanup wrap =
    ⟨⟨some key, some handle⟩, [], wrap.map (fun _ =>
      WeightedReduction.reference
        (batch.requestedWords.map fun word => (term current.amplitude (List.range width) word, (0 : Rat))) weights)⟩ := by
  have scores := scores_for_requested_words current width re im batch
  have length : (exactScores current batch).length = weights.length := by simpa [scores] using shape
  rw [PreparedCallTrace.immutable_hit limit closedError key handle release prepare account stored
    (nativeReply (.ok ()) (.ok ()) batch) prepared current sameOwner immutablePayload
    (exactScores current batch) rfl weights badCount cleanup wrap length, scores]
  simp only [List.map_map, Function.comp_def]

-- Demand successful borrow and the independent term sequence at the usual
-- typed boundary, rather than just collecting the theorem names.
example (limit key handle width : Nat) {E : Type} (closedError badCount : E)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes) (prepared current : Planes)
    (re : current.re.length = width) (im : current.im.length = width)
    (sameOwner : stored handle = prepared) (immutablePayload : prepared = current)
    (batch : Batch) (weights : List WeightedReduction.C)
    (shape : batch.requestedWords.length = weights.length) (cleanup : Except E Unit) :
    let result := PreparedCallTrace.invoke limit false closedError (.ok ()) ⟨some key, some handle⟩ key
      (.ok ()) (.ok handle) account stored (nativeReply (.ok ()) (.ok ()) batch)
      weights badCount cleanup (.ok ())
    result.slot = ⟨some key, some handle⟩ ∧ result.actions = [] ∧ result.value =
      .ok (WeightedReduction.reference
        (batch.requestedWords.map fun word => (term current.amplitude (List.range width) word, (0 : Rat))) weights) := by
  dsimp only
  rw [retained_hit_exact limit key handle width closedError badCount (.ok ()) (.ok handle)
    account stored prepared current re im sameOwner immutablePayload batch weights shape cleanup (.ok ())]
  exact ⟨rfl, rfl, rfl⟩

-- Keep the conditional scalar radius (not just exact arithmetic) required
-- by this gate. This does not apply the radius to CPython's complex sum.
example (p : Planes) (width : Nat)
    (re : p.re.length = width) (im : p.im.length = width) (r : Reduction)
    (rows : List Accumulation.Contribution) (unit : Rat) (unitNonnegative : 0 ≤ unit)
    (round : Int → Int)
    (inputs : rows.map (fun row => unit * (row.exact : Rat)) = exactJobs p r)
    (bounds : Accumulation.traceBound round rows ⟨0, 0⟩) (finishRadius : Int)
    (finish : let out := rows.foldl (Accumulation.step round) ⟨0, 0⟩
      MeasurementRoundoff.within (round (out.main + out.correction))
        (out.main + out.correction) finishRadius) :
    let out := rows.foldl (Accumulation.step round) ⟨0, 0⟩
    close (unit * (round (out.main + out.correction) : Rat))
      (term p.amplitude (List.range width) r.word)
      (unit * ((Accumulation.errorTotal rows + finishRadius : Int) : Rat)) :=
  finite_score p width re im r rows unit unitNonnegative round inputs bounds finishRadius finish

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``retains_complete_basis, ``target_in_range, ``finite_score,
      ``visits_requested_words, ``retained_native_rejection, ``retained_hit_exact] do
    let axioms ← Lean.collectAxioms endpoint
    let extra := axioms.filter (fun a => !allowed.contains a)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in retained CPU Pauli endpoint {endpoint}: {extra.toList}"
  Lean.logInfo "Retained CPU Pauli endpoints: foundation axiom allowlist checked"

#print axioms retains_complete_basis
#print axioms finite_score
#print axioms visits_requested_words
#print axioms retained_native_rejection
#print axioms retained_hit_exact

end RetainedCpuPauli
