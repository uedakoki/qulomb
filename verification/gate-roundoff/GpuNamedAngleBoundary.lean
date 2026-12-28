import ActualGpuNamedAngle
import NamedAngleEgress
import CircuitOrderSpec
import DiagonalProof
import Permutation
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace GpuNamedAngleBoundary

open ActualGpuNamedAngle NamedAngleEgress NativeRotationStage

-- Candidate type seam. The source projection supplies the operand positions;
-- the expected side names the original complex coefficient planes.
theorem direct_same_cast (cast : ℚ → ℚ) (q : Nat) (re im : List ℚ) :
    metalDirect cast q (re,im) = (q,re.map cast,im.map cast) ∧
    cudaDirect cast q (re,im) = (q,re.map cast,im.map cast) := by
  exact ⟨rfl,rfl⟩

def u1planes (p : Phase) : List ℚ × List ℚ :=
  ((sourceU1 p).map Prod.fst, (sourceU1 p).map Prod.snd)

-- The admitted one-target diagonal selector is decided by the named target
-- bit, with the second selector zero. It must consume both actual cast planes
-- of the same original U1 angle; reciting a matching shape does not suffice.
theorem metal_diagonal_u1 (cast : ℚ → ℚ) (p : Phase) (high : Bool)
    (zero : cast 0 = 0) (one : cast 1 = 1) :
    metalSelected (source32 cast (u1planes p)) high =
      if high then (cast p.1, cast p.2) else (1,0) := by
  cases high <;>
    simp [metalSelected, source32, u1planes, sourceU1, zero, one]

-- Those same f32 operands get the prior independent ideal coefficient bound;
-- this is a local matrix-action bound before the GPU's evaluation rounding.
theorem direct_u1_rows (cast : ℚ → ℚ) (q : Nat) (p ideal : Phase) (ε δ : ℚ)
    (trig : closePair p ideal ε)
    (rounds : ∀ a ∈ sourceU1 p, closePair (cast a.1,cast a.2) a δ) :
    let expected := reference 1 0 (1,0) ideal
    let metal := (metalDirect cast q (u1planes p)).2
    let cuda := (cudaDirect cast q (u1planes p)).2
    RowError (metal.1.zip metal.2) expected (ε+δ) ∧
      RowError (cuda.1.zip cuda.2) expected (ε+δ) := by
  have rows := (source_u1_budget p ideal ε trig).2.2 cast δ rounds
  exact ⟨rows,rows⟩

open GateRoundoff

-- Products and their order are explicit. "contract" requires that the emitted
-- evaluation uses the second product inside the FMA; it is not an assertion
-- about the vendor compiler or the contents of an archived artifact.
def evalTerms (contract : Bool) (r : ℚ → Option ℚ) (a b c d : ℚ) : Option ℚ := do
  let p ← r (a*b)
  if contract then r (c*d + p) else
    let q ← r (c*d)
    r (p + q)

theorem observed_terms (contract : Bool) (f : Format) (a b c d K actual : ℚ)
    (left : |a*b| ≤ K) (right : |c*d| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius)
    (observed : evalTerms contract f.round a b c d = some actual) :
    Value f (a*b+c*d) actual (2*K) 3 := by
  cases contract
  · obtain ⟨p,q,y,hp,hq,hy,vy⟩ := phase_bound f left right fits
    have same : y = actual :=
      Option.some.inj ((by simp [evalTerms, hp, hq, hy] :
        evalTerms false f.round a b c d = some y).symm.trans observed)
    rwa [same] at vy
  · have fits' : 2*K + f.quantum ≤ f.radius := by linarith [f.error_nonnegative]
    obtain ⟨p,y,hp,hy,vy⟩ := phaseFused_bound f left right fits'
    have same : y = actual :=
      Option.some.inj ((by simp [evalTerms, hp, hy] :
        evalTerms true f.round a b c d = some y).symm.trans observed)
    subst actual
    exact ⟨vy.magnitude, vy.error.trans (by norm_num; linarith [f.error_nonnegative])⟩

-- The kernel's accumulator step consumes the selected two cast planes and
-- the same previous complex accumulator. This is a local condition on the
-- observed primitive order, not on the final state or the whole prefix.
theorem metal_diagonal_selected_row (cast : ℚ → ℚ) (input : Phase)
    (p : Phase) (high imag contract : Bool) (f : Format) (K out : ℚ)
    (termsL : let z := metalSelected (source32 cast (u1planes p)) high
      |input.1 * (if imag then z.2 else z.1)| ≤ K)
    (termsR : let z := metalSelected (source32 cast (u1planes p)) high
      |(if imag then input.2 else -input.2) * (if imag then z.1 else z.2)| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius)
    (observed : let z := metalSelected (source32 cast (u1planes p)) high
      evalTerms contract f.round input.1 (if imag then z.2 else z.1)
        (if imag then input.2 else -input.2) (if imag then z.1 else z.2) = some out) :
    let z := metalSelected (source32 cast (u1planes p)) high
    let expected := ScalarAngle.phaseMul input z
    Value f (if imag then expected.2 else expected.1) out (2*K) 3 := by
  have result := observed_terms contract f _ _ _ _ K out termsL termsR fits observed
  cases imag <;> simpa [ScalarAngle.phaseMul, neg_mul, sub_eq_add_neg, add_comm] using result

-- Exact phase operands in this subcase come from the source gate whose
-- original bit position is tested. No data from the native descriptor
-- determines the expected sign, angle or basis index.
def idealU1 (phase : ℚ → Phase) (gate : ℕ × ℚ) (index : Nat) : Phase :=
  if index.testBit gate.1 then phase gate.2 else (1,0)

def selectedU1 (cast : ℚ → ℚ) (phase : ℚ → Phase)
    (gate : ℕ × ℚ) (index : Nat) : Phase :=
  metalSelected (source32 cast (u1planes (phase gate.2))) (index.testBit gate.1)

theorem source_angle_pair_budget (cast : ℚ → ℚ) (live ideal : ℚ → Phase)
    (gate : ℕ × ℚ) (index : Nat) (ε δ : ℚ)
    (nonnegative : 0 ≤ ε+δ) (zero : cast 0 = 0) (one : cast 1 = 1)
    (trig : closePair (live gate.2) (ideal gate.2) ε)
    (castRe : ScalarAngle.close (cast (live gate.2).1) (live gate.2).1 δ)
    (castIm : ScalarAngle.close (cast (live gate.2).2) (live gate.2).2 δ) :
    closePair (selectedU1 cast live gate index) (idealU1 ideal gate index) (ε+δ) := by
  unfold selectedU1 idealU1
  rw [metal_diagonal_u1 _ _ _ zero one]
  cases index.testBit gate.1
  · simp only [Bool.false_eq_true, ↓reduceIte]
    unfold closePair ScalarAngle.close
    dsimp
    exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩
  · simp only [↓reduceIte]
    exact cast_budget cast _ _ ε δ trig castRe castIm

-- For kind 0, condition=selector1=0, the actual two-word lookup must
-- pick the original basis bit, not a bit chosen by the coefficient model.
-- The shift and lookup below are the existing projected Rust operations.
private def nativeU1Slot (q index : Nat) : Option Nat :=
  let word := BitVec.ofNat 64 index
  (NativeDiagonal.qubitMask q).bind (fun mask =>
    NativeDiagonal.lookup 0 (word.extractLsb' 0 32) (word.extractLsb' 32 32)
      (mask.extractLsb' 0 32) (mask.extractLsb' 32 32) 0 0 0 0)

private theorem native_u1_slot (q index : Nat) (fits : q < 64) :
    nativeU1Slot q index = some (index.testBit q).toNat := by
  have nonzero : BitVec.twoPow 64 q ≠ 0#64 := by
    intro e
    have h := congrArg (fun m : BitVec 64 => m.toNat) e
    simp [BitVec.toNat_twoPow_of_lt fits] at h
  simp only [nativeU1Slot, DiagonalProof.requested_mask, fits, ↓reduceIte]
  dsimp only [Option.bind]
  rw [DiagonalProof.lookup_exact]
  have maskEq : BitVec.ofNat 64 (2^q) = BitVec.twoPow 64 q := by
    apply BitVec.eq_of_toNat_eq
    have small : (2 : Nat)^q < 2^64 := Nat.pow_lt_pow_right (by decide) fits
    simp only [BitVec.toNat_ofNat, BitVec.toNat_twoPow_of_lt fits, Nat.mod_eq_of_lt small]
  have join (w : BitVec 64) : w.extractLsb' 32 32 ++ w.extractLsb' 0 32 = w :=
    @BitVec.extractLsb'_append_extractLsb' 32 32 w
  rw [join, join, maskEq, BitVec.and_twoPow]
  simp only [BitVec.getLsbD_ofNat, fits, decide_true, Bool.true_and]
  cases bit : index.testBit q <;> simp [nonzero]


def nativeU1Coefficient (cast : ℚ → ℚ) (phase : ℚ → Phase)
    (gate : ℕ × ℚ) (index : Nat) : Option Phase :=
  (nativeU1Slot gate.1 index).map
    (fun i => metalSelected (source32 cast (u1planes (phase gate.2))) (i == 1))

-- Both endpoints are checked against the independent original-bit rule.
-- Moving the two named selector helpers together cannot move this rule.
theorem u1_original_bit (cast : ℚ → ℚ) (phase : ℚ → Phase)
    (gate : ℕ × ℚ) (index : Nat) :
    idealU1 phase gate index = (if index.testBit gate.1 then phase gate.2 else (1,0)) ∧
    selectedU1 cast phase gate index =
      metalSelected (source32 cast (u1planes (phase gate.2))) (index.testBit gate.1) :=
  ⟨rfl,rfl⟩

theorem native_u1_coefficient (cast : ℚ → ℚ) (phase : ℚ → Phase)
    (gate : ℕ × ℚ) (index : Nat) (fits : gate.1 < 64) :
    nativeU1Coefficient cast phase gate index = some (selectedU1 cast phase gate index) := by
  dsimp only [nativeU1Coefficient]
  rw [native_u1_slot _ index fits, (u1_original_bit cast phase gate index).2]
  cases index.testBit gate.1 <;> rfl

-- The two-term bound is a consequence of the primitive observations. In
-- the non-contracted case the represented negative product must correspond
-- to the original subtraction, not merely happen to produce a close answer.
theorem complex_step_error (f : Format) (actual ideal previous reference out : Phase)
    (δα δv M K : ℚ) (cf : closePair actual ideal δα) (before : closePair previous reference δv)
    (unit : boundedOne ideal)
    (magn : (-M ≤ previous.1 ∧ previous.1 ≤ M) ∧ (-M ≤ previous.2 ∧ previous.2 ≤ M))
    (left : |previous.1 * actual.1| ≤ K ∧ |previous.1 * actual.2| ≤ K)
    (right : |(-previous.2) * actual.2| ≤ K ∧ |previous.2 * actual.1| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius)
    (contractRe contractIm : Bool)
    (r : evalTerms contractRe f.round previous.1 actual.1 (-previous.2) actual.2 = some out.1)
    (i : evalTerms contractIm f.round previous.1 actual.2 previous.2 actual.1 = some out.2) :
    closePair out (ScalarAngle.phaseMul reference ideal) (2*(δα*M+δv)+3*f.quantum) := by
  have rr := ScalarAngle.coefficient_action_product_error cf.1 before.1 unit.1 magn.1
  have ii := ScalarAngle.coefficient_action_product_error cf.2 before.2 unit.2 magn.2
  have ri := ScalarAngle.coefficient_action_product_error cf.2 before.1 unit.2 magn.1
  have ir := ScalarAngle.coefficient_action_product_error cf.1 before.2 unit.1 magn.2
  have errR := (observed_terms contractRe f _ _ _ _ K _ left.1 right.1 fits r).error
  have errI := (observed_terms contractIm f _ _ _ _ K _ left.2 right.2 fits i).error
  rw [abs_le] at errR errI
  norm_num [neg_mul] at errR errI
  unfold closePair ScalarAngle.close ScalarAngle.phaseMul at *
  dsimp
  constructor <;> constructor <;> linarith [rr.1, rr.2, ii.1, ii.2, ri.1, ri.2, ir.1, ir.2,
    errR.1, errR.2, errI.1, errI.2]

-- A prefix of the actual single-target U1 descriptor table, in order. The
-- right operand at stage j is selected from that entry's own target and
-- original angle. This accounts for primitive/cast error without assuming
-- the error of the final stored state or the phase accumulator.
def idealPrefix (phase : ℚ → Phase) (gate : Nat → ℕ × ℚ) (index : Nat) : Nat → Phase
  | 0 => (1,0)
  | j+1 => ScalarAngle.phaseMul (idealPrefix phase gate index j) (idealU1 phase (gate j) index)

def prefixRadius (f : Format) (coeffError magnitude : Nat → ℚ) : Nat → ℚ
  | 0 => 0
  | j+1 => 2*(coeffError j * magnitude j + prefixRadius f coeffError magnitude j)+3*f.quantum

def AngleInputs (live ideal : ℚ → Phase) (gate : ℕ × ℚ) (index : Nat)
    (cast : ℚ → ℚ) (ε δ : ℚ) : Prop :=
  let p := live gate.2
  0 ≤ ε+δ ∧ boundedOne (idealU1 ideal gate index) ∧
    closePair p (ideal gate.2) ε ∧ ScalarAngle.close (cast p.1) p.1 δ ∧
    ScalarAngle.close (cast p.2) p.2 δ

-- Operand envelope and observed ordered evaluator calls; no condition on
-- the numerical error of the result before it is proved.
def ObservedMultiply (f : Format) (M K : ℚ) (contractRe contractIm : Bool)
    (a p result : Phase) : Prop :=
  ((-M ≤ a.1 ∧ a.1 ≤ M) ∧ (-M ≤ a.2 ∧ a.2 ≤ M)) ∧
    (|a.1*p.1| ≤ K ∧ |a.1*p.2| ≤ K) ∧
    (|(-a.2)*p.2| ≤ K ∧ |a.2*p.1| ≤ K) ∧
    2*K + 2*f.quantum ≤ f.radius ∧
    evalTerms contractRe f.round a.1 p.1 (-a.2) p.2 = some result.1 ∧
    evalTerms contractIm f.round a.1 p.2 a.2 p.1 = some result.2

theorem metal_u1_accumulation_prefix
    (cast : ℚ → ℚ) (live ideal : ℚ → Phase) (gate : Nat → ℕ × ℚ) (index n : Nat)
    (actual : Nat → Phase) (f : Format) (ε δ M K : Nat → ℚ)
    (contractRe contractIm : Nat → Bool)
    (start : actual 0 = (1,0)) (zero : cast 0 = 0) (one : cast 1 = 1)
    (bound : ∀ j < n, AngleInputs live ideal (gate j) index cast (ε j) (δ j))
    (primitives : ∀ j < n, ObservedMultiply f (M j) (K j) (contractRe j) (contractIm j)
      (actual j) (selectedU1 cast live (gate j) index) (actual (j+1))) :
    closePair (actual n) (idealPrefix ideal gate index n)
      (prefixRadius f (fun j => ε j+δ j) M n) := by
  induction n with
  | zero => simp [start, idealPrefix, prefixRadius, closePair, ScalarAngle.close]
  | succ j ih =>
    obtain ⟨radius, unit, trig, re, im⟩ := bound j (Nat.lt_succ_self j)
    obtain ⟨mag, left, right, head, observedRe, observedIm⟩ := primitives j (Nat.lt_succ_self j)
    have coef := source_angle_pair_budget cast live ideal (gate j) index (ε j) (δ j)
      radius zero one trig re im
    have accumulated := ih (fun k inside => bound k (Nat.lt_trans inside (Nat.lt_succ_self j)))
      (fun k inside => primitives k (Nat.lt_trans inside (Nat.lt_succ_self j)))
    exact complex_step_error f _ _ _ _ _ _ _ _ _ coef accumulated unit
      mag left right head (contractRe j) (contractIm j) observedRe observedIm

-- The successful raw Rust result is built from both reads of the very
-- same completed pair. Decode/validation is allowed to reject; this does
-- not promise that every admitted sequence or device operation succeeds.
theorem same_native_pair (pair : H × H) (fence : H → H → Except E Unit)
    (readReal readImag : H → Except E B) (assemble : B → B → Except E V)
    (real imag : B) (synced : fence pair.1 pair.2 = .ok ())
    (readR : readReal pair.1 = .ok real) (readI : readImag pair.2 = .ok imag) :
    finish (.ok pair) fence readReal readImag assemble = assemble real imag := by
  simp [finish, synced, readR, readI, Except.bind]

theorem no_raw_result_after_first_failure
    (stage : H × H → G → Except E (H × H)) (inflight : H × H)
    (before after : List G) (failedGate : G) (ready : H × H) (error : E)
    (fence : H → H → Except E Unit) (readReal readImag : H → Except E B)
    (assemble : B → B → Except E V)
    (passedPrefix : CircuitOrderSpec.executeChecked stage before inflight = .ok ready)
    (first : stage ready failedGate = .error error) :
    finish (CircuitOrderSpec.executeChecked stage (before ++ failedGate :: after) inflight)
      fence readReal readImag assemble = .error error := by
  rw [CircuitOrderSpec.checked_first_error stage before after failedGate inflight ready error
    passedPrefix first]
  rfl

abbrev Block := PlanModel.Block Command
abbrev Attempt := DiagonalProof.Op Command Block

def metalBlock (block : Block) : Attempt :=
  if block.kind = .diagonal then .run block.payload else .barrier block

def sourceMembers : Attempt → List Command
  | .run phases => phases
  | .barrier block => block.payload

def activeTape (metal : Bool) (source : List Command) : List Attempt :=
  if metal then
    let ops := (optimized true source).map metalBlock
    DiagonalProof.dispatch (DiagonalProof.upload ops) 0 ops
  else
    (optimized false source).map DiagonalProof.Op.barrier

private theorem metalBlock_members (b : Block) : sourceMembers (metalBlock b) = b.payload := by
  unfold metalBlock
  split <;> rfl

private theorem flatten_metal (ops : List Block) :
    (ops.map metalBlock).flatMap sourceMembers = ops.flatMap PlanModel.Block.payload := by
  induction ops with
  | nil => rfl
  | cons b tail ih => simp only [List.map_cons, List.flatMap_cons, metalBlock_members, ih]

private theorem flatten_cuda (ops : List Block) :
    (ops.map (fun b => (DiagonalProof.Op.barrier b : Attempt))).flatMap sourceMembers =
      ops.flatMap PlanModel.Block.payload := by
  induction ops with
  | nil => rfl
  | cons b tail ih => simp only [List.map_cons, List.flatMap_cons, sourceMembers, ih]

-- Same optimized upload/table offsets in Metal; same original classified
-- members in the CUDA tape (no Metal diagonal table in that arm).
theorem optimized_source_order (metal : Bool) (source : List Command) :
    (activeTape metal source).flatMap sourceMembers = source := by
  cases metal
  · change (List.flatMap sourceMembers
      ((optimized false source).map (fun b => (DiagonalProof.Op.barrier b : Attempt))) = source)
    rw [flatten_cuda]
    exact PlanModel.source_order (policy false) source
  · let ops := (optimized true source).map metalBlock
    have exactTable : DiagonalProof.dispatch (DiagonalProof.upload ops) 0 ops = ops := by
      simpa using DiagonalProof.host_dispatch_exact ops []
    change (DiagonalProof.dispatch (DiagonalProof.upload ops) 0 ops).flatMap sourceMembers = source
    rw [exactTable]
    exact (flatten_metal (optimized true source)).trans (PlanModel.source_order (policy true) source)

-- This consumes the actual tape, not a separately supplied list of operations
-- or post-stage pair. The primitive transition is supplied per reached event.
private theorem checked_observed_trace (step : S → G → Except E S) (tape : List G)
    (observed : Nat → S)
    (steps : ∀ i (within : i < tape.length),
      step (observed i) tape[i] = .ok (observed (i+1))) :
    CircuitOrderSpec.executeChecked step tape (observed 0) = .ok (observed tape.length) := by
  induction tape generalizing observed with
  | nil => rfl
  | cons g rest ih =>
    have first : step (observed 0) g = .ok (observed 1) := steps 0 (by simp)
    have tail : ∀ i (within : i < rest.length),
        step (observed (i+1)) rest[i] = .ok (observed ((i+1)+1)) := by
      intro i hi
      have bound : i+1 < (g :: rest).length := by simpa using Nat.succ_lt_succ hi
      exact steps (i+1) bound
    have h := ih (fun i => observed (i+1)) tail
    change (step (observed 0) g).bind (fun i => rest.foldlM step i) = _
    rw [first]
    exact h

-- Successful optimized egress observes the values at the actual last
-- launch index, in both planes. Device memory/read primitives are assumed
-- to relate these obtained bytes to the audited handle roles, not inferred
-- from descriptor order or from the fact that a fence returned success.
theorem optimized_final_pair (metal : Bool) (source : List Command)
    (step : H × H → Attempt → Except E (H × H)) (observed : Nat → H × H)
    (fence : H → H → Except E Unit) (readRe readIm : H → Except E B)
    (publish : B → B → Except E V) (real imag : B)
    (steps : let tape := activeTape metal source
      ∀ i (within : i < tape.length), step (observed i) tape[i] = .ok (observed (i+1)))
    (synced : let p := observed (activeTape metal source).length; fence p.1 p.2 = .ok ())
    (readR : readRe (observed (activeTape metal source).length).1 = .ok real)
    (readI : readIm (observed (activeTape metal source).length).2 = .ok imag) :
    finish (CircuitOrderSpec.executeChecked step (activeTape metal source) (observed 0))
      fence readRe readIm publish = publish real imag := by
  rw [checked_observed_trace step (activeTape metal source) observed steps]
  exact same_native_pair _ fence readRe readIm publish real imag synced readR readI

theorem optimized_first_failure (metal : Bool) (source : List Command)
    (step : H × H → Attempt → Except E (H × H)) (before after : List Attempt)
    (failed : Attempt) (inflight ready : H × H) (why : E)
    (fence : H → H → Except E Unit) (readRe readIm : H → Except E B)
    (publish : B → B → Except E V)
    (atSource : activeTape metal source = before ++ failed :: after)
    (okBefore : CircuitOrderSpec.executeChecked step before inflight = .ok ready)
    (failedHere : step ready failed = .error why) :
    finish (CircuitOrderSpec.executeChecked step (activeTape metal source) inflight)
      fence readRe readIm publish = .error why := by
  rw [atSource]
  exact no_raw_result_after_first_failure step inflight before after failed ready why
    fence readRe readIm publish okBefore failedHere

-- Specialize the numerical prefix to the verified uploaded tape position.
-- A different target or angle list cannot be used as the local numeric
-- witness for this launch. k is only admitted when it names a real descriptor
-- in the U1-only run, so the default below is never evaluated by a premise.
theorem metal_ordered_u1_run
    (circuit : List Command) (launch index count : Nat) (entries : List (ℕ × ℚ))
    (inTape : (activeTape true circuit)[launch]? =
      some (.run (entries.map (fun (target,angle) => .u1 target angle))))
    (within : count ≤ entries.length)
    (cast : ℚ → ℚ) (live ideal : ℚ → Phase)
    (actual : Nat → Phase) (f : Format) (ε δ M K : Nat → ℚ)
    (contractRe contractIm : Nat → Bool)
    (start : actual 0 = (1,0)) (zero : cast 0 = 0) (one : cast 1 = 1)
    (bound : ∀ j < count, AngleInputs live ideal (entries[j]?.getD (0,0)) index cast (ε j) (δ j))
    (primitives : ∀ j < count, ObservedMultiply f (M j) (K j) (contractRe j) (contractIm j)
      (actual j) (selectedU1 cast live (entries[j]?.getD (0,0)) index) (actual (j+1))) :
    ∀ j (selected : j < count),
      (activeTape true circuit)[launch]?.map (fun block => (sourceMembers block)[j]?) =
        some (some (.u1 (entries[j]'(Nat.lt_of_lt_of_le selected within)).1
          (entries[j]'(Nat.lt_of_lt_of_le selected within)).2)) ∧
      closePair (actual (j+1)) (idealPrefix ideal (fun k => entries[k]?.getD (0,0)) index (j+1))
        (prefixRadius f (fun k => ε k+δ k) M (j+1)) := by
  intro j hj
  have withinEntry : j < entries.length := Nat.lt_of_lt_of_le hj within
  constructor
  · simp [inTape, sourceMembers, List.getElem?_eq_getElem withinEntry]
  · exact metal_u1_accumulation_prefix cast live ideal (fun k => entries[k]?.getD (0,0))
      index (j+1) actual f ε δ M K contractRe contractIm start zero one
      (fun k hk => bound k (Nat.lt_of_lt_of_le hk (by omega)))
      (fun k hk => primitives k (Nat.lt_of_lt_of_le hk (by omega)))

def u1Command (gate : ℕ × ℚ) : Command := .u1 gate.1 gate.2

def phaseVisit (phase : ℚ → Phase) (index : Nat) (before : Phase) :
    Command → Option Phase
  | .u1 q angle => some (ScalarAngle.phaseMul before (idealU1 phase (q,angle) index))
  | _ => none

def exactU1Product (phase : ℚ → Phase) (index : Nat) (entries : List (ℕ × ℚ)) : Phase :=
  entries.foldl (fun a g => ScalarAngle.phaseMul a (idealU1 phase g index)) (1,0)

private theorem same_phase_visits (phase : ℚ → Phase) (index : Nat)
    (entries : List (ℕ × ℚ)) (before : Phase) :
    (entries.map u1Command).foldlM (phaseVisit phase index) before =
      some (entries.foldl (fun a g => ScalarAngle.phaseMul a (idealU1 phase g index)) before) := by
  induction entries generalizing before with
  | nil => rfl
  | cons g rest ih => exact ih _

-- The desired operations are specified independently. Unexpected gate
-- families fail this submodel rather than being silently treated as identity.
def idealAttempt (phase : ℚ → Phase) (input : Nat → Phase) :
    Attempt → Nat → Option Phase
  | .run angles, index => (angles.foldlM (phaseVisit phase index) (1,0)).map
      (fun p => ScalarAngle.phaseMul p (input index))
  | .barrier ⟨_,[.cnot c q]⟩, index =>
      some (input (BasisPermutation.controlled [c] q index))
  | _, _ => none

-- Whole exact mixed subprefix: two (arbitrary-length) ordered native U1
-- runs separated by the actual CNOT. The second run uses the destination's
-- target bits and the first run the true preimage, not the destination's
-- bits twice. The source premise identifies the original active tape at
-- these three positions; neither callback supplies an already chosen row.
theorem mixed_metal_named_reference (circuit : List Command) (cursor index c q : Nat)
    (phase : ℚ → Phase) (old : Nat → Phase) (first last : List (ℕ × ℚ))
    (before : (activeTape true circuit)[cursor]? = some (.run (first.map u1Command)))
    (between : (activeTape true circuit)[cursor+1]? =
      some (.barrier ⟨.otherBarrier,[.cnot c q]⟩))
    (after : (activeTape true circuit)[cursor+2]? = some (.run (last.map u1Command))) :
    let origin := BasisPermutation.controlled [c] q index
    ((activeTape true circuit)[cursor+2]?.bind
      (fun op => idealAttempt phase (fun k =>
        (ScalarAngle.phaseMul
          (exactU1Product phase (BasisPermutation.controlled [c] q k) first)
          (old (BasisPermutation.controlled [c] q k)))) op index)) =
      some (ScalarAngle.phaseMul (exactU1Product phase index last)
        (ScalarAngle.phaseMul (exactU1Product phase origin first) (old origin))) ∧
    ((activeTape true circuit)[cursor+1]?.bind (fun op => idealAttempt phase old op index)) =
      some (old origin) ∧
    ((activeTape true circuit)[cursor]?.bind (fun op => idealAttempt phase old op origin)) =
      some (ScalarAngle.phaseMul (exactU1Product phase origin first) (old origin)) := by
  simp [before, between, after, idealAttempt, same_phase_visits, exactU1Product]

structure AngleRun (cast : ℚ → ℚ) (live ideal : ℚ → Phase) (entries : List (ℕ × ℚ))
    (index : Nat) (f : Format) where
  accumulator : Nat → Phase
  trigError : Nat → ℚ
  castError : Nat → ℚ
  magnitude : Nat → ℚ
  head : Nat → ℚ
  contractRe : Nat → Bool
  contractIm : Nat → Bool
  start : accumulator 0 = (1,0)
  input : ∀ j < entries.length,
    AngleInputs live ideal (entries[j]?.getD (0,0)) index cast (trigError j) (castError j)
  targetFits : ∀ j < entries.length, (entries[j]?.getD (0,0)).1 < 64
  evaluate : ∀ j < entries.length, ∃ coefficient,
    nativeU1Coefficient cast live (entries[j]?.getD (0,0)) index = some coefficient ∧
    ObservedMultiply f (magnitude j) (head j) (contractRe j) (contractIm j) (accumulator j)
      coefficient (accumulator (j+1))

def AngleRun.radius {cast : ℚ → ℚ} {live ideal : ℚ → Phase} {entries : List (ℕ × ℚ)}
    {index : Nat} {f : Format} (w : AngleRun cast live ideal entries index f) : ℚ :=
  prefixRadius f (fun j => w.trigError j+w.castError j) w.magnitude entries.length

def finalFactor (phase : ℚ → Phase) (entries : List (ℕ × ℚ)) (index : Nat) : Phase :=
  idealPrefix phase (fun j => entries[j]?.getD (0,0)) index entries.length

private theorem phase_prefix_unit (phase : ℚ → Phase) (gates : Nat → ℕ × ℚ) (idx n : Nat)
    (unit : ∀ a, ScalarAngle.normSquared (phase a) = 1) :
    ScalarAngle.normSquared (idealPrefix phase gates idx n) = 1 := by
  induction n with
  | zero => norm_num [idealPrefix, ScalarAngle.normSquared]
  | succ k ih =>
    rw [idealPrefix, ScalarAngle.phase_product_norm, ih, one_mul]
    unfold idealU1
    split
    · exact unit _
    · norm_num [ScalarAngle.normSquared]

private theorem component_bounded (a b : ℚ) (h : a*a + b*b ≤ 1) : -1 ≤ a ∧ a ≤ 1 := by
  constructor
  · by_contra large
    have pos : 0 < (a+1)*(a-1) := mul_pos_of_neg_of_neg (by linarith) (by linarith)
    nlinarith [sq_nonneg b]
  · by_contra large
    have pos : 0 < (a+1)*(a-1) := mul_pos (by linarith) (by linarith)
    nlinarith [sq_nonneg b]

private theorem norm_bounded (x : Phase) (h : ScalarAngle.normSquared x ≤ 1) : boundedOne x := by
  unfold ScalarAngle.normSquared at h
  exact ⟨component_bounded x.1 x.2 h, component_bounded x.2 x.1 (by linarith)⟩

def storedRadius (f : Format) (M inputError phaseError : ℚ) : ℚ :=
  2*(inputError*M+phaseError)+3*f.quantum

-- Advance the observed same live pair from a real uploaded angle run to the
-- actual two output components. Both Store primitives consume that run's
-- final two accumulator components, not a separately supplied phase.
theorem metal_store_on_source_run (circuit : List Command) (launch index : Nat)
    (entries : List (ℕ × ℚ)) (nonempty : 0 < entries.length)
    (inTape : (activeTape true circuit)[launch]? = some (.run (entries.map u1Command)))
    (cast : ℚ → ℚ) (live ideal : ℚ → Phase) (f : Format)
    (w : AngleRun cast live ideal entries index f)
    (zero : cast 0 = 0) (one : cast 1 = 1)
    (current spec output : Phase) (inputError M K : ℚ)
    (closeIn : closePair current spec inputError) (inRange : ScalarAngle.normSquared spec ≤ 1)
    (contractRe contractIm : Bool)
    (store : ObservedMultiply f M K contractRe contractIm
      (w.accumulator entries.length) current output) :
    closePair output (ScalarAngle.phaseMul (finalFactor ideal entries index) spec)
      (storedRadius f M inputError w.radius) := by
  let j := entries.length - 1
  have h : j < entries.length := by dsimp [j]; omega
  have next : j+1 = entries.length := by dsimp [j]; omega
  have observed := (metal_ordered_u1_run circuit launch index entries.length entries inTape
    le_rfl cast live ideal w.accumulator f w.trigError w.castError w.magnitude w.head
    w.contractRe w.contractIm w.start zero one w.input (fun j hj => by
      obtain ⟨coef, chosen, step⟩ := w.evaluate j hj
      rw [native_u1_coefficient cast live _ index (w.targetFits j hj)] at chosen
      rwa [Option.some.inj chosen]) j h).2
  rw [next] at observed
  rcases store with ⟨magnitude, left, right, headroom, re, im⟩
  exact complex_step_error f current spec _ _ output inputError w.radius M K
    closeIn observed (norm_bounded _ inRange) magnitude left right headroom
    contractRe contractIm re im

-- Two nonempty optimized runs separated by CNOT. The two store operations
-- are justified by their actual primitive evaluations; only the CNOT copy
-- is supplied as the prior permutation-kernel agreement, not a norm or a
-- completed error assertion. ideal angles and observed libm are separate.
theorem mixed_metal_stored_components (circuit : List Command) (cursor index c q : Nat)
    (first last : List (ℕ × ℚ)) (firstNonempty : 0 < first.length) (lastNonempty : 0 < last.length)
    (before : (activeTape true circuit)[cursor]? = some (.run (first.map u1Command)))
    (barrier : (activeTape true circuit)[cursor+1]? = some (.barrier ⟨.otherBarrier,[.cnot c q]⟩))
    (after : (activeTape true circuit)[cursor+2]? = some (.run (last.map u1Command)))
    (cast : ℚ → ℚ) (live ideal : ℚ → Phase) (f : Format)
    (zero : cast 0 = 0) (one : cast 1 = 1) (idealUnit : ∀ a, ScalarAngle.normSquared (ideal a) = 1)
    (early : AngleRun cast live ideal first (BasisPermutation.controlled [c] q index) f)
    (late : AngleRun cast live ideal last index f)
    (machineIn exactIn copiedRaw : Nat → Phase) (arrived output : Phase)
    (inputError M₁ K₁ M₂ K₂ : ℚ)
    (initial : let prev := BasisPermutation.controlled [c] q index
      closePair (machineIn prev) (exactIn prev) inputError ∧
      ScalarAngle.normSquared (exactIn prev) ≤ 1)
    (r₁ i₁ r₂ i₂ : Bool)
    (store₁ : let prev := BasisPermutation.controlled [c] q index
      ObservedMultiply f M₁ K₁ r₁ i₁ (early.accumulator first.length) (machineIn prev) (copiedRaw prev))
    (copy : (activeTape true circuit)[cursor+1]? = some (.barrier ⟨.otherBarrier,[.cnot c q]⟩) →
      arrived = copiedRaw (BasisPermutation.controlled [c] q index))
    (store₂ : ObservedMultiply f M₂ K₂ r₂ i₂ (late.accumulator last.length) arrived output)
    (step : H × H → Attempt → Except E (H × H)) (owners : Nat → H × H)
    (fence : H → H → Except E Unit) (readRe readIm : H → Except E ℚ)
    (publish : ℚ → ℚ → Except E V)
    (lastStage : (activeTape true circuit).length = cursor+3)
    (sameTrace : let tape := activeTape true circuit
      ∀ i (valid : i < tape.length), step (owners i) tape[i] = .ok (owners (i+1)))
    (synced : let owner := owners (cursor+3); fence owner.1 owner.2 = .ok ())
    (readR : readRe (owners (cursor+3)).1 = .ok output.1)
    (readI : readIm (owners (cursor+3)).2 = .ok output.2) :
    let prev := BasisPermutation.controlled [c] q index
    let expected := ScalarAngle.phaseMul (finalFactor ideal first prev) (exactIn prev)
    closePair output (ScalarAngle.phaseMul (finalFactor ideal last index) expected)
      (storedRadius f M₂ (storedRadius f M₁ inputError early.radius) late.radius) ∧
    finish (CircuitOrderSpec.executeChecked step (activeTape true circuit) (owners 0))
      fence readRe readIm publish = publish output.1 output.2 := by
  let prev := BasisPermutation.controlled [c] q index
  have earlier := metal_store_on_source_run circuit cursor prev first firstNonempty
    before cast live ideal f early zero one (machineIn prev) (exactIn prev) (copiedRaw prev)
    inputError M₁ K₁ initial.1 initial.2 r₁ i₁ store₁
  let expected := ScalarAngle.phaseMul (finalFactor ideal first prev) (exactIn prev)
  have reached : closePair arrived expected (storedRadius f M₁ inputError early.radius) := by
    rw [copy barrier]
    exact earlier
  have inputRange : ScalarAngle.normSquared expected ≤ 1 := by
    have firstExact : ScalarAngle.normSquared (finalFactor ideal first prev) = 1 :=
      phase_prefix_unit ideal _ prev first.length idealUnit
    rw [show expected = ScalarAngle.phaseMul (finalFactor ideal first prev) (exactIn prev) from rfl,
      ScalarAngle.phase_product_norm, firstExact, one_mul]
    exact initial.2
  refine ⟨metal_store_on_source_run circuit (cursor+2) index last lastNonempty after cast live ideal f
    late zero one arrived expected output _ M₂ K₂ reached inputRange r₂ i₂ store₂, ?_⟩
  apply optimized_final_pair true circuit step owners fence readRe readIm publish output.1 output.2
    sameTrace
  · simpa only [lastStage] using synced
  · simpa only [lastStage] using readR
  · simpa only [lastStage] using readI

-- Ordinary endpoint consumers spell out the independently expected pair.
-- Replacing a public conclusion with True (or only checking real) is not
-- a successful elaboration, even if it introduced no new axioms.
example (cast : ℚ → ℚ) (q : Nat) (re im : List ℚ) :
    metalDirect cast q (re,im) = (q,re.map cast,im.map cast) ∧
    cudaDirect cast q (re,im) = (q,re.map cast,im.map cast) :=
  direct_same_cast cast q re im

example (cast : ℚ → ℚ) (real imag : ℚ) (bit : Bool) (zero : cast 0 = 0) (one : cast 1 = 1) :
    metalSelected (source32 cast (u1planes (real,imag))) bit =
      if bit then (cast real, cast imag) else (1,0) :=
  metal_diagonal_u1 cast (real,imag) bit zero one

-- A separately spelled per-row endpoint that consumes the matched source
-- selector and both coefficients, not two aliases for the same projection.
example (cast : ℚ → ℚ) (phase : ℚ → Phase) (q index : Nat) (angle : ℚ) (fits : q < 64)
    (zero : cast 0 = 0) (one : cast 1 = 1) :
    idealU1 phase (q,angle) index = (if index.testBit q then phase angle else (1,0)) ∧
    nativeU1Coefficient cast phase (q,angle) index =
      some (if index.testBit q then (cast (phase angle).1, cast (phase angle).2) else (1,0)) := by
  refine ⟨(u1_original_bit cast phase (q,angle) index).1, ?_⟩
  rw [native_u1_coefficient cast phase _ index fits, (u1_original_bit cast phase (q,angle) index).2,
    metal_diagonal_u1 cast _ _ zero one]

example (stage : H × H → G → Except E (H × H)) (start : H × H)
    (before after : List G) (gate : G) (ready : H × H) (why : E)
    (fence : H → H → Except E Unit) (readRe readIm : H → Except E B)
    (publish : B → B → Except E V)
    (passed : CircuitOrderSpec.executeChecked stage before start = .ok ready)
    (failed : stage ready gate = .error why) :
    finish (CircuitOrderSpec.executeChecked stage (before ++ gate :: after) start)
      fence readRe readIm publish = .error why :=
  no_raw_result_after_first_failure stage start before after gate ready why
    fence readRe readIm publish passed failed

example (metal : Bool) (source : List Command) :
    (activeTape metal source).flatMap sourceMembers = source :=
  optimized_source_order metal source

example (metal : Bool) (source : List Command)
    (step : H × H → Attempt → Except E (H × H)) (states : Nat → H × H)
    (fence : H → H → Except E Unit) (readRe readIm : H → Except E B)
    (publish : B → B → Except E V) (real imag : B)
    (localSteps : let tape := activeTape metal source
      ∀ i (within : i < tape.length), step (states i) tape[i] = .ok (states (i+1)))
    (synced : let last := states (activeTape metal source).length; fence last.1 last.2 = .ok ())
    (readR : readRe (states (activeTape metal source).length).1 = .ok real)
    (readI : readIm (states (activeTape metal source).length).2 = .ok imag) :
    finish (CircuitOrderSpec.executeChecked step (activeTape metal source) (states 0))
      fence readRe readIm publish = publish real imag :=
  optimized_final_pair metal source step states fence readRe readIm publish real imag
    localSteps synced readR readI

example (metal : Bool) (source : List Command)
    (step : H × H → Attempt → Except E (H × H)) (before after : List Attempt)
    (bad : Attempt) (start ready : H × H) (why : E)
    (fence : H → H → Except E Unit) (readRe readIm : H → Except E B)
    (publish : B → B → Except E V)
    (sourceTape : activeTape metal source = before ++ bad :: after)
    (passed : CircuitOrderSpec.executeChecked step before start = .ok ready)
    (failed : step ready bad = .error why) :
    finish (CircuitOrderSpec.executeChecked step (activeTape metal source) start)
      fence readRe readIm publish = .error why :=
  optimized_first_failure metal source step before after bad start ready why
    fence readRe readIm publish sourceTape passed failed

example (circuit : List Command) (cursor index c q : Nat)
    (phase : ℚ → Phase) (old : Nat → Phase) (first last : List (ℕ × ℚ))
    (before : (activeTape true circuit)[cursor]? = some (.run (first.map u1Command)))
    (between : (activeTape true circuit)[cursor+1]? =
      some (.barrier ⟨.otherBarrier,[.cnot c q]⟩))
    (after : (activeTape true circuit)[cursor+2]? = some (.run (last.map u1Command))) :
    let origin := BasisPermutation.controlled [c] q index
    ((activeTape true circuit)[cursor+2]?.bind
      (fun op => idealAttempt phase (fun k =>
        (ScalarAngle.phaseMul
          (exactU1Product phase (BasisPermutation.controlled [c] q k) first)
          (old (BasisPermutation.controlled [c] q k)))) op index)) =
      some (ScalarAngle.phaseMul (exactU1Product phase index last)
        (ScalarAngle.phaseMul (exactU1Product phase origin first) (old origin))) ∧
    ((activeTape true circuit)[cursor+1]?.bind (fun op => idealAttempt phase old op index)) =
      some (old origin) ∧
    ((activeTape true circuit)[cursor]?.bind (fun op => idealAttempt phase old op origin)) =
      some (ScalarAngle.phaseMul (exactU1Product phase origin first) (old origin)) :=
  mixed_metal_named_reference circuit cursor index c q phase old first last before between after

example (circuit : List Command) (cursor index c q : Nat)
    (first last : List (ℕ × ℚ)) (firstNonempty : 0 < first.length) (lastNonempty : 0 < last.length)
    (before : (activeTape true circuit)[cursor]? = some (.run (first.map u1Command)))
    (barrier : (activeTape true circuit)[cursor+1]? = some (.barrier ⟨.otherBarrier,[.cnot c q]⟩))
    (after : (activeTape true circuit)[cursor+2]? = some (.run (last.map u1Command)))
    (cast : ℚ → ℚ) (live ideal : ℚ → Phase) (f : Format)
    (zero : cast 0 = 0) (one : cast 1 = 1) (idealUnit : ∀ a, ScalarAngle.normSquared (ideal a) = 1)
    (early : AngleRun cast live ideal first (BasisPermutation.controlled [c] q index) f)
    (late : AngleRun cast live ideal last index f)
    (machineIn exactIn copiedRaw : Nat → Phase) (arrived output : Phase)
    (inputError M₁ K₁ M₂ K₂ : ℚ)
    (initial : let prev := BasisPermutation.controlled [c] q index
      closePair (machineIn prev) (exactIn prev) inputError ∧
      ScalarAngle.normSquared (exactIn prev) ≤ 1)
    (r₁ i₁ r₂ i₂ : Bool)
    (store₁ : let prev := BasisPermutation.controlled [c] q index
      ObservedMultiply f M₁ K₁ r₁ i₁ (early.accumulator first.length) (machineIn prev) (copiedRaw prev))
    (copy : (activeTape true circuit)[cursor+1]? = some (.barrier ⟨.otherBarrier,[.cnot c q]⟩) →
      arrived = copiedRaw (BasisPermutation.controlled [c] q index))
    (store₂ : ObservedMultiply f M₂ K₂ r₂ i₂ (late.accumulator last.length) arrived output)
    (step : H × H → Attempt → Except E (H × H)) (owners : Nat → H × H)
    (fence : H → H → Except E Unit) (readRe readIm : H → Except E ℚ)
    (publish : ℚ → ℚ → Except E V)
    (lastStage : (activeTape true circuit).length = cursor+3)
    (sameTrace : let tape := activeTape true circuit
      ∀ i (valid : i < tape.length), step (owners i) tape[i] = .ok (owners (i+1)))
    (synced : let owner := owners (cursor+3); fence owner.1 owner.2 = .ok ())
    (readR : readRe (owners (cursor+3)).1 = .ok output.1)
    (readI : readIm (owners (cursor+3)).2 = .ok output.2) :
    let prev := BasisPermutation.controlled [c] q index
    let expected := ScalarAngle.phaseMul (finalFactor ideal first prev) (exactIn prev)
    closePair output (ScalarAngle.phaseMul (finalFactor ideal last index) expected)
      (storedRadius f M₂ (storedRadius f M₁ inputError early.radius) late.radius) ∧
    finish (CircuitOrderSpec.executeChecked step (activeTape true circuit) (owners 0))
      fence readRe readIm publish = publish output.1 output.2 :=
  mixed_metal_stored_components circuit cursor index c q first last firstNonempty lastNonempty
    before barrier after cast live ideal f zero one idealUnit early late machineIn exactIn copiedRaw
    arrived output inputError M₁ K₁ M₂ K₂ initial r₁ i₁ r₂ i₂ store₁ copy store₂ step owners fence
    readRe readIm publish lastStage sameTrace synced readR readI

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``direct_same_cast, ``metal_diagonal_u1, ``direct_u1_rows, ``observed_terms,
      ``metal_diagonal_selected_row, ``same_native_pair, ``no_raw_result_after_first_failure,
      ``optimized_source_order, ``optimized_final_pair, ``optimized_first_failure,
      ``source_angle_pair_budget, ``u1_original_bit, ``native_u1_coefficient, ``metal_u1_accumulation_prefix, ``metal_ordered_u1_run, ``mixed_metal_named_reference,
      ``metal_store_on_source_run, ``mixed_metal_stored_components] do
    let found := (← Lean.collectAxioms name).filter (fun used => !allowed.contains used)
    if !found.isEmpty then
      Lean.throwError m!"unexpected axiom in {name}: {found.toList}"

end GpuNamedAngleBoundary
