namespace PlainPauli
open NativePlainPauli

abbrev Lane (A : Type) := Nat × (A × A)
abbrev Term := Nat × Factor

-- On the four proven unit coefficients this is exact complex
-- multiplication. It does not compute a floating-point multiply-add.
def scale [Neg A] (c : Int × Int) (a : A × A) : A × A :=
  if c = (-1, 0) then (-a.1, -a.2)
  else if c = (0, 1) then (-a.2, a.1)
  else if c = (0, -1) then (a.2, -a.1)
  else a

def sourceOrder (b : Backend) : List Factor → List Factor :=
  match b with
  | .cpu32 => cpu32Order
  | .cpu64 => cpu64Order
  | .metal => metalOrder
  | .cuda => cudaOrder

def sourceColumn (b : Backend) (p : Factor) (input : Bool) : Option (Bool × (Int × Int)) :=
  let entries := matrix b p
  let lo := entries[input.toNat]?.getD (0, 0)
  let hi := entries[2 + input.toNat]?.getD (0, 0)
  if lo = (0, 0) then
    if hi = (0, 0) then none else some (true, hi)
  else if hi = (0, 0) then some (false, lo) else none

-- Tensor factors act on computational basis kets. A Y on |1> has
-- coefficient -i; the bit of the original basis, not the output,
-- determines the phase. The reference does not read the Rust tables.
def ket (p : Factor) (bit : Bool) : Bool × (Int × Int) :=
  match p, bit with
  | .x, false => (true, (1, 0))
  | .x, true => (false, (1, 0))
  | .y, false => (true, (0, 1))
  | .y, true => (false, (0, -1))
  | .z, false => (false, (1, 0))
  | .z, true => (true, (-1, 0))

theorem actual_column (b : Backend) (p : Factor) (bit : Bool) :
    sourceColumn b p bit = some (ket p bit) := by
  cases b <;> cases p <;> cases bit <;> decide

def place (basis target : Nat) (old new : Bool) : Nat :=
  if old = new then basis else basis ^^^ 2^target

def sourceStep [Neg A] (b : Backend) (s : Lane A) (t : Term) : Option (Lane A) := do
  let bit := s.1.testBit t.1
  let (output, coefficient) ← sourceColumn b t.2 bit
  pure (place s.1 t.1 bit output, scale coefficient s.2)

def factorAt [Neg A] (original : Nat) (state : Lane A) (t : Term) : Lane A :=
  let bit := original.testBit t.1
  let v := ket t.2 bit
  (place state.1 t.1 bit v.1, scale v.2 state.2)

def sourceApply [Neg A] (b : Backend) (targets : List Nat) (labels : List Factor) (start : Lane A) :
    Option (Lane A) := (targets.zip (sourceOrder b labels)).foldlM (sourceStep b) start

def reference [Neg A] (targets : List Nat) (labels : List Factor) (start : Lane A) : Lane A :=
  (targets.zip labels).foldl (factorAt start.1) start


-- Consume the shared pair-index proof: low and high are the two
-- actual in-range pair addresses and a Pauli flip selects the other.
theorem same_storage_pair {n target block : Nat} (axis : target < n)
    (fits : block < 2^(n-(target+1))) (off : Fin (2^target)) :
    let low := PairIndex.encode (target := target) (block, 0, off)
    let high := PairIndex.encode (target := target) (block, 1, off)
    low < 2^n ∧ high < 2^n ∧
    place low target false true = high ∧ place high target true false = low := by
  obtain ⟨lo, hi, pair⟩ := PairIndex.pair_spec axis fits off
  exact ⟨lo, hi, pair, by dsimp [place]; rw [← pair, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]⟩

-- A real three-qubit input: keeping shape and norm is not enough.
-- Bit order is the public convention q0 is bit 0.
def witness (b : Backend) : Option (Lane Int) := sourceApply b [2, 0, 1] [.y, .x, .z] (2, (1, 0))
example : witness .cpu32 = some (7, (0, -1)) := by decide
example : witness .cpu64 = some (7, (0, -1)) := by decide
example : witness .metal = some (7, (0, -1)) := by decide
example : witness .cuda = some (7, (0, -1)) := by decide
example : reference [2, 0, 1] [.z, .x, .y] ((2, (1, 0)) : Lane Int) = (1, (0, -1)) := by decide

theorem positioned_ids (ids : List Nat) :
    (ids.map sourceId) = ids.map (fun i => match i with
      | 1 => some .x | 2 => some .y | 3 => some .z | _ => none) := by
  apply List.map_congr_left
  intro i _
  rfl

theorem original_pairs (b : Backend) (targets : List Nat) (labels : List Factor) :
    targets.zip (sourceOrder b labels) = targets.zip labels := by cases b <;> rfl

private theorem other_bit (current target other : Nat) (old new : Bool) (apart : other ≠ target) :
    (place current target old new).testBit other = current.testBit other := by
  unfold place
  split
  · rfl
  · rw [Nat.testBit_xor, Nat.testBit_two_pow]
    simp [Ne.symm apart]

private theorem fold_at_original [Neg A] (b : Backend) (steps : List Term) (start : Lane A)
    (original : Nat) (distinct : (steps.map Prod.fst).Nodup)
    (agrees : ∀ t ∈ steps, start.1.testBit t.1 = original.testBit t.1) :
    steps.foldlM (sourceStep b) start = some (steps.foldl (factorAt original) start) := by
  induction steps generalizing start with
  | nil => rfl
  | cons t rest ih =>
    have head := agrees t (by simp)
    have nodup := List.nodup_cons.mp (show (t.1 :: rest.map Prod.fst).Nodup from distinct)
    have next : sourceStep b start t = some (factorAt original start t) := by
      simp [sourceStep, actual_column, factorAt, head]
    simp only [List.foldl_cons, List.foldlM_cons, next]
    apply ih _ nodup.2
    intro s hs
    have apart : s.1 ≠ t.1 := fun same => nodup.1 (same ▸ List.mem_map_of_mem hs)
    unfold factorAt
    rw [other_bit _ _ _ _ _ apart, agrees s (List.mem_cons_of_mem _ hs)]

theorem admitted_signed_permutation [Neg A] (b : Backend) (targets : List Nat) (labels : List Factor)
    (start : Lane A) (distinct : targets.Nodup) (arity : targets.length = labels.length) :
    sourceApply b targets labels start = some (reference targets labels start) := by
  have axes := List.map_fst_zip (Nat.le_of_eq arity)
  unfold sourceApply reference
  rw [original_pairs]
  exact fold_at_original _ _ _ _ (by rwa [axes]) (fun _ _ => rfl)

-- With finite admitted stored components the local pair executor is
-- related to the actual matrix column. This is a lane law, distinct
-- from asserting physical execution correctly implements the local port.
theorem same_pair_next [Neg A] (b : Backend) (targets : List Nat) (labels : List Factor)
    (start : Lane A) (distinct : targets.Nodup) (arity : targets.length = labels.length)
    (takePair : Lane A → Except E R) :
    (match sourceApply b targets labels start with
      | none => none
      | some pair => some (takePair pair)) =
    some (takePair (reference targets labels start)) := by
  rw [admitted_signed_permutation _ _ _ _ distinct arity]

inductive AdmissionFailure where
  | empty | arity | duplicate | outOfRange (target : Nat)
  deriving DecidableEq

-- Gate::pauli checks payload before CircuitBuilder::push checks width;
-- this priority is not the upstream adapter's independent input validation.
def sourceAdmission (width : Nat) (targets : List Nat) (labels : List Factor) :
    Except AdmissionFailure (List Term) :=
  if targets.isEmpty then .error .empty
  else if targets.length != labels.length then .error .arity
  else if ¬ targets.Nodup then .error .duplicate
  else match targets.find? (fun q => width ≤ q) with
    | some bad => .error (.outOfRange bad)
    | none => .ok (targets.zip labels)

theorem duplicate_precedes_width (width : Nat) (targets : List Nat) (labels : List Factor)
    (nonempty : targets ≠ []) (arity : targets.length = labels.length)
    (dup : ¬ targets.Nodup) :
    sourceAdmission width targets labels = .error .duplicate := by
  simp [sourceAdmission, List.isEmpty_iff, nonempty, arity, dup]


theorem admitted_inputs (width : Nat) (targets : List Nat) (labels : List Factor)
    (nonempty : targets ≠ []) (arity : targets.length = labels.length)
    (unique : targets.Nodup) (fits : ∀ q ∈ targets, q < width) :
    sourceAdmission width targets labels = .ok (targets.zip labels) := by
  have noBad : targets.find? (fun q => decide (width ≤ q)) = none := by
    apply List.find?_eq_none.mpr
    intro q h
    simp [Nat.not_le_of_lt (fits q h)]
  simp [sourceAdmission, List.isEmpty_iff, nonempty, arity, unique, noBad]

def quriApply [Neg A] (b : Backend) (width : Nat) (targets ids : List Nat) (input : Lane A) :
    Option (Lane A) := do
  let labels ← ids.mapM sourceId
  let admitted ← (sourceAdmission width targets labels).toOption
  let pair := admitted.unzip
  sourceApply b pair.1 pair.2 input

theorem quri_admitted_same_pair [Neg A] (b : Backend) (width : Nat) (targets ids : List Nat)
    (input : Lane A) (labels : List Factor)
    (decode : ids.mapM (fun i => match i with
      | 1 => some .x | 2 => some .y | 3 => some .z | _ => none) = some labels)
    (nonempty : targets ≠ []) (arity : targets.length = labels.length)
    (unique : targets.Nodup) (fits : ∀ q ∈ targets, q < width) :
    quriApply b width targets ids input = some (reference targets labels input) := by
  unfold quriApply
  rw [show ids.mapM sourceId = some labels from decode]
  simp [admitted_inputs _ _ _ nonempty arity unique fits, Except.toOption,
    List.map_fst_zip (Nat.le_of_eq arity), List.map_snd_zip (Nat.le_of_eq arity.symm)]
  exact admitted_signed_permutation _ _ _ _ unique arity


def parity (basis : Nat) : List Nat → Bool
  | [] => false
  | q :: tail => basis.testBit q ^^ parity basis tail

theorem source_cpu_z_parity (basis : Nat) (targets : List Nat) (acc : Bool) :
    targets.foldl (fun p q => p ^^ basis.testBit q) acc = (acc ^^ parity basis targets) := by
  induction targets generalizing acc with
  | nil => simp [parity]
  | cons q rest ih =>
    simp only [List.foldl_cons, ih, parity]
    cases acc <;> cases basis.testBit q <;> cases parity basis rest <;> rfl

-- A fused all-Z descriptor uses the sign for parity, not an additional
-- axis permutation. This compares the signs, not floating-point runs.
def sign [Neg A] (odd : Bool) (amp : A × A) : A × A :=
  if odd then (-amp.1, -amp.2) else amp

theorem z_reference_matches_parity [Neg A] (involutive : ∀ a : A, -(-a) = a)
    (basis : Nat) (targets : List Nat) (amp : A × A) :
    reference targets (targets.map (fun _ => .z)) (basis, amp) =
      (basis, sign (parity basis targets) amp) := by
  unfold reference
  induction targets generalizing amp with
  | nil => rfl
  | cons q rest ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.foldl_cons, parity]
    cases bit : basis.testBit q
    · simp only [factorAt, bit, ket, place, ite_eq_left, scale, show ¬ ((1, 0) : Int × Int) =
        (-1, 0) from by decide, show ¬ ((1, 0) : Int × Int) = (0, 1) from by decide,
        show ¬ ((1, 0) : Int × Int) = (0, -1) from by decide, Bool.false_xor]
      exact ih amp
    · simp only [factorAt, bit, ket, place, ite_eq_left, scale]
      rw [ih]
      cases parity basis rest <;> simp [sign, involutive]


-- The already reviewed Metal kind=1 descriptor reads parity of the
-- original full logical mask's two halves and selects its (+1,-1) slot.
theorem metal_descriptor_slot (lo hi maskLo maskHi : BitVec 32) :
    NativeDiagonal.lookup 1 lo hi maskLo maskHi 0 0 0 0 =
      some (DiagonalProof.popxor (lo &&& maskLo) (hi &&& maskHi)).toNat := by
  simp [NativeDiagonal.lookup, NativeDiagonal.admitted, NativeDiagonal.slot,
    DiagonalProof.actual_parity]

-- On the actual Metal loop, ? consumes the first reached launch
-- failure; it does not try a later factor or expose a partially updated
-- device pair. The arbitrary callback is the physical launch premise.
def metalLaunch (perform : R → Term → Except E R) (materialize : R → Except E A)
    (state : R) (targets : List Nat) (labels : List Factor) : Except E A :=
  ((targets.zip (sourceOrder .metal labels)).foldlM perform state).bind materialize

theorem first_metal_refusal (perform : R → Term → Except E R) (materialize : R → Except E A)
    (s reached : R) (targets : List Nat) (labels : List Factor)
    (before after : List Term) (term : Term) (failure : E)
    (ordered : targets.zip labels = before ++ term :: after)
    (earlier : before.foldlM perform s = .ok reached) (failed : perform reached term = .error failure) :
    metalLaunch perform materialize s targets labels = .error failure := by
  simp [metalLaunch, original_pairs, ordered, List.foldlM_append, List.foldlM_cons,
    earlier, failed, Bind.bind, Except.bind]

-- The sibling gates and final statevector materialization are separate ports.
-- The checked direct/barrier loops and the raw readback caller both stop on ?.
theorem first_metal_circuit_refusal
    (runGate : R → G → Except E R) (perform : R → Term → Except E R)
    (materialize : R → Except E A) (start atGate atFactor : R)
    (gatesBefore gatesAfter : List G) (targets : List Nat) (labels : List Factor)
    (before after : List Term) (term : Term) (failure : E)
    (gatePrefix : gatesBefore.foldlM runGate start = .ok atGate)
    (ordered : targets.zip labels = before ++ term :: after)
    (factorPrefix : before.foldlM perform atGate = .ok atFactor)
    (failed : perform atFactor term = .error failure) :
    (((gatesBefore.foldlM runGate start).bind fun state =>
        metalLaunch perform Except.ok state targets labels).bind fun state =>
        gatesAfter.foldlM runGate state).bind materialize = .error failure := by
  have factorFailed : metalLaunch perform Except.ok atGate targets labels = .error failure :=
    first_metal_refusal perform Except.ok atGate atFactor targets labels before after term failure
      ordered factorPrefix failed
  simp [gatePrefix, factorFailed, Except.bind]

-- Check the exact raw result, not just the existence of some circuit error.
example
    (launchGate : R → G → Except E R) (launchFactor : R → Term → Except E R)
    (readState : R → Except E A) (initial entering reached : R)
    (preceding following : List G) (targets : List Nat) (labels : List Factor)
    (passed next : List Term) (event : Term) (original : E)
    (gatesOk : preceding.foldlM launchGate initial = .ok entering)
    (positions : targets.zip labels = passed ++ event :: next)
    (factorsOk : passed.foldlM launchFactor entering = .ok reached)
    (refusal : launchFactor reached event = .error original) :
    (do
      let state ← preceding.foldlM launchGate initial
      let pastGate ← metalLaunch launchFactor Except.ok state targets labels
      let final ← following.foldlM launchGate pastGate
      readState final) = .error original := by
  rw [← bind_assoc, ← bind_assoc]
  exact first_metal_circuit_refusal launchGate launchFactor readState initial entering reached
    preceding following targets labels passed next event original gatesOk positions factorsOk refusal

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``actual_column, ``positioned_ids, ``same_storage_pair, ``same_pair_next, ``quri_admitted_same_pair,
      ``duplicate_precedes_width, ``source_cpu_z_parity, ``z_reference_matches_parity, ``metal_descriptor_slot,
      ``first_metal_refusal, ``first_metal_circuit_refusal] do
    let extra := (← Lean.collectAxioms name).filter fun ax => !allowed.contains ax
    unless extra.isEmpty do Lean.throwError m!"unexpected plain-Pauli axioms for {name}: {extra.toList}"
  Lean.logInfo "plain Pauli: actual basis columns, original live pair and first typed failure checked"

end PlainPauli
