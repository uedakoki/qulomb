namespace PreparedGpuZ

open PreparedGpuPauli PreparedEgress PreparedOwnership ScalarAngle
open RetainedCpuPauli (Planes)

-- Tensor Z acts diagonally: for each occupied requested basis bit there
-- is one factor of -1. Empty qubits (I) leave the unnormalized mass.
def parity (basis : Nat) (qubits : List Nat) (offset : Nat) : Bool :=
  (List.range 32).foldl
    (fun odd i => odd ^^ (basis.testBit (offset+i) && qubits.contains (offset+i))) false

def sign (odd : Bool) : Rat := if odd then -1 else 1

def referenceLeaf (p : Planes) (qs : List Nat) (basis : Nat) : Rat :=
  sign (parity basis qs 0 ^^ parity basis qs 32) * normSquared (p.amplitude basis)

def referenceScore (n : Nat) (p : Planes) (qs : List Nat) : Rat :=
  ((List.range (2^n)).map (referenceLeaf p qs)).sum

def mappedBit (_back : Backend) : Nat → Nat := gpuZBit

def requestedMask (back : Backend) (qs : List Nat) : Nat :=
  qs.foldl (fun mask q => mask ||| (1 <<< mappedBit back q)) 0

private theorem same_qubit (back : Backend) (q : Nat) : mappedBit back q = q := by
  cases back <;> rfl

private theorem bitset (back : Backend) (qs : List Nat) (a i : Nat) :
    (qs.foldl (fun mask q => mask ||| (1 <<< mappedBit back q)) a).testBit i =
      (a.testBit i || qs.contains i) := by
  induction qs generalizing a with
  | nil => simp
  | cons q tl ih =>
    rw [List.foldl_cons, ih, Nat.testBit_or, same_qubit]
    rw [Nat.one_shiftLeft, Nat.testBit_two_pow, List.contains_cons, Bool.or_assoc]
    by_cases e : q = i
    · subst i
      simp
    · have e' : i ≠ q := Ne.symm e
      have b : (i == q) = false := by
        cases h : i == q with
        | false => rfl
        | true => exact False.elim (e' (beq_iff_eq.mp h))
      simp [e, b]

private theorem request_bit (back : Backend) (qs : List Nat) (i : Nat) :
    (requestedMask back qs).testBit i = qs.contains i := by
  simp [requestedMask, bitset]

def low (n : Nat) : BitVec 32 := BitVec.ofNat 32 n
def high (n : Nat) : BitVec 32 := BitVec.ofNat 32 (n >>> 32)

def encoded (back : Backend) (mask : Nat) : BitVec 32 × BitVec 32 :=
  match back with
  | .metal => metalZLanes (low mask) (high mask)
  | .cuda => cudaZLanes (low mask) (high mask)

private theorem same_lanes (back : Backend) (mask : Nat) :
    encoded back mask = (low mask, high mask) := by
  cases back <;> rfl

private theorem low_bit (n i : Nat) (h : i < 32) :
    (low n).getLsbD i = n.testBit i := by
  simp only [low, BitVec.getLsbD_ofNat, h, decide_true, Bool.true_and]

private theorem high_bit (n i : Nat) (h : i < 32) :
    (high n).getLsbD i = n.testBit (32+i) := by
  simp only [high, BitVec.getLsbD_ofNat, h, decide_true, Bool.true_and, Nat.testBit_shiftRight]

private def xorBits (bits : BitVec 32) : Bool :=
  (List.range 32).foldl (fun odd i => odd ^^ bits.getLsbD i) false

-- As in the diagonal-kernel checker, prove the 32-lane xor network
-- against a bit fold, not a handful of selected input words.
local instance : Std.Commutative (fun a b : Bool => a ^^ b) := ⟨Bool.xor_comm⟩
set_option maxRecDepth 5000 in
private theorem kernel_parity (lo hi a b : BitVec 32) :
    zKernelOdd lo hi a b = (xorBits (lo &&& a) ^^ xorBits (hi &&& b)) := by
  simp only [xorBits, show List.range 32 =
    [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]
      from by decide, List.foldl_cons, List.foldl_nil]
  unfold zKernelOdd
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
    Nat.reduceAdd, Bool.false_xor]
  ac_rfl

private theorem fold_step_agrees (xs : List Nat) (a : Bool) (f g : Bool → Nat → Bool)
    (h : ∀ a i, i ∈ xs → f a i = g a i) : xs.foldl f a = xs.foldl g a := by
  induction xs generalizing a with
  | nil => rfl
  | cons i rest ih =>
    rw [List.foldl_cons, List.foldl_cons, h a i List.mem_cons_self]
    exact ih _ (fun b j hj => h b j (List.mem_cons_of_mem _ hj))

def odd (back : Backend) (qs : List Nat) (i : Nat) : Bool :=
  let (a,b) := encoded back (requestedMask back qs)
  zKernelOdd (low i) (high i) a b

theorem requested_parity (back : Backend) (qs : List Nat) (i : Nat) :
    odd back qs i = (parity i qs 0 ^^ parity i qs 32) := by
  rw [odd, same_lanes]
  dsimp only
  rw [kernel_parity]
  congr 1
  · unfold xorBits parity
    apply fold_step_agrees
    intro acc j hj
    have h := List.mem_range.mp hj
    simp [BitVec.getLsbD_and, low_bit _ _ h, request_bit]
  · unfold xorBits parity
    apply fold_step_agrees
    intro acc j hj
    have h := List.mem_range.mp hj
    simp [BitVec.getLsbD_and, high_bit _ _ h, request_bit]

def leaf (rn : Rat → Rat) (back : Backend) (p : Planes) (qs : List Nat) (i : Nat) : Rat :=
  let (r,m) := p.amplitude i
  zKernelLeaf rn (sign (odd back qs i)) r m

theorem same_basis (rn : Rat → Rat) (back : Backend) (n i : Nat) (p : Planes) (qs : List Nat)
    (re : p.re.length = 2^n) (im : p.im.length = 2^n) (lane : i < 2^n) :
    leaf rn back p qs i = zKernelLeaf rn (sign (parity i qs 0 ^^ parity i qs 32))
      (p.re[i]'(re.symm ▸ lane)) (p.im[i]'(im.symm ▸ lane)) := by
  simp [leaf, Planes.amplitude, requested_parity, re.symm ▸ lane, im.symm ▸ lane]

def schedule : Backend → Nat → List Nat × Nat
  | .metal, n => hostWhile metalZNext (n+1) (metalZFirst (2^n))
  | .cuda, n => Backend.schedule .cuda n

theorem z_launch_schedule (back : Backend) (n : Nat) :
    schedule back n = (referenceStrides n, 0) := by
  cases back
  · exact source_schedule .metal n
  · exact source_schedule .cuda n

def score (rn : Rat → Rat) (delta : Nat → Nat → Rat)
    (back : Backend) (n : Nat) (p : Planes) (qs : List Nat) : Rat :=
  reduce (2^n) delta (schedule back n).1 (leaf rn back p qs)

theorem score_residual (rn : Rat → Rat) (delta : Nat → Nat → Rat)
    (back : Backend) (n : Nat) (p : Planes) (qs : List Nat) :
    score rn delta back n p qs = referenceScore n p qs +
      ((List.range (2^n)).map (fun i => leaf rn back p qs i - referenceLeaf p qs i)).sum +
      addResidual delta (referenceStrides n) := by
  have row : ∀ i, leaf rn back p qs i =
      referenceLeaf p qs i + (leaf rn back p qs i - referenceLeaf p qs i) := by
    intro i
    grind
  have add_sums (is : List Nat) : (is.map (leaf rn back p qs)).sum =
      (is.map (referenceLeaf p qs)).sum +
      (is.map (fun i => leaf rn back p qs i - referenceLeaf p qs i)).sum := by
    induction is with
    | nil => simp [Rat.add_zero]
    | cons i rest ih => simp only [List.map_cons, List.sum_cons, ih]; grind
  simp [score, z_launch_schedule, visits_all_leaves _ _ _ (Nat.le_refl _), referenceScore, add_sums]

theorem exact_score (back : Backend) (n : Nat) (p : Planes) (qs : List Nat) :
    score id (fun _ _ => 0) back n p qs = referenceScore n p qs := by
  have each : leaf id back p qs = referenceLeaf p qs := by
    funext i
    simp [leaf, referenceLeaf, requested_parity, zKernelLeaf, normSquared]
  unfold score
  rw [show schedule back n = back.schedule n from (z_launch_schedule back n).trans
      (source_schedule back n).symm, each, ← roundedRun, ← PreparedGpuPauli.run, source_reduces_all]
  rfl

theorem identity_raw_mass (n : Nat) (p : Planes) :
    referenceScore n p [] = ((List.range (2^n)).map (fun i => normSquared (p.amplitude i))).sum := by
  unfold referenceScore
  congr 1
  apply List.map_congr_left
  intro i _
  simp [referenceLeaf, sign, parity, Rat.one_mul]

-- Failure tokens are actual reached effects supplied by the runtime, not
-- a source of arbitrary successful scores. All mask validation precedes
-- the native per-term traversal; readback failure is still pre-commit.
def native {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat)
    (preflight readback : Except E Unit) (rows : List (Except E (List Nat))) :
    PreparedCallTrace.Native E :=
  let jobs := rows.map (fun row => row.map (fun qs => score rn (delta qs) back n p qs))
  match preflight.bind (fun _ =>
      (collect back.slots back.abort 0 jobs).bind (fun written =>
        readback.map (fun _ => observed back.decode written))) with
  | .ok values => .committed (.ok values)
  | .error error => .rejected error

private theorem delivery {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat) (qs : List (List Nat))
    (readback : Except E Unit) :
    native back n p rn delta (.ok ()) readback (qs.map Except.ok) =
      (match readback with
      | .ok _ => .committed (.ok (qs.map (fun q => score rn (delta q) back n p q)))
      | .error e => .rejected e) := by
  let xs := qs.map (fun q => score rn (delta q) back n p q)
  have map_eq : (qs.map (Except.ok (ε := E))).map
      (fun row => row.map (fun q => score rn (delta q) back n p q)) = xs.map Except.ok := by
    simp [xs, List.map_map, Function.comp_def, Except.map]
  simp only [native, map_eq, Except.bind]
  cases back
  · simp only [Backend.slots, Backend.abort, Backend.decode, (emitted_slots (ε := E) xs).1,
      (source_readback xs).2.2.1]
    cases readback with
    | ok x => cases x; rfl
    | error _ => rfl
  · simp only [Backend.slots, Backend.abort, Backend.decode, (emitted_slots (ε := E) xs).2,
      (source_readback xs).2.2.2]
    cases readback with
    | ok x => cases x; rfl
    | error _ => rfl

theorem produced_in_order {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat) (qs : List (List Nat)) :
    native (E := E) back n p rn delta (.ok ()) (.ok ()) (qs.map Except.ok) =
      .committed (.ok (qs.map (fun q => score rn (delta q) back n p q))) :=
  delivery back n p rn delta qs (.ok ())

theorem native_readback_failure {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat) (qs : List (List Nat)) (err : E) :
    native back n p rn delta (.ok ()) (.error err) (qs.map Except.ok) = .rejected err :=
  delivery back n p rn delta qs (.error err)

theorem native_preflight_failure {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat) (rows : List (Except E (List Nat)))
    (readback : Except E Unit) (err : E) :
    native back n p rn delta (.error err) readback rows = .rejected err := rfl

theorem native_first_failure {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat)
    (earlier : List (List Nat)) (error : E) (tail : List (Except E (List Nat)))
    (readback : Except E Unit) :
    native back n p rn delta (.ok ()) readback (earlier.map Except.ok ++ .error error :: tail) =
      .rejected error := by
  let f := fun q => score rn (delta q) back n p q
  let later := tail.map (fun row => row.map f)
  have map_eq : ((earlier.map (Except.ok (ε := E))) ++ .error error :: tail).map
      (fun row => row.map f) = (earlier.map f).map Except.ok ++ .error error :: later := by
    simp [later, List.map_map, Function.comp_def, Except.map]
  simp only [native, Except.bind]
  change (match (collect back.slots back.abort 0
      (((earlier.map (Except.ok (ε := E))) ++ Except.error error :: tail).map (fun row => row.map f))).bind
      (fun written => readback.map (fun _ => observed back.decode written)) with
    | .ok v => PreparedCallTrace.Native.committed (.ok v)
    | .error e => PreparedCallTrace.Native.rejected e) = .rejected error
  rw [map_eq]
  cases back
  · simp only [Backend.slots, Backend.abort, Except.bind,
      (emitted_first_failure (earlier.map f) error later).1]
  · simp only [Backend.slots, Backend.abort, Except.bind,
      (emitted_first_failure (earlier.map f) error later).2]

theorem public_exact {E : Type} (back : Backend) (n limit key handle : Nat)
    (closed badCount : E) (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (p : Planes) (same : stored handle = p) (qs : List (List Nat)) (weights : List WeightedReduction.C)
    (shape : qs.length = weights.length) (cleanup : Except E Unit) :
    (PreparedCallTrace.invoke limit false closed (.ok ()) ⟨some key, some handle⟩ key
      (.ok ()) (.ok handle) account stored
      (fun owner => native back n owner id (fun _ _ _ => 0)
        (.ok ()) (.ok ()) (qs.map Except.ok)) weights badCount cleanup (.ok ())).value =
      .ok (WeightedReduction.reference (qs.map (fun q => (referenceScore n p q, 0))) weights) := by
  have reply : native (E := E) back n p id (fun _ _ _ => 0) (.ok ()) (.ok ()) (qs.map Except.ok) =
      PreparedCallTrace.Native.committed (.ok (qs.map (referenceScore n p))) := by
    simp [produced_in_order, exact_score]
  let call := fun owner => native (E := E) back n owner id (fun _ _ _ => 0)
    (.ok ()) (.ok ()) (qs.map Except.ok)
  have hit := PreparedCallTrace.immutable_hit limit closed key handle (.ok ()) (.ok handle)
    account stored call p p same rfl (qs.map (referenceScore n p)) reply weights badCount cleanup
    (.ok ()) (by simpa using shape)
  simpa [List.map_map, Function.comp_def, call, Except.map] using
    congrArg PreparedCallTrace.PublicResult.value hit

theorem public_first_failure {E : Type} (back : Backend) (n limit key handle : Nat)
    (closed badCount error : E) (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat)
    (rows : List (Except E (List Nat))) (preflight readback : Except E Unit)
    (first : preflight = .error error ∨
      (preflight = .ok () ∧ ∃ (earlier : List (List Nat)) (tail : List (Except E (List Nat))),
        rows = earlier.map Except.ok ++ .error error :: tail) ∨
      (preflight = .ok () ∧ ∃ qs : List (List Nat),
        rows = qs.map Except.ok ∧ readback = .error error))
    (weights : List WeightedReduction.C) (cleanup wrap : Except E Unit) :
    let before : Slot := ⟨some key, some handle⟩
    let call := fun p => native back n p rn delta preflight readback rows
    let result := PreparedCallTrace.invoke limit false closed (.ok ()) before key
      (.ok ()) (.ok handle) account stored call weights badCount cleanup wrap
    result.value = .error error ∧ result.slot = ⟨none, none⟩ ∧
      (PreparedCallTrace.borrow limit before (account handle) (call (stored handle))
        weights badCount cleanup wrap).charged = 0 := by
  dsimp only
  have h (p : Planes) : native back n p rn delta preflight readback rows = .rejected error := by
    rcases first with pre | ⟨pre, earlier, tail, same⟩ | ⟨pre, qs, same, fail⟩
    · rw [pre, native_preflight_failure]
    · rw [pre, same, native_first_failure]
    · rw [pre, same, fail, native_readback_failure]
  rw [h]
  simp [PreparedCallTrace.invoke, PreparedCallTrace.borrow, sourceHit, same_identity_reuses,
    h, PreparedCallTrace.weighted, PreparedEgress.publicResult,
    PreparedCallTrace.values, PreparedCallTrace.committed, PreparedAccounting.reduce,
    PreparedAccounting.step, failed_borrow_keeps_primary, Except.bind]

-- Consume concrete statement types; merely printing an axiom list would
-- also accept a same-named theorem weakened to True.
example {E : Type} (back : Backend) (n limit key handle : Nat)
    (closed badCount error : E) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → Planes) (p : Planes) (same : stored handle = p)
    (qs : List (List Nat)) (weights : List WeightedReduction.C) (shape : qs.length = weights.length)
    (cleanup : Except E Unit) :
    let before : Slot := ⟨some key, some handle⟩
    let call := fun owner => native back n owner id (fun _ _ _ => 0)
      (.ok ()) (.ok ()) (qs.map Except.ok)
    let stopped := fun owner => native back n owner id (fun _ _ _ => 0)
      (.ok ()) (.error error) (qs.map Except.ok)
    (PreparedCallTrace.invoke limit false closed (.ok ()) before key (.ok ()) (.ok handle)
      account stored call weights badCount cleanup (.ok ())).value =
      .ok (WeightedReduction.reference (qs.map (fun q => (referenceScore n p q, 0))) weights) ∧
    (PreparedCallTrace.invoke limit false closed (.ok ()) before key (.ok ()) (.ok handle)
      account stored stopped weights badCount cleanup (.ok ())).value = .error error ∧
    (PreparedCallTrace.borrow limit before (account handle) (stopped (stored handle))
      weights badCount cleanup (.ok ())).charged = 0 := by
  dsimp only
  refine ⟨public_exact back n limit key handle closed badCount account stored p same
    qs weights shape cleanup, ?_⟩
  obtain ⟨failure, _, charge⟩ := public_first_failure back n limit key handle closed badCount error
    account stored id (fun _ _ _ => 0) (qs.map Except.ok) (.ok ()) (.error error)
    (Or.inr (Or.inr ⟨rfl, qs, rfl, rfl⟩)) weights cleanup (.ok ())
  exact ⟨failure, charge⟩

-- A native reduction failure precedes even a readback that would succeed.
-- Consume this branch separately from the failing-readback example above.
example {E : Type} (back : Backend) (n limit key handle : Nat)
    (closed badCount error : E) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → Planes) (rn : Rat → Rat) (delta : List Nat → Nat → Nat → Rat)
    (earlier : List (List Nat)) (tail : List (Except E (List Nat)))
    (readback cleanup wrap : Except E Unit) (weights : List WeightedReduction.C) :
    let before : Slot := ⟨some key, some handle⟩
    let call := fun owner => native back n owner rn delta (.ok ()) readback
      (earlier.map Except.ok ++ .error error :: tail)
    let result := PreparedCallTrace.invoke limit false closed (.ok ()) before key
      (.ok ()) (.ok handle) account stored call weights badCount cleanup wrap
    result.value = .error error ∧ result.slot = ⟨none, none⟩ ∧
      (PreparedCallTrace.borrow limit before (account handle) (call (stored handle))
        weights badCount cleanup wrap).charged = 0 := by
  exact public_first_failure back n limit key handle closed badCount error account stored rn delta
    (earlier.map Except.ok ++ .error error :: tail) (.ok ()) readback
    (Or.inr (Or.inl ⟨rfl, earlier, tail, rfl⟩)) weights cleanup wrap

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``requested_parity, ``same_basis, ``score_residual, ``public_exact,
      ``public_first_failure] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun a => !allowed.contains a)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in GPU I/Z endpoint {endpoint}: {extra.toList}"

-- This finite case is independent of both the mask/stride projection and
-- the generic proof. On |01⟩, I, Z₀, Z₁ are +1, -1, +1.
private def unequal_public_value (back : Backend) : Option WeightedReduction.C :=
    (let p : Planes := ⟨.f32, [0,1,0,0], [0,0,0,0]⟩
     PreparedCallTrace.invoke 12 false 7 (.ok ()) ⟨some 1, some 2⟩ 1 (.ok ()) (.ok 2)
      (fun _ => ⟨true,true,⟨0,0⟩⟩) (fun _ => p)
      (fun owner => native back 2 owner id (fun _ _ _ => 0) (.ok ()) (.ok ())
        [.ok [], .ok [0], .ok [1]])
      [(2,1), (3,2), (5,-4)] 8 (.ok ()) (.ok ())).value.toOption

theorem unequal_public_slots (back : Backend) :
    unequal_public_value back = some (4,-5) := by
  cases back <;> decide +kernel

end PreparedGpuZ
