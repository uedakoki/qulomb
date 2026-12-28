namespace PreparedGpuPauli

open PauliReduction ScalarAngle
open RetainedCpuPauli (Planes)

-- Interpret the checked host loop with a finite fuel and retain its exit
-- stride: the theorem below shows that it stops at zero before exhaustion.
def hostWhile (next : Nat → Nat) : Nat → Nat → List Nat × Nat
  | 0, stride => ([], stride)
  | fuel + 1, stride =>
    if stride = 0 then ([], 0) else
      let out := hostWhile next fuel (next stride)
      (stride :: out.1, out.2)

def referenceStrides : Nat → List Nat
  | 0 => []
  | n + 1 => 2^n :: referenceStrides n

private theorem pow_split (n : Nat) : 2^(n+1) = 2^n + 2^n := by simp [Nat.pow_succ, Nat.mul_two]

private theorem pow_half (n : Nat) : 2^(n+1) / 2 = 2^n := by rw [pow_split]; omega

private theorem exact_schedule (n : Nat) :
    hostWhile (· / 2) (n+1) (2^n / 2) = (referenceStrides n, 0) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [pow_half, hostWhile, ite_eq_right (Nat.ne_of_gt (Nat.two_pow_pos n)), ih]
    rfl

inductive Backend
  | metal | cuda

def Backend.schedule : Backend → Nat → List Nat × Nat
  | .metal, n => hostWhile metalPauliNext (n+1) (metalPauliFirst (2^n))
  | .cuda, n => hostWhile cudaPauliNext (n+1) (cudaPauliFirst (2^n))

private theorem is_power (n : Nat) : (2^n).isPowerOfTwo := ⟨n, rfl⟩

theorem source_schedule (back : Backend) (n : Nat) : back.schedule n = (referenceStrides n, 0) := by
  have m : metalPauliNext = (· / 2) := rfl
  have c : cudaPauliNext = (· / 2) := rfl
  cases back with
  | metal =>
    simpa [Backend.schedule, metalPauliFirst, m, Nat.nextPowerOfTwo_eq_self (is_power n)]
      using exact_schedule n
  | cuda =>
    simpa [Backend.schedule, cudaPauliFirst, c, Nat.nextPowerOfTwo_eq_self (is_power n)]
      using exact_schedule n

-- The in-place launch is interpreted as successive layers. Distinct
-- active lanes write different left slots and no active lane can write a
-- right operand of another. Cross-launch visibility remains external.
def reduce (len : Nat) (delta : Nat → Nat → Rat) :
    List Nat → (Nat → Rat) → Rat
  | [], values => values 0
  | stride :: tail, values =>
      reduce len delta tail (fun i =>
        let right := gpuPauliRight i stride
        if i < stride ∧ right < len then values i + values right + delta stride i else values i)

theorem source_layer_addresses (stride i j : Nat) (hi : i < stride) (hj : j < stride) :
    gpuPauliRight i stride < 2 * stride ∧ gpuPauliRight i stride ≠ j ∧
    (i ≠ j → gpuPauliRight i stride ≠ gpuPauliRight j stride) := by
  unfold gpuPauliRight
  omega

def addResidual (delta : Nat → Nat → Rat) (strides : List Nat) : Rat :=
  (strides.map fun stride => ((List.range stride).map (delta stride)).sum).sum

private theorem sum_add (is : List Nat) (f g : Nat → Rat) :
    (is.map (fun i => f i + g i)).sum = (is.map f).sum + (is.map g).sum := by
  induction is with
  | nil => simp [Rat.add_zero]
  | cons i rest ih => simp only [List.map_cons, List.sum_cons, ih]; grind

theorem visits_all_leaves (n len : Nat) (values : Nat → Rat) (size : 2^n ≤ len)
    (delta : Nat → Nat → Rat) :
    reduce len delta (referenceStrides n) values =
      ((List.range (2^n)).map values).sum + addResidual delta (referenceStrides n) := by
  induction n generalizing values with
  | zero => simp [reduce, referenceStrides, addResidual, Rat.add_zero]
  | succ n ih =>
    have width := pow_split n
    rw [referenceStrides, reduce, ih _ (by omega), width, List.range_add, List.map_append,
      List.sum_append]
    simp only [List.map_map, Function.comp_def, addResidual, List.map_cons, List.sum_cons]
    have mapped : (List.range (2^n)).map
          (fun i => if i < 2^n ∧ gpuPauliRight i (2^n) < len then
              values i + values (gpuPauliRight i (2^n)) + delta (2^n) i else values i) =
        (List.range (2^n)).map (fun i => values i + values (2^n + i) + delta (2^n) i) := by
      apply List.map_congr_left
      intro i hi
      have h : i < 2^n := List.mem_range.mp hi
      simp [gpuPauliRight, h, show i + 2^n < len by omega, Nat.add_comm]
    rw [mapped, sum_add, sum_add]
    grind

def roundedRun (back : Backend) (n : Nat) (values : Nat → Rat) (delta : Nat → Nat → Rat) : Rat :=
  reduce (2^n) delta (back.schedule n).1 values

def run (back : Backend) (n : Nat) (values : Nat → Rat) : Rat :=
  roundedRun back n values (fun _ _ => 0)

private theorem sum_zero (is : List Nat) : (is.map fun _ => (0 : Rat)).sum = 0 := by
  induction is <;> simp_all [Rat.add_zero]

private theorem no_residual (strides : List Nat) : addResidual (fun _ _ => 0) strides = 0 := by
  simp [addResidual, sum_zero]

theorem source_reduces_all (back : Backend) (n : Nat) (values : Nat → Rat) :
    run back n values = ((List.range (2^n)).map values).sum := by
  rw [run, roundedRun, source_schedule, visits_all_leaves _ _ _ (Nat.le_refl _), no_residual]
  exact Rat.add_zero _

def zeroMasks : Masks := ⟨0,false,0⟩

-- Logical view of the checked native flip, parity and Y mask. Reading both
-- encoded planes and the fixed-width lane implementation is conditional on
-- admission/representability, not assumed to supply a correct scalar.
def sourceAction (word : Word) (i : Nat) : Nat × C :=
  let m := word.foldl (update i) zeroMasks
  (gpuPauliTarget i m.flip, phase m)

def sourceLeaf (p : Planes) (word : Word) (i : Nat) : Rat :=
  let (target, factor) := sourceAction word i
  sourceGpu (p.amplitude target) (p.amplitude i) factor

private theorem bounded_flip (n source : Nat) (m : Masks) (word : Word)
    (initial : m.flip < 2^n) (legal : ∀ fq ∈ word, fq.2 < n) :
    (word.foldl (update source) m).flip < 2^n := by
  induction word generalizing m with
  | nil => exact initial
  | cons fq rest ih =>
    obtain ⟨f,q⟩ := fq
    simp only [List.foldl_cons]
    apply ih
    · have bit : 1 <<< q < 2^n := by
        rw [Nat.shiftLeft_eq, Nat.one_mul]
        exact Nat.pow_lt_pow_right (by decide) (legal _ List.mem_cons_self)
      cases f
      · exact Nat.xor_lt_two_pow initial bit
      · exact Nat.xor_lt_two_pow initial bit
      · exact initial
    · exact fun fq h => legal fq (List.mem_cons_of_mem _ h)

-- The selected source and XOR target index the *same* admitted real and
-- imaginary buffers; neither accesses the model's default outside the planes.
theorem source_stored_operands (n i : Nat) (p : Planes) (word : Word)
    (realWidth : p.re.length = 2^n) (imagWidth : p.im.length = 2^n)
    (lane : i < 2^n) (legal : ∀ fq ∈ word, fq.2 < n) :
    let (target, factor) := sourceAction word i
    ∃ (hr : target < p.re.length) (hi : target < p.im.length)
      (sr : i < p.re.length) (si : i < p.im.length),
      sourceLeaf p word i = sourceGpu (p.re[target]'hr, p.im[target]'hi)
        (p.re[i]'sr, p.im[i]'si) factor := by
  dsimp only
  have flip := bounded_flip n i zeroMasks word (show 0 < 2^n from Nat.two_pow_pos n) legal
  have target : (sourceAction word i).1 < 2^n := by
    exact Nat.xor_lt_two_pow lane flip
  refine ⟨realWidth.symm ▸ target, imagWidth.symm ▸ target,
    realWidth.symm ▸ lane, imagWidth.symm ▸ lane, ?_⟩
  simp [sourceLeaf, Planes.amplitude, realWidth.symm ▸ target,
    imagWidth.symm ▸ target, realWidth.symm ▸ lane, imagWidth.symm ▸ lane]

theorem same_leaf (p : Planes) (word : Word) (i : Nat) :
    sourceLeaf p word i =
      let (target, phase) := word.foldl (advance i) (i,(1,0))
      contribution (p.amplitude target) (p.amplitude i) phase := by
  have seed : finish i zeroMasks = (i, (1,0)) := by
    simp [finish, zeroMasks, phase]
  have projection : sourceAction word i = finish i (word.foldl (update i) zeroMasks) := rfl
  rw [sourceLeaf, projection, actions_agree, seed]
  generalize word.foldl (advance i) (i,(1,0)) = action
  obtain ⟨target, factor⟩ := action
  exact (gpu_contraction _ _ _).trans (contraction _ _ _).symm

theorem same_scalar (back : Backend) (p : Planes) (n : Nat) (word : Word) :
    run back n (sourceLeaf p word) = term p.amplitude (List.range (2^n)) word := by
  rw [source_reduces_all, term]
  congr 1
  exact List.map_congr_left (fun i _ => same_leaf p word i)

-- Exact signed bookkeeping for represented finite contributions and
-- additions. The platform must supply their *actual* local residuals;
-- this theorem neither asserts RNE/FTZ nor redefines the public Error field.
theorem finite_scalar_residual (back : Backend) (p : Planes) (n : Nat) (word : Word)
    (leafResidual : Nat → Rat) (addError : Nat → Nat → Rat) :
    roundedRun back n (fun i => sourceLeaf p word i + leafResidual i) addError =
      term p.amplitude (List.range (2^n)) word + ((List.range (2^n)).map leafResidual).sum +
        addResidual addError (referenceStrides n) := by
  rw [roundedRun, source_schedule, visits_all_leaves _ _ _ (Nat.le_refl _), sum_add]
  rw [← source_reduces_all back n, same_scalar]

open PreparedEgress PreparedOwnership

def Backend.slots : Backend → Nat → Nat
  | .metal => metalSlot
  | .cuda => cudaSlot

def Backend.abort : Backend → Bool
  | .metal => metalAbort
  | .cuda => cudaAbort

def Backend.decode : Backend → List Rat → List Rat
  | .metal => metalReadback
  | .cuda => cudaReadback

def Backend.terms {A : Type} (_back : Backend) : List A → List A := gpuPauliMasks

def readReplyWith {E : Type} (back : Backend) (score : Word → Rat)
    (rows : List (Except E Word)) : Except E (List Rat) :=
  (collect back.slots back.abort 0 ((back.terms rows).map (Except.map score))).map
    (observed back.decode)

def readReply {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (rows : List (Except E Word)) : Except E (List Rat) :=
  readReplyWith back (fun word => run back n (sourceLeaf p word)) rows

private theorem visits {A : Type} (back : Backend) (rows : List A) : back.terms rows = rows := by
  cases back <;> rfl

theorem returns_in_request_order {E : Type} (back : Backend) (n : Nat) (p : Planes)
    (words : List Word) :
    readReply (E := E) back n p (words.map Except.ok) =
      .ok (words.map (term p.amplitude (List.range (2^n)))) := by
  let scores := words.map (term p.amplitude (List.range (2^n)))
  have jobs : ((words.map Except.ok).map (fun e => e.map (fun word => run back n (sourceLeaf p word)))) =
      scores.map (Except.ok (ε := E)) := by
    simp [scores, List.map_map, Function.comp_def, Except.map, same_scalar]
  rw [readReply, readReplyWith, visits, jobs]
  cases back with
  | metal =>
    change (collect metalSlot metalAbort 0 (scores.map Except.ok)).map (observed metalReadback) = _
    rw [(emitted_slots (ε := E) scores).1, Except.map, (source_readback scores).2.2.1]
  | cuda =>
    change (collect cudaSlot cudaAbort 0 (scores.map Except.ok)).map (observed cudaReadback) = _
    rw [(emitted_slots (ε := E) scores).2, Except.map, (source_readback scores).2.2.2]

theorem rows_first_failure {E : Type} (back : Backend) (evaluate : Word → Rat)
    (earlier : List Word) (failure : E) (tail : List (Except E Word)) :
    readReplyWith back evaluate (earlier.map Except.ok ++ .error failure :: tail) = .error failure := by
  let done := earlier.map evaluate
  let remaining := tail.map (fun e => e.map evaluate)
  have jobs : ((earlier.map (Except.ok (ε := E)) ++ .error failure :: tail).map
      (fun e => e.map evaluate)) = done.map Except.ok ++ .error failure :: remaining := by
    simp [done, remaining, List.map_map, Function.comp_def, Except.map]
  change (collect back.slots back.abort 0
    ((back.terms (earlier.map Except.ok ++ .error failure :: tail)).map (fun e => e.map evaluate))).map
      (observed back.decode) = _
  rw [visits, jobs]
  cases back with
  | metal =>
    change (collect metalSlot metalAbort 0
      (done.map Except.ok ++ .error failure :: remaining)).map (observed metalReadback) = _
    rw [(emitted_first_failure done failure remaining).1]
    rfl
  | cuda =>
    change (collect cudaSlot cudaAbort 0
      (done.map Except.ok ++ .error failure :: remaining)).map (observed cudaReadback) = _
    rw [(emitted_first_failure done failure remaining).2]
    rfl

def nativeReplyWith {E : Type} (back : Backend) (score : Planes → Word → Rat)
    (rows : List (Except E Word)) (p : Planes) : PreparedCallTrace.Native E :=
  match readReplyWith back (score p) rows with
  | .ok scores => .committed (.ok scores)
  | .error failure => .rejected failure

def nativeReply {E : Type} (back : Backend) (n : Nat) (rows : List (Except E Word))
    (p : Planes) : PreparedCallTrace.Native E :=
  nativeReplyWith back (fun ps word => run back n (sourceLeaf ps word)) rows p

-- The native branch does not provide a precomputed scalar premise. It
-- reduces the actual logical pair of planes belonging to the selected
-- owner. Current and prepared payload equality is the
-- independently established immutable-input premise, not an alias check.
theorem same_owner_weighted {E : Type} (back : Backend) (n limit key handle : Nat)
    (closedError badCount : E) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → Planes) (prepared current : Planes)
    (ownerPayload : stored handle = prepared) (immutable : prepared = current)
    (words : List Word) (weights : List WeightedReduction.C) (shape : words.length = weights.length)
    (cleanup : Except E Unit) :
    PreparedCallTrace.invoke limit false closedError (.ok ()) ⟨some key, some handle⟩ key
      (.ok ()) (.ok handle) account stored (nativeReply back n (words.map Except.ok))
      weights badCount cleanup (.ok ()) =
    ⟨⟨some key, some handle⟩, [], .ok (WeightedReduction.reference
      (words.map fun word => (term current.amplitude (List.range (2^n)) word, (0 : Rat))) weights)⟩ := by
  have reply : nativeReply back n (words.map (Except.ok (ε := E))) current = .committed
      (.ok (words.map (term current.amplitude (List.range (2^n))))) := by
    change (match readReply (E := E) back n current (words.map Except.ok) with
      | .ok scores => PreparedCallTrace.Native.committed (.ok scores)
      | .error failure => .rejected failure) = _
    rw [returns_in_request_order]
  simpa only [Except.map, List.map_map, Function.comp_def] using
    PreparedCallTrace.immutable_hit limit closedError key handle (.ok ()) (.ok handle)
      account stored _ prepared current ownerPayload immutable _ reply weights badCount cleanup
      (.ok ()) (by simpa using shape)

theorem first_failure_no_charge {E : Type} (back : Backend) (score : Planes → Word → Rat)
    (limit handle : Nat)
    (slot : Slot) (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (earlier : List Word) (failure badCount : E) (tail : List (Except E Word))
    (weights : List WeightedReduction.C) (cleanup wrap : Except E Unit) :
    let result := PreparedCallTrace.borrow limit slot (account handle)
      (nativeReplyWith back score (earlier.map Except.ok ++ .error failure :: tail) (stored handle))
      weights badCount cleanup wrap
    result.slot = ⟨none, none⟩ ∧ result.charged = 0 ∧ result.value = .error failure := by
  dsimp only
  rw [nativeReplyWith, rows_first_failure]
  have err := PreparedCallTrace.native_rejection limit slot (account handle) failure
    weights badCount cleanup wrap
  exact ⟨err.1, err.2.2.2.2.1, err.2.2.2.2.2⟩

-- Go beyond the inner borrow: demand the public call on the same selected
-- retained handle preserve the first actual reduction failure. Charging
-- is an internal field of the same borrow, not part of the public object.
theorem public_first_failure {E : Type} (back : Backend) (score : Planes → Word → Rat)
    (limit key handle : Nat)
    (closedError : E) (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (earlier : List Word) (failure badCount : E) (tail : List (Except E Word))
    (weights : List WeightedReduction.C) (cleanup wrap : Except E Unit) :
    let before : Slot := ⟨some key, some handle⟩
    let native := nativeReplyWith back score (earlier.map Except.ok ++ .error failure :: tail)
    let published := PreparedCallTrace.invoke limit false closedError (.ok ()) before key
      (.ok ()) (.ok handle) account stored native weights badCount cleanup wrap
    published.slot = ⟨none, none⟩ ∧ published.value = .error failure ∧
      (PreparedCallTrace.borrow limit before (account handle) (native (stored handle))
        weights badCount cleanup wrap).charged = 0 := by
  dsimp only
  have inner := first_failure_no_charge back score limit handle ⟨some key, some handle⟩
    account stored earlier failure badCount tail weights cleanup wrap
  have stopped : nativeReplyWith back score (earlier.map Except.ok ++ .error failure :: tail)
      (stored handle) = .rejected failure := by
    rw [nativeReplyWith, rows_first_failure]
  refine ⟨?_, ?_, inner.2.1⟩
  · simpa [PreparedCallTrace.invoke, sourceHit, same_identity_reuses] using inner.1
  · simp [PreparedCallTrace.invoke, sourceHit, same_identity_reuses, stopped,
      PreparedCallTrace.native_rejection]

-- Make the mathematical result and its two native exits required by
-- this gate, not just declarations listed in printed diagnostics.
example {E : Type} (back : Backend) (n limit key handle : Nat)
    (closedError badCount failure : E) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → Planes) (current : Planes) (imm : stored handle = current)
    (words earlier : List Word) (tail : List (Except E Word))
    (weights : List WeightedReduction.C) (shape : words.length = weights.length)
    (cleanup : Except E Unit) :
    (PreparedCallTrace.invoke limit false closedError (.ok ()) ⟨some key, some handle⟩ key
      (.ok ()) (.ok handle) account stored (nativeReply back n (words.map Except.ok))
      weights badCount cleanup (.ok ())).value =
        .ok (WeightedReduction.reference
          (words.map fun w => (term current.amplitude (List.range (2^n)) w, (0 : Rat))) weights) ∧
    (let before : Slot := ⟨some key, some handle⟩
     let native := nativeReply back n (earlier.map Except.ok ++ .error failure :: tail)
     let r := PreparedCallTrace.invoke limit false closedError (.ok ()) before key
       (.ok ()) (.ok handle) account stored native weights badCount cleanup (.ok ())
     r.slot = ⟨none, none⟩ ∧ r.value = .error failure ∧
       (PreparedCallTrace.borrow limit before (account handle) (native (stored handle))
         weights badCount cleanup (.ok ())).charged = 0) := by
  exact ⟨congrArg PreparedCallTrace.PublicResult.value
      (same_owner_weighted back n limit key handle closedError badCount
        account stored current current imm rfl words weights shape cleanup),
    public_first_failure back (fun ps w => run back n (sourceLeaf ps w)) limit key handle closedError account stored earlier
      failure badCount tail weights cleanup (.ok ())⟩

example (back : Backend) (p : Planes) (n : Nat) (word : Word)
    (leafResidual : Nat → Rat) (addError : Nat → Nat → Rat) :
    roundedRun back n (fun i => sourceLeaf p word i + leafResidual i) addError -
        term p.amplitude (List.range (2^n)) word =
      ((List.range (2^n)).map leafResidual).sum + addResidual addError (referenceStrides n) := by
  rw [finite_scalar_residual]
  grind

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``source_schedule, ``source_layer_addresses, ``source_stored_operands,
      ``finite_scalar_residual, ``same_owner_weighted, ``public_first_failure] do
    let cols ← Lean.collectAxioms endpoint
    let extra := cols.filter (fun a => !allowed.contains a)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in retained GPU Pauli endpoint {endpoint}: {extra.toList}"
  Lean.logInfo "Retained GPU Pauli endpoints: foundation axiom allowlist checked"

#print axioms visits_all_leaves
end PreparedGpuPauli
