namespace QuriTrajectoryBridge

-- A checked input entry addressed in the resolver's original order. A matrix
-- is indexed before lowering; extents, array ownership, and layout validity
-- are the premises of observing those cells in the bridge.
structure Application (A : Type) where
  boundary : Nat
  targets : List Nat
  operators : List (Nat → Nat → A × A)

-- Materialization may share matrix storage but each occurrence owns its targets.
def materialize {A : Type} (xs : List (Application A)) : List (Application A) :=
  xs.map fun a => { a with targets := sourceTargets (xs.map Application.targets) a.targets }

theorem occurrence_targets {A : Type} (xs : List (Application A)) :
    materialize xs = xs := by
  simp [materialize, sourceTargets]

def copyMatrix {A : Type} (m : Nat → Nat → A × A) : Nat → Nat → A × A :=
  fun i j =>
    let cell := if sourceTranspose then m j i else m i j
    (cell.1, cell.2)

def sourceApplication {A : Type} (original : List (Application A)) (i : Nat) :
    Option (Application A) := do
  let boundaryOwner ← original[i]?
  let channelOwner ← original[sourceChannelIndex original.length i]?
  let targets := if sourceReverseTargets then channelOwner.targets.reverse else channelOwner.targets
  return ⟨boundaryOwner.boundary, targets, channelOwner.operators.map copyMatrix⟩

private theorem matrix_unchanged {A : Type} (m : Nat → Nat → A × A) :
    copyMatrix m = m := by
  funext i j
  simp [copyMatrix, sourceTranspose]

theorem exact_application {A : Type} (original : List (Application A)) (i : Nat) :
    sourceApplication original i = original[i]? := by
  cases h : original[i]? with
  | none => simp [sourceApplication, h]
  | some a =>
    have unchanged : (copyMatrix : (Nat → Nat → A × A) → Nat → Nat → A × A) = id :=
      funext matrix_unchanged
    cases a
    simp [sourceApplication, sourceChannelIndex, sourceReverseTargets, h, unchanged]

def sourceSeed (word : UInt64) : UInt64 :=
  let passed := if sourceWideSeed then word else word &&& 0xffffffff
  if sourceNativeSeed then passed else 0

theorem exact_seed (word : UInt64) : sourceSeed word = word := by
  simp [sourceSeed, sourceWideSeed, sourceNativeSeed]

abbrev Counts := Nat → Option Nat
abbrev NativeRows := List (Nat × Nat)

-- The shared native result supplies positive, strictly ascending unique keys.
-- With unique keys, the public dict agrees with exact lookup on these rows;
-- this is not a second implementation of the histogram.
def counts (rows : NativeRows) : Counts :=
  fun key => ((rows.find? fun row => row.1 == key).map Prod.snd)

-- S is the selected device/precision and native circuit/initial state.
-- Its construction is checked by the separate conversion/admission contracts.
abbrev Dispatch (A S E : Type) :=
  S → Nat → UInt64 → (Nat → Option (Application A)) → Except E NativeRows

-- The stream contains the raw *outer* words, not the native LCG words.
-- `prepared` is the existing validation, materialization and device selection.
-- Standard Python exception propagation and native translation are boundaries.
def invoke {A S E : Type} (shots cursor : Nat) (stream : Nat → UInt64)
    (prepared : Except E (S × List (Application A))) (native : Dispatch A S E) :
    Nat × Except E Counts :=
  if shots = 0 then (cursor, .ok (counts []))
  else match prepared with
  | .error first => (cursor, .error first)
  | .ok (source, applications) =>
    (cursor + 1, (native source shots (sourceSeed (stream cursor))
      (sourceApplication (materialize applications))).map counts)

theorem zero_bypasses {A S E : Type} (cursor : Nat) (stream : Nat → UInt64)
    (prepared : Except E (S × List (Application A))) (native : Dispatch A S E) :
    invoke 0 cursor stream prepared native = (cursor, .ok (counts [])) := by
  simp [invoke]

theorem refusal_before_draw {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (first : E) (native : Dispatch A S E) :
    invoke shots cursor stream (.error first) native = (cursor, .error first) := by
  simp [invoke, positive]

theorem released_to_native {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (native : Dispatch A S E) :
    invoke shots cursor stream (.ok (source, original)) native =
      (cursor + 1, (native source shots (stream cursor) (fun i => original[i]?)).map counts) := by
  have schedule : sourceApplication original = fun i => original[i]? :=
    funext (exact_application original)
  simp [invoke, positive, exact_seed, occurrence_targets, schedule]

-- The actual matching failure after draw cannot masquerade as partial rows
-- or roll back. In the next attempted launch the cursor selects the next word.
theorem failure_then_next {A S E : Type} (shots nextShots cursor : Nat) (positive : shots ≠ 0)
    (nextPositive : nextShots ≠ 0) (stream : Nat → UInt64) (first : E) (source nextSource : S)
    (original next : List (Application A)) (native : Dispatch A S E)
    (failed : native source shots (stream cursor) (fun i => original[i]?) = .error first) :
    let result := invoke shots cursor stream (.ok (source, original)) native
    result = (cursor + 1, .error first) ∧
    invoke nextShots result.1 stream (.ok (nextSource, next)) native =
      (cursor + 2, (native nextSource nextShots (stream (cursor + 1))
        (fun i => next[i]?)).map counts) := by
  rw [released_to_native shots cursor positive, failed]
  exact ⟨rfl, released_to_native nextShots (cursor + 1) nextPositive stream nextSource next native⟩

-- Specify success by membership of the original native pair, not by using
-- counts on both sides. Distinct keys are the existing CPU row contract.
theorem native_count_at (rows : NativeRows) (unique : (rows.map Prod.fst).Nodup)
    (member : (key, count) ∈ rows) : counts rows key = some count := by
  induction rows with
  | nil => simp at member
  | cons entry tail ih =>
    obtain ⟨headKey, headCount⟩ := entry
    simp only [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp member with head | rest
    · cases head
      simp [counts]
    · have different : headKey ≠ key := by
        intro equal
        apply unique.1
        rw [equal]
        exact List.mem_map.mpr ⟨(key, count), rest, rfl⟩
      simpa [counts, different] using ih unique.2 rest

theorem public_count_at {A S E : Type} (s c : Nat) (positive : s ≠ 0) (words : Nat → UInt64)
    (source : S) (original : List (Application A)) (dispatch : Dispatch A S E)
    (rows : NativeRows) (success : dispatch source s (words c) (fun i => original[i]?) = .ok rows)
    (unique : (rows.map Prod.fst).Nodup) (member : (key, count) ∈ rows) :
    let result := invoke s c words (.ok (source, original)) dispatch
    (result.1, result.2.map (fun lookup => lookup key)) = (c + 1, .ok (some count)) := by
  rw [released_to_native s c positive, success]
  change (c + 1, Except.ok (counts rows key)) = (c + 1, Except.ok (some count))
  rw [native_count_at rows unique member]

-- The ordinary consumer must see the original row values, without counts as
-- its reference and without assuming what the public function returned.
example {A S E : Type} (s c : Nat) (positive : s ≠ 0) (words : Nat → UInt64)
    (source : S) (original : List (Application A)) (dispatch : Dispatch A S E)
    (rows : NativeRows) (success : dispatch source s (words c) (fun i => original[i]?) = .ok rows)
    (unique : (rows.map Prod.fst).Nodup) (member : (key, count) ∈ rows) :
    ((invoke s c words (.ok (source, original)) dispatch).2.map (fun lookup => lookup key)) =
      .ok (some count) :=
  congrArg Prod.snd (public_count_at s c positive words source original dispatch rows
    success unique member)

-- Public shot validation precedes the zero shortcut. The pre-seed preparation
-- and the callback are the separately checked adapter and callback boundaries.
def invokeCuda {A S E : Type} (request : Except E Nat) (cursor : Nat) (stream : Nat → UInt64)
    (prepared : Except E (S × List (Application A))) (cpu cuda : Dispatch A S E) :
    Nat × Except E Counts :=
  match request with
  | .error first => (cursor, .error first)
  | .ok shots =>
    invoke shots cursor stream prepared (if sourceCudaUsesCpu then cpu else cuda)

theorem cuda_admission {A S E : Type} (cursor : Nat) (stream : Nat → UInt64)
    (prepared : Except E (S × List (Application A))) (cpu cuda : Dispatch A S E) (first : E) :
    invokeCuda (.error first) cursor stream prepared cpu cuda = (cursor, .error first) ∧
    invokeCuda (.ok 0) cursor stream prepared cpu cuda = (cursor, .ok (counts [])) := by
  simp [invokeCuda, invoke]

theorem cuda_exact_route {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (cpu cuda : Dispatch A S E) :
    invokeCuda (.ok shots) cursor stream (.ok (source, original)) cpu cuda =
      (cursor + 1, (cuda source shots (stream cursor) (fun i => original[i]?)).map counts) := by
  simpa [invokeCuda, sourceCudaUsesCpu] using
    released_to_native shots cursor positive stream source original cuda

-- Even with the same request, a CPU success cannot replace an original CUDA
-- refusal. E retains the whole error payload, not only its class.
example {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (cpu cuda : Dispatch A S E) (first : E)
    (failed : cuda source shots (stream cursor) (fun i => original[i]?) = .error first) :
    invokeCuda (.ok shots) cursor stream (.ok (source, original)) cpu cuda =
      (cursor + 1, .error first) := by
  rw [cuda_exact_route shots cursor positive, failed]
  rfl

example {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (cpu cuda : Dispatch A S E) (rows : NativeRows)
    (success : cuda source shots (stream cursor) (fun i => original[i]?) = .ok rows)
    (unique : (rows.map Prod.fst).Nodup) (member : (key, count) ∈ rows) :
    ((invokeCuda (.ok shots) cursor stream (.ok (source, original)) cpu cuda).2.map
      (fun lookup => lookup key)) = .ok (some count) := by
  rw [cuda_exact_route shots cursor positive, success]
  change (Except.ok (counts rows key) : Except E (Option Nat)) = _
  rw [native_count_at rows unique member]

-- Observable failure priorities: no model of successful backend internals.
-- A successful stage hands off to the next, and a reached failure stops it.
def firstRefusal (observe : String → Option E) : List String → Option E
  | [] => none
  | stage :: remaining =>
    match observe stage with
    | some err => some err
    | none => firstRefusal observe remaining

theorem cuda_precision_route (isF64 : Bool) : sourceUsesSharedGpu isF64 = isF64 := by
  cases isF64 <;> rfl

-- Projection of successful checked arithmetic. Each application stores
-- two scalar planes per operator and one array of u32 targets.
structure SharedChannel where
  dimension : Nat
  operators : Nat
  targets : Nat

def sharedStep (scalar : Nat) (acc : Nat × Nat) (c : SharedChannel) : Nat × Nat :=
  let matrix := c.dimension * c.dimension * scalar
  let targets := 4 * c.targets
  (max (max acc.1 matrix) targets, matrix * 2 * c.operators + targets + acc.2)

def channelBytes (scalar : Nat) (c : SharedChannel) :=
  2 * (c.dimension * c.dimension * scalar) * c.operators + 4 * c.targets

theorem shared_fold (scalar : Nat) (cs : List SharedChannel) (x : Nat × Nat) :
    let r := cs.foldl (sharedStep scalar) x
    r.2 = x.2 + (cs.map (channelBytes scalar)).sum ∧
    ∀ limit, r.1 ≤ limit ↔ x.1 ≤ limit ∧
      ∀ c ∈ cs, c.dimension * c.dimension * scalar ≤ limit ∧ 4 * c.targets ≤ limit := by
  induction cs generalizing x with
  | nil => simp
  | cons c cs ih =>
    obtain ⟨total, largest⟩ := ih (sharedStep scalar x c)
    simp only [List.foldl_cons, total, largest, List.map_cons, List.sum_cons]
    constructor
    · simp only [sharedStep, channelBytes, Nat.mul_comm _ 2]; omega
    · intro limit
      simp [sharedStep, Nat.max_le, and_assoc]

theorem shared_workspace (scalar len gateLargest gateBytes : Nat) (channels : List SharedChannel) :
    let plane := len * scalar
    let start := (max gateLargest (plane * 2), sourceSharedScratch plane gateBytes)
    let result := channels.foldl (sharedStep scalar) start
    plane * 2 + result.2 + 4 = 8 * plane + gateBytes + 4 +
      (channels.map (channelBytes scalar)).sum ∧
    ∀ limit, result.1 ≤ limit ↔ gateLargest ≤ limit ∧ 2 * plane ≤ limit ∧
      ∀ c ∈ channels, c.dimension * c.dimension * scalar ≤ limit ∧ 4 * c.targets ≤ limit := by
  dsimp only
  rw [(shared_fold scalar channels _).1]
  constructor
  · unfold sourceSharedScratch; omega
  · intro limit
    rw [(shared_fold scalar channels _).2]
    simp [Nat.max_le, Nat.mul_comm _ 2, and_assoc]

def sharedRefusal (largest page total capacity : Nat) : Option (Nat × Nat) :=
  if sourceSharedPage largest page then some (largest, page)
  else if sourceSharedCapacity total capacity then some (total, capacity)
  else none

theorem shared_limits (largest page total capacity : Nat) :
    sharedRefusal largest page total capacity =
      if page < largest then some (largest, page)
      else if capacity < total then some (total, capacity) else none := by
  simp [sharedRefusal, sourceSharedPage, sourceSharedCapacity]

theorem shared_order :
    sourceSharedRun = ["shots", "request", "preflight", "state", "initialize", "launch"] ∧
    sourceSharedChecks = ["client", "page", "capacity", "grid"] ∧
    sourceSharedExecute = ["initialRe", "initialIm", "active", "scratch", "tree",
      "channels", "weights", "counts", "rng", "restore", "schedule", "reduce", "sample",
      "count"] := by decide

-- Only the direct f32 route uses these ordered allocation checks.
def preflightOrder : List String :=
  ["shotWidth", "request", "gates", "layouts", "sizing", "hostState", "hostCounts",
    "hostProbabilities", "context", "quota", "deviceInitial", "upload", "rng"]

theorem native_admission_order : sourcePreflight = preflightOrder := rfl

example : sourceShotChecks = ["integral", "admitted", "convert", "nonnegative", "fits", "return"] ∧
    sourceOuter = ["plan", "materialize", "construct", "seed", "native"] ∧
    sourceConstructor = ["device", "precision", "os", "availability", "return"] :=
  ⟨rfl, rfl, rfl⟩

-- Exact pre-overflow byte obligations for the two f32 buffers and sparse
-- pairs of u64, conditional on Rust type sizes and representability.
example (len shots : Nat) :
    sourceBytes len shots = (4 * len, 8 * len, 16 * min len shots) := by
  simp [sourceBytes, Nat.mul_comm, Nat.mul_assoc, Nat.min_comm]

structure PageRefusal where
  requestedBytes : Nat
  limitBytes : Nat

def nativePageRefusal (bytes limit : Nat) : Option PageRefusal :=
  if sourceQuotaFails bytes limit then
    let fields := sourceQuotaFields bytes limit
    some ⟨fields.1, fields.2⟩
  else none

theorem exact_public_quota (bytes limit : Nat) :
    nativePageRefusal bytes limit =
      if limit < bytes then some ⟨bytes, limit⟩ else none := by
  simp [nativePageRefusal, sourceQuotaFails, sourceQuotaFields]

example (bytes : Nat) : nativePageRefusal bytes bytes = none := by simp [exact_public_quota]

-- This quota slice starts after execution-level checks and page-limit readback.
-- The four fixed checks precede the separately observed channel checks.
theorem first_fixed_allocation (len limit : Nat) :
    (sourceFixedAllocations len).findSome? (fun bytes => nativePageRefusal bytes limit) =
      [4 * len, 8 * len, 4, 8].findSome?
        (fun bytes => if limit < bytes then some (⟨bytes, limit⟩ : PageRefusal) else none) := by
  have bytes : sourceFixedAllocations len = [4 * len, 8 * len, 4, 8] := by
    simp [sourceFixedAllocations, sourceBytes, Nat.mul_comm, Nat.mul_assoc]
  simp only [bytes, exact_public_quota]

-- Readback is an external input from the selected context; its integrity and
-- the target usize width are premises. Conversion failure precedes fixed checks.
def reportedFixedQuota (len reported usizeMax : Nat) : Except String (Option PageRefusal) :=
  (sourceReadPageLimit reported usizeMax).map fun limit =>
    (sourceFixedAllocations len).findSome? (fun bytes => nativePageRefusal bytes limit)

theorem exact_reported_quota (len reported usizeMax : Nat) :
    reportedFixedQuota len reported usizeMax =
      if reported ≤ usizeMax then
        .ok ([4 * len, 8 * len, 4, 8].findSome? fun bytes =>
          if reported < bytes then some ⟨bytes, reported⟩ else none)
      else .error "CUDA device max_page_size conversion" := by
  by_cases representable : reported ≤ usizeMax
  · simp [reportedFixedQuota, sourceReadPageLimit, representable, first_fixed_allocation,
      Except.map]
  · simp [reportedFixedQuota, sourceReadPageLimit, representable, Except.map]

def checkedCuda {A S E : Type} (observe : String → Option E) (cuda : Dispatch A S E) :
    Dispatch A S E :=
  fun request shots seed applications =>
    match firstRefusal observe sourcePreflight with
    | some first => .error first
    | none => cuda request shots seed applications

-- Even if a later allocation/launch would also fail with another payload,
-- it cannot replace the first failure or publish any rows from the call.
example {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (cpu cuda : Dispatch A S E) (observe : String → Option E) (first : E)
    (reached : firstRefusal observe preflightOrder = some first) :
    invokeCuda (.ok shots) cursor stream (.ok (source, original)) cpu (checkedCuda observe cuda) =
      (cursor + 1, .error first) := by
  rw [cuda_exact_route shots cursor positive]
  simp [checkedCuda, native_admission_order, reached, Except.map]

-- Admission is not success. Preserve the entire subsequent native result of
-- this admitted request (including any first typed failure), before counting.
theorem admitted_cuda_result {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (cpu cuda : Dispatch A S E) (observe : String → Option E)
    (admitted : firstRefusal observe preflightOrder = none) :
    invokeCuda (.ok shots) cursor stream (.ok (source, original)) cpu (checkedCuda observe cuda) =
      (cursor + 1, (cuda source shots (stream cursor) (fun i => original[i]?)).map counts) := by
  rw [cuda_exact_route shots cursor positive]
  simp [checkedCuda, native_admission_order, admitted]

example {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (cpu cuda : Dispatch A S E) (observe : String → Option E)
    (admitted : firstRefusal observe preflightOrder = none) (first : E)
    (native : cuda source shots (stream cursor) (fun i => original[i]?) = .error first) :
    invokeCuda (.ok shots) cursor stream (.ok (source, original)) cpu (checkedCuda observe cuda) =
      (cursor + 1, .error first) := by
  rw [admitted_cuda_result shots cursor positive stream source original cpu cuda observe admitted,
    native]
  rfl

-- Require the original row on the same checked CUDA path, not just on an
-- unchecked dispatch with identical input shape.
example {A S E : Type} (shots cursor : Nat) (positive : shots ≠ 0)
    (stream : Nat → UInt64) (source : S) (original : List (Application A))
    (cpu cuda : Dispatch A S E) (observe : String → Option E)
    (admitted : firstRefusal observe preflightOrder = none) (rows : NativeRows)
    (native : cuda source shots (stream cursor) (fun i => original[i]?) = .ok rows)
    (unique : (rows.map Prod.fst).Nodup) (member : (key, count) ∈ rows) :
    let result := invokeCuda (.ok shots) cursor stream (.ok (source, original))
      cpu (checkedCuda observe cuda)
    (result.1, result.2.map (fun lookup => lookup key)) = (cursor + 1, .ok (some count)) := by
  rw [admitted_cuda_result shots cursor positive stream source original cpu cuda observe admitted,
    native]
  simp only [Except.map]
  exact congrArg (fun value => (cursor + 1, Except.ok value)) (native_count_at rows unique member)

-- Both edges are consumed unconditionally by the normal Lean gate.
example : sourcePreflight = preflightOrder := native_admission_order
example (bytes limit : Nat) :
    nativePageRefusal bytes limit = (if limit < bytes then some ⟨bytes, limit⟩ else none) :=
  exact_public_quota bytes limit
example : reportedFixedQuota 8 32 64 = .ok (some ⟨64, 32⟩) := by
  simpa using exact_reported_quota 8 32 64

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for n in #[``occurrence_targets, ``exact_application, ``exact_seed, ``zero_bypasses, ``refusal_before_draw,
      ``released_to_native, ``failure_then_next, ``public_count_at, ``cuda_admission, ``cuda_exact_route,
      ``shared_workspace, ``shared_limits, ``shared_order, ``cuda_precision_route, ``native_admission_order, ``exact_public_quota, ``first_fixed_allocation,
      ``exact_reported_quota, ``admitted_cuda_result] do
    let extra := (← Lean.collectAxioms n).filter (fun a => !allowed.contains a)
    if !extra.isEmpty then throwError "unexpected QURI trajectory bridge axiom: {n} {extra}"
  Lean.logInfo "QURI trajectory bridge: source operands and typed endpoints checked"

end QuriTrajectoryBridge
