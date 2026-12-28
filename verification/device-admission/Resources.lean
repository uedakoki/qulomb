namespace DeviceResources
open HostSnapshot

-- Sizes are bytes of one plane or descriptor array. CPU readback aliases
-- the resident allocation. Gate scratch and Pauli reduction never overlap.
theorem cpu_lifetimes (plan output pair selectors phase matrix mask reduction budget : Nat) :
    sourceCpuRun plan output pair (sourceCpuDiagonal selectors phase)
      (sourceCpuUnitary matrix mask pair) reduction ≤ budget ↔
    plan + output + pair + 2 * selectors + 4 * phase ≤ budget ∧
    plan + output + 2 * pair + 3 * matrix + 4 * mask ≤ budget ∧
    plan + output + pair + reduction ≤ budget := by
  simp only [sourceCpuRun, sourceCpuDiagonal, sourceCpuUnitary]
  omega

#print axioms cpu_lifetimes

-- The reserved application table is already in prior. Every operator keeps
-- one handle pair and two planes, even for repeated applications.
theorem cpu_channel_prefix (prior plane desc count targets : Nat) :
    sourceChannel prior plane desc count targets =
      prior + (plane + plane + desc) * count + targets := by
  simp [sourceChannel, Nat.mul_two]

theorem cpu_trajectory_lifetimes (state weights staged resident results gate budget : Nat) :
    sourceTrajectory state weights staged resident results gate ≤ budget ↔
    4 * state + weights + staged ≤ budget ∧
    4 * state + weights + resident + results + gate ≤ budget := by
  unfold sourceTrajectory
  omega

#print axioms cpu_channel_prefix
#print axioms cpu_trajectory_lifetimes

-- Assume the ordered reduction roles emitted by the planner, each at most
-- once. A missing role contributes zero. Next requires Current. Other group
-- sums, construction, gate and CPU phases, and state sizing have succeeded.
structure Demand where
  raw : Nat
  returned : Nat
  device : Nat
  output : Nat
  gates : Nat
  contribution : Nat
  current : Nat
  next : Nat
  cpu : Nat
  construction : Nat
  persistent : Nat

inductive Overflow where
  | current | next | reduction | host | transfer | execution
  deriving DecidableEq

theorem reduction_contract (x y z state output other : Nat) :
    (sourceCurrent x y).1 = x + y ∧ sourceNext y z = y + z ∧
    sourceGroups x y z = (max (x + y) (y + z), max (max x y) (max y z)) ∧
    sourceReduction state output (sourceGroups x y z) =
      state + output + max (x + y) (y + z) ∧
    sourceLargest other (sourceGroups x y z) = max other (max (max x y) (max y z)) := by
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

def estimate (word : Nat) (d : Demand) : Except Overflow Nat :=
  let groups := sourceGroups d.contribution d.current d.next
  let reduction := sourceReduction d.device d.output groups
  let host := (readbackMembers d.raw d.returned).sum
  let transfer := d.device + d.output + host
  let run := d.persistent + sourcePeak d.gates reduction transfer d.cpu
  if (sourceCurrent d.contribution d.current).1 > word then .error .current
  else if sourceNext d.current d.next > word then .error .next
  else if reduction > word then .error .reduction
  else if host > word then .error .host
  else if transfer > word then .error .transfer
  else if run > word then .error .execution
  else .ok (max d.construction run)

-- Characterize the least sufficient total independently for each live pair.
theorem fits (word budget : Nat) (d : Demand) (bound : budget ≤ word) :
    (∃ peak, estimate word d = .ok peak ∧ peak ≤ budget) ↔
      d.construction ≤ budget ∧ d.persistent + d.gates ≤ budget ∧
      d.persistent + d.device + d.output + d.contribution + d.current ≤ budget ∧
      d.persistent + d.device + d.output + d.current + d.next ≤ budget ∧
      d.persistent + d.cpu ≤ budget ∧
      d.persistent + d.device + d.output + d.raw + d.returned ≤ budget := by
  simp only [estimate, readback_uses_current_sizes, List.sum_cons, List.sum_nil,
    Nat.add_zero, sourcePeak, sourceReduction, sourceGroups, sourceCurrent, sourceNext]
  repeat' split
  all_goals simp <;> omega

theorem first_overflow (word : Nat) (d : Demand) :
    let first := d.contribution + d.current
    let second := d.current + d.next
    let phase := d.device + d.output + max first second
    let host := d.raw + d.returned
    let transfer := d.device + d.output + host
    (estimate word d = .error .current ↔ word < first) ∧
    (estimate word d = .error .next ↔ first ≤ word ∧ word < second) ∧
    (estimate word d = .error .reduction ↔ max first second ≤ word ∧ word < phase) ∧
    (estimate word d = .error .host ↔ phase ≤ word ∧ word < host) ∧
    (estimate word d = .error .transfer ↔ phase ≤ word ∧ host ≤ word ∧ word < transfer) ∧
    (estimate word d = .error .execution ↔ phase ≤ word ∧ transfer ≤ word ∧
      word < d.persistent + max (max d.gates phase) (max d.cpu transfer)) := by
  simp only [estimate, readback_uses_current_sizes, List.sum_cons, List.sum_nil,
    Nat.add_zero, sourcePeak, sourceReduction, sourceGroups, sourceCurrent, sourceNext]
  repeat' split
  all_goals simp <;> omega

-- Synthetic byte counts distinguish both maxima, the inclusive total budget,
-- and the earlier checked sum when more than one operation would overflow.
private def sample : Demand where
  raw := 4
  returned := 4
  device := 24
  output := 4
  gates := 40
  contribution := 64
  current := 16
  next := 4
  cpu := 0
  construction := 60
  persistent := 8

example : sourceGroups 64 16 4 = (80, 64) ∧ sourceGroups 4 16 64 = (80, 64) ∧
    estimate 255 sample = .ok 116 ∧
    estimate 255 { sample with gates := 120 } = .ok 128 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

example : (∃ peak, estimate 255 sample = .ok peak ∧ peak ≤ 116) ∧
    ¬ (∃ peak, estimate 255 sample = .ok peak ∧ peak ≤ 115) := by
  rw [fits 255 116 sample (by decide), fits 255 115 sample (by decide)]
  decide

example : estimate 79 { sample with next := 70 } = .error .current ∧
    estimate 79 { sample with contribution := 4, next := 64 } = .error .next ∧
    estimate 100 { sample with raw := 100 } = .error .reduction := by
  exact ⟨rfl, rfl, rfl⟩

#print axioms reduction_contract

-- A stage observes this invocation, including the input and the feature's
-- request. The callback owns the concrete result and the complete error type.
def dispatch (steps : List S) (visit : Plan → Payload → S → Except E Unit)
    (finish : Plan → Payload → Except E A) (plan : Plan) (payload : Payload) : Except E A :=
  match copies (visit plan payload) steps with
  | .error e => .error e
  | .ok _ => finish plan payload

theorem first_refusal [DecidableEq Key] (pre : Stage → Except E Unit)
    (old done : Slot Key Plan) (key : Key) (build : Unit → Except E Plan)
    (plan : Plan) (payload : Payload) (front tail : List S) (bad : S)
    (visit : Plan → Payload → S → Except E Unit) (finish : Plan → Payload → Except E A)
    (e : E) (valid : admission sourceAdmission pre = .ok ())
    (ready : cached old key build = (done, .ok plan))
    (prior : ∀ s ∈ front, visit plan payload s = .ok ())
    (failed : visit plan payload bad = .error e) :
    invoke pre old key build payload (dispatch (front ++ bad :: tail) visit finish) =
      (done, .error e) := by
  apply failure_after_use_keeps_completed_plan _ _ _ _ _ _ _ _ _ valid ready
  simp [dispatch, copies_fail_first (visit plan payload) front tail (fun _ => ()) bad e failed prior]

theorem warm_result [DecidableEq Key] (pre : Stage → Except E Unit) (key : Key)
    (plan : Plan) (build : Unit → Except E Plan) (payload : Payload) (steps : List S)
    (visit : Plan → Payload → S → Except E Unit) (finish : Plan → Payload → Except E A)
    (valid : admission sourceAdmission pre = .ok ())
    (prior : ∀ s ∈ steps, visit plan payload s = .ok ()) :
    invoke pre (some (key, plan)) key build payload (dispatch steps visit finish) =
      (some (key, plan), finish plan payload) := by
  rw [warm_uses_this_payload _ _ _ _ _ _ valid]
  simp [dispatch, copies_preserve_order (visit plan payload) (fun _ => ()) steps prior]

theorem vulkan_requests (plane : Nat) :
    sourceBuffers plane = [plane, plane, plane, plane, 4] := by rfl

-- The device allocations, three raw vectors plus scalar, and the returned
-- probability vector coexist in the conservative transfer budget.
theorem retained_transfer (plane : Nat) :
    [plane, plane] ++ sourceRetained plane = sourceBuffers plane ∧
    2 * plane + (sourceRetained plane).sum + sourceRaw plane + plane = 8 * plane + 8 := by
  simp [sourceRetained, sourceBuffers, sourceRaw] <;> omega

#print axioms retained_transfer
#print axioms fits
#print axioms first_overflow
#print axioms first_refusal
#print axioms warm_result
#print axioms vulkan_requests

-- Each entry identifies an occurrence, even if its byte count is repeated.
-- Record local owner release, without assuming immediate device reclamation.
def acquire (bytes : S → Nat) (alloc : S → Nat → Except E H)
    (work : List H → Except E A) : List S → List H → Except E A × List H
  | [], live => (work live.reverse, live)
  | s :: rest, live =>
    match alloc s (bytes s) with
    | .error e => (.error e, live)
    | .ok h => acquire bytes alloc work rest (h :: live)

theorem acquired_prefix (bytes : S → Nat) (alloc : S → Nat → Except E H)
    (work : List H → Except E A) (handles : S → H) (front rest : List S)
    (ready : ∀ s ∈ front, alloc s (bytes s) = .ok (handles s)) (live : List H) :
    acquire bytes alloc work (front ++ rest) live =
      acquire bytes alloc work rest ((front.map handles).reverse ++ live) := by
  induction front generalizing live with
  | nil => simp
  | cons s tail ih =>
    simp [acquire, ready s (List.mem_cons_self ..),
      ih (fun x hx => ready x (List.mem_cons_of_mem _ hx))]

theorem allocation_failure (bytes : S → Nat) (alloc : S → Nat → Except E H)
    (work : List H → Except E A) (handles : S → H) (front rest : List S)
    (bad : S) (failure : Nat → E)
    (ready : ∀ s ∈ front, alloc s (bytes s) = .ok (handles s))
    (failed : alloc bad (bytes bad) = .error (failure (bytes bad))) :
    acquire bytes alloc work (front ++ bad :: rest) [] =
      (.error (failure (bytes bad)), (front.map handles).reverse) := by
  rw [acquired_prefix bytes alloc work handles front _ ready]
  simp [acquire, failed]

theorem release_after_work (bytes : S → Nat) (alloc : S → Nat → Except E H)
    (work : List H → Except E A) (handles : S → H) (sites : List S)
    (ready : ∀ s ∈ sites, alloc s (bytes s) = .ok (handles s)) :
    acquire bytes alloc work sites [] =
      (work (sites.map handles), (sites.map handles).reverse) := by
  simpa [acquire] using acquired_prefix bytes alloc work handles sites [] ready []

#print axioms allocation_failure
#print axioms release_after_work

open PreparedHandoffSource

-- Immediate and retained GPU work must fence exactly the returned banks.
-- Treat a failed buffer claim or a caught panic as observable even when no
-- host copy follows. Nothing below assumes that a driver reports every fault.
def fenced (route : Route) (b : Buffers) (barrier : Device → Target → Sync)
    (finish : Unit → Except CoreFailure A) : Except CoreFailure A :=
  match immediateTarget route b with
  | none => finish ()
  | some target => (sourceCore (barrier (selected route) target)).bind finish

theorem same_target (route : Route) (b : Buffers) :
    immediateTarget route b = sourceTarget (selected route) b ∧
    immediateTarget route b = match route with
      | .cpu32 | .cpu64 => none
      | .metal32 | .cuda32 => some (b.client, b.real, b.imag) := by
  cases route <;> exact ⟨rfl, rfl⟩

theorem same_failure_before_read (route : Route) (b : Buffers)
    (barrier : Device → Target → Sync) (finish : Unit → Except CoreFailure A)
    (handle generation host : Nat) :
    fenced route b barrier finish =
      (sourceDispose handle generation host (selected route) b barrier).2.bind finish := by
  unfold fenced
  rw [(same_target route b).1]
  cases route <;> rfl

#print axioms same_target
#print axioms same_failure_before_read

open GpuShotPublication

-- These are ordered checkpoints, not counts of kernel launches.
theorem checkpoint_order :
    cpuPath = ["invariant", "materialize", "dispatch", "return"] ∧
    metalPath = ["context", "address", "pages", "materialize", "real", "imag",
      "dispatch", "sync", "readRe", "readIm", "return"] ∧
    cudaPath = ["validate", "context", "pages", "upload", "scratch", "dispatch",
      "sync", "readRe", "readIm", "decode"] ∧
    vulkanPath = ["address", "pages", "materialize", "real", "imag", "probabilities",
      "contributions", "scalar", "dispatch", "releasePlan", "sync", "read", "return"] := by
  decide

-- An arbitrary successful prefix and the first observed failure determine
-- both the visited portion and the public error, even if a later stage fails.
theorem public_refusal (effect : Effects) (path front tail : List String) (bad : String)
    (fault : Fault) (ordered : path = front ++ bad :: tail)
    (prior : ∀ s ∈ front, effect s = .ok ()) (failed : effect bad = .error fault) :
    let seen := visit effect path
    seen.1 = front ++ [bad] ∧ seen.2.mapError publicError = .error
      (match fault with
       | .backend => ⟨"backend_execution_failed", "runtime", none, none⟩
       | .allocation n => ⟨"resource_allocation_failed", "resource", some n, none⟩
       | .quota n cap => ⟨"resource_limit_exceeded", "resource", some n, some cap⟩) := by
  rw [ordered, first_error effect front tail bad fault prior failed]
  cases fault <;> exact ⟨rfl, rfl⟩

#print axioms checkpoint_order
#print axioms public_refusal

-- Compose the per-call plan and the raw state publication. The gate proof
-- supplies the successful, equally long planes, never a precomputed output.
def publish [DecidableEq Key] (pre : Stage → Except E Unit) (old : Slot Key Plan)
    (key : Key) (build : Unit → Except E Plan) (payload : Payload)
    (steps : List S) (check : Plan → Payload → S → Except E Unit)
    (run : Plan → Payload → Except E (List A × List A))
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) :=
  RawPublication.sourcePublish (.ok payload)
    (fun current => (invoke pre old key build current (dispatch steps check run)).2)
    reserve width translate

theorem plan_to_public [DecidableEq Key] (pre : Stage → Except E Unit) (old done : Slot Key Plan)
    (key : Key) (build : Unit → Except E Plan) (payload : Payload) (plan : Plan)
    (steps : List S) (check : Plan → Payload → S → Except E Unit)
    (run : Plan → Payload → Except E (List A × List A))
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (valid : admission sourceAdmission pre = .ok ())
    (ready : cached old key build = (done, .ok plan))
    (passed : ∀ s ∈ steps, check plan payload s = .ok ()) :
    publish pre old key build payload steps check run reserve width translate =
      match run plan payload with
      | .error e => .error (translate e)
      | .ok (re, im) =>
        match reserve (re.length * width) with
        | .error e => .error (translate e)
        | .ok () => .ok (re.zipWith Prod.mk im) := by
  simp [publish, RawPublication.sourcePublish, invoke, valid, ready, dispatch,
    copies_preserve_order (check plan payload) (fun _ => ()) steps passed, HostStateNumbers.sourceAmp]

theorem resource_before_public [DecidableEq Key] (pre : Stage → Except Fault Unit)
    (old done : Slot Key Plan) (key : Key) (build : Unit → Except Fault Plan)
    (payload : Payload) (plan : Plan) (front tail : List S) (bad : S)
    (check : Plan → Payload → S → Except Fault Unit)
    (run : Plan → Payload → Except Fault (List A × List A))
    (reserve : Nat → Except Fault Unit) (width n cap : Nat)
    (valid : admission sourceAdmission pre = .ok ())
    (ready : cached old key build = (done, .ok plan))
    (prior : ∀ s ∈ front, check plan payload s = .ok ())
    (failed : check plan payload bad = .error (.quota n cap)) :
    publish pre old key build payload (front ++ bad :: tail) check run reserve width publicError =
      .error ⟨"resource_limit_exceeded", "resource", some n, some cap⟩ := by
  have first := first_refusal pre old done key build plan payload front tail bad check run
    (.quota n cap) valid ready prior failed
  simp only [publish, RawPublication.sourcePublish, first, (preserves_public_error n cap).2.2]

#print axioms plan_to_public
#print axioms resource_before_public

-- Logical indices supplied by the caller are u64. This result concerns
-- operand width, not the separate question of padded launch geometry.
theorem address_width (len : Nat) (indices : List Nat)
    (valid : ∀ i ∈ indices, i < 2^64) :
    (metalWide len indices = false ↔ len < 2^32 ∧ ∀ i ∈ indices, i < 2^32) ∧
    (cudaWide len indices = false ↔ len < 2^32 ∧ ∀ i ∈ indices, i < 2^32) := by
  simp only [metalWide, cudaWide, Bool.or_eq_false_iff, decide_eq_false_iff_not,
    List.any_eq_false, decide_eq_true_eq, ne_eq, Classical.not_not]
  constructor <;> constructor
  · rintro ⟨small, lanes⟩
    refine ⟨by omega, fun i hi => ?_⟩
    have := lanes i hi
    have := valid i hi
    omega
  · rintro ⟨small, lanes⟩
    refine ⟨by omega, fun i hi => ?_⟩
    have := lanes i hi
    omega
  · rintro ⟨small, lanes⟩
    exact ⟨by omega, fun i hi => by have := lanes i hi; omega⟩
  · rintro ⟨small, lanes⟩
    exact ⟨by omega, fun i hi => by have := lanes i hi; omega⟩

theorem preceding_page (requested cap later : Nat) :
    visit (fun s => if s = "pages" then .error (.quota requested cap)
      else if s = "materialize" then .error (.allocation later) else .ok ()) vulkanPath =
      (["address", "pages"], .error (.quota requested cap)) := by rfl

#print axioms address_width
#print axioms preceding_page
end DeviceResources
