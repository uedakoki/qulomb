import PlanTables

namespace DistributionIssued.Typed
open DistributionCuda.Entry DistributionMetalShots DistributionShots DistributionFault
open GpuCall MixedSeed GpuShotPublication MeasurementHistory GpuMixedReplay
open MetalEntry (Source)
open GpuShotTrajectory (Backend)
noncomputable section

abbrev Check := Except Native Unit

def visitAll (test : α → Check) : List α → Check
  | [] => .ok ()
  | h :: t => test h >>= fun _ => visitAll test t

theorem stop (test : α → Check) (pre post : List α) (bad : α) (e : Native)
    (pass : ∀ y ∈ pre, test y = .ok ()) (fail : test bad = .error e) :
    visitAll test (pre ++ bad :: post) = .error e := by
  induction pre with
  | nil => rw [List.nil_append,visitAll,fail]; rfl
  | cons h t ih =>
    rw [List.cons_append,visitAll,pass h (by simp)]
    exact ih (fun y hy => pass y (List.mem_cons_of_mem h hy))

variable (z : Model) (b : Backend) (r : Request) (io : DistributionFault.Launch)

def step : Event → Check
  | .localReply reply => reply.mapError nativeFault
  | .issue j i g =>
    (ShotGate.typedGate z.a (io.device j i) b g (layout r b j)).mapError native

theorem projected (event : Event) :
    step z b r io event = .ok () ↔ legacy z b r io event = .ok () := by
  cases event with
  | localReply reply => cases reply <;> simp [step,legacy,Except.mapError]
  | issue j i g =>
    simp only [step,legacy,gate,← ShotGate.project_gate]
    cases ShotGate.typedGate z.a (io.device j i) b g (layout r b j) <;>
      simp [runtime,Except.mapError,Except.isOk,Except.toBool]

theorem same_run (xs : List Event) :
    visitAll (step z b r io) xs = .ok () ↔
      DistributionFault.run (xs.map (legacy z b r io)) = .ok () := by
  induction xs with
  | nil => exact iff_of_true rfl rfl
  | cons h t ih =>
    have eq := projected z b r io h
    rw [visitAll,List.map_cons,DistributionFault.run]
    cases a : step z b r io h <;> cases c : legacy z b r io h <;>
      simp_all only [bind,Except.bind,reduceCtorEq,iff_false,iff_true,not_true_eq_false]

-- The prefix includes earlier logical shots and scratch creation on Metal.
-- On CUDA the caller traverses shots outside this event list.
theorem acquisition (j i : Nat) (g : Source) (cmd : MetalAction.Req)
    (pre post : List MetalAction.Req) (before after : List ShotGate.Claim)
    (bad : ShotGate.Claim) (e : MetalEntry.Fault) (front tail : List Event)
    (passed : ∀ y ∈ front, legacy z b r io y = .ok ())
    (order : ShotGate.requests (ShotGate.gateView z.a b g) = pre ++ cmd :: post)
    (prior : ∀ c ∈ pre, ShotGate.physical (io.device j i) b g (layout r b j) c)
    (steps : ShotGate.resources b (ShotGate.attempt b g (layout r b j) cmd) =
      before ++ bad :: after)
    (ready : ∀ c ∈ before, ShotGate.claimAt (io.device j i) b (layout r b j)
      (ShotGate.attempt b g (layout r b j) cmd) c c.bytes = .ok c.site)
    (failed : ShotGate.claimAt (io.device j i) b (layout r b j)
      (ShotGate.attempt b g (layout r b j) cmd) bad bad.bytes = .error e) :
    (visitAll (step z b r io) (front ++ .issue j i g :: tail)).mapError expose =
      .error (expose (native e)) ∧
    ((expose (native e)).2.2.requested,(expose (native e)).2.2.limit) = fields e ∧
    (ShotGate.acquireAt (io.device j i) b (layout r b j)
      (ShotGate.attempt b g (layout r b j) cmd)).2 = (before.map ShotGate.Claim.site).reverse := by
  obtain ⟨fault,live⟩ := ShotGate.acquisition_failure z.a (io.device j i) b g
    (layout r b j) cmd pre post before after bad e order prior steps ready failed
  have failedStep : step z b r io (.issue j i g) = .error (native e) := by
    rw [step,fault]; rfl
  rw [stop _ front tail _ _ (fun y hy => (projected z b r io y).mpr (passed y hy)) failedStep]
  exact ⟨rfl,resources e,live⟩

-- A mask-lane denial reports both planes and both masks, not just the
-- local allocation. CUDA reuses physical row zero at every logical shot.
theorem mask (j i x y : Nat) (qs : List Nat) (nd live) (m : MetalEntry.Payload)
    (borrowed : m.double = false) (fits : ShotGate.cudaBytes (x::y::qs).length < 2^64)
    (denied : let g := Source.unitary (x::y::qs) nd live m
              let cmd : MetalAction.Req := .unitary (.unitary (x::y::qs) (m.stored z.a))
              (io.device j i).prepare .cuda (layout r .cuda j)
                (ShotGate.attempt .cuda g (layout r .cuda j) cmd) .lanes (8*(x::y::qs).length) = false) :
    (step z .cuda r io (.issue j i (.unitary (x::y::qs) nd live m))).mapError expose =
      .error (expose (.ResourceAllocationFailed (ShotGate.cudaBytes (x::y::qs).length))) := by
  rw [step,ShotGate.cuda_mask_failure z.a (io.device j i) (layout r .cuda j)
    x y qs nd live m borrowed fits denied]; rfl

variable (q : Input Source) (p : Ports Source)

def gates (s a cap : Nat) : Check :=
  visitAll (step z b r io) (events b r s a cap io 0 false q.gates)

theorem gates_ok (s a cap : Nat) :
    gates z b r io q s a cap = .ok () ↔
      DistributionFault.run (commands z b r s a cap io 0 false q.gates) = .ok () :=
  same_run ..

-- The shot number comes from the same contiguous reached prefix as observations.
-- Initialization precedes all gate work; a failed shot preempts the next one.
def frame (ops : List Op) (localIO : Request → Nat → Cuda) (s : Nat) :=
  checks (read z q localIO r ops s) r.words p.entrySize (earlierKeys r ops s)
    ((DistributionCuda.through r ops (s+1)).toOption.map (·.classical))

def cudaStep (ops : List Op) (localIO : Request → Nat → Cuda) (s : Nat) : Check := do
  let one := localIO r s
  (runtime one.init).mapError nativeFault
  gates z .cuda r one.issue q s 0 0
  let shot := frame z r q p ops localIO s
  (visit (checkStatus shot.1 shot.2) (ActualGpuShotPublication.cudaStages.drop 2)).2.mapError nativeFault

private theorem cuda_head (shot : GpuShotPublication.Shot) :
    (observedShot shot).2 =
      (shot.1 "initialize" >>= fun _ => shot.1 "gates" >>= fun _ =>
        (visit (checkStatus shot.1 shot.2) (ActualGpuShotPublication.cudaStages.drop 2)).2) := by
  change (visit (checkStatus shot.1 shot.2) ("initialize" :: "gates" :: _)).2 = _
  rw [visit]
  have h (s : String) (ne : s ≠ "status") : checkStatus shot.1 shot.2 s = shot.1 s := by
    simp [checkStatus,ne]
  rw [h _ (by decide)]
  cases shot.1 "initialize" with
  | error => rfl
  | ok =>
    simp only [bind,Except.bind]
    rw [visit,h _ (by decide)]
    cases shot.1 "gates" <;> rfl

private theorem bind_ok {E : Type} (u v : Except E Unit) :
    (u >>= fun _ => v) = .ok () ↔ u = .ok () ∧ v = .ok () := by
  cases u <;> simp [bind,Except.bind]

private theorem map_ok (u : Reply) : u.mapError nativeFault = .ok () ↔ u = .ok () := by
  cases u <;> simp [Except.mapError]

theorem cuda_rows (ops : List Op) (localIO : Request → Nat → Cuda) (ss : List Nat) :
    visitAll (cudaStep z r q p ops localIO) ss = .ok () ↔
    cudaShots (ss.map (frame z r q p ops localIO)) = .ok () := by
  induction ss with
  | nil => exact iff_of_true rfl rfl
  | cons s ss ih =>
    rw [visitAll,List.map_cons,cudaShots,cuda_head]
    simp only [cudaStep,bind_ok,ih,map_ok,gates_ok]
    rfl

def cudaCheck (localIO : Request → Nat → Cuda) (code : List Cmd) : Check := do
  let seed ← (SeedOrigin.cuda_shot_seed q.seed p.clock p.pid p.nonce).1.mapError
    (fun _ => Native.BackendExecutionFailed)
  let req := {request q p with seed := seed}
  let ops := code.map (lower p.arity p.launch .cuda)
  visitAll (cudaStep z req q p ops localIO)
    ((List.range q.shots).takeWhile fun s => (DistributionCuda.through req ops s).isOk)

theorem cuda_projection (localIO : Request → Nat → Cuda) (code : List Cmd) (seed : SeedOrigin.U64)
    (clock : (SeedOrigin.cuda_shot_seed q.seed p.clock p.pid p.nonce).1 = .ok seed) :
    cudaCheck z q p localIO code = .ok () ↔
    cudaShots (observations q p (read z q localIO) code) = .ok () := by
  simp only [cudaCheck,observations,clock,Except.mapError,bind,Except.bind]
  exact cuda_rows ..

def metalCheck (a cap : Nat) (m : Metal) : Check := do
  let req := resolved z q p a
  gates z .metal req (m.issue req) q 0 a cap
  let check := phaseCheck z q p a cap m
  checkedRead check (transferBytes req m)

theorem metal_projection (a cap : Nat) (m : Metal) :
    let req := resolved z q p a
    let check := phaseCheck z q p a cap m
    metalCheck z q p a cap m = .ok () ↔
      check "gates" = .ok () ∧ checkedRead check (transferBytes req m) = .ok () := by
  intro req check
  simp only [metalCheck,bind_ok,gates_ok]
  rfl

-- Every refusal is located in the computed sequence. In particular this
-- applies twice on CUDA: reached logical shots, then events in that shot.
theorem first_failure (test : α → Check) (xs : List α) (e : Native)
    (failed : visitAll test xs = .error e) :
    ∃ pre y post, xs = pre ++ y :: post ∧ (∀ t ∈ pre, test t = .ok ()) ∧ test y = .error e := by
  induction xs with
  | nil => contradiction
  | cons y ys ih =>
    rw [visitAll] at failed
    cases h : test y with
    | error f =>
      rw [h] at failed
      exact ⟨[],y,ys,rfl,by simp,by rw [h]; exact failed⟩
    | ok =>
      rw [h] at failed
      obtain ⟨pre,t,post,eq,pass,bad⟩ := ih failed
      exact ⟨y::pre,t,post,by rw [eq]; rfl,List.forall_mem_cons.mpr ⟨h,pass⟩,bad⟩

abbrev Answer := Except (Option Surface) Result

-- Keep the original value witness. A clock refusal runs no gate.
def deliver (check : Check) : Result → Answer
  | .error _ => .error (some (expose .BackendExecutionFailed))
  | .ok value => check.mapError (some ∘ expose) >>= fun _ => .ok (.ok value)

def Published (check : Check) (out : Answer) (reply : Result) : Prop :=
  match reply with
  | .error _ => out = .error (some (expose .BackendExecutionFailed))
  | .ok _ => match check with
    | .error e => out = .error (some (expose e))
    | .ok _ => out = .ok reply

theorem delivered (check : Check) (reply : Result) :
    Published check (deliver check reply) reply := by
  cases reply <;> cases check <;> rfl

variable (x : Rig) (boot : Boot) (t : Tables.ABI) (old : HostSnapshot.Slot Bool Unit)
  (baseIO : Local Source) (a cap : Nat) (m : Metal)

def metalResult : Answer := do
  let _ ← (Tables.preflight t q boot x p).mapError reject
  let cfg := ports (model x q) (config x q p boot .metal)
  let localIO := metalStart x q p boot old (Tables.install t boot baseIO) a cap m
  let reply ← metalBoundary x q p boot localIO
  match prepare q cfg localIO with
  | .ok (.issue align _) =>
    deliver (metalCheck (model x q) q (config x q p boot .metal) align cap (metalIO x m)) reply
  | _ => .ok reply

theorem metal_public :
    let arg := config x q p boot .metal
    let cfg := ports (model x q) arg
    let localIO := metalStart x q p boot old (Tables.install t boot baseIO) a cap m
    let out := metalResult q p x boot t old baseIO a cap m
    match Tables.preflight t q boot x p with
    | .error e => out = .error (reject e)
    | .ok _ => match prepare q cfg localIO with
      | .error e => out = .error (reject e)
      | .ok .empty => out = .ok (.ok (some (.ok [])))
      | .ok (.unmeasured n) => out = .ok (.ok (some (.ok [(0,n)])))
      | .ok (.issue align code) =>
        align = a ∧ code.map erase = q.gates ∧
        (∃ reply, Report (model x q) q arg (host q cfg localIO align code) (row q cfg align)
          code reply ∧ Published (metalCheck (model x q) q arg align cap (metalIO x m)) out reply) ∧
        Joined x q .metal (resolved (model x q) q arg align) 0 align cap
          (m.issue (resolved (model x q) q arg align)) := by
  intro arg cfg localIO out
  unfold out metalResult
  cases pre : Tables.preflight t q boot x p with
  | error => rfl
  | ok =>
    have call := DistributionIssued.metal x q p boot old (Tables.install t boot baseIO) a cap m
    dsimp only at call ⊢
    cases ready : prepare q cfg localIO with
    | error e =>
      rw [ready] at call
      simp only [Except.mapError,bind,Except.bind,call]
    | ok route =>
      rw [ready] at call
      cases route with
      | empty | unmeasured => simp only [Except.mapError,bind,Except.bind,call]
      | issue align code =>
        obtain ⟨same,order,⟨reply,done,report⟩,joined,_⟩ := call
        refine ⟨same,order,⟨reply,report,?_⟩,joined⟩
        simp only [Except.mapError,bind,Except.bind,done]
        exact delivered ..

variable (cu : Request → Nat → Cuda)

def cudaResult : Answer := do
  let cfg := ports (model x q) (config x q p boot .cuda)
  let localIO := cudaIO x cu
  let reply ← (execute q cfg (read (model x q) q localIO)).mapError (fun e => (nativeReject e).map expose)
  match preflight q cfg with
  | .ok (.measured code) => deliver (cudaCheck (model x q) q cfg localIO code) reply
  | _ => .ok reply

theorem cuda_public :
    let arg := config x q p boot .cuda
    let cfg := ports (model x q) arg
    let localIO := cudaIO x cu
    let input := read (model x q) q localIO
    let out := cudaResult q p x boot cu
    match preflight q cfg with
    | .error e => out = .error ((nativeReject e).map expose)
    | .ok .empty => out = .ok (.ok (some (.ok [])))
    | .ok (.unmeasured n) => out = .ok (.ok (some (.ok [(0,n)])))
    | .ok (.measured code) =>
      code.map erase = q.gates ∧
      (∃ reply, Report (model x q) q arg (.cuda (observations q cfg input code))
        (request q cfg) code reply ∧ Published (cudaCheck (model x q) q cfg localIO code) out reply) ∧
      ∀ seed, (SeedOrigin.cuda_shot_seed q.seed p.clock p.pid p.nonce).1 = .ok seed →
        let req := {request q cfg with seed := seed}
        ∀ s < q.shots, Joined x q .cuda req s 0 0 (cu req s).issue := by
  intro arg cfg localIO input out
  unfold out cudaResult
  dsimp only
  cases ready : preflight q cfg with
  | error =>
    change preflight q (ports (model x q) (config x q p boot .cuda)) = _ at ready
    simp only [execute,ready,Except.map,Except.mapError,bind,Except.bind]
  | ok route =>
    change preflight q (ports (model x q) (config x q p boot .cuda)) = _ at ready
    cases route with
    | empty | unmeasured => simp only [execute,ready,Except.map,Except.mapError,bind,Except.bind]
    | measured code =>
      have call := DistributionIssued.cuda x q p boot cu (ordinal_bound q cfg code ready)
      dsimp only at call
      rw [ready] at call
      obtain ⟨order,_,⟨reply,done,report⟩,joined⟩ := call
      refine ⟨order,⟨reply,report,?_⟩,joined⟩
      simp only [done,Except.mapError,bind,Except.bind]
      exact delivered ..

-- The old host view is used for values only. Once the typed check passes,
-- its three-class error cannot escape as an apparently successful reply.
theorem cuda_clear (localIO : Request → Nat → Cuda) (code : List Cmd)
    (ok : cudaCheck z q p localIO code = .ok ()) :
    (Host.cuda (observations q p (read z q localIO) code)).check = .ok [] := by
  cases clock : (SeedOrigin.cuda_shot_seed q.seed p.clock p.pid p.nonce).1 with
  | error =>
    simp only [cudaCheck,clock,Except.mapError,bind,Except.bind] at ok
    contradiction
  | ok seed =>
    have pass := (cuda_projection z q p localIO code seed clock).mp ok
    rw [Host.check,cudaPublish,pass]; rfl

theorem metal_clear (a cap : Nat) (m : Metal) (positive : q.shots ≠ 0)
    (ok : metalCheck z q p a cap m = .ok ()) :
    let req := resolved z q p a
    (Host.metal (effects z q p a cap m req) ((List.range q.shots).map fun _ =>
      ((data (m.metadata req))[0]?.getD 0).toNat)).check = .ok [] := by
  intro req
  have readOK := ((metal_projection z q p a cap m).mp ok).2
  rw [transfer_order] at readOK
  split at readOK
  · contradiction
  have passed := (map_ok _).mp readOK
  rw [Host.check,metalPublish,DistributionFault.status _ _ positive]
  exact congrArg (publish []) passed

theorem no_shadow (h : Host) (req : Request) (code : List Cmd) (reply : Result)
    (report : Report z q p h req code reply) (clear : h.check = .ok []) (e : ErrorView) :
    reply ≠ .ok (some (.error e)) := by
  unfold Report at report
  dsimp only at report
  split at report
  · rw [report]; simp
  intro bad
  have failed := (report.2.1 e).mp bad
  rw [clear] at failed
  contradiction

#print axioms no_shadow
#print axioms cuda_clear
#print axioms metal_clear
#print axioms first_failure
#print axioms metal_public
#print axioms cuda_public
#print axioms cuda_projection
#print axioms metal_projection
#print axioms projected
#print axioms same_run
#print axioms acquisition
#print axioms mask
end
end DistributionIssued.Typed
