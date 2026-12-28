import PublicCalls

namespace DistributionHistory
open DistributionOwners DistributionImage DistributionImage.Entry CpuWrites CpuGateBoundary
open DistributionQuri.Dispatch PreparedHandoffSource PreparedHandoff ObservableRoutes
open RetainedCpuPauli (Planes nativeReply)
noncomputable section

-- Attempt numbers name immutable rows in the execution trace. They are
-- independent of Python identity, the handle returned by boxing and generation.
structure Cpu where
  math : Math
  host : Nat → NativeCall.Host
  checks : NativeCall.MatrixChecks
  objects : Nat → List Payload × Option CpuContinuation.Rows
  ctx : Context Failure
  rn : Rat → Rat
  ports : Nat → AcceptedBranches.Ports Failure
  cast : DistributionArray.Cast
  builder : Nat → Builder Failure
  fusion : Bool
  mismatch : Failure
  preflight : Nat → Reply
  handoff : Nat → Reply

variable (k : Cpu) (calls : Nat → Estimate)

def route := match k.ctx.precision with
  | .f32 => Route.cpu32
  | .f64 => Route.cpu64

def compile (i : Nat) : Except (Stop Failure) Call :=
  let o := snapshotAt k.objects (calls i).key
  let h := k.host o.identity
  match o.vector with
  | some xs => Entry.issue k.math h k.checks o.gates k.ctx k.rn (k.ports i) k.cast xs
      (k.builder i) k.fusion
  | none => do
    let b ← (convert 64 k.math h k.checks o.gates).mapError Stop.conversion
    lowerCall k.ctx (k.builder i) k.fusion b ([],[])

def driver (vector : Bool) (c : Call) :=
  let basis : Option (Fin (2^c.body.n)) :=
    if vector then none else some ⟨0,by simp⟩
  let v := values k.ctx c.body.n c.planes basis
  Closure.run k.ctx k.ctx.precision k.mismatch (banks (input v)) c.gates c.ops

-- None is absence of an extracted return, never a successful registration.
def prepare (i : Nat) : Except (Stop Failure ⊕ Option Failure) Planes := do
  let c ← (compile k calls i).mapError Sum.inl
  let some result := readBack (n := c.body.n) (driver k (k.objects (calls i).key).2.isSome c) | throw (.inr none)
  (result.map (DistributionImage.retained (precision k.ctx))).mapError (Sum.inr ∘ some)

def pending (i : Nat) (p : Planes) : PublicPairs.Pending :=
  ⟨i,⟨0,0⟩,⟨p.re.length,i,0,1⟩⟩

-- Propagate the actual runtime exception where it is already available.
-- Conversion and admission errors retain their typed witness in miss.
def exception (i : Nat) : Stop Failure ⊕ Option Failure → Failure
  | .inl (.copy e) | .inl (.lowering e) | .inl (.initial (.original e))
  | .inr (some e) => e
  | _ => .primary i none

def request (i : Nat) : Request :=
  let x := calls i
  let op := ObservableRoutes.converted x.terms
  {x.request with key := x.key
                  raw := fun _ => ((prepare k calls i).mapError (exception i)).map
                    fun p => .ok (pending i p)
                  weights := op.weights
                  reduce := fun payload =>
                    match payload.backing with
                    | some (.cpu,b) => match prepare k calls b.client with
                      | .ok p => nativeReply (k.preflight i) (k.handoff i) op.route p
                      | .error _ => .rejected x.request.bad
                    | _ => .rejected x.request.bad}

theorem origin (i g : Nat) (s : Saved)
    (made : create (route k) (request k calls i) g = .ok s) :
    s.key = (calls i).key ∧ s.generation = g ∧ ∃ p,
      prepare k calls i = .ok p ∧ s.state = pending i p := by
  obtain ⟨key,gen,raw⟩ := gained _ _ _ _ made
  refine ⟨key,gen,?_⟩
  simp only [request] at raw
  cases hp : prepare k calls i <;> rw [hp] at raw
  · contradiction
  exact ⟨_,rfl,(Except.ok.inj (Except.ok.inj raw)).symm⟩

theorem read (i j : Nat) (s : Saved) (p : Planes)
    (prepared : prepare k calls i = .ok p) (addr : s.state.buffers.client = i) :
    (request k calls j).reduce (s.payload (route k)) =
      nativeReply (k.preflight j) (k.handoff j) (converted (calls j).terms).route p := by
  cases h : k.ctx.precision <;>
    simp [request,Saved.payload,route,h,selected,PreparedHandoff.issue,stored,addr,prepared]

-- Empty sums release first and convert only the circuit, without creating
-- a simulator. The estimate path is used only for nonempty operators.
def command (i : Nat) : Command :=
  let x := calls i
  let q := request k calls i
  if x.terms.isEmpty then
    let raw := (k.objects x.key).1
    let conversion := (convert 64 k.math (k.host x.key) k.checks raw).map (·.n)
    .zero q.pre q.barrier q.runtime (conversion.mapError (fun _ => .primary i none)) (fun _ => q.result)
  else .estimate q

private theorem provenance (all xs : List Nat) (g : Nat) (old : Option Saved)
    (valid : ∀ z, old = some z → Origin (route k) (all.map (request k calls)) z)
    (included : ∀ j ∈ xs, j ∈ all) :
    ∀ z, (series (contractFor (route k)) g (.live old) (xs.map (command k calls))).1 =
      .live (some z) → Origin (route k) (all.map (request k calls)) z := by
  induction xs generalizing g old with
  | nil => exact fun z kept => valid z (Life.live.inj kept)
  | cons i xs ih =>
    have tail := fun j hj => included j (List.mem_cons_of_mem i hj)
    rw [List.map_cons,series]
    unfold command
    dsimp only
    split
    · simp only [contractFor]
      split
      · exact ih _ _ valid tail
      · exact ih _ _ (by simp) tail
    · apply ih _ _ _ tail
      exact DistributionOwners.history (route k) _ g old valid [request k calls i]
        (by simp only [List.mem_singleton]; rintro _ rfl; exact List.mem_map_of_mem (included i (by simp)))

theorem history (prior : List Nat) (i : Nat) (s : Saved)
    (kept : (series (perform (route k)) 0 (.live none) (prior.map (command k calls))).1 =
      .live (some s)) (hit : s.key = (calls i).key) :
    ∃ j ∈ prior, (calls j).key = (calls i).key ∧ ∃ p, prepare k calls j = .ok p ∧
      s.state.buffers.client = j ∧ (request k calls i).reduce (s.payload (route k)) =
        nativeReply (k.preflight i) (k.handoff i) (converted (calls i).terms).route p := by
  rw [lifetime] at kept
  obtain ⟨q,mem,y,made,eq⟩ := provenance k calls prior prior 0 none
    (by simp) (fun _ h => h) s kept
  obtain ⟨j,hj,rfl⟩ := List.mem_map.mp mem
  obtain ⟨key,_,p,hp,state⟩ := origin k calls j _ y made
  have addr : s.state.buffers.client = j := by rw [eq]; simp [charge,state,pending]
  exact ⟨j,hj,key.symm.trans (by rw [← hit,eq]; rfl),p,hp,addr,read k calls j i s p hp addr⟩

#print axioms history

theorem public_position (prior rest : List Nat) (i : Nat) :
    let r := route k
    let cmds := command k calls
    let before := prior.map cmds
    let all := before ++ cmds i :: rest.map cmds
    let cache := (series (contractFor r) 0 (.live none) before).1
    let out := series (perform r) 0 (.live none) all
    out = series (contractFor r) 0 (.live none) all ∧
      out.2[prior.length]? = some (contractFor r (cmds i) prior.length cache).2 := by
  intro r cmds before all cache out
  unfold out
  rw [lifetime]
  refine ⟨rfl,?_⟩
  simpa only [before,List.length_map,Nat.zero_add] using
    position (contractFor r) before (rest.map cmds) (cmds i) 0 (.live none)

#print axioms public_position

-- The miss projection records the typed preparation failure before the
-- ownership layer projects Python exceptions to their identities.
def miss (i g : Nat) : Except ((Stop Failure ⊕ Option Failure) ⊕ Failure) Saved := do
  let _ ← (prepare k calls i).mapError Sum.inl
  (acquireNew (route k) (request k calls i) g (calls i).key).mapError Sum.inr

theorem replacement (i g : Nat) (old : Saved) (different : old.key ≠ (calls i).key) :
    let q := request k calls i
    let r := route k
    choose r q g (some old) = (release r q old).reply.bind (fun _ => create r q g) ∧
    (match prepare k calls i with
    | .error e => miss k calls i g = .error (.inl e) ∧ create r q g = .error (exception i e)
    | .ok _ => miss k calls i g = (create r q g).mapError Sum.inr) ∧
    ∀ e, q.pre = .ok () → choose r q g (some old) = .error e →
      step r q g (some old) = (none,.error e) := by
  intro q r
  refine ⟨?_,?_,?_⟩
  · rw [selection,selectedFor,ite_eq_right (show old.key ≠ q.key from different)]
    cases (release r q old).reply <;> rfl
  · unfold miss
    rw [show (calls i).key = q.key from rfl,DistributionOwners.registered]
    cases hp : prepare k calls i with
    | error e =>
      refine ⟨rfl,?_⟩
      simp [q,create,request,hp,Except.mapError,Except.map,Bind.bind,Except.bind]
    | ok => rfl
  · intro e valid refused
    rw [DistributionOwners.step,valid,refused]

-- A request after a distinct successful installation always gets its own
-- generation, even if the allocator returns an earlier handle number.
theorem fresh (i g : Nat) (old s : Saved) (different : old.key ≠ (calls i).key)
    (selected : choose (route k) (request k calls i) g (some old) = .ok s) :
    s.generation = g ∧ s.key = (calls i).key ∧ ∃ p, prepare k calls i = .ok p ∧
      s.state = pending i p ∧ (request k calls i).reduce (s.payload (route k)) =
        nativeReply (k.preflight i) (k.handoff i) (converted (calls i).terms).route p := by
  rw [(replacement k calls i g old different).1] at selected
  cases rel : (release (route k) (request k calls i) old).reply <;> rw [rel] at selected <;> try contradiction
  obtain ⟨key,gen,p,hp,state⟩ := origin k calls i g s selected
  exact ⟨gen,key,p,hp,state,read k calls i i s p hp (by rw [state]; rfl)⟩

#print axioms replacement
#print axioms fresh

theorem retry (i j g : Nat) (old : Option Saved) (e : Failure)
    (valid : (calls i).request.pre = .ok ())
    (failed : choose (route k) (request k calls i) g old = .error e) :
    let r := route k
    let out := DistributionOwners.step r (request k calls i) g old
    out = (none,.error e) ∧
      choose r (request k calls j) (g+1) out.1 = create r (request k calls j) (g+1) := by
  intro r out
  have cleared : out = (none,.error e) := by
    unfold out r
    rw [DistributionOwners.step,show (request k calls i).pre = .ok () from valid,failed]
  rw [cleared]
  exact ⟨rfl,DistributionOwners.registered ..⟩

#print axioms retry

-- The public vector issue theorem supplies the driver postcondition for
-- this very snapshot. No host publication or readback is requested here.
set_option linter.defProp false in
def vector_driver (i : Nat) (xs : CpuContinuation.Rows)
    (vector : (k.objects (calls i).key).2 = some xs) (c : Call)
    (ok : compile k calls i = .ok c) :=
  let key := (calls i).key
  let issued := public_call k.math (k.host key) k.checks (k.objects key).1 k.ctx k.rn
    (k.ports i) k.cast xs (k.builder i) k.fusion c
    (by simpa only [compile,snapshotAt,vector,key] using ok) k.mismatch (fun _ => .ok ()) id
  let v := values k.ctx c.body.n c.planes none
  let executed := match c.ops with
    | none => execute (fun x g => outcome (Operand.effect k.ctx false x g)) c.gates.val v
    | some ops => outcome (GateOrder.visit (Operand.planned k.ctx) (input v) ops.val)
  Aeneas.Std.WP.spec_mono issued.2.2.2.2.2.2 (fun _ same =>
    show prepare k calls i =
      (executed.map (DistributionImage.retained (precision k.ctx))).mapError (Sum.inr ∘ some) from by
      simp only [prepare,ok,vector,Option.isSome_some,Except.mapError,Bind.bind,Except.bind]
      have eq : readBack (n := c.body.n) (driver k true c) = some executed := by
        have result := same.2.1
        unfold executed driver
        cases h : c.ops <;> rw [h] at result <;> exact result
      rw [eq])

#print axioms vector_driver
end
end DistributionHistory
