namespace OwnedCall
open CpuContinuation CpuReturnReentry CpuMixedSchedule CircuitOrderSpec
open PublicReentry (Path execute_once deliver)
variable {n : Nat}

-- Pull back the final coordinate through each mathematical permutation.
def ideal (v : Memory n) (g : Gate n) : Memory n :=
  fun i => v ((dest g).symm i)

def action (g : Gate n) (s : Memory n) (out : Except E (Memory n)) :=
  out = .ok (ideal s g)

theorem path (gs : List (Gate n)) (v : Memory n) :
    Path (action (E := E)) gs v (.ok (gs.foldl ideal v)) := by
  induction gs generalizing v with
  | nil => exact .done
  | cons g gs ih => exact .next (y := ideal v g) rfl (ih _)

-- The two native loops use different ownership predicates. Their coordinate
-- laws prove this local obligation for every input, including signed zeros.
theorem localStep (p : Precision) (g : Gate n) (v : Memory n) (out : Except E (Memory n))
    (h : action g v out) : Except.ok (step p v g) = out := by
  rw [show out = .ok (ideal v g) from h]
  congr 1
  funext i
  have atDest := forward p [g] v ((dest g).symm i)
  simpa [ideal] using atDest

def native : Precision → CpuRaw.Precision
  | .f32 => .f32
  | .f64 => .f64

def selected : CpuRaw.Precision → Precision
  | .f32 => .f32
  | .f64 => .f64

def block (fusion : Bool) (invalid : E) (q : CpuRaw.Precision) (v : Memory n) (b : PlanModel.Block (Gate n)) :
    Except E (Memory n) :=
  let applyOne := fun payload => match (payload : List (Gate n)) with
    | [g] => (.ok (step (selected q) v g) : Except E _)
    | _ => .error invalid
  if fusion then
    -- Other barriers cannot reach the matrix allocator or composer.
    let lowered := NativePlan.cpuBlock (match q with | .f32 => false | .f64 => true)
      (fun _ => ([] : List Unit)) (fun _ => .error invalid)
      (fun _ _ => (.error () : Except Unit (Option Unit))) invalid invalid b
    match lowered, CpuRaw.sourceLeaf q .barrier with
    | .ok [.barrier cmd], .gate => applyOne cmd.payload
    | _, _ => .error invalid
  else applyOne b.payload

theorem singleton (gs : List (Gate n)) (fusion : Bool) :
    ∀ b ∈ CircuitCall.route policy gs (if fusion then .planned else .original),
      ∃ g, b = ⟨.otherBarrier, [g]⟩ := by
  cases fusion with
  | false => simp [CircuitCall.route]
  | true =>
    induction gs with
    | nil => simp [CircuitCall.route, Refinement.collect]
    | cons g gs ih =>
      intro b member
      simp only [ite_true, CircuitCall.route, Refinement.collect] at member
      change b ∈ (⟨.otherBarrier,[g]⟩ : PlanModel.Block _) :: Refinement.collect policy gs at member
      rcases List.mem_cons.mp member with rfl | tail
      · exact ⟨g,rfl⟩
      · exact ih b tail

def run (p : Precision) (fusion : Bool) (checks : CpuRaw.Stage → Except E Unit)
    (invalid : E) (gs : List (Gate n)) (current : Memory n) :=
  CpuRaw.sourceRun (if fusion then .sequential else .direct) checks
    (fun which => match which with
      | .invocation => copy p current
      | .zero => fun _ => (⟨false,0,0⟩,⟨false,0,0⟩))
    (fun _ => native p)
    (fun q payload => executeChecked (block fusion invalid q) (CircuitCall.route policy gs payload)) invalid

theorem run_eq (p : Precision) (fusion : Bool) (checks : CpuRaw.Stage → Except E Unit)
    (invalid : E) (gs : List (Gate n)) (current : Memory n)
    (finite : admissibleWords p (List.ofFn current)) :
    run p fusion checks invalid gs current =
      (CpuRaw.preflight checks [.resource,.width,.input]).map fun _ => gs.foldl ideal current := by
  have same : copy p current = current := by
    funext i
    obtain ⟨a,b⟩ := finite (current i) (List.mem_ofFn.mpr ⟨i,rfl⟩)
    simp [copy, cast_roundtrip p _ a, cast_roundtrip p _ b]
  let leaf := fun (v : Memory n) g => (Except.ok (step p v g) : Except E _)
  have sim := CircuitCall.cpu policy gs fusion (native p) checks (copy p current)
    (fun _ => (⟨false,0,0⟩,⟨false,0,0⟩)) current invalid (block fusion invalid) leaf (fun _ => Eq) same
  have result := sim (by
    intro _ left b right cut a i h
    obtain ⟨g,rfl⟩ := singleton gs fusion b (by rw [cut]; simp)
    change a = i at h
    subst i
    cases fusion <;> cases p <;> exact .returned rfl)
  have walk : executeChecked leaf gs current = .ok (gs.foldl ideal current) :=
    execute_once leaf action (localStep p) (path gs current)
  rw [walk] at result
  change CircuitCall.Outcome Eq (run p fusion checks invalid gs current) _ at result
  generalize run p fusion checks invalid gs current = actual at result ⊢
  cases h : CpuRaw.preflight checks [.resource,.width,.input] <;>
    rw [h] at result <;> simp only [Except.bind] at result <;> cases result
  · rfl
  · rename_i eq
    rw [eq]; rfl

#print axioms run_eq

-- The only writable input to execution is this invocation's two copied planes.
def input (p : Precision) (v : Memory n) : Memory n :=
  let xs := HostSnapshot.sourceOwnedPlanes (match p with | .f32 => false | .f64 => true)
    (planes v)
  fun i => (xs.1[i.val]'(by cases p <;> simp [xs, HostSnapshot.sourceOwnedPlanes, planes]),
            xs.2[i.val]'(by cases p <;> simp [xs, HostSnapshot.sourceOwnedPlanes, planes]))

theorem current_input (p : Precision) (v : Memory n) : input p v = v := by
  funext i
  cases p <;> simp [input, HostSnapshot.sourceOwnedPlanes, planes]

def execute (p : Precision) (fusion : Bool) (checks : CpuRaw.Stage → Except E Unit)
    (invalid : E) (gs : List (Gate n)) (v : Memory n) :=
  (run p fusion checks invalid gs (input p v)).map planes

-- A host plan is scoped to one immutable program. The per-invocation resource
-- summary is fallible even on a hit, and precedes execute_plan's own checks.
def raw (p : Precision) (fusion : Bool) (admit : HostSnapshot.Stage → Except E Unit)
    (key : K) [DecidableEq K] (old : HostSnapshot.Slot K (List (Gate n)))
    (build : Unit → Except E (List (Gate n))) (v : Memory n)
    (summary : List (Gate n) → Memory n → Except E Unit)
    (checks : CpuRaw.Stage → Except E Unit) (invalid : E)
    (reserve : Nat → Except E Unit) (translate : E → F) :=
  DeviceResources.publish admit old key build v [()] (fun gs x _ => summary gs x)
    (execute p fusion checks invalid) reserve (width p) translate

def expected (p : Precision) (gs : List (Gate n)) (v : Memory n)
    (checks : CpuRaw.Stage → Except E Unit) (reserve : Nat → Except E Unit)
    (translate : E → F) : Except F Rows :=
  ((CpuRaw.preflight checks [.resource,.width,.input]).bind fun _ =>
    (reserve (2^n * width p)).map fun _ => List.ofFn (gs.foldl ideal v)).mapError translate

theorem ready_call (p : Precision) (fusion : Bool) (admit : HostSnapshot.Stage → Except E Unit)
    (key : K) [DecidableEq K] (old done : HostSnapshot.Slot K (List (Gate n)))
    (build : Unit → Except E (List (Gate n))) (v : Memory n)
    (summary : List (Gate n) → Memory n → Except E Unit)
    (checks : CpuRaw.Stage → Except E Unit) (invalid : E)
    (reserve : Nat → Except E Unit) (translate : E → F)
    (gs : List (Gate n)) (finite : admissibleWords p (List.ofFn v))
    (valid : HostSnapshot.admission HostSnapshot.sourceAdmission admit = .ok ())
    (ready : HostSnapshot.cached old key build = (done, .ok gs)) :
    raw p fusion admit key old build v summary checks invalid reserve translate =
      ((summary gs v).mapError translate).bind fun _ => expected p gs v checks reserve translate := by
  unfold raw
  cases h : summary gs v with
  | error e =>
    have first := DeviceResources.first_refusal admit old done key build gs v [] [] ()
      (fun ops x _ => summary ops x) (execute p fusion checks invalid) e valid ready
      (by simp) h
    simp only [List.nil_append] at first
    simp only [DeviceResources.publish, RawPublication.sourcePublish, first,
      Except.mapError, Except.bind]
  | ok =>
    rw [DeviceResources.plan_to_public _ _ done _ _ _ gs _ _ _ _ _ _ valid ready (by simp [h])]
    have zip (x : Memory n) : (planes x).1.zipWith Prod.mk (planes x).2 = List.ofFn x := by
      apply List.ext_getElem <;> simp [planes]
    have len (x : Memory n) : (planes x).1.length = 2^n := by simp [planes]
    simp only [execute, current_input, run_eq p fusion checks invalid gs v finite, expected]
    cases CpuRaw.preflight checks [.resource,.width,.input] <;>
      simp only [Except.map, Except.mapError, Except.bind, len, zip]
    cases reserve (2^n * width p) <;> rfl

-- Snapshot projection

-- The native call starts with the converted Qulomb gates.
def evaluate (p : Precision) (c : Check F) (gs : List (Gate n))
    (prepare : List (Gate n) → Except E Unit)
    (call : List (Gate n) → Except F Rows) (translate : E → F) :=
  ((BuilderLifecycle.build prepare snapshotGate gs).mapError translate).bind fun built =>
    deliver true p c (call built)

-- A raw Simulator.run returns a StateVector, without the QURI repair step.
-- Both components are projections of one invoke, including post-build failures.
def publicRun (p : Precision) (admit : HostSnapshot.Stage → Except E Unit)
    (key : K) [DecidableEq K] (old : HostSnapshot.Slot K (List (Gate n)))
    (build : Unit → Except E (List (Gate n))) (v : Memory n)
    (summary : List (Gate n) → Memory n → Except E Unit)
    (checks : CpuRaw.Stage → Except E Unit) (invalid : E)
    (reserve : Nat → Except E Unit) (translate : E → F)
    (box : Rows → Except F Nat) (wrap : Nat → Except F Unit) :=
  let actual := HostSnapshot.invoke admit old key build v
    (DeviceResources.dispatch [()] (fun gs x _ => summary gs x) (execute p true checks invalid))
  let rows := RawPublication.sourcePublish (.ok v) (fun _ => actual.2) reserve (width p) translate
  (actual.1, DeviceReturn.intoState box wrap rows)

-- The public input supplies the actual interleaved words. Only completed
-- splits enter the host cache. A refused request retains the previous slot.
def withInput (rn : Rat → Rat) (ports : AcceptedBranches.Ports F) (bits n : Nat)
    (p : Precision) (reject : AcceptedBranches.Failure F → F) (bad : F)
    (old : S) (rows : Rows) (run : S → Memory n → S × Except F Rows) : S × Except F Rows :=
  match AcceptedBranches.request rn ports bits n p (AcceptedBranches.prec p) rows with
  | .error e => (old, .error (reject e))
  | .ok planes =>
    let xs := DeviceReturn.borrowed p planes
    let words := xs.1.zipWith Prod.mk xs.2
    if h : words.length = 2^n then run old (fun i => words[i.val]'(by rw [h]; exact i.isLt))
    else (old, .error bad)

theorem withInput_eq (rn : Rat → Rat) (ports : AcceptedBranches.Ports F) (bits n : Nat)
    (p : Precision) (reject : AcceptedBranches.Failure F → F) (bad : F)
    (old : S) (v : Memory n) (run : S → Memory n → S × Except F Rows)
    (bound : n < bits) (accepted : AcceptedBranches.validate rn p n (List.ofFn v) = .accepted) :
    withInput rn ports bits n p reject bad old (List.ofFn v) run =
      match AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
      | .error e => (old, .error (reject e))
      | .ok _ => run old v := by
  simp only [withInput, AcceptedBranches.request, bound, accepted, ite_true, List.length_ofFn]
  cases AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
  | error => rfl
  | ok =>
    let xs := DeviceReturn.borrowed p
        ((List.ofFn v).foldl AcceptedBranches.push ([], []))
    have words : xs.1.zipWith Prod.mk xs.2 = List.ofFn v := by
      cases p <;> simp [xs, DeviceReturn.borrowed, AcceptedBranches.split_exact] <;>
        apply List.ext_getElem <;> simp
    unfold xs at words
    simp only [Except.map, words, List.length_ofFn, dite_true, List.getElem_ofFn]

theorem warm (p : Precision) (admit first : HostSnapshot.Stage → Except E Unit)
    (key : K) [DecidableEq K] (lower : List (Gate n) → Except E Unit)
    (build : Unit → Except E (List (Gate n))) (prior v : Memory n)
    (summary : List (Gate n) → Memory n → Except E Unit)
    (checks : CpuRaw.Stage → Except E Unit) (invalid : E)
    (reserve : Nat → Except E Unit) (translate : E → F)
    (box : Rows → Except F Nat) (wrap : Nat → Except F Unit)
    (rn : Rat → Rat) (ports : AcceptedBranches.Ports F) (bits : Nat)
    (reject : AcceptedBranches.Failure F → F) (bad : F)
    (g : Gate n) (tail : List (Gate n)) (finite : admissibleWords p (List.ofFn v))
    (entered : HostSnapshot.admission HostSnapshot.sourceAdmission first = .ok ())
    (built : lower (g :: tail) = .ok ())
    (valid : HostSnapshot.admission HostSnapshot.sourceAdmission admit = .ok ())
    (firstPorts : AcceptedBranches.Ports F)
    (priorAccepted : AcceptedBranches.validate rn p n (List.ofFn prior) = .accepted)
    (priorAllocated : AcceptedBranches.allocate firstPorts (AcceptedBranches.prec p) bits (2^n) = .ok ())
    (bound : n < bits) (accepted : AcceptedBranches.validate rn p n (List.ofFn v) = .accepted) :
    let gs := g :: tail
    let initial := withInput rn firstPorts bits n p reject bad none (List.ofFn prior)
      (fun slot current => publicRun p first key slot (fun _ => (lower gs).map fun _ => gs)
        current summary checks invalid reserve translate box wrap)
    let again := withInput rn ports bits n p reject bad initial.1 (List.ofFn v)
      (fun slot current => publicRun p admit key slot build current summary checks invalid
        reserve translate box wrap)
    initial.1 = some (key,gs) ∧ again.1 = initial.1 ∧
    again.2 = match AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
      | .error e => .error (reject e)
      | .ok _ => DeviceReturn.intoState box wrap (((summary gs v).mapError translate).bind fun _ =>
          expected p gs v checks reserve translate) := by
  intro gs initial again
  have installed : initial.1 = some (key,gs) := by
    unfold initial
    rw [withInput_eq _ _ _ _ _ _ _ _ _ _ bound priorAccepted, priorAllocated]
    simp [publicRun, HostSnapshot.invoke, entered, HostSnapshot.cached, gs, built, Except.map]
  refine ⟨installed, ?_⟩
  unfold again
  rw [installed, withInput_eq _ _ _ _ _ _ _ _ _ _ bound accepted]
  cases AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
  | error => exact ⟨rfl,rfl⟩
  | ok =>
    constructor
    · simp [publicRun, HostSnapshot.invoke, valid, HostSnapshot.same_key_no_build]
    · change DeviceReturn.intoState box wrap (raw p true admit key (some (key,gs)) build v
        summary checks invalid reserve translate) = _
      rw [ready_call _ _ _ _ _ _ _ _ _ _ _ _ _ gs finite valid
        (HostSnapshot.same_key_no_build key gs build)]

def materialize (p : Precision) (n : Nat) (resource widthCheck : Except E Unit)
    (alloc : Bool → Nat → Except E Unit) : CpuRaw.Stage → Except E Unit
  | .resource => resource
  | .width => widthCheck
  | .input => (HostSnapshot.reservePlanes (match p with | .f32 => false | .f64 => true)
      (fun _ => 2^n) alloc).map fun _ => ()

theorem preflight (p : Precision) (n : Nat) (resource widthCheck : Except E Unit)
    (alloc : Bool → Nat → Except E Unit) :
    CpuRaw.preflight (materialize p n resource widthCheck alloc) [.resource,.width,.input] =
      resource.bind fun _ => widthCheck.bind fun _ =>
        (alloc false (2^n)).bind fun _ => alloc true (2^n) := by
  cases resource <;> cases widthCheck <;> cases hr : alloc false (2^n) <;>
    cases hi : alloc true (2^n) <;>
    simp [CpuRaw.preflight, materialize, HostSnapshot.reservePlanes, HostSnapshot.copies,
      HostSnapshot.sourceCopyOrder, hr, hi, Except.bind, Bind.bind, Except.map]

-- The type records the checked length. The next call consumes exactly these
-- words through copy, which widens and then narrows each component.
def resume (n : Nat) (rows : Except F Rows) (badWidth : F)
    (next : Memory n → Except F Rows) :=
  rows.bind fun xs => if h : xs.length = 2^n then
    next (fun i => xs[i.val]'(by rw [h]; exact i.isLt)) else .error badWidth

-- Cold calls have no prior host. Admission and lowering errors take precedence
-- over the current request's resource summary and both host reserves.
theorem cold (p : Precision) (fusion : Bool) (admit : HostSnapshot.Stage → Except E Unit)
    (key : K) [DecidableEq K] (lower : List (Gate n) → Except E Unit) (v : Memory n)
    (summary : List (Gate n) → Memory n → Except E Unit)
    (resource widthCheck : Except E Unit) (alloc : Bool → Nat → Except E Unit) (invalid : E)
    (reserve : Nat → Except E Unit) (translate : E → F) (c : Check F)
    (g : Gate n) (tail : List (Gate n)) (finite : admissibleWords p (List.ofFn v))
    (rn : Rat → Rat) (ports : AcceptedBranches.Ports F) (bits : Nat)
    (reject : AcceptedBranches.Failure F → F) (prior : Rows)
    (previous : checkedReturn p (AcceptedBranches.producer rn bits n p c) prior = .ok (List.ofFn v))
    (prepare : List (Gate n) → Except E Unit) :
    let gs := g :: tail
    let checks := materialize p n resource widthCheck alloc
    let check := AcceptedBranches.producer rn bits n p c
    resume n (checkedReturn p check prior) check.refused (fun current => evaluate p check gs prepare
      (fun built => (withInput rn ports bits n p reject check.refused none (List.ofFn current)
        (fun slot words => (slot, raw p fusion admit key slot (fun _ => (lower built).map fun _ => built)
          words summary checks invalid reserve translate))).2) translate) =
      match prepare gs with
      | .error e => .error (translate e)
      | .ok _ => match AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
        | .error e => .error (reject e)
        | .ok _ => finish p check (match HostSnapshot.admission HostSnapshot.sourceAdmission admit with
          | .error e => .error (translate e)
          | .ok _ => match lower gs with
            | .error e => .error (translate e)
            | .ok _ => ((summary gs v).mapError translate).bind fun _ =>
              (((resource.bind fun _ => widthCheck.bind fun _ =>
                (alloc false (2^n)).bind fun _ => alloc true (2^n)).bind fun _ =>
                (reserve (2^n * width p)).map fun _ => List.ofFn (gs.foldl ideal v)).mapError translate)) := by
  intro gs checks check
  have accepted := AcceptedBranches.accepted _ _ _ _ previous
  simp only [AcceptedBranches.producer, decide_eq_true_eq] at accepted
  unfold check
  simp only [resume, previous, Except.bind, List.length_ofFn, dite_true, List.getElem_ofFn]
  unfold evaluate
  cases hp : prepare gs with
  | error => simp [BuilderLifecycle.build, hp, Except.bind, Except.mapError]
  | ok =>
    rw [BuilderLifecycle.built_keeps_owned_program prepare snapshotGate gs hp (by
      intro x _; cases x <;> rfl)]
    simp only [Except.mapError, Except.bind]
    rw [withInput_eq _ _ _ _ _ _ _ _ _ _ accepted.1 accepted.2]
    cases AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
    | error => rfl
    | ok =>
      cases ha : HostSnapshot.admission HostSnapshot.sourceAdmission admit with
      | error => simp [raw, DeviceResources.publish, RawPublication.sourcePublish, HostSnapshot.invoke,
          ha, deliver, finish, Except.bind]
      | ok =>
        cases lower gs with
        | error => simp [raw, DeviceResources.publish, RawPublication.sourcePublish, HostSnapshot.invoke,
            ha, HostSnapshot.cached, Except.map, deliver, finish, Except.bind]
        | ok =>
          rw [ready_call _ _ _ _ _ (some (key,gs)) _ _ _ _ _ _ _ gs finite ha
            (by simp [HostSnapshot.cached,Except.map])]
          unfold expected checks
          rw [preflight]
          rfl

#print axioms cold
#print axioms ready_call
#print axioms warm
end OwnedCall
