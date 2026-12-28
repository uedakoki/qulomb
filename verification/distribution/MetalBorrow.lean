import MetalStorage
import OwnerJoin

namespace DistributionMetalBorrow
open MetalEntry MetalNumeric MetalInterval MetalOrigin GateRoundoff
open PreparedHandoff PreparedHandoffSource PublicPairs DistributionOwner PreparedOwnership

def Storage.view (s : Storage) (time len : Nat) : DistributionOwner.Memory :=
  fun g client id => (List.range len).map (s.cell time g client id)

def prepare (s : Storage) (len host : Nat) (counts : PreparedAccounting.Counters)
    (pair : Handle × Handle) : Pending :=
  ⟨host,counts,⟨len,s.client,s.id pair.1,s.id pair.2⟩⟩

-- One step is a fallible Rust operation, not a device instruction. A reduce
-- includes its entire in-place tree on a fresh contribution allocation.
inductive Phase where
  | setup | reduce (index : Nat) | copy (index : Nat) | bins | readback

inductive Reduction where
  | terms (count : Nat)
  | marginal

def phases : Reduction → List Phase
  | .terms n => [.setup] ++ (List.range n).flatMap (fun i => [.reduce i,.copy i]) ++ [.readback]
  | .marginal => [.setup,.bins,.readback]

abbrev Attempt := Phase → Except Failure Unit

def runGuard (attempt : Attempt) : List Phase → List Phase × Except Failure Unit
  | [] => ([],.ok ())
  | op::rest => match attempt op with
    | .error e => ([op],.error e)
    | .ok () => let next := runGuard attempt rest
                (op::next.1,next.2)

def First (attempt : Attempt) (ops : List Phase) (seen : List Phase)
    (answer : Except Failure Unit) : Prop :=
  match answer with
  | .ok _ => seen = ops ∧ ∀ op ∈ seen, attempt op = .ok ()
  | .error e => ∃ prior failed tail, ops = prior ++ failed::tail ∧
      seen = prior ++ [failed] ∧ (∀ op ∈ prior, attempt op = .ok ()) ∧ attempt failed = .error e

theorem first (attempt : Attempt) (ops : List Phase) :
    First attempt ops (runGuard attempt ops).1 (runGuard attempt ops).2 := by
  induction ops with
  | nil => simp [First,runGuard]
  | cons op ops ih =>
    cases h : attempt op with
    | error e =>
      simp only [runGuard,h,First]
      exact ⟨[],op,ops,rfl,rfl,by simp,h⟩
    | ok u =>
      cases u
      generalize hr : runGuard attempt ops = r at ih
      obtain ⟨seen,answer⟩ := r
      cases answer <;> simp only [runGuard,h,hr,First] at ih ⊢
      · obtain ⟨prior,bad,tail,rfl,rfl,passed,failed⟩ := ih
        exact ⟨op::prior,bad,tail,rfl,rfl,by simp [h]; exact passed,failed⟩
      · obtain ⟨rfl,passed⟩ := ih
        exact ⟨rfl,by simp [h]; exact passed⟩

-- Scratch and output are new allocations, never either retained plane.
inductive Allocation where
  | retained (h : Handle) | scratch | output

def writes : Phase → List Allocation
  | .setup => [.output,.scratch]
  | .reduce _ => [.scratch]
  | .copy _ | .bins => [.output]
  | .readback => []

-- The external frame rule applies to a single attempted operation, even
-- when it fails. It says nothing about cells addressed by its writes.
def Local (s : Storage) (g start len : Nat) (seen : List Phase) : Prop :=
  ∀ j (hj : j < seen.length) h, Allocation.retained h ∉ writes seen[j] →
    ∀ i < len, s.execution g (start+j+1) h i = s.execution g (start+j) h i

theorem untouched (s : Storage) (g start len : Nat) (seen : List Phase)
    (pair : Handle × Handle) (step : Local s g start len seen) :
    Quiet s g start seen.length len pair := by
  intro j hj im
  apply step j hj
  cases seen[j] <;> simp [writes]

-- No host vector, independently supplied pending buffer or readback.
theorem registered (s : Storage) (rt : Runtime) (a : Arithmetic) (c : Circuit)
    (f : Format) (live : Live Frame Handle) (ok : raw rt a c = .ok live)
    (rate : Rate f) (inputs : domain f.radius a c)
    (k : Bridge) (key host t : Nat) (request : Reduction)
    (attempt : Banks → Attempt) (counts : PreparedAccounting.Counters)
    (before : Registry) (release : Barrier) (runtime : Nat)
    (copy : Uploaded (build a c) (input c) (s.execution k.generation 0))
    (dev : LocalDevice rt f (s.execution k.generation) (build a c) a (initial c)
      (schedule (build a c))) :
    let pair := active live.owners
    let len := (build a c).len
    let stop := (schedule (build a c)).length
    let x := prepare s len host counts pair
    let b := x.buffers
    let current := install .metal k key before (.ok x)
    let addr := (s.client,s.id pair.1,s.id pair.2,len)
    let trace := runGuard (attempt addr) (phases request)
    let hit := acquire current.1.slot key false none
    let use := fun banks => (runGuard (attempt banks) (phases request)).2
    let actual := ((hit.1.handle.bind current.2).bind (general .metal)).map use
    let read := s.view (stop+trace.1.length) b.extent
    let p := readAt .metal current.2 read t
    DistributionRun.Written a rt c f (s.execution k.generation) pair ∧
    (k.sync .metal (b.client,b.real,b.imag) = .ok →
      k.box (issue k.generation .metal host (store .metal b) counts) = .ok t →
      k.wrap t = .ok () →
      current.1.slot.handle = some t ∧
      (current.2 t).bind (general .metal) = some (s.client,s.id pair.1,s.id pair.2,len) ∧
      disposeAt current.2 release runtime t =
        some (required .metal32 t k.generation host b counts release runtime) ∧
      p.re.length = 2^c.n ∧ p.im.length = 2^c.n ∧
      hit = (current.1.slot,[]) ∧ actual = some trace.2 ∧
      First (attempt addr) (phases request) trace.1 trace.2 ∧
      (∀ count, request = .terms count →
        let freed := required .metal32 t k.generation host b counts release runtime
        actual.map (fun result => finishBorrowed result freed.reply hit.1) =
          some (match trace.2 with
            | .ok u => (current.1.slot,[],.ok u)
            | .error e => ({},[.close t],.error e)) ∧
        ∀ e, trace.2 = .error e →
          observe (.borrowed e) current.1.slot current.2 release runtime =
            some (contract (.borrowed e) freed)) ∧
      (Local s k.generation stop len trace.1 →
        let final := snapshot (s.execution k.generation stop) pair
        (∀ j ≤ trace.1.length, ∀ i < len,
          snapshot (s.execution k.generation (stop+j)) pair i = final i) ∧
        (∀ i < len, p.amplitude i = final i) ∧
        Observables.masses p c.n =
          (List.range len).map fun i => (i,ScalarAngle.normSquared (final i))) ∧
      ∀ limit (rows : Terms), request = .terms rows.length → trace.2 = .ok () →
        (∀ w ∈ (ObservableRoutes.converted rows).route.requestedWords,
        PreparedGpuAction.admitted w) → ∀ bad cleanup wrap,
        Estimates .metal k.generation key current x t c.n limit read rows bad cleanup wrap) := by
  intro pair len stop x b current addr trace hit use actual read p
  refine ⟨DistributionRun.buffers a rt c f live ok rate inputs _ copy dev,?_⟩
  intro sync boxed wrapped
  have owner := ((retained .metal k key before x release runtime sync).2.2 t boxed).2 wrapped
  have data := (borrowed .metal k key before x t read sync boxed wrapped).2.2.2.2
  change p = DistributionOwner.planes (read k.generation) (b.client,b.real,b.imag,b.extent) at data
  have size : b.extent = 2^c.n := rfl
  obtain ⟨sameSlot,sent,finish,_⟩ :=
    cached_borrow .metal k key before x release runtime t use sync boxed wrapped
  refine ⟨?_,owner.2.2.2.2.1,owner.2.2.2.2.2,?_,?_,sameSlot,sent,first _ _,?_,?_,?_⟩
  · rw [show current.1 = _ from owner.1]
  · rw [data]; simp [DistributionOwner.planes,read,Storage.view,size]
  · rw [data]; simp [DistributionOwner.planes,read,Storage.view,size]
  · intro count _ freed
    constructor
    · have result := finish freed.reply
      rw [show use (x.buffers.client,x.buffers.real,x.buffers.imag,x.buffers.extent) = trace.2 from rfl] at result
      cases h : trace.2 <;> rw [h] at result <;> exact result
    intro e _
    rw [show current.1 = _ from owner.1]
    exact public_release _ key t k.generation host .metal32 b counts current.2 release runtime owner.2.1
  · intro step final
    have quiet := untouched s k.generation stop len trace.1 pair step
    have same : ∀ i < len, p.amplitude i = final i := by
      intro i hi
      unfold final
      rw [data,← stable s k.generation stop trace.1.length len pair quiet i hi]
      simp [RetainedCpuPauli.Planes.amplitude,DistributionOwner.planes,read,Storage.view,hi,b,x,
        prepare,snapshot,Storage.execution]
    refine ⟨?_,same,List.map_congr_left ?_⟩
    · intro j hj
      exact stable s k.generation stop j len pair (fun r hr => quiet r (lt_of_lt_of_le hr hj))
    intro i hi
    rw [same i (List.mem_range.mp hi)]
  · intro limit rows _ _ legal bad cleanup wrap
    exact estimate .metal k key before x t c.n limit read rows sync boxed wrapped legal
      (by simp [read,Storage.view,size]) (by simp [read,Storage.view,size]) bad cleanup wrap

#print axioms registered
end DistributionMetalBorrow
