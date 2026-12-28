import ShotOutcomeWidth
import CudaPlanes
import MeasurementJoin

namespace DistributionCuda
open CudaSchedule GpuCall MixedSeed MeasurementHistory GpuMeasurementReplay
open DistributionMeasurement SeedOrigin ShotHistogram GpuMixedReplay GpuShotTrajectory

-- Use the exact commands of actualRow, including the descriptor ordinal.
abbrev DeviceRow := Shot Plane Register
abbrev Issued := Command Unit Plane Register

def route (op : Operation) : Dispatch (Operation ⊕ Unit) :=
  match op with
  | .collapse => shotDispatch (.inr ())
  | .unitary k => shotDispatch (.inl (if k = 1 then .inPlace op else .outOfPlace op))
  | .inPlace => shotDispatch (.inl (.inPlace op))

def dispatch (cmd : Issued) := route cmd.1

def tag : Op → Dispatch (Operation ⊕ Unit)
  | .gate k _ => route (k.elim .inPlace .unitary)
  | .measure _ => route .collapse

def owner (x : DeviceRow) : Owner := (x.reOwner,x.imOwner)

theorem moved (x : DeviceRow) (cmd : Issued) (p : LocalRow) :
    owner (commit x (nativeRoute .cuda cmd.1) p) = next (owner x) (dispatch cmd) := by
  rcases cmd with ⟨op,act⟩
  cases op with
  | unitary k =>
    cases k with
    | zero => rfl
    | succ k => cases k <;> rfl
  | _ => rfl

theorem issued (cmds : List Issued) (x y : DeviceRow)
    (ok : cmds.foldlM (stage .cuda) x = .ok y) :
    owner y = (cmds.map dispatch).foldl next (owner x) := by
  induction cmds generalizing x with
  | nil => cases ok; rfl
  | cons cmd rest ih =>
    cases h : cmd.2 x.read with
    | error e => simp only [List.foldlM_cons,stage,h] at ok; cases ok
    | ok value =>
      simp only [List.foldlM_cons,stage,h,bind,Except.bind,pure,Except.pure] at ok
      rw [ih _ ok,moved]; rfl

-- Reset the active pair only; the scratch planes may contain an earlier shot.
def reset (r : Request) (s : Nat) (old : DeviceRow) : DeviceRow :=
  commit old (nativeRoute .cuda .inPlace)
    (start r (layout r .cuda s)).read

def program (r : Request) (s : Nat) (ops : List Op) :=
  let events := schedule r .cuda s 0 ops
  commands .cuda (position (layout r .cuda s)) () (prepared .cuda events) 0 events

-- Neither shot-dependent cuts nor descriptor offsets change the bank schedule.
theorem shape (r : Request) (s : Nat) (ops : List Op) :
    (program r s ops).map dispatch = ops.map tag := by
  suffices ∀ i j entries,
      (commands .cuda (position (layout r .cuda s)) () entries j
        (schedule r .cuda s i ops)).map dispatch = ops.map tag from this 0 0 _
  induction ops with
  | nil => intros; rfl
  | cons op ops ih =>
    intro i j entries
    cases op <;> simp only [schedule,commands,List.map_cons,ih] <;> rfl

-- The same active slot supplies both stored f32 words. No rational rounding model.
def words (n : Nat) (x : DeviceRow) : Components n (BitVec 32) :=
  fun i => (x.real x.reOwner i,x.imag x.imOwner i)

def Delivered (r : Request) (s : Nat) (ops : List Op) (p : LocalRow) (old : DeviceRow) : Prop :=
    let cmds := program r s ops
    let ds := ops.map tag
    let x := reset r s old
    (∀ i : Fin (2^r.n), words r.n x i = (if i.val = 0 then 0x3f800000 else 0,0)) ∧
    ∃ y, cmds.foldlM (stage .cuda) x = .ok y ∧ owner y = shotOwner ds (s+1) ∧
      y.read = p ∧ ∀ i : Fin (2^r.n), words r.n y i = (p.1.1 i,p.1.2 i)

theorem replay (r : Request) (s : Nat) (ops : List Op) (p : LocalRow)
    (ok : actualRow r .cuda ops s = .ok p) (old : DeviceRow)
    (prior : owner old = shotOwner (ops.map tag) s) : Delivered r s ops p old := by
  unfold Delivered
  intro cmds ds x
  have init : x.read = (start r (layout r .cuda s)).read := by
    simp [x,reset,commit,nativeRoute,Shot.read,select,write]
  constructor
  · intro i
    change (x.read.1.1 i,x.read.1.2 i) = _
    rw [init]; simp [start,layout,Shot.read]
  have live : owner x = shotOwner ds s := prior
  have paired : x.reOwner = x.imOwner := by
    change (owner x).1 = (owner x).2
    rw [live]; exact shot_aligned ds s
  have same := delivered_after_each_successful_prefix .cuda x cmds paired
  rw [init,← delivered_after_each_successful_prefix .cuda (start r (layout r .cuda s)) cmds rfl] at same
  change Except.map Shot.read (cmds.foldlM (stage .cuda) (start r (layout r .cuda s))) = .ok p at ok
  rw [ok] at same
  cases h : cmds.foldlM (stage .cuda) x with
  | error => rw [h] at same; cases same
  | ok y =>
    rw [h] at same
    have eq : y.read = p := Except.ok.inj same
    have banks := issued cmds x y h
    rw [show cmds.map dispatch = ds from shape r s ops,live] at banks
    refine ⟨y,rfl,banks,eq,?_⟩
    intro i
    change (y.read.1.1 i,y.read.1.2 i) = _
    rw [eq]

def through (r : Request) (ops : List Op) : Nat → Except Unit DeviceRow
  | 0 => .ok (start r (layout r .cuda 0))
  | j+1 => do
    let old ← through r ops j
    (program r j ops).foldlM (stage .cuda) (reset r j old)

-- The seed, local row, classical register and histogram all come from one submission.
def Publication (arity : G → Option Nat) (launch : Launch G) (h : Host)
    (r : Request) (code : List (Instruction G))
    (input : Option U64) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64) : Prop :=
    let ops := code.map (lower arity launch .cuda)
    let out := submitted h r ops input clock pid nonce
    match (cuda_shot_seed input clock pid nonce).1 with
    | .error e => out = .error e
    | .ok seed =>
      let req := {r with seed := seed}
      (∀ e, out = .ok (some (.error e)) ↔ h.check = .error e) ∧
      ∀ result, out = .ok (some (.ok result)) →
        ∃ hs : Nat → List Hit,
          (∀ s < r.shots, ∃ final,
            Live launch req .cuda s 0 (start req (layout req .cuda s)).read.1 code final (hs s) ∧
            Cuts arity launch req .cuda s 0 (start req (layout req .cuda s)).read.1 code (hs s) ∧
            ∃ old, through req ops s = .ok old ∧ owner old = shotOwner (ops.map tag) s ∧
              Delivered req s ops (final,store (List.replicate r.words 0) (hs s)) old) ∧
          (result.map Prod.snd).sum = r.shots ∧
          ∀ k, lookup k result =
            (((List.range r.shots).map fun s => key r.words (hs s)).filter (· = k)).length

theorem retained (req : Request) (ops : List Op)
    (rows : ∀ j < req.shots, ∃ x, actualRow req .cuda ops j = .ok x)
    (j : Nat) (bound : j ≤ req.shots) :
    ∃ old, through req ops j = .ok old ∧ owner old = shotOwner (ops.map tag) j := by
    induction j with
    | zero => exact ⟨_,rfl,rfl⟩
    | succ j ih =>
      obtain ⟨old,before,prior⟩ := ih (Nat.le_of_succ_le bound)
      obtain ⟨_,row⟩ := rows j bound
      obtain ⟨_,y,run,banks,_⟩ := replay _ _ _ _ row old prior
      refine ⟨y,?_,banks⟩
      rw [through,before]
      exact run

theorem published_cuda (arity : G → Option Nat) (launch : Launch G) (h : Host)
    (cuda : h.backend = .cuda) (r : Request) (code : List (Instruction G))
    (input : Option U64) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64)
    (shots : ShotOutcomeWidth.sourceCudaShotIndexFits r.shots)
    (indices : (code.map (lower arity launch .cuda)).countP measured ≤ 2^32) :
    Publication arity launch h r code input clock pid nonce := by
  have law := submitted_keys arity launch h r code input clock pid nonce ((ShotOutcomeWidth.cuda_rng_limit _).mp shots) (by rw [cuda]; exact indices)
  unfold KeyReport at law
  rw [cuda] at law
  unfold Publication
  dsimp only at law ⊢
  split at law
  · rename_i e resolved
    rw [resolved]; exact law
  rename_i seed resolved
  rw [resolved]
  refine ⟨law.2.1,?_⟩
  intro result ok
  obtain ⟨hs,rows,total,counts⟩ := law.2.2 result ok
  refine ⟨hs,?_,total,counts⟩
  let req := {r with seed := seed}
  let ops := code.map (lower arity launch .cuda)
  have prefixOK := retained req ops (by
    intro j hj
    obtain ⟨_,_,_,_,_,_,row⟩ := (rows j hj).1
    exact ⟨_,row⟩)
  intro s inside
  obtain ⟨old,before,prior⟩ := prefixOK s (Nat.le_of_lt inside)
  obtain ⟨final,_,_,_,live,cuts,row⟩ := (rows s inside).1
  exact ⟨final,live,cuts,old,before,prior,replay _ _ _ _ row old prior⟩

open GpuShotPublication ActualGpuShotPublication

theorem failed_at {A : Type} (check : A → Except Fault Unit) (xs : List A)
    (run : List A → Except Fault Unit) (empty : run [] = .ok ())
    (step : ∀ a rest, run (a::rest) = (check a >>= fun _ => run rest))
    (fault : Fault) (failed : run xs = .error fault) :
    ∃ before a after, xs = before ++ a::after ∧
      (∀ x ∈ before, check x = .ok ()) ∧ check a = .error fault := by
  induction xs with
  | nil => rw [empty] at failed; contradiction
  | cons a xs ih =>
    rw [step] at failed
    cases h : check a with
    | error e =>
      rw [h] at failed
      cases failed
      exact ⟨[],a,xs,rfl,by simp,h⟩
    | ok u =>
      cases u
      rw [h] at failed
      obtain ⟨prior,x,tail,eq,good,bad⟩ := ih failed
      exact ⟨a::prior,x,tail,by rw [eq]; rfl,List.forall_mem_cons.mpr ⟨h,good⟩,bad⟩

def FirstFault (checks : List GpuShotPublication.Shot)
    (input : Option U64) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64)
    (err : ErrorView) : Prop :=
    ∃ seed prior shot later before phase after fault,
      (cuda_shot_seed input clock pid nonce).1 = .ok seed ∧
      checks = prior ++ shot::later ∧ (∀ x ∈ prior, (observedShot x).2 = .ok ()) ∧
      cudaStages = before ++ phase::after ∧
      (∀ x ∈ before, checkStatus shot.1 shot.2 x = .ok ()) ∧
      checkStatus shot.1 shot.2 phase = .error fault ∧ err = publicError fault

-- Recover both prefixes rather than asking for a preselected failing phase.
theorem rejected (arity : G → Option Nat) (launch : Launch G)
    (checks : List GpuShotPublication.Shot) (r : Request) (code : List (Instruction G))
    (input : Option U64) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64)
    (err : ErrorView)
    (failed : submitted (.cuda checks) r (code.map (lower arity launch .cuda))
      input clock pid nonce = .ok (some (.error err))) :
    FirstFault checks input clock pid nonce err := by
  unfold FirstFault
  simp only [submitted,Host.backend] at failed
  cases seed : (cuda_shot_seed input clock pid nonce).1 with
  | error => rw [seed] at failed; cases failed
  | ok value =>
    rw [seed] at failed
    have bad := (refused arity launch (.cuda checks) {r with seed := value} code err).mp
      (Except.ok.inj failed)
    change publish [] (cudaShots checks) = .error err at bad
    cases h : cudaShots checks with
    | ok => rw [h] at bad; cases bad
    | error fault =>
      rw [h] at bad
      cases bad
      obtain ⟨prior,shot,later,eq,good,stop⟩ := failed_at (fun x => (observedShot x).2)
        checks cudaShots rfl (fun _ _ => rfl) fault h
      let check := checkStatus shot.1 shot.2
      obtain ⟨before,phase,after,order,passed,first⟩ := failed_at check cudaStages
        (fun xs => (visit check xs).2) rfl
        (by intro a rest; rw [visit]; cases check a <;> rfl) fault stop
      exact ⟨value,prior,shot,later,before,phase,after,fault,rfl,eq,good,order,passed,first,rfl⟩

#print axioms rejected
#print axioms published_cuda
#print axioms replay
end DistributionCuda
