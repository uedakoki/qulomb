import PublicTolerance
import TrajectoryCells
import GpuShotRestore
import Coordinates
import NativeHost
import NativeTrajectoryGeometry
import ShotGate
import ShotSequence
import NativeCall
import MixedCall
import ShotAdmission
import GpuShotPublication

-- Shared declarations

namespace DistributionRows
open GpuShotTrajectory GpuMeasurementReplay MixedSeed
open TrajectoryBatch QuriTrajectoryBridge

def active (l : GpuAdjacentConditional.Layout) (planes : Planes) : V (2^l.n) ℚ :=
  fun i => ShotGate.state l planes i.val

-- The decoder consumes the post-swap pair at the row base, not the reference vector.
theorem gate_preview {E C : Type} (p : Scalar E) (l : GpuAdjacentConditional.Layout)
    (a : MetalEntry.Arithmetic) (op : ShotGate.Ops) (issue : ShotGate.Issue)
    (b : Backend) (g : MetalEntry.Source) (s : Shot Plane C) (q : Planes)
    (paired : s.reOwner = s.imOwner) (sent : ShotGate.launch a op issue b g l s.read.1 = .ok q)
    (norm : Site → Option Nat → V (2^l.n) ℚ → Except E ℚ) (apps : Nat → Application ℚ) (site : Site) :
    let after := commit s (nativeRoute b ((ShotGate.arity g).elim .inPlace .unitary)) (q,s.classical)
    let current := active l after.read.1
    let stored := ShotGate.output a op b g l s.read.1
    (∀ i : Fin (2^l.n), current i =
      (ShotGate.value (stored.1 (ShotGate.index l i)),ShotGate.value (stored.2 (ShotGate.index l i)))) ∧
    preview p norm apps site current = preview p norm apps site (active l stored) := by
  intro after current stored
  have eq : current = active l stored := by
    funext i
    have h := (ShotGate.committed s paired sent).2.2 i
    change ShotGate.words l after.read.1 i = ShotGate.words l stored i at h
    simp only [current,active,ShotGate.state,h]
  rw [eq]
  exact ⟨fun _ => rfl,rfl⟩

#print axioms gate_preview

open MetalEntry (Source)
variable {n : Nat}

variable (body : GatePlan.Body)
  (matrix : Source → TrajectorySpec.Matrix (2^body.n) ℚ)
  (initial : Option (V (2^body.n) ℚ)) (xs : List (Application ℚ))

-- The same template and parameter slot can be used by the mixed builder.
-- Its prefix counts measurement descriptors, not trajectory applications.
theorem rebound (h : NativeCall.Host) (count : Nat) (vs : List (Option ℚ))
    (methods : List NativeCall.ParamMethod) (es : List NativeCall.Entry)
    (registered : methods.zipIdx.mapM (NativeCall.register h count) = .ok es)
    (ok : NativeCall.bindSnapshot h count methods vs = .ok body)
    (pre tail : List (Command (2^body.n))) (m : TrajectorySpec.Matrix (2^body.n) ℚ)
    (pos : commands (snapshot body.gates matrix initial xs) xs = pre ++ .inl m :: tail)
    (entry : NativeCall.Entry) (atEntry : es[ordinal pre]? = some entry) (shot : Nat) :
    ∃ g, atSite body.gates matrix initial xs ⟨shot,pre.length⟩ = some g ∧ matrix g = m ∧
      ∀ host before after ys,
        MixedCall.run host count vs (before ++ MixedCall.liftEntry entry :: after) = .ok ys →
        ys[before.length]? = some (.inl (.ok g)) := by
  obtain ⟨g,atGate,same,found⟩ := selected body.gates matrix initial xs pre tail m pos shot
  obtain ⟨g',bound,eq⟩ := NativeCall.bound_position h count vs methods es body registered ok _ _ atEntry
  rw [atGate] at bound
  cases bound
  refine ⟨g,found,same,?_⟩
  intro host before after ys built
  rw [MixedCall.bound_gate host count vs before after entry ys built,eq]

-- Both trajectory hosts use a single contiguous working row per shot.
def work (w : Nat) : GpuAdjacentConditional.Layout := ⟨64,w,1,2^w,0⟩

def lanes (encode : ℚ → ShotGate.Word) (v : V n ℚ) : Planes :=
  (fun i => encode (extend v i).1,fun i => encode (extend v i).2)

theorem reload (encode : ℚ → ShotGate.Word) (v : V (2^n) ℚ)
    (finite : ∀ i, ShotGate.value (encode (v i).1) = (v i).1 ∧
      ShotGate.value (encode (v i).2) = (v i).2) :
    active (work n) (lanes encode v) = v := by
  funext i
  change Fin (2^n) at i
  simp [active,ShotGate.state,ShotGate.words,ShotGate.index,work,position,lanes,
    extend,i.isLt,(finite i).1,(finite i).2]

open DistributionCuda.Entry (Native expose)
open DistributionFault (fields)
open GpuTrajectorySeeded (specifiedDraw ticks)
variable {E : Type} (a : MetalEntry.Arithmetic) (op : ShotGate.Ops)
  (device : Site → ShotGate.Device) (b : Backend) (encode : ℚ → ShotGate.Word)
  (calls : Actions (2^body.n) ℚ Native)

def gateLaunch (site : Site) (g : Source) (v : V (2^body.n) ℚ) :=
  ((ShotGate.typedGate a (device site) b g (work body.n)).mapError DistributionFault.native).map
    (fun _ => active (work body.n) (ShotGate.output a op b g (work body.n) (lanes encode v)))

theorem erased (site : Site) (g : Source) (v : V (2^body.n) ℚ) :
    (gateLaunch body a op device b encode site g v).mapError (fun _ => ()) =
    (ShotGate.launch a op (ShotGate.deviceIssue (device site)) b g (work body.n)
      (lanes encode v)).map (active (work body.n)) := by
  rw [ShotGate.project_launch]
  unfold gateLaunch
  cases ShotGate.typedGate a (device site) b g (work body.n) <;> rfl

private theorem stop (act : Actions n ℚ Native) (be : NativeCommit.Backend)
    (pre rest : List (Op n ℚ)) (cmd : Op n ℚ) (x mid : Frame n ℚ) {last : Frame n ℚ} (e : Native)
    (prior : schedule act be pre x = (.ok (),mid))
    (bad : execute act be cmd mid = (.error e,last)) :
    schedule act be (pre ++ cmd :: rest) x = (.error e,last) := by
  induction pre generalizing x with
  | nil => cases prior; simp [TrajectoryBatch.schedule,CpuShotContract.chain,bad]
  | cons hd tl ih =>
    rcases h : execute act be hd x with ⟨r,y⟩
    cases r <;> simp only [List.cons_append,TrajectoryBatch.schedule,CpuShotContract.chain,h] at prior ⊢
    · cases prior
    · exact ih y prior

-- A failed channel preempts every later gate, even a failing one.
theorem channel_stop (act : Actions n ℚ Native) (be : NativeCommit.Backend)
    (pre rest : List (Op n ℚ)) (ks : List (TrajectorySpec.Matrix n ℚ))
    (x : Frame n ℚ) (site : Site) (v : V n ℚ) (w : GpuTrajectorySeeded.Word) (e : Native)
    (prior : schedule act be pre x = (.ok (),((site,v),w))) :
    let result := schedule act be (pre ++ .inr ks :: rest) x
    let fail := fun seed => (result.1.mapError expose,result.2) =
      (.error (expose e),((site,v),seed))
    (act.preview site ks v = .error e → fail w) ∧
    (∀ weights, act.preview site ks v = .ok weights →
      (act.select site ks weights (GpuTrajectorySeeded.sourceDraw w).1 = .error e ∨
        ∃ j, act.select site ks weights (GpuTrajectorySeeded.sourceDraw w).1 = .ok j ∧
          act.collapse site ks[j] v weights j.val = .error e) → fail (specifiedDraw w).2) := by
  have h := draw_boundary act site be ks v w e
  intro result fail
  constructor
  · intro bad
    unfold fail result
    rw [stop act be pre rest _ _ _ e prior (h.1 bad)]
    rfl
  · intro weights ok bad
    unfold fail result
    rw [stop act be pre rest _ _ _ e prior (h.2 weights ok bad)]
    rfl

#print axioms channel_stop

private theorem cursor (act : Actions n ℚ E) (backend : NativeCommit.Backend)
    (ops : List (Op n ℚ)) (x y : Frame n ℚ)
    (done : schedule act backend ops x = (.ok (),y)) :
    y.1.1 = ⟨x.1.1.shot,x.1.1.op + ops.length⟩ := by
  induction ops generalizing x with
  | nil => cases done; rfl
  | cons cmd rest ih =>
    rcases x with ⟨⟨site,v⟩,seed⟩
    rcases h : execute act backend cmd ((site,v),seed) with ⟨result,z⟩
    cases result with
    | error => simp [TrajectoryBatch.schedule,CpuShotContract.chain,h] at done
    | ok =>
      rw [ih z (by simpa only [TrajectoryBatch.schedule,CpuShotContract.chain,h] using done)]
      cases cmd <;> simp only [execute] at h
      · split at h <;> cases h
        simp [Nat.add_assoc,Nat.add_comm]
      · split at h
        · cases h
        split at h
        · cases h
        split at h <;> cases h
        simp [Nat.add_assoc,Nat.add_comm]

def backend : Backend → NativeCommit.Backend
  | .metal => .metal
  | .cuda => .cuda

theorem reached (embed : Embed (2^body.n) ℚ)
    (pre tail : List (Command (2^body.n))) (m : TrajectorySpec.Matrix (2^body.n) ℚ)
    (pos : commands (snapshot body.gates matrix initial xs) xs = pre ++ .inl m :: tail)
    (shot : Nat) (seed : GpuTrajectorySeeded.Word) (mid : Frame (2^body.n) ℚ) :
    let act := attach (dispatchAt body.gates matrix initial xs (gateLaunch body a op device b encode) (fun _ => .BackendExecutionFailed)) calls
    let site := Site.mk shot pre.length
    let v := mid.1.2
    let row := work body.n
    let input := lanes encode v
    let front := pre.map (Sum.map id embed)
    let first := ((⟨shot,0⟩,start (snapshot body.gates matrix initial xs)),seed)
    schedule act (backend b) front first = (.ok (),mid) →
    ∃ g, body.gates[ordinal pre]? = some g ∧ matrix g = m ∧ mid.1.1 = site ∧
      mid.2 = (ticks specifiedDraw (channels front) seed).2 ∧
      match ShotGate.typedGate a (device site) b g row with
      | .error e =>
        let result := schedule act (backend b) (front ++ .inl m :: tail.map (Sum.map id embed)) first
        let view := expose (DistributionFault.native e)
        result = (.error (DistributionFault.native e),mid) ∧ result.1.mapError expose = .error view ∧
          (view.2.2.requested,view.2.2.limit) = fields e
      | .ok _ => execute act (backend b) (.inl m) mid = (.ok (),((⟨shot,pre.length+1⟩,
            active row (ShotGate.latest a op b row [g] input)),mid.2)) := by
  intro act site v row input front first prior
  obtain ⟨g,hg,eq,found⟩ := selected body.gates matrix initial xs pre tail m pos shot
  have here : mid.1.1 = site := by simpa [site,first,front] using cursor _ _ _ _ _ prior
  refine ⟨g,hg,eq,here,DistributionTrajectory.scheduled_cursor _ _ _ _ _ prior,?_⟩
  rcases mid with ⟨⟨s,u⟩,w⟩
  change s = site at here
  subst s
  change atSite body.gates matrix initial xs site = some g at found
  cases sent : ShotGate.typedGate a (device site) b g row with
  | error e =>
    have bad : execute act (backend b) (.inl m) ((site,u),w) =
        (.error (DistributionFault.native e),((site,u),w)) := by
      simp only [execute,act,attach,dispatchAt,found,gateLaunch,← show row = work body.n from rfl,sent]
      rfl
    have halt := stop act (backend b) front (tail.map (Sum.map id embed)) _ first _ _ prior bad
    exact ⟨halt,by rw [halt]; rfl,DistributionFault.resources e⟩
  | ok =>
    simp only [execute,act,attach,dispatchAt,found,gateLaunch,← show row = work body.n from rfl,sent,
      ShotGate.latest,ShotGate.batch,List.flatMap_cons,List.flatMap_nil,List.append_nil]
    rfl

open DistributionFinite (Kernel heap terminalTree)
open MetalNumeric (component selectPlane cost ε)

-- The hardware ports act only on one pair of lanes or one sibling pair.
structure TreeLaws (f : Kernel Native) (scale error : ℚ) where
  positive : 0 < scale
  radius : ℚ
  square : ∀ x y, ShotGate.finite x → ShotGate.finite y →
    |ShotGate.value x| ≤ radius → |ShotGate.value y| ≤ radius →
    scale * (ShotGate.value x ^ 2 + ShotGate.value y ^ 2) -
      (f.squareSum (ShotGate.value x) (ShotGate.value y) : ℚ) ≤ error
  parent : ∀ l r, f.add l r = 0 → l = 0 ∧ r = 0

private theorem empty_node (f : Kernel Native) (v : V n ℚ) (scale error : ℚ)
    (laws : TreeLaws f scale error) (root : heap f v 1 = 0)
    (j : Nat) (pos : 0 < j) (bound : j < 2*n) : heap f v j = 0 := by
  induction j using Nat.strong_induction_on with
  | ind j ih =>
    by_cases one : j = 1
    · exact one.symm ▸ root
    have h := ih (j/2) (by omega) (by omega) (by omega)
    rw [heap,dite_eq_left (by omega : 0 < j/2 ∧ j/2 < n)] at h
    obtain ⟨left,right⟩ := laws.parent _ _ h
    rcases (show j = 2*(j/2) ∨ j = 2*(j/2)+1 by omega) with eq | eq
    · exact eq.symm ▸ left
    · exact eq.symm ▸ right

-- A margin on the expression before execution suffices. A missing margin
-- is not a native rejection.
def Margin (n : Nat) (expr : MetalNumeric.Vector) (scale error : ℚ) :=
  ∃ i : Fin n, ∃ im : Bool,
    let t := selectPlane im (expr i)
    cost ε t < |t.ref| ∧ error < scale * (|t.ref| - cost ε t)^2

def InRange (n : Nat) (expr : MetalNumeric.Vector) (radius : ℚ) :=
  ∀ i : Fin n, ∀ im : Bool, let t := selectPlane im (expr i)
                           |t.ref| + cost ε t ≤ radius

private theorem live_root (f : Kernel Native) (scale error : ℚ) (laws : TreeLaws f scale error)
    (l : GpuAdjacentConditional.Layout) (out : Planes) (expr : MetalNumeric.Vector)
    (finite : ShotGate.FiniteRow l out) (near : MetalNumeric.Close (2^l.n) (ShotGate.state l out) expr)
    (safe : InRange (2^l.n) expr laws.radius)
    (margin : Margin (2^l.n) expr scale error) : heap f (active l out) 1 ≠ 0 := by
  rintro root
  obtain ⟨i,im,gap,room⟩ := margin
  have zero := empty_node f (active l out) scale error laws root (2^l.n+i.val)
    (by omega) (by omega)
  rw [heap] at zero
  simp [i.isLt] at zero
  let z := ShotGate.state l out i
  let t := selectPlane im (expr i)
  have lower : |t.ref| - cost ε t ≤ |component im z| := by
    have h := near i i.isLt im
    have h' := abs_sub_abs_le_abs_sub t.ref (component im z)
    rw [abs_sub_comm] at h'
    change |component im z - t.ref| ≤ cost ε t at h
    linarith
  have sq : (|t.ref| - cost ε t)^2 ≤ z.1^2 + z.2^2 := by
    have h := pow_le_pow_left₀ (sub_nonneg.mpr gap.le) lower 2
    rw [sq_abs] at h
    cases im
    · exact h.trans (le_add_of_nonneg_right (sq_nonneg _))
    · exact h.trans (le_add_of_nonneg_left (sq_nonneg _))
  have within (side : Bool) : |component side z| ≤ laws.radius := by
    have bound := near i i.isLt side
    have limit := safe i side
    have diff := abs_sub_abs_le_abs_sub (component side z) (selectPlane side (expr i)).ref
    dsimp only [z] at diff ⊢
    dsimp only at limit
    linarith
  have h := laws.square _ _ (finite i i.isLt false) (finite i i.isLt true)
    (within false) (within true)
  change scale * (z.1^2 + z.2^2) - (f.squareSum z.1 z.2 : ℚ) ≤ error at h
  change f.squareSum z.1 z.2 = 0 at zero
  rw [zero,Nat.cast_zero,sub_zero] at h
  exact (not_lt_of_ge ((mul_le_mul_of_nonneg_left sq laws.positive.le).trans h)) room

-- Both hosts draw before the first terminal launch. Device replies never
-- provide a key. The operands and the level sequence are chosen here.
open TrajectoryTreeGeometry (Stage sourceStages runLaunches)

structure TerminalIO (n : Nat) where
  address : Site → Nat → Bool
  launch : Site → Stage → V n ℚ → Nat → Bool
  sync : Site → Bool
  read : Site → Bool

def submit (io : TerminalIO n) (b : Backend) (depth : Nat) (s : Site) (v : V n ℚ) (tick : Nat) :
    Except Native Unit := do
  let host : TrajectoryTreeGeometry.Backend := match b with
    | .metal => .metal
    | .cuda => .cuda
  if !io.address s (NativeTrajectoryGeometry.treeElements n) then
    throw (match b with | .metal => .UnsupportedCapability | .cuda => .BackendExecutionFailed)
  runLaunches (fun stage => if io.launch s stage v tick then .ok ()
                else .error .BackendExecutionFailed) (sourceStages host depth)
  if !io.sync s then throw .BackendExecutionFailed
  if !io.read s then throw .BackendExecutionFailed

-- Keep the finite mass model distinct from unsigned encodings of binary32.
inductive MassEncoding where
  | units | raw32

def rejectWord (word : BitVec 32) : Bool :=
  (WideProbability.dyadic word).getD 0 == 0

theorem classified (word : BitVec 32) :
    rejectWord word = true ↔
      word.toNat ≥ 2^31 ∨ word.toNat % 2^31 = 0 ∨ 2139095040 ≤ word.toNat % 2^31 := by
  have mag := Nat.mod_lt word.toNat (by decide : 0 < 2^31)
  have pos : 0 < (2^23 + word.toNat % 2^31 % 2^23) *
      2^(word.toNat % 2^31 / 2^23 - 1) := by positivity
  simp only [rejectWord,WideProbability.dyadic,Nat.beq_eq_true_eq]
  split_ifs <;> simp only [Option.getD_some,Option.getD_none,true_iff] <;> omega

def rejectRoot : MassEncoding → Nat → Bool
  | .units, x => x == 0
  | .raw32, x => rejectWord (BitVec.ofNat 32 x)

theorem positive_finite (x : Nat) (fits : x < 2^32) :
    rejectRoot .raw32 x = false ↔ 0 < x ∧ x < 2139095040 := by
  rw [← Bool.not_eq_true, rejectRoot, classified, BitVec.toNat_ofNat, Nat.mod_eq_of_lt fits]
  omega

#print axioms positive_finite

-- The sentinel is a device result, not an exception until host readback.
def checkedOutcome (len raw : Nat) : Except Native Nat :=
  if raw < len then .ok raw else .error .BackendExecutionFailed

def observed (mode : MassEncoding) (io : TerminalIO n) (b : Backend) (act : Actions n ℚ Native)
    (tree : DistributionTrajectory.Tree n ℚ Native) :=
  {act with checkTerminal := fun _ _ => .ok ()
            read := fun site v tick => (submit io b tree.depth site v (tree.cast tick)).bind fun _ =>
              if rejectRoot mode (tree.read site v 1) then checkedOutcome n n
              else DistributionTrajectory.gpu tree site v tick}

-- No input range or numerical budget is required to classify the actual root.
theorem terminal_result (mode : MassEncoding) (io : TerminalIO n) (b : Backend)
    (act : Actions n ℚ Native) (initial : V n ℚ) (f : Kernel Native)
    (d : Nat) (frame : Frame n ℚ) :
    let tree := {terminalTree (n := n) f d with invalid := .BackendExecutionFailed}
    let port := observed mode io b act tree
    let answer := (steps port (backend b) initial []).terminal frame
    let read := heap f frame.1.2
    let next := specifiedDraw frame.2
    let node := (FiniteTree.walk read f.sub (fun q => f.mul (f.cast q) (read 1)) next.1 d).1
    answer.2.2 = next.2 ∧
      answer.1 = (submit io b d frame.1.1 frame.1.2 (f.cast next.1)).bind fun _ =>
        if rejectRoot mode (read 1) then .error .BackendExecutionFailed else .ok (node - 2^d) := by
  intro tree port answer read next node
  have reply := DistributionTrajectory.gpu_terminal port (backend b) initial tree [] frame rfl
  simp only [port,observed,TrajectoryBatch.steps,TrajectoryBatch.schedule,channels,ticks,
    GpuTrajectorySeeded.source_draw_eq,terminalTree,tree] at reply
  unfold answer
  simp only [port,observed,TrajectoryBatch.steps,GpuTrajectorySeeded.source_draw_eq,tree,terminalTree,
    next,read,node]
  cases localReply : submit io b d frame.1.1 frame.1.2 (f.cast (specifiedDraw frame.2).1) with
  | error => simp [Except.bind]
  | ok =>
    by_cases guard : rejectRoot mode (heap f frame.1.2 1) = true
    · simp [Except.bind,checkedOutcome,guard]
    · have nz : heap f frame.1.2 1 ≠ 0 := by
        intro zero
        rw [zero] at guard
        cases mode <;> contradiction
      simpa only [Except.bind, guard, Bool.false_eq_true, ↓reduceIte, ite_eq_right nz] using reply

#print axioms terminal_result

-- Raw storage only: the heap operations return binary32 bit patterns.
-- The f32 guard needs no probability or distribution assumptions.
theorem public_root (io : TerminalIO (2^n)) (b : Backend) (act : Actions (2^n) ℚ Native)
    (initial : V (2^n) ℚ) (f : Kernel Native) (frame : Frame (2^n) ℚ)
    (fits : heap f frame.1.2 1 < 2^32) :
    let tree := {terminalTree (n := 2^n) f n with invalid := .BackendExecutionFailed}
    let answer := (steps (observed .raw32 io b act tree) (backend b) initial []).terminal frame
    let read := heap f frame.1.2
    let next := specifiedDraw frame.2
    answer.2.2 = next.2 ∧
      answer.1.mapError expose =
        match submit io b n frame.1.1 frame.1.2 (f.cast next.1) with
        | .error e => .error (expose e)
        | .ok _ =>
          if 0 < read 1 ∧ read 1 < 2139095040 then
            .ok ((FiniteTree.walk read f.sub (fun q => f.mul (f.cast q) (read 1)) next.1 n).1 - 2^n)
          else .error ("RuntimeError","ExecutionError",⟨"backend_execution_failed","runtime",none,none⟩) := by
  intro tree answer read next
  obtain ⟨clock,result⟩ := terminal_result .raw32 io b act initial f n frame
  refine ⟨clock,?_⟩
  unfold answer
  rw [result]
  cases submit io b n frame.1.1 frame.1.2 (f.cast next.1) with
  | error => rfl
  | ok =>
    by_cases good : 0 < read 1 ∧ read 1 < 2139095040
    · have guard := (positive_finite _ fits).mpr good
      simp only [Except.bind,guard,Bool.false_eq_true,↓reduceIte,ite_eq_left good]
      rfl
    · have guard : rejectRoot .raw32 (heap f frame.1.2 1) = true :=
        Bool.eq_true_of_not_eq_false (fun h => good ((positive_finite _ fits).mp h))
      simp only [Except.bind,guard,↓reduceIte,ite_eq_right good]
      rfl

#print axioms public_root

theorem gate_segment (embed : Embed (2^body.n) ℚ)
    (pre tail : List (Command (2^body.n))) (m : TrajectorySpec.Matrix (2^body.n) ℚ)
    (pos : commands (snapshot body.gates matrix initial xs) xs = pre ++ .inl m :: tail)
    (shot : Nat) (seed : GpuTrajectorySeeded.Word) (mid : Frame (2^body.n) ℚ)
    {fmt : GateRoundoff.Format} (laws : ShotGate.Laws op fmt) (rate : MetalNumeric.Rate fmt) :
    let act := attach (dispatchAt body.gates matrix initial xs (gateLaunch body a op device b encode)
      (fun _ => .BackendExecutionFailed)) calls
    let l := work body.n
    let input := lanes encode mid.1.2
    let site := Site.mk shot pre.length
    let front := pre.map (Sum.map id embed)
    let startRow := start (snapshot body.gates matrix initial xs)
    schedule act (backend b) front ((⟨shot,0⟩,startRow),seed) = (.ok (),mid) →
    ∃ g, body.gates[ordinal pre]? = some g ∧ matrix g = m ∧
      mid.2 = (ticks specifiedDraw (channels front) seed).2 ∧
      (ShotGate.typedGate a (device site) b g l = .ok () →
      (∀ i, ShotGate.decode (encode (mid.1.2 i).1) = some (mid.1.2 i).1 ∧
        ShotGate.decode (encode (mid.1.2 i).2) = some (mid.1.2 i).2) →
      ShotGate.ready op fmt l (MetalNumeric.lift ∘ ShotGate.state l input) (ShotGate.batch a b [g]) →
      let out := ShotGate.latest a op b l [g] input
      let expr := (ShotGate.batch a b [g]).foldl ShotGate.next (MetalNumeric.lift ∘ ShotGate.state l input)
      let frame := execute act (backend b) (.inl m) mid
      active l input = mid.1.2 ∧
      frame = (.ok (),((⟨shot,pre.length+1⟩,active l out),mid.2)) ∧
      ShotGate.FiniteRow l out ∧ MetalNumeric.Close (2^body.n) (ShotGate.state l out) expr) := by
  intro act l input site front startRow prior
  obtain ⟨g,hg,eq,_,clock,sent⟩ :=
    reached body matrix initial xs a op device b encode calls embed pre tail m pos shot seed mid prior
  refine ⟨g,hg,eq,clock,?_⟩
  intro ok decoded domain out expr frame
  have restored : active l input = mid.1.2 :=
    reload encode mid.1.2 (fun i => by simp [ShotGate.value,(decoded i).1,(decoded i).2])
  have src : ShotGate.FiniteRow l input := by
    intro i hi im
    have h := decoded ⟨i,hi⟩
    change i < 2^body.n at hi
    cases im <;> simp [ShotGate.finite,ShotGate.value,ShotGate.words,ShotGate.index,
      MetalNumeric.selectPlane,input,lanes,extend,l,work,position,hi,h.1,h.2]
  rw [ok] at sent
  obtain ⟨fin,near,_⟩ := ShotGate.segment_bound a b l [g] laws rate src domain
  have done : frame = (.ok (),((⟨shot,pre.length+1⟩,active l out),mid.2)) := sent
  exact ⟨restored,done,fin,near⟩

#print axioms gate_segment

-- Specialize the last mixed instruction. The terminal port consumes the
-- frame produced by execute, including the prefix's actual draw cursor.
theorem gate_terminal (embed : Embed (2^body.n) ℚ)
    (pre : List (Command (2^body.n))) (m : TrajectorySpec.Matrix (2^body.n) ℚ)
    (pos : commands (snapshot body.gates matrix initial xs) xs = pre ++ [.inl m])
    (shot : Nat) (seed : GpuTrajectorySeeded.Word) (mid : Frame (2^body.n) ℚ)
    (f : Kernel Native) (scale error : ℚ) (localOps : TreeLaws f scale error)
    (mode : MassEncoding) (io : TerminalIO (2^body.n))
    {fmt : GateRoundoff.Format} (laws : ShotGate.Laws op fmt) (rate : MetalNumeric.Rate fmt) :
    let act := attach (dispatchAt body.gates matrix initial xs (gateLaunch body a op device b encode)
      (fun _ => .BackendExecutionFailed)) calls
    let l := work body.n
    let input := lanes encode mid.1.2
    let site := Site.mk shot pre.length
    let front := pre.map (Sum.map id embed)
    let startRow := start (snapshot body.gates matrix initial xs)
    let tree := {terminalTree (n := 2^body.n) f body.n with invalid := .BackendExecutionFailed}
    let terminal := (steps (observed mode io b act tree) (backend b) startRow []).terminal
    schedule act (backend b) front ((⟨shot,0⟩,startRow),seed) = (.ok (),mid) →
    ∃ g, body.gates[ordinal pre]? = some g ∧ matrix g = m ∧
      mid.2 = (ticks specifiedDraw (channels front) seed).2 ∧
      (ShotGate.typedGate a (device site) b g l = .ok () →
      (∀ i, ShotGate.decode (encode (mid.1.2 i).1) = some (mid.1.2 i).1 ∧
        ShotGate.decode (encode (mid.1.2 i).2) = some (mid.1.2 i).2) →
      ShotGate.ready op fmt l (MetalNumeric.lift ∘ ShotGate.state l input) (ShotGate.batch a b [g]) →
      let out := ShotGate.latest a op b l [g] input
      let expr := (ShotGate.batch a b [g]).foldl ShotGate.next (MetalNumeric.lift ∘ ShotGate.state l input)
      let frame := execute act (backend b) (.inl m) mid
      let read := heap f frame.2.1.2
      let next := specifiedDraw mid.2
      let node := (FiniteTree.walk read f.sub (fun q => f.mul (f.cast q) (read 1)) next.1 body.n).1
      active l input = mid.1.2 ∧
      frame = (.ok (),((⟨shot,pre.length+1⟩,active l out),mid.2)) ∧
      ShotGate.FiniteRow l out ∧ MetalNumeric.Close (2^body.n) (ShotGate.state l out) expr ∧
      (∀ i : Fin (2^body.n), read (2^body.n+i.val) =
        f.squareSum (ShotGate.value (out.1 i)) (ShotGate.value (out.2 i))) ∧
      (InRange (2^body.n) expr localOps.radius → Margin (2^body.n) expr scale error → read 1 ≠ 0) ∧
      (terminal frame.2).2.2 = next.2 ∧
      (terminal frame.2).1 =
        (submit io b body.n frame.2.1.1 frame.2.1.2 (f.cast next.1)).bind fun _ =>
          if rejectRoot mode (read 1) then .error .BackendExecutionFailed else .ok (node - 2^body.n)) := by
  intro act l input site front startRow tree terminal prior
  obtain ⟨g,hg,eq,clock,segment⟩ :=
    gate_segment body matrix initial xs a op device b encode calls embed pre [] m pos shot seed mid laws rate prior
  refine ⟨g,hg,eq,clock,?_⟩
  intro ok decoded domain out expr frame read next node
  obtain ⟨restored,done,fin,near⟩ := segment ok decoded domain
  change frame = (.ok (),((⟨shot,pre.length+1⟩,active l out),mid.2)) at done
  refine ⟨restored,done,fin,near,?_,?_,?_⟩
  · intro i
    unfold read
    rw [done]
    have leaf (v : V (2^body.n) ℚ) : heap f v (2^body.n+i.val) =
        f.squareSum (v i).1 (v i).2 := by
      rw [heap]
      simp [i.isLt]
    rw [leaf]
    simp [active,ShotGate.state,ShotGate.words,ShotGate.index,l,work,position]
  · intro safe gap
    unfold read
    rw [done]
    exact live_root f scale error localOps l out expr fin near safe gap
  · have reply := terminal_result mode io b act startRow f body.n frame.2
    have clock' : frame.2.2 = mid.2 := by rw [done]
    simpa only [clock',terminal,tree,node,read,next] using reply

#print axioms gate_terminal

#print axioms erased
#print axioms rebound
#print axioms reload
#print axioms reached

-- A single conversion supplies the initial row and all occurrences. Only
-- allocation, reset and count insertion survive from the raw controller.
open DistributionTrajectory (Trace public_run)
open DistributionInput (embed)
def shotBackend : GpuTrajectorySeeded.Backend → GpuShotTrajectory.Backend
  | .metal => .metal
  | .cuda => .cuda

def install {m : Nat} (prepare : Prepare m ℚ Native)
    (ports : Actions m ℚ Native → Actions m ℚ Native) : Prepare m ℚ Native :=
  fun be count v ops => match prepare be count v ops with
    | .error e => .error e
    | .ok (raw,dirty) => .ok (ports raw,dirty)

-- The trajectory dispatcher recognizes Metal's fixed-size matrices before
-- its generic unitary arm. Unlike the measurement launcher these are in-place.
def smallMetal (gpu : Backend) (k : Nat) : Bool :=
  match gpu with | .metal => decide (k ≤ 2) | .cuda => false

def mixedLaunch (site : Site) (g : Source) (v : V (2^body.n) ℚ) :=
  if (ShotGate.arity g).any (smallMetal b) then
    let l := work body.n
    let rs := ShotGate.requests (MetalAction.view (MetalEntry.classify a false g))
    let sent := rs.mapM fun req =>
      let attempt := (ShotGate.attempt b g l req).toAttempt
      MetalAction.admit (ShotGate.boundary (device site) b g l) {attempt with output := attempt.input}
    (sent.mapError DistributionFault.native).map fun _ =>
      active l (rs.foldl (ShotGate.store op l) (lanes encode v))
  else gateLaunch body a op device b encode site g v

def MixedResult (pythonPlan : Except Native Unit) (input : Except Native (Option (V (2^body.n) ℚ)))
    (applications : List (Application ℚ)) (checks : MixedInput.Checks)
    (arith : DistributionBranch.Arithmetic) (scalar : Scalar Native)
    (ch : Channel.IO (2^body.n)) (io : TerminalIO (2^body.n)) (f : Kernel Native)
    (sums : Channel.Sums) (f32 : Bool)
    (before : NativeCommit.Backend → Bool → GatePlan.Body → Nat → Option (V (2^body.n) ℚ) →
      List (Application ℚ) → Except Native Unit)
    (allocate : GatePlan.Body → List (Application ℚ) → Prepare (2^body.n) ℚ Native)
    (stream : Nat → UInt64)
    (cursor shots : Nat) (env : TrajectoryController.Entropy Native) : Prop :=
    let gpu := shotBackend arith.backend
    let be := backend gpu
    let tree := {terminalTree (n := 2^body.n) f body.n with invalid := .BackendExecutionFailed}
    let converted := (MixedInput.prepare input applications checks).map fun (v,apps) => (snapshot body.gates matrix v apps,apps)
    let ports := fun v apps raw =>
      let gate := dispatchAt body.gates matrix v apps (mixedLaunch body a op device gpu ch.cast)
        (fun _ => .BackendExecutionFailed)
      let tape := commands (snapshot body.gates matrix v apps) apps
      observed .raw32 io gpu (attach gate (Channel.actions arith scalar ch apps tape raw)) tree
    let guard := fun v apps => (before be f32 body shots v apps).bind fun _ =>
      if f32 then Channel.validate body.n body.gates.length ch.cast sums 0 apps
      else .error .UnsupportedCapability
    let prepare := fun v apps => fun b' count row plan =>
      (guard v apps).bind fun _ => allocate body apps b' count row plan
    let stages := fun v apps => install (prepare v apps) (ports v apps)
    -- Python completes the plan before drawing. PyO3 owns both plane copies
    -- and all channel/application allocations, inside the seeded dispatch.
    let out := invoke shots cursor stream (pythonPlan.map fun _ => ((),applications))
      (fun _ count seed lookup => match converted with
        | .error e => .error e
        | .ok (r,apps) => dispatch embed (stages r.vector apps) be env r count seed lookup)
    let surface := out.2.mapError expose
    if shots = 0 then out.1 = cursor ∧ surface = .ok (counts [])
    else if let .error e := pythonPlan then out.1 = cursor ∧ surface = .error (expose e)
    else match MixedInput.prepare input applications checks with
    | .error e => out.1 = cursor+1 ∧ surface = .error (expose e)
    | .ok (v,apps) =>
      let r := snapshot body.gates matrix v apps
      let ops := orderedPlan embed r (fun i => apps[i]?)
      let expected : Prepare (2^body.n) ℚ Native := fun b' count row plan =>
        (prepare v apps b' count row plan).map fun (raw,dirty) => (ports v apps raw,dirty)
      input = .ok v ∧ apps = applications ∧
      (∀ i, sourceApplication (materialize applications) i = apps[i]?) ∧
      (∀ dirty, GpuShotRestore.copy arith.backend (NativeShotRestore.snapshot (start r)) dirty =
        start r) ∧
      (commands r apps).map code = ops ∧
      Trace be embed expected r apps stream cursor shots out ∧
      (before be f32 body shots v apps = .ok () → f32 = false →
        guard v apps = .error .UnsupportedCapability) ∧
      (match guard v apps with
       | .error e => out = (cursor+1,.error e)
       | .ok () => f32 = true ∧ ∀ app ∈ apps, Channel.Staged body.n body.gates.length ch.cast sums app) ∧
      (∀ e, out.2 = .error e → surface = .error (expose e)) ∧
      ∀ raw x,
        let run := steps (ports v apps raw) be (start r) ops
        let answer := CpuShotContract.shot run x
        let ready : Frame (2^body.n) ℚ := ((⟨x.1.1.shot,0⟩,start r),x.2)
        match raw.launch x with
        | .error e => run.reset x = (.error e,x) ∧ answer = (.error e,x)
        | .ok () => run.reset x = (.ok (),ready) ∧ match run.schedule ready with
          | (.error e,z) => answer = (.error e,z)
          | (.ok _,frame) =>
            let read := heap f frame.1.2
            let next := specifiedDraw frame.2
            let node := (FiniteTree.walk read f.sub (fun q => f.mul (f.cast q) (read 1)) next.1 body.n).1
            answer.2.2 = next.2 ∧
              answer.1 = (submit io gpu body.n frame.1.1 frame.1.2 (f.cast next.1)).bind fun _ =>
                if rejectRoot .raw32 (read 1) then .error .BackendExecutionFailed else .ok (node - 2^body.n)

theorem public_mixed (pythonPlan : Except Native Unit) (input : Except Native (Option (V (2^body.n) ℚ)))
    (applications : List (Application ℚ)) (checks : MixedInput.Checks)
    (arith : DistributionBranch.Arithmetic) (scalar : Scalar Native)
    (ch : Channel.IO (2^body.n)) (io : TerminalIO (2^body.n)) (f : Kernel Native)
    (sums : Channel.Sums) (f32 : Bool)
    (before : NativeCommit.Backend → Bool → GatePlan.Body → Nat → Option (V (2^body.n) ℚ) →
      List (Application ℚ) → Except Native Unit)
    (allocate : GatePlan.Body → List (Application ℚ) → Prepare (2^body.n) ℚ Native)
    (stream : Nat → UInt64)
    (cursor shots : Nat) (env : TrajectoryController.Entropy Native) :
    MixedResult body matrix a op device pythonPlan input applications checks arith scalar ch io f sums f32 before allocate stream cursor shots env := by
  unfold MixedResult
  intro gpu be tree converted ports guard prepare stages out surface
  split
  next zero => simp [surface,out,invoke,zero,Except.mapError]
  next pos =>
    unfold surface out converted
    cases pythonPlan with
    | error e => simp [invoke,pos,Except.map,Except.mapError]
    | ok u =>
      cases h : MixedInput.prepare input applications checks with
      | error e => simp [invoke,pos,Except.map,Except.mapError]
      | ok pair =>
        obtain ⟨v,apps⟩ := pair
        have trace := public_run be embed (stages v apps) (snapshot body.gates matrix v apps)
          apps stream cursor shots env
        obtain ⟨stateEq,appsEq⟩ := MixedInput.original _ _ _ _ _ h
        subst applications

        simp (config := {zeta := false}) only [invoke,pos,↓reduceIte] at trace ⊢
        refine ⟨stateEq,trivial,MixedInput.position _,fun dirty => GpuShotRestore.copy_exact _ _ dirty,
          ordered _ _,?_,?_,?_,fun e failed => by rw [failed]; rfl,?_⟩
        · have eq : stages v apps = fun b' count row plan =>
              (prepare v apps b' count row plan).map fun (raw,dirty) => (ports v apps raw,dirty) := by
            funext b' count row plan
            unfold stages install
            cases prepare v apps b' count row plan <;> rfl
          rw [← eq]
          exact trace
        · intro prior wide
          unfold guard
          rw [prior,wide]
          rfl
        · cases check : guard v apps with
          | error e =>
            have halt : ∀ row plan, stages v apps be shots row plan = .error e := by
              intro row plan
              simp only [stages,install,prepare,check,Except.bind]
            simp only [Trace,pos,↓reduceIte,halt] at trace
            exact trace
          | ok u =>
            unfold guard at check
            cases early : before be f32 body shots v apps with
            | error => simp [early,Except.bind] at check
            | ok z =>
              cases u
              simp only [early,Except.bind] at check
              split at check
              · exact ⟨by assumption,fun app mem => Channel.staged (Channel.accepted check app mem)⟩
              · cases check
        · intro raw x run answer ready
          have restored : run.reset x = match raw.launch x with
            | .error e => (.error e,x)
            | .ok _ => (.ok (),ready) := by
            have launch : (ports v apps raw).launch = raw.launch := rfl
            simp only [run,steps,launch,TrajectoryController.reset_exact,ready]
            cases raw.launch x <;> rfl
          unfold answer CpuShotContract.shot CpuShotContract.chain
          rw [restored]
          rcases raw.launch x with _ | ⟨⟩
          · exact ⟨rfl,rfl⟩
          refine ⟨rfl,?_⟩
          dsimp only
          rcases sent : run.schedule ready with ⟨_ | _,frame⟩
          · rfl
          exact terminal_result .raw32 io gpu (attach (dispatchAt body.gates matrix v apps
            (mixedLaunch body a op device gpu ch.cast) (fun _ => .BackendExecutionFailed))
            (Channel.actions arith scalar ch apps (commands (snapshot body.gates matrix v apps) apps) raw))
            (start (snapshot body.gates matrix v apps)) f body.n frame

#print axioms public_mixed

-- Joint array specialization
-- This port runs only after the initial split succeeded. The native
-- circuit check is redundant on a built snapshot (proved below).
open DistributionQuri.Dispatch
def recheck (rn : Rat → Rat) (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows)
    (b : GatePlan.Body) : Except Native Unit :=
  if b.n ≥ 64 then .error .QubitCountTooLarge
  else if AcceptedBranches.validate rn .f32 b.n
      (xs.map (AcceptedBranches.castPair (cast.component .f32))) = .accepted
    then .ok () else .error .InvalidInput


-- Specialize the circuit/initial admission port only for a snapshot actually
-- built by NativeCall. GatePlan.Body contains no measurement descriptors.
-- Trajectory buffers are lexical to one invocation. A handle pair includes
-- its allocation identity. The two scratch pairs have different lifetimes.
structure Slots (H : Type) where
  current : H × H
  channel : H × H
  unitary : Option (H × H)

variable {H : Type}

def advance (gpu : Backend) (gates : List Source) (s : Slots H)
    (cmd : Command n) (index : Nat) : Slots H :=
  match cmd with
  | .inr _ => {s with current := s.channel, channel := s.current}
  | .inl _ =>
    match gates[index]? >>= ShotGate.arity, s.unitary with
    | some k, some spare =>
      -- Metal dispatch first recognizes both small matrix shapes.
      if smallMetal gpu k then s
      else if (nativeRoute gpu (.unitary k)).reSwap then
        {s with current := spare, unitary := some s.current}
      else s
    | _, _ => s

def walkSlots (gpu : Backend) (gs : List Source) (s : Slots H) (tape : List (Command n)) :
    Nat → Slots H
  | 0 => s
  | i+1 =>
    let prior := walkSlots gpu gs s tape i
    match tape[i]? with
    | none => prior
    | some cmd => advance gpu gs prior cmd (ordinal (tape.take i))

def slotsAt (gpu : Backend) (gs : List Source) (s : Slots H) (tape : List (Command n))
    (site : Site) :=
  let before := Nat.repeat (fun t => walkSlots gpu gs t tape tape.length) site.shot s
  walkSlots gpu gs before tape site.op

theorem reached_pair (gpu : Backend) (gs : List Source) (s : Slots H)
    (tape : List (Command n)) (cmd : Command n) (act : Actions n ℚ Native)
    (x y : Frame n ℚ) (i : Nat) (atIndex : tape[i]? = some cmd) (first : x.1.1.op = 0)
    (done : schedule act (backend gpu) ((tape.take (i+1)).map code) x = (.ok (),y)) :
    slotsAt gpu gs s tape y.1.1 =
      advance gpu gs (slotsAt gpu gs s tape ⟨x.1.1.shot,i⟩) cmd (ordinal (tape.take i)) := by
  have lt := List.getElem?_eq_some_iff.mp atIndex
  rw [cursor _ _ _ _ _ done]
  simp only [first,Nat.zero_add,List.length_map,List.length_take,min_eq_left (show i+1 ≤ tape.length from lt.choose)]
  simp only [slotsAt,walkSlots,atIndex]

theorem next_reset (gpu : Backend) (gs : List Source) (s : Slots H)
    (tape : List (Command n)) (shot : Nat) :
    slotsAt gpu gs s tape ⟨shot+1,0⟩ = slotsAt gpu gs s tape ⟨shot,tape.length⟩ := by
  simp only [slotsAt,Nat.repeat,walkSlots]

theorem channel_pair (gpu : Backend) (gs : List Source) (s : Slots H)
    (app : Application ℚ) (i : Nat) :
    advance (n := n) gpu gs s (.inr app) i = ⟨s.channel,s.current,s.unitary⟩ := rfl

-- One lexical binding per runtime. The upload acknowledgements are indexed
-- by the two destination handles, never by an unrelated prepared-state ID.
structure Binding (H : Type) (n : Nat) (gpu : GpuTrajectorySeeded.Backend) where
  runtime : H
  initial : H × H
  unitary : H → H × H
  ports : H → H × H → GpuShotRestore.Ports gpu n ℚ H (List ℚ) Native
  controller : Actions n ℚ Native

def workspace {gpu : GpuTrajectorySeeded.Backend} (w : Binding H n gpu)
    (frame : GpuShotRestore.Frame n ℚ H) (gs : List Source) : Slots H :=
  let needed := gs.any fun g => (ShotGate.arity g).any fun k =>
    match gpu with | .metal => decide (3 ≤ k) | .cuda => decide (2 ≤ k)
  ⟨frame.current,frame.scratch,if needed then some (w.unitary w.runtime) else none⟩

def resetFault {gpu : GpuTrajectorySeeded.Backend} : GpuShotRestore.ResetError gpu → Native
  | .unsupported => .UnsupportedCapability
  | .metalLaunch | .cudaLaunch _ => .BackendExecutionFailed

structure LocalIO (H : Type) (n : Nat) where
  gate : H → H × H → Option (H × H) → Site → ShotGate.Device
  channel : H → H × H → H × H → Nat → Channel.IO n
  terminal : H → H × H → TerminalIO n

def routed {gpu : GpuTrajectorySeeded.Backend} (gs : List Source) (tape : List (Command n))
    (w : Binding H n gpu) (frame : GpuShotRestore.Frame n ℚ H) (localIO : LocalIO H n) (cast : ℚ → ShotGate.Word)
    (inverse : ℚ → ℚ) :=
  let atOp := slotsAt (shotBackend gpu) gs (workspace w frame gs) tape
  let device := fun site => localIO.gate w.runtime (atOp site).current (atOp site).unitary site
  let channel := fun site => localIO.channel w.runtime (atOp site).current (atOp site).channel
    (tape.take site.op |>.filterMap Sum.getRight?).length
  let ch : Channel.IO n := ⟨cast,fun s => (channel s).reserve s,fun s => (channel s).address s,
    fun s => (channel s).kraus s,fun s => (channel s).launch s,fun s => (channel s).sync s,
    fun s => (channel s).read s,inverse⟩
  let tree := fun site => localIO.terminal w.runtime (atOp site).current
  let io : TerminalIO n := ⟨fun s => (tree s).address s,fun s => (tree s).launch s,
    fun s => (tree s).sync s,fun s => (tree s).read s⟩
  let p := w.ports w.runtime w.initial
  -- Successful setup includes workspace allocation and seed initialization.
  let raw := {w.controller with
    afterSeed := .ok ()
    launch := fun x => (p.launch x.1.1.shot (atOp ⟨x.1.1.shot,0⟩).current
      (NativeShotRestore.width gpu n)).mapError resetFault}
  (device,ch,io,raw)

theorem owned_mixed (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (bits : Nat) (math : Math) (payload : List DistributionQuri.Dispatch.Payload)
    (methods : List NativeCall.Method)
    (scanned : scan (NativeCall.effects h) (fun x => NativeCall.convert m h.n x.2 x.1) []
      ((payload.map (fields bits)).map (stateStep ∘ dispatch math false h.n)) = .ok methods)
    (built : DistributionQuri.circuit h m methods = .ok body)
    (abi : GatePlan.ABI) (q : GatePlan.Request body Native) (small : body.n < 64) (rn : Rat → Rat)
    (r : AcceptedBranches.Ports Native) (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows)
    (apps : List (Application ℚ)) (checks : MixedInput.Checks)
    (arith : DistributionBranch.Arithmetic) (scalar : Scalar Native)
    (ch : Channel.IO (2^body.n)) (io : TerminalIO (2^body.n)) (f : Kernel Native)
    (sums : Channel.Sums)
    (allocate : GatePlan.Body → List (Application ℚ) → Prepare (2^body.n) ℚ Native)
    (stream : Nat → UInt64) (cursor shots : Nat) (env : TrajectoryController.Entropy Native) :
    body.n = h.n ∧
    (((payload.map (fields bits)).map (stateStep ∘ dispatch math false h.n)).filterMap
      (fun x => x.toOption.join)).zipIdx.map (fun x => NativeCall.convert m h.n x.2 x.1) =
      body.gates.map Except.ok ∧
    (∀ v, DistributionArray.mixedState rn r cast xs body.n = .ok v →
      recheck rn cast xs body = .ok ()) ∧
    (∀ g ∈ body.gates, ShotGate.circuitOK body.n g = true) ∧
    DistributionArray.OwnedInput (n := body.n) rn r cast xs apps checks ∧
    MixedResult body matrix a op device (.ok ()) (DistributionArray.mixedState rn r cast xs body.n)
      apps checks arith scalar ch io f sums true (fun _ _ b _ _ _ => recheck rn cast xs b) allocate stream cursor shots env := by
  obtain ⟨width,exactOrder,valid,_⟩ := NativeCall.accepted h 0 [] _ body built a abi q
  rw [NativeCall.concrete_order] at exactOrder
  have owned := DistributionArray.to_mixed rn r cast xs small apps checks
  refine ⟨width,?_,?_,?_,owned,public_mixed ..⟩
  · rw [(DistributionQuri.Dispatch.ordered _ _ _ _ _ scanned).1]
    exact exactOrder
  · intro v success
    unfold DistributionArray.mixedState at success
    unfold DistributionArray.OwnedInput at owned
    dsimp only at owned success
    split at owned
    next e refused => rw [refused] at success; contradiction
    next planes ok =>
      have accepted := owned.2.1
      rw [owned.1.2.2.1] at accepted
      simp only [recheck,show ¬body.n ≥ 64 from Nat.not_le.mpr small,accepted,↓reduceIte]
  · intro g hg
    simpa [ShotGate.gateCheck] using (valid g hg).1

#print axioms owned_mixed

-- Specialize the public theorem with the exact successful acquisition.
-- Earlier conversion, guard and allocation failures remain in MixedResult.
set_option linter.defProp false in
def acquired (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (bits : Nat) (math : Math) (payload : List DistributionQuri.Dispatch.Payload)
    (methods : List NativeCall.Method)
    (scanned : scan (NativeCall.effects h) (fun x => NativeCall.convert m h.n x.2 x.1) []
      ((payload.map (fields bits)).map (stateStep ∘ dispatch math false h.n)) = .ok methods)
    (built : DistributionQuri.circuit h m methods = .ok body)
    (abi : GatePlan.ABI) (q : GatePlan.Request body Native) (small : body.n < 64) (rn : Rat → Rat)
    (r : AcceptedBranches.Ports Native) (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows)
    (apps : List (Application ℚ)) (checks : MixedInput.Checks)
    (arith : DistributionBranch.Arithmetic) (scalar : Scalar Native)
    (f : Kernel Native) (sums : Channel.Sums) (stream : Nat → UInt64)
    (cursor shots : Nat) (env : TrajectoryController.Entropy Native)
    (localIO : LocalIO H (2^body.n)) (encode : ℚ → ShotGate.Word) (inverse : ℚ → ℚ)
    (binding : Binding H (2^body.n) arith.backend)
    (v : Option (V (2^body.n) ℚ))
    (converted : MixedInput.prepare (DistributionArray.mixedState rn r cast xs body.n) apps checks =
      .ok (v,apps))
    (frame : GpuShotRestore.Frame (2^body.n) ℚ H)
    (ready : GpuShotRestore.setup (binding.ports binding.runtime binding.initial)
      (NativeShotRestore.snapshot (start (snapshot body.gates matrix v apps))) apps shots
      (stream cursor) = .ok frame) :=
  let gpu := shotBackend arith.backend
  let req := snapshot body.gates matrix v apps
  let tape := commands req apps
  let ports := fun work => routed body.gates tape binding work localIO encode inverse
  let allocation : GatePlan.Body → List (Application ℚ) → Prepare (2^body.n) ℚ Native :=
    fun _ ys _ count row _ =>
      (GpuShotRestore.setup (binding.ports binding.runtime binding.initial)
        (NativeShotRestore.snapshot row) ys count (stream cursor)).map fun u => ((ports u).2.2.2,u.live)
  have same : allocation body apps (backend gpu) shots (start req)
      (orderedPlan embed req (fun i => apps[i]?)) = .ok ((ports frame).2.2.2,frame.live) := by
    unfold allocation
    rw [ready]; rfl
  And.intro (And.intro converted same)
    (owned_mixed body matrix a op (ports frame).1 h m bits math payload methods scanned built abi q
      small rn r cast xs apps checks arith scalar (ports frame).2.1 (ports frame).2.2.1 f sums allocation
      stream cursor shots env)

theorem reset_launch (gpu : GpuTrajectorySeeded.Backend) (gs : List Source) (tape : List (Command n))
    (w : Binding H n gpu) (frame : GpuShotRestore.Frame n ℚ H) (localIO : LocalIO H n) (cast : ℚ → ShotGate.Word)
    (inverse : ℚ → ℚ) (x : Frame n ℚ) :
    (routed gs tape w frame localIO cast inverse).2.2.2.launch x =
      ((w.ports w.runtime w.initial).launch x.1.1.shot
        (slotsAt (shotBackend gpu) gs (workspace w frame gs) tape
          ⟨x.1.1.shot,0⟩).current (NativeShotRestore.width gpu n)).mapError resetFault := rfl

#print axioms reached_pair
#print axioms reset_launch
#print axioms acquired
#print axioms next_reset
#print axioms channel_pair
end DistributionRows
