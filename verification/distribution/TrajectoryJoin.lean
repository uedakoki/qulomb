import TrajectoryBatch
import HostDraw

namespace DistributionTrajectory
open TrajectoryBatch CpuShotContract NativeCommit TrajectoryTerminal
open QuriTrajectoryBridge (Application invoke counts)
open GpuTrajectorySeeded (sourceDraw specifiedDraw ticks source_draw_eq consecutive_ticks)
variable {F E : Type} {n : Nat} (a : Actions n F E) (b : Backend) (v : V n F)

-- Invert the actual controller. No earlier keys, failing site or successful
-- prefix is supplied, even when the same operation occurs more than once.
theorem operator_stop (ops : List (Op n F)) (x y : Frame n F) (e : E)
    (stop : schedule a b ops x = (.error e,y)) :
    ∃ front op tail mid, ops = front ++ op :: tail ∧
      schedule a b front x = (.ok (),mid) ∧ execute a b op mid = (.error e,y) := by
  induction ops generalizing x with
  | nil => cases stop
  | cons op rest ih =>
    rcases h : execute a b op x with ⟨r,z⟩
    cases r with
    | error err =>
      simp only [schedule,chain,h,Prod.mk.injEq,Except.error.injEq] at stop
      exact ⟨[],op,rest,x,rfl,rfl,by rw [h,stop.1,stop.2]⟩
    | ok u =>
      obtain ⟨front,bad,tail,mid,eq,prior,failed⟩ :=
        ih z (by simpa only [schedule,chain,h] using stop)
      exact ⟨op::front,bad,tail,mid,by rw [eq]; rfl,by simp [schedule,chain,h,prior],failed⟩

theorem shot_stop (ops : List (Op n F)) (x y : Frame n F) (rows : Rows) (e : E)
    (stop : shot (steps a b v ops) x = (.error e,y)) : Failure a b v x rows e ops y := by
  cases init : a.launch x with
  | error err =>
    simp only [shot,chain,steps,init,Prod.mk.injEq,Except.error.injEq] at stop
    rw [← stop.1,← stop.2]
    exact .reset init
  | ok u =>
    let z : Frame n F := ((⟨x.1.1.shot,0⟩,v),x.2)
    have reset : (steps a b v ops).reset x = (.ok (),z) := by
      simp [steps,init,z,TrajectoryController.reset_exact]
    rcases h : schedule a b ops z with ⟨r,mid⟩
    cases r with
    | error err =>
      simp only [shot,chain,reset,show (steps a b v ops).schedule z = _ from h,
        Prod.mk.injEq,Except.error.injEq] at stop
      obtain ⟨front,bad,tail,atOp,eq,prior,failed⟩ := operator_stop a b ops z mid err h
      rw [eq,← stop.1,← stop.2]
      exact .operator init prior failed
    | ok =>
      rw [terminal_reads_committed_frame _ _ _ _ reset h] at stop
      exact .terminal init h stop

theorem first (ops : List (Op n F)) (x y : Frame n F) (rows : Rows) (ids : List Nat)
    (e : E) (stop : run (steps a b v ops) x rows ids = (.error e,y)) :
    ∃ front index tail keys before collected, ids = front ++ index :: tail ∧
      keys.length = front.length ∧ successful (steps a b v ops) x rows keys before collected ∧
      Failure a b v before collected e ops y := by
  induction ids generalizing x rows with
  | nil => cases stop
  | cons i ids ih =>
    rw [run] at stop
    rcases h : shot (steps a b v ops) x with ⟨r,z⟩
    rw [h] at stop
    cases r with
    | error err =>
      cases stop
      exact ⟨[],i,ids,[],x,rows,rfl,rfl,⟨rfl,rfl⟩,shot_stop a b v _ _ _ _ _ h⟩
    | ok key =>
      dsimp only at stop
      cases ins : (steps a b v ops).insert rows key <;> rw [ins] at stop
      · cases stop
        exact ⟨[],i,ids,[],x,rows,rfl,rfl,⟨rfl,rfl⟩,.insert h ins⟩
      obtain ⟨front,index,tail,keys,before,collected,eq,len,prior,bad⟩ := ih z _ stop
      exact ⟨i::front,index,tail,key::keys,before,collected,by rw [eq]; rfl,
        by simp [len],⟨z,_,⟨h,ins⟩,prior⟩,bad⟩

-- Cursor accounting does not require agreement with ideal arithmetic.
theorem scheduled_cursor (ops : List (Op n F)) (x y : Frame n F)
    (ok : schedule a b ops x = (.ok (),y)) :
    y.2 = (ticks specifiedDraw (channels ops) x.2).2 := by
  induction ops generalizing x with
  | nil => cases ok; rfl
  | cons op rest ih =>
    rcases x with ⟨⟨site,s⟩,w⟩
    rcases h : execute a b op ((site,s),w) with ⟨r,z⟩
    cases r with
    | error => simp [schedule,chain,h] at ok
    | ok =>
      rw [ih z (by simpa only [schedule,chain,h] using ok)]
      cases op with
      | inl g =>
        simp only [execute] at h
        split at h <;> cases h
        rfl
      | inr ks =>
        simp only [execute] at h
        split at h
        · cases h
        split at h
        · cases h
        split at h
        · cases h
        cases h
        simp only [channels,ticks,source_draw_eq]

theorem completed_cursor (ops : List (Op n F)) (x y : Frame n F) (keys : List Nat)
    (rows result : Rows) (prior : successful (steps a b v ops) x rows keys y result) :
    y.2 = (ticks specifiedDraw (keys.length * (channels ops + 1)) x.2).2 := by
  induction keys generalizing x rows with
  | nil => rw [← prior.1]; simp [ticks]
  | cons k ks ih =>
    obtain ⟨next,updated,⟨done,_⟩,tail⟩ := prior
    have one : next.2 = (tape ops x.2).2 := by
      cases init : a.launch x with
      | error => simp [shot,chain,steps,init] at done
      | ok u =>
        let z : Frame n F := ((⟨x.1.1.shot,0⟩,v),x.2)
        have reset : (steps a b v ops).reset x = (.ok (),z) := by
          simp [steps,init,z,TrajectoryController.reset_exact]
        rcases h : schedule a b ops z with ⟨r,mid⟩
        cases r with
        | error => simp [shot,chain,reset,show (steps a b v ops).schedule z = _ from h] at done
        | ok =>
          rw [terminal_reads_committed_frame _ _ _ _ reset h] at done
          have cursor := scheduled_cursor a b ops z mid h
          unfold tape
          rw [consecutive_ticks]
          rcases mid with ⟨⟨site,s⟩,w⟩
          simp only [steps] at done
          split at done
          · cases done
          split at done <;> cases done
          simp only [ticks,source_draw_eq,show w = _ from cursor,z]
    rw [ih next updated tail,one,List.length_cons,Nat.succ_mul,Nat.add_comm (ks.length * _),consecutive_ticks]
    rfl

variable [Field F] [LinearOrder F]
def Trace (embed : Embed n F) (prepare : Prepare n F E)
    (r : Request n F) (apps : List (Application F)) (stream : Nat → UInt64)
    (cursor shots : Nat) (out : Nat × Except E QuriTrajectoryBridge.Counts) : Prop :=
    let ops := orderedPlan embed r (fun i => apps[i]?)
    let seed := (stream cursor).toBitVec
    if shots = 0 then out = (cursor,.ok (counts []))
    else match prepare b shots (start r) ops with
    | .error e => out = (cursor+1,.error e)
    | .ok (actions,dirty) => match actions.afterSeed with
      | .error e => out = (cursor+1,.error e)
      | .ok () =>
        let p := steps actions b (start r) ops
        let x : Frame n F := ((⟨0,0⟩,dirty),seed)
        let result := run p x [] (List.range shots)
        match result.1 with
        | .error e =>
          out = (cursor+1,.error e) ∧
          ∃ front i tail keys before collected, List.range shots = front ++ i :: tail ∧
            keys.length = front.length ∧ successful p x [] keys before collected ∧
            before.2 = (ticks specifiedDraw (front.length * (channels ops+1)) seed).2 ∧
            Failure actions b (start r) before collected e ops result.2
        | .ok rows =>
          out = (cursor+1,.ok (counts rows)) ∧
          result.2.2 = (ticks specifiedDraw (shots * (channels ops+1)) seed).2 ∧
          ∃ keys, keys.length = shots ∧ successful p x [] keys result.2 rows ∧ totalRows rows = shots ∧
            (∀ k, countAt k rows = keys.count k) ∧
            (Local actions ops → History ops (start r) seed keys result.2.2)

theorem public_run (embed : Embed n F) (prepare : Prepare n F E)
    (r : Request n F) (apps : List (Application F)) (stream : Nat → UInt64)
    (cursor shots : Nat) (env : TrajectoryController.Entropy E) :
    let out := invoke shots cursor stream (.ok (r,apps)) (dispatch embed prepare b env)
    Trace b embed prepare r apps stream cursor shots out := by
  intro out
  unfold Trace
  intro ops seed
  split
  next zero => subst shots; exact QuriTrajectoryBridge.zero_bypasses _ _ _ _
  next pos =>
    unfold out
    rw [QuriTrajectoryBridge.released_to_native _ _ pos]
    simp only [dispatch,native,pos,↓reduceIte]
    unfold ops
    cases prepare b shots (start r) (orderedPlan embed r (fun i => apps[i]?)) with
    | error => rfl
    | ok pair =>
      obtain ⟨actions,dirty⟩ := pair
      simp only [TrajectoryController.supplied]
      cases actions.afterSeed with
      | error => rfl
      | ok =>
        simp only [Except.bind]
        let x : Frame n F := ((⟨0,0⟩,dirty),seed)
        rcases done : run (steps actions b (start r) ops) x [] (List.range shots) with ⟨answer,y⟩
        cases answer with
        | error e =>
          obtain ⟨front,i,tail,keys,before,collected,eq,len,prior,bad⟩ :=
            first actions b (start r) ops x y [] _ e done
          have word := completed_cursor actions b (start r) ops x before keys [] collected prior
          rw [len] at word
          exact ⟨rfl,front,i,tail,keys,before,collected,eq,len,prior,word,bad⟩
        | ok rows =>
          obtain ⟨keys,len,record,_,_,total,freq⟩ := success_public_view_when_native_steps_match _
            (TrajectoryController.insert_exact b actions.overflow actions.reserve) _ _ _ _ done
          have word := completed_cursor actions b (start r) ops x y keys [] rows record
          rw [List.length_range] at len total
          rw [len] at word
          exact ⟨rfl,word,keys,len,record,total,freq,fun law => history (derived actions b (start r) law) record⟩

-- Specialize the read callback on a successful GPU submission/readback.
-- The tree is read from the exact committed site and both planes. Device
-- failures before or after the tick remain covered by the general controller.
structure Tree (n : Nat) (F E : Type) where
  read : Site → V n F → Nat → Nat
  cast : Nat → Nat
  mul : Nat → Nat → Nat
  sub : Nat → Nat → Nat
  depth : Nat
  invalid : E

def gpu (tree : Tree n F E) (site : Site) (s : V n F) (tick : Nat) : Except E Nat :=
  let read := tree.read site s
  let start := fun q => (NativeTrajectory.terminalStart tree.mul (tree.cast q) read).2
  let node := (FiniteTree.walk read tree.sub start tick tree.depth).1
  let key := if read 1 = 0 then 2^tree.depth else NativeTrajectory.terminalKey node (2^tree.depth)
  if key < 2^tree.depth then .ok key else .error tree.invalid

omit [Field F] [LinearOrder F] in
theorem gpu_terminal (tree : Tree n F E) (ops : List (Op n F)) (x : Frame n F) :
    let attached := {a with read := gpu tree}
    let stages := steps attached b v ops
    let frame := stages.schedule x
    let site := frame.2.1.1
    let s := frame.2.1.2
    let read := tree.read site s
    let word := (ticks specifiedDraw (channels ops) x.2).2
    let next := specifiedDraw word
    let node := (FiniteTree.walk read tree.sub (fun q => tree.mul (tree.cast q) (read 1))
      next.1 tree.depth).1
    frame.1 = .ok () →
      match a.checkTerminal site s with
      | .error e => stages.terminal frame.2 = (.error e,frame.2)
      | .ok () =>
        let answer := stages.terminal frame.2
        answer.2.2 = next.2 ∧ answer.1 =
          (if read 1 = 0 then .error tree.invalid else .ok (node-2^tree.depth)) := by
  intro attached stages frame site s read word next node done
  have cursor : frame.2.2 = word := scheduled_cursor attached b ops x frame.2
    (Prod.ext done rfl)
  have step := CursorLaw.gpu_call tree.cast read tree.mul tree.sub tree.depth word
  have exactRead : gpu tree site s (sourceDraw word).1 =
      (if read 1 = 0 then .error tree.invalid else .ok (node-2^tree.depth)) := by
    let toReply : Option Nat → Except E Nat := fun k => k.elim (.error tree.invalid) Except.ok
    have selected := congrArg (fun z => toReply z.1) step
    simp only [NativeHost.gpu] at selected
    unfold gpu
    dsimp only
    dsimp only [next,node,read] at *
    split <;> split at selected <;> split at selected <;> simp_all [toReply]
  change (match a.checkTerminal site s with
    | .error e => stages.terminal ((site,s),frame.2.2) = (.error e,(site,s),frame.2.2)
    | .ok () => _)
  cases h : a.checkTerminal site s with
  | error => simp only [stages,steps,attached,h]
  | ok =>
    have eq : frame.2 = ((site,s),word) := Prod.ext rfl cursor
    rw [eq]
    simp only [stages,steps,attached,h,exactRead]
    by_cases zero : read 1 = 0 <;> simp [zero,source_draw_eq,next]

#print axioms first
#print axioms completed_cursor
#print axioms gpu_terminal
#print axioms public_run
end DistributionTrajectory

namespace DistributionBranch
open NativeCpuKrausWeight CpuGrid GpuTrajectorySeeded HostScan
open TrajectoryBatch (Actions Site V)
variable {n : Nat} {E : Type}

structure Arithmetic where
  backend : Backend
  round : Int → Int
  mul : Nat → Nat → Nat
  code : Rat → Nat

def scan (a : Arithmetic) : Scan :=
  match a.backend with
  | .metal => ⟨true,fun x y => (a.round (↑x + ↑y)).toNat⟩
  | .cuda => ⟨false,subtract a.round⟩

def total (a : Arithmetic) (ws : List Nat) :=
  match a.backend with
  | .metal => ws.foldl (scan a).op 0
  | .cuda => (reduce a.round (ws.map term)).toNat

def index (a : Arithmetic) (ws : List Nat) (tick : Nat) :=
  HostScan.first (scan a) (a.mul tick (total a ws)) 0 ws <|> CursorLaw.lastPositive ws

def device (a : Arithmetic) : NativeCommit.Backend :=
  match a.backend with | .metal => .metal | .cuda => .cuda

def bind (a : Arithmetic) (calls : Actions n Rat E) (zero bad : E) : Actions n Rat E :=
  {calls with
    preview := fun site ks v => (calls.preview site ks v).bind fun weights =>
      if total a (weights.map a.code) = 0 then .error zero else .ok weights
    select := fun _ ks weights tick => match index a (weights.map a.code) tick with
      | none => .error bad
      | some j => if h : j < ks.length then .ok ⟨j,h⟩ else .error bad}

-- The measured preview determines whether this occurrence even issues a tick.
theorem branch (a : Arithmetic) (calls : Actions n Rat E) (zero bad : E)
    (site : Site) (ks : List (TrajectorySpec.Matrix n Rat)) (v : V n Rat) (seed : Word) :
    let x := ((site,v),seed)
    let out := TrajectoryBatch.execute (bind a calls zero bad) (device a) (.inr ks) x
    match calls.preview site ks v with
    | .error e => out = (.error e,x)
    | .ok weights =>
      let ws := weights.map a.code
      let pick := NativeHost.select (scan a).metal a.round a.mul ws seed
      out.2.2 = pick.2 ∧
      if total a ws = 0 then out = (.error zero,x)
      else match pick.1 with
      | none => out.1 = .error bad
      | some j => if h : j < ks.length then
          match calls.collapse site ks[j] v weights j with
          | .error e => out.1 = .error e
          | .ok s => out.1 = .ok () ∧ out.2.1.2 = s
        else out.1 = .error bad := by
  intro x out
  cases prev : calls.preview site ks v with
  | error => simp [out,x,TrajectoryBatch.execute,bind,prev,Except.bind]
  | ok weights =>
    let ws := weights.map a.code
    have same : NativeHost.select (scan a).metal a.round a.mul ws seed =
        if total a ws = 0 then (none,seed)
        else (index a ws (specifiedDraw seed).1,(specifiedDraw seed).2) := by
      cases a with
      | mk backend r times code =>
        cases backend <;> exact CursorLaw.measurement_call _ _ _ _ _
    dsimp only
    rw [same]
    unfold ws
    by_cases empty : total a (weights.map a.code) = 0
    · simp [out,x,TrajectoryBatch.execute,bind,prev,Except.bind,empty]
    simp only [out,x,TrajectoryBatch.execute,bind,prev,Except.bind,ite_eq_right empty,source_draw_eq]
    cases index a (weights.map a.code) (specifiedDraw seed).1 with
    | none => exact ⟨rfl,rfl⟩
    | some j =>
      by_cases valid : j < ks.length
      · simp only [dite_eq_left valid]
        cases calls.collapse site ks[j] v weights j with
        | error => exact ⟨rfl,rfl⟩
        | ok s => exact ⟨rfl,rfl,funext fun i => TrajectoryBatch.paired (device a) (v i) (s i)⟩
      · simp [valid]

-- This is a finite-grid frequency bound. It makes no IID assumption about
-- successive calls and does not identify the finite grid with the ideal law.
theorem frequency (a : Arithmetic) (weights : List Rat) (pre post : List Bin) (cell : Bin)
    (aligned : weights.map a.code = (pre ++ cell::post).map Bin.stored)
    {unit e : Nat} (positive : 0 < unit) (whole : mass (pre ++ cell::post) = 2^53 * unit)
    (issued : total a (weights.map a.code) ≠ 0)
    (product : ∀ q < 2^53, MidFloat.distance (a.mul q (total a (weights.map a.code))) (q*unit) ≤ e)
    (localOps : ∀ q < 2^53, Local (scan a) (a.mul q (total a (weights.map a.code))) 0
      (pre ++ cell::post)) :
    let ws := weights.map a.code
    let count := MidSamplingLaw.gridCount (2^53) (fun q =>
      decide ((if total a ws = 0 then none else index a ws q) = some pre.length))
    let u := e + budget pre + cost cell
    let v := e + budget (pre ++ cell::post)
    count * unit < cell.ideal + 2*u + v + 2*unit ∧ cell.ideal < count * unit + 2*u + unit := by
  simp only [ite_eq_right issued,index]
  have bound := HostScan.frequency (scan a) pre post cell
    (CursorLaw.lastPositive (weights.map a.code)) positive whole
    (fun q => a.mul q (total a (weights.map a.code))) product localOps
  rw [← aligned] at bound
  exact bound

#print axioms branch
#print axioms frequency
end DistributionBranch
