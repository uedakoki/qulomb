import TrajectoryController
import GpuDensityExecution
import TrajectorySpec
import NativeCommit
import GpuTrajectorySeeded
import CpuShotController
import QuriTrajectoryBridge

namespace TrajectoryBatch
open CpuShotContract TrajectoryTerminal NativeCommit
open QuriTrajectoryBridge (invoke counts Dispatch Application)
open GpuTrajectorySeeded (sourceDraw specifiedDraw ticks)

variable {n : Nat} {E : Type}
abbrev V (n : Nat) (F : Type) := TrajectorySpec.State n F
abbrev Op (n : Nat) (F : Type) := TrajectorySpec.Operation n F
-- Zero-based coordinates in the current call. Equal matrices and equal
-- states can have different launch outcomes at different occurrences.
structure Site where
  shot : Nat
  op : Nat
  deriving DecidableEq

abbrev Frame (n : Nat) (F : Type) := (Site × V n F) × Word

variable {F : Type} [Field F] [LinearOrder F]

def fraction (tick : Nat) : F := (tick : F) / 2^53

def channels : List (Op n F) → Nat
  | [] => 0
  | .inl _ :: rest => channels rest
  | .inr _ :: rest => channels rest + 1

-- Values before normalization and the selected index are local obligations.
-- In particular the next operation must read the projected live pair.
inductive Path (b : Backend) : List (Op n F) → (V n F × Word) → (V n F × Word) → Prop where
  | done (s) : Path b [] s s
  | gate {u rest v w out} (tail : Path b rest (TrajectorySpec.act u v, w) out) :
      Path b (.inl u :: rest) (v,w) out
  | channel {ks : List (TrajectorySpec.Matrix n F)} {rest v w out}
      (j : Fin ks.length) (scale : F)
      (picked : TrajectorySpec.pick (TrajectorySpec.weights ks v)
        (fraction (sourceDraw w).1) j.val)
      (positive : 0 < scale) (unit : TrajectorySpec.mass (TrajectorySpec.act ks[j] v)*scale^2 = 1)
      (tail : Path b rest ((fun i => live b (v i)
        (TrajectorySpec.scale scale (TrajectorySpec.act ks[j] v) i)), (sourceDraw w).2) out) :
      Path b (.inr ks :: rest) (v,w) out

theorem paired {B : Type} (b : Backend) (old fresh : B × B) : live b old fresh = fresh := by
  cases b <;> rfl

theorem path_spec {b : Backend} {ops : List (Op n F)} {start finish : (V n F × Word)}
    (path : Path b ops start finish) (suffix : List F) :
    let tape := ticks specifiedDraw (channels ops) start.2
    finish.2 = tape.2 ∧ TrajectorySpec.Run ops
      (tape.1.map fraction ++ suffix, start.1) (suffix, finish.1) := by
  induction path with
  | done => exact ⟨rfl, .done _⟩
  | gate tail ih => exact ⟨ih.1, .next (.gate _ _ _) ih.2⟩
  | channel j s pick pos unit tail ih =>
    simp only [channels, ticks, List.map_cons, List.cons_append]
    simp only [paired, GpuTrajectorySeeded.source_draw_eq] at ih pick
    exact ⟨ih.1, .next (.channel _ _ _ _ j s pick pos unit) ih.2⟩

-- Backends supply reached leaf observations, never a schedule, histogram or
-- public verdict. Preview failure precedes the draw, collapse failure follows it.
structure Actions (n : Nat) (F E : Type) where
  afterSeed : Except E Unit
  launch : Frame n F → Except E Unit
  gate : Site → TrajectorySpec.Matrix n F → V n F → Except E (V n F)
  preview : Site → List (TrajectorySpec.Matrix n F) → V n F → Except E (List F)
  select : Site → (ks : List (TrajectorySpec.Matrix n F)) → List F → Nat → Except E (Fin ks.length)
  collapse : Site → TrajectorySpec.Matrix n F → V n F → List F → Nat → Except E (V n F)
  checkTerminal : Site → V n F → Except E Unit
  read : Site → V n F → Nat → Except E Nat
  overflow : E
  reserve : Rows → Except E Unit

variable (a : Actions n F E)

def execute (b : Backend) (op : Op n F) : Stage (Frame n F) Unit E := fun ((site,v),w) =>
  match op with
  | .inl g => match a.gate site g v with
    | .error e => (.error e,(site,v),w)
    | .ok out => (.ok (), (⟨site.shot,site.op+1⟩,out),w)
  | .inr ks => match a.preview site ks v with
    | .error e => (.error e,(site,v),w)
    | .ok weights =>
      let (tick,next) := sourceDraw w
      match a.select site ks weights tick with
      | .error e => (.error e,(site,v),next)
      | .ok j => match a.collapse site ks[j] v weights j.val with
        | .error e => (.error e,(site,v),next)
        | .ok out => (.ok (), (⟨site.shot,site.op+1⟩,fun i => live b (v i) (out i)),next)

def schedule (b : Backend) : List (Op n F) → Stage (Frame n F) Unit E
  | [] => fun x => (.ok (),x)
  | op :: rest => chain (execute a b op) fun _ => schedule b rest

def steps (b : Backend) (v : V n F) (ops : List (Op n F)) : RequestSteps (Site × V n F) E where
  reset := fun x => match a.launch x with
    | .error e => (.error e,x)
    | .ok _ => (.ok (), (⟨x.1.1.shot,0⟩,TrajectoryController.restore b v x.1.2),x.2)
  schedule := schedule a b ops
  terminal := fun ((site,s),w) => match a.checkTerminal site s with
    | .error e => (.error e,(site,s),w)
    | .ok _ => match a.read site s (sourceDraw w).1 with
      | .error e => (.error e,(site,s),(sourceDraw w).2)
      | .ok key => (.ok key,(⟨site.shot+1,0⟩,s),(sourceDraw w).2)
  insert := TrajectoryController.insert b a.overflow a.reserve

-- Only the action at this occurrence and the terminal comparison remain.
structure Local (ops : List (Op n F)) : Prop where
  gate : ∀ site g, Sum.inl g ∈ ops → ∀ v out, a.gate site g v = .ok out → out = TrajectorySpec.act g v
  choose : ∀ site ks, Sum.inr ks ∈ ops → ∀ v weights w j, a.preview site ks v = .ok weights →
    a.select site ks weights (sourceDraw w).1 = .ok j →
    TrajectorySpec.pick (TrajectorySpec.weights ks v) (fraction (sourceDraw w).1) j.val
  localStep : ∀ site ks, Sum.inr ks ∈ ops → ∀ v weights (j : Fin ks.length) out,
    a.preview site ks v = .ok weights → a.collapse site ks[j] v weights j.val = .ok out → ∃ s : F,
      0 < s ∧ TrajectorySpec.mass (TrajectorySpec.act ks[j] v)*s^2 = 1 ∧
      out = TrajectorySpec.scale s (TrajectorySpec.act ks[j] v)
  terminal : ∀ site v w key, a.checkTerminal site v = .ok () → a.read site v (sourceDraw w).1 = .ok key →
    ∃ i : Fin n, i.val = key ∧ TrajectorySpec.terminal v (fraction (sourceDraw w).1) i

theorem scheduled {b : Backend} {ops : List (Op n F)} (law : Local a ops)
    (xs : List (Op n F)) (sub : xs ⊆ ops) (x y : Frame n F)
    (done : schedule a b xs x = (.ok (),y)) : Path b xs (x.1.2,x.2) (y.1.2,y.2) := by
  induction xs generalizing x with
  | nil => have eq := (Prod.mk.inj done).2; subst y; exact .done _
  | cons op rest ih =>
    have tail := ih (fun _ h => sub (List.mem_cons_of_mem _ h))
    have mem := sub (List.mem_cons_self (a := op) (l := rest))
    obtain ⟨⟨site,v⟩,w⟩ := x
    cases op with
    | inl g =>
      cases h : a.gate site g v with
      | error e => simp [schedule, chain, execute, h] at done
      | ok out =>
        apply Path.gate
        rw [← law.gate site g mem v out h]
        exact tail _ (by simpa [schedule, chain, execute, h] using done)
    | inr ks =>
      cases p : a.preview site ks v with
      | error e => simp [schedule, chain, execute, p] at done
      | ok weights =>
        cases h : a.select site ks weights (sourceDraw w).1 with
        | error e => simp [schedule, chain, execute, p, h] at done
        | ok j =>
          cases c : a.collapse site ks[j] v weights j.val with
          | error e => simp only [schedule, chain, execute, p, h, c] at done; cases done
          | ok result =>
            have pick := law.choose site ks mem v weights w j p h
            obtain ⟨s,pos,unit,rfl⟩ := law.localStep site ks mem v weights j result p c
            exact .channel j s pick pos unit
              (tail _ (by simpa only [schedule, chain, execute, p, h, c] using done))

omit [Field F] [LinearOrder F] in
theorem first_operator_error (b : Backend) (front tail : List (Op n F)) (bad : Op n F)
    (x before reached : Frame n F) (e : E)
    (prefixOk : schedule a b front x = (.ok (),before))
    (failed : execute a b bad before = (.error e,reached)) :
    schedule a b (front ++ bad :: tail) x = (.error e,reached) := by
  induction front generalizing x with
  | nil =>
    have eq := (Prod.mk.inj prefixOk).2
    subst x
    simp [schedule, chain, failed]
  | cons op rest ih =>
    rcases h : execute a b op x with ⟨r,mid⟩
    cases r with
    | error err => simp [schedule, chain, h] at prefixOk
    | ok u => simpa [schedule, chain, h] using ih mid (by simpa [schedule, chain, h] using prefixOk)

-- The first failing operator is reached from this shot's restored input.
-- No later gate, terminal read or insertion is evaluated.
omit [Field F] [LinearOrder F] in
theorem operator_failure (b : Backend) (v : V n F) (x mid reached : Frame n F)
    (front tail : List (Op n F)) (bad : Op n F) (e : E)
    (launch : a.launch x = .ok ())
    (prior : schedule a b front ((⟨x.1.1.shot,0⟩,v),x.2) = (.ok (),mid))
    (failed : execute a b bad mid = (.error e,reached)) :
    shot (steps a b v (front ++ bad :: tail)) x = (.error e,reached) := by
  have stopped := first_operator_error a b front tail bad _ mid reached e prior failed
  simp only [shot, chain, steps, launch, TrajectoryController.reset_exact, stopped]

omit [Field F] [LinearOrder F] in
theorem draw_boundary (site : Site) (b : Backend) (ks : List (TrajectorySpec.Matrix n F))
    (v : V n F) (w : Word) (e : E) :
    (a.preview site ks v = .error e → execute a b (.inr ks) ((site,v),w) = (.error e,(site,v),w)) ∧
    (∀ weights, a.preview site ks v = .ok weights →
      (a.select site ks weights (sourceDraw w).1 = .error e ∨
        ∃ j, a.select site ks weights (sourceDraw w).1 = .ok j ∧
          a.collapse site ks[j] v weights j.val = .error e) →
      execute a b (.inr ks) ((site,v),w) = (.error e,(site,v),(specifiedDraw w).2)) := by
  constructor
  · intro h; simp [execute,h]
  · rintro weights h (bad | ⟨j,chosen,bad⟩)
    · simp only [execute,h,bad]; rw [GpuTrajectorySeeded.source_draw_eq]
    · simp only [execute,h,chosen,bad]; rw [GpuTrajectorySeeded.source_draw_eq]

-- Local successful ports, with no premise on whole-shot keys or counts.
structure Ports (b : Backend) (ops : List (Op n F)) (initial : V n F)
    (p : RequestSteps (Site × V n F) E) : Prop where
  reset : ∀ x y, p.reset x = (.ok (), y) → y = ((⟨x.1.1.shot,0⟩,initial), x.2)
  schedule : ∀ x y, p.schedule x = (.ok (), y) → Path b ops (x.1.2,x.2) (y.1.2,y.2)
  terminal : ∀ x k y, p.terminal x = (.ok k, y) →
    y.2 = (sourceDraw x.2).2 ∧ ∃ i : Fin n, i.val = k ∧
      TrajectorySpec.terminal x.1.2 (fraction (sourceDraw x.2).1) i
  insert : ∀ rows key updated, p.insert rows key = .ok updated → updated = addRow key rows

theorem derived (b : Backend) (v : V n F) {ops : List (Op n F)} (law : Local a ops) :
    Ports b ops v (steps a b v ops) where
  reset := by
    intro x y ok
    cases h : a.launch x <;> simp [steps, h, TrajectoryController.reset_exact] at ok
    exact ok.symm
  schedule := scheduled a law ops (by exact List.Subset.refl _)
  terminal := by
    rintro ⟨⟨site,s⟩,w⟩ k y ok
    cases h : a.checkTerminal site s with
    | error e => simp [steps, h] at ok
    | ok u =>
      cases u
      cases read : a.read site s (sourceDraw w).1 with
      | error e => simp [steps,h,read] at ok
      | ok key =>
        simp [steps,h,read] at ok
        obtain ⟨rfl,rfl⟩ := ok
        exact ⟨rfl, law.terminal site s w key h read⟩
  insert := TrajectoryController.insert_exact b a.overflow a.reserve

variable {b : Backend} {ops : List (Op n F)} {initial : V n F} {p : RequestSteps (Site × V n F) E}

def tape (ops : List (Op n F)) (w : Word) := ticks specifiedDraw (channels ops + 1) w

theorem one (ports : Ports b ops initial p) {x y : Frame n F} {k : Nat}
    (ok : shot p x = (.ok k, y)) :
    y.2 = (tape ops x.2).2 ∧ ∃ i : Fin n, i.val = k ∧
      TrajectorySpec.shot ops initial ((tape ops x.2).1.map fraction) i := by
  obtain ⟨r, ready, hr⟩ := Prod.exists.mp (show ∃ z, p.reset x = z from ⟨_, rfl⟩)
  cases r with
  | error e => simp [shot, chain, hr] at ok
  | ok u =>
    cases u
    obtain ⟨s, last, hs⟩ := Prod.exists.mp (show ∃ z, p.schedule ready = z from ⟨_, rfl⟩)
    cases s with
    | error e => simp [shot, chain, hr, hs] at ok
    | ok u =>
      cases u
      rw [terminal_reads_committed_frame p x ready last hr hs] at ok
      obtain ⟨cursor, i, key, born⟩ := ports.terminal _ _ _ ok
      rw [ports.reset _ _ hr] at hs
      obtain ⟨word, run⟩ := path_spec (ports.schedule _ _ hs) [fraction (sourceDraw last.2).1]
      change last.2 = (ticks specifiedDraw (channels ops) x.2).2 at word
      simp only [GpuTrajectorySeeded.source_draw_eq, word] at cursor born run
      unfold tape
      rw [GpuTrajectorySeeded.consecutive_ticks]
      simp only [ticks, List.map_append, List.map_cons, List.map_nil]
      exact ⟨cursor, i, key, last.1.2, _, run, born⟩

-- One window per shot, with the next word determined independently of the frame.
def History (ops : List (Op n F)) (initial : V n F) : Word → List Nat → Word → Prop
  | w, [], final => final = w
  | w, k :: ks, final =>
    (∃ i : Fin n, i.val = k ∧ TrajectorySpec.shot ops initial
      ((tape ops w).1.map fraction) i) ∧ History ops initial (tape ops w).2 ks final

theorem history (ports : Ports b ops initial p) {x y : Frame n F} {keys rows result}
    (record : successful p x rows keys y result) : History ops initial x.2 keys y.2 := by
  induction keys generalizing x rows with
  | nil => exact congrArg Prod.snd record.1.symm
  | cons k ks ih =>
    obtain ⟨next, updated, ⟨done, _⟩, tail⟩ := record
    obtain ⟨word, spec⟩ := one ports done
    exact ⟨spec, word ▸ ih tail⟩

theorem final_cursor {seed final : Word} {keys : List Nat}
    (h : History ops initial seed keys final) :
    final = (ticks specifiedDraw (keys.length * (channels ops + 1)) seed).2 := by
  induction keys generalizing seed with
  | nil => simpa [History, ticks] using h
  | cons k ks ih =>
    rw [List.length_cons, Nat.succ_mul, Nat.add_comm, GpuTrajectorySeeded.consecutive_ticks]
    exact ih h.2

-- A converted circuit/CQS starts at zero. A converted QSV supplies both
-- components, before any of its attached gates. Embedding uses the ordered
-- targets and matrices of this occurrence, including repeated applications.
structure Request (n : Nat) (F : Type) where
  vector : Option (V n F)
  gates : List (TrajectorySpec.Matrix n F)
  count : Nat

def start (r : Request n F) : V n F :=
  r.vector.getD (fun i => if i.val = 0 then (1,0) else (0,0))

abbrev Embed (n : Nat) (F : Type) := Application F → List (TrajectorySpec.Matrix n F)
abbrev Prepare (n : Nat) (F E : Type) :=
  Backend → Nat → V n F → List (Op n F) → Except E (Actions n F E × V n F)

variable (embed : Embed n F) (prepare : Prepare n F E) (r : Request n F)
  (apps : List (Application F)) (stream : Nat → UInt64) (cursor shots : Nat) (dirty : V n F)

def gateAt (r : Request n F) (i : Nat) (xs : List (Op n F)) :=
  xs ++ (r.gates[i]?.map Sum.inl).toList

def appendChannel (embed : Embed n F) (xs : List (Op n F)) (a : Application F) :=
  xs ++ [.inr (embed a)]

open GpuDensityExecution (visit placedSpec place)

open TrajectoryController (Entropy seeded)

-- A native caller may omit its seed. QURI passes Some even for default_rng(None).
-- Metal alone can still fail to allocate unitary scratch after seed selection.
def native (device : Backend) (env : Entropy E) (count : Nat) (seed : Option Word)
    (v : V n F) (plan : List (Op n F)) : Except E Rows × Word :=
  if count = 0 then (.ok [],env.nonce) else
  match prepare device count v plan with
  | .error e => (.error e,env.nonce)
  | .ok (actions, old) => seeded env seed fun word =>
    actions.afterSeed.bind fun _ =>
      (run (steps actions device v plan) ((⟨0,0⟩,old),word) [] (List.range count)).1

variable (device : Backend) (env : Entropy E)

omit [Field F] [LinearOrder F] in
theorem allocated (v : V n F) (plan : List (Op n F)) (positive : shots ≠ 0)
    (ready : prepare device shots v plan = .ok (a,dirty)) (after : a.afterSeed = .ok ())
    (ns : BitVec 128) (pid : BitVec 32) (nonce : Word) :
    let w := ns.setWidth 64 ^^^ (ns >>> 64).setWidth 64 ^^^ nonce.rotateLeft 17 ^^^ pid.setWidth 64
    native prepare device ⟨.ok ns,pid,nonce⟩ shots none v plan =
      ((run (steps a device v plan) ((⟨0,0⟩,dirty),w) [] (List.range shots)).1,
        nonce + 0x9e3779b97f4a7c15) := by
  simp only [native, positive, ↓reduceIte, ready, TrajectoryController.omitted, after, Except.bind]

omit [Field F] [LinearOrder F] in
theorem no_allocation (v : V n F) (plan : List (Op n F)) (seed : Option Word) (e : E) :
    native prepare device env 0 seed v plan = (.ok [],env.nonce) ∧
    (shots ≠ 0 → prepare device shots v plan = .error e →
      native prepare device env shots seed v plan = (.error e,env.nonce)) := by
  refine ⟨rfl, ?_⟩
  intro positive failed
  simp [native, positive, failed]

omit [Field F] [LinearOrder F] in
theorem seed_failure (v : V n F) (plan : List (Op n F)) (positive : shots ≠ 0)
    (ready : prepare device shots v plan = .ok (a,dirty)) (e : E) (pid : BitVec 32) (nonce : Word) :
    native prepare device ⟨.error e,pid,nonce⟩ shots none v plan = (.error e,nonce) ∧
    (∀ w, native prepare device ⟨.error e,pid,nonce⟩ shots (some w) v plan =
      (a.afterSeed.bind (fun _ => (run (steps a device v plan) ((⟨0,0⟩,dirty),w) [] (List.range shots)).1),
        nonce)) := by
  simp [native, positive, ready, TrajectoryController.clock_error, TrajectoryController.supplied]

def orderedPlan (request : Request n F) (get : Nat → Option (Application F)) : List (Op n F) :=
  let queue := ((List.range request.count).filterMap get).map fun a => (a.boundary, a)
  let scan := List.replicate (request.gates.length + 1) []
  visit (gateAt request) (appendChannel embed) scan 0 queue []

def dispatch : Dispatch F (Request n F) E := fun request count seed get =>
  let plan := orderedPlan embed request get
  (native prepare device env count (some seed.toBitVec) (start request) plan).1

-- Public None has already produced a raw word. Neither native setup failure
-- nor a later Metal scratch failure rolls the generator back.
omit [LinearOrder F] in
theorem setup_failure (positive : shots ≠ 0) (e : E)
    (failed : let plan := orderedPlan embed r (fun i => apps[i]?)
              prepare device shots (start r) plan = .error e ∨
                ∃ actions old, prepare device shots (start r) plan = .ok (actions,old) ∧
                  actions.afterSeed = .error e) :
    invoke shots cursor stream (.ok (r,apps)) (dispatch embed prepare device env) =
      (cursor+1, .error e) := by
  rw [QuriTrajectoryBridge.released_to_native _ _ positive]
  rcases failed with h | ⟨actions,old,h,bad⟩
  · simp [dispatch,native,positive,h,Except.map]
  · simp [dispatch,native,positive,h,TrajectoryController.supplied,bad,Except.bind,Except.map]

omit [Field F] [LinearOrder F] in
private theorem scan_length (groups : List (List (Application F))) (i : Nat)
    (queue : List (Nat × Application F)) (xs : List (Op n F)) :
    visit (gateAt r) (appendChannel embed) (List.replicate groups.length []) i queue xs =
    visit (gateAt r) (appendChannel embed) groups i queue xs := by
  induction groups generalizing i queue xs with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.length_cons, List.replicate_succ, visit, List.isEmpty_replicate,
      List.length_eq_zero_iff, List.isEmpty_iff, decide_eq_true_eq, ih]

structure Prepared (ops : List (Op n F)) (a : Actions n F E) : Prop where
  size : r.count = apps.length
  sorted : apps.Pairwise (fun a c => a.boundary ≤ c.boundary)
  within : ∀ app ∈ apps, app.boundary ≤ r.gates.length
  plan : orderedPlan embed r (fun i => apps[i]?) = ops
  ready : prepare device shots (start r) ops = .ok (a, dirty)
  after : a.afterSeed = .ok ()

omit [LinearOrder F] in
theorem ordered (h : Prepared embed prepare r apps shots dirty device ops a) :
    ∃ groups, groups.length = r.gates.length + 1 ∧
      place 0 groups = apps.map (fun a => (a.boundary,a)) ∧
      placedSpec (gateAt r) (appendChannel embed) groups 0 [] = ops := by
  obtain ⟨groups, len, placed⟩ := GpuShotRestore.admitted apps r.gates.length h.sorted h.within
  unfold GpuShotRestore.Placed at placed
  refine ⟨groups, len, placed, ?_⟩
  have plan := h.plan
  simp only [orderedPlan, h.size, List.filterMap_range_getElem?, ← len, scan_length,
    ← placed, GpuDensityExecution.placement_refines] at plan
  exact plan

omit [LinearOrder F] in
theorem linked (positive : shots ≠ 0) (h : Prepared embed prepare r apps shots dirty device ops a) :
    dispatch embed prepare device env r shots (stream cursor) (fun i => apps[i]?) =
      (run (steps a device (start r) ops) ((⟨0,0⟩,dirty), (stream cursor).toBitVec) [] (List.range shots)).1 := by
  simp only [dispatch, h.plan, native, positive, ↓reduceIte, h.ready,
    TrajectoryController.supplied, h.after, Except.bind]

theorem published (positive : shots ≠ 0) (law : Local a ops)
    (h : Prepared embed prepare r apps shots dirty device ops a)
    {rows finish} (ok : run (steps a device (start r) ops) ((⟨0,0⟩,dirty), (stream cursor).toBitVec) [] (List.range shots) =
      (.ok rows, finish)) :
    (∃ groups, groups.length = r.gates.length + 1 ∧
      place 0 groups = apps.map (fun a => (a.boundary,a)) ∧
      placedSpec (gateAt r) (appendChannel embed) groups 0 [] = ops) ∧
    ∃ keys, keys.length = shots ∧ History ops (start r) (stream cursor).toBitVec keys finish.2 ∧
      finish.2 = (ticks specifiedDraw (shots * (channels ops + 1)) (stream cursor).toBitVec).2 ∧
      rows.Pairwise (fun x y => x.1 < y.1) ∧ (∀ row ∈ rows, 0 < row.2) ∧
      totalRows rows = shots ∧ (∀ k, countAt k rows = keys.count k) ∧
      invoke shots cursor stream (.ok (r, apps)) (dispatch embed prepare device env) = (cursor+1, .ok (counts rows)) ∧
      (∀ k c, (k,c) ∈ rows → counts rows k = some c) := by
  have ports := derived a device (start r) law
  obtain ⟨keys,len,record,ord,pos,total,freq⟩ :=
    success_public_view_when_native_steps_match _ ports.insert _ _ _ _ ok
  rw [List.length_range] at len total
  have trace := history ports record
  have word := final_cursor trace
  rw [len] at word
  refine ⟨ordered a embed prepare r apps shots dirty device h, keys,len,trace,word,ord,pos,total,freq,?_,?_⟩
  · have link := linked a embed prepare r apps stream cursor shots dirty device env positive h
    rw [QuriTrajectoryBridge.released_to_native _ _ positive, link, ok]
    rfl
  · have unique : (rows.map Prod.fst).Nodup :=
      List.pairwise_map.mpr (ord.imp (fun h => Nat.ne_of_lt h))
    exact fun _ _ => QuriTrajectoryBridge.native_count_at rows unique

-- Each error witness names the first failed action on this same input.
inductive Failure (b : Backend) (v : V n F) (x : Frame n F) (rows : Rows) (e : E) :
    List (Op n F) → Frame n F → Prop where
  | reset {plan} (bad : a.launch x = .error e) : Failure b v x rows e plan x
  | operator {front tail op mid reached} (launch : a.launch x = .ok ())
      (prior : schedule a b front ((⟨x.1.1.shot,0⟩,v),x.2) = (.ok (),mid))
      (bad : execute a b op mid = (.error e,reached)) :
      Failure b v x rows e (front ++ op :: tail) reached
  | terminal {plan mid reached} (launch : a.launch x = .ok ())
      (prior : schedule a b plan ((⟨x.1.1.shot,0⟩,v),x.2) = (.ok (),mid))
      (bad : (steps a b v plan).terminal mid = (.error e,reached)) :
      Failure b v x rows e plan reached
  | insert {plan key reached} (done : shot (steps a b v plan) x = (.ok key,reached))
      (bad : TrajectoryController.insert b a.overflow a.reserve rows key = .error e) :
      Failure b v x rows e plan reached

omit [Field F] [LinearOrder F] in
theorem failed_step {v : V n F} {x reached : Frame n F} {rows : Rows} {e : E}
    (failure : Failure a b v x rows e ops reached) :
    shot (steps a b v ops) x = (.error e,reached) ∨
      ∃ k, shot (steps a b v ops) x = (.ok k,reached) ∧ (steps a b v ops).insert rows k = .error e := by
  cases failure with
  | reset bad => left; simp [shot, chain, steps, bad]
  | operator launch prior bad => exact .inl (operator_failure a b v x _ _ _ _ _ e launch prior bad)
  | terminal launch prior bad =>
    left
    rw [terminal_reads_committed_frame _ x ((⟨x.1.1.shot,0⟩,v),x.2) _
      (by simp [steps,launch,TrajectoryController.reset_exact]) prior]
    exact bad
  | insert done bad => exact .inr ⟨_,done,bad⟩

omit [LinearOrder F] in
theorem aborted (h : Prepared embed prepare r apps shots dirty device ops a)
    (front keys pending : List Nat) (failedId : Nat) (before reached : Frame n F)
    (collected : Rows) (e : E) (ids : List.range shots = front ++ failedId :: pending)
    (len : keys.length = front.length)
    (prior : successful (steps a device (start r) ops) ((⟨0,0⟩,dirty), (stream cursor).toBitVec) [] keys before collected)
    (failure : Failure a device (start r) before collected e ops reached)
    (next : Request n F) (more : List (Application F)) (m : Nat) (positive : m ≠ 0) :
    let result := invoke shots cursor stream (.ok (r, apps)) (dispatch embed prepare device env)
    result = (cursor+1, .error e) ∧
    invoke m result.1 stream (.ok (next, more)) (dispatch embed prepare device env) =
      (cursor+2, (dispatch embed prepare device env next m (stream (cursor+1)) (fun i => more[i]?)).map counts) := by
  have nonzero : shots ≠ 0 := by
    have size := congrArg List.length ids
    simp at size
    omega
  apply QuriTrajectoryBridge.failure_then_next _ _ _ nonzero positive
  have link := linked a embed prepare r apps stream cursor shots dirty device env nonzero h
  rw [link, ids, first_failure_after_prefix (steps a device (start r) ops) _ _ _ _ _ _ _ _ _ _ len prior (failed_step a failure)]

-- Two identical identity channels on |0⟩. Only the second preview of the
-- second shot fails. A different terminal error must never mask that failure.
namespace Repeated

private def app : Application ℚ := ⟨0,[0],[fun i j => if i = j then (1,0) else (0,0)]⟩
private def request : Request 2 ℚ := ⟨none,[],2⟩
private def embedId : Embed 2 ℚ := fun x => x.operators.map fun m i j => m i.val j.val
private def channel : Op 2 ℚ := .inr (embedId app)

private def actions : Actions 2 ℚ String where
  afterSeed := .ok ()
  launch := fun _ => .ok ()
  gate := fun _ _ v => .ok v
  preview := fun site _ _ => if site = ⟨1,1⟩ then .error "preview" else .ok [1]
  select := fun _ ks _ _ => match ks with
    | [] => .error "empty"
    | _ :: _ => .ok ⟨0, Nat.zero_lt_succ _⟩
  collapse := fun _ _ v _ _ => .ok v
  checkTerminal := fun site _ => if site.shot = 1 then .error "late" else .ok ()
  read := fun _ _ _ => .ok 0
  overflow := "overflow"
  reserve := fun _ => .ok ()

private def setup : Prepare 2 ℚ String := fun _ _ v _ => .ok (actions,v)
private def advance (w : Word) := (sourceDraw w).2

private theorem first_shot (w : Word) :
    let v := start request
    shot (steps actions .metal v [channel,channel]) ((⟨0,0⟩,v),w) =
      (.ok 0,(⟨1,0⟩,v),advance (advance (advance w))) := by
  simp only [shot, chain, steps, TrajectoryController.reset_exact]
  rfl

theorem second_preview (stream : Nat → UInt64) (env : Entropy String) :
    let call := dispatch embedId setup .metal env
    let input := Except.ok (ε := String) (request,[app,app])
    let result := invoke 3 0 stream input call
    result = (1,.error "preview") ∧
      invoke 1 result.1 stream input call =
        (2,(call request 1 (stream 1) (fun i => [app,app][i]?)).map counts) ∧
      invoke 1 result.1 stream input call = (2,.ok (counts [(0,1)])) := by
  let v := start request
  let w := (stream 0).toBitVec
  let w₃ := advance (advance (advance w))
  let before : Frame 2 ℚ := ((⟨1,0⟩,v),w₃)
  let reached : Frame 2 ℚ := ((⟨1,1⟩,v),advance w₃)
  have ready : Prepared embedId setup request [app,app] 3 v .metal [channel,channel] actions :=
    ⟨rfl, by simp [app], by simp [app,request], rfl, rfl, rfl⟩
  have prior : successful (steps actions .metal v [channel,channel]) ((⟨0,0⟩,v),w)
      [] [0] before [(0,1)] :=
    ⟨before,[(0,1)],⟨first_shot w,rfl⟩,rfl,rfl⟩
  have failure : Failure actions .metal v before [(0,1)] "preview" [channel,channel] reached :=
    .operator (front := [channel]) (tail := []) (op := channel) (mid := reached) rfl rfl rfl
  obtain ⟨failed,next⟩ := aborted actions embedId setup request [app,app] stream 0 3 v .metal env ready
    [0] [0] [2] 1 before reached [(0,1)] "preview" rfl rfl prior failure
    request [app,app] 1 (by decide)
  refine ⟨failed,next,?_⟩
  have again : Prepared embedId setup request [app,app] 1 v .metal [channel,channel] actions :=
    { ready with ready := rfl }
  rw [next, linked actions embedId setup request [app,app] stream 1 1 v .metal env
    (by decide) again, show List.range 1 = [0] from rfl, run, first_shot]
  rfl

end Repeated

run_cmd do
  for name in [``Repeated.second_preview, ``published, ``aborted, ``operator_failure, ``draw_boundary,
      ``allocated, ``no_allocation, ``seed_failure, ``setup_failure] do
    let extra := (← Lean.collectAxioms name).filter
      (fun a => !#[``propext, ``Classical.choice, ``Quot.sound].contains a)
    unless extra.isEmpty do Lean.throwError m!"unexpected axioms: {extra.toList}"

end TrajectoryBatch
