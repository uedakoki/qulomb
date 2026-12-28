import CpuOwner
import CpuShotControllerCheck
import CpuTrajectorySeeded
import QuriTrajectoryBridge
import NoiseAdmission
import NativeCpuTrajectory

namespace CpuNoisyPublic
open Aeneas Aeneas.Std Noise.simulator.density
open QuriTrajectoryBridge CpuShotContract CpuShotControllerCheck TrajectoryTerminal
open CpuTrajectorySeeded (callback channelCount)

variable {G V S E F : Type}

-- A live resolver occurrence, before the adapter's joint Pauli override.
structure Hit where
  owner : Nat
  resolved : List Nat
  arity : Nat
  pauliOrder : Option (List Nat)

def targets (h : Hit) : List Nat :=
  match h.pauliOrder with
  | some (q :: qs) => if 1 < h.arity then q :: qs else h.resolved
  | _ => h.resolved

def adapterTargets (h : Hit) : List Nat :=
  match h.pauliOrder with
  | some qs => Schedule.pauliTargets h.arity h.resolved qs
  | none => h.resolved

theorem ordered (h : Hit) : adapterTargets h = targets h := by
  cases h with
  | mk o r n p => cases p with
    | none => rfl
    | some qs => cases qs <;> simp [adapterTargets, targets, Schedule.pauliTargets]

abbrev Ops (V : Type) := List (Nat → Nat → V × V)
structure Occurrence (G : Type) where
  gateName : String
  gate : G
  depth : List Hit
  gateNoise : List Hit
  intervals : List Hit

def resolve (g : Occurrence G) : Schedule.GateStep G Hit :=
  ⟨g.depth, if g.gateName = "Identity" then none else some g.gate, g.gateNoise, g.intervals⟩

structure Circuit (G V : Type) where
  original : List (Occurrence G)
  trailing : List Hit
  matrices : Nat → Ops V

def Circuit.steps (c : Circuit G V) := c.original.map resolve

def rowsFor (c : Circuit G V) : List (Application V) :=
  let plan := (Schedule.plan 0 c.trailing c.steps).map fun (k,h) => (k,adapterTargets h,h.owner)
  (NoiseAdmission.nativePlacements plan c.matrices).map fun (k,qs,ms) => ⟨k,qs,ms⟩

-- Count retained gates independently on the original event stream. Every
-- depth/gate/interval hit survives, even when the source gate has no image.
def stamp (m : Nat → Ops V) (k : Nat) : List (G ⊕ Hit) → List (G ⊕ Application V)
  | [] => []
  | .inl g :: t => .inl g :: stamp m (k+1) t
  | .inr h :: t => .inr ⟨k,targets h,m h.owner⟩ :: stamp m k t

def trace (c : Circuit G V) := stamp c.matrices 0 (Schedule.source c.trailing c.steps)

theorem stamped (m : Nat → Ops V) (k : Nat) (xs : List (G ⊕ Hit)) :
    Schedule.lower k (stamp m k xs) =
      ((Schedule.lower k xs).1, (Schedule.lower k xs).2.map fun (b,h) =>
        (b, Application.mk b (targets h) (m h.owner))) := by
  induction xs generalizing k with
  | nil => rfl
  | cons x xs ih => cases x <;> simp [stamp, Schedule.lower, ih]

def converted (c : Circuit G V) :=
  c.original.filterMap fun g => if g.gateName = CpuOwner.omitted then none else some g.gate

theorem conversion (c : Circuit G V) : converted c = Schedule.native c.steps := by
  unfold converted Circuit.steps
  induction c.original with
  | nil => rfl
  | cons g gs ih =>
    by_cases h : g.gateName = "Identity" <;>
      simp [Schedule.native, resolve, CpuOwner.omitted, h, ← ih]

def copied (c : Circuit G V) :=
  (List.range (rowsFor c).length).filterMap (sourceApplication (materialize (rowsFor c)))

theorem copies (c : Circuit G V) : copied c = rowsFor c := by
  have entries : sourceApplication (rowsFor c) = fun i => (rowsFor c)[i]? :=
    funext (exact_application _)
  rw [copied, occurrence_targets, entries, List.filterMap_range_getElem?]

theorem operands (c : Circuit G V) :
    (converted c, (copied c).map fun a => (a.boundary,a)) = Schedule.lower 0 (trace c) := by
  simp only [copies, trace, stamped, Schedule.placement,
    conversion]
  simp [rowsFor, NoiseAdmission.nativePlacements, NoiseAdmission.sourceForward,
    Function.comp_def, ordered]

-- Use the ABI's admitted slice lengths and boundary widths only.
def listN {A : Type} (xs : List A) : Data.ListN.ListN A xs.length :=
  match xs with
  | [] => .nil
  | x :: rest => .cons x (listN rest)

def pack {A : Type} (xs : List A) (h : xs.length ≤ Usize.max) : Slice A :=
  ⟨xs.length,listN xs,h⟩

theorem unpack {A : Type} (xs : List A) (h : xs.length ≤ Usize.max) : (pack xs h).val = xs := by
  change (listN xs).toList = xs
  clear h
  induction xs with
  | nil => rfl
  | cons x xs ih => exact congrArg (List.cons x) ih

def boundary (a : Application V) : Usize :=
  ⟨BitVec.ofNat _ a.boundary⟩

structure Fits (c : Circuit G V) : Prop where
  gates : (converted c).length ≤ Usize.max
  apps : (copied c).length ≤ Usize.max
  indices : ∀ a ∈ copied c, a.boundary < 2 ^ UScalarTy.Usize.numBits

def reader : core.ops.function.Fn Unit (Application V) Usize :=
  ⟨⟨⟨fun _ a => .ok (boundary a)⟩,fun _ a => .ok (boundary a,())⟩,fun _ a => .ok (boundary a)⟩

def performer {A B : Type} (f : S → A → B × S) : core.ops.function.FnMut S A B :=
  ⟨⟨fun s a => .ok (f s a).1⟩,fun s a => .ok (f s a)⟩

def visible {A : Type} (r : core.result.Result A E × S) : Except E A × S :=
  match r with
  | (.Err e,s) => (.error e,s)
  | (.Ok a,s) => (.ok a,s)

def scheduled {B : Type} (c : Circuit G V)
    (act : CpuTrajectorySeeded.Callback G (Application V) S B E) (frame : S × Word) :=
  visible (Schedule.visit (callback act) frame (trace c))

theorem actualSchedule {B : Type} (c : Circuit G V) (fits : Fits c)
    (act : CpuTrajectorySeeded.Callback G (Application V) S B E) (frame : S × Word) :
    try_schedule reader (performer (callback act)) (pack (converted c) fits.gates)
      (pack (copied c) fits.apps) () frame ⦃ out => visible out = scheduled c act frame ⦄ := by
  have hg := congrArg Prod.fst (operands c)
  have ha := congrArg Prod.snd (operands c)
  have hb : (copied c).map (fun a => ((boundary a).val,a)) =
      (copied c).map (fun a => (a.boundary,a)) := by
    apply List.map_congr_left
    intro a h
    change ((BitVec.ofNat UScalarTy.Usize.numBits a.boundary).toNat,a) = _
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (fits.indices a h)]
  apply WP.spec_mono (Schedule.replayLower reader (performer (callback act)) boundary ()
    (fun _ => rfl) (callback act) (fun _ _ => rfl) _ _ frame (trace c)
    (by rw [unpack]; exact hg) (by rw [unpack,hb]; exact ha))
  intro out eq
  rw [eq]
  rfl

-- Reconstruct the event stream from the two delivered slices, testing the
-- channel boundary before consuming a gate, just as in try_schedule.
def merge (k : Nat) (gs : List G) (queue : List (Nat × Application V)) :
    List (G ⊕ Application V) :=
  match queue with
  | (b,a) :: rest =>
    if b = k then .inr a :: merge k gs rest
    else match gs with
      | [] => []
      | g :: tail => .inl g :: merge (k+1) tail ((b,a) :: rest)
  | [] => gs.map .inl
termination_by gs.length + queue.length

theorem merge_lower (k : Nat) (xs : List (G ⊕ Application V)) :
    merge k (Schedule.lower k xs).1 (Schedule.lower k xs).2 = xs := by
  induction xs generalizing k with
  | nil => rw [merge.eq_def]; rfl
  | cons x xs ih =>
    cases x with
    | inr a => simp only [Schedule.lower]; rw [merge.eq_def]; simp [ih]
    | inl g =>
      simp only [Schedule.lower]
      have next := ih (k+1)
      cases h : (Schedule.lower (k+1) xs).2 with
      | nil => rw [h,merge] at next; rw [merge]; simp [next]
      | cons a rest =>
        have lower := Schedule.lower_ge (k+1) xs a (by rw [h]; simp)
        have ne : a.1 ≠ k := by omega
        rw [h] at next
        rw [merge]
        simpa only [ne, ↓reduceIte, List.cons.injEq, true_and] using next

def delivered (c : Circuit G V) (apps : List (Application V)) :=
  merge 0 (converted c) (apps.map fun a => (a.boundary,a))

theorem delivered_trace (c : Circuit G V) : delivered c (copied c) = trace c := by
  unfold delivered
  have hg : converted c = (Schedule.lower 0 (trace c)).1 := congrArg Prod.fst (operands c)
  rw [hg]
  exact (congrArg (merge 0 _) (congrArg Prod.snd (operands c))).trans (merge_lower 0 _)

inductive Precision where | f32 | f64
abbrev Lanes (V : Type) := List (V × V)

inductive Factory (V : Type) where
  | circuit
  | circuitState
  | vector (values : Lanes V)

-- Per-operation interpretations, including typed failures. No callback gets
-- a cursor, a different channel, an arbitrary branch choice or a histogram.
structure Primitives (G V F E : Type) where
  cast : Precision → V → V
  zero : V
  one : V
  gate : Precision → Lanes V → G → Except E (Lanes V)
  apply : Precision → Lanes V → List Nat → (Nat → Nat → V × V) → Except E (Lanes V × F)
  normalize : Precision → Lanes V → F → Except E (Lanes V)
  born : Precision → V × V → F
  finite : F → Bool
  nonnegative : F → Bool
  positive : F → Bool
  less : F → F → Bool
  lessEqual : F → F → Bool
  sum : List F → F
  sub : F → F → F
  mul : F → F → F
  grid : Nat → Nat → F
  invalidBranch : E
  invalidLeaf : E
  invalidMass : E
  noPositive : E
  keyOverflow : E
  countOverflow : E
  reserve : Nat → Except E Unit

variable (p : Primitives G V F E) (prec : Precision)

def owner (n : Nat) : Factory V → Lanes V
  | .vector xs => xs.map fun (r,i) => (p.cast prec r,p.cast prec i)
  | .circuit | .circuitState => (List.range n).map fun j =>
      (if j = 0 then p.one else p.zero,p.zero)

def checkMass (leaf mass : E) (ws : List F) : Except E (List F) :=
  if ws.any (fun w => !p.finite w || !p.nonnegative w) then .error leaf
  else if !p.finite (p.sum ws) || !p.positive (p.sum ws) then .error mass
  else .ok ws

def pick (failure : E) (ws : List F) (tick : Nat) : Except E Nat :=
  let threshold := NativeCpuTrajectory.branchThreshold p.sum p.mul (p.grid tick (2^53)) ws
  let hit := NativeCpuTrajectory.first p.sub p.positive p.less p.lessEqual threshold ws
  let last := (ws.zipIdx.reverse.find? fun row => p.positive row.1).map Prod.snd
  match hit.orElse (fun _ => last) with
  | none => .error failure
  | some i => .ok i

-- A represented residual at each prefix, independent of the recursive
-- index returned by the native scan. No real-CDF or no-roundoff premise.
def Misses (t : F) (ws : List F) : Prop :=
  ∀ front w rest, ws = front ++ w :: rest →
    ¬ (p.positive w = true ∧ p.less (front.foldl p.sub t) w = true)

theorem firstCrossing (front : List F) (t w : F) (rest : List F)
    (prior : Misses p t front) (supported : p.positive w = true)
    (crossed : p.less (front.foldl p.sub t) w = true) :
    NativeCpuTrajectory.first p.sub p.positive p.less p.lessEqual t (front ++ w :: rest) =
      some front.length := by
  induction front generalizing t with
  | nil => simp only [List.foldl_nil] at crossed; simp [NativeCpuTrajectory.first,supported,crossed]
  | cons x xs ih =>
    have miss := prior [] x xs rfl
    have tail : Misses p (p.sub t x) xs :=
      fun f v r h => prior (x :: f) v r (by simp [h])
    simp only [List.foldl_nil] at miss
    simp [NativeCpuTrajectory.first,miss,ih _ tail crossed]

theorem noCrossing (ws : List F) (t : F) (prior : Misses p t ws) :
    NativeCpuTrajectory.first p.sub p.positive p.less p.lessEqual t ws = none := by
  induction ws generalizing t with
  | nil => rfl
  | cons x xs ih =>
    have miss := prior [] x xs rfl
    have tail : Misses p (p.sub t x) xs :=
      fun f v r h => prior (x :: f) v r (by simp [h])
    simp only [List.foldl_nil] at miss
    simp [NativeCpuTrajectory.first,miss,ih _ tail]

theorem fallback (failure : E) (ws : List F) (tick : Nat)
    (miss : Misses p (p.mul (p.grid tick (2^53)) (p.sum ws)) ws) :
    pick p failure ws tick =
      match ws.zipIdx.reverse.find? (fun row => p.positive row.1) with
      | some (_,i) => .ok i
      | none => .error failure := by
  simp only [pick,NativeCpuTrajectory.branchThreshold,noCrossing p ws _ miss]
  cases ws.zipIdx.reverse.find? (fun row => p.positive row.1) <;> rfl

def prepare (s : Lanes V) (a : Application V) : Except E (List F) := do
  let ws ← a.operators.mapM fun op => (p.apply prec s a.targets op).map Prod.snd
  checkMass p p.invalidBranch p.invalidBranch ws

def commit (s : Lanes V) (a : Application V) (ws : List F) (tick : Nat) :=
  NativeCpuTrajectory.collapse (fun i => match a.operators[i]? with
    | none => .error p.invalidBranch
    | some op => p.apply prec s a.targets op) (p.normalize prec) (pick p p.invalidBranch ws tick)

def store (s : S) : Except E S → core.result.Result Unit E × S
  | .error e => (.Err e,s)
  | .ok next => (.Ok (),next)

def actions : CpuTrajectorySeeded.Callback G (Application V) (Lanes V) (List F) E where
  gate s g := store s (p.gate prec s g)
  prepare s a := (match prepare p prec s a with
    | .error e => .Err e
    | .ok ws => .Ok ws,s)
  collapse s a ws tick := store s (commit p prec s a ws tick)

def checkTerminal (s : Lanes V) :=
  (checkMass p p.invalidLeaf p.invalidMass (s.map (p.born prec)),s)

def sampleTerminal (s : Lanes V) (ws : List F) (tick : Nat) :=
  (pick p p.noPositive ws tick,s)

def room (rows : Rows) (k : Nat) : Except E Unit :=
  match rows.find? (fun r => r.1 == k) with
  | some r => if 2^64 ≤ r.2+1 then .error p.countOverflow else .ok ()
  | none => p.reserve (rows.length+1)

def insert (rows : Rows) (k : Nat) : Except E Rows :=
  (room p rows k).map fun _ => addRow k rows

def restored (xs : Lanes V) :=
  match prec with
  | .f32 => CpuOwner.reset32 xs
  | .f64 => CpuOwner.reset64 xs

theorem resetSource (xs : Lanes V) : restored prec xs = xs := by
  have zip : (xs.map Prod.fst).zip (xs.map Prod.snd) = xs := by
    induction xs with
    | nil => rfl
    | cons a xs ih => exact congrArg (List.cons a) ih
  cases prec <;> exact zip

def steps (initial : Lanes V) (xs : List (G ⊕ Application V)) :
    RequestSteps (Lanes V) E where
  reset frame := (.ok (),(restored prec initial,frame.2))
  schedule frame := visible (Schedule.visit (callback (actions p prec)) frame xs)
  terminal := observedTerminal p.keyOverflow (checkTerminal p prec) (sampleTerminal p)
  insert := insert p

theorem perShot (initial old : Lanes V) (w : Word) (xs : List (G ⊕ Application V)) :
    shot (steps p prec initial xs) (old,w) =
      match Schedule.visit (callback (actions p prec)) (initial,w) xs with
      | (.Err e,after) => (.error e,after)
      | (.Ok (),live) => observedTerminal p.keyOverflow (checkTerminal p prec)
          (sampleTerminal p) live := by
  simp only [shot, chain, steps, resetSource]
  rcases Schedule.visit _ _ xs with ⟨r,f⟩
  cases r <;> rfl

theorem scheduleCursor (initial : Lanes V) (xs : List (G ⊕ Application V))
    (before after : Lanes V × Word)
    (ok : (steps p prec initial xs).schedule before = (.ok (),after)) :
    after.2 = MeasurementSeed.advance^[channelCount xs] before.2 := by
  have eq : Schedule.visit (callback (actions p prec)) before xs = (.Ok (),after) := by
    simp only [steps] at ok
    rcases h : Schedule.visit _ _ xs with ⟨r,f⟩
    rw [h] at ok
    cases r <;> simp_all only [visible, Prod.mk.injEq, reduceCtorEq, false_and, true_and]
  have adv := CpuTrajectorySeeded.successful_prefix _ _ _ _ eq
  rwa [CpuTrajectorySeeded.cursorAfter, funext CpuTrajectorySeeded.advance_bits] at adv

theorem insertRule (rows : Rows) (key : Nat) (out : Rows)
    (ok : insert p rows key = .ok out) : out = addRow key rows := by
  cases h : room p rows key <;> simp [insert, h, Except.map] at ok
  exact ok.symm

theorem sparse (rows : Rows) (orderedRows : rows.Pairwise (fun x y => x.1 < y.1))
    (positive : ∀ r ∈ rows, 0 < r.2) (k : Nat) :
    counts rows k = if countAt k rows = 0 then none else some (countAt k rows) := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    obtain ⟨j,n⟩ := r
    obtain ⟨lt,ord⟩ := List.pairwise_cons.mp orderedRows
    have pos := positive (j,n) (by simp)
    have tail := ih ord (fun a ha => positive a (List.mem_cons_of_mem _ ha))
    by_cases eq : j = k
    · subst j
      have absent : counts rs k = none := by
        unfold counts
        rw [List.find?_eq_none.mpr (by
          intro a ha
          simpa using Nat.ne_of_gt (lt a ha))]
        rfl
      rw [tail] at absent
      split at absent
      · rename_i zero
        simp [counts, countAt, zero, Nat.ne_of_gt pos]
      · contradiction
    · simpa [counts, countAt, eq] using tail

def Failed (st : RequestSteps S E) (start reached : S × Word) (rows : Rows)
    (ids : List Nat) (e : E) : Prop :=
  ∃ front id pending keys before collected, ids = front ++ id :: pending ∧
    keys.length = front.length ∧ successful st start rows keys before collected ∧
    (shot st before = (.error e,reached) ∨
      ∃ k, shot st before = (.ok k,reached) ∧ st.insert collected k = .error e)

theorem firstFailure (st : RequestSteps S E) (start reached : S × Word)
    (rows : Rows) (ids : List Nat) (e : E)
    (err : run st start rows ids = (.error e,reached)) : Failed st start reached rows ids e := by
  induction ids generalizing start rows with
  | nil => simp [run] at err
  | cons id ids ih =>
    rcases hs : shot st start with ⟨r,f⟩
    cases r with
    | error bad =>
      simp [run,hs] at err
      obtain ⟨rfl,rfl⟩ := err
      exact ⟨[],id,ids,[],start,rows,rfl,rfl,⟨rfl,rfl⟩,.inl hs⟩
    | ok k =>
      cases hi : st.insert rows k with
      | error bad =>
        simp [run,hs,hi] at err
        obtain ⟨rfl,rfl⟩ := err
        exact ⟨[],id,ids,[],start,rows,rfl,rfl,⟨rfl,rfl⟩,.inr ⟨k,hs,hi⟩⟩
      | ok updated =>
        obtain ⟨front,bad,pending,ks,before,acc,eq,len,ok,fail⟩ :=
          ih f updated (by simpa [run,hs,hi] using err)
        exact ⟨id::front,bad,pending,k::ks,before,acc,by simp [eq],by simp [len],
          ⟨f,updated,⟨hs,hi⟩,ok⟩,fail⟩

-- Setup observes the same post-draw ABI/validation/allocation operands as
-- the loop. Only the first error or allocated live storage can cross here.
abbrev Setup (G V E : Type) :=
  Precision → List G → Lanes V → List (Application V) → Nat → UInt64 → String → Option E

variable (setup : Setup G V E) (c : Circuit G V)

def postOrder : List String :=
  ["circuit","shots","seed","state","applications","abi","owner","channels","reserve",
   "pair","width","validate","stateBytes","probabilityBytes","resultBytes","peak","readback",
   "weights","snapshot","live","scratch","operators","rng"]

theorem actualOrder : CpuOwner.setup = postOrder := rfl

def allocate (initial : Lanes V) (apps : List (Application V)) (shots : Nat) (seed : UInt64) :
    Except E (Lanes V) :=
  match firstRefusal (setup prec (converted c) initial apps shots seed) CpuOwner.setup with
  | some e => .error e
  | none => .ok (owner p prec initial.length .circuit)

def dispatch : Dispatch V (Lanes V) E := fun initial shots seed get => do
  let apps := (List.range (rowsFor c).length).filterMap get
  let live ← allocate p prec setup c initial apps shots seed
  let st := steps p prec initial (delivered c apps)
  (run st (live,NativeCpuSeed.explicit seed.toBitVec) [] (List.range shots)).1

-- Success carries the actual sequence of keys and its reached cursor.
-- A public error carries no count map, even after a successful prefix.
def Published (st : RequestSteps S E) (start : S × Word) (n channels : Nat)
    (result : Except E Counts) : Prop :=
  match result with
  | .error e => ∃ reached, Failed st start reached [] (List.range n) e
  | .ok lookup => ∃ keys finish rows, keys.length = n ∧ successful st start [] keys finish rows ∧
      finish.2 = MeasurementSeed.advance^[n * (channels+1)] start.2 ∧ totalRows rows = n ∧
      (rows.map Prod.fst).Nodup ∧
      ∀ k, lookup k = if keys.count k = 0 then none else some (keys.count k)

theorem publish (initial : Lanes V) (start : Lanes V × Word)
    (xs : List (G ⊕ Application V)) (n : Nat) :
    let st := steps p prec initial xs
    Published st start n (channelCount xs) ((run st start [] (List.range n)).1.map counts) := by
  intro st
  rcases h : run st start [] (List.range n) with ⟨r,finish⟩
  cases r with
  | error e => exact ⟨finish, firstFailure _ _ _ _ _ _ h⟩
  | ok rows =>
    have actual : CpuShotController.abstractRun NativeCpuShotController.actual st start []
        (List.range n) = some (.ok rows,finish) := by
      simp [CpuShotController.abstractRun,sourceShape,h]
    obtain ⟨ks,len,ok,ord,pos,total,freq⟩ :=
      success_exact_keys_conditional st (insertRule p) _ _ _ n actual
    obtain ⟨_,_,_,_,endWord⟩ := serialized_success st p.keyOverflow
      (checkTerminal p prec) (sampleTerminal p) rfl (channelCount xs) n
      (by intro before ready reset; simp [st,steps] at reset; rw [← reset])
      (scheduleCursor p prec initial xs) (insertRule p) _ _ _ actual
    refine ⟨ks,finish,rows,len,ok,endWord,total,?_,?_⟩
    · rw [List.nodup_iff_pairwise_ne,List.pairwise_map]
      exact ord.imp fun hlt => Nat.ne_of_lt hlt
    · intro k
      rw [sparse rows ord pos k,freq]

-- Sequential factory calls use one outer word per reached native launch,
-- irrespective of the number of inner draws or a post-draw refusal.
def preflight (observe : String → Option E) : Except E Unit :=
  match firstRefusal observe ("convert" :: sourceOuter.take 3) with
  | some e => .error e
  | none => .ok ()

theorem beforeOrder : "convert" :: sourceOuter.take 3 =
    ["convert","plan","materialize","construct"] := rfl

def factory (n : Nat) (input : Factory V) (validated : Except E Nat)
    (observe : String → Option E) (cursor : Nat) (stream : Nat → UInt64) : Nat × Except E Counts :=
  match validated with
  | .error first => (cursor,.error first)
  | .ok shots => invoke shots cursor stream
      ((preflight observe).map fun _ => (owner p prec n input,rowsFor c)) (dispatch p prec setup c)

theorem publicResult (n : Nat) (input : Factory V) (shots cursor : Nat)
    (positive : shots ≠ 0) (stream : Nat → UInt64)
    (observe : String → Option E)
    (ready : firstRefusal observe ["convert","plan","materialize","construct"] = none) :
    let initial := owner p prec n input
    let st := steps p prec initial (trace c)
    let result := factory p prec setup c n input (.ok shots) observe cursor stream
    result.1 = cursor + 1 ∧
    (∀ (fits : Fits c) frame, try_schedule reader (performer (callback (actions p prec)))
      (pack (converted c) fits.gates) (pack (copied c) fits.apps) () frame
      ⦃ out => visible out = st.schedule frame ⦄) ∧
    match firstRefusal (setup prec (converted c) initial (copied c) shots (stream cursor)) postOrder with
    | some e => result.2 = .error e
    | none => Published st (owner p prec initial.length .circuit,(stream cursor).toBitVec) shots
        (channelCount (trace c)) result.2 := by
  intro initial st result
  have launch : result = (cursor+1,
      (dispatch p prec setup c initial shots (stream cursor) (fun i => (rowsFor c)[i]?)).map counts) :=
    by
      simp only [result,factory,preflight,beforeOrder,ready,Except.map]
      exact released_to_native _ _ positive _ _ _ _
  rw [launch]
  refine ⟨rfl,fun fits => actualSchedule c fits (actions p prec),?_⟩
  simp only [dispatch,List.filterMap_range_getElem?,← copies c,delivered_trace,allocate,actualOrder]
  cases firstRefusal (setup prec (converted c) initial (copied c) shots (stream cursor)) postOrder with
  | some e => rfl
  | none =>
    exact publish p prec initial (owner p prec initial.length .circuit,(stream cursor).toBitVec) (trace c) shots

theorem bypass (n cursor shots : Nat) (input : Factory V) (e : E)
    (positive : shots ≠ 0) (stream : Nat → UInt64) (before : String → Option E) :
    factory p prec setup c n input (.error e) before cursor stream = (cursor,.error e) ∧
    factory p prec setup c n input (.ok 0) before cursor stream = (cursor,.ok (counts [])) ∧
    (firstRefusal before ["convert","plan","materialize","construct"] = some e →
      factory p prec setup c n input (.ok shots) before cursor stream = (cursor,.error e)) := by
  refine ⟨rfl,rfl,?_⟩
  intro refused
  simp [factory,invoke,positive,Except.map,preflight,beforeOrder,refused]

theorem nativeTerminal (s : Lanes V) (w : Word) :
    (observedTerminal p.keyOverflow (checkTerminal p prec) (sampleTerminal p) (s,w)).1 =
      NativeCpuTrajectory.terminal p.finite p.nonnegative p.positive p.mul p.sub
        p.less p.lessEqual p.sum p.invalidLeaf p.invalidMass p.noPositive p.keyOverflow
        (p.grid (NativeCpuSeed.sourceTick w) (2^53)) (s.map (p.born prec)) := by
  have tick : (NativeCpuShotController.drawOperands w).1 = NativeCpuSeed.sourceTick w := by
    rw [(actual_integer_draw_operands w).2, NativeCpuSeed.sourceTick,
      CpuTrajectorySeeded.advance_bits]
  simp only [observedTerminal,checkTerminal,checkMass,NativeCpuTrajectory.terminal,tick]
  split_ifs <;> try rfl
  simp only [sampleTerminal,pick,NativeCpuTrajectory.branchThreshold,NativeCpuTrajectory.resolve]
  split <;> rename_i h <;> rw [h] <;> rfl

theorem failedShot (initial old : Lanes V) (w : Word) (after : Lanes V × Word) (e : E)
    (failed : shot (steps p prec initial (trace c)) (old,w) = (.error e,after)) :
    let act := actions p prec
    let visit := Schedule.visit (callback act)
    (∃ front event pending before, trace c = front ++ event :: pending ∧
      visit (initial,w) front = (.Ok (),before) ∧
      callback act before (Schedule.event event) = (.Err e,after) ∧
      before.2 = CpuTrajectorySeeded.cursorAfter (channelCount front) w ∧
      after.2 = CpuTrajectorySeeded.cursorAfter (CpuTrajectorySeeded.beforeDraw act before event)
        before.2) ∨
    (∃ live, visit (initial,w) (trace c) = (.Ok (),live) ∧
      live.2 = CpuTrajectorySeeded.cursorAfter (channelCount (trace c)) w ∧
      observedTerminal p.keyOverflow (checkTerminal p prec) (sampleTerminal p) live =
        (.error e,after) ∧
      after.2 = match (checkTerminal p prec live.1).1 with
        | .error _ => live.2
        | .ok _ => MeasurementSeed.advance live.2) := by
  intro act visit
  rw [perShot] at failed
  rcases h : Schedule.visit (callback (actions p prec)) (initial,w) (trace c) with ⟨r,f⟩
  rw [h] at failed
  cases r with
  | Err err =>
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj failed |>.imp_left Except.error.inj
    exact .inl (CpuTrajectorySeeded.reached_failure _ _ _ _ _ h)
  | Ok u =>
    cases u
    dsimp only at failed
    have cursor := terminal_reached_cursor p.keyOverflow (checkTerminal p prec) (sampleTerminal p) f
    rw [failed] at cursor
    refine .inr ⟨f,h,CpuTrajectorySeeded.successful_prefix _ _ _ _ h,failed,?_⟩
    cases g : (checkTerminal p prec f.1).1 <;> simpa only [g] using cursor

-- After ordered preview succeeds the selected row alone is reapplied to
-- the original live lanes. Reapplication/normalization errors keep the draw.
theorem selected (s : Lanes V) (a : Application V) (seed : Word)
    (front : List F) (w : F) (rest : List F) (op : Nat → Nat → V × V)
    (prepared : prepare p prec s a = .ok (front ++ w :: rest))
    (index : a.operators[front.length]? = some op)
    (supported : p.positive w = true)
    (prior : Misses p (p.mul (p.grid (NativeCpuSeed.sourceTick seed) (2^53))
      (p.sum (front ++ w :: rest))) front)
    (crossed : p.less (front.foldl p.sub (p.mul (p.grid (NativeCpuSeed.sourceTick seed) (2^53))
      (p.sum (front ++ w :: rest)))) w = true) :
    callback (actions p prec) (s,seed) (.Channel a) =
      let stored := store s ((p.apply prec s a.targets op).bind fun (scratch,norm) =>
        p.normalize prec scratch norm)
      (stored.1,(stored.2,MeasurementSeed.advance seed)) := by
  have hit := firstCrossing p front _ w rest prior supported crossed
  simp only [callback,actions,CpuTrajectorySeeded.onDraw,prepared,commit,pick,
    NativeCpuTrajectory.branchThreshold,hit,Option.orElse_some,NativeCpuTrajectory.collapse,
    Bind.bind,Except.bind,index,CpuTrajectorySeeded.advance_bits]

theorem rejectedPreview (s : Lanes V) (a : Application V) (seed : Word) (e : E)
    (bad : prepare p prec s a = .error e) :
    callback (actions p prec) (s,seed) (.Channel a) = (.Err e,(s,seed)) := by
  simp [callback, actions, CpuTrajectorySeeded.onDraw, bad]

run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for n in #[``publicResult, ``bypass, ``failedShot, ``perShot, ``selected, ``fallback,
      ``rejectedPreview, ``nativeTerminal, ``CpuTrajectorySeeded.actual_advance,
      ``CpuTrajectorySeeded.actual_tick] do
    let extra := (← Lean.collectAxioms n).filter (fun a => !allowed.contains a)
    if !extra.isEmpty then Lean.throwError m!"{n}: unexpected axioms {extra}"
  Lean.logInfo "CPU noisy public factories: checked"

end CpuNoisyPublic
