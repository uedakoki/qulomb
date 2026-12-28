import GpuDensityExecution
import QuriTrajectoryBridge
import TrajectoryTreeGeometry
import NativeMetalOccurrence
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace MetalTrajectoryOccurrences
open QuriTrajectoryBridge (Application)
open GpuTrajectoryProtocol (State)
open NativeMetalOccurrence
open TrajectoryTreeGeometry (TerminalPort observedShot collectChecked checkedRow)

structure Ports (A D F E : Type) where
  reserve : Nat → Except E Unit
  pack : Application A → Except E D
  seed : UInt64 → Except E UInt64
  restore : UInt64 → Nat → Except E (State F)
  gate : State F → Nat → Except E (State F)
  -- The same input/descriptor reaches both launches; the phase records
  -- their separate observations rather than assuming identical readback.
  branch : Bool → D → State F → Nat → Except E (State F)
  arity : D → Nat
  norm : Bool → State F → Except E F
  choose : Nat → Nat → D → List F → Except E Nat
  goodNorm : F → Bool
  normalize : State F → F → Except E (State F)
  invalidSlot : E
  invalidBranch : E
  zeroNorm : E
  -- The terminal port's request setup fields are unused: this adapter
  -- supplies the actual request setup and the final owner of each shot.
  terminal : TerminalPort E (State F)

def prepare (p : Ports A D F E) (original : List (Application A)) : Except E (List D) :=
  (p.reserve original.length).bind fun _ => original.mapM p.pack

private theorem mapped_at (pack : A → Except E D) (original : List A) (prepared : List D)
    (complete : original.mapM pack = .ok prepared) (i : Nat) (app : A)
    (atInput : original[i]? = some app) :
    ∃ descriptor, pack app = .ok descriptor ∧ prepared[i]? = some descriptor := by
  induction original generalizing prepared i with
  | nil => simp at atInput
  | cons head tail ih =>
    cases h : pack head with
    | error e => simp [List.mapM_cons, h, bind, Except.bind] at complete
    | ok v =>
      cases rest : tail.mapM pack with
      | error e => simp [List.mapM_cons, h, rest, bind, Except.bind] at complete
      | ok ds =>
        have found : v :: ds = prepared := by
          simpa [List.mapM_cons, h, rest, bind, Except.bind, pure, Except.pure] using complete
        subst prepared
        cases i with
        | zero =>
          simp at atInput
          exact ⟨v, atInput ▸ h, rfl⟩
        | succ n =>
          have member : tail[n]? = some app := by simpa using atInput
          simpa using ih ds rest n member

-- Reapply the reached selected operator to the same current pair. The
-- Metal-specific edge is reading the newly written scratch, not the saved
-- preview weight. Only a successful normalization supplies the next pair.
def apply (p : Ports A D F E) (d : D) (shot i : Nat) (live : State F) :
    Except E (State F) := do
  let weights ← GpuTrajectoryProtocol.weights (p.branch false d) (p.norm false) live
    (List.range (p.arity d))
  let j ← p.choose shot i d weights
  if j ≥ p.arity d then throw p.invalidBranch else
    let scratch ← p.branch true d live j
    let mass ← TrajectoryStatePath.usedMass selectedNormBackend weights (p.norm true) scratch j
      p.invalidBranch
    if p.goodNorm mass then p.normalize scratch mass else .error p.zeroNorm

theorem apply_fresh_scratch (p : Ports A D F E) (d : D) (shot i j : Nat)
    (live scratch : State F) (weights : List F)
    (preview : GpuTrajectoryProtocol.weights (p.branch false d) (p.norm false) live
      (List.range (p.arity d)) = .ok weights)
    (selected : p.choose shot i d weights = .ok j) (valid : j < p.arity d)
    (sameLive : p.branch true d live j = .ok scratch) :
    apply p d shot i live = (p.norm true scratch).bind (fun mass =>
      if p.goodNorm mass then p.normalize scratch mass else .error p.zeroNorm) := by
  simp [apply, TrajectoryStatePath.usedMass, selectedNormBackend, preview, selected,
    Nat.not_le_of_gt valid, sameLive, bind, Except.bind]

theorem admitted_metal_hit {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (p : Ports A D F E) (d : D) (shot i j : Nat)
    (live scratch : State F) (weights ideal : List F) (add : F → F → F)
    (draw threshold : F) (fallback : List F → Except E Nat)
    (preview : GpuTrajectoryProtocol.weights (p.branch false d) (p.norm false) live
      (List.range (p.arity d)) = .ok weights)
    (hostScan : p.choose shot i d = TrajectoryBranchLive.firstOr .metal add threshold fallback)
    (checked : TrajectoryBranchLive.CheckedComparison .metal add weights ideal draw threshold j)
    (valid : j < p.arity d) (sameLive : p.branch true d live j = .ok scratch) :
    apply p d shot i live = (p.norm true scratch).bind (fun mass =>
      if p.goodNorm mass then p.normalize scratch mass else .error p.zeroNorm) := by
  have selected : p.choose shot i d weights = .ok j := by
    rw [hostScan]
    simp [TrajectoryBranchLive.firstOr, TrajectoryBranchLive.source_picks_from_local checked]
  exact apply_fresh_scratch p d shot i j live scratch weights preview selected valid sameLive

-- This typed consequence has no assumption that the saved preview and
-- fresh norm agree. A reached zero guard cannot be hidden by a valid prefix.
theorem zero_selected_scratch (p : Ports A D F E) (d : D) (shot i j : Nat)
    (live scratch : State F) (weights : List F) (mass : F)
    (preview : GpuTrajectoryProtocol.weights (p.branch false d) (p.norm false) live
      (List.range (p.arity d)) = .ok weights)
    (selected : p.choose shot i d weights = .ok j) (valid : j < p.arity d)
    (sameLive : p.branch true d live j = .ok scratch) (read : p.norm true scratch = .ok mass)
    (zero : p.goodNorm mass = false) :
    apply p d shot i live = .error p.zeroNorm := by
  rw [apply_fresh_scratch p d shot i j live scratch weights preview selected valid sameLive]
  simp [read, zero, Except.bind]

-- A failed selected launch never reaches the fresh norm (in particular,
-- it cannot be replaced by the distinct zero-norm error).
theorem selected_launch_error (p : Ports A D F E) (d : D) (shot i j : Nat)
    (live : State F) (weights : List F) (err : E)
    (preview : GpuTrajectoryProtocol.weights (p.branch false d) (p.norm false) live
      (List.range (p.arity d)) = .ok weights)
    (selected : p.choose shot i d weights = .ok j) (valid : j < p.arity d)
    (failed : p.branch true d live j = .error err) :
    apply p d shot i live = .error err := by
  simp [apply, preview, selected, Nat.not_le_of_gt valid, failed, bind, Except.bind]

abbrev Event (A : Type) := Nat ⊕ Application A
abbrev ShotState (F : Type) := Nat × State F

def play (p : Ports A D F E) (prepared : List D) (shot : Nat) (current : ShotState F) :
    Event A → Except E (ShotState F)
  | .inl g => (p.gate current.2 g).map (fun updated => (current.1, updated))
  | .inr _ =>
    match prepared[preparedSlot current.1]? with
    | none => .error p.invalidSlot
    | some d => (apply p d shot current.1 current.2).map (fun updated => (current.1 + 1, updated))

theorem same_prepared_occurrence (p : Ports A D F E) (original : List (Application A))
    (prepared : List D) (done : prepare p original = .ok prepared) (i shot : Nat)
    (app : Application A) (reached : QuriTrajectoryBridge.sourceApplication original i = some app)
    (live : State F) :
    ∃ d, p.pack app = .ok d ∧
      play p prepared shot (i, live) (.inr app) =
        (apply p d shot i live).map (fun updated => (i + 1, updated)) ∧
      ∀ err, apply p d shot i live = .error err →
        play p prepared shot (i, live) (.inr app) = .error err := by
  rw [QuriTrajectoryBridge.exact_application] at reached
  cases h : p.reserve original.length with
  | error e => simp [prepare, h, Except.bind] at done
  | ok u =>
    have packed : original.mapM p.pack = .ok prepared := by
      simpa [prepare, h, Except.bind] using done
    obtain ⟨d, source, ready⟩ := mapped_at p.pack original prepared packed i app reached
    have sourceSlot : preparedSlot i = i := rfl
    have exactSlot : prepared[preparedSlot i]? = some d := by
      rw [sourceSlot]
      exact ready
    exact ⟨d, source, by simp [play, exactSlot],
      fun err failed => by simp [play, exactSlot, failed, Except.map]⟩

private def addGate (g : Nat) (tape : List (Event A)) := tape ++ [.inl g]
private def addChannel (tape : List (Event A)) (app : Application A) := tape ++ [.inr app]

private def apps (tape : List (Event A)) : List (Application A) :=
  tape.filterMap fun
    | .inl _ => none
    | .inr app => some app

private theorem append_applications (queue : List (Application A)) (tape : List (Event A)) :
    apps (queue.foldl addChannel tape) = apps tape ++ queue := by
  induction queue generalizing tape with
  | nil => simp
  | cons app rest ih =>
    rw [List.foldl_cons, ih]
    simp [addChannel, apps, List.append_assoc]

private theorem apps_gate (g : Nat) (tape : List (Event A)) :
    apps (addGate g tape) = apps tape := by
  simp [addGate, apps]

private theorem placed_applications (groups : List (List (Application A))) (b : Nat)
    (tape : List (Event A)) :
    apps (GpuDensityExecution.placedSpec addGate addChannel groups b tape) =
      apps tape ++ (GpuDensityExecution.place b groups).map Prod.snd := by
  induction groups generalizing b tape with
  | nil => simp [GpuDensityExecution.placedSpec, GpuDensityExecution.place]
  | cons group tail ih =>
    cases tail with
    | nil =>
      simp [GpuDensityExecution.placedSpec, GpuDensityExecution.place, append_applications]
    | cons next rest =>
      rw [show GpuDensityExecution.placedSpec addGate addChannel (group :: next :: rest) b tape =
        GpuDensityExecution.placedSpec addGate addChannel (next :: rest) (b + 1)
          (addGate b (group.foldl addChannel tape)) by rfl, ih, apps_gate, append_applications]
      simp [GpuDensityExecution.place, List.append_assoc]

def reachedTape (original : List (Application A)) (gateCount : Nat) : List (Event A) :=
  GpuDensityExecution.visit addGate addChannel (List.replicate (gateCount + 1) []) 0
    (original.map (fun a => (a.boundary, a))) []

private theorem shape_only (gate : Nat → S → S) (channel : S → C → S)
    (rows : List (List C)) (b : Nat) (q : List (Nat × C)) (s : S) :
    GpuDensityExecution.visit gate channel (List.replicate rows.length []) b q s =
      GpuDensityExecution.visit gate channel rows b q s := by
  induction rows generalizing b q s with
  | nil => rfl
  | cons xs tail ih =>
    simpa [List.length_cons, List.replicate_succ, GpuDensityExecution.visit] using
      congrArg (fun k => if tail.isEmpty then
        (GpuDensityExecution.drain b q).1.foldl channel s else k)
        (ih (b + 1) (GpuDensityExecution.drain b q).2
          (gate b ((GpuDensityExecution.drain b q).1.foldl channel s)))

theorem admitted_order (original : List (Application A)) (gateCount : Nat)
    (ordered : (original.map (fun a => (a.boundary, a))).Pairwise (fun x y => x.1 ≤ y.1))
    (inBounds : ∀ a ∈ original, a.boundary ≤ gateCount) :
    ∃ groups : List (List (Application A)), groups.length = gateCount + 1 ∧
      GpuDensityExecution.place 0 groups = original.map (fun a => (a.boundary, a)) ∧
      reachedTape original gateCount = GpuDensityExecution.placedSpec addGate addChannel groups 0 [] := by
  obtain ⟨groups, length, placed⟩ :=
    GpuDensityExecution.place_complete (gateCount + 1) 0 _ ordered (by
      intro pair member
      obtain ⟨a, atRow, rfl⟩ := List.mem_map.mp member
      have := inBounds a atRow
      omega)
  refine ⟨groups, length, placed, ?_⟩
  unfold reachedTape
  rw [← length, shape_only, ← placed]
  exact GpuDensityExecution.placement_refines addGate addChannel groups 0 []

private theorem cursor_after (p : Ports A D F E) (prepared : List D) (shot : Nat)
    (before : List (Event A)) (initial current : ShotState F)
    (success : GpuDensityExecution.run (play p prepared shot) initial before = .ok current) :
    current.1 = initial.1 + (apps before).length := by
  induction before generalizing initial with
  | nil =>
    simp only [GpuDensityExecution.run, Except.ok.injEq] at success
    subst initial
    simp [apps]
  | cons event rest ih =>
    cases event with
    | inl g =>
      cases h : p.gate initial.2 g with
      | error err => simp [GpuDensityExecution.run, play, h, Except.map] at success
      | ok next =>
        have step : GpuDensityExecution.run (play p prepared shot) (initial.1, next) rest =
            .ok current := by simpa [GpuDensityExecution.run, play, h, Except.map] using success
        simpa [apps] using ih _ step
    | inr app =>
      cases chosen : prepared[preparedSlot initial.1]? with
      | none => simp [GpuDensityExecution.run, play, chosen] at success
      | some d =>
        cases h : apply p d shot initial.1 initial.2 with
        | error err => simp [GpuDensityExecution.run, play, chosen, h, Except.map] at success
        | ok next =>
          have step : GpuDensityExecution.run (play p prepared shot) (initial.1 + 1, next) rest =
              .ok current := by
            simpa [GpuDensityExecution.run, play, chosen, h, Except.map] using success
          have cursor := ih _ step
          simp [apps] at cursor ⊢
          omega

-- Tie the cursor to the actual next event after an arbitrary successful
-- prefix, not an assumed correspondence supplied by the caller.
theorem reached_app_original (original : List (Application A)) (gateCount : Nat)
    (ordered : (original.map (fun a => (a.boundary, a))).Pairwise (fun x y => x.1 ≤ y.1))
    (inBounds : ∀ a ∈ original, a.boundary ≤ gateCount)
    (p : Ports A D F E) (prepared : List D) (shot i : Nat) (initial live : State F)
    (past tail : List (Event A)) (app : Application A)
    (tape : reachedTape original gateCount = past ++ .inr app :: tail)
    (run : GpuDensityExecution.run (play p prepared shot) (0, initial) past = .ok (i, live)) :
    QuriTrajectoryBridge.sourceApplication original i = some app := by
  obtain ⟨groups, _, samePlace, sameTape⟩ := admitted_order original gateCount ordered inBounds
  have sameApps : apps (reachedTape original gateCount) = original := by
    rw [sameTape, placed_applications, samePlace]
    simp [apps, List.map_map, Function.comp_def]
  have cursor : i = (apps past).length := by
    simpa using cursor_after p prepared shot past (0, initial) (i, live) run
  rw [QuriTrajectoryBridge.exact_application, cursor, ← sameApps, tape]
  simp [apps]

theorem reached_original_descriptor (original : List (Application A)) (gateCount : Nat)
    (ordered : (original.map (fun a => (a.boundary, a))).Pairwise (fun x y => x.1 ≤ y.1))
    (inBounds : ∀ a ∈ original, a.boundary ≤ gateCount)
    (p : Ports A D F E) (prepared : List D) (shot i : Nat) (initial live : State F)
    (past tail : List (Event A)) (app : Application A)
    (tape : reachedTape original gateCount = past ++ .inr app :: tail)
    (run : GpuDensityExecution.run (play p prepared shot) (0, initial) past = .ok (i, live))
    (packed : prepare p original = .ok prepared) :
    ∃ d, p.pack app = .ok d ∧
      play p prepared shot (i, live) (.inr app) =
        (apply p d shot i live).map (fun updated => (i + 1, updated)) ∧
      ∀ err, apply p d shot i live = .error err →
        play p prepared shot (i, live) (.inr app) = .error err :=
  same_prepared_occurrence p original prepared packed i shot app
    (reached_app_original original gateCount ordered inBounds p prepared shot i initial live
      past tail app tape run) live

def shot (p : Ports A D F E) (original : List (Application A)) (gates depth : Nat)
    (prepared : List D) (seed : UInt64) (idx : Nat) : Except E Nat := do
  let live ← p.restore seed idx
  let done ← GpuDensityExecution.run (play p prepared idx) (0, live) (reachedTape original gates)
  observedShot .metal depth p.terminal done.2 idx

-- No terminal stage, even a successful one, can precede this exact error.
theorem in_shot_first_error (p : Ports A D F E) (original : List (Application A))
    (gates depth : Nat) (prepared : List D) (seed : UInt64) (idx : Nat) (initial : State F)
    (current : ShotState F) (prior after : List (Event A)) (failure : Event A) (err : E)
    (reset : p.restore seed idx = .ok initial)
    (tape : reachedTape original gates = prior ++ failure :: after)
    (done : GpuDensityExecution.run (play p prepared idx) (0, initial) prior = .ok current)
    (failed : play p prepared idx current failure = .error err) :
    shot p original gates depth prepared seed idx = .error err := by
  simp [shot, reset, tape, Bind.bind, Except.bind,
    GpuDensityExecution.first_observed_error _ _ _ prior after failure err done failed]

theorem terminal_uses_committed_pair (p : Ports A D F E) (original : List (Application A))
    (gates depth : Nat) (prepared : List D) (seed : UInt64) (idx i : Nat)
    (initial final : State F) (reset : p.restore seed idx = .ok initial)
    (committed : GpuDensityExecution.run (play p prepared idx) (0, initial)
      (reachedTape original gates) = .ok (i, final)) :
    shot p original gates depth prepared seed idx =
      (p.terminal.beforeTerminal final idx).bind (fun _ =>
        (TrajectoryTreeGeometry.runLaunches (p.terminal.launch final idx)
          (TrajectoryTreeGeometry.sourceStages .metal depth)).bind fun _ =>
          TrajectoryTreeGeometry.terminalRead p.terminal final (2^depth) idx) := by
  simp [shot, reset, committed, Bind.bind, Except.bind, observedShot]

def nativeCounts (p : Ports A D F E) (original : List (Application A)) (gates depth : Nat)
    (seed : UInt64) : List Nat → Except E TrajectoryTerminal.Rows
  | [] => .ok []
  | idx :: tail => (prepare p original).bind fun prepared =>
      (p.seed seed).bind fun seeded =>
        collectChecked (shot p original gates depth prepared seeded) p.terminal.countOverflow []
          (idx :: tail)

theorem preparation_stops (p : Ports A D F E) (original : List (Application A))
    (gates depth : Nat) (seed : UInt64) (first : Nat) (tail : List Nat) (err : E)
    (failed : prepare p original = .error err) :
    nativeCounts p original gates depth seed (first :: tail) = .error err := by
  simp [nativeCounts, failed, Except.bind]

theorem first_descriptor_failure (p : Ports A D F E) (before after : List (Application A))
    (app : Application A) (ready : List D) (err : E)
    (reserved : p.reserve (before ++ app :: after).length = .ok ())
    (earlier : before.mapM p.pack = .ok ready) (failed : p.pack app = .error err) :
    prepare p (before ++ app :: after) = .error err := by
  unfold prepare
  rw [reserved]
  simp [List.mapM_append, earlier, List.mapM_cons, failed, bind, Except.bind]

theorem count_prefix_not_published (p : Ports A D F E) (original : List (Application A))
    (gates depth : Nat) (seed seeded : UInt64) (prepared : List D)
    (previous pending : List Nat) (idx : Nat) (rows : TrajectoryTerminal.Rows) (err : E)
    (setup : prepare p original = .ok prepared) (ready : p.seed seed = .ok seeded)
    (prior : collectChecked (shot p original gates depth prepared seeded)
      p.terminal.countOverflow [] previous = .ok rows)
    (failed : (shot p original gates depth prepared seeded idx).bind
      (fun key => checkedRow p.terminal.countOverflow key rows) = .error err) :
    nativeCounts p original gates depth seed (previous ++ idx :: pending) = .error err := by
  have noRows := TrajectoryTreeGeometry.first_error_no_partial
    _ _ err _ rows previous pending idx prior failed
  cases previous <;> simpa [nativeCounts, setup, ready, Except.bind] using noRows

def fromIndexed (n : Nat) (get : Nat → Option A) : List A :=
  (List.ofFn (fun i : Fin n => get i.val)).filterMap id

private theorem fromOriginal (original : List A) :
    fromIndexed original.length (fun i => original[i]?) = original := by
  have matched : List.ofFn (fun i : Fin original.length => original[i.val]?) =
      original.map some := by
    calc
      _ = List.ofFn (fun i : Fin original.length => some original[i.val]) := by
        congr 1
        funext i
        exact List.getElem?_eq_getElem i.isLt
      _ = _ := by
        change List.ofFn (some ∘ fun i : Fin original.length => original[i.val]) = _
        rw [← List.map_ofFn, List.ofFn_getElem]
  unfold fromIndexed
  rw [matched]
  simp

def dispatch (p : Ports A D F E) (gates depth count : Nat) :
    QuriTrajectoryBridge.Dispatch A Unit E :=
  fun _ shots word get =>
    nativeCounts p (fromIndexed count get) gates depth word (List.range shots)

theorem quri_preserves_native_error (p : Ports A D F E) (original : List (Application A))
    (gates depth shots cursor : Nat) (positive : 0 < shots) (words : Nat → UInt64) (err : E)
    (failed : nativeCounts p original gates depth (words cursor) (List.range shots) = .error err) :
    QuriTrajectoryBridge.invoke shots cursor words (.ok ((), original))
      (dispatch p gates depth original.length) = (cursor + 1, .error err) := by
  rw [QuriTrajectoryBridge.released_to_native _ _ (Nat.ne_of_gt positive)]
  simp [dispatch, fromOriginal, failed, Except.map]

-- The failing launch is at the actual reached application of an arbitrary
-- shot, not a postulated shot error. Prior shots may already have valid rows.
theorem quri_selected_launch_error (p : Ports A D F E) (original : List (Application A))
    (gates depth shots cursor idx i j : Nat) (words : Nat → UInt64) (seeded : UInt64)
    (prepared : List D) (app : Application A) (d : D) (initial live : State F)
    (past after : List (Event A)) (previous pending : List Nat)
    (rows : TrajectoryTerminal.Rows) (weights : List F) (err : E)
    (positive : 0 < shots) (batch : List.range shots = previous ++ idx :: pending)
    (ordered : (original.map (fun a => (a.boundary, a))).Pairwise (fun x y => x.1 ≤ y.1))
    (inBounds : ∀ a ∈ original, a.boundary ≤ gates)
    (setup : prepare p original = .ok prepared) (ready : p.seed (words cursor) = .ok seeded)
    (prior : collectChecked (shot p original gates depth prepared seeded)
      p.terminal.countOverflow [] previous = .ok rows)
    (reset : p.restore seeded idx = .ok initial)
    (tape : reachedTape original gates = past ++ .inr app :: after)
    (run : GpuDensityExecution.run (play p prepared idx) (0, initial) past = .ok (i, live))
    (packed : p.pack app = .ok d)
    (preview : GpuTrajectoryProtocol.weights (p.branch false d) (p.norm false) live
      (List.range (p.arity d)) = .ok weights)
    (selected : p.choose idx i d weights = .ok j) (valid : j < p.arity d)
    (failed : p.branch true d live j = .error err) :
    QuriTrajectoryBridge.invoke shots cursor words (.ok ((), original))
      (dispatch p gates depth original.length) = (cursor + 1, .error err) := by
  obtain ⟨observed, atApp, _, stepError⟩ :=
    reached_original_descriptor original gates ordered inBounds p prepared idx i initial live
      past after app tape run setup
  have same : observed = d := Except.ok.inj (atApp.symm.trans packed)
  subst observed
  have channelError := stepError err (selected_launch_error p d idx i j live weights err
    preview selected valid failed)
  have shotError := in_shot_first_error p original gates depth prepared seeded idx initial
    (i, live) past after (.inr app) err reset tape run channelError
  apply quri_preserves_native_error p original gates depth shots cursor positive words err
  rw [batch]
  exact count_prefix_not_published p original gates depth (words cursor) seeded prepared
    previous pending idx rows err setup ready prior (by simp [shotError, Except.bind])

theorem quri_preparation_failure (p : Ports A D F E) (original : List (Application A))
    (gates depth shots cursor : Nat) (positive : 0 < shots) (words : Nat → UInt64) (err : E)
    (failed : prepare p original = .error err) :
    QuriTrajectoryBridge.invoke shots cursor words (.ok ((), original))
      (dispatch p gates depth original.length) = (cursor + 1, .error err) := by
  apply quri_preserves_native_error _ _ _ _ _ _ positive _ err
  cases shots with
  | zero => omega
  | succ n =>
    have nz : List.range (n + 1) ≠ [] := by simp
    cases h : List.range (n + 1) with
    | nil => exact False.elim (nz h)
    | cons idx tail =>
      exact preparation_stops p original gates depth (words cursor) idx tail err failed

theorem quri_native_count (p : Ports A D F E) (original : List (Application A))
    (gates depth shots cursor : Nat) (positive : 0 < shots) (words : Nat → UInt64)
    (rows : TrajectoryTerminal.Rows)
    (success : nativeCounts p original gates depth (words cursor) (List.range shots) = .ok rows)
    (unique : (rows.map Prod.fst).Nodup) (member : (key, count) ∈ rows) :
    ((QuriTrajectoryBridge.invoke shots cursor words (.ok ((), original))
      (dispatch p gates depth original.length)).2.map (fun lookup => lookup key)) =
      .ok (some count) := by
  rw [QuriTrajectoryBridge.released_to_native _ _ (Nat.ne_of_gt positive)]
  simp only [dispatch, fromOriginal, success, Except.map]
  rw [QuriTrajectoryBridge.native_count_at rows unique member]

-- Analytic 1q fixture in common-scale coordinates. No device, numeric
-- transcendental approximation, or physical state allocation is invoked.
-- H and Ry(-π/2) omit a common positive 1/√2 factor.
private abbrev Cell := ℚ × ℚ
private abbrev oneQubit := State ℚ
private def add (a b : Cell) : Cell := (a.1 + b.1, a.2 + b.2)
private def sub (a b : Cell) : Cell := (a.1 - b.1, a.2 - b.2)
private def mul (a b : Cell) : Cell := (a.1 * b.1 - a.2 * b.2, a.1 * b.2 + a.2 * b.1)
private def pair (a b : Cell) : oneQubit := fun k => if k = 0 then a else b
private def xMatrix (r c : Nat) : Cell := if r + c = 1 then (1,0) else (0,0)
private def sMatrix (r c : Nat) : Cell :=
  if r = c then if r = 0 then (1,0) else (0,1) else (0,0)
private def X : Application ℚ := ⟨1, [0], [xMatrix]⟩
private def Sgate : Application ℚ := ⟨1, [0], [sMatrix]⟩
private def normCell (z : Cell) : ℚ := z.1*z.1 + z.2*z.2
private def fixture (loseFresh : Bool := false) : Ports ℚ (Application ℚ) ℚ String where
  reserve _ := .ok ()
  pack := .ok
  seed := .ok
  restore _ _ := .ok (pair (1,0) (0,0))
  gate v i := .ok (match i with
    | 0 => pair (add (v 0) (v 1)) (sub (v 0) (v 1))
    | 1 => pair (v 0) (mul (0,-1) (v 1))
    | _ => pair (add (v 0) (v 1)) (sub (v 1) (v 0)))
  branch _ d live j :=
    match d.operators[j]? with
    | none => .error "missing fixture branch"
    | some m => .ok (fun r => add (mul (m r 0) (live 0)) (mul (m r 1) (live 1)))
  arity d := d.operators.length
  norm selected scratch :=
    .ok (if selected && loseFresh then 0 else normCell (scratch 0) + normCell (scratch 1))
  choose _ _ _ ps := if ps.any (fun p => decide (0 < p)) then .ok 0 else .error "preview"
  goodNorm m := decide (0 < m)
  -- Here normalization changes only the common scaling of each ray.
  normalize scratch _ := .ok scratch
  invalidSlot := "slot"
  invalidBranch := "branch"
  zeroNorm := "zero selected norm"
  terminal :=
    { admit := .ok (), reserve := .ok (), allocate := .error "not used",
      initializeOwner := fun _ => .ok (), beforeTerminal := fun _ _ => .ok (),
      launch := fun _ _ _ => .ok (), fence := fun _ _ => .ok (),
      readCheckedU64 := fun v _ =>
        if normCell (v 0) = 0 ∧ 0 < normCell (v 1) then .ok 1
        else if normCell (v 1) = 0 ∧ 0 < normCell (v 0) then .ok 0
        else .error "fixture did not reach a basis ray",
      invalidOutcome := "range", countOverflow := "count" }

example : nativeCounts (fixture false) [X, Sgate] 3 1 17 [0, 1] = .ok [(0, 2)] := by
  decide +kernel
example : nativeCounts (fixture false) [Sgate, X] 3 1 17 [0, 1] = .ok [(1, 2)] := by
  decide +kernel
example : nativeCounts (fixture true) [X, Sgate] 3 1 17 [0, 1] =
    .error "zero selected norm" := by decide +kernel

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for n in #[``apply_fresh_scratch, ``admitted_metal_hit, ``zero_selected_scratch,
      ``selected_launch_error, ``quri_selected_launch_error,
      ``same_prepared_occurrence, ``reached_app_original, ``reached_original_descriptor,
      ``admitted_order, ``in_shot_first_error, ``terminal_uses_committed_pair,
      ``preparation_stops, ``first_descriptor_failure, ``count_prefix_not_published,
      ``quri_preserves_native_error, ``quri_preparation_failure, ``quri_native_count] do
    let extra := (← Lean.collectAxioms n).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do throwError "unexpected Metal occurrence axiom: {n} {extra}"
  Lean.logInfo "Metal trajectory: source descriptor, fresh norm, committed pair and public failure checked"

end MetalTrajectoryOccurrences
