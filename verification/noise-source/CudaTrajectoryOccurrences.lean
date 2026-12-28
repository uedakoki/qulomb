import GpuDensityExecution
import TrajectoryTerminal
import QuriTrajectoryBridge
import NativeCudaOccurrence
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace CudaTrajectoryOccurrences
open NativeCudaOccurrence
open TrajectoryTerminal (Rows)

-- S carries the live/scratch pair of a continuing shot. A port may include
-- the reached in-shot cursor in S; the cross-shot RNG law is a separate
-- existing contract. Ports expose only reached Rust-visible outcomes.
structure Ports (C L P S E : Type) where
  layout : C → Except E L
  upload : C → L → Except E P
  snapshot : S
  restore : S → Nat → Except E S
  gate : S → Nat → Except E S
  channel : S → P → Except E S
  terminal : S → Except E Nat
  missing : E

abbrev Event (C : Type) := Nat ⊕ C

private def gateEvent (n : Nat) (xs : List (Event C)) : List (Event C) :=
  xs ++ [.inl n]

private def channelEvent (xs : List (Event C)) (c : C) : List (Event C) :=
  xs ++ [.inr c]

-- Same ordered prefix drain as the audited boundary walker. The length
-- witness establishes exactly one boundary slot per native gate plus tail.
def reachedTape (boundaries : List (List C)) (queue : List (Nat × C)) : List (Event C) :=
  GpuDensityExecution.visit gateEvent channelEvent boundaries 0 queue []

def orderedTape (boundaries : List (List C)) : List (Event C) :=
  GpuDensityExecution.placedSpec gateEvent channelEvent boundaries 0 []

theorem admitted_tape (gateCount : Nat) (queue : List (Nat × C))
    (sorted : queue.Pairwise (fun x y => x.1 ≤ y.1))
    (within : ∀ item ∈ queue, item.1 ≤ gateCount) :
    ∃ boundaries : List (List C), boundaries.length = gateCount + 1 ∧
      GpuDensityExecution.place 0 boundaries = queue ∧
      reachedTape boundaries queue = orderedTape boundaries := by
  obtain ⟨boundaries, length, placed⟩ :=
    GpuDensityExecution.place_complete (gateCount + 1) 0 queue sorted
      (fun item member => by have := within item member; omega)
  exact ⟨boundaries, length, placed, by
    rw [← placed]
    exact GpuDensityExecution.placement_refines gateEvent channelEvent boundaries 0 []⟩

def channelsOnly (events : List (Event C)) : List C :=
  events.filterMap fun event => match event with
    | .inl _ => none
    | .inr channel => some channel

private theorem addChannels (xs : List C) (acc : List (Event C)) :
    xs.foldl channelEvent acc = acc ++ xs.map (Sum.inr : C → Event C) := by
  induction xs generalizing acc with
  | nil => simp
  | cons x xs ih => simp [channelEvent, ih, List.append_assoc]

private theorem placed_channels (groups : List (List C)) (b : Nat) (acc : List (Event C)) :
    channelsOnly (GpuDensityExecution.placedSpec gateEvent channelEvent groups b acc) =
      channelsOnly acc ++ (GpuDensityExecution.place b groups).map Prod.snd := by
  induction groups generalizing b acc with
  | nil => simp [GpuDensityExecution.placedSpec, GpuDensityExecution.place]
  | cons group tail ih =>
    cases tail with
    | nil =>
      simp [GpuDensityExecution.placedSpec, GpuDensityExecution.place, addChannels,
        channelsOnly, List.filterMap_map, Function.comp_def]
    | cons next rest =>
      rw [show GpuDensityExecution.placedSpec gateEvent channelEvent (group :: next :: rest) b acc =
          GpuDensityExecution.placedSpec gateEvent channelEvent (next :: rest) (b + 1)
            (gateEvent b (group.foldl channelEvent acc)) by rfl]
      rw [ih]
      simp [GpuDensityExecution.place, gateEvent, addChannels, channelsOnly, List.filterMap_map,
        Function.comp_def, List.append_assoc]

theorem reached_original_occurrences (gateCount : Nat) (queue : List (Nat × C))
    (sorted : queue.Pairwise (fun x y => x.1 ≤ y.1))
    (within : ∀ x ∈ queue, x.1 ≤ gateCount) :
    ∃ boundaries : List (List C), boundaries.length = gateCount + 1 ∧
      GpuDensityExecution.place 0 boundaries = queue ∧
      channelsOnly (reachedTape boundaries queue) = queue.map Prod.snd := by
  obtain ⟨boundaries, length, placed, tape⟩ := admitted_tape gateCount queue sorted within
  refine ⟨boundaries, length, placed, ?_⟩
  rw [tape, ← placed]
  unfold orderedTape
  simpa [channelsOnly] using placed_channels boundaries 0 ([] : List (Event C))

def prepare (p : Ports C L P S E) (queue : List (Nat × C)) : Except E (List P) := do
  let layouts ← queue.mapM (fun row => p.layout row.2)
  (queue.zip layouts).mapM fun (row, layout) => p.upload row.2 layout

-- Successful mapM preserves the exact original element at every index.
private theorem mapped_at (f : A → Except E B) (xs : List A) (ys : List B)
    (mapped : xs.mapM f = .ok ys) (i : Nat) (x : A) (atOriginal : xs[i]? = some x) :
    ∃ y, ys[i]? = some y ∧ f x = .ok y := by
  induction xs generalizing ys i with
  | nil => simp at atOriginal
  | cons head tail ih =>
    cases h : f head with
    | error err => simp [List.mapM_cons, h, bind, Except.bind] at mapped
    | ok value =>
      cases rest : tail.mapM f with
      | error err => simp [List.mapM_cons, h, rest, bind, Except.bind] at mapped
      | ok values =>
        have result : value :: values = ys := by
          simpa [List.mapM_cons, h, rest, bind, Except.bind, pure, Except.pure] using mapped
        subst ys
        cases i with
        | zero =>
          simp at atOriginal
          exact ⟨value, rfl, atOriginal ▸ h⟩
        | succ n =>
          have inTail : tail[n]? = some x := by simpa using atOriginal
          simpa using ih values rest n inTail

theorem same_uploaded_occurrence (p : Ports C L P S E) (queue : List (Nat × C))
    (prepared : List P) (success : prepare p queue = .ok prepared)
    (i : Nat) (entry : Nat × C) (occurrence : queue[i]? = some entry) :
    ∃ layout channel, p.layout entry.2 = .ok layout ∧
      p.upload entry.2 layout = .ok channel ∧ prepared[i]? = some channel := by
  cases hLayout : queue.mapM (fun row => p.layout row.2) with
  | error err => simp [prepare, hLayout, bind, Except.bind] at success
  | ok layouts =>
    have uploaded : (queue.zip layouts).mapM (fun (row, layout) => p.upload row.2 layout) =
        .ok prepared := by simpa [prepare, hLayout, bind, Except.bind] using success
    obtain ⟨layout, atLayout, shaped⟩ := mapped_at _ _ _ hLayout i entry occurrence
    have pair : (queue.zip layouts)[i]? = some (entry, layout) :=
      List.getElem?_zip_eq_some.mpr ⟨occurrence, atLayout⟩
    obtain ⟨channel, atChannel, transferred⟩ := mapped_at _ _ _ uploaded i (entry, layout) pair
    exact ⟨layout, channel, shaped, transferred, atChannel⟩

def walk (p : Ports C L P S E) (prepared : List P) (slot : Nat → Nat) :
    List (Event C) → Nat → S → Except E Nat
  | [], _, live => p.terminal live
  | .inl gate :: tail, i, live =>
    (p.gate live gate).bind fun next => walk p prepared slot tail i next
  | .inr _ :: tail, i, live =>
    match prepared[slot i]? with
    | none => .error p.missing
    | some channel =>
      (p.channel live channel).bind fun next => walk p prepared slot tail (i + 1) next

-- Independent structural reference: consume prepared channels in order,
-- one from the head on each occurrence, not via any source selector.
def ordered (p : Ports C L P S E) :
    List (Event C) → List P → S → Except E Nat
  | [], _, live => p.terminal live
  | .inl gate :: tail, prepared, live =>
    (p.gate live gate).bind fun next => ordered p tail prepared next
  | .inr _ :: tail, prepared, live =>
    match prepared with
    | [] => .error p.missing
    | channel :: channels =>
      (p.channel live channel).bind fun next => ordered p tail channels next

-- These laws do not depend on the list reference. At end of tape the
-- terminal sees this live pair directly, even if a hypothetical extra
-- gate would succeed or fail. A reached gate either passes its updated
-- pair to the arbitrary suffix or stops with its original error.
theorem terminal_same_live (p : Ports C L P S E) (prepared : List P) (slot : Nat → Nat)
    (i : Nat) (live : S) :
    walk p prepared slot [] i live = p.terminal live := by
  change walk p prepared slot [] i live = cudaTerminalRead p.terminal live
  rfl

theorem gate_success_to_suffix (p : Ports C L P S E) (prepared : List P) (slot : Nat → Nat)
    (tail : List (Event C)) (i g : Nat) (live updated : S)
    (done : p.gate live g = .ok updated) :
    walk p prepared slot (.inl g :: tail) i live = walk p prepared slot tail i updated := by
  change cudaContinueAfterGate (p.gate live g) (walk p prepared slot tail i) = _
  rw [done]
  rfl

theorem gate_error_stops (p : Ports C L P S E) (prepared : List P) (slot : Nat → Nat)
    (tail : List (Event C)) (i g : Nat) (live : S) (original : E)
    (failed : p.gate live g = .error original) :
    walk p prepared slot (.inl g :: tail) i live = .error original := by
  change cudaContinueAfterGate (p.gate live g) (walk p prepared slot tail i) = _
  rw [failed]
  rfl

theorem indexed_ordered (p : Ports C L P S E) (prepared : List P)
    (events : List (Event C)) (index : Nat) (live : S) :
    walk p prepared cudaPreparedSlot events index live =
      ordered p events (prepared.drop index) live := by
  induction events generalizing index live with
  | nil => simpa only [ordered] using terminal_same_live p prepared cudaPreparedSlot index live
  | cons event tail ih =>
    cases event with
    | inl gate =>
      cases h : p.gate live gate with
      | ok updated =>
        rw [gate_success_to_suffix p prepared cudaPreparedSlot tail index gate live updated h,
          ih]
        simp [ordered, h, Except.bind]
      | error original =>
        rw [gate_error_stops p prepared cudaPreparedSlot tail index gate live original h]
        simp [ordered, h, Except.bind]
    | inr channel =>
      have looked : prepared[cudaPreparedSlot index]? = (prepared.drop index)[0]? := by
        rw [show cudaPreparedSlot index = index by rfl]
        simp
      rw [walk, looked]
      cases h : prepared.drop index with
      | nil => simp [ordered]
      | cons head rest =>
        have advanced : prepared.drop (index + 1) = rest := by
          rw [← List.drop_drop]
          simp [h]
        simp only [List.getElem?_cons_zero, ordered]
        cases p.channel live head <;> simp [Except.bind, ih, advanced]

-- The transfer and cursor proofs must actually be available at the same
-- reached call (including the original failure, with arbitrary later tape).
theorem occurrence_handoff (p : Ports C L P S E) (queue : List (Nat × C))
    (prepared : List P) (success : prepare p queue = .ok prepared)
    (i : Nat) (entry : Nat × C) (occurrence : queue[i]? = some entry)
    (tail : List (Event C)) (live : S) :
    ∃ layout channel, p.layout entry.2 = .ok layout ∧
      p.upload entry.2 layout = .ok channel ∧
      walk p prepared cudaPreparedSlot (.inr entry.2 :: tail) i live =
        (p.channel live channel).bind (walk p prepared cudaPreparedSlot tail (i + 1)) ∧
      (∀ err, p.channel live channel = .error err →
        walk p prepared cudaPreparedSlot (.inr entry.2 :: tail) i live = .error err) := by
  obtain ⟨layout, channel, shaped, transferred, atChannel⟩ :=
    same_uploaded_occurrence p queue prepared success i entry occurrence
  have selected : prepared[cudaPreparedSlot i]? = some channel := by
    rw [show cudaPreparedSlot i = i by rfl]
    exact atChannel
  refine ⟨layout, channel, shaped, transferred, ?_, ?_⟩
  · simp only [walk, selected]
  · intro err failed
    simp only [walk, selected, failed, Except.bind]

def native (p : Ports C L P S E) (boundaries : List (List C)) (queue : List (Nat × C))
    (shots : List Nat) : Except E Rows :=
  match shots with
  | [] => .ok []
  | _ :: _ => (prepare p queue).bind fun prepared =>
    TrajectoryTerminal.collect
      (fun shot => (p.restore p.snapshot shot).bind (walk p prepared cudaPreparedSlot
        (reachedTape boundaries queue) 0)) [] shots

def specified (p : Ports C L P S E) (boundaries : List (List C)) (queue : List (Nat × C))
    (shots : List Nat) : Except E Rows :=
  match shots with
  | [] => .ok []
  | _ :: _ => (prepare p queue).bind fun prepared =>
    TrajectoryTerminal.collect
      (fun shot => (p.restore p.snapshot shot).bind (ordered p (orderedTape boundaries) prepared)) [] shots

theorem public_uses_original_order (p : Ports C L P S E) (boundaries : List (List C))
    (shots : List Nat) :
    native p boundaries (GpuDensityExecution.place 0 boundaries) shots =
      specified p boundaries (GpuDensityExecution.place 0 boundaries) shots := by
  have tape : reachedTape boundaries (GpuDensityExecution.place 0 boundaries) =
      orderedTape boundaries :=
    GpuDensityExecution.placement_refines gateEvent channelEvent boundaries 0 []
  have step (prepared : List P) (shot : Nat) :
      (p.restore p.snapshot shot).bind (walk p prepared cudaPreparedSlot
        (reachedTape boundaries (GpuDensityExecution.place 0 boundaries)) 0) =
      (p.restore p.snapshot shot).bind (ordered p (orderedTape boundaries) prepared) := by
    rw [tape]
    cases p.restore p.snapshot shot <;> simp [Except.bind, indexed_ordered]
  cases shots with
  | nil => rfl
  | cons shot rest =>
    simp only [native, specified]
    congr 1
    funext prepared
    rw [funext (step prepared)]

-- Reuse the proved native row-to-public-key map and the existing collection
-- rule; no second sampler, histogram algorithm or Python dict model.
def publicRows (p : Ports C L P S E) (boundaries : List (List C))
    (shots : List Nat) :=
  (native p boundaries (GpuDensityExecution.place 0 boundaries) shots).map QuriTrajectoryBridge.counts

theorem first_failure_no_partial (p : Ports C L P S E) (boundaries : List (List C))
    (before after : List Nat) (failed : Nat) (prepared : List P) (committed : Rows) (err : E)
    (uploaded : prepare p (GpuDensityExecution.place 0 boundaries) = .ok prepared)
    (step : Nat → Except E Nat)
    (reached : step = fun shot =>
      (p.restore p.snapshot shot).bind (ordered p (orderedTape boundaries) prepared))
    (prior : TrajectoryTerminal.collect step [] before = .ok committed)
    (first : step failed = .error err) :
    publicRows p boundaries (before ++ failed :: after) = .error err := by
  have stop := TrajectoryTerminal.first_error_no_rows step [] committed
    before after failed err prior first
  rw [reached] at stop
  unfold publicRows
  rw [public_uses_original_order]
  cases before with
  | nil =>
    change ((prepare p (GpuDensityExecution.place 0 boundaries)).bind fun prepared =>
      TrajectoryTerminal.collect
        (fun shot => (p.restore p.snapshot shot).bind (ordered p (orderedTape boundaries) prepared))
        [] (failed :: after)).map QuriTrajectoryBridge.counts = .error err
    rw [uploaded]
    exact congrArg (fun v => v.map QuriTrajectoryBridge.counts) stop
  | cons head tail =>
    change ((prepare p (GpuDensityExecution.place 0 boundaries)).bind fun prepared =>
      TrajectoryTerminal.collect
        (fun shot => (p.restore p.snapshot shot).bind (ordered p (orderedTape boundaries) prepared))
        [] (head :: tail ++ failed :: after)).map QuriTrajectoryBridge.counts = .error err
    rw [uploaded]
    exact congrArg (fun v => v.map QuriTrajectoryBridge.counts) stop

-- Two equal-size single/unitary Kraus matrices in one boundary, with
-- different ordered local targets: A controls bit 2 and B controls bit 0.
-- Keys use q0 as LSB. The toy port is an independent deterministic action.
private def applyCnot (basis : Nat) (targets : Nat × Nat) : Nat :=
  if basis.testBit targets.1 then basis ^^^ (1 <<< targets.2) else basis

private def fixture : Ports (Nat × Nat) Unit (Nat × Nat) Nat String where
  layout _ := .ok ()
  upload t _ := .ok t
  snapshot := 6
  restore initial _ := .ok initial
  gate x _ := .ok x
  channel x t := .ok (applyCnot x t)
  terminal x := .ok x
  missing := "missing prepared occurrence"

private def two : List (List (Nat × Nat)) := [[(2, 0), (0, 2)]]

example : native fixture two (GpuDensityExecution.place 0 two) [0, 1] = .ok [(3, 2)] := rfl
example : (publicRows fixture two [0, 1]).map (fun lookup => lookup 3) = .ok (some 2) := rfl
example : ordered fixture (orderedTape two) [(0, 2), (2, 0)] 6 = .ok 7 := rfl
example : walk fixture [(2, 0), (0, 2)] (fun _ => 0)
    (orderedTape two) 0 6 = .ok 6 := rfl

-- An earlier successful shot cannot be published if the next shot's
-- second occurrence fails. The added high bit only marks the toy shot.
private def failFixture : Ports (Nat × Nat) Unit (Nat × Nat) Nat String :=
  { fixture with
    restore := fun snapshot shot => .ok (snapshot + 16 * shot)
    channel := fun x t =>
      if x ≥ 16 ∧ t = (0, 2) then .error "second channel" else .ok (applyCnot x t)
    terminal := fun x => if x < 16 then .ok x else .error "later terminal" }

example : native failFixture two (GpuDensityExecution.place 0 two) [0, 1, 2] =
    .error "second channel" := rfl

-- A real change at the gate boundary must be the next channel's input.
-- X(0) then CNOT(0→1) maps |00⟩ → |01⟩ → |11⟩.
private def gateFixture : Ports (Nat × Nat) Unit (Nat × Nat) Nat String :=
  { fixture with snapshot := 0, gate := fun basis _ => .ok (basis ^^^ 1) }

example : (publicRows gateFixture [[], [(0, 1)]] [0]).map (fun lookup => lookup 3) =
    .ok (some 1) := rfl

-- A phantom X after the last event changes key 3 to 2, while a phantom
-- failing gate hides a valid key.
example : walk gateFixture [] cudaPreparedSlot [] 0 3 = .ok 3 := rfl
example : walk { gateFixture with gate := fun _ _ => .error "unreached gate" }
    [] cudaPreparedSlot [] 0 3 = .ok 3 := rfl

private def gateFailureFixture : Ports (Nat × Nat) Unit (Nat × Nat) Nat String :=
  { gateFixture with
    gate := fun _ _ => .error "first gate"
    terminal := fun _ => .error "later terminal" }

example : walk gateFailureFixture
    [(0, 1)] cudaPreparedSlot [.inl 0, .inr (0, 1)] 0 0 = .error "first gate" := rfl

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for n in #[``admitted_tape, ``reached_original_occurrences, ``same_uploaded_occurrence,
      ``terminal_same_live, ``gate_success_to_suffix, ``gate_error_stops, ``indexed_ordered,
      ``occurrence_handoff, ``public_uses_original_order, ``first_failure_no_partial] do
    let extra := (← Lean.collectAxioms n).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do throwError "unexpected CUDA trajectory occurrence axiom: {n} {extra}"
  Lean.logInfo "CUDA trajectory occurrence: same prepared ordinal and committed live owner checked"

end CudaTrajectoryOccurrences
