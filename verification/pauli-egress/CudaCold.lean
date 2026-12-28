import Mixed
import actual

namespace CudaCold
open CudaMixed CudaSchedule PauliReduction PreparedOwnership PreparedCallTrace
open RetainedCpuPauli (Planes)

-- Both physical banks start disjoint. A generic launch writes scratch.
def bank (ds : List Descriptor) (b : Bool) := ds.foldl (fun a _ => !a) b

def owners (ops : List (Dispatch Command)) (b : Owner) :=
  ops.foldl (fun a op => sourcePlaneStep (match op with
    | .inPlace _ => false
    | .outOfPlace _ => true) a) b

theorem both_current (ds : List Descriptor) (b : Bool) :
    owners ((ds.map Command.generic).map independent) (b,b) = (bank ds b, bank ds b) := by
  induction ds generalizing b with
  | nil => rfl
  | cons d rest ih =>
    simp only [owners, bank, List.map_cons, independent, List.foldl_cons, source_owners,
      planeStep, Bool.xor_true] at ih ⊢
    exact ih (!b)

-- Logical contents of the device buffers, never a request for host transfer.
def planes (n : Nat) (s : State) : Planes :=
  ⟨.f32, (List.range (2^n)).map fun i => (s i).1, (List.range (2^n)).map fun i => (s i).2⟩

theorem coordinates (n : Nat) (s : State) :
    (planes n s).amplitude = fun i => if i < 2^n then s i else (0,0) := by
  funext i
  by_cases h : i < 2^n
  all_goals simp [planes, Planes.amplitude, h]

def prepare (n : Nat) (check : Command → Except E Unit) (fused : Bool)
    (initial : Banks State) (ds : List Descriptor) (sync : Planes → Except E Unit) :
    Except E Planes := do
  let ops := sourceCommands fused (ds.map Command.generic)
  let final ← CudaSchedule.run (nativeApply n check) initial ops
  let (r,i) := owners ops (false,false)
  let select := fun b => if b = bank ds false then final.current else final.scratch
  let p : Planes := ⟨.f32, (planes n (select r)).re, (planes n (select i)).im⟩
  let (re,im) := cudaSyncPlanes p.re p.im
  sync ⟨.f32,re,im⟩
  pure p

theorem prepared (n : Nat) (check : Command → Except E Unit) (fused : Bool)
    (initial : Banks State) (ds : List Descriptor) (sync : Planes → Except E Unit) :
    prepare n check fused initial ds sync = (do
      let s ← ideal (CudaMixed.apply n check) initial.current (ds.map Command.generic)
      sync (planes n s)
      pure (planes n s)) := by
  have h := terminal (CudaMixed.apply n check) initial
    ((ds.map Command.generic).map independent)
  simp only [List.map_map, Function.comp_def, independent, gateOf] at h
  simp only [prepare, source_order, native_matches, cudaSyncPlanes, both_current, ↓reduceIte]
  simp only [List.map_map, Function.comp_def, independent]
  rw [← h]
  cases CudaSchedule.run (CudaMixed.apply n check) initial
    (ds.map fun d => Dispatch.outOfPlace (Command.generic d)) <;> rfl

structure Call (E : Type) where
  limit : Nat
  key : Nat
  bad : E
  account : Nat → PreparedAccounting.Owner
  box : Planes → Except E Nat
  prior : Nat → Planes
  weights : List WeightedReduction.C
  cleanup : Except E Unit
  wrap : Except E Unit

def launch (p : Planes) : Planes :=
  let (re,im) := cudaGeneralPlanes p.re p.im
  ⟨p.precision,re,im⟩

-- Successful boxing moves the synchronized payload under its fresh token.
-- Other handles remain arbitrary. No lookup equality is assumed.
def cold (c : Call E) (n : Nat) (ready : Except E Planes) (rows : List (Except E Word)) :=
  let allocated := ready.bind c.box
  let stored := fun h => match ready, allocated with
    | .ok p, .ok k => if h = k then p else c.prior h
    | _, _ => c.prior h
  invoke c.limit false c.bad (.ok ()) ⟨none,none⟩ c.key (.ok ()) allocated c.account stored
    (fun p => PreparedGpuAction.native .cuda n rows (launch p)) c.weights c.bad c.cleanup c.wrap

theorem installed (c : Call E) (n h : Nat) (p : Planes) (made : c.box p = .ok h)
    (rows : List (Except E Word)) :
    cold c n (.ok p) rows =
      let result := borrow c.limit ⟨some c.key,some h⟩ (c.account h)
        (PreparedGpuAction.native .cuda n rows p) c.weights c.bad c.cleanup c.wrap
      ⟨result.slot,.prepare c.key :: result.actions,result.value⟩ := by
  simp only [cold, Except.bind, made, invoke, Bool.false_eq_true, ↓reduceIte, launch,
    PreparedGpuAction.launch_planes]
  rfl

def estimate (n : Nat) (s : State) (words : List Word) (weights : List WeightedReduction.C) :=
  let state := fun i => if i < 2^n then s i else (0,0)
  WeightedReduction.reference
    (words.map fun w => (term state (List.range (2^n)) w, (0 : Rat))) weights

variable (c : Call E) (n : Nat) (check : Command → Except E Unit) (fused : Bool)
  (initial : Banks State) (ds : List Descriptor) (sync : Planes → Except E Unit)

theorem first_call (s : State) (h : Nat) (words : List Word)
    (legal : ∀ w ∈ words, PreparedGpuAction.admitted w)
    (shape : words.length = c.weights.length)
    (ran : ideal (CudaMixed.apply n check) initial.current (ds.map Command.generic) = .ok s)
    (synced : sync (planes n s) = .ok ()) (made : c.box (planes n s) = .ok h) :
    cold c n (prepare n check fused initial ds sync) (words.map Except.ok) =
      ⟨⟨some c.key,some h⟩, [.prepare c.key], c.wrap.map fun _ => estimate n s words c.weights⟩ := by
  simp only [prepared, ran, Bind.bind, Except.bind, synced, Pure.pure, Except.pure]
  rw [installed _ _ _ _ made, PreparedGpuAction.scores_in_order _ _ _ _ legal]
  have ok := valid_handoff c.limit ⟨some c.key,some h⟩ (c.account h)
    (words.map (term (planes n s).amplitude (List.range (2^n)))) c.weights c.bad c.cleanup
    c.wrap (by simpa using shape)
  simp only [ok.1, ok.2.1, ok.2.2]
  simp only [List.map_map, Function.comp_def, coordinates, estimate]

theorem before_install (e : E) (rows : List (Except E Word))
    (failed : (ideal (CudaMixed.apply n check) initial.current (ds.map Command.generic)).bind
      (fun s => (sync (planes n s)).bind fun _ => c.box (planes n s)) = .error e) :
    cold c n (prepare n check fused initial ds sync) rows =
      ⟨⟨none,none⟩, [.prepare c.key], .error e⟩ := by
  have key : (prepare n check fused initial ds sync).bind c.box = .error e := by
    rw [prepared]
    cases h : ideal (CudaMixed.apply n check) initial.current (ds.map Command.generic) with
    | error => simpa [h, Bind.bind, Except.bind] using failed
    | ok s =>
      cases hs : sync (planes n s) <;>
        simpa [h, hs, Bind.bind, Except.bind, Pure.pure, Except.pure] using failed
  unfold cold
  rw [key]
  rfl

theorem sync_refused (s : State) (e : E) (rows : List (Except E Word))
    (ran : ideal (CudaMixed.apply n check) initial.current (ds.map Command.generic) = .ok s)
    (failed : sync (planes n s) = .error e) :
    cold c n (prepare n check fused initial ds sync) rows =
      ⟨⟨none,none⟩, [.prepare c.key], .error e⟩ := by
  apply before_install
  simp only [ran, Except.bind, failed]

theorem reached_failure (s : State) (h : Nat) (earlier : List Word) (e : E)
    (tail : List (Except E Word))
    (ran : ideal (CudaMixed.apply n check) initial.current (ds.map Command.generic) = .ok s)
    (synced : sync (planes n s) = .ok ()) (made : c.box (planes n s) = .ok h) :
    cold c n (prepare n check fused initial ds sync) (earlier.map Except.ok ++ .error e :: tail) =
      ⟨⟨none,none⟩, [.prepare c.key, .close h], .error e⟩ := by
  simp only [prepared, ran, Bind.bind, Except.bind, synced, Pure.pure, Except.pure]
  rw [installed _ _ _ _ made]
  simp only [PreparedGpuAction.native, PreparedGpuPauli.nativeReplyWith,
    PreparedGpuPauli.rows_first_failure]
  have err := native_rejection c.limit ⟨some c.key,some h⟩ (c.account h) e c.weights
    c.bad c.cleanup c.wrap
  simp only [err.1, err.2.1, err.2.2.2.2.2]
  rfl

-- Exact reference regression. Local row bit zero is global qubit 1.
private def phasedHadamard : Descriptor :=
  let entry := fun k : Nat =>
    let overlap := (k / 4) &&& (k % 4)
    if overlap = 1 ∨ overlap = 2 then (-1/2 : Rat) else 1/2
  ⟨[1,0], fun k => if (k / 4) % 2 = 0 then entry k else 0,
          fun k => if (k / 4) % 2 = 1 then entry k else 0⟩

private def vector := exactRow phasedHadamard (fun j => if j = 0 then (1,0) else (0,0))

example :
    let words : List Word := [[(.y,1)],[(.x,0)]]
    let weights : List WeightedReduction.C := [(1,0),(0,2)]
    estimate 2 vector words weights = (1,2) ∧
    estimate 2 (fun i => (vector i).swap) words weights = (-1,2) := by
  decide +kernel

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``both_current, ``prepared, ``first_call, ``before_install, ``sync_refused,
      ``reached_failure] do
    let extra := (← Lean.collectAxioms name).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do Lean.throwError m!"unexpected axiom: {name} {extra}"
  Lean.logInfo "CUDA cold General: current planes, first call and typed refusals checked"

end CudaCold
