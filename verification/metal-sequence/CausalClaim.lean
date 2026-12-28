import Schedule
import ActualMetalClaims

namespace MetalCausal
open MetalSchedule

-- A bank label stands for a disjoint real/imag pair with one phase-coherent value or
-- one causal claim. Constant payloads are trusted reads in this selected scope.
variable {H V E : Type} [DecidableEq H]

structure State (H V E : Type) where
  banks : Banks H
  pair : H → Except E V

def live (s : State H V E) := s.pair s.banks.active

structure Job (V E : Type) where
  shape : Stage
  body : V → Except E V

-- Input and output slots follow the actual launch bindings; a pair kernel
-- publishes into its input pair. 1/2/3 are read/write mask bits, not outcomes.
def roles (compiled : Bool) : Stage → List Nat
  | .fused => if compiled then NativeClaims.fused else NativeClaims.fallbackFused
  | .unitary => if compiled then NativeClaims.unitary else NativeClaims.fallbackUnitary
  | .inPlace => if compiled then NativeClaims.pair else NativeClaims.fallbackPair

def dstSlot : Stage → Nat
  | .inPlace => 0
  | .fused | .unitary => 2

def reads (r : Nat) := r % 2 == 1
def writes (r : Nat) := r / 2 == 1

def outputUsedAsInput (compiled : Bool) (shape : Stage) :=
  reads ((roles compiled shape)[dstSlot shape]?.getD 0) ||
    reads ((roles compiled shape)[dstSlot shape + 1]?.getD 0)

def outputWritten (compiled : Bool) (shape : Stage) :=
  writes ((roles compiled shape)[dstSlot shape]?.getD 0) &&
    writes ((roles compiled shape)[dstSlot shape + 1]?.getD 0)

-- For a scratch writer, neither pre-swap input plane nor immutable
-- coefficient/mask may be written. Model these ordered role requirements
-- independently of the compiler capture. Only in-place writes its input.
theorem copied_roles (shape : Stage) :
    roles true shape =
      match shape with
      | .fused => [1, 1, 2, 2]
      | .unitary => [1, 1, 2, 2, 1, 1, 1, 1]
      | .inPlace => [3, 3] := by
  cases shape <;> decide

-- The native logical owner is projected from both genuine Rust swaps.
def next (b : Banks H) (shape : Stage) := ((advance (b,b) shape).1)

def outgoing (s : State H V E) (job : Job V E) := (next s.banks job.shape).active

-- This step is the settled, same-stream host claim projection: a tainted
-- input skips, a destination claim can be discharged by a complete output.
-- Queue completion, disjoint byte ranges, and per-primitive results are premises.
def projectStep (compiled : Bool) (s : State H V E) (job : Job V E) :
    State H V E :=
  let owned := next s.banks job.shape
  let ans := (live s).bind fun value =>
    if outputUsedAsInput compiled job.shape then
      (s.pair owned.active).bind fun _ => job.body value
    else job.body value
  ⟨owned, fun bank =>
    if bank = owned.active ∧ outputWritten compiled job.shape = true then ans else s.pair bank⟩

omit [DecidableEq H] in
theorem output_by_caller (s : State H V E) (j : Job V E) :
    (outgoing s j, ((advance (s.banks,s.banks) j.shape).2.active)) =
      match j.shape with
      | .inPlace => (s.banks.active,s.banks.active)
      | .fused => (s.banks.fused,s.banks.fused)
      | .unitary => (s.banks.unitary,s.banks.unitary) :=
  live_owner s.banks j.shape

theorem faithfully_writes (s : State H V E) (job : Job V E) :
    live (projectStep true s job) = (live s).bind job.body := by
  simp only [live, projectStep, true_and]
  cases job.shape
  all_goals
    simp [outputUsedAsInput, outputWritten, roles, dstSlot, reads, writes,
      NativeClaims.pair, NativeClaims.fused, NativeClaims.unitary]
  simp [next, advance, realSwap, Banks.run]
  cases s.pair s.banks.active <;> rfl

theorem prefix_ownership (s : State H V E) (jobs : List (Job V E))
    (distinct : s.banks.distinct) :
    let b := (jobs.foldl (projectStep true) s).banks
    (b, b) = (jobs.map Job.shape).foldl advance (s.banks, s.banks) ∧ b.distinct := by
  induction jobs generalizing s with
  | nil => exact ⟨rfl, distinct⟩
  | cons job rest ih =>
    have aligned := source_moves_in_pairs (s.banks,s.banks) job.shape ⟨rfl,distinct⟩
    have eq : advance (s.banks,s.banks) job.shape =
        ((projectStep true s job).banks, (projectStep true s job).banks) :=
      Prod.ext rfl aligned.1.symm
    simp only [List.foldl_cons, List.map_cons]
    rw [eq]
    exact ih (projectStep true s job) aligned.2

inductive Failure (E : Type) where
  | backendExecutionFailed : E → Failure E

def finish (fence : Except E Unit) (state : Except E V) : Except (Failure E) V × Nat :=
  match state with
  | .error error => (.error (.backendExecutionFailed error), 0)
  | .ok val =>
    match fence with
    | .error error => (.error (.backendExecutionFailed error), 0)
    | .ok () => (.ok val, 2)

theorem causal_prefix (s : State H V E) (jobs : List (Job V E)) :
    live (jobs.foldl (projectStep true) s) =
      (live s).bind (fun initial => tryStages initial (jobs.map Job.body)) := by
  induction jobs generalizing s with
  | nil => cases h : live s <;> simp [h, tryStages, Except.bind]
  | cons first rest ih =>
    simp only [List.foldl_cons, List.map_cons, ih, faithfully_writes, tryStages]
    cases live s <;> rfl

-- This theorem says more than preserving a live bank index. It connects the
-- whole reached prefix to independently provided semantic primitives.
theorem clean_prefix (s : State H V E) (jobs : List (Job V E)) (initial : V)
    (ideal : Job V E → V → V)
    (hinit : live s = .ok initial)
    (primitive : ∀ job ∈ jobs, ∀ input, job.body input = .ok (ideal job input)) :
    finish (.ok ()) (live (jobs.foldl (projectStep true) s)) =
      (.ok (jobs.foldl (fun value job => ideal job value) initial), 2) := by
  rw [causal_prefix, hinit]
  suffices h : tryStages initial (jobs.map Job.body) =
      .ok (jobs.foldl (fun value job => ideal job value) initial) by
    simp [Except.bind, h, finish]
  clear hinit s
  induction jobs generalizing initial with
  | nil => rfl
  | cons first rest ih =>
    simp only [List.map_cons, List.foldl_cons, tryStages]
    rw [primitive first (by simp) initial]
    exact ih _ (fun job mem => primitive job (by simp [mem]))

-- Both the causal root and the external read boundary are preserved.
theorem causal_no_publish (s : State H V E) (before after : List (Job V E))
    (failed : Job V E) (initial reached : V) (root : E) (fence : Except E Unit)
    (hinit : live s = .ok initial)
    (good : tryStages initial (before.map Job.body) = .ok reached)
    (bad : failed.body reached = .error root) :
    finish fence (live ((before ++ failed :: after).foldl (projectStep true) s)) =
      (.error (.backendExecutionFailed root), 0) := by
  rw [causal_prefix, hinit]
  simp only [Except.bind, List.map_append, List.map_cons]
  rw [terminal_error initial reached (before.map Job.body) (after.map Job.body)
      root failed.body good bad]
  rfl

theorem compiled_repairs (s : State H V E) (job : Job V E) (input result : V)
    (root : E) (different : job.shape ≠ .inPlace)
    (good : live s = .ok input)
    (stale : s.pair (outgoing s job) = .error root)
    (success : job.body input = .ok result) :
    finish (.ok ()) (live (projectStep true s job)) = (.ok result, 2) ∧
    finish (.ok ()) (live (projectStep false s job)) = (.error (.backendExecutionFailed root), 0) := by
  constructor
  · simp [faithfully_writes, good, success, Except.bind, finish]
  · cases h : job.shape
    · exact (different h).elim
    all_goals
      simp [projectStep, outgoing, live, Except.bind, outputUsedAsInput, outputWritten,
        roles, dstSlot, reads, writes, finish, h, NativeClaims.fallbackFused,
        NativeClaims.fallbackUnitary] at stale good ⊢
      rw [good, stale]

#print axioms copied_roles
#print axioms output_by_caller
#print axioms prefix_ownership
#print axioms causal_prefix
#print axioms clean_prefix
#print axioms causal_no_publish
#print axioms compiled_repairs
end MetalCausal
