import ActualGpuShotPublication
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace GpuShotPublication
open ActualGpuShotPublication

inductive Fault where
  | backend
  | allocation (requested : Nat)
  | quota (requested limit : Nat)
  deriving DecidableEq, Repr

-- ExecutionError exposes a stable code/category and optional resource
-- metadata, not internal measurement status messages.
structure ErrorView where
  code : String
  category : String
  requested : Option Nat := none
  limit : Option Nat := none
  deriving DecidableEq, Repr

def publicError (fault : Fault) : ErrorView :=
  match fault with
  | .backend =>
    let code := publicCodes[0]?.getD ("", "")
    ⟨code.1, code.2, none, none⟩
  | .allocation requested =>
    let code := publicCodes[1]?.getD ("", "")
    ⟨code.1, code.2, some requested, none⟩
  | .quota requested limit =>
    let code := publicCodes[2]?.getD ("", "")
    ⟨code.1, code.2, some requested, some limit⟩

theorem preserves_public_error (requested limit : Nat) :
    publicError .backend = ⟨"backend_execution_failed", "runtime", none, none⟩ ∧
    publicError (.allocation requested) =
      ⟨"resource_allocation_failed", "resource", some requested, none⟩ ∧
    publicError (.quota requested limit) =
      ⟨"resource_limit_exceeded", "resource", some requested, some limit⟩ := ⟨rfl, rfl, rfl⟩

abbrev Effects := String → Except Fault Unit

-- Project only host reachability. The supplied replies are from the real
-- phase's callbacks on the same owners, not a simulation of fence or device.
def visit (effect : Effects) : List String → List String × Except Fault Unit
  | [] => ([], .ok ())
  | phase :: rest =>
    match effect phase with
    | .error fault => ([phase], .error fault)
    | .ok () =>
      let done := visit effect rest
      (phase :: done.1, done.2)

theorem first_error (effect : Effects) (before after : List String) (phase : String) (fault : Fault)
    (passed : ∀ step ∈ before, effect step = .ok ()) (failed : effect phase = .error fault) :
    visit effect (before ++ phase :: after) = (before ++ [phase], .error fault) := by
  induction before with
  | nil => simp [visit, failed]
  | cons p ps ih =>
    have next := ih (fun step h => passed step (List.mem_cons_of_mem _ h))
    simp [visit, passed p (by simp), next]

-- A successful table comes from the checked owners. These are distinct host
-- orders, not a global device clock.
theorem actual_host_order :
    metalStages = ["gates", "aggregate", "fence", "metadata", "metadataShape", "status",
      "prefix", "rowsRead", "rowsShape", "decode"] ∧
    cudaStages = ["initialize", "gates", "fence", "statusRead", "status",
      "rowsRead", "key", "insert"] := ⟨rfl, rfl⟩

def firstStatus (codes : List Nat) : Nat :=
  codes.foldl (fun old code => if (latchFirst = false ∨ old = 0) ∧ code ≠ 0 then code else old) 0

theorem metal_first_nonzero_row (codes : List Nat) :
    firstStatus codes = (codes.find? (· != 0)).getD 0 := by
  have latch : latchFirst = true := rfl
  have keep (old : Nat) (nonzero : old ≠ 0) (rows : List Nat) :
      rows.foldl (fun x code => if x = 0 ∧ code ≠ 0 then code else x) old = old := by
    induction rows with
    | nil => rfl
    | cons code rest ih => simp [nonzero, ih]
  unfold firstStatus
  simp only [latch, Bool.true_eq_false, false_or]
  induction codes with
  | nil => rfl
  | cons code rest ih =>
    by_cases zero : code = 0
    · simp [zero, ih]
    · simp [zero, keep code zero rest]

def publish (rows : List α) (checks : Except Fault Unit) : Except ErrorView (List α) :=
  match checks with
  | .ok () => .ok rows
  | .error fault => .error (publicError fault)

-- The read supplies the raw status; its interpretation does not come from
-- a caller-provided success flag. A failed read or fence preempts status.
def checkStatus (effect : Effects) (status : Nat) : Effects := fun phase =>
  if phase = "status" then
    if status = 0 then .ok () else .error .backend
  else effect phase

def metalPublish (effect : Effects) (codes : List Nat) (rows : List α) :
    Except ErrorView (List α) :=
  publish rows (visit (checkStatus effect (firstStatus codes)) metalStages).2

-- Each observed CUDA unit is a batch. Its code is the first nonzero status
-- in row order, or zero when no row failed.
abbrev Shot := Effects × Nat

def observedShot (shot : Shot) : List String × Except Fault Unit :=
  visit (checkStatus shot.1 shot.2) cudaStages

def cudaShots : List Shot → Except Fault Unit
  | [] => .ok ()
  | shot :: later => (observedShot shot).2 >>= fun _ => cudaShots later

def cudaPublish (shots : List Shot) (rows : List α) : Except ErrorView (List α) :=
  publish rows (cudaShots shots)

theorem metal_first_checked_status (effect : Effects) (rows : List α) (codes : List Nat) (code : Nat)
    (before : ∀ step ∈ ["gates", "aggregate", "fence", "metadata", "metadataShape"],
      effect step = .ok ()) (first : codes.find? (· != 0) = some code) (nonzero : code ≠ 0) :
    visit (checkStatus effect (firstStatus codes)) metalStages =
      (["gates", "aggregate", "fence", "metadata", "metadataShape", "status"], .error .backend) ∧
    metalPublish effect codes rows = .error (publicError .backend) := by
  have reached : firstStatus codes = code := by simp [metal_first_nonzero_row, first]
  have seen : visit (checkStatus effect (firstStatus codes)) metalStages =
      (["gates", "aggregate", "fence", "metadata", "metadataShape", "status"],
        .error .backend) := by
    exact first_error _ ["gates", "aggregate", "fence", "metadata", "metadataShape"]
      ["prefix", "rowsRead", "rowsShape", "decode"] "status" .backend
      (by intro step h; have p := before step h
          simp at h
          rcases h with h | h | h | h | h <;> subst step <;> exact p)
      (by simp [checkStatus, reached, nonzero])
  exact ⟨seen, by simp [metalPublish, seen, publish]⟩

theorem cuda_first_checked_status (effect : Effects) (code : Nat) (nonzero : code ≠ 0)
    (before : ∀ step ∈ ["initialize", "gates", "fence", "statusRead"], effect step = .ok ()) :
    observedShot (effect, code) =
      (["initialize", "gates", "fence", "statusRead", "status"], .error .backend) :=
  first_error _ ["initialize", "gates", "fence", "statusRead"]
    ["rowsRead", "key", "insert"] "status" .backend
    (by intro step h; have p := before step h
        simp at h
        rcases h with h | h | h | h <;> subst step <;> exact p)
    (by simp [checkStatus, nonzero])

theorem cuda_no_partial_after_failed_shot (before after : List Shot) (shot : Shot)
    (rows : List α) (fault : Fault)
    (prior : ∀ effect ∈ before, (observedShot effect).2 = .ok ())
    (failed : (observedShot shot).2 = .error fault) :
    cudaPublish (before ++ shot :: after) rows = .error (publicError fault) := by
  unfold cudaPublish
  induction before with
  | nil => simp [cudaShots, failed, Bind.bind, Except.bind, publish]
  | cons head tail ih =>
    have previous := prior head (by simp)
    simpa [cudaShots, previous, Bind.bind, Except.bind] using
      (ih (fun effect h => prior effect (List.mem_cons_of_mem _ h)))

-- Arbitrary reached host failures, including fence/read errors before
-- status, preserve their exact payload. Successful prefix and operation
-- position are the premises; no premise supplies an already chosen error.
theorem metal_public_first_failure (effect : Effects) (codes : List Nat) (rows : List α)
    (before after : List String) (phase : String) (fault : Fault)
    (ordered : metalStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus effect (firstStatus codes) step = .ok ())
    (failed : checkStatus effect (firstStatus codes) phase = .error fault) :
    metalPublish effect codes rows = .error (publicError fault) := by
  unfold metalPublish
  rw [ordered, first_error _ before after phase fault passed failed]
  rfl

theorem cuda_public_first_failure (previous later : List Shot) (shot : Shot) (rows : List α)
    (before after : List String) (phase : String) (fault : Fault)
    (prior : ∀ earlier ∈ previous, (observedShot earlier).2 = .ok ())
    (ordered : cudaStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus shot.1 shot.2 step = .ok ())
    (failed : checkStatus shot.1 shot.2 phase = .error fault) :
    cudaPublish (previous ++ shot :: later) rows = .error (publicError fault) := by
  refine cuda_no_partial_after_failed_shot previous later shot rows fault prior ?_
  unfold observedShot
  rw [ordered, first_error _ before after phase fault passed failed]

theorem cuda_status_failure_returns_no_rows
    (previous later : List Shot) (effect : Effects) (code : Nat) (rows : List α)
    (passed : ∀ shot ∈ previous, (observedShot shot).2 = .ok ())
    (before : ∀ step ∈ ["initialize", "gates", "fence", "statusRead"], effect step = .ok ())
    (nonzero : code ≠ 0) :
    cudaPublish (previous ++ (effect, code) :: later) rows =
      .error ⟨"backend_execution_failed", "runtime", none, none⟩ := by
  have seen := cuda_first_checked_status effect code nonzero before
  exact cuda_no_partial_after_failed_shot previous later (effect, code) rows .backend passed
    (congrArg Prod.snd seen)

-- This type is independent of the just-proved declaration. Do not merely
-- check that an endpoint exists or admits an axiom report.
example (effect : Effects) (rows : List α) (codes : List Nat) (code : Nat)
    (before : ∀ step ∈ ["gates", "aggregate", "fence", "metadata", "metadataShape"],
      effect step = .ok ()) (first : codes.find? (· != 0) = some code) (nonzero : code ≠ 0) :
    metalPublish effect codes rows = .error ⟨"backend_execution_failed", "runtime", none, none⟩ :=
  (metal_first_checked_status effect rows codes code before first nonzero).2

example (previous later : List Shot) (effect : Effects) (code : Nat) (rows : List α)
    (passed : ∀ shot ∈ previous, (observedShot shot).2 = .ok ())
    (before : ∀ step ∈ ["initialize", "gates", "fence", "statusRead"], effect step = .ok ())
    (nonzero : code ≠ 0) :
    cudaPublish (previous ++ (effect, code) :: later) rows =
      .error ⟨"backend_execution_failed", "runtime", none, none⟩ :=
  cuda_status_failure_returns_no_rows previous later effect code rows passed before nonzero

-- Independent of both publication wrappers and the source error adapter:
-- the public resource payload comes from the original reached fault.
private def expectedError (fault : Fault) : ErrorView :=
  match fault with
  | .backend => ⟨"backend_execution_failed", "runtime", none, none⟩
  | .allocation requested => ⟨"resource_allocation_failed", "resource", some requested, none⟩
  | .quota requested limit => ⟨"resource_limit_exceeded", "resource", some requested, some limit⟩

private theorem public_error_matches_expected (fault : Fault) :
    publicError fault = expectedError fault := by
  cases fault with
  | backend => exact (preserves_public_error 0 0).1
  | allocation n => exact (preserves_public_error n 0).2.1
  | quota n limit => exact (preserves_public_error n limit).2.2

example (effect : Effects) (codes : List Nat) (rows : List α)
    (before after : List String) (phase : String) (fault : Fault)
    (ordered : metalStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus effect (firstStatus codes) step = .ok ())
    (failed : checkStatus effect (firstStatus codes) phase = .error fault) :
    metalPublish effect codes rows = .error (expectedError fault) := by
  rw [metal_public_first_failure effect codes rows before after phase fault ordered passed failed,
    public_error_matches_expected]

example (previous later : List Shot) (shot : Shot) (rows : List α)
    (before after : List String) (phase : String) (fault : Fault)
    (prior : ∀ earlier ∈ previous, (observedShot earlier).2 = .ok ())
    (ordered : cudaStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus shot.1 shot.2 step = .ok ())
    (failed : checkStatus shot.1 shot.2 phase = .error fault) :
    cudaPublish (previous ++ shot :: later) rows = .error (expectedError fault) := by
  rw [cuda_public_first_failure previous later shot rows before after phase fault prior ordered passed failed,
    public_error_matches_expected]

-- A positive status and a simultaneous failing later read. This tiny control
-- invokes no GPU/allocator; with reversed source order it picks a distinct
-- public code AND different structured bytes.
def competing (phase : String) : Except Fault Unit :=
  if phase = "rowsRead" then .error (.allocation 64) else .ok ()

example :
    metalPublish competing [0, 5, 7] [7] =
      .error ⟨"backend_execution_failed", "runtime", none, none⟩ ∧
    cudaPublish [(fun _ => .ok (), 0), (competing, 5)] [7] =
      .error ⟨"backend_execution_failed", "runtime", none, none⟩ := ⟨rfl, rfl⟩

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``preserves_public_error, ``first_error, ``actual_host_order,
      ``metal_first_nonzero_row, ``metal_first_checked_status, ``cuda_first_checked_status,
      ``cuda_no_partial_after_failed_shot, ``cuda_status_failure_returns_no_rows,
      ``metal_public_first_failure, ``cuda_public_first_failure] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun name => !allowed.contains name)
    unless extra.isEmpty do Lean.throwError m!"unexpected GPU shot publication axiom {endpoint}: {extra}"
  Lean.logInfo "GPU shot publication: actual phase order and first observed errors checked"

end GpuShotPublication
