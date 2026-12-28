import ActualShotSchedule
import MidMeasurementSource

namespace ShotSchedule
open MidMeasurement

-- A measurement step is the locally verified probability/select/collapse
-- operation (of its own arity), with one shared ordinal for its three stages.
inductive Command (Row : Type) where
  | gate (run : Row → Row)
  | measure (arity : Nat) (run : Nat → Nat → Nat → Row → Row)

def Command.next (c : Command Row) (ordinal : Nat) : Nat :=
  match c with
  | .gate _ => ordinal
  | .measure .. => ordinal + 1

def Command.apply (c : Command Row) (ordinal shot : Nat) (row : Row) : Row :=
  match c with
  | .gate run => run row
  | .measure arity run => run arity shot ordinal row

-- An identified row keeps its logical shot index, not a local GPU lane.
def batch (rows : List (Nat × Row)) (ordinal : Nat) : List (Command Row) → List (Nat × Row)
  | [] => rows
  | c :: rest =>
    batch (rows.map fun (shot, row) => (shot, c.apply ordinal shot row)) (c.next ordinal) rest

def one (shot : Nat) (row : Row) (ordinal : Nat) : List (Command Row) → Row
  | [] => row
  | c :: rest => one shot (c.apply ordinal shot row) (c.next ordinal) rest

theorem batched_is_independent_shots (rows : List (Nat × Row)) (ordinal : Nat)
    (circuit : List (Command Row)) :
    batch rows ordinal circuit =
      rows.map fun (shot, row) => (shot, one shot row ordinal circuit) := by
  induction circuit generalizing rows ordinal with
  | nil => simp [batch, one]
  | cons c rest ih => simp [batch, one, ih, List.map_map, Function.comp_def]

-- "Clean" concerns current buffer contents at the CubeCL sync boundary,
-- not a physical kernel's completion or a mathematical measurement status.
structure Live where
  re : Bool
  im : Bool
  classical : Bool
  status : Bool

def Live.clean (s : Live) : Bool := s.re && s.im && s.classical && s.status

inductive Enqueue where
  | gate (re im : Bool)
  | measure (probability select collapseRe collapseIm : Bool)

def Enqueue.clean (a : Enqueue) : Bool :=
  match a with
  | .gate re im => re && im
  | .measure probability select collapseRe collapseIm =>
    probability && select && collapseRe && collapseIm

-- All reads named here affect the new claims if a producer failed. A fresh
-- probability/outcome scratch write removes an old claim only if its
-- current inputs are clean. See the pinned launches and vendor boundary.
def Live.advance (s : Live) : Enqueue → Live
  | .gate re im => ⟨s.re && s.im && re, s.re && s.im && im, s.classical, s.status⟩
  | .measure probability select collapseRe collapseIm =>
    let bins := s.re && s.im && probability
    let choice := bins && s.classical && s.status && select
    ⟨s.re && s.im && bins && choice && collapseRe,
      s.re && s.im && bins && choice && collapseIm, choice, choice⟩

theorem advance_clean (s : Live) (a : Enqueue) :
    (s.advance a).clean = (s.clean && a.clean) := by
  cases s
  cases a <;> simp [Live.advance, Live.clean, Enqueue.clean, Bool.and_comm,
    Bool.and_left_comm]

theorem fold_clean (s : Live) (trace : List Enqueue) :
    (trace.foldl Live.advance s).clean = (s.clean && trace.all Enqueue.clean) := by
  induction trace generalizing s with
  | nil => simp
  | cons a rest ih => simp [ih, advance_clean, Bool.and_assoc]

def cpuOut (s : Live) : Nat → Bool
  | 0 => s.re
  | 1 => s.im
  | _ => false

-- The CPU writes classical bits on the host. Sampling and register updates
-- must have returned successfully before the device fence can publish a key.
theorem cpu_required_enqueues (init : Live) (trace : List Enqueue) :
    let s := trace.foldl Live.advance init
    (sourceCpuFence.all (cpuOut s) && s.classical && s.status) =
      (init.clean && trace.all Enqueue.clean) := by
  rw [← fold_clean]
  simp [sourceCpuFence, cpuOut, Live.clean, Bool.and_assoc]

def metalOut (s : Live) (aggregated : Bool) : Nat → Bool
  | 0 | 1 => aggregated && s.classical && s.status -- metadata and counts rows
  | 2 => s.re
  | 3 => s.im
  | _ => false

def cudaOut (s : Live) : Nat → Bool
  | 0 => s.status
  | 1 => s.classical
  | 2 => s.re
  | 3 => s.im
  | _ => false

theorem terminal_metal_sees_required_outputs (s : Live) (aggregated : Bool) :
    sourceMetalFence.all (metalOut s aggregated) = (s.clean && aggregated) := by
  simp [sourceMetalFence, metalOut, Live.clean, Bool.and_comm, Bool.and_left_comm]

theorem terminal_cuda_sees_required_outputs (s : Live) :
    sourceCudaFence.all (cudaOut s) = s.clean := by
  simp [sourceCudaFence, cudaOut, Live.clean, Bool.and_comm, Bool.and_left_comm]

-- The fence cannot be replaced with just histogram buffers: a final
-- collapse enqueues after the key is written and can taint only the state.
theorem terminal_state_only_failure_is_rejected :
    let s := (Live.mk true true true true).advance (.measure true true false false)
    (metalOut s true 0 = true ∧ sourceMetalFence.all (metalOut s true) = false) ∧
      (cudaOut s 0 = true ∧ sourceCudaFence.all (cudaOut s) = false) := by decide

-- Generated terminal fence paths, arbitrary circuit length. Payload shape,
-- transfer and device completion failures are additional independent gates.
theorem metal_required_enqueues (init : Live) (trace : List Enqueue) (aggregate : Bool) :
    sourceMetalFence.all (metalOut (trace.foldl Live.advance init) aggregate) =
      (init.clean && trace.all Enqueue.clean && aggregate) := by
  rw [terminal_metal_sees_required_outputs, fold_clean]

theorem cuda_required_enqueues (init : Live) (trace : List Enqueue) :
    sourceCudaFence.all (cudaOut (trace.foldl Live.advance init)) =
      (init.clean && trace.all Enqueue.clean) := by
  rw [terminal_cuda_sees_required_outputs, fold_clean]

-- The public counts correspond to sequential per-shot final keys. The
-- per-shot gate/measurement functions need not be the same *between* backends.
theorem row_histogram (circuit : List (Command Row)) (rows : List (Nat × Row))
    (keyOf : Row → List Nat) (query : List Nat) :
    let batched := (batch rows 0 circuit).map fun r => keyOf r.2
    let serial := rows.map fun r => keyOf (one r.1 r.2 0 circuit)
    ShotHistogram.lookup query (ShotHistogram.aggregate batched) =
      (serial.filter (· = query)).length := by
  simp only [batched_is_independent_shots, List.map_map, Function.comp_def]
  exact ShotHistogram.count_shots _ _

-- Every actual write in a sample kernel is a first-nonzero latch. A
-- dynamic trace may visit the probability loop many times; its flags need
-- not be modeled to prove that it cannot erase an earlier status.
theorem sample_status_step (prior : Nat) (rule : Nat × Nat)
    (actual : rule ∈ sourceSampleLatches) :
    (if prior = rule.1 then rule.2 else prior) = firstStatus prior rule.2 ∧ rule.2 ≠ 0 := by
  have checked : sourceSampleLatches.all (fun rule => decide (rule.1 = 0 ∧ rule.2 ≠ 0)) = true :=
    by decide
  have ⟨atZero, error⟩ := of_decide_eq_true (List.all_eq_true.mp checked rule actual)
  exact ⟨by simp [atZero, firstStatus], error⟩

theorem sample_status_persists (prior : Nat) (triggered : List (Nat × Nat))
    (actual : ∀ rule ∈ triggered, rule ∈ sourceSampleLatches) :
    triggered.foldl (fun old rule => if old = rule.1 then rule.2 else old) prior = 0 ↔
      prior = 0 ∧ triggered = [] := by
  induction triggered generalizing prior with
  | nil => simp
  | cons rule rest ih =>
    have ⟨step, error⟩ := sample_status_step prior rule (actual rule (by simp))
    have tailSpec := ih (firstStatus prior rule.2) (fun r used => actual r (List.mem_cons_of_mem _ used))
    simp only [List.foldl_cons, step]
    rw [tailSpec]
    by_cases zero : prior = 0
    · simp [firstStatus, zero, error]
    · simp [firstStatus, zero]

-- Claim/transport failure and a nonzero semantic status are distinct.
-- Metal reduces status over all shots; CUDA's loop applies the single
-- status check on each shot before the row enters its local accumulator.
theorem metal_exit_requires_every_shot (init : Live) (trace : List Enqueue)
    (aggregation transport : Bool) (codes : List Nat) :
    (sourceMetalFence.all (metalOut (trace.foldl Live.advance init) aggregation) &&
      transport && sourceMetalOk (codes.foldl sourceMetalStatus 0)) = true ↔
      ((((init.clean = true ∧ trace.all Enqueue.clean = true) ∧
        aggregation = true) ∧ transport = true) ∧ ∀ code ∈ codes, sourceCudaOk code = true) := by
  rw [metal_required_enqueues]
  simp only [Bool.and_eq_true]
  rw [source_status]

theorem cuda_exit_requires_each_completed_shot (init : Live) (trace : List Enqueue)
    (transport : Bool) (code : Nat) :
    (sourceCudaFence.all (cudaOut (trace.foldl Live.advance init)) &&
      transport && sourceCudaOk code) = true ↔
      (((init.clean = true ∧ trace.all Enqueue.clean = true) ∧ transport = true) ∧
        sourceCudaOk code = true) := by
  rw [cuda_required_enqueues]
  simp only [Bool.and_eq_true]

#print axioms batched_is_independent_shots
#print axioms cpu_required_enqueues
#print axioms metal_exit_requires_every_shot
#print axioms cuda_exit_requires_each_completed_shot
#print axioms row_histogram
#print axioms sample_status_persists

end ShotSchedule
