import ActualStoredGpuPair
import CudaSchedule
import MetalSchedule
import Lean.Util.CollectAxioms

namespace GpuStoredPair
open GateRoundoff
open scoped BigOperators

inductive Route where
  | cuda
  | metal

def live (route : Route) (out : Fin 4) : Row :=
  match route with
  | .cuda => ActualStoredGpuPair.cuda out
  | .metal => ActualStoredGpuPair.metal out

theorem live_stores_are_complex (route : Route) (i : Fin 4)
    (c : Fin 8 → ℚ) (x : Fin 4 → ℚ) :
    (∑ j, (live route i j).value c x) = ∑ j, coefficient c i j * x j := by
  cases route <;> fin_cases i <;> simp [sum_four, live, ActualStoredGpuPair.cuda,
    ActualStoredGpuPair.metal, Term.value, Term.factor, coefficient] <;> ring

-- Both backend launchers are in-place at this scalar boundary, regardless
-- of whether the plan is direct or supplies an assembled target matrix.
-- This does not assert identical Metal and CUDA grouping for other stages.
theorem same_pair_owners {H : Type} (metal : MetalSchedule.Banks H) (cuda : CudaSchedule.Owner) :
    ((MetalSchedule.advance (metal,metal) .inPlace).1.active,
      (MetalSchedule.advance (metal,metal) .inPlace).2.active) = (metal.active,metal.active) ∧
    CudaSchedule.sourcePlaneStep false cuda = cuda := by
  exact ⟨MetalSchedule.live_owner metal .inPlace, by cases cuda; rfl⟩

-- No arithmetic premise is required of any suffix after the first typed
-- launch/observation failure. These are the existing host result models.
theorem first_typed_failure {V E G : Type}
    (before after : List (V → Except E V)) (initial atError : V)
    (failed : V → Except E V) (cause : E)
    (prior : MetalSchedule.tryStages initial before = .ok atError)
    (metalError : failed atError = .error cause)
    (apply : V → G → Except E V) (cuda : CudaSchedule.Banks V)
    (stage : CudaSchedule.Dispatch G) (suffix : List (CudaSchedule.Dispatch G))
    (cudaError : CudaSchedule.step apply cuda stage = .error cause) :
    MetalSchedule.tryStages initial (before ++ failed :: after) = .error cause ∧
    CudaSchedule.run apply cuda (stage :: suffix) = .error cause :=
  ⟨MetalSchedule.terminal_error initial atError before after cause failed prior metalError,
    CudaSchedule.no_result_after_failure apply cuda stage suffix cudaError⟩

-- Fix one backend for the whole reached prefix. Primitive observations
-- bind its ordered f32 evaluation to the same reviewed pair; the local
-- error witness required by checked_schedule is constructed, not assumed.
theorem captured_stored_prefix {I : Type*} [Fintype I] [DecidableEq I] (route : Route)
    (coeff : ℕ → Fin 8 → ℚ)
    (out : ℕ → I → Fin 4) (input : ℕ → I → Fin 4 → I)
    (matrix : ℕ → I → I → ℚ) (ref stored : ℕ → I → ℚ)
    (gain K delta magn : ℕ → ℚ) (formats : ℕ → Format) (initial : ℚ)
    (initial₀ : 0 ≤ initial) (positive : ∀ k, 0 ≤ gain k)
    (delta₀ : ∀ k, 0 ≤ delta k) (magn₀ : ∀ k, 0 ≤ magn k)
    (start : ∀ i, |stored 0 i - ref 0 i| ≤ initial)
    (reference : ∀ k i, ref (k+1) i = act (matrix k) (ref k) i)
    (mass : ∀ k i, ∑ j, |matrix k i j| ≤ gain k)
    (change : ∀ k i, ∑ j, |lifted (coeff k) (out k) (input k) i j - matrix k i j| ≤ delta k)
    (bounded : ∀ k j, |stored k j| ≤ magn k)
    (terms : ∀ k i j, |(live route (out k i) j).value (coeff k) (fun t => stored k (input k i t))| ≤ K k)
    (headroom : ∀ k, 4*K k + 3*(formats k).quantum ≤ (formats k).radius)
    (observed : ∀ k i, roundedRow (formats k).round (live route (out k i)) (coeff k)
      (fun t => stored k (input k i t)) = some (stored (k+1) i)) :
    ∀ k i, |stored k i - ref k i| ≤
      total gain (fun n => 4 * (formats n).quantum + delta n * magn n) initial k :=
  schedule_from_captured_rows (fun _ => live route) (fun _ => live_stores_are_complex route)
    coeff out input matrix ref stored gain K delta magn formats initial initial₀ positive delta₀
    magn₀ start reference mass change bounded terms headroom observed

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``live_stores_are_complex, ``captured_stored_prefix, ``same_pair_owners, ``first_typed_failure] do
    let extra := (← Lean.collectAxioms name).filter (fun use => !allowed.contains use)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in {name}: {extra.toList}"
  Lean.logInfo "stored pair endpoints: foundation axiom allowlist checked"

end GpuStoredPair
