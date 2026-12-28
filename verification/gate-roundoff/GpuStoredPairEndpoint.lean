import Mixed
import GpuStoredPairCheck
import Mathlib.Data.Fintype.Prod

namespace GpuStoredPair
open GateRoundoff ActualStoredGpuPair
open scoped BigOperators

/-- Each CUDA iteration keeps the whole assembled order; Metal emits the same
descriptor for a singleton run. This records operands attempted, not success. -/
theorem same_descriptors (d : Descriptor) (ds : List Descriptor) :
    metalAttempt [d] = [d] ∧ cudaAttempts ds = ds := by
  refine ⟨by cases d; rfl, ?_⟩
  induction ds with
  | nil => rfl
  | cons h t ih =>
    cases h
    change _ :: cudaAttempts t = _ :: t
    rw [ih]

def scalarAttempt (route : Route) (d : Descriptor) : Option Descriptor :=
  (match route with
    | .metal => metalAttempt [d]
    | .cuda => cudaAttempts [d]).head?

theorem scalarAttempt_same (route : Route) (d : Descriptor) :
    scalarAttempt route d = some d := by
  have endpoints := same_descriptors d [d]
  cases route <;> simp only [scalarAttempt, endpoints.1, endpoints.2, List.head?_cons]

-- Basis addresses are decoded by the caller; the independent row layout
-- fixes real and imaginary components instead of letting it choose a plane.
private def planeRow {I : Type*} (high : ℕ → I → Bool) (target : ℕ) (i : I × Bool) :
    Fin 4 :=
  if high target i.1 then (if i.2 then 3 else 2) else (if i.2 then 1 else 0)

private def planeInput {I : Type*} (basis : ℕ → I → Bool → I) (target : ℕ)
    (i : I × Bool) (slot : Fin 4) : I × Bool :=
  (basis target i.1 (decide (2 ≤ slot.val)), decide (slot.val % 2 = 1))

/-- Independent typed use of the exported prefix theorem: the ideal bound
uses the assembled target and packed coefficients. The concrete rounded
observation uses the descriptor reaching the launch, not a second,
unrelated list of coefficients or positions. All rows, hence both planes,
are required. Metal here covers singleton launches only. -/
theorem assembled_pair_prefix {I : Type*} [Fintype I] [DecidableEq I]
    (route : Route) (assembled : ℕ → Descriptor)
    (high : ℕ → I → Bool) (basis : ℕ → I → Bool → I)
    (matrix : ℕ → (I × Bool) → (I × Bool) → ℚ) (ref stored : ℕ → (I × Bool) → ℚ)
    (gain K delta magn : ℕ → ℚ) (formats : ℕ → Format) (initial : ℚ)
    (initial₀ : 0 ≤ initial) (positive : ∀ k, 0 ≤ gain k)
    (delta₀ : ∀ k, 0 ≤ delta k) (magn₀ : ∀ k, 0 ≤ magn k)
    (start : ∀ i, |stored 0 i - ref 0 i| ≤ initial)
    (reference : ∀ k i, ref (k+1) i = act (matrix k) (ref k) i)
    (mass : ∀ k i, ∑ j, |matrix k i j| ≤ gain k)
    (change : ∀ k i, ∑ j,
      |lifted (assembled k).packed (planeRow high (assembled k).target) (planeInput basis (assembled k).target) i j -
        matrix k i j| ≤ delta k)
    (bounded : ∀ k j, |stored k j| ≤ magn k)
    (terms : ∀ k i j, |(live route (planeRow high (assembled k).target i) j).value (assembled k).packed
      (fun t => stored k (planeInput basis (assembled k).target i t))| ≤ K k)
    (headroom : ∀ k, 4*K k + 3*(formats k).quantum ≤ (formats k).radius)
    (observed : ∀ k i, (scalarAttempt route (assembled k)).bind (fun d =>
      roundedRow (formats k).round (live route (planeRow high d.target i)) d.packed
        (fun t => stored k (planeInput basis d.target i t))) = some (stored (k+1) i)) :
    ∀ k i, |stored k i - ref k i| ≤
      total gain (fun n => 4 * (formats n).quantum + delta n * magn n) initial k := by
  simp only [scalarAttempt_same, Option.bind] at observed
  exact captured_stored_prefix route (fun k => (assembled k).packed)
    (fun k => planeRow high (assembled k).target) (fun k => planeInput basis (assembled k).target)
    matrix ref stored gain K delta magn formats initial initial₀ positive delta₀ magn₀
    start reference mass change bounded terms headroom observed

-- Bind the captured FMA terms to the same selected scalar descriptor,
-- pair and active output as a successful mixed schedule transition.
open CudaMixed CudaSchedule

def issued (d : Single) : ActualStoredGpuPair.Descriptor :=
  ⟨d.target, ![d.real 0,d.imaginary 0,d.real 1,d.imaginary 1,
               d.real 2,d.imaginary 2,d.real 3,d.imaginary 3]⟩

def lanes (d : Single) (s : State) (out : Nat) : Fin 4 → Rat :=
  let a := pairAt d s out 0
  let b := pairAt d s out 1
  ![a.1,a.2,b.1,b.2]

def lane (d : Single) (out : Nat) (im : Bool) : Fin 4 :=
  if out.testBit d.target then (if im then 3 else 2) else (if im then 1 else 0)

theorem mixed_store (f : Format) (n : Nat) (check : Command → Except E Unit)
    (before after : Banks State) (d : Single)
    (done : step (nativeApply n check) before (independent (.scalar d)) = .ok after)
    (out : Nat) (active : out < 2^n) (im : Bool) (K : Rat)
    (terms : ∀ j, |(live .cuda (lane d out im) j).value (issued d).packed
      (lanes d before.current out)| ≤ K)
    (fits : 4*K + 3*f.quantum ≤ f.radius) :
    ∃ y, ((scalarAttempt .cuda (issued d)).bind fun a =>
      roundedRow f.round (live .cuda (lane d out im)) a.packed
        (lanes d before.current out)) = some y ∧
      Value f (if im then (after.current out).2 else (after.current out).1) y (4*K) 4 := by
  obtain ⟨y,h,bound⟩ := rounded_row f _ _ _ K terms fits
  rw [live_stores_are_complex] at bound
  refine ⟨y,by simpa only [scalarAttempt_same,Option.bind] using h,?_⟩
  simp only [step,independent,nativeApply] at done
  cases hc : check (.scalar d) with
  | error e => simp [hc,Except.map] at done
  | ok u =>
    simp only [hc,Except.map,Except.ok.injEq] at done
    subst after
    simp only [active,↓reduceIte,scalarKernel,NativeCudaMixed.scalar]
    suffices (if im then (scalarKernel d before.current out).2 else
        (scalarKernel d before.current out).1) =
        ∑ j, coefficient (issued d).packed (lane d out im) j * lanes d before.current out j by
      rw [← this] at bound
      exact bound
    cases ht : out.testBit d.target <;> cases im <;>
      simp [sum_four,coefficient,issued,lane,lanes,scalarKernel,NativeCudaMixed.scalar,ht] <;> ring

-- The next input can be the result of any mixed prefix. The suffix, sync
-- and read use this very bank, including when the scalar is the last gate.
theorem mixed_return (f : Format) (n : Nat) (check : Command → Except E Unit)
    (sync read : State → Except E Unit) (fused : Bool)
    (initial before after : Banks State) (prior rest : List Command) (d : Single)
    (reached : run (nativeApply n check) initial (sourceCommands fused prior) = .ok before)
    (done : step (nativeApply n check) before (independent (.scalar d)) = .ok after)
    (valid : d.target < n) (out : Nat) (active : out < 2^n) (im : Bool) (K : Rat)
    (terms : ∀ j, |(live .cuda (lane d out im) j).value (issued d).packed
      (lanes d before.current out)| ≤ K)
    (fits : 4*K + 3*f.quantum ≤ f.radius) :
    sourceReturn n check sync read fused initial (prior ++ .scalar d :: rest) =
      (do
        let finalState ← ideal (CudaMixed.apply n check) after.current rest
        sync finalState
        read finalState
        pure finalState) ∧
    (∀ col, NativeDensityCell.replaceBits out col [d.target] < 2^n) ∧
    ∃ y, ((scalarAttempt .cuda (issued d)).bind fun a =>
      roundedRow f.round (live .cuda (lane d out im)) a.packed
        (lanes d before.current out)) = some y ∧
      Value f (if im then (after.current out).2 else (after.current out).1) y (4*K) 4 := by
  have inside (col : Nat) := GpuDensityLayout.source_replace_in_register n out col [d.target]
    (by simpa using valid) active
  refine ⟨?_,inside,mixed_store f n check before after d done out active im K terms fits⟩
  rw [← circuit_return n check sync read fused after rest]
  simp only [sourceReturn,source_order,List.map_append,List.map_cons] at reached ⊢
  suffices ∀ (ds : List (Dispatch Command)) (s : Banks State),
      run (nativeApply n check) s ds = .ok before →
      run (nativeApply n check) s (ds ++ independent (.scalar d) :: rest.map independent) =
        run (nativeApply n check) after (rest.map independent) by
    rw [this _ _ reached]
  intro ds
  induction ds with
  | nil =>
    intro s h
    cases h
    rw [List.nil_append,run,done]
    rfl
  | cons a ds ih =>
    intro s h
    cases hs : step (nativeApply n check) s a <;>
      simp only [List.cons_append,run,hs,Except.bind] at h ⊢
    · contradiction
    · exact ih _ h

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``mixed_return, ``mixed_store, ``same_descriptors, ``scalarAttempt_same, ``assembled_pair_prefix] do
    let extra := (← Lean.collectAxioms name).filter (fun use => !allowed.contains use)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in {name}: {extra.toList}"
  Lean.logInfo "assembled pair endpoint: foundation axiom allowlist checked"

end GpuStoredPair
