import GpuTrajectoryAction
import Mathlib.Tactic.Linarith

namespace GpuTrajectoryProtocol

inductive Backend where | metal | cuda
abbrev State (F : Type) := Nat → F × F

-- Isolate the callbacks rather than identify physical memory with a pure
-- state. The guarded native hosts visit ordered branches from one preserved
-- state; the selector implementations and rounded probabilities stay separate.
def weights {E F : Type} (prepare : State F → Nat → Except E (State F))
    (norm : State F → Except E F) (input : State F) (ops : List Nat) : Except E (List F) :=
  ops.mapM fun j => prepare input j >>= norm

def step {E F : Type} (backend : Backend)
    (prepare : State F → Nat → Except E (State F)) (norm : State F → Except E F)
    (choose : List F → Except E Nat) (normalize : State F → F → Except E (State F))
    (outOfBounds : E) (input : State F) (ops : Nat) : Except E (State F) := do
  let ps ← weights prepare norm input (List.range ops)
  let j ← choose ps
  if j ≥ ops then throw outOfBounds else
    let scratch ← prepare input j
    let probability ← match backend with
      | .metal => norm scratch
      | .cuda => match ps[j]? with
        | some p => pure p
        | none => throw outOfBounds
    normalize scratch probability

-- Observable commit. Device scratch changes and RNG advances are not a
-- rollback claim. Only the active state handle is exchanged after the
-- host-visible launch returns success, not after a device completion barrier.
def commit {E F : Type} (original : State F) (update : Except E (State F)) : State F × Except E Unit :=
  match update with
  | .error e => (original, .error e)
  | .ok v => (v, .ok ())

@[simp] theorem failed_keeps_active {E F : Type} (original : State F) (e : E) :
    commit original (.error e) = (original,.error e) := rfl

theorem metal_cuda_same_commit_given_same_successful_weight {E F : Type}
    (prepare : State F → Nat → Except E (State F)) (norm : State F → Except E F)
    (choose : List F → Except E Nat) (normalize : State F → F → Except E (State F))
    (bad : E) (input scratch output : State F) (ops j : Nat) (p : F) (ps : List F)
    (allWeights : weights prepare norm input (List.range ops) = .ok ps)
    (selected : choose ps = .ok j) (active : j < ops) (reapply : prepare input j = .ok scratch)
    (savedWeight : ps[j]? = some p) (freshWeight : norm scratch = .ok p)
    (normalized : normalize scratch p = .ok output) :
    ∀ backend : Backend, commit input (step backend prepare norm choose normalize bad input ops) = (output,.ok ()) := by
  intro backend
  cases backend <;>
    simp [step, allWeights, Bind.bind, Except.bind, selected, Nat.not_le_of_gt active, reapply,
      freshWeight, savedWeight, Pure.pure, Except.pure, normalized, commit]

-- Ideal squared magnitudes. A positive admitted binary32 scalar may be
-- subnormal; the reciprocal root is still well inside the normal f32 range
-- before rounding, when the scalar is interpreted exactly. This is not a
-- proof of GPU norm accumulation, libm or IEEE rounding.
theorem ideal_scale_bounds (p s : ℚ) (positive : 0 < s)
    (low : 1/(2^149 : ℚ) ≤ p) (high : p < 2^128)
    (inverse : p*s*s = 1) : 1/(2^64 : ℚ) < s ∧ s < 2^75 := by
  constructor
  · by_contra! h
    have pow := mul_le_mul_of_nonneg_left h (le_of_lt positive)
    have pow' := mul_le_mul_of_nonneg_right h (by positivity : 0 ≤ 1/(2^64 : ℚ))
    have pl : 0 < p := lt_of_lt_of_le (by positivity) low
    have bound := mul_le_mul_of_nonneg_left (pow.trans pow') pl.le
    have final := mul_lt_mul_of_pos_right high (by positivity :
      0 < 1/(2^64 : ℚ) * (1/(2^64 : ℚ)))
    simp only [← mul_assoc, inverse] at bound
    norm_num at final
    linarith
  · by_contra! h
    have c : 0 < (2^75 : ℚ) := by positivity
    have pow := mul_le_mul_of_nonneg_left h c.le
    have pow' := mul_le_mul_of_nonneg_right h positive.le
    have pp := mul_le_mul_of_nonneg_right low (by positivity : 0 ≤ (2^75 : ℚ)*2^75)
    have pp' := mul_le_mul_of_nonneg_left (pow.trans pow') (show 0 ≤ p from
      le_trans (by positivity) low)
    simp only [← mul_assoc, inverse] at pp'
    norm_num at pp
    linarith

def mass (states : List (ℚ × ℚ)) : ℚ :=
  (states.map (fun (re,im) => re*re + im*im)).sum

theorem scale_mass (entries : List (ℚ × ℚ)) (s p : ℚ)
    (massP : mass entries = p) (inverse : p*s*s = 1) :
    mass (entries.map (fun (re,im) => (re*s,im*s))) = 1 := by
  have linear (l : List (ℚ × ℚ)) :
      mass (l.map (fun (re,im) => (re*s,im*s))) = mass l*s*s := by
    induction l with
    | nil => simp [mass]
    | cons x rest ih =>
      rcases x with ⟨r,i⟩
      simp [mass] at ih ⊢
      rw [ih]
      ring
  rw [linear, massP, inverse]


-- Source branch output goes into distinct scratch storage. Only its matching
-- active lane supplies the normalized result; padded lanes write nothing.
open Lean.Grind in
theorem source_normalizes_applied_cell {R : Type} [Lean.Grind.CommSemiring R]
    (re im : R → ℚ) (zeroRe : re 0 = 0) (zeroIm : im 0 = 0)
    (addRe : ∀ a b, re (a+b) = re a + re b) (addIm : ∀ a b, im (a+b) = im a + im b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (state matrix : Nat → R) (scratch : State ℚ) (n index : Nat) (targets : List Nat)
    (unique : targets.Nodup) (active : index < 2^n) (scale : ℚ)
    (transfer : ∀ v, NativeTrajectory.effect (2^n) (2^targets.length) index targets 0
      (·+·) (·-·) (·*·) (fun i => (re (state i),im (state i))) (fun i => (re (matrix i), im (matrix i))) =
      some (index,v) → scratch index = v) :
    let dim := 2^targets.length
    let v := Kraus.act (List.range dim) (fun r c => matrix (r*dim+c))
      (fun c => state (NativeDensityCell.replaceBits index c targets))
      (NativeDensityCell.extractBits index targets)
    NativeTrajectory.normalize (2^n) index (·*·) scale scratch =
      some (index,(re v*scale,im v*scale)) := by
  dsimp only
  rw [GpuTrajectory.normalize_writes_selected _ _ active]
  have actual := GpuTrajectory.branch_action re im zeroRe zeroIm addRe addIm
    mulRe mulIm n index targets unique active state matrix
  exact congrArg (fun x : ℚ × ℚ => some (index,(x.1*scale,x.2*scale))) (transfer _ actual)

theorem inactive_keeps_padding {F : Type} (physical len dim : Nat) (padding : len ≤ physical)
    (targets : List Nat) (zero scale : F) (add sub mul : F → F → F) (input matrix : State F) :
    NativeTrajectory.effect len dim physical targets zero add sub mul input matrix = none ∧
    NativeTrajectory.normalize len physical mul scale input = none := by
  simp [NativeTrajectory.effect,NativeTrajectory.normalize,Nat.not_lt_of_ge padding]

#print axioms source_normalizes_applied_cell
#print axioms metal_cuda_same_commit_given_same_successful_weight
#print axioms ideal_scale_bounds
#print axioms scale_mass
end GpuTrajectoryProtocol
