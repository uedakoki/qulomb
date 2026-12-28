import DensityChannelBound
import DensitySampler

namespace DensityChannelResult

open scoped BigOperators

theorem source_finish_order :
    NativeCpuKraus.finish32 = [0,1,2,3] ∧
    NativeCpuKraus.finish64 = [0,1,2,3] := ⟨rfl,rfl⟩

-- The actual CPU runs check the trace, then the requested diagonal, then
-- read and validate Pauli values. One typed error prevents publication.
-- A later check is not an assertion that invalid arithmetic stopped earlier.
def finish {E T D P : Type} (trace : Except E T) (wantDiagonal : Bool)
    (diagonal : Except E D) (pauli : Except E P) : Except E (T × Option D × P) := do
  let t ← trace
  let d ← if wantDiagonal then diagonal.map some else .ok none
  let p ← pauli
  pure (t,d,p)

theorem first_failure {E T D P : Type} (err : E) (t : T) (ask : Bool)
    (trace : Except E T) (diag : Except E D) (pauli : Except E P) :
    finish ((.error err) : Except E T) ask diag pauli = .error err ∧
    finish (.ok t) true ((.error err) : Except E D) pauli = .error err ∧
    finish trace false ((.error err) : Except E D) pauli =
      finish trace false diag pauli := by
  exact ⟨rfl,rfl,by cases trace <;> rfl⟩

-- Each Pauli row uses a unit monomial phase, so its real projection does not
-- amplify the entrywise error. The separately bounded compensated f64 read
-- supplies the final residual, rather than replacing the reduction by sum.
theorem raw_readback {I : Type} (bins : Finset I) (exact stored : I → ℚ) (δ readBudget raw : ℚ)
    (terms : ∀ i ∈ bins, |stored i-exact i| ≤ δ)
    (read : |raw-∑ i ∈ bins, stored i| ≤ readBudget) :
    |raw-∑ i ∈ bins, exact i| ≤ bins.card * δ + readBudget := by
  have change := (Finset.abs_sum_le_sum_abs (fun i => stored i-exact i) bins).trans
    (Finset.sum_le_sum terms)
  rw [Finset.sum_sub_distrib] at change
  simp only [Finset.sum_const, nsmul_eq_mul] at change
  rw [show raw-(∑ i ∈ bins, exact i) = (raw-(∑ i ∈ bins, stored i))+
      ((∑ i ∈ bins, stored i)-(∑ i ∈ bins, exact i)) by ring]
  exact (abs_add_le _ _).trans ((add_le_add read change).trans_eq (add_comm _ _))

-- A sufficiently small certified component error excludes the native
-- negative-diagonal rejection; the host mass test is a different check.
theorem safe_diagonal (p x δ tol : ℚ) (pos : 0 ≤ p) (close : |x-p| ≤ δ)
    (fits : δ ≤ tol) : -tol ≤ x := by
  have near := (abs_le.mp close).1
  linarith

theorem ideal_readback {I : Type} (bins : Finset I) (p q stored y : I → ℚ)
    (M t δ sumError divisionError : ℚ)
    (positive : ∀ i ∈ bins, 0 ≤ p i) (normalized : ∀ i ∈ bins, 0 ≤ q i)
    (massOne : ∑ i ∈ bins, q i = 1)
    (scaling : ∀ i ∈ bins, p i = M*q i) (divisor : 0 < t)
    (cells : ∀ i ∈ bins, |stored i - p i| ≤ δ)
    (sum : |t - ∑ i ∈ bins, max 0 (stored i)| ≤ sumError)
    (division : ∑ i ∈ bins, |t*y i - max 0 (stored i)| ≤ divisionError) :
    t * (∑ i ∈ bins, |y i-q i|) ≤ divisionError + 2*(bins.card*δ) + sumError := by
  apply NoiseDensitySampler.normalized_l1 bins p q (fun i => max 0 (stored i)) y
    normalized massOne scaling divisor _ sum division
  have h := Finset.sum_le_sum (fun i hi =>
    (NoiseDensitySampler.clamp_nonexpansive (stored i) (p i) (positive i hi)).trans (cells i hi))
  simpa only [Finset.sum_const, nsmul_eq_mul] using h

-- Each host result lane multiplies a finite coefficient component by a
-- real native scalar. Applying this separated finite rounded-fold model to
-- a host requires a separate match to that runtime's multiplication and sum.
-- Headroom alone does not give that match or imply CPython overflow rejection.
def weightedLane (r : ℚ → Option ℚ) (start : ℚ) : List (ℚ × ℚ) → Option ℚ
  | [] => some start
  | (coef,value)::rest => do
    let term ← r (coef*value)
    let nextValue ← r (start+term)
    weightedLane r nextValue rest

theorem weighted_refines_zero_padded_dot (r : ℚ → Option ℚ)
    (zero : r 0 = some 0) (fixed : ∀ x y, r x = some y → r y = some y)
    (start : ℚ) (terms : List (ℚ × ℚ)) :
    weightedLane r start terms =
      UnitaryAdmission.gramFold r start (terms.map fun xy => (xy.1*xy.2,0)) := by
  induction terms generalizing start with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨coef,value⟩ := pair
    cases h : r (coef*value) with
    | none => simp [weightedLane, UnitaryAdmission.gramFold, h]
    | some z =>
      have keep := fixed _ _ h
      simp [weightedLane, UnitaryAdmission.gramFold, h, zero, keep, ih]

theorem bounded_weighted_lane (f : GateRoundoff.Format) (terms : List (ℚ × ℚ)) (K : ℚ)
    (Kpos : 0 ≤ K)
    (zero : f.round 0 = some 0)
    (fixed : ∀ x y, f.round x = some y → f.round y = some y)
    (products : ∀ xy ∈ terms, |xy.1*xy.2| ≤ K)
    (headroom : terms.length*(2*K) + (terms.length*4 : ℕ)*f.quantum ≤ f.radius) :
    ∃ value, weightedLane f.round 0 terms = some value ∧
      |value-(terms.map fun xy => xy.1*xy.2).sum| ≤ (terms.length*4 : ℕ)*f.quantum := by
  rw [weighted_refines_zero_padded_dot f.round zero fixed]
  have start : GateRoundoff.Value f 0 0 0 0 := GateRoundoff.exactValue f (by simp)
  have eligible : ∀ pq ∈ terms.map (fun xy => (xy.1*xy.2,0)),
      |pq.1| ≤ K ∧ |pq.2| ≤ K := by
    intro pq hp
    obtain ⟨xy,hxy,rfl⟩ := List.mem_map.mp hp
    exact ⟨products xy hxy, by simpa using Kpos⟩
  have room : 0 + (terms.map (fun xy => (xy.1*xy.2,(0 : ℚ)))).length*(2*K) +
      (0 + (terms.map (fun xy => (xy.1*xy.2,(0 : ℚ)))).length*4 : ℕ)*f.quantum ≤ f.radius := by
    simpa using headroom
  obtain ⟨value, ok, hv⟩ := UnitaryAdmission.dot_error f _ start eligible Kpos room
  exact ⟨value, ok, by simpa [Function.comp_def] using hv.error⟩

#print axioms bounded_weighted_lane
#print axioms source_finish_order
#print axioms first_failure
#print axioms raw_readback
#print axioms ideal_readback

end DensityChannelResult
