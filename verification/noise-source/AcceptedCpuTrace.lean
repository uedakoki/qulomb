import ForwardError
import NativeCpuTrace
import Products
import Mathlib.Tactic.Linarith
open scoped BigOperators
open Finset

namespace AcceptedCpuTrace

-- The left reads K[row,inner]; the right reads K[col,inner]^* and
-- the row-major source plane, separate from the destination.
theorem source_slots (dim row col inner : Nat) :
    NativeCpuTrace.leftCoefficient dim row inner = row*dim+inner ∧
      NativeCpuTrace.rightCoefficient dim col inner = col*dim+inner ∧
      NativeCpuTrace.sourceIndex dim row inner = row*dim+inner :=
  ⟨rfl,rfl,rfl⟩

-- Bounds are on the errors of the finite operations that were actually taken.
-- They do not assert the existence of an in-range result for arbitrary inputs.
private theorem combine (computed a b refA refB ea eb er : ℚ)
    (ha : |a-refA| ≤ ea) (hb : |b-refB| ≤ eb) (hr : |computed-(a+b)| ≤ er) :
    |computed-(refA+refB)| ≤ ea+eb+er := by
  rw [show computed-(refA+refB) = (a-refA)+(b-refB)+(computed-(a+b)) by ring]
  exact ((abs_add_le _ _).trans
    (add_le_add ((abs_add_le _ _).trans (add_le_add ha hb)) hr))

-- For the subtracting lane use the signed second product and signed residual.
-- The checked common complex products use two products followed by one +/-.
theorem component_product (a b p q value η : ℚ)
    (hp : |p-a| ≤ η) (hq : |q-b| ≤ η) (hv : |value-(p+q)| ≤ η) :
    |value-(a+b)| ≤ 3*η := by
  have h := combine value p q a b η η η hp hq hv
  linarith

-- The source LLBC supplies the rounded real subtraction and imaginary
-- addition. These premises concern only the operations on these two inputs.
theorem source_product (add sub mul : ℚ → ℚ → ℚ) (a b x y η : ℚ)
    (ar : |mul a x-a*x| ≤ η) (br : |mul b y-b*y| ≤ η)
    (ai : |mul a y-a*y| ≤ η) (bi : |mul b x-b*x| ≤ η)
    (subRound : |sub (mul a x) (mul b y)-(mul a x-mul b y)| ≤ η)
    (addRound : |add (mul a y) (mul b x)-(mul a y+mul b x)| ≤ η) :
    let z := NoiseProduct.f32 add sub mul (a,b) (x,y)
    NoiseProduct.f64 add sub mul (a,b) (x,y) = z ∧
      |z.1-(a*x-b*y)| ≤ 3*η ∧ |z.2-(a*y+b*x)| ≤ 3*η := by
  dsimp only [NoiseProduct.f32, NoiseProduct.f64]
  have neg : |-(mul b y)-(-(b*y))| ≤ η := by
    rw [show -(mul b y)-(-(b*y)) = -(mul b y-b*y) by ring, abs_neg]
    exact br
  have sr : |sub (mul a x) (mul b y)-(mul a x + -(mul b y))| ≤ η := by
    simpa only [sub_eq_add_neg] using subRound
  have re := component_product (a*x) (-(b*y)) (mul a x) (-(mul b y))
    (sub (mul a x) (mul b y)) η ar neg sr
  refine ⟨rfl, ?_, component_product (a*y) (b*x) (mul a y) (mul b x)
    (add (mul a y) (mul b x)) η ai bi addRound⟩
  simpa only [sub_eq_add_neg] using re

-- The one-target leaf accumulates exactly two contributions, starting at zero.
theorem component_dot (a b termA termB first last η : ℚ)
    (ha : |termA-a| ≤ 3*η) (hb : |termB-b| ≤ 3*η)
    (start : |first-termA| ≤ η) (step : |last-(first+termB)| ≤ η) :
    |last-(a+b)| ≤ 8*η := by
  have hfirst : |first-a| ≤ 4*η := by
    rw [show first-a = (first-termA)+(termA-a) by ring]
    exact ((abs_add_le _ _).trans (add_le_add start ha)).trans (by ring_nf; rfl)
  have h := combine last first termB a b (4*η) (3*η) η hfirst hb step
  linarith

-- For one cell the left dot amplifies the input density error by its absolute
-- row sum. The right dot amplifies that left scratch error again. Each list
-- contains the four real scalar weights for this lane, including the adjoint
-- signs; these are formed from the SAME represented operator as the Gram scan.
theorem cell_budget {L R : Type} (left : Finset L) (right : Finset R)
    (leftCoef : R → L → ℚ) (rightCoef : R → ℚ)
    (idealIn storedIn : R → L → ℚ) (idealScratch storedScratch : R → ℚ)
    (leftGain initial η result returned : ℚ)
    (inputBound : ∀ i ∈ right, ∀ j ∈ left, |storedIn i j - idealIn i j| ≤ initial)
    (initialNonneg : 0 ≤ initial)
    (idealLeft : ∀ i ∈ right, idealScratch i = ∑ j ∈ left, leftCoef i j * idealIn i j)
    (leftRounded : ∀ i ∈ right,
      |storedScratch i - ∑ j ∈ left, leftCoef i j * storedIn i j| ≤ 8*η)
    (leftBound : ∀ i ∈ right, (∑ j ∈ left, |leftCoef i j|) ≤ leftGain)
    (rightRounded : |result - ∑ i ∈ right, rightCoef i * storedScratch i| ≤ 8*η)
    (storeRounded : |returned-result| ≤ η) :
    |returned - ∑ i ∈ right, rightCoef i * idealScratch i| ≤
      9*η + (∑ i ∈ right, |rightCoef i|) * (8*η + leftGain*initial) := by
  have leftError : ∀ i ∈ right, |storedScratch i - idealScratch i| ≤
      8*η + leftGain*initial := by
    intro i hi
    rw [idealLeft i hi]
    exact (NoiseForwardError.one_component left (leftCoef i) (idealIn i) (storedIn i)
      (storedScratch i) (8*η) initial (leftRounded i hi) (inputBound i hi)).trans
      (add_le_add le_rfl (mul_le_mul_of_nonneg_right (leftBound i hi) initialNonneg))
  have rightError := NoiseForwardError.one_component right rightCoef idealScratch storedScratch
    result (8*η) (8*η+leftGain*initial) rightRounded leftError
  rw [show returned - ∑ i ∈ right, rightCoef i * idealScratch i =
    (returned-result) + (result-∑ i ∈ right, rightCoef i * idealScratch i) by ring]
  exact ((abs_add_le _ _).trans (add_le_add storeRounded rightError)).trans (by linarith)

-- The ideal defect comes from the checked Gram comparison and trace identity,
-- not from the public scalar being close to one. The readback bound is the
-- separate compensated f64 error on the real stored diagonal.
theorem raw_trace_budget {I : Type} (basis : Finset I)
    (idealDi storedDi budget : I → ℚ) (before raw defect readback : ℚ)
    (ideal : |(∑ i ∈ basis, idealDi i)-before| ≤ defect)
    (cells : ∀ i ∈ basis, |storedDi i - idealDi i| ≤ budget i)
    (read : |raw - ∑ i ∈ basis, storedDi i| ≤ readback) :
    |raw-before| ≤ defect + (∑ i ∈ basis, budget i) + readback := by
  have cellSum : |(∑ i ∈ basis, storedDi i) - ∑ i ∈ basis, idealDi i| ≤
      ∑ i ∈ basis, budget i := by
    rw [← Finset.sum_sub_distrib]
    exact (abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum cells)
  rw [show raw-before = (raw-∑ i ∈ basis, storedDi i) +
    ((∑ i ∈ basis, storedDi i) - ∑ i ∈ basis, idealDi i) +
    ((∑ i ∈ basis, idealDi i)-before) by ring]
  exact ((abs_add_le _ _).trans
    (add_le_add ((abs_add_le _ _).trans (add_le_add read cellSum)) ideal)).trans (by linarith)

-- Independent norm expansion for K(z,w)=(z+δw,w). This does not consult
-- the implementation's output or stipulate that an accepted channel is TP.
theorem shear_trace (a b x y δ : ℚ) :
    (a+δ*x)^2+(b+δ*y)^2+x^2+y^2 =
      (a^2+b^2+x^2+y^2) + 2*δ*(a*x+b*y) + δ^2*(x^2+y^2) := by ring

#print axioms source_slots
#print axioms component_product
#print axioms source_product
#print axioms component_dot
#print axioms cell_budget
#print axioms raw_trace_budget
#print axioms shear_trace

end AcceptedCpuTrace
