import NativeRotationStage
import ScalarAngle
import GateRoundoff
import Mathlib.Tactic.FinCases

namespace NamedAngleEgress
open NativeRotationStage
open scoped BigOperators

abbrev Phase := ℚ × ℚ

-- Independent U convention: columns [c, s·e^iφ] and
-- [-s·e^iλ, c·e^i(φ+λ)]. U1 is diag(1,e^iλ).
-- The intended exact combined phase is complex multiplication, not
-- a floating-point angle addition.
def scale (round : ℚ → ℚ) (a : ℚ) (p : Phase) : Phase :=
  (round (a*p.1), round (a*p.2))

def matrix (round : ℚ → ℚ) (c s : ℚ) (p l pl : Phase) : List Phase :=
  [(c,0), scale round (-s) l, scale round s p, scale round c pl]

def reference (c s : ℚ) (p l : Phase) : List Phase :=
  matrix id c s p l (ScalarAngle.phaseMul p l)

theorem u1_source (l : Phase) :
    sourceU1 l = reference 1 0 (1,0) l := by
  simp [sourceU1, reference, matrix, scale, ScalarAngle.phaseMul]

theorem u2_source (round : ℚ → ℚ) (h : ℚ) (p l pl : Phase) :
    sourceU2 round h p l pl = matrix round h h p l pl := rfl

theorem u3_source (round : ℚ → ℚ) (c s : ℚ) (p l pl : Phase) :
    sourceU3 round c s p l pl = matrix round c s p l pl := by
  simp [sourceU3, matrix, scale, mul_comm, mul_neg]

def closePair (actual ideal : Phase) (ε : ℚ) : Prop :=
  ScalarAngle.close actual.1 ideal.1 ε ∧ ScalarAngle.close actual.2 ideal.2 ε

def boundedOne (x : Phase) : Prop :=
  (-1 ≤ x.1 ∧ x.1 ≤ 1) ∧ (-1 ≤ x.2 ∧ x.2 ≤ 1)

private theorem close_budget {a b u v : ℚ} (h : ScalarAngle.close a b u) (η : u ≤ v) :
    ScalarAngle.close a b v := by
  unfold ScalarAngle.close at *
  constructor <;> linarith [h.1, h.2]

private theorem close_neg {a b e : ℚ} (h : ScalarAngle.close a b e) :
    ScalarAngle.close (-a) (-b) e := by
  unfold ScalarAngle.close at *
  constructor <;> linarith [h.1, h.2]

private theorem rounded_scale (round : ℚ → ℚ)
    {x x₀ : ℚ} {p p₀ : Phase} {ex ep η : ℚ}
    (small : -1 ≤ x ∧ x ≤ 1) (bounded : boundedOne p₀)
    (dx : ScalarAngle.close x x₀ ex) (dp : closePair p p₀ ep)
    (r₁ : ScalarAngle.close (round (x*p.1)) (x*p.1) η)
    (r₂ : ScalarAngle.close (round (x*p.2)) (x*p.2) η) :
    closePair (scale round x p) (scale id x₀ p₀) (ex+ep+η) := by
  have one := ScalarAngle.real_product_error small bounded.1 dx dp.1
  have two := ScalarAngle.real_product_error small bounded.2 dx dp.2
  rcases one with ⟨a,b⟩
  rcases two with ⟨c,d⟩
  rcases r₁ with ⟨lo,hi⟩
  rcases r₂ with ⟨lo',hi'⟩
  unfold closePair ScalarAngle.close scale
  dsimp
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩


-- Bound the combined coefficient from *separately* evaluated phases.
-- Only the four products and two final combinations need the supplied
-- finite local envelope. The parameters do not assert any libm bound.
theorem combined_phase_budget (r : ℚ → ℚ) (p l p₀ l₀ : Phase) (ε η : ℚ)
    (phi : closePair p p₀ ε) (lambda : closePair l l₀ ε)
    (left : boundedOne p) (right : boundedOne l₀)
    (products : ∀ a ∈ [p.1,p.2], ∀ b ∈ [l.1,l.2],
      ScalarAngle.close (r (a*b)) (a*b) η)
    (re : ScalarAngle.close (sourcePhaseProduct r p l).1 (r (p.1*l.1)-r (p.2*l.2)) η)
    (im : ScalarAngle.close (sourcePhaseProduct r p l).2 (r (p.2*l.1)+r (p.1*l.2)) η) :
    closePair (sourcePhaseProduct r p l) (ScalarAngle.phaseMul p₀ l₀) (4*ε+3*η) := by
  have prr := ScalarAngle.real_product_error left.1 right.1 phi.1 lambda.1
  have pii := ScalarAngle.real_product_error left.2 right.2 phi.2 lambda.2
  have pir := ScalarAngle.real_product_error left.2 right.1 phi.2 lambda.1
  have pri := ScalarAngle.real_product_error left.1 right.2 phi.1 lambda.2
  have rr := products p.1 (by simp) l.1 (by simp)
  have ii := products p.2 (by simp) l.2 (by simp)
  have ir := products p.2 (by simp) l.1 (by simp)
  have ri := products p.1 (by simp) l.2 (by simp)
  unfold ScalarAngle.close at prr pii pir pri rr ii ir ri re im
  unfold closePair ScalarAngle.close ScalarAngle.phaseMul
  dsimp
  exact ⟨⟨by linarith [prr.1, pii.2, rr.1, ii.2, re.1],
      by linarith [prr.2, pii.1, rr.2, ii.1, re.2]⟩,
    ⟨by linarith [pir.1, pri.1, ir.1, ri.1, im.1],
      by linarith [pir.2, pri.2, ir.2, ri.2, im.2]⟩⟩

-- A uniform egress bound for all four *complex* coefficients. In U2
-- c=s=h and εθ includes the represented 1/√2 constant discrepancy.
-- In U3 εθ includes the half-angle and libm discrepancy. εphase is the
-- local bound supplied by the separately verified phase product (not
-- presumed equal to the input trig bound).
theorem matrix_budget (round : ℚ → ℚ)
    (c s c₀ s₀ εθ εtrig εphase η : ℚ) (p l pl p₀ l₀ : Phase)
    (theta : closePair (c,s) (c₀,s₀) εθ)
    (thetaBound : boundedOne (c,s))
    (phi : closePair p p₀ εtrig) (lambda : closePair l l₀ εtrig)
    (combined : closePair pl (ScalarAngle.phaseMul p₀ l₀) εphase)
    (lBound : boundedOne l₀) (pBound : boundedOne p₀)
    (combinedBound : boundedOne (ScalarAngle.phaseMul p₀ l₀))
    (rounds : ∀ x ∈ ([-s,s,c] : List ℚ), ∀ z ∈ [l.1,l.2,p.1,p.2,pl.1,pl.2],
      ScalarAngle.close (round (x*z)) (x*z) η) :
    List.Forall₂ (fun a b => closePair a b (εθ+max εtrig εphase+η))
      (matrix round c s p l pl) (reference c₀ s₀ p₀ l₀) := by
  have maxActual := le_max_left εtrig εphase
  have maxCombined := le_max_right εtrig εphase
  have e0 : 0 ≤ max εtrig εphase + η := by
    have e := phi.1
    have n := rounds (-s) (by simp) l.1 (by simp)
    rcases e with ⟨elo,ehi⟩
    rcases n with ⟨nlo,nhi⟩
    linarith
  have first : closePair (c,0) (c₀,0) (εθ+max εtrig εphase+η) := by
    refine ⟨close_budget theta.1 (by linarith), ?_⟩
    have t := theta.1
    rcases t with ⟨lo,hi⟩
    unfold ScalarAngle.close
    dsimp
    constructor <;> linarith
  have negative : -1 ≤ -s ∧ -s ≤ 1 := by
    obtain ⟨lo,hi⟩ := thetaBound.2
    exact ⟨by linarith, by linarith⟩
  have toL := rounded_scale round negative lBound (close_neg theta.2)
    ⟨close_budget lambda.1 maxActual, close_budget lambda.2 maxActual⟩
    (rounds (-s) (by simp) l.1 (by simp)) (rounds (-s) (by simp) l.2 (by simp))
  have toP := rounded_scale round thetaBound.2 pBound theta.2
    ⟨close_budget phi.1 maxActual, close_budget phi.2 maxActual⟩
    (rounds s (by simp) p.1 (by simp)) (rounds s (by simp) p.2 (by simp))
  have toCombined := rounded_scale round thetaBound.1 combinedBound theta.1
    ⟨close_budget combined.1 maxCombined, close_budget combined.2 maxCombined⟩
    (rounds c (by simp) pl.1 (by simp)) (rounds c (by simp) pl.2 (by simp))
  exact .cons first (.cons toL (.cons toP (.cons toCombined .nil)))


-- Hand off componentwise stored-coefficient error, including the
-- independent final f32 cast where applicable, to the existing
-- real-row schedule budget. No unitarity is ascribed to stored values.
theorem row_budget (native ideal : Fin 4 → ℚ) (budget : ℚ)
    (each : ∀ i, |native i - ideal i| ≤ budget) :
    ∑ i, |native i - ideal i| ≤ 4*budget := by
  calc
    _ ≤ ∑ _i : Fin 4, budget := Finset.sum_le_sum (fun i _ => each i)
    _ = 4*budget := by simp


/-- The cast error is charged once, after the actual binary64 products. -/
theorem cast_budget (cast : ℚ → ℚ) (a b : Phase) (before castError : ℚ)
    (prior : closePair a b before)
    (re : ScalarAngle.close (cast a.1) a.1 castError)
    (im : ScalarAngle.close (cast a.2) a.2 castError) :
    closePair (cast a.1,cast a.2) b (before+castError) := by
  obtain ⟨⟨ar,br⟩,⟨ai,bi⟩⟩ := prior
  obtain ⟨cr,dr⟩ := re
  obtain ⟨ci,di⟩ := im
  unfold closePair ScalarAngle.close
  dsimp
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩


def actualCast (cast : ℚ → ℚ) (matrix : List Phase) : List Phase :=
  let planes := source32 cast (matrix.map Prod.fst, matrix.map Prod.snd)
  planes.1.zip planes.2

theorem actual_cast_budget (cast : ℚ → ℚ) (actual ideal : List Phase) (before castError : ℚ)
    (prior : List.Forall₂ (fun a b => closePair a b before) actual ideal)
    (rounds : ∀ a ∈ actual, closePair (cast a.1,cast a.2) a castError) :
    List.Forall₂ (fun a b => closePair a b (before+castError)) (actualCast cast actual) ideal := by
  induction prior with
  | nil => exact .nil
  | cons near tail ih =>
    rename_i a b as bs
    have tailRounds : ∀ x ∈ as, closePair (cast x.1,cast x.2) x castError :=
      fun x mem => rounds x (List.mem_cons_of_mem _ mem)
    have current := rounds a (by simp)
    exact .cons (cast_budget cast a b before castError near current.1 current.2) (ih tailRounds)

/-- Existing execution error can be charged separately. This connects the
    four coefficient operands of a real-expanded row to the same per-row
    term used in `checked_schedule`. -/
theorem coefficient_action (native ideal : Fin 4 → Fin 4 → ℚ) (stored : Fin 4 → ℚ)
    (budget magnitude : ℚ) (nonneg : 0 ≤ magnitude)
    (each : ∀ i j, |native i j - ideal i j| ≤ budget)
    (bounded : ∀ i, |stored i| ≤ magnitude) (i : Fin 4) :
    |GateRoundoff.act native stored i - GateRoundoff.act ideal stored i| ≤
        (4*budget)*magnitude :=
  GateRoundoff.row_coefficient_gain ideal native stored nonneg
    (fun j => row_budget (native j) (ideal j) budget (each j)) bounded i


/-- Real lanes are low.re, low.im, high.re, high.im, as in the
    existing pair action. The independent reference and represented source
    supply the same row-major slot, not two copies of the source. -/
def expanded (coeffs : List Phase) (out input : Fin 4) : ℚ :=
  let z := coeffs[(out.val / 2) * 2 + input.val / 2]?.getD (0,0)
  if out.val % 2 = 0 then
    if input.val % 2 = 0 then z.1 else -z.2
  else
    if input.val % 2 = 0 then z.2 else z.1

/-- Reference complex matrix action: each output is the sum of two
    complex products on the same input pair, not an expanded-row formula. -/
def complexAction (coeffs : List Phase) (stored : Fin 4 → ℚ) (out : Fin 4) : ℚ :=
  let first := if out.val < 2 then 0 else 2
  let low := ScalarAngle.phaseMul (coeffs[first]?.getD (0,0)) (stored 0,stored 1)
  let high := ScalarAngle.phaseMul (coeffs[first+1]?.getD (0,0)) (stored 2,stored 3)
  if out.val % 2 = 0 then low.1 + high.1 else low.2 + high.2

theorem expanded_matches_complex (coeffs : List Phase) (stored : Fin 4 → ℚ) (i : Fin 4) :
    GateRoundoff.act (expanded coeffs) stored i = complexAction coeffs stored i := by
  have lanes : (Finset.univ : Finset (Fin 4)) = {0,1,2,3} := by decide
  fin_cases i <;> norm_num [GateRoundoff.act, lanes, Finset.sum_insert, expanded, complexAction,
    ScalarAngle.phaseMul] <;> ring

private theorem slot_close {actual ideal : List Phase} {δ : ℚ}
    (nonneg : 0 ≤ δ) (h : List.Forall₂ (fun a b => closePair a b δ) actual ideal) (j : Nat) :
    closePair (actual[j]?.getD (0,0)) (ideal[j]?.getD (0,0)) δ := by
  induction h generalizing j with
  | nil => simp [closePair, ScalarAngle.close, nonneg]
  | cons close _ ih =>
    cases j with
    | zero => simpa using close
    | succ j => simpa using ih j

private theorem distance {a b δ : ℚ} (h : ScalarAngle.close a b δ) : |a-b| ≤ δ :=
  abs_le.mpr ⟨by linarith [h.1], by linarith [h.2]⟩

private theorem expanded_close {actual ideal : List Phase} {δ : ℚ}
    (nonneg : 0 ≤ δ) (h : List.Forall₂ (fun a b => closePair a b δ) actual ideal)
    (o i : Fin 4) : |expanded actual o i - expanded ideal o i| ≤ δ := by
  unfold expanded
  have pair := slot_close nonneg h (o.val / 2 * 2 + i.val / 2)
  have re := distance pair.1
  have im := distance pair.2
  split <;> split
  · exact re
  · simpa only [neg_sub_neg, abs_sub_comm] using im
  · exact im
  · exact re

def RowError (native ideal : List Phase) (δ : ℚ) : Prop :=
  ∀ (stored : Fin 4 → ℚ) (M : ℚ), 0 ≤ δ → 0 ≤ M → (∀ i, |stored i| ≤ M) → ∀ i,
    |GateRoundoff.act (expanded native) stored i -
      complexAction ideal stored i| ≤ (4*δ)*M

/-- The same coefficient lists support the f64 action and, after the actual
    component casts, the f32 action. No row inputs are supplied independently. -/
def CoefficientEgress (native ideal : List Phase) (δ : ℚ) : Prop :=
  List.Forall₂ (fun a b => closePair a b δ) native ideal ∧ RowError native ideal δ ∧
  ∀ (cast : ℚ → ℚ) (castError : ℚ),
    (∀ a ∈ native, closePair (cast a.1,cast a.2) a castError) →
    RowError (actualCast cast native) ideal (δ+castError)

private theorem row_error_of_slots {native ideal : List Phase} {δ : ℚ}
    (h : List.Forall₂ (fun a b => closePair a b δ) native ideal) :
    RowError native ideal δ := by
  intro stored M nonneg magnitude bound o
  rw [← expanded_matches_complex]
  exact coefficient_action (expanded native) (expanded ideal) stored δ M magnitude
    (expanded_close nonneg h) bound o

private theorem egress_of_slots {native ideal : List Phase} {δ : ℚ}
    (h : List.Forall₂ (fun a b => closePair a b δ) native ideal) :
    CoefficientEgress native ideal δ :=
  ⟨h, row_error_of_slots h, fun cast error localBounds =>
    row_error_of_slots (actual_cast_budget cast native ideal δ error h localBounds)⟩

/-- The whole stored U2/U3 matrix, including the bottom-right coefficient,
    is connected to its exact reference (given reference phase values). -/
theorem source_matrix_budget (u3 : Bool) (round : ℚ → ℚ)
    (c s c₀ s₀ εθ εtrig η : ℚ) (p l p₀ l₀ : Phase)
    (sameScale : u3 = false → s = c)
    (theta : closePair (c,s) (c₀,s₀) εθ) (thetaBound : boundedOne (c,s))
    (phi : closePair p p₀ εtrig) (lambda : closePair l l₀ εtrig)
    (livePhiBound : boundedOne p) (lBound : boundedOne l₀) (pBound : boundedOne p₀)
    (combinedBound : boundedOne (ScalarAngle.phaseMul p₀ l₀))
    (products : ∀ a ∈ [p.1,p.2], ∀ b ∈ [l.1,l.2],
      ScalarAngle.close (round (a*b)) (a*b) η)
    (re : ScalarAngle.close (sourcePhaseProduct round p l).1
      (round (p.1*l.1)-round (p.2*l.2)) η)
    (im : ScalarAngle.close (sourcePhaseProduct round p l).2
      (round (p.2*l.1)+round (p.1*l.2)) η)
    (rounds : ∀ x ∈ ([-s,s,c] : List ℚ), ∀ z ∈ [l.1,l.2,p.1,p.2,
      (sourcePhaseProduct round p l).1,(sourcePhaseProduct round p l).2],
      ScalarAngle.close (round (x*z)) (x*z) η) :
    let pl := sourcePhaseProduct round p l
    let native := if u3 then sourceU3 round c s p l pl else sourceU2 round c p l pl
    CoefficientEgress native (reference c₀ s₀ p₀ l₀)
      (εθ+max εtrig (4*εtrig+3*η)+η) := by
  dsimp only
  have bound := matrix_budget round c s c₀ s₀ εθ εtrig (4*εtrig+3*η) η p l
    (sourcePhaseProduct round p l) p₀ l₀ theta thetaBound phi lambda
    (combined_phase_budget round p l p₀ l₀ εtrig η phi lambda livePhiBound lBound
      products re im) lBound pBound combinedBound rounds
  apply egress_of_slots
  cases u3
  · simpa [u2_source, sameScale rfl] using bound
  · simpa [u3_source] using bound

theorem source_u1_budget (l l₀ : Phase) (ε : ℚ) (estimate : closePair l l₀ ε) :
    CoefficientEgress (sourceU1 l) (reference 1 0 (1,0) l₀) ε := by
  apply egress_of_slots
  have nonnegative : 0 ≤ ε := by
    obtain ⟨lo,hi⟩ := estimate.1
    linarith
  have same (p : Phase) : closePair p p ε := by
    unfold closePair ScalarAngle.close
    exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩
  rw [← u1_source]
  exact .cons (same _) (.cons (same _) (.cons (same _) (.cons estimate .nil)))

#print axioms u1_source
#print axioms u2_source
#print axioms u3_source
#print axioms combined_phase_budget
#print axioms matrix_budget
#print axioms source_matrix_budget
#print axioms source_u1_budget
#print axioms cast_budget
#print axioms actual_cast_budget
#print axioms expanded_matches_complex
#print axioms coefficient_action
#print axioms row_budget

end NamedAngleEgress
