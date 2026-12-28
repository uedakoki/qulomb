import ScalarAngle
import FusionAssembly
import NativeScalarCpu
import Refinement

namespace CpuScalarRoundoff

open GateRoundoff
open scoped BigOperators

abbrev Phase := ℚ × ℚ

def component (z : Phase) (imag : Bool) : ℚ :=
  if imag then z.2 else z.1

def gain (p : Phase) : ℚ := |p.1| + |p.2|

def multiplyComponent (r : ℚ → Option ℚ) (p x : Phase) (imag : Bool) : Option ℚ := do
  if imag then
    let a ← r (p.1 * x.2)
    let b ← r (p.2 * x.1)
    r (a+b)
  else
    let a ← r (p.1 * x.1)
    let b ← r (p.2 * x.2)
    r (a-b)

theorem multiplyComponent_bound (f : Format) (p x : Phase) (K : ℚ) (imag : Bool)
    (signed : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (terms : ∀ (a b : Bool), |component p a * component x b| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius) :
    ∃ y, multiplyComponent f.round p x imag = some y ∧
      Value f (component (ScalarAngle.phaseMul p x) imag) y (2*K) 3 := by
  cases imag
  · obtain ⟨a,b,y,ha,hb,hy,v⟩ := phase_bound f
      (a := p.1) (b := x.1) (c := -p.2) (d := x.2)
      (by simpa [component] using terms false false)
      (by simpa [component, neg_mul] using terms true true) fits
    have h := signed (p.2 * x.2)
    rw [neg_mul, h] at hb
    have pos : f.round (p.2 * x.2) = some (-b) := by
      cases eq : f.round (p.2 * x.2)
      · simp [eq] at hb
      · simp [eq] at hb ⊢; linarith
    refine ⟨y, by simp [multiplyComponent, ha, pos, hy], ?_⟩
    simpa [component, ScalarAngle.phaseMul, neg_mul, sub_eq_add_neg] using v
  · obtain ⟨a,b,y,ha,hb,hy,v⟩ := phase_bound f
      (a := p.1) (b := x.2) (c := p.2) (d := x.1)
      (by simpa [component] using terms false true)
      (by simpa [component] using terms true false) fits
    exact ⟨y, by simp [multiplyComponent, ha, hb, hy],
      by simpa [component, ScalarAngle.phaseMul, add_comm] using v⟩

private theorem phase_propagates (p x y : Phase) (E : ℚ) (imag : Bool)
    (bound : ∀ j, |component x j - component y j| ≤ E) :
    |component (ScalarAngle.phaseMul p x) imag -
      component (ScalarAngle.phaseMul p y) imag| ≤ gain p * E := by
  cases imag
  · have eq : component (ScalarAngle.phaseMul p x) false -
       component (ScalarAngle.phaseMul p y) false =
       p.1*(x.1-y.1) + -p.2*(x.2-y.2) := by simp [component, ScalarAngle.phaseMul]; ring
    rw [eq]
    calc
      _ ≤ |p.1*(x.1-y.1)| + |-p.2*(x.2-y.2)| := abs_add_le _ _
      _ ≤ |p.1| *E + |p.2| *E := by
        simp only [abs_mul, abs_neg]
        exact add_le_add (mul_le_mul_of_nonneg_left (bound false) (abs_nonneg _))
          (mul_le_mul_of_nonneg_left (bound true) (abs_nonneg _))
      _ = _ := by unfold gain; ring
  · have eq : component (ScalarAngle.phaseMul p x) true -
       component (ScalarAngle.phaseMul p y) true =
       p.2*(x.1-y.1) + p.1*(x.2-y.2) := by simp [component, ScalarAngle.phaseMul]; ring
    rw [eq]
    calc
      _ ≤ |p.2*(x.1-y.1)| + |p.1*(x.2-y.2)| := abs_add_le _ _
      _ ≤ |p.2| *E + |p.1| *E := by
        simp only [abs_mul]
        exact add_le_add (mul_le_mul_of_nonneg_left (bound false) (abs_nonneg _))
          (mul_le_mul_of_nonneg_left (bound true) (abs_nonneg _))
      _ = _ := by unfold gain; ring

theorem f64_pair (r : ℚ → Option ℚ) (binade : ℤ)
    (lo : -1022 ≤ binade) (hi : binade ≤ 1023)
    (primitive : CpuDenseRoundoff.Nearest .f64 r (CpuDenseRoundoff.radius .f64 binade))
    (re im : FusionAssembly.Plane) (x : FusionAssembly.Column) (o : FusionAssembly.Lane) (K : ℚ)
    (each : ∀ j, |FusionAssembly.matrix re im o j * x j| ≤ K)
    (fits : let f := CpuDenseRoundoff.checkedFormat .f64 binade lo hi r primitive
      4*K + 6*f.quantum ≤ f.radius) :
    let f := CpuDenseRoundoff.checkedFormat .f64 binade lo hi r primitive
    ∃ y, FusionAssembly.applyPair r re im x o = some y ∧
      |y - act (FusionAssembly.matrix re im) x o| ≤ 7*f.quantum :=
  FusionAssembly.apply_pair_roundoff _ re im x o K each fits

def multiply (r : ℚ → Option ℚ) (p x : Phase) : Option Phase := do
  let re ← multiplyComponent r p x false
  let im ← multiplyComponent r p x true
  pure (re, im)

theorem multiply_bound (f : Format) (p x : Phase) (K : ℚ)
    (signed : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (terms : ∀ (a b : Bool), |component p a * component x b| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius) :
    ∃ z, multiply f.round p x = some z ∧
      ∀ b, |component z b - component (ScalarAngle.phaseMul p x) b| ≤ 3*f.quantum := by
  obtain ⟨r, hr, vr⟩ := multiplyComponent_bound f p x K false signed terms fits
  obtain ⟨i, hi, vi⟩ := multiplyComponent_bound f p x K true signed terms fits
  refine ⟨(r,i), by simp [multiply, hr, hi], ?_⟩
  intro b
  cases b
  · simpa [component] using vr.error
  · simpa [component] using vi.error

private theorem phase_comm (p x : Phase) :
    ScalarAngle.phaseMul p x = ScalarAngle.phaseMul x p := by
  apply Prod.ext <;> simp [ScalarAngle.phaseMul] <;> ring

theorem folded_phases (f : Format) (phase : ℕ → Phase) (K : ℕ → ℚ)
    (start : Phase) (n : ℕ) (signed : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (nominal : ℕ → Phase) (computed : ℕ → Option Phase) (err : ℕ → ℚ)
    (zero : nominal 0 = start ∧ computed 0 = some start ∧ err 0 = 0)
    (steps : ∀ n,
      nominal (n+1) = ScalarAngle.phaseMul (nominal n) (phase n) ∧
      computed (n+1) = (computed n).bind (fun prev => multiply f.round prev (phase n)) ∧
      err (n+1) = gain (phase n) * err n + 3*f.quantum)
    (terms : ∀ j < n, ∀ p, computed j = some p →
      ∀ a b, |component p a * component (phase j) b| ≤ K j)
    (fits : ∀ j < n, 2*K j + 2*f.quantum ≤ f.radius) :
    ∃ p, computed n = some p ∧
      ∀ b, |component p b - component (nominal n) b| ≤ err n := by
  induction n with
  | zero =>
    exact ⟨start, zero.2.1, fun b => by simp [zero.1, zero.2.2]⟩
  | succ n ih =>
    obtain ⟨p, hp, eb⟩ := ih
      (fun j hj => terms j (Nat.lt_trans hj (Nat.lt_succ_self n)))
      (fun j hj => fits j (Nat.lt_trans hj (Nat.lt_succ_self n)))
    obtain ⟨new, hn, rnd⟩ := multiply_bound f p (phase n) (K n) signed
      (terms n (Nat.lt_succ_self n) p hp) (fits n (Nat.lt_succ_self n))
    obtain ⟨model_step, actual_step, next_err⟩ := steps n
    refine ⟨new, by simp [actual_step, hp, hn], ?_⟩
    intro b
    rw [model_step, next_err]
    have propagate := phase_propagates (phase n) p (nominal n) (err n) b eb
    rw [phase_comm (phase n) p, phase_comm (phase n) (nominal n)] at propagate
    calc
      _ ≤ |component new b - component (ScalarAngle.phaseMul p (phase n)) b| +
          |component (ScalarAngle.phaseMul p (phase n)) b -
            component (ScalarAngle.phaseMul (nominal n) (phase n)) b| := abs_sub_le _ _ _
      _ ≤ 3*f.quantum + gain (phase n) * err n := add_le_add (rnd b) propagate
      _ = _ := add_comm _ _

theorem apply_phase_bound (f : Format) (p expected x : Phase) (E M K : ℚ)
    (signed : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (phase_bound : ∀ b, |component p b - component expected b| ≤ E)
    (inputs : ∀ b, |component x b| ≤ M)
    (E_nonneg : 0 ≤ E)
    (terms : ∀ a b, |component p a * component x b| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius) :
    ∃ z, multiply f.round p x = some z ∧
      ∀ b, |component z b - component (ScalarAngle.phaseMul expected x) b| ≤
        3*f.quantum + 2*E*M := by
  obtain ⟨z, hz, rnd⟩ := multiply_bound f p x K signed terms fits
  refine ⟨z, hz, ?_⟩
  intro b
  have prop := phase_propagates x p expected E b phase_bound
  rw [phase_comm x p, phase_comm x expected] at prop
  have hb : gain x ≤ 2*M := by
    unfold gain
    have h0 := inputs false
    have h1 := inputs true
    simp [component] at h0 h1
    linarith
  have prop' := le_trans prop (mul_le_mul_of_nonneg_right hb E_nonneg)
  calc
    _ ≤ |component z b - component (ScalarAngle.phaseMul p x) b| +
        |component (ScalarAngle.phaseMul p x) b -
          component (ScalarAngle.phaseMul expected x) b| := abs_sub_le _ _ _
    _ ≤ 3*f.quantum + ((2*M)*E) := add_le_add (rnd b) prop'
    _ = _ := by ring

#print axioms folded_phases
#print axioms apply_phase_bound
open NativeScalarCpu (slot32 slot64 step32Re step32Im step64Re step64Im
  store32Re store32Im store64Re store64Im direct32Re direct32Im direct64Re direct64Im
  combineAnglesRe combineAnglesIm)

def slot (p : Bool) := if p then slot64 else slot32

def source (a b : NativeScalarCpu.Rounding → Phase → Phase → Option ℚ)
    (r : NativeScalarCpu.Rounding) (p x : Phase) : Option Phase := do
  let re ← a r p x
  let im ← b r p x
  pure (re, im)

def runStep (f64 : Bool) :=
  if f64 then source step64Re step64Im else source step32Re step32Im

def runStore (f64 : Bool) :=
  if f64 then source store64Re store64Im else source store32Re store32Im

def directPhase (f64 : Bool) :=
  if f64 then source direct64Re direct64Im else source direct32Re direct32Im

theorem slot_order (f64 : Bool) (index target : ℕ) :
    slot f64 index target = if index.testBit target then 3 else 0 := by
  rw [Nat.testBit_eq_decide_div_mod_eq]
  have inside := Nat.mod_lt (index / 2^target) (by decide : 0 < 2)
  have alt : (index / 2^target) % 2 = 0 ∨ (index / 2^target) % 2 = 1 := by omega
  cases f64 <;> (rcases alt with h | h) <;> simp [slot, slot32, slot64, h]

theorem actual_lanes (f64 : Bool) :
    runStep f64 = multiply ∧ runStore f64 = multiply ∧ directPhase f64 = multiply := by
  cases f64 <;> exact ⟨rfl, rfl, rfl⟩

theorem angle_multiplies_separate_phases (r : ℚ → Option ℚ) (p x : Phase) :
    source combineAnglesRe combineAnglesIm r p x = multiply r p x := by
  simp only [source, combineAnglesRe, combineAnglesIm, multiply, multiplyComponent, ↓reduceIte]
  cases r (p.2 * x.1) <;> cases r (p.1 * x.2) <;> simp [add_comm]

def roundedRun (f64 : Bool) (r : ℚ → Option ℚ) (phase : ℕ → Phase) : ℕ → Option Phase
  | 0 => some (1,0)
  | n+1 => (roundedRun f64 r phase n).bind (fun prev => runStep f64 r prev (phase n))

def exactRun (phase : ℕ → Phase) : ℕ → Phase
  | 0 => (1,0)
  | n+1 => ScalarAngle.phaseMul (exactRun phase n) (phase n)

def runError (f : Format) (phase : ℕ → Phase) : ℕ → ℚ
  | 0 => 0
  | n+1 => gain (phase n) * runError f phase n + 3*f.quantum

private theorem run_nonnegative (f : Format) (phase : ℕ → Phase) (n : ℕ) :
    0 ≤ runError f phase n := by
  induction n with
  | zero => exact le_rfl
  | succ k hk =>
    exact add_nonneg (mul_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) hk)
      (mul_nonneg (by norm_num) f.error_nonnegative)

theorem diagonal_run_budget (f64 : Bool) (f : Format) (phase : ℕ → Phase)
    (n : ℕ) (x : Phase) (K : ℕ → ℚ) (KStore M : ℚ)
    (signed : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (step_terms : ∀ j < n, ∀ p, roundedRun f64 f.round phase j = some p →
      ∀ a b, |component p a * component (phase j) b| ≤ K j)
    (step_fits : ∀ j < n, 2*K j + 2*f.quantum ≤ f.radius)
    (store_terms : ∀ p, roundedRun f64 f.round phase n = some p →
      ∀ a b, |component p a * component x b| ≤ KStore)
    (store_fits : 2*KStore + 2*f.quantum ≤ f.radius)
    (input : ∀ b, |component x b| ≤ M) :
    ∃ out, ((roundedRun f64 f.round phase n).bind (fun p => runStore f64 f.round p x)) = some out ∧
      ∀ b, |component out b - component (ScalarAngle.phaseMul (exactRun phase n) x) b| ≤
        3*f.quantum + 2*runError f phase n*M := by
  have stages := actual_lanes f64
  obtain ⟨p, hp, bound⟩ := folded_phases f phase K (1,0) n signed (exactRun phase)
    (roundedRun f64 f.round phase) (runError f phase) ⟨rfl, rfl, rfl⟩
    (by intro j; dsimp [roundedRun, exactRun, runError]; rw [stages.1]; exact ⟨rfl,rfl,rfl⟩)
    step_terms step_fits
  obtain ⟨out, hout, err⟩ := apply_phase_bound f p (exactRun phase n) x (runError f phase n)
    M KStore signed bound input (run_nonnegative f phase n) (store_terms p hp) store_fits
  exact ⟨out, by simp [hp, stages.2.1, hout], err⟩

#print axioms slot_order
#print axioms actual_lanes
#print axioms angle_multiplies_separate_phases
#print axioms diagonal_run_budget
private theorem phase_assoc (p x y : Phase) :
    ScalarAngle.phaseMul (ScalarAngle.phaseMul p x) y =
      ScalarAngle.phaseMul p (ScalarAngle.phaseMul x y) := by
  apply Prod.ext <;> simp [ScalarAngle.phaseMul] <;> ring

def exactSerial (phase : ℕ → Phase) (x : Phase) : ℕ → Phase
  | 0 => x
  | j+1 => ScalarAngle.phaseMul (phase j) (exactSerial phase x j)

theorem exact_diagonal_matches_serial (phase : ℕ → Phase) (x : Phase) (n : ℕ) :
    ScalarAngle.phaseMul (exactRun phase n) x = exactSerial phase x n := by
  induction n with
  | zero => simp [exactRun, exactSerial, ScalarAngle.phaseMul]
  | succ j ih =>
    rw [exactRun, exactSerial, ← ih, phase_comm (exactRun phase j), phase_assoc]

#print axioms exact_diagonal_matches_serial
/-- U2/U3 lower-right coefficient: evaluate two original phases, combine
    their separately rounded components, then scale at binary64 precision.
    U2's represented 1/√2 and U3's represented cosine are supplied, not idealized. -/
theorem unitary_combined_component (u3 : Bool) (f : Format) (p x : Phase)
    (factor K : ℚ) (b : Bool)
    (signed : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (terms : ∀ a b, |component p a * component x b| ≤ K)
    (small : |factor| ≤ 1) (fits : 2*K + 3*f.quantum ≤ f.radius) :
    ∃ y, (do
        let combined ← source combineAnglesRe combineAnglesIm f.round p x
        NativeScalarCpu.scaleUnitary u3 f.round factor (component combined b)) = some y ∧
      |y - factor * component (ScalarAngle.phaseMul p x) b| ≤ (1+3*|factor|)*f.quantum := by
  have inner_fit : 2*K + 2*f.quantum ≤ f.radius := by linarith [f.error_nonnegative]
  obtain ⟨z, hz, err⟩ := multiply_bound f p x K signed terms inner_fit
  obtain ⟨z', h', v⟩ := multiplyComponent_bound f p x K b signed terms inner_fit
  have same : z' = component z b := by
    cases b <;>
      simp only [multiply, component, Option.bind_eq_bind] at hz ⊢ <;>
      cases hm : multiplyComponent f.round p x false <;>
      cases hn : multiplyComponent f.round p x true <;>
      simp_all [component] <;> rw [← hz]
  have magnitude : |component z b| ≤ 2*K + 3*f.quantum := by
    rw [← same]
    have h := abs_sub_le z' (component (ScalarAngle.phaseMul p x) b) 0
    simp only [sub_zero] at h
    have e := err b
    rw [← same] at e
    linarith [v.magnitude]
  obtain ⟨y, hy, herror⟩ :=
    f.round_checked (factor * component z b) (by
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_right small (abs_nonneg _)).trans (by simpa using magnitude.trans fits))
  refine ⟨y, ?_, ?_⟩
  · rw [angle_multiplies_separate_phases, hz]
    cases u3 <;> dsimp [NativeScalarCpu.scaleUnitary]
    · exact hy
    · rw [mul_comm]
      exact hy
  · have scaled :
        |factor * component z b - factor * component (ScalarAngle.phaseMul p x) b| ≤
          |factor| * (3*f.quantum) := by
      rw [← mul_sub, abs_mul]
      exact mul_le_mul_of_nonneg_left (err b) (abs_nonneg _)
    have summed := (abs_sub_le y (factor * component z b)
      (factor * component (ScalarAngle.phaseMul p x) b)).trans (add_le_add herror scaled)
    convert summed using 1
    ring

#print axioms unitary_combined_component

/-- Tie each real planned diagonal block's element and its selected matrix slot
    to the original circuit offset. Gates with no matrix use their separate
    phase getter (e.g. GlobalPhase), not a fictitious target. -/
theorem planned_diagonal_slot (policy : G → PlanModel.Family) (gates : List G)
    (cursor : Nat) (starts : cursor < gates.length) (idx : Nat) (f64 : Bool)
    (target : G → Nat) (entry : G → Nat → Phase) :
    let next := NativePlan.next policy gates[cursor] (gates.drop (cursor+1))
    next.1.kind = .diagonal →
    ∀ j (within : j < next.1.payload.length),
      let g := next.1.payload[j]
      let original := gates[cursor + j]?
      original.map (fun a => entry a (if idx.testBit (target a) then 3 else 0)) =
        some (entry g (slot f64 idx (target g))) := by
  dsimp only
  intro _ j within
  let next := NativePlan.next policy gates[cursor] (gates.drop (cursor+1))
  have shape := (Refinement.active_segment policy gates cursor starts).2.2.1
  change next.1.payload = (gates.drop cursor).take (cursor + next.1.payload.length - cursor) at shape
  change j < next.1.payload.length at within
  have smaller : j < cursor + next.1.payload.length - cursor := by omega
  have getter : gates[cursor + j]? = some next.1.payload[j] := by
    rw [← List.getElem?_drop, ← List.getElem?_take_of_lt smaller, ← shape,
      List.getElem?_eq_getElem within]
  change _ = some (entry next.1.payload[j] (slot f64 idx (target next.1.payload[j])))
  rw [getter, Option.map_some, slot_order]

#print axioms planned_diagonal_slot

end CpuScalarRoundoff
