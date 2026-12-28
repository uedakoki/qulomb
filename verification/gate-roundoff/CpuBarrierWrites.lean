import CpuColumnWrites

namespace CpuWrites
open Aeneas Aeneas.Std CpuPlannedOutcome CpuMixedSchedule CpuScalarRoundoff
open CpuRotationWalk PauliBasis FusionAssembly

variable {n : Nat}

-- The narrowing operation is applied to the actual captured coefficient, not
-- to the partner amplitude or to the product.
def castMatrix (p : CpuRaw.Precision) (narrow : Rat → Rat) (m : Coefficients) : Coefficients :=
  match p with
  | .f32 => (narrow ∘ m.1,narrow ∘ m.2)
  | .f64 => m

def controlled (p : CpuRaw.Precision) (f : GateRoundoff.Format) (t : Fin n)
    (cs : List Nat) (m : Coefficients) (x : State n) (i : Cell n) :=
  if BasisPermutation.enabled cs i.1.val then
    (scalar f.round m (x ∘ controlledRead t i.1) (layout p (controlledLane t i.1 i.2))).getD 0
  else x i

def controlledAction (t : Fin n) (cs : List Nat) (m : Coefficients) (x : State n) (i : Cell n) :=
  if BasisPermutation.enabled cs i.1.val then
    GateRoundoff.act (matrix m.1 m.2) (x ∘ controlledRead t i.1) (controlledLane t i.1 i.2)
  else x i

def ControlInput (f : GateRoundoff.Format) (t : Fin n) (cs : List Nat)
    (m : Coefficients) (x : State n) : Prop :=
  (∀ c ∈ cs, c < n ∧ c ≠ t.val) ∧
  ∀ (i : Cell n), BasisPermutation.enabled cs i.1.val = true →
    ∃ M K : Rat, 0 ≤ M ∧ (∀ j, |x (controlledRead t i.1 j)| ≤ M) ∧
      (∀ j, |matrix m.1 m.2 (controlledLane t i.1 i.2) j * x (controlledRead t i.1 j)| ≤ K) ∧
      4*K + 6*f.quantum ≤ f.radius

theorem controlled_store (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (t : Fin n) (cs : List Nat) (m : Coefficients) (x : State n)
    (ok : ControlInput f t cs m x) (i : Cell n) :
    ∃ e ≤ 7*f.quantum, RowStore f x (fun v => controlledAction t cs m v i)
      (controlled p f t cs m x i) e := by
  cases on : BasisPermutation.enabled cs i.1.val with
  | false =>
    simp only [controlled,controlledAction,on,Bool.false_eq_true,↓reduceIte]
    exact ⟨0,by have := f.error_nonnegative; linarith,.read i⟩
  | true =>
    obtain ⟨M,K,pos,mag,terms,fits⟩ := ok.2 i on
    obtain ⟨z,hz,_⟩ := apply_pair_roundoff f m.1 m.2 _ _ K terms fits
    refine ⟨_,?_,RowStore.controlled t i.1 i.2 cs m m 0 M K (by simp [on]) ?_⟩
    · simp [on]
    · intro _
      refine ⟨pos,by simp,mag,terms,fits,?_⟩
      simp only [controlled,on,↓reduceIte,scalar_order p f odd,Function.comp_def,hz,
        Option.getD_some]

def global (p : CpuRaw.Precision) (f : GateRoundoff.Format) (a : Phase) (x : State n)
    (i : Cell n) := component ((directPhase (wide p) f.round a
      (x (i.1,false),x (i.1,true))).getD (0,0)) i.2

theorem global_store (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (odd : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (a : Phase) (x : State n) (i : Cell n) (K : Rat)
    (terms : ∀ b c, |component a b * x (i.1,c)| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius) :
    RowStore f x (idealProduct a i.1 i.2) (global p f a x i) (3*f.quantum) := by
  obtain ⟨z,hz,_,store⟩ := product_store f a i.1 i.2 x K (terms false _) (terms true _) fits
  obtain ⟨r,hr,_⟩ := multiplyComponent_bound f a (x (i.1,false),x (i.1,true)) K false odd
    (by intro b c; cases c <;> exact terms b _) fits
  obtain ⟨j,hj,_⟩ := multiplyComponent_bound f a (x (i.1,false),x (i.1,true)) K true odd
    (by intro b c; cases c <;> exact terms b _) fits
  simp only [global,(actual_lanes (wide p)).2.2,CpuScalarRoundoff.multiply,hr,hj]
  rcases i with ⟨i,b⟩
  cases b
  · have eq : some z = some r := hz.symm.trans hr
    rw [Option.some.inj eq] at store; exact store
  · have eq : some z = some j := hz.symm.trans hj
    rw [Option.some.inj eq] at store; exact store

open CpuMixedSource

def axisMatrix (a : Axis) : Coefficients :=
  let m := NativeScalarCpu.fixed 0 (match a with | .X => .X | .Y => .Y | .Z => .Z)
  (fun j => m.1.getD j 0,fun j => m.2.getD j 0)

def signedLane (a : Axis) (x : Column) (i : Lane) :=
  match a with
  | .X => ![x 2,x 3,x 0,x 1] i
  | .Y => ![x 3,-x 2,-x 1,x 0] i
  | .Z => ![x 0,x 1,-x 2,-x 3] i

theorem axis_lane (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (zero : f.round 0 = some 0) (a : Axis) (x : Column)
    (exactInput : ∀ j, f.round (x j) = some (x j) ∧ f.round (-x j) = some (-x j))
    (i : Lane) :
    scalar f.round (axisMatrix a) x (layout p i) = some (signedLane a x i) := by
  have same : layout p i = i := by cases p <;> fin_cases i <;> rfl
  rw [same]
  cases a <;> fin_cases i <;>
    norm_num [scalar,axisMatrix,NativeScalarCpu.fixed,signedLane,List.getD,GateRoundoff.row,
      zero,fun j => (exactInput j).1,fun j => (exactInput j).2,Bind.bind,Option.bind]

abbrev AxisSite (n : Nat) := Axis × {t : Usize // t.val < n}

def axisStep (x : State n) (a : AxisSite n) (i : Cell n) :=
  let (b,o,k) := pairCoordinates a.2.property i
  signedLane a.1 (fun j => x (readPairCell a.2.property b o j)) k

def pauli (p : CpuRaw.Precision) (f : GateRoundoff.Format) (x : State n) (sites : List (AxisSite n)) :=
  sites.foldl (fun v a => pairOutput p f a.2.val (axisMatrix a.1) v) x

theorem pauli_stores (p : CpuRaw.Precision) (f : GateRoundoff.Format)
    (zero : f.round 0 = some 0) (x : State n)
    (exactInput : ∀ i, f.round (x i) = some (x i) ∧ f.round (-x i) = some (-x i))
    (sites : List (AxisSite n)) (i : Cell n) :
    RowStore f x (fun v => sites.foldl axisStep v i) (pauli p f x sites i) 0 ∧
    f.round (pauli p f x sites i) = some (pauli p f x sites i) ∧
    f.round (-pauli p f x sites i) = some (-pauli p f x sites i) := by
  induction sites using List.reverseRecOn generalizing i with
  | nil => exact ⟨.read i,exactInput i⟩
  | append_singleton sites a ih =>
    have neg (j : Cell n) : RowStore f x (fun v => -sites.foldl axisStep v j)
        (-pauli p f x sites j) 0 ∧
        f.round (-pauli p f x sites j) = some (-pauli p f x sites j) ∧
        f.round (- -pauli p f x sites j) = some (- -pauli p f x sites j) :=
      ⟨.neg (ih j).1,(ih j).2.2,by rw [neg_neg]; exact (ih j).2.1⟩
    obtain ⟨⟨b,o,k⟩,rfl⟩ := (pairCoordinates a.2.property).symm.surjective i
    have val : pauli p f x (sites ++ [a]) ((pairCoordinates a.2.property).symm (b,o,k)) =
        signedLane a.1 (fun r => pauli p f x sites (readPairCell a.2.property b o r)) k := by
      change pauli p f x (sites ++ [a]) (readPairCell a.2.property b o k) = _
      unfold pauli
      rw [List.foldl_append,List.foldl_cons,List.foldl_nil,at_cell]
      have ax := axis_lane p f zero a.1
        (fun j => pauli p f x sites (readPairCell a.2.property b o j))
        (fun _ => (ih _).2) k
      unfold pauli at ax
      rw [ax]; rfl
    rw [val]
    simp only [List.foldl_append,List.foldl_cons,List.foldl_nil,axisStep,Equiv.apply_symm_apply]
    rcases a with ⟨axis,t⟩
    cases axis <;> fin_cases k <;> first | exact ih _ | exact neg _

structure Rotation (n : Nat) where
  sites : List Site
  inside : ∀ s ∈ sites, s.2 < n
  c : Rat
  s : Rat

namespace Rotation
variable (r : Rotation n) (p : CpuRaw.Precision) (f : GateRoundoff.Format)

def peer (i : Basis n) : Basis n :=
  ⟨i.val ^^^ r.sites.foldl maskStep 0,Nat.xor_lt_two_pow i.isLt (mask_range _ r.inside)⟩

def lane (j : Nat) (a b : Phase) (im : Bool) : Rat :=
  let v := (CpuScalarRoundoff.multiply f.round (sourcePhase (wide p) r.sites j) b).getD (0,0)
  (twoProducts f.round im r.c r.s (component a im) (component v (!im))).getD 0

def pair (_i j : Nat) (a b : Phase) := (r.lane p f j a b false,r.lane p f j a b true)

def memory (x : State n) (i : Nat) : Phase :=
  if h : i < 2^n then (x (⟨i,h⟩,false),x (⟨i,h⟩,true)) else (0,0)

def output (x : State n) (i : Cell n) :=
  r.lane p f (r.peer i.1).val (memory x i.1.val) (memory x (r.peer i.1).val) i.2

def callback (same : Bool) : core.ops.function.FnMut (Nat → Phase) (Usize × Usize) Unit :=
  ⟨⟨fun _ _ => .ok ()⟩,fun v ij =>
    .ok ((),CpuRotationWalk.write (r.pair p f) v ij.1.val (if same then ij.1.val else ij.2.val))⟩

open QulombPair in
theorem visited (x : State n) (len mask pivot : Usize)
    (length : len.val = 2^n) (bits : mask.val = r.sites.foldl maskStep 0)
    (path : (mask = 0#usize ∧ pivot = 0#usize) ∨
      ∃ q, mask.val.testBit q = true ∧ pivot.val = 2^q) :
    simulator.cpu.kernels.pauli.for_each_rotation_pair (r.callback p f (mask.val == 0)) len mask pivot (memory x)
      ⦃ final => ∀ i : Cell n, component (final i.1.val) i.2 = r.output p f x i ⦄ := by
  rcases path with ⟨rfl,rfl⟩ | ⟨q,bit,one⟩
  · apply WP.spec_mono (diagonal (r.pair p f) (r.callback p f true) (fun _ _ _ => rfl) len (memory x))
    intro y hy i
    rw [hy _ (length.symm ▸ i.1.isLt)]
    rcases i with ⟨i,b⟩
    cases b <;> simp [output,peer,← bits,pair,component]
  · have nz : mask.val ≠ 0 := by intro h; simp [h] at bit
    rw [show (mask.val == 0) = false by simp [nz]]
    apply WP.spec_mono (paired (r.pair p f) (r.callback p f false) (fun _ _ _ => rfl) len mask
      pivot n q length (bits.symm ▸ mask_range _ r.inside) bit one (memory x))
    intro y hy i
    rw [hy _ (length.symm ▸ i.1.isLt),bits]
    rcases i with ⟨i,b⟩
    cases b <;> rfl

def other (x : State n) (i : Cell n) :=
  component (ScalarAngle.phaseMul (sourcePhase (wide p) r.sites (r.peer i.1).val)
    (x (r.peer i.1,false),x (r.peer i.1,true))) (!i.2)

def action (x : State n) (i : Cell n) :=
  component (PauliAngle.mix r.c r.s (x (i.1,false),x (i.1,true))
    (x (r.peer i.1,false),x (r.peer i.1,true))
    (sourcePhase (wide p) r.sites (r.peer i.1).val)) i.2

theorem stored (x : State n) (zero : f.round 0 = some 0)
    (exactInput : ∀ i, f.round (x i) = some (x i) ∧ f.round (-x i) = some (-x i))
    (i : Cell n) (K : Rat) (a : |r.c*x i| ≤ K) (b : |r.s*r.other p x i| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius) :
    RowStore f x (fun v => r.action p v i) (r.output p f x i) (3*f.quantum) := by
  have sign (j : Basis n) :
      CpuScalarRoundoff.multiply f.round (sourcePhase (wide p) r.sites j.val)
        (x (j,false),x (j,true)) = some (ScalarAngle.phaseMul
          (sourcePhase (wide p) r.sites j.val) (x (j,false),x (j,true))) := by
    rw [phase_at]
    generalize PauliBasis.phasePower _ = z
    have four : z = 0 ∨ z = 1 ∨ z = 2 ∨ z = 3 := by decide +revert
    rcases four with rfl|rfl|rfl|rfl <;>
      norm_num [CpuScalarRoundoff.multiply,multiplyComponent,unitPhase,ScalarAngle.phaseMul,
        zero,fun j => (exactInput j).1,fun j => (exactInput j).2,Bind.bind,Option.bind]
  have q := f.error_nonnegative
  have pos := (abs_nonneg _).trans a
  have l : |r.c*x i| ≤ f.radius := by linarith
  have h : |r.s*r.other p x i| ≤ f.radius := by linarith
  have sum (u v : Rat) (hu : f.round (r.c*x i) = some u)
      (hv : f.round (r.s*r.other p x i) = some v) :
      |if i.2 then u-v else u+v| ≤ f.radius := by
    obtain ⟨_,e,eu⟩ := f.round_checked _ l
    obtain ⟨_,g,ev⟩ := f.round_checked _ h
    rw [Option.some.inj (e.symm.trans hu)] at eu
    rw [Option.some.inj (g.symm.trans hv)] at ev
    rw [abs_le] at a b eu ev ⊢
    split <;> constructor <;> linarith
  obtain ⟨u,hu,_⟩ := f.round_checked _ l
  obtain ⟨v,hv,_⟩ := f.round_checked _ h
  obtain ⟨z,hz,_⟩ := f.round_checked _ (sum u v hu hv)
  have got : twoProducts f.round i.2 r.c r.s (x i) (r.other p x i) = some z := by
    simp [twoProducts,hu,hv,hz]
  have wrote := rotation_store f x (wide p) r.sites i.1 (r.peer i.1) i.2 r.c r.s r.c r.s z
    l h sum got
  have mem (j : Basis n) : memory x j.val = (x (j,false),x (j,true)) := by simp [memory,j.isLt]
  have old : component (x (i.1,false),x (i.1,true)) i.2 = x i := by
    cases e : i.2 <;> simp [component,← e]
  unfold output lane
  rw [mem,mem,sign,Option.getD_some,old]
  dsimp only
  unfold other at got
  rw [got,Option.getD_some]
  unfold action
  simpa only [sub_self,abs_zero,zero_mul,add_zero,
    show f.quantum + (f.quantum + f.quantum) = 3*f.quantum by ring] using wrote
end Rotation
theorem control_owner (t : Fin n) (cs : List Nat) (distinct : ∀ c ∈ cs, c ≠ t.val)
    (i : Basis n) :
    let lo := (controlledRead t i 0).1
    let hi := (controlledRead t i 2).1
    lo.val.testBit t.val = false ∧ hi.val = lo.val ||| 2^t.val ∧
      BasisPermutation.enabled cs lo.val = BasisPermutation.enabled cs i.val := by
  have lo (k) := (controlled_coordinates t i false 0 k).1
  have hi (k) := (controlled_coordinates t i false 2 k).1
  refine ⟨by rw [lo]; simp, Nat.eq_of_testBit_eq (fun k => ?_),?_⟩
  · rw [hi,Nat.testBit_or,lo,Nat.testBit_two_pow]
    by_cases h : k = t.val <;> simp [h,Ne.symm]
  · apply Bool.eq_iff_iff.mpr
    simp only [BasisPermutation.enabled,List.all_eq_true]
    exact ⟨fun all c hc => by simpa [lo,distinct c hc] using all c hc,
      fun all c hc => by rw [lo,ite_eq_right (distinct c hc)]; exact all c hc⟩

def basisVector (j : Cell n) : State n := fun k => if k = j then 1 else 0

-- Derive the reference matrix from the ideal action, never from observed writes.
theorem linear {f : GateRoundoff.Format} {x : State n} {a : State n → Rat} {z e : Rat}
    (proof : RowStore f x a z e) (v : State n) :
    ∑ j, a (basisVector j) * v j = a v := by
  induction proof with
  | pair t m y i budget stores =>
    simp [GateRoundoff.act,basisVector,mul_ite]
  | zero => simp
  | read j => simp [basisVector,ite_mul]
  | neg _ ih => simp [neg_mul,ih]
  | scale c d _ _ _ ih => simp only [mul_assoc,← Finset.mul_sum,ih]
  | add _ _ _ _ l r => simp only [add_mul,Finset.sum_add_distrib,l,r]
  | controlled t i im cs ideal actual E M K keep active =>
    cases on : BasisPermutation.enabled cs i.val with
    | false => simp [basisVector,ite_mul]
    | true =>
      simp only [↓reduceIte,GateRoundoff.act,Function.comp_apply,Finset.sum_mul]
      rw [Finset.sum_comm]
      simp [basisVector,ite_mul,mul_ite]
#print axioms linear
end CpuWrites
