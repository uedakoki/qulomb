import CpuPairWrites

namespace CpuWrites
open CpuPlannedOutcome CpuMixedSchedule CpuScalarRoundoff CpuDenseRoundoff NativeDensityCell
variable {n : Nat}

-- Complex multiplication uses the same two old components in opposite orders.
def product (f : GateRoundoff.Format) (a : Phase) (i : Basis n) (im : Bool) (x : State n) :=
  twoProducts f.round (!im) a.1 a.2 (x (i,im)) (x (i,!im))

def idealProduct (a : Phase) (i : Basis n) (im : Bool) (x : State n) :=
  if !im then a.1 * x (i,im) - a.2 * x (i,!im) else a.1 * x (i,im) + a.2 * x (i,!im)

theorem product_store (f : GateRoundoff.Format) (a : Phase) (i : Basis n) (im : Bool)
    (x : State n) (K : Rat) (left : |a.1 * x (i,im)| ≤ K) (right : |a.2 * x (i,!im)| ≤ K)
    (fits : 2*K + 2*f.quantum ≤ f.radius) :
    ∃ z, product f a i im x = some z ∧ |z| ≤ 2*K + 3*f.quantum ∧
      RowStore f x (idealProduct a i im) z (3*f.quantum) := by
  have q := f.error_nonnegative
  have positive := (abs_nonneg _).trans left
  have l : |a.1 * x (i,im)| ≤ f.radius := by linarith
  have r : |a.2 * x (i,!im)| ≤ f.radius := by linarith
  obtain ⟨u,hu,eu⟩ := f.round_checked _ l
  obtain ⟨v,hv,ev⟩ := f.round_checked _ r
  have bound : |if !im then u-v else u+v| ≤ 2*K + 2*f.quantum := by
    rw [abs_le] at left right eu ev ⊢
    split <;> constructor <;> linarith
  obtain ⟨z,hz,ez⟩ := f.round_checked _ (bound.trans fits)
  have got : product f a i im x = some z := by simpa [product,twoProducts,hu,hv] using hz
  refine ⟨z,got,?_,?_⟩
  · rw [abs_le] at bound ez ⊢
    constructor <;> linarith
  · have w := two_product_store (f := f) (x := x) (.read (i,im)) (.read (i,!im))
      (!im) a.1 a.2 a.1 a.2 l r (by
        intro b c hb hc
        rw [← Option.some.inj (hu.symm.trans hb),← Option.some.inj (hv.symm.trans hc)]
        exact bound.trans fits) got
    unfold idealProduct
    simpa only [sub_self,abs_zero,zero_mul,mul_zero,add_zero,show f.quantum + (f.quantum + f.quantum) = 3*f.quantum by ring] using w

structure Dense (n : Nat) where
  targets : List Nat
  distinct : targets.Nodup
  inside : ∀ t ∈ targets, t < n
  coeff : Nat → Phase

namespace Dense
variable (d : Dense n)
def dim : Nat := 2 ^ d.targets.length
def base (i : Basis n) := replaceBits i.val 0 d.targets
def slot (i : Basis n) (c : Nat) : Basis n :=
  ⟨replaceBits (d.base i) c d.targets, GpuDensityLayout.source_replace_in_register _ _ _ _
    d.inside (GpuDensityLayout.source_replace_in_register _ _ 0 _ d.inside i.isLt)⟩
def entry (i : Basis n) (c : Nat) := d.coeff (extractBits i.val d.targets * d.dim + c)

theorem destination (i : Basis n) :
    extractBits i.val d.targets < d.dim ∧ d.slot i (extractBits i.val d.targets) = i := by
  have h := (covers_all_rows d.targets d.distinct i.val).2
  exact ⟨h.1,Fin.ext h.2⟩

theorem prior_block (i j : Basis n) (c r : Nat) (ne : d.base i ≠ d.base j) :
    d.slot i c ≠ d.slot j r := by
  intro he
  exact independent_blocks d.targets _ _ c r (covers_all_rows _ d.distinct i.val).1
    (covers_all_rows _ d.distinct j.val).1 ne (congrArg Fin.val he)

def term (i : Cell n) (c : Nat) := idealProduct (d.entry i.1 c) (d.slot i.1 c) i.2
def value (f : GateRoundoff.Format) (x : State n) (i : Cell n) (c : Nat) :=
  (product f (d.entry i.1 c) (d.slot i.1 c) i.2 x).getD 0

def output (f : GateRoundoff.Format) (x : State n) (i : Cell n) :=
  ((List.range d.dim).foldlM (fun acc c => f.round (acc + d.value f x i c)) 0).getD 0

def action (x : State n) (i : Cell n) := ((List.range d.dim).map fun c => d.term i c x).sum

def Input (f : GateRoundoff.Format) (x : State n) : Prop :=
  ∃ K : Rat, 0 ≤ K ∧ 2*K + 2*f.quantum ≤ f.radius ∧
    d.dim * (2*K + 4*f.quantum) ≤ f.radius ∧
    ∀ (i : Cell n) c, c < d.dim →
      |(d.entry i.1 c).1 * x (d.slot i.1 c,i.2)| ≤ K ∧
      |(d.entry i.1 c).2 * x (d.slot i.1 c,!i.2)| ≤ K
def cost (f : GateRoundoff.Format) :=
  (List.range d.dim).foldl (fun e _ => f.quantum + (e + 3*f.quantum)) 0

theorem stored (f : GateRoundoff.Format) (x : State n) (ok : d.Input f x) (i : Cell n) :
    RowStore f x (fun v => d.action v i) (d.output f x i) (d.cost f) := by
  obtain ⟨K,pos,fits,room,terms⟩ := ok
  have q := f.error_nonnegative
  let delta := 2*K + 4*f.quantum
  have nonneg : 0 ≤ delta := by unfold delta; linarith
  have each (c : Nat) (hc : c < d.dim) :
      |d.value f x i c| ≤ 2*K + 3*f.quantum ∧
      RowStore f x (d.term i c) (d.value f x i c) (3*f.quantum) := by
    obtain ⟨z,hz,b,w⟩ := product_store f _ _ _ x K (terms i c hc).1 (terms i c hc).2 fits
    simp only [value,hz,Option.getD_some]
    exact ⟨b,w⟩
  let step := fun a c => f.round (a + d.value f x i c)
  have bound (cs : List Nat) (sub : ∀ c ∈ cs, c < d.dim) (len : cs.length ≤ d.dim) :
      ∃ a, cs.foldlM step 0 = some a ∧ |a| ≤ cs.length * delta := by
    induction cs using List.reverseRecOn with
    | nil => exact ⟨0,rfl,by simp⟩
    | append_singleton cs c ih =>
      simp only [List.length_append,List.length_singleton] at len
      obtain ⟨a,ha,ba⟩ := ih (fun j h => sub j (by simp [h])) (by omega)
      have bc := (each c (sub c (by simp))).1
      have hr := (mul_le_mul_of_nonneg_right (Nat.cast_le (α := Rat) |>.mpr len) nonneg).trans room
      push_cast at hr
      have sum := (abs_add_le a (d.value f x i c)).trans (add_le_add ba bc)
      obtain ⟨z,hz,ez⟩ := f.round_checked (a+d.value f x i c) (by
        unfold delta at *; linarith)
      refine ⟨z,by rw [List.foldlM_append,ha]; simp [step,hz],?_⟩
      simp only [List.length_append,List.length_singleton,Nat.cast_add,Nat.cast_one]
      rw [abs_le] at sum ez ⊢
      unfold delta at *
      constructor <;> linarith
  obtain ⟨z,hz,_⟩ := bound (List.range d.dim) (fun _ h => List.mem_range.mp h) (by simp)
  have out : d.output f x i = z := by unfold output; rw [show _ = some z from hz]; rfl
  rw [out]
  refine dense_store (List.range d.dim) (d.term i) (d.value f x i) (fun _ => 3*f.quantum)
    (fun c h => (each c (List.mem_range.mp h)).2) ?_ z hz
  intro pre c tail split acc ha
  have len := congrArg List.length split
  simp only [List.length_range,List.length_append,List.length_cons] at len
  have sub : ∀ j ∈ pre ++ c :: tail, j < d.dim := by rw [← split]; simp
  obtain ⟨a,h,b⟩ := bound pre (fun j hj => sub j (by simp [hj])) (by omega)
  have eq : a = acc := Option.some.inj (h.symm.trans ha)
  subst a
  have bc := (each c (sub c (by simp))).1
  have room' := (mul_le_mul_of_nonneg_right
    (Nat.cast_le (α := Rat) |>.mpr (show pre.length + 1 ≤ d.dim by omega)) nonneg).trans room
  push_cast at room'
  apply (abs_add_le _ _).trans
  unfold delta at *
  linarith

def rowMatrix (i j : Cell n) :=
  ((List.range d.dim).map fun c =>
    (if j = (d.slot i.1 c,i.2) then (d.entry i.1 c).1 else 0) +
    (if j = (d.slot i.1 c,!i.2) then
      (if i.2 then (d.entry i.1 c).2 else -(d.entry i.1 c).2) else 0)).sum

theorem row_action (x : State n) (i : Cell n) :
    GateRoundoff.act d.rowMatrix x i = d.action x i := by
  unfold GateRoundoff.act rowMatrix action
  induction List.range d.dim with
  | nil => simp
  | cons c cs ih =>
    simp only [List.map_cons,List.sum_cons,add_mul,Finset.sum_add_distrib] at *
    rw [ih]
    cases h : i.2 <;> simp [term,idealProduct,h,ite_mul,sub_eq_add_neg]

theorem row_store (f : GateRoundoff.Format) (x : State n) (ok : d.Input f x) (i : Cell n) :
    RowStore f x (fun v => GateRoundoff.act d.rowMatrix v i) (d.output f x i) (d.cost f) := by
  simp only [row_action]
  exact d.stored f x ok i

-- The fixed two-target specialization uses the same source column products.
theorem four_terms (p : CpuRaw.Precision) (w : d.targets.length = 2)
    (x : State n) (i : Cell n) (c : Nat) :
    let re := fun k => (d.coeff k).1
    let im := fun k => (d.coeff k).2
    let a := fun j => x (d.slot i.1 j,false)
    let b := fun j => x (d.slot i.1 j,true)
    let r := extractBits i.1.val d.targets
    let pair := match p, i.2 with
      | .f32,false => NativeCpuDense.f32_out_re re im a b r c
      | .f32,true => NativeCpuDense.f32_out_im re im a b r c
      | .f64,false => NativeCpuDense.f64_out_re re im a b r c
      | .f64,true => NativeCpuDense.f64_out_im re im a b r c
    d.term i c x = pair.1 + pair.2 := by
  rcases i with ⟨i,b⟩
  cases p <;> cases b <;> simp [term,idealProduct,entry,dim,w,NativeCpuDense.f32_out_re,
    NativeCpuDense.f32_out_im,NativeCpuDense.f64_out_re,NativeCpuDense.f64_out_im,sub_eq_add_neg]

end Dense

-- The two-target early return has no scratch allocation. For a generic
-- unitary, preserve the original CoreError of the first failed request.
structure Scratch (E : Type) where
  tooLarge : Nat → E
  overflow : E
  allocation : Nat → String → E
  missing : E
  reserveExact : Bool → CpuRaw.Precision → Nat → Except String Unit

namespace Scratch
open Aeneas.Std
def dimension (s : Scratch E) (k : Nat) : Except E Unit :=
  if k < UScalarTy.Usize.numBits then .ok () else .error (s.tooLarge k)

def reserve (s : Scratch E) (imag : Bool) (p : CpuRaw.Precision) (len : Nat) : Except E Unit :=
  let bytes := len * (if wide p then 8 else 4)
  if bytes ≤ Usize.max then (s.reserveExact imag p len).mapError (s.allocation bytes)
  else .error s.overflow
end Scratch

inductive DensePath (n : Nat) where
  | two (d : Dense n) (width : d.targets.length = 2)
  | unitary (d : Dense n) (payload : Bool)

namespace DensePath
def data : DensePath n → Dense n
  | .two d _ | .unitary d _ => d

def prepare (p : CpuRaw.Precision) (s : Scratch E) : DensePath n → Except E Unit
  | .two .. => .ok ()
  | .unitary d present => do
    s.dimension d.targets.length
    s.reserve false p d.dim
    s.reserve true p d.dim
    if present then .ok () else .error s.missing

def effect (f : GateRoundoff.Format) (s : Scratch E) (p : CpuRaw.Precision)
    (x : State n) (g : DensePath n) : Aeneas.Std.core.result.Result Unit E × State n :=
  match g.prepare p s with
  | .error e => (.Err e,x)
  | .ok () => (.Ok (),g.data.output f x)

theorem first (d : Dense n) (present : Bool) (p : CpuRaw.Precision) (s : Scratch E)
    (x : State n) (f : GateRoundoff.Format) (e : E) :
    effect f s p x (.unitary d present) = (.Err e,x) ↔
    s.dimension d.targets.length = .error e ∨
    s.dimension d.targets.length = .ok () ∧ (s.reserve false p d.dim = .error e ∨
      s.reserve false p d.dim = .ok () ∧ (s.reserve true p d.dim = .error e ∨
        s.reserve true p d.dim = .ok () ∧ present = false ∧ s.missing = e)) := by
  cases hd : s.dimension d.targets.length <;> cases hr : s.reserve false p d.dim <;>
    cases hi : s.reserve true p d.dim <;> cases present <;>
    simp [effect,prepare,hd,hr,hi,Bind.bind,Except.bind]

end DensePath
#print axioms Dense.row_store
#print axioms DensePath.first
end CpuWrites
