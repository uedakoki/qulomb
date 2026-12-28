import CurrentKraus
import GpuDensityRoundoff
import NativeDensityCell

namespace GpuDensityRoundedSource

open GpuDensityRoundoff

def ops (r : ℚ → Option ℚ) : CurrentKraus.Arithmetic (Option ℚ) where
  neg a := a.map Neg.neg
  mul a b := do r ((← a)*(← b))
  rn a b := do r ((← a)*(← b))
  fma a b c := do r ((← a)*(← b)+(← c))
  add a b := do r ((← a)+(← b))

def inputs (p : Pair) : Option ℚ × Option ℚ := (some p.1,some p.2)

private theorem mul_success (r : ℚ → Option ℚ) (a b p : Pair)
    (h : mul r a b = some p) :
    ∃ u v, r (-(a.2*b.2)) = some u ∧ r (a.1*b.1+u) = some p.1 ∧
      r (a.2*b.1) = some v ∧ r (a.1*b.2+v) = some p.2 := by
  cases hu : r (-(a.2*b.2)) with
  | none => simp [mul,phase,hu] at h
  | some u =>
    cases hr : r (a.1*b.1+u) with
    | none => simp [mul,phase,hu,hr] at h
    | some re =>
      cases hv : r (a.2*b.1) with
      | none => simp [mul,phase,hu,hr,hv] at h
      | some v =>
        cases hi : r (a.1*b.2+v) with
        | none => simp [mul,phase,hu,hr,hv,hi] at h
        | some im =>
          have eq : (re,im) = p := by simpa [mul,phase,hu,hr,hv,hi] using h
          subst p
          exact ⟨u,v,rfl,hr,rfl,hi⟩

private theorem add_success (r : ℚ → Option ℚ) (a b z : Pair)
    (h : addRounded r a b = some z) :
    r (a.1+b.1) = some z.1 ∧ r (a.2+b.2) = some z.2 := by
  cases h₁ : r (a.1+b.1) with
  | none => simp [addRounded,h₁] at h
  | some re =>
    cases h₂ : r (a.2+b.2) with
    | none => simp [addRounded,h₁,h₂] at h
    | some im =>
      have eq : (re,im) = z := by simpa [addRounded,h₁,h₂] using h
      subst z
      exact ⟨rfl,rfl⟩

theorem width_keeps_step (op : CurrentKraus.Arithmetic F) (a l s k : F × F) :
    CurrentKraus.metal32 op a l s k = CurrentKraus.metal64 op a l s k ∧
      CurrentKraus.cuda32 op a l s k = CurrentKraus.cuda64 op a l s k := ⟨rfl,rfl⟩

-- Metal signs a rounded product; LLVM PTX applies the sign before rounding.
-- This law is only about the eligible scalar rounding model (signed zero is
-- not observed here), not a claim that the devices or their modes coincide.
theorem emitted_step (r : ℚ → Option ℚ) (a l s k p q z : Pair)
    (signedRound : ∀ x, r (-x) = (r x).map Neg.neg)
    (left : mul r l s = some p) (right : mul r (star k) p = some q)
    (commit : addRounded r a q = some z) :
    CurrentKraus.metal32 (ops r) (inputs a) (inputs l) (inputs s) (inputs k) = inputs z ∧
      CurrentKraus.cuda32 (ops r) (inputs a) (inputs l) (inputs s) (inputs k) = inputs z := by
  obtain ⟨u,v,hu,pr,hv,pi⟩ := mul_success r l s p left
  obtain ⟨w,t,hw,qr,ht,qi⟩ := mul_success r (star k) p q right
  obtain ⟨zr,zi⟩ := add_success r a q z commit
  have um : (r (l.2*s.2)).map Neg.neg = some u := by rw [← signedRound]; exact hu
  have wr : r (p.2*k.2) = some w := by simpa [GpuDensityRoundoff.star, neg_mul, mul_comm] using hw
  have tr : r (p.1*(-k.2)) = some t := by simpa [GpuDensityRoundoff.star, mul_comm] using ht
  have tn : r (-(p.1*k.2)) = some t := by simpa only [mul_neg] using tr
  have tm : (r (p.1*k.2)).map Neg.neg = some t := by rw [← signedRound]; exact tn
  have qr' : r (p.1*k.1+w) = some q.1 := by simpa [GpuDensityRoundoff.star,mul_comm] using qr
  have qi' : r (p.2*k.1+t) = some q.2 := by simpa [GpuDensityRoundoff.star,mul_comm] using qi
  constructor
  · simp [CurrentKraus.metal32,ops,inputs,um,pr,hv,pi,wr,qr',tm,qi',zr,zi]
  · have wr' : r (k.2*p.2) = some w := by simpa [mul_comm] using wr
    simp [CurrentKraus.cuda32,ops,inputs,hu,pr,hv,pi,wr',qr',tn,qi',zr,zi]

inductive Backend where | metal | cuda

def step (backend : Backend) (r : ℚ → Option ℚ) (a : Pair) (t : Term) : Option Pair :=
  let action := match backend with
    | .metal => CurrentKraus.metal32 (ops r)
    | .cuda => CurrentKraus.cuda32 (ops r)
  let value := action (inputs a) (inputs t.left) (inputs t.cell) (inputs t.right)
  do pure (← value.1, ← value.2)

def run (backend : Backend) (r : ℚ → Option ℚ) (a : Pair) : List Term → Option Pair
  | [] => some a
  | t::ts => (step backend r a t).bind (fun next => run backend r next ts)

theorem run_refines_finite_fold (backend : Backend) (r : ℚ → Option ℚ)
    (signedRound : ∀ x, r (-x) = (r x).map Neg.neg) (ts : List Term) {a z : Pair}
    (h : fold r a ts = some z) : run backend r a ts = some z := by
  induction ts generalizing a with
  | nil => exact h
  | cons t ts ih =>
    cases hl : mul r t.left t.cell with
    | none => simp [fold,triple,hl] at h
    | some p =>
      cases hr : mul r (star t.right) p with
      | none => simp [fold,triple,hl,hr] at h
      | some q =>
        cases hc : addRounded r a q with
        | none => simp [fold,triple,hl,hr,hc] at h
        | some next =>
          have hs : fold r next ts = some z := by simpa [fold,triple,hl,hr,hc] using h
          obtain ⟨left,right⟩ := emitted_step r a t.left t.cell t.right p q next signedRound hl hr hc
          have eq : step backend r a t = some next := by
            cases backend with
            | metal => simp only [step]; rw [left]; rfl
            | cuda => simp only [step]; rw [right]; rfl
          simp [run,eq,ih hs]

-- Use the already audited production branch→row→column walk and address
-- projection. The floating-point proof does not invent a second walk.
def cellTerms (len dim count index : Nat) (targets : List Nat)
    (rho kraus : Nat → Pair) : List Term :=
  (NativeDensityCell.walk dim count).map fun (op,row,col) =>
    let (l,s,k) := NativeDensityCell.addresses len dim index op row col targets
    ⟨kraus l,rho s,kraus k⟩

private theorem exact_update (acc l s k : Pair) :
    add acc (product (product l s) (star k)) =
      NativeDensityCell.update (·+·) (·-·) (·*·) acc l s k := by
  ext <;> simp [add,product,GpuDensityRoundoff.star,NativeDensityCell.update]
  ring

-- The exact result here is the source projection already proved to be
-- Kraus.channel by source_exact_cell, not an ideal result fitted to a fixture.
theorem exact_cell (len dim count index : Nat) (targets : List Nat)
    (rho kraus : Nat → Pair) (active : index < len*len) :
    NativeDensityCell.effects len dim count index targets 0 (·+·) (·-·) (·*·) rho kraus =
      some (index, exactFold (0,0) (cellTerms len dim count index targets rho kraus)) := by
  simp only [NativeDensityCell.effects,active,↓reduceIte,exactFold,cellTerms,List.foldl_map]
  congr 3
  funext acc oct
  rcases oct with ⟨op,row,col⟩
  exact (exact_update acc _ _ _).symm

theorem finite_cell (backend : Backend) (f : GateRoundoff.Format)
    (signedRound : ∀ x, f.round (-x) = (f.round x).map Neg.neg)
    (len dim count index : Nat) (targets : List Nat) (rho kraus : Nat → Pair)
    {A X : ℚ} (A₀ : 0 ≤ A) (X₀ : 0 ≤ X) (active : index < len*len)
    (h : ∀ t ∈ cellTerms len dim count index targets rho kraus,
      within A t.left ∧ within X t.cell ∧ within A t.right)
    (leftRoom : 2*(A*X)+f.quantum ≤ f.radius)
    (rightRoom : 2*((2*(A*X)+2*f.quantum)*A)+f.quantum ≤ f.radius)
    (fits : (cellTerms len dim count index targets rho kraus).length *
      (termMagnitude A X + termResidual A f.quantum + f.quantum) ≤ f.radius) :
    ∃ y ideal,
      run backend f.round (0,0) (cellTerms len dim count index targets rho kraus) = some y ∧
      NativeDensityCell.effects len dim count index targets 0 (·+·) (·-·) (·*·) rho kraus =
        some (index,ideal) ∧
      near ((cellTerms len dim count index targets rho kraus).length *
        (termResidual A f.quantum + f.quantum)) y ideal := by
  have zero : within 0 (0,0) := by norm_num [within]
  have nearZero : near 0 (0,0) (0,0) := by norm_num [near]
  obtain ⟨y,hy,ey,_⟩ := fold_bound f _ A₀ X₀ h zero nearZero leftRoom rightRoom
    (by simpa using fits)
  exact ⟨y, _, run_refines_finite_fold backend f.round signedRound _ hy,
    exact_cell len dim count index targets rho kraus active, by simpa using ey⟩

-- A next channel consumes the stored cell returned by the previous one.
-- This wrapper exposes one explicit recurrence step to the existing ordered
-- schedule proof, rather than requiring that the previous error is zero.
theorem finite_cell_with_input_error (backend : Backend) (f : GateRoundoff.Format)
    (signedRound : ∀ x, f.round (-x) = (f.round x).map Neg.neg)
    (len dim count index : Nat) (targets : List Nat) (rho reference kraus : Nat → Pair)
    {A X delta : ℚ} (A₀ : 0 ≤ A) (X₀ : 0 ≤ X) (active : index < len*len)
    (h : ∀ t ∈ cellTerms len dim count index targets rho kraus,
      within A t.left ∧ within X t.cell ∧ within A t.right)
    (previous : ∀ i, near delta (rho i) (reference i))
    (leftRoom : 2*(A*X)+f.quantum ≤ f.radius)
    (rightRoom : 2*((2*(A*X)+2*f.quantum)*A)+f.quantum ≤ f.radius)
    (fits : (cellTerms len dim count index targets rho kraus).length *
      (termMagnitude A X + termResidual A f.quantum + f.quantum) ≤ f.radius) :
    ∃ y ideal,
      run backend f.round (0,0) (cellTerms len dim count index targets rho kraus) = some y ∧
      NativeDensityCell.effects len dim count index targets 0 (·+·) (·-·) (·*·) reference kraus =
        some (index,ideal) ∧
      near ((cellTerms len dim count index targets rho kraus).length *
        (termResidual A f.quantum + f.quantum + 2*((2*(delta*A))*A))) y ideal := by
  obtain ⟨out,ideal,runOut,oldProof,err⟩ := finite_cell backend f signedRound
    len dim count index targets rho kraus A₀ X₀ active h leftRoom rightRoom fits
  rw [exact_cell len dim count index targets rho kraus active] at oldProof
  simp only [Option.some.injEq,Prod.mk.injEq,true_and] at oldProof
  subst ideal
  let adr := fun (o,r,c) => NativeDensityCell.addresses len dim index o r c targets
  have zero : near 0 (0,0) (0,0) := by norm_num [near]
  have gain := fold_input_gain (NativeDensityCell.walk dim count)
    (fun i => kraus (adr i).1) (fun i => reference (adr i).2.1) (fun i => rho (adr i).2.1)
    (fun i => kraus (adr i).2.2) zero (A := A) (by
      intro i hi
      have inside : (⟨kraus (adr i).1,rho (adr i).2.1,kraus (adr i).2.2⟩ : Term) ∈
          cellTerms len dim count index targets rho kraus :=
        List.mem_map.mpr ⟨i,hi, by cases i; rfl⟩
      exact ⟨(h _ inside).1,(h _ inside).2.2,previous _⟩)
  have get := near_trans err (by
    simpa only [zero_add, cellTerms, adr] using gain :
      near ((NativeDensityCell.walk dim count).length*(2*((2*(delta*A))*A)))
        (exactFold (0,0) (cellTerms len dim count index targets rho kraus))
        (exactFold (0,0) (cellTerms len dim count index targets reference kraus)))
  refine ⟨out, _, runOut, exact_cell len dim count index targets reference kraus active, ?_⟩
  simpa [cellTerms, mul_add] using get

-- The bounded cell must be the very cell consumed by the observable
-- kernel. Option injectivity pairs the two proven witnesses with the actual
-- input planes and independently defined exact effect; no residual for the
-- whole public result is assumed.
theorem raw_after_channel (backend : Backend) (f : GateRoundoff.Format)
    (n dim count : Nat) (targets : List Nat) (target : Nat → Nat) (phase : Nat → Pair)
    (rho reference kraus : Nat → Pair) (ideal stored : Nat → Nat → Pair)
    (leaf : Nat → ℚ) (residual bound : Nat → Nat → ℚ) {delta leafError : ℚ}
    (valid : ∀ i < 2^n, target i < 2^n) (phases : ∀ i < 2^n, pauliPhase (phase i))
    (cells : ∀ i < 2^n, let index := i * 2^n + target i
      let terms := cellTerms (2^n) dim count index targets rho kraus
      ∃ out expected, run backend f.round (0,0) terms = some out ∧
        NativeDensityCell.effects (2^n) dim count index targets 0 (·+·) (·-·) (·*·)
          reference kraus = some (index,expected) ∧ near delta out expected)
    (actual : ∀ i < 2^n, run backend f.round (0,0)
      (cellTerms (2^n) dim count (i * 2^n + target i) targets rho kraus) = some (stored i (target i)))
    (exactCell : ∀ i < 2^n, NativeDensityCell.effects (2^n) dim count (i * 2^n + target i)
      targets 0 (·+·) (·-·) (·*·) reference kraus = some (i * 2^n + target i, ideal i (target i)))
    (leaves : ∀ i < 2^n, |leaf i - GpuDensityObservable.realProduct (phase i) (stored i (target i))|
      ≤ leafError) (adds : ∀ level i, i < 2^level → |residual level i| ≤ bound level i) :
    |GpuDensityObservable.withResidual residual n leaf -
      GpuDensityObservable.rawTrace (2^n) ideal target phase| ≤
      (2^n : ℚ)*(delta+leafError) + GpuDensityObservable.budget bound n := by
  apply observable_bound n target phase ideal stored leaf residual bound valid phases _ leaves adds
  intro i hi
  obtain ⟨out,ref,ho,hr,hxy⟩ := cells i hi
  have eo : out = stored i (target i) := Option.some.inj (ho.symm.trans (actual i hi))
  have er : ref = ideal i (target i) :=
    congrArg Prod.snd (Option.some.inj (hr.symm.trans (exactCell i hi)))
  simpa only [eo,er] using hxy

#print axioms emitted_step
#print axioms run_refines_finite_fold
#print axioms finite_cell_with_input_error
#print axioms raw_after_channel

end GpuDensityRoundedSource
