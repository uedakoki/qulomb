import CpuMixedGroup
import FusionAssemblyCaller
import Mathlib.Data.Fintype.EquivFin

/-! The finite exact model's coordinates are the little-endian binary basis
and two rational components. This identifies them with the complex module
used by GroupOrder, without assigning any floating-point behavior. -/
namespace CpuMixedSource
open CpuMixedSchedule FusionAssembly
open Aeneas Aeneas.Std QulombPair CpuPairRefinement CpuScalarRoundoff
open CpuDenseRoundoff (Nearest checkedFormat radius)
open scoped BigOperators

/-- Exact complex values of represented input components. -/
structure ComplexRat where
  re : ℚ
  im : ℚ
deriving DecidableEq

namespace ComplexRat

instance (n : Nat) : OfNat ComplexRat n := ⟨⟨n, 0⟩⟩
instance : NatCast ComplexRat := ⟨fun n => ⟨n, 0⟩⟩
instance : Add ComplexRat := ⟨fun a b => ⟨a.re + b.re, a.im + b.im⟩⟩
instance : Mul ComplexRat :=
  ⟨fun a b => ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩⟩
instance : SMul Nat ComplexRat := ⟨fun n a => (n : ComplexRat) * a⟩

private def pow (a : ComplexRat) : Nat → ComplexRat
  | 0 => 1
  | n+1 => pow a n * a

instance : HPow ComplexRat Nat ComplexRat := ⟨pow⟩

private theorem same {a b : ComplexRat} (re : a.re = b.re) (im : a.im = b.im) : a = b := by
  cases a; cases b; simp_all

@[simp] theorem add_re (a b : ComplexRat) : (a+b).re = a.re+b.re := rfl
@[simp] theorem add_im (a b : ComplexRat) : (a+b).im = a.im+b.im := rfl
@[simp] theorem mul_re (a b : ComplexRat) : (a*b).re = a.re*b.re - a.im*b.im := rfl
@[simp] theorem mul_im (a b : ComplexRat) : (a*b).im = a.re*b.im + a.im*b.re := rfl
@[simp] theorem zero_re : (0 : ComplexRat).re = 0 := rfl
@[simp] theorem zero_im : (0 : ComplexRat).im = 0 := rfl
@[simp] theorem one_re : (1 : ComplexRat).re = 1 := rfl
@[simp] theorem one_im : (1 : ComplexRat).im = 0 := rfl

instance exactSemiring : Lean.Grind.CommSemiring ComplexRat where
  add_zero := by intro; apply same <;> simp
  add_comm := by intro a b; apply same <;> simp [add_comm]
  add_assoc := by intro a b c; apply same <;> simp [add_assoc]
  mul_assoc := by intro a b c; apply same <;> simp <;> ring
  mul_one := by intro a; apply same <;> simp
  one_mul := by intro a; apply same <;> simp
  left_distrib := by intro a b c; apply same <;> simp <;> ring
  right_distrib := by intro a b c; apply same <;> simp <;> ring
  zero_mul := by intro a; apply same <;> simp
  mul_zero := by intro a; apply same <;> simp
  pow_zero := by intros; rfl
  pow_succ := by intros; rfl
  ofNat_succ := by
    intro n
    apply same
    · change ((n + 1 : Nat) : ℚ) = (n : ℚ) + 1
      simp
    · change (0 : ℚ) = 0 + 0
      simp
  mul_comm := by intro a b; apply same <;> simp <;> ring
end ComplexRat

private def basisBits {n : Nat} (v : Basis n) : Fin n → Bool := fun i => v.val.testBit i

private theorem basisBits_inj {n : Nat} : Function.Injective (@basisBits n) := by
  intro a b equal
  apply Fin.ext
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases inside : i < n
  · exact congrFun equal ⟨i, inside⟩
  · have hi := Nat.le_of_not_gt inside
    rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le a.isLt (Nat.pow_le_pow_right (by decide : 0 < 2) hi)),
      Nat.testBit_lt_two_pow (lt_of_lt_of_le b.isLt (Nat.pow_le_pow_right (by decide : 0 < 2) hi))]

private noncomputable def basisBitsEquiv (n : Nat) : Basis n ≃ (Fin n → Bool) :=
  Equiv.ofBijective basisBits ((Fintype.bijective_iff_injective_and_card _).2
    ⟨basisBits_inj, by rw [Fintype.card_pi_const]; simp⟩)

private def usizeBit {n : Nat} (width : n < 2^UScalarTy.Usize.numBits) (q : Fin n) : Usize :=
  Usize.ofNatCore q.val (lt_trans q.isLt width)

noncomputable def referenceView {n : Nat} (width : n < 2^UScalarTy.Usize.numBits)
    (state : State n) (bits : Usize → Bool) : ComplexRat :=
  let basis := (basisBitsEquiv n).symm (fun q => bits (usizeBit width q))
  ⟨state (basis, false), state (basis, true)⟩

private theorem basis_rule {n : Nat} (width : n < 2^UScalarTy.Usize.numBits) (basis : Basis n) :
    (basisBitsEquiv n).symm (fun q => basis.val.testBit (usizeBit width q).val) = basis := by
  have same : (fun q : Fin n => basis.val.testBit (usizeBit width q).val) = basisBits basis := by
    funext q
    simp [basisBits, usizeBit, Usize.ofNatCore_val_eq]
  rw [same]
  exact (basisBitsEquiv n).symm_apply_apply basis

theorem referenceView_injective {n : Nat} (width : n < 2^UScalarTy.Usize.numBits) :
    Function.Injective (@referenceView n width) := by
  intro a b h
  funext cell
  obtain ⟨basis, imaginary⟩ := cell
  have exact := congrFun h (fun q => basis.val.testBit q.val)
  unfold referenceView at exact
  rw [basis_rule] at exact
  cases imaginary
  · exact congrArg ComplexRat.re exact
  · exact congrArg ComplexRat.im exact

private noncomputable def basisFor {n : Nat} (width : n < 2^UScalarTy.Usize.numBits)
    (bits : Usize → Bool) : Basis n :=
  (basisBitsEquiv n).symm (fun q => bits (usizeBit width q))

private theorem picked_bit {n : Nat} (width : n < 2^UScalarTy.Usize.numBits)
    (bits : Usize → Bool) (q : Fin n) :
    (basisFor width bits).val.testBit q.val = bits (usizeBit width q) := by
  exact congrFun ((basisBitsEquiv n).apply_symm_apply _) q

private def member (b : Bool) : Fin 2 := if b then 1 else 0

private def selectMember {n : Nat} (t : Fin n) (basis : Basis n) (b : Bool) : Basis n :=
  let c := PairIndex.decode t basis.val
  let next : PairIndex.Coord t := (c.1, member b, c.2.2)
  have within : PairIndex.encode c < 2^n := by simp [c, PairIndex.encode_decode]
  ⟨PairIndex.encode next, (PairIndex.encode_lt_iff t.isLt next).2
    ((PairIndex.encode_lt_iff t.isLt c).1 within)⟩

private theorem encoded_bit {q : Nat} (block : Nat) (m : Fin 2) (off : Fin (2^q)) (i : Nat) :
    (PairIndex.encode (block, m, off)).testBit i =
      if i < q then off.val.testBit i else
        if i = q then m.val.testBit 0 else block.testBit (i - q - 1) := by
  rw [PairIndex.encode, Nat.add_comm, Nat.testBit_two_pow_mul_add _ off.isLt]
  by_cases below : i < q
  · simp [below]
  · simp only [below, ↓reduceIte]
    have group : m.val + 2*block = 2^1*block + m.val := by omega
    rw [group, Nat.testBit_two_pow_mul_add _ m.isLt]
    by_cases hit : i = q
    · simp [hit]
    · have right : ¬ i - q < 1 := by omega
      simp [hit, right]

private theorem select_bit {n : Nat} (t : Fin n) (basis : Basis n) (b : Bool) (i : Nat) :
    (selectMember t basis b).val.testBit i =
      if i = t.val then b else basis.val.testBit i := by
  let c := PairIndex.decode t basis.val
  change (PairIndex.encode (c.1, member b, c.2.2)).testBit i = _
  rw [← PairIndex.encode_decode t basis.val]
  change (PairIndex.encode (c.1, member b, c.2.2)).testBit i =
    if i = t.val then b else (PairIndex.encode (c.1, c.2.1, c.2.2)).testBit i
  rw [encoded_bit, encoded_bit]
  by_cases below : i < t.val
  · simp [below, Nat.ne_of_lt below]
  · by_cases hit : i = t.val
    · cases b <;> simp [hit, member]
    · simp [below, hit]

private theorem usizeBit_injective {n : Nat} (width : n < 2^UScalarTy.Usize.numBits) :
    Function.Injective (@usizeBit n width) := by
  intro a b h
  apply Fin.ext
  simpa [usizeBit, Usize.ofNatCore_val_eq] using congrArg (fun x : Usize => x.val) h

private theorem set_basis {n : Nat} (width : n < 2^UScalarTy.Usize.numBits)
    (t : Fin n) (bits : Usize → Bool) (b : Bool) :
    basisFor width (Fusion.setBit bits (usizeBit width t) b) =
      selectMember t (basisFor width bits) b := by
  apply basisBits_inj
  funext q
  change (basisFor width (Fusion.setBit bits (usizeBit width t) b)).val.testBit q.val = _
  rw [picked_bit]
  change Fusion.setBit bits (usizeBit width t) b (usizeBit width q) =
    (selectMember t (basisFor width bits) b).val.testBit q.val
  rw [select_bit, picked_bit]
  by_cases hit : q = t
  · simp [hit, Fusion.setBit]
  · have unequal : q.val ≠ t.val := fun e => hit (Fin.ext e)
    have selected : usizeBit width q ≠ usizeBit width t := fun e => hit (usizeBit_injective width e)
    simp [Fusion.setBit, unequal, selected]

private theorem select_own {n : Nat} (t : Fin n) (basis : Basis n) :
    selectMember t basis (basis.val.testBit t) = basis := by
  apply Fin.ext
  apply Nat.eq_of_testBit_eq
  intro i
  rw [select_bit]
  split <;> simp_all

private def blockOf {n : Nat} (t : Fin n) (basis : Basis n) : Fin (2^(n-(t.val+1))) :=
  ⟨(PairIndex.decode t basis.val).1, (PairIndex.encode_lt_iff t.isLt _).1 (by
    rw [PairIndex.encode_decode]
    exact basis.isLt)⟩

private def offsetOf {n : Nat} (t : Fin n) (basis : Basis n) : Fin (2^t.val) :=
  (PairIndex.decode t basis.val).2.2

private def boolLane (high imag : Bool) : Lane :=
  ⟨2 * high.toNat + imag.toNat, by cases high <;> cases imag <;> decide⟩

private theorem lane_sees_basis {n : Nat} (t : Fin n) (basis : Basis n) (high imag : Bool) :
    readPairCell t.isLt (blockOf t basis) (offsetOf t basis) (boolLane high imag) =
      (selectMember t basis high, imag) := by
  cases high <;> cases imag <;> rfl

private def exactEntry (mat : Fusion.Matrix ComplexRat) (row col : Nat) : ComplexRat :=
  if row = 0 then (if col = 0 then mat.1.1 else mat.1.2)
  else (if col = 0 then mat.2.1 else mat.2.2)

def matrixPlane (mat : Fusion.Matrix ComplexRat) (imag : Bool) : Plane :=
  fun atIndex => let c := exactEntry mat (atIndex / 2) (atIndex % 2)
                 if imag then c.im else c.re

noncomputable def exactPairMatrix {n : Nat} (q : Usize) (mat : Fusion.Matrix ComplexRat) :
    Cell n → Cell n → ℚ :=
  if admitted : q.val < n then
    pairRows admitted (matrix (matrixPlane mat false) (matrixPlane mat true))
  else fun _ _ => 0

private theorem split_lanes (x : Lane → ℚ) : (∑ k, x k) = x 0 + x 1 + x 2 + x 3 := by
  have exactly : (Finset.univ : Finset Lane) = {0,1,2,3} := by decide
  rw [exactly]
  norm_num [Finset.sum_insert]
  ring

private def componentComplex (a : ComplexRat) (imag : Bool) : ℚ :=
  if imag then a.im else a.re

private theorem components_act (mat : Fusion.Matrix ComplexRat) (lo hi : ComplexRat)
    (high imag : Bool) :
    GateRoundoff.act (matrix (matrixPlane mat false) (matrixPlane mat true))
      (fun j => componentComplex (if j.val / 2 != 0 then hi else lo) (j.val % 2 != 0))
      (boolLane high imag) =
      componentComplex (if high then (Fusion.act mat (lo, hi)).2 else (Fusion.act mat (lo, hi)).1) imag := by
  cases high <;> cases imag <;>
    rw [GateRoundoff.act, split_lanes] <;>
    norm_num [FusionAssembly.matrix, componentComplex, matrixPlane, exactEntry, boolLane, Fusion.act] <;>
    ring

private theorem lane_representation (i : Lane) :
    boolLane (i.val / 2 != 0) (i.val % 2 != 0) = i := by decide +revert

/-- For each in-range bit, the exact complex action on the full bit basis
    is the same operator as the lifted four-row real/imaginary pair matrix.
    No platform rounding or callback correctness is needed for this bridge. -/
theorem referenceView_pair_action {n : Nat} (width : n < 2^UScalarTy.Usize.numBits)
    (target : Usize) (valid : target.val < n) (mat : Fusion.Matrix ComplexRat) (state : State n) :
    referenceView width (GateRoundoff.act (exactPairMatrix target mat) state) =
      Fusion.applyAt target mat (referenceView width state) := by
  funext bits
  let t : Fin n := ⟨target.val, valid⟩
  have sameTarget : usizeBit width t = target := by
    apply UScalar.eq_of_val_eq
    simp [usizeBit, t, Usize.ofNatCore_val_eq]
  let basis := basisFor width bits
  let loBasis := selectMember t basis false
  let hiBasis := selectMember t basis true
  let lo : ComplexRat := ⟨state (loBasis,false),state (loBasis,true)⟩
  let hi : ComplexRat := ⟨state (hiBasis,false),state (hiBasis,true)⟩
  let high := bits target
  have chosen : basis.val.testBit t.val = high := by
    change (basisFor width bits).val.testBit t.val = bits target
    rw [picked_bit, sameTarget]
  have preimage (j : Lane) :
      readPairCell valid (blockOf t basis) (offsetOf t basis) j =
        (selectMember t basis (j.val / 2 != 0), j.val % 2 != 0) := by
    simpa only [lane_representation] using
      lane_sees_basis t basis (j.val / 2 != 0) (j.val % 2 != 0)
  have chosenCell (imag : Bool) :
      readPairCell valid (blockOf t basis) (offsetOf t basis) (boolLane high imag) = (basis,imag) := by
    rw [lane_sees_basis, ← chosen, select_own]
  have onBranch (b : Bool) :
      basisFor width (Fusion.setBit bits target b) = selectMember t basis b := by
    rw [← sameTarget]
    exact set_basis width t bits b
  have math (imag : Bool) :
      GateRoundoff.act (exactPairMatrix target mat) state (basis, imag) =
        componentComplex
          (if high then (Fusion.act mat (lo,hi)).2 else (Fusion.act mat (lo,hi)).1) imag := by
    rw [← chosenCell imag]
    simp only [exactPairMatrix, valid, ↓reduceDIte]
    rw [pair_row_action]
    have readable :
        (fun j => state (readPairCell valid (blockOf t basis) (offsetOf t basis) j)) =
        (fun j => componentComplex (if j.val / 2 != 0 then hi else lo) (j.val % 2 != 0)) := by
      funext j
      rw [preimage]
      by_cases h : j.val / 2 != 0 <;> by_cases k : j.val % 2 != 0 <;>
        simp [componentComplex, lo, hi, loBasis, hiBasis, h, k]
    rw [readable]
    exact components_act mat lo hi high imag
  change
    (⟨GateRoundoff.act (exactPairMatrix target mat) state (basis,false),
      GateRoundoff.act (exactPairMatrix target mat) state (basis,true)⟩ : ComplexRat) = _
  have inputs (b : Bool) :
      referenceView width state (Fusion.setBit bits target b) =
        ⟨state (selectMember t basis b,false), state (selectMember t basis b,true)⟩ := by
    change (⟨state (basisFor width (Fusion.setBit bits target b), false),
      state (basisFor width (Fusion.setBit bits target b), true)⟩ : ComplexRat) = _
    rw [onBranch]
  unfold Fusion.applyAt
  rw [inputs false, inputs true]
  apply ComplexRat.same
  · exact math false
  · exact math true

/-- The caller uses the actual stored coefficients in this order.
    Under finite decoding, they represent the independent matrix passed
    into the exact sequence; no conversion or transcendental claim. -/
def storedMatrix (re im : Plane) : Fusion.Matrix ComplexRat :=
  ((⟨re 0, im 0⟩,⟨re 1, im 1⟩),(⟨re 2, im 2⟩,⟨re 3, im 3⟩))

private theorem components_of_stored (re im : Plane) (r : Nat) (fits : r < 4) (imag : Bool) :
    matrixPlane (storedMatrix re im) imag r = (if imag then im r else re r) := by
  have choices : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega
  rcases choices with rfl | rfl | rfl | rfl <;>
    cases imag <;> rfl

theorem source_pair_matrix_read (re im : Plane) (out input : Lane) :
    matrix (matrixPlane (storedMatrix re im) false) (matrixPlane (storedMatrix re im) true)
      out input = matrix re im out input := by
  have fits : out.val / 2 * 2 + input.val / 2 < 4 := by
    have := out.isLt
    have := input.isLt
    omega
  simp only [matrix, components_of_stored _ _ _ fits, Bool.false_eq_true, ↓reduceIte]

theorem active_stored_reference {n : Nat} (target : Usize) (valid : target.val < n) (re im : Plane) :
    exactPairMatrix target (storedMatrix re im) = pairRows valid (matrix re im) := by
  have coefficients : matrix (matrixPlane (storedMatrix re im) false)
      (matrixPlane (storedMatrix re im) true) = matrix re im := by
    funext row col
    exact source_pair_matrix_read re im row col
  simp only [exactPairMatrix, valid, ↓reduceDIte, coefficients]

/-- The abstract exact-view premise of the mixed grouping theorem is
    discharged for the concrete finite complex basis, on every target
    actually present in the admitted list. Local numeric bounds still
    come from the appropriate reached execution callbacks. -/
theorem exact_source_grouped_local_budgets {n : Nat} (width : n < 2^UScalarTy.Usize.numBits)
    (gates : List (Fusion.Gate Usize ComplexRat))
    (targets : alloc.vec.Vec Usize) (empty : targets.val = [])
    (space : gates.length ≤ Usize.max) (valid : ∀ q ∈ gates.map Prod.fst, q.val < n)
    (directStep : State n → Fusion.Gate Usize ComplexRat → State n)
    (groupedStep : State n → Usize → State n)
    (directGain : Fusion.Gate Usize ComplexRat → ℚ) (groupedGain : Usize → ℚ)
    (directRound : State n → Fusion.Gate Usize ComplexRat → ℚ) (groupedRound : State n → Usize → ℚ)
    (initial : State n) :
    let directRows := fun g : Fusion.Gate Usize ComplexRat => exactPairMatrix g.1 g.2
    let groupedRows := fun t =>
      exactPairMatrix t (Fusion.sequenceMatrix ((Fusion.select t gates).map Prod.snd))
    ReachedBounds directRows directStep directGain directRound (NativePlan.f64Expansion gates) initial →
    rememberAll targets (gates.map Prod.fst) ⦃ out =>
      ReachedBounds groupedRows groupedStep groupedGain groupedRound out.val initial →
      ∀ i, |((NativePlan.f64Expansion gates).foldl directStep initial) i -
        (out.val.foldl groupedStep initial) i| ≤
        reachedBudget directStep directGain directRound (NativePlan.f64Expansion gates) initial 0 +
          reachedBudget groupedStep groupedGain groupedRound out.val initial 0 ⦄ :=
  source_grouped_local_budgets gates targets empty space (referenceView width)
    (referenceView_injective width) exactPairMatrix
    (fun target present => referenceView_pair_action width target (valid target present))
    directStep groupedStep directGain groupedGain directRound groupedRound initial

/-! Exact matrix assembled from the same target subsequence.
The source projection applies later * accumulated; this proof compares
columns to the original mathematical sequence, without assuming commutation
within one target. -/

private def columnValues (mat : Fusion.Matrix ComplexRat) (c : Fin 2) : ComplexRat × ComplexRat :=
  (exactEntry mat 0 c, exactEntry mat 1 c)

private def asColumn (pair : ComplexRat × ComplexRat) : Column :=
  fun j => componentComplex (if j.val / 2 != 0 then pair.2 else pair.1) (j.val % 2 != 0)

private theorem select_column (mat : Fusion.Matrix ComplexRat) (c : Fin 2) :
    column (matrixPlane mat false) (matrixPlane mat true) c = asColumn (columnValues mat c) := by
  funext i
  fin_cases c <;> fin_cases i <;> rfl

private theorem stored_columns (re im : Plane) (c : Fin 2) :
    column re im c = asColumn (columnValues (storedMatrix re im) c) := by
  funext i
  fin_cases c <;> fin_cases i <;> rfl

private theorem act_columns (a : Fusion.Matrix ComplexRat) (x : ComplexRat × ComplexRat) :
    GateRoundoff.act (matrix (matrixPlane a false) (matrixPlane a true)) (asColumn x) =
      asColumn (Fusion.act a x) := by
  obtain ⟨lo,hi⟩ := x
  funext i
  have h := components_act a lo hi (i.val / 2 != 0) (i.val % 2 != 0)
  rw [lane_representation i] at h
  exact h

private theorem latter_product_column (a b : Fusion.Matrix ComplexRat) (c : Fin 2) :
    Fusion.act a (columnValues b c) = columnValues (Fusion.mul a b) c := by
  fin_cases c <;> rfl

private theorem folding_matrix_later (a b c : Fusion.Matrix ComplexRat) :
    Fusion.mul a (Fusion.mul b c) = Fusion.mul (Fusion.mul a b) c := by
  apply Prod.ext <;> apply Prod.ext <;> apply ComplexRat.same <;> simp [Fusion.mul] <;> ring

private theorem prepend_matrix (first : Fusion.Matrix ComplexRat)
    (xs : List (Fusion.Matrix ComplexRat)) :
    xs.foldl (fun earlier later => Fusion.mul later earlier) first =
      Fusion.sequenceMatrix (first :: xs) := by
  induction xs generalizing first with
  | nil =>
    change first = Fusion.mul (((1 : ComplexRat),0),(0,1)) first
    apply Prod.ext <;> apply Prod.ext <;> apply ComplexRat.same <;> simp [Fusion.mul]
  | cons x more ih =>
    rw [List.foldl_cons, ih]
    change Fusion.mul (Fusion.sequenceMatrix more) (Fusion.mul x first) =
      Fusion.mul (Fusion.mul (Fusion.sequenceMatrix more) x) first
    exact folding_matrix_later _ _ _

private theorem exact_column_prefix {M : Type*} (re im : M → Plane)
    (first : M) (rest : List M) (k : Nat) (within : k ≤ rest.length) (c : Fin 2) :
    let next := fun i : Nat => rest[i]?.getD first
    let decode := fun x => storedMatrix (re x) (im x)
    exactColumn (re ∘ next) (im ∘ next) (column (re first) (im first) c) k =
      asColumn (columnValues
        (((rest.take k).map decode).foldl (fun a b => Fusion.mul b a) (decode first)) c) := by
  induction k with
  | zero => simpa only [exactColumn, List.take_zero, List.map_nil, List.foldl_nil] using
      stored_columns (re first) (im first) c
  | succ k ih =>
    let x := rest[k]?.getD first
    have inside : k < rest.length := by omega
    let decode := fun x => storedMatrix (re x) (im x)
    let prior := fun v => exactColumn (re ∘ (fun i => rest[i]?.getD first))
      (im ∘ (fun i => rest[i]?.getD first)) (column (re first) (im first) c) v
    change GateRoundoff.act (matrix (re x) (im x)) (prior k) =
      asColumn (columnValues
        (((rest.take (k+1)).map decode).foldl (fun a b => Fusion.mul b a) (decode first)) c)
    have bounds : k ≤ rest.length := by omega
    have sourceIndex : rest[k] = x := by simp [x, List.getElem?_eq_getElem inside]
    have coeff : matrix (matrixPlane (decode x) false) (matrixPlane (decode x) true) =
        matrix (re x) (im x) := by
      funext i j
      exact source_pair_matrix_read (re x) (im x) i j
    rw [show prior k = _ from ih bounds, List.take_succ_eq_append_getElem inside, List.map_append,
      List.foldl_append, List.map_singleton, List.foldl_cons, List.foldl_nil, sourceIndex, ← coeff,
      act_columns, latter_product_column]

/-- Decode the stored matrices from one original target subsequence. The
    exact comparison columns used by the verified f32 assembly proof are
    those of the independent sequenceMatrix with later gates on the left. -/
theorem f32_exact_columns_match_source {M : Type*} (re im : M → Plane)
    (first : M) (rest : List M) (c : Fin 2) :
    let next := fun i : Nat => rest[i]?.getD first
    let decoded := (first :: rest).map (fun x => storedMatrix (re x) (im x))
    let reference := Fusion.sequenceMatrix decoded
    exactColumn (re ∘ next) (im ∘ next) (column (re first) (im first) c) rest.length =
      column (matrixPlane reference false) (matrixPlane reference true) c := by
  have source := exact_column_prefix re im first rest rest.length (le_refl _) c
  dsimp only at source ⊢
  rw [select_column]
  simpa only [List.take_length, prepend_matrix, List.map_cons] using source

/-- In the mixed scheduler's entire state matrix, the exact comparison
    columns produced by f32 assembly describe the same target matrix as
    the independently selected source sequence. The active wrapper's
    local error budget can therefore be reused without changing its radius. -/
theorem f32_exact_pair_rows {M : Type*} (re im : M → Plane)
    (first : M) (rest : List M) {n : Nat} (target : Usize) (valid : target.val < n) :
    let next := fun i : Nat => rest[i]?.getD first
    let ideal := fun c : Fin 2 =>
      exactColumn (re ∘ next) (im ∘ next) (column (re first) (im first) c) rest.length
    let wanted := Fusion.sequenceMatrix ((first :: rest).map (fun x => storedMatrix (re x) (im x)))
    pairRows valid (matrix (columnPlane ideal false) (columnPlane ideal true)) =
      exactPairMatrix target wanted := by
  let next := fun i : Nat => rest[i]?.getD first
  let ideal := fun c : Fin 2 =>
    exactColumn (re ∘ next) (im ∘ next) (column (re first) (im first) c) rest.length
  let wanted := Fusion.sequenceMatrix ((first :: rest).map (fun x => storedMatrix (re x) (im x)))
  change pairRows valid (matrix (columnPlane ideal false) (columnPlane ideal true)) =
    exactPairMatrix target wanted
  have cols (c : Fin 2) (i : Lane) :
      |column (columnPlane ideal false) (columnPlane ideal true) c i -
        column (matrixPlane wanted false) (matrixPlane wanted true) c i| ≤ 0 := by
    rw [exact_column_plane, show ideal c =
      column (matrixPlane wanted false) (matrixPlane wanted true) c from
        f32_exact_columns_match_source re im first rest c, sub_self, abs_zero]
  have coeff : matrix (columnPlane ideal false) (columnPlane ideal true) =
      matrix (matrixPlane wanted false) (matrixPlane wanted true) := by
    funext o i
    let idx := o.val / 2 * 2 + i.val / 2
    have hidx : idx < 4 := by
      have := o.isLt
      have := i.isLt
      dsimp only [idx]
      omega
    obtain ⟨hRe, hIm⟩ := entries_of_columns _ _ _ _ 0 cols idx hidx
    have reEq := sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm hRe (abs_nonneg _)))
    have imEq := sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm hIm (abs_nonneg _)))
    unfold matrix
    change (if o.val % 2 = 0 then
      if i.val % 2 = 0 then columnPlane ideal false idx else -(columnPlane ideal true idx)
      else if i.val % 2 = 0 then columnPlane ideal true idx else columnPlane ideal false idx) = _
    rw [reEq, imEq]
  simp only [exactPairMatrix, valid, ↓reduceDIte, coeff]

/-- The very same stable target filter consumed by compose_target determines
    the exact column comparison in the original source-grouping model. -/
theorem f32_exact_chosen_target {M : Type*} (entries : List (Usize × M))
    (re im : M → Plane) (first : M) (rest : List M) {n : Nat}
    (target : Usize) (valid : target.val < n)
    (source : ((entries.filter fun x => x.1 == target).map Prod.snd) = first :: rest) :
    let next := fun i : Nat => rest[i]?.getD first
    let ideal := fun c : Fin 2 =>
      exactColumn (re ∘ next) (im ∘ next) (column (re first) (im first) c) rest.length
    let coefs := fun x : M => storedMatrix (re x) (im x)
    let reference := Fusion.sequenceMatrix
      ((Fusion.select target (entries.map (fun x => (x.1, coefs x.2)))).map Prod.snd)
    pairRows valid (matrix (columnPlane ideal false) (columnPlane ideal true)) =
      exactPairMatrix target reference := by
  let coefs := fun x : M => storedMatrix (re x) (im x)
  have same :
      ((Fusion.select target (entries.map (fun x => (x.1, coefs x.2)))).map Prod.snd) =
        (first :: rest).map coefs := by
    rw [← source]
    have liveEq : (fun x : Usize × M => @BEq.beq Usize instBEqOfDecidableEq x.1 target) =
        (fun x => x.1 == target) := by
      funext x
      apply Bool.eq_iff_iff.mpr
      simp only [beq_iff_eq]
    simp only [Fusion.select, List.filter_map, List.map_map, Function.comp_def, liveEq]
  dsimp only
  rw [show _ = (first :: rest).map (fun x => storedMatrix (re x) (im x)) from same]
  exact f32_exact_pair_rows re im first rest target valid

/-- The verified active f32 target fold supplies the packed matrix to its
    decoded pair-store callback. The exact comparison columns are computed
    from the original target subsequence, not assumed equal to the store.
    The bind mirrors the accepted source dataflow, not a translation of
    plan allocation or the enclosing lowered Rust dispatcher. -/
theorem f32_assembly_feeds_pair {G F B M T : Type} [Inhabited T]
    (copy : core.marker.Copy M)
    (gi : core.ops.function.Fn F G (Option (Usize × M)))
    (mi : core.ops.function.Fn B (M × M) M)
    (get : F) (multiply : B) (gate : G → Usize × M) (mul : M → M → M)
    (xs : Slice G) (target : Usize) (first : M) (rest : List M) (re im : M → Plane)
    (hget : ∀ g ∈ xs.val, gi.call get g = .ok (some (gate g)))
    (hmul : ∀ later earlier, mi.call multiply (later, earlier) = .ok (mul later earlier))
    (source : (((xs.val.map gate).filter fun x => x.1 == target).map Prod.snd) = first :: rest)
    (binade : ℤ) (lo : -126 ≤ binade) (hi : binade ≤ 127) (r : ℚ → Option ℚ)
    (prim : Nearest .f32 r (radius .f32 binade))
    (signed : ∀ x, r (-x) = (r x).map Neg.neg)
    (gain product : Nat → ℚ) :
    let count := rest.length
    let next := fun k : Nat => rest[k]?.getD first
    let running := prefixProduct mul first rest
    let f := checkedFormat .f32 binade lo hi r prim
    let E := GateRoundoff.total gain (fun _ => 8*f.quantum) 0 count
    (∀ k < count, 0 ≤ gain k) →
    (∀ k < count, ∀ o, ∑ j, |matrix (re (next k)) (im (next k)) o j| ≤ gain k) →
    (∀ k < count, 4*product k + 7*f.quantum ≤ f.radius) →
    (∀ k < count, ∀ (c : Fin 2) o j,
      |matrix (re (next k)) (im (next k)) o j * column (re (running k)) (im (running k)) c j| ≤ product k) →
    (∀ k < count, ∀ (c : Fin 2) (o : Lane),
      NativeFusionAssembly.entry r (re (next k)) (im (next k)) (re (running k)) (im (running k))
        (o.val / 2) c (o.val % 2 != 0) =
      some (column (re (mul (next k) (running k))) (im (mul (next k) (running k))) c o)) →
    ∀ {n q : Nat} (hq : q < n) (_sameTarget : target.val = q)
      (pairCopy : core.marker.Copy T) {C : Type}
      (pairInst : core.ops.function.Fn C (PairValues T) (PairValues T))
      (applyMatrix : M → C) (model : M → PairValues T → PairValues T)
      (decode : T → ℚ) (stride : Usize) (_hstride : stride.val = 2^q)
      (reState imState : Slice T) (_hre : reState.val.length = 2^n) (_him : imState.val.length = 2^n)
      (amplitudeBound K : ℚ),
    let matrixValue := running count
    let initial := decodeState decode (reState.val, imState.val) (n := n)
    let coefs := fun m : M => storedMatrix (re m) (im m)
    let original := (Fusion.select target ((xs.val.map gate).map
      fun x => (x.1, coefs x.2))).map Prod.snd
    0 ≤ amplitudeBound →
    (∀ a, pairInst.call (applyMatrix matrixValue) a = .ok (model matrixValue a)) →
    (∀ i, |initial i| ≤ amplitudeBound) →
    (∀ block off i j, |matrix (re matrixValue) (im matrixValue) i j *
      initial (readPairCell hq block off j)| ≤ K) →
    (∀ (block : Fin (2^(n-(q+1)))) (off : Fin (2^q)) (i : Lane),
      let low := PairIndex.encode (block.val, 0, off)
      let high := PairIndex.encode (block.val, 1, off)
      let inputs := Array.make 2#usize [amplitude (reState.val, imState.val) low,
        amplitude (reState.val, imState.val) high]
      ∀ y, applyPair r (re matrixValue) (im matrixValue) (pairColumn decode inputs) i = some y →
        pairColumn decode (model matrixValue inputs) i = y) →
    4*K + 6*f.quantum ≤ f.radius →
    (do
      let assembled ← simulator.fusion.assembly.order.compose_target copy gi mi xs target get multiply
      match assembled with
      | .Ok (some packed) =>
        simulator.cpu.kernels.pair.apply pairCopy pairInst reState imState stride (applyMatrix packed)
      | _ => Aeneas.Std.Result.fail .panic)
    ⦃ final => ∀ out, |decodeState decode (final.1.val, final.2.val) out -
      GateRoundoff.act (exactPairMatrix target (Fusion.sequenceMatrix original))
        initial out| ≤ 7*f.quantum + 4*E*amplitudeBound ⦄ := by
  dsimp only
  intro nonnegative rowMass fits inputs raw n q hq sameTarget pairCopy C pairInst applyMatrix model
    decode stride hstride reState imState hre him M K M₀ sameCallback state products decoded pairFits
  subst q
  have reference := f32_exact_chosen_target (xs.val.map gate) re im first rest target hq source
  dsimp only at reference
  rw [← reference]
  let packed := prefixProduct mul first rest rest.length
  have order := live_target_fold copy gi mi get multiply gate mul xs target first rest hget hmul source
  have errors := live_target_column_budget copy gi mi get multiply gate mul xs target first rest re im
    hget hmul source binade lo hi r prim signed gain product nonnegative rowMass fits inputs raw
  apply WP.spec_bind (WP.spec_and order errors)
  rintro _ ⟨rfl, p, packedEq, bounds⟩
  have hp : p = packed := by simpa [packed] using packedEq.symm
  subst p
  refine f32_packed_pair_on_state pairCopy pairInst (applyMatrix packed) (model packed) decode
    sameCallback hq stride hstride reState imState hre him r binade lo hi prim _ _ _ _ _ M K M₀
    (fun c j => ?_) state products decoded pairFits
  rw [exact_column_plane]
  exact bounds c j

namespace FixedGate
open NativeScalarCpu

def adjoint (m : Fusion.Matrix ComplexRat) : Fusion.Matrix ComplexRat :=
  let conj := fun z : ComplexRat => (⟨z.re, -z.im⟩ : ComplexRat)
  ((conj m.1.1, conj m.2.1), (conj m.1.2, conj m.2.2))

-- The positive and negative eigenspaces of P acquire phases 1 and i.
def root (off : ComplexRat) : Fusion.Matrix ComplexRat :=
  let a : ComplexRat := ⟨1/2, 1/2⟩
  let b : ComplexRat := ⟨1/2, -1/2⟩
  ((a, b * off), (b * ⟨off.re, -off.im⟩, a))

def reference (h : Rat) : Fixed → Fusion.Matrix ComplexRat
  | .X => ((0,1),(1,0))
  | .Y => ((0,⟨0,-1⟩),(⟨0,1⟩,0))
  | .Z => ((1,0),(0,⟨-1,0⟩))
  | .H => ((⟨h,0⟩,⟨h,0⟩),(⟨h,0⟩,⟨-h,0⟩))
  | .S => ((1,0),(0,⟨0,1⟩))
  | .Sdag => adjoint ((1,0),(0,⟨0,1⟩))
  | .T => ((1,0),(0,⟨h,h⟩))
  | .Tdag => adjoint ((1,0),(0,⟨h,h⟩))
  | .SqrtX => root 1
  | .SqrtXdag => adjoint (root 1)
  | .SqrtY => root ⟨0,-1⟩
  | .SqrtYdag => adjoint (root ⟨0,-1⟩)

def plane (xs : List Rat) : Plane := fun i => xs[i]?.getD 0

theorem coefficients (g : Fixed) (h : Rat) :
    storedMatrix (plane (fixed h g).1) (plane (fixed h g).2) = reference h g := by
  cases g <;> simp [storedMatrix, plane, fixed, reference, adjoint, root,
    show (0 : ComplexRat) = ⟨0,0⟩ from rfl, show (1 : ComplexRat) = ⟨1,0⟩ from rfl] <;> decide +kernel

theorem action {n : Nat} (width : n < 2^UScalarTy.Usize.numBits)
    (target : Usize) (valid : target.val < n) (g : Fixed) (h : Rat) (state : State n) :
    referenceView width (GateRoundoff.act (pairRows valid
      (matrix (plane (fixed h g).1) (plane (fixed h g).2))) state) =
      Fusion.applyAt target (reference h g) (referenceView width state) := by
  rw [← active_stored_reference, coefficients, referenceView_pair_action width target valid]

#print axioms action
end FixedGate

#print axioms f32_assembly_feeds_pair
#print axioms referenceView_pair_action
#print axioms active_stored_reference
#print axioms exact_source_grouped_local_budgets
#print axioms f32_exact_columns_match_source
#print axioms f32_exact_chosen_target
end CpuMixedSource
