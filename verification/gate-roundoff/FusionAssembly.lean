import CpuDenseRoundoff
import NativeFusionAssembly

namespace FusionAssembly

open CpuDenseRoundoff (Nearest checkedFormat)
open scoped BigOperators

abbrev Plane := ℕ → ℚ
abbrev Lane := Fin 4
abbrev Column := Lane → ℚ

-- A column is low.re, low.im, high.re, high.im. Rows use the same order.
def column (re im : Plane) (col : ℕ) (k : Lane) : ℚ :=
  let i := (k.val / 2) * 2 + col
  if k.val % 2 = 0 then re i else im i

def matrix (re im : Plane) (o k : Lane) : ℚ :=
  let i := (o.val / 2) * 2 + k.val / 2
  if o.val % 2 = 0 then
    if k.val % 2 = 0 then re i else -im i
  else
    if k.val % 2 = 0 then im i else re i

def row (r : ℚ → Option ℚ) (lhsRe lhsIm : Plane) (previous : Column) (o : Lane) : Option ℚ :=
  GateRoundoff.assembly r
    (matrix lhsRe lhsIm o 0) (previous 0)
    (matrix lhsRe lhsIm o 1) (previous 1)
    (matrix lhsRe lhsIm o 2) (previous 2)
    (matrix lhsRe lhsIm o 3) (previous 3)

private theorem four_terms (m : Lane → ℚ) :
    (∑ j, m j) = m 0 + m 1 + m 2 + m 3 := by
  have all : (Finset.univ : Finset Lane) = {0, 1, 2, 3} := by decide
  rw [all]
  norm_num [Finset.sum_insert]
  ring

theorem output_is_row_major (o : Lane) (c : Fin 2) :
    NativeFusionAssembly.outputIndex (o.val / 2) c = o.val / 2 * 2 + c.val ∧
      NativeFusionAssembly.outputIndex (o.val / 2) c < 4 := by
  have small := o.isLt
  have cc := c.isLt
  simp only [NativeFusionAssembly.outputIndex, true_and]
  omega

theorem active_cell (r : ℚ → Option ℚ) (signed : ∀ x, r (-x) = (r x).map Neg.neg)
    (a b re im : Plane) (o : Lane) (c : Fin 2) :
    NativeFusionAssembly.entry r a b re im (o.val / 2) c (o.val % 2 != 0) =
      row r a b (column re im c) o := by
  by_cases ri : o.val % 2 = 0
  · simp only [NativeFusionAssembly.entry, NativeFusionAssembly.entryStep,
      NativeFusionAssembly.lhsIndex, NativeFusionAssembly.rhsIndex, ri, bne_self_eq_false,
      Bool.not_false, ↓reduceIte, row, column, matrix, GateRoundoff.assembly]
    simp only [show (0 : Lane).val / 2 = 0 by decide, show (1 : Lane).val / 2 = 0 by decide,
      show (2 : Lane).val / 2 = 1 by decide, show (3 : Lane).val / 2 = 1 by decide,
      show (0 : Lane).val % 2 = 0 by decide, show (1 : Lane).val % 2 = 1 by decide,
      show (2 : Lane).val % 2 = 0 by decide, show (3 : Lane).val % 2 = 1 by decide]
    simp only [↓reduceIte, one_ne_zero, Nat.zero_mul, Nat.zero_add, Nat.one_mul, neg_mul, signed,
      sub_eq_add_neg]
    simp [Option.bind_assoc, Option.bind_map]
  · simp [NativeFusionAssembly.entry, NativeFusionAssembly.entryStep,
      NativeFusionAssembly.lhsIndex, NativeFusionAssembly.rhsIndex, ri,
      row, column, matrix, GateRoundoff.assembly, Option.bind_assoc]
    generalize r (a (↑o / 2 * 2) * im ↑c) = p
    generalize r (b (↑o / 2 * 2) * re ↑c) = q
    generalize r (a (↑o / 2 * 2 + 1) * im (2 + ↑c)) = v
    generalize r (b (↑o / 2 * 2 + 1) * re (2 + ↑c)) = w
    cases p <;> cases q <;> cases v <;> cases w <;> simp [add_comm]

-- The output equals a dot product of four real terms of the *stored* complex input.
theorem certified_cell (f : GateRoundoff.Format) (a b : Plane) (before : Column) (o : Lane)
    (K : ℚ) (each : ∀ k, |matrix a b o k * before k| ≤ K)
    (fits : 4*K + 7*f.quantum ≤ f.radius) :
    ∃ y, row f.round a b before o = some y ∧
      GateRoundoff.Value f (GateRoundoff.act (matrix a b) before o) y (4*K) 8 := by
  rw [GateRoundoff.act, four_terms]
  exact GateRoundoff.assembly_bound f (each 0) (each 1) (each 2) (each 3) fits

-- The first gate of a target is copied by compose_target; entries after that
-- are obtained by projecting the multiplication called for later * previous.
def exactColumn (a b : ℕ → Plane) (initial : Column) : ℕ → Column
  | 0 => initial
  | k+1 => GateRoundoff.act (matrix (a k) (b k)) (exactColumn a b initial k)

theorem f32_assembly_run
    (r : ℚ → Option ℚ) (binade : ℤ) (lo : -126 ≤ binade) (hi : binade ≤ 127)
    (primitive : Nearest .f32 r (CpuDenseRoundoff.radius .f32 binade))
    (signed : ∀ x, r (-x) = (r x).map Neg.neg)
    (nextRe nextIm storedRe storedIm : ℕ → Plane)
    (n : ℕ) (gain product : ℕ → ℚ) (nonnegative : ∀ k < n, 0 ≤ gain k)
    (mass : ∀ k < n, ∀ o, ∑ j, |matrix (nextRe k) (nextIm k) o j| ≤ gain k)
    (fits : let f := checkedFormat .f32 binade lo hi r primitive
      ∀ k < n, 4*product k + 7*f.quantum ≤ f.radius)
    (inputs : ∀ k < n, ∀ (c : Fin 2) o j,
      |matrix (nextRe k) (nextIm k) o j * column (storedRe k) (storedIm k) c j| ≤ product k)
    (produced : ∀ k < n, ∀ (c : Fin 2) (o : Lane),
      NativeFusionAssembly.entry r (nextRe k) (nextIm k) (storedRe k) (storedIm k)
        (o.val / 2) c (o.val % 2 != 0) = some (column (storedRe (k+1)) (storedIm (k+1)) c o)) :
    let f := checkedFormat .f32 binade lo hi r primitive
    ∀ k ≤ n, ∀ (c : Fin 2) o, |column (storedRe k) (storedIm k) c o -
      exactColumn nextRe nextIm (column (storedRe 0) (storedIm 0) c) k o| ≤
        GateRoundoff.total gain (fun _ => 8*f.quantum) 0 k := by
  let f := checkedFormat .f32 binade lo hi r primitive
  have localBound k (within : k < n) (c : Fin 2) (o : Lane) :
      |column (storedRe (k+1)) (storedIm (k+1)) c o -
          GateRoundoff.act (matrix (nextRe k) (nextIm k))
            (column (storedRe k) (storedIm k) c) o| ≤ 8*f.quantum := by
    obtain ⟨y, hy, value⟩ := certified_cell f (nextRe k) (nextIm k)
      (column (storedRe k) (storedIm k) c) o (product k) (inputs k within c o) (fits k within)
    have same := produced k within c o
    rw [active_cell r signed] at same
    rw [show f.round = r from rfl] at hy
    rw [hy] at same
    rw [← Option.some.inj same]
    exact value.error
  let budget := GateRoundoff.total gain (fun _ => 8*f.quantum) 0
  have budget₀ : ∀ k ≤ n, 0 ≤ budget k := by
    intro k
    induction k with
    | zero => simp [budget, GateRoundoff.total]
    | succ k ih =>
      intro bound
      exact add_nonneg (mul_nonneg (nonnegative k (by omega)) (ih (by omega)))
        (mul_nonneg (by norm_num) f.error_nonnegative)
  dsimp only
  intro k
  induction k with
  | zero => simp [exactColumn, GateRoundoff.total]
  | succ k ih =>
    intro bound c o
    let reference := exactColumn nextRe nextIm (column (storedRe 0) (storedIm 0) c) k
    let decoded := column (storedRe k) (storedIm k) c
    let m := matrix (nextRe k) (nextIm k)
    let next := column (storedRe (k+1)) (storedIm (k+1)) c o
    have previous := GateRoundoff.row_gain m reference decoded
      (budget₀ k (by omega)) (mass k (by omega)) (ih (by omega) c) o
    change |next - GateRoundoff.act m reference o| ≤ gain k * budget k + 8*f.quantum
    calc
      _ = |(next - GateRoundoff.act m decoded o) +
        (GateRoundoff.act m decoded o - GateRoundoff.act m reference o)| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans
        (by simpa [add_comm] using add_le_add (localBound k (by omega) c o) previous)

-- Convert the bound on both independently assembled columns to a bound
-- on stored entries, without assuming that the stored matrix is unitary.
theorem entries_of_columns (packedRe packedIm exactRe exactIm : Plane) (E : ℚ)
    (each : ∀ (c : Fin 2) o,
      |column packedRe packedIm c o - column exactRe exactIm c o| ≤ E) :
    ∀ i < 4, |packedRe i - exactRe i| ≤ E ∧ |packedIm i - exactIm i| ≤ E := by
  intro i bound
  let c : Fin 2 := ⟨i % 2, by omega⟩
  let r : Lane := ⟨i / 2 * 2, by omega⟩
  let m : Lane := ⟨i / 2 * 2 + 1, by omega⟩
  have even : r.val % 2 = 0 := by simp [r]
  have odd : m.val % 2 ≠ 0 := by simp [m]
  have atR : r.val / 2 * 2 + c.val = i := by
    change i / 2 * 2 / 2 * 2 + i % 2 = i
    omega
  have atI : m.val / 2 * 2 + c.val = i := by
    change (i / 2 * 2 + 1) / 2 * 2 + i % 2 = i
    omega
  exact ⟨by simpa [column, even, atR] using each c r,
    by simpa [column, odd, atI] using each c m⟩

theorem pair_budget (packedRe packedIm exactRe exactIm : Plane) (input : Column)
    (stored : ℚ) (o : Lane) (E M localError : ℚ) (M₀ : 0 ≤ M)
    (entries : ∀ i < 4, |packedRe i - exactRe i| ≤ E ∧ |packedIm i - exactIm i| ≤ E)
    (bounded : ∀ j, |input j| ≤ M)
    (applied : |stored - GateRoundoff.act (matrix packedRe packedIm) input o| ≤ localError) :
    |stored - GateRoundoff.act (matrix exactRe exactIm) input o| ≤ localError + 4*E*M := by
  have delta : ∀ o, ∑ j, |matrix packedRe packedIm o j - matrix exactRe exactIm o j| ≤ 4*E := by
    intro u
    have pointwise (j : Lane) :
        |matrix packedRe packedIm u j - matrix exactRe exactIm u j| ≤ E := by
      have u₀ := u.isLt
      have j₀ := j.isLt
      have err := entries (u.val / 2 * 2 + j.val / 2) (by omega)
      by_cases ou : u.val % 2 = 0 <;> by_cases ij : j.val % 2 = 0
      · simpa [matrix, ou, ij] using err.1
      · simp only [matrix, ou, ij, ↓reduceIte]
        rw [← abs_neg (_ - _)]
        convert err.2 using 1; ring_nf
      · simpa [matrix, ou, ij] using err.2
      · simpa [matrix, ou, ij] using err.1
    calc
      _ ≤ ∑ _j : Lane, E := Finset.sum_le_sum fun j _ => pointwise j
      _ = 4*E := by rw [four_terms]; ring
  have shifted := GateRoundoff.row_coefficient_gain
    (matrix exactRe exactIm) (matrix packedRe packedIm) input M₀ delta bounded o
  calc
    _ = |(stored - GateRoundoff.act (matrix packedRe packedIm) input o) +
      (GateRoundoff.act (matrix packedRe packedIm) input o -
        GateRoundoff.act (matrix exactRe exactIm) input o)| := by ring_nf
    _ ≤ _ := (abs_add_le _ _).trans (add_le_add applied shifted)

-- apply_single_qubit_f32 does not use the assembly accumulator.
-- In an imaginary row it visits the im source before the re source.
def applyPair (r : ℚ → Option ℚ) (re im : Plane) (x : Column) (o : Lane) : Option ℚ :=
  let term := matrix re im o
  let ordered := fun (a b c d : Lane) =>
    GateRoundoff.row r (term a) (x a) (term b) (x b) (term c) (x c) (term d) (x d)
  if o.val % 2 = 0 then ordered 0 1 2 3 else ordered 1 0 3 2

theorem apply_pair_roundoff (f : GateRoundoff.Format)
    (re im : Plane) (x : Column) (o : Lane) (K : ℚ)
    (each : ∀ j, |matrix re im o j * x j| ≤ K)
    (fits : 4*K + 6*f.quantum ≤ f.radius) :
    ∃ y, applyPair f.round re im x o = some y ∧
      |y - GateRoundoff.act (matrix re im) x o| ≤ 7*f.quantum := by
  rw [GateRoundoff.act, four_terms]
  by_cases h : o.val % 2 = 0
  · obtain ⟨y, hy, value⟩ := GateRoundoff.row_bound f (each 0) (each 1) (each 2) (each 3) fits
    exact ⟨y, by simpa [applyPair, h] using hy, value.error⟩
  · obtain ⟨y, hy, value⟩ := GateRoundoff.row_bound f (each 1) (each 0) (each 3) (each 2) fits
    refine ⟨y, by simpa [applyPair, h] using hy, ?_⟩
    convert value.error using 1; ring_nf

-- Compose assembly and state arithmetic. For a real run, f32_assembly_run
-- supplies the column error against the exact product of the stored inputs.
-- The certified error uses the magnitude of the *actual* pair at this boundary.
theorem fused_pair_from_columns
    (r : ℚ → Option ℚ) (binade : ℤ) (lo : -126 ≤ binade) (hi : binade ≤ 127)
    (primitive : Nearest .f32 r (CpuDenseRoundoff.radius .f32 binade))
    (packedRe packedIm exactRe exactIm : Plane) (input : Column)
    (o : Lane) (E M K : ℚ) (M₀ : 0 ≤ M)
    (columns : ∀ (c : Fin 2) j,
      |column packedRe packedIm c j - column exactRe exactIm c j| ≤ E)
    (bounded : ∀ j, |input j| ≤ M)
    (products : ∀ j, |matrix packedRe packedIm o j * input j| ≤ K)
    (fits : let f := checkedFormat .f32 binade lo hi r primitive
      4*K + 6*f.quantum ≤ f.radius) :
    let f := checkedFormat .f32 binade lo hi r primitive
    ∃ y, applyPair r packedRe packedIm input o = some y ∧
      |y - GateRoundoff.act (matrix exactRe exactIm) input o| ≤ 7*f.quantum + 4*E*M := by
  let f := checkedFormat .f32 binade lo hi r primitive
  obtain ⟨y, hy, arithmetic⟩ := apply_pair_roundoff f packedRe packedIm input o K products fits
  exact ⟨y, hy, pair_budget packedRe packedIm exactRe exactIm input y o E M (7*f.quantum) M₀
    (entries_of_columns packedRe packedIm exactRe exactIm E columns) bounded arithmetic⟩

#print axioms output_is_row_major
#print axioms active_cell
#print axioms f32_assembly_run
#print axioms entries_of_columns
#print axioms pair_budget
#print axioms apply_pair_roundoff
#print axioms fused_pair_from_columns

end FusionAssembly
