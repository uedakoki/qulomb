import GpuDensityLayout
import NativeUnitary

namespace UnitaryProof

open NativeUnitary
open GpuDensityLayout
open Lean.Grind

private theorem picked (x q : Nat) : (x >>> q) &&& 1 = (x.testBit q).toNat := by
  rw [Nat.shiftRight_eq_div_pow,Nat.and_one_is_mod,Nat.testBit_eq_decide_div_mod_eq]
  rcases Nat.mod_two_eq_zero_or_one (x / 2^q) with h | h <;> simp [h]

private theorem masked (x q : Nat) :
    (x &&& (1 <<< q)) = if x.testBit q then 2^q else 0 := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i=q <;> cases hq : x.testBit q <;>
    simp [Nat.shiftLeft_eq, Nat.testBit_and, hq, hi, Ne.symm]

private theorem fold_eq {A S : Type} (l : List A) (a : S) (f g : S → A → S)
    (one : ∀ s e, e ∈ l → f s e = g s e) :
    l.foldl f a = l.foldl g a := by
  induction l generalizing a with
  | nil => rfl
  | cons b t ih =>
    simp only [List.foldl_cons]
    rw [one _ b (by simp)]
    apply ih
    intro s e he
    exact one s e (List.mem_cons_of_mem _ he)

private theorem zipped_masks (qs : List Nat) (i : Nat) :
    ((qs.map (fun q => 1 <<< q)).zipIdx i) =
      (qs.zipIdx i).map (fun (q,j) => (1 <<< q,j)) := by
  induction qs generalizing i with
  | nil => rfl
  | cons q rest ih => simp [List.zipIdx_cons, ih]

theorem packed (out : Nat) (qs : List Nat) :
    pack out (qs.map (1 <<< ·)) = NativeDensityCell.extractBits out qs := by
  unfold pack NativeDensityCell.extractBits
  rw [zipped_masks, List.foldl_map]
  apply fold_eq
  intro acc e _
  obtain ⟨q,j⟩ := e
  simp only
  rw [masked, picked]
  cases out.testBit q <;> simp

theorem column_replacement (out col : Nat) (qs : List Nat) :
    replace out col (qs.map (1 <<< ·)) = NativeDensityCell.replaceBits out col qs := by
  unfold replace NativeDensityCell.replaceBits
  rw [packed, zipped_masks, List.foldl_map]
  apply fold_eq
  intro acc e he
  obtain ⟨q,j⟩ := e
  obtain ⟨_,h,qAt⟩ := List.mem_zipIdx he
  simp only [Nat.zero_add,Nat.sub_zero] at h qAt
  have agrees : (NativeDensityCell.extractBits out qs).testBit j = out.testBit q := by
    rw [source_pack_selected _ _ ⟨j,h⟩]
    exact congrArg out.testBit qAt.symm
  simp only [picked, agrees]

theorem row_column_offsets (n out col : Nat) (qs : List Nat)
    (valid : ∀ q ∈ qs, q < n) (active : out < 2^n) (colValid : col < 2^qs.length) :
    let dim := 2^qs.length
    let (entry, src) := locations out dim col (qs.map (1 <<< ·))
    entry < dim*dim ∧ src < 2^n := by
  dsimp
  rw [locations, packed, column_replacement]
  have lr := source_pack_in_range out qs
  have below : (NativeDensityCell.extractBits out qs + 1) * 2^qs.length ≤
      2^qs.length * 2^qs.length := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul, Nat.one_mul] at below
  exact ⟨by omega, source_replace_in_register _ _ _ _ valid active⟩

-- Both the row-major coefficient expression and state index fit when
-- selection includes BOTH counts. Each earlier non-negative intermediate
-- (row*dim and the input mask operands) stays within the same width.
theorem width_keeps_offsets (w n out col : Nat) (qs : List Nat)
    (targets : ∀ q ∈ qs, q < n) (active : out < 2^n) (column : col < 2^qs.length)
    (capacity : max (2^n) (2^qs.length * 2^qs.length) < 2^w) :
    let dim : Nat := 2^qs.length
    let row := pack out (qs.map (1 <<< ·))
    let (entry, src) := locations out dim col (qs.map (1 <<< ·))
    row*dim % 2^w = row*dim ∧ entry % 2^w = entry ∧ src % 2^w = src := by
  obtain ⟨entry, src⟩ := row_column_offsets n out col qs targets active column
  have coeffBound := Nat.lt_of_le_of_lt (Nat.le_max_right (2^n) _) capacity
  have stateBound := Nat.lt_of_le_of_lt (Nat.le_max_left _ (2^qs.length * 2^qs.length)) capacity
  dsimp [locations]
  exact ⟨Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.le_add_right ..)
      (Nat.lt_trans entry coeffBound)), Nat.mod_eq_of_lt (Nat.lt_trans entry coeffBound),
    Nat.mod_eq_of_lt (Nat.lt_trans src stateBound)⟩

theorem no_duplicate_columns (qs : List Nat) (out c c' : Nat)
    (ordered : qs.Nodup) (left : c < 2^qs.length) (right : c' < 2^qs.length)
    (eq : replace out c (qs.map (1 <<< ·)) = replace out c' (qs.map (1 <<< ·))) :
    c = c' := by
  rw [column_replacement, column_replacement] at eq
  have h := congrArg (fun global => NativeDensityCell.extractBits global qs) eq
  simpa only [source_pack_after_replace _ _ _ ordered left,
    source_pack_after_replace _ _ _ ordered right] using h

theorem gpu_preserves_spectators (qs : List Nat) (out col q : Nat) (untouched : q ∉ qs) :
    (replace out col (qs.map (1 <<< ·))).testBit q = out.testBit q := by
  rw [column_replacement, source_replace_other _ _ _ _ untouched]

-- Abstract matrix rows/columns and complex values independently of their
-- storage. This algebraic projection deliberately excludes rounding.
private theorem projection {A R : Type} (project : R → Rat × Rat)
    (step : R → A → R) (model : Rat × Rat → A → Rat × Rat)
    (term : ∀ acc x, model (project acc) x = project (step acc x))
    (l : List A) (init : R) :
    l.foldl model (project init) = project (l.foldl step init) := by
  induction l generalizing init with
  | nil => rfl
  | cons h t ih => simp [term,ih]

private theorem lowering_exact {R : Type} [Lean.Grind.CommSemiring R] (re im : R → Rat)
    (addRe : ∀ x y, re (x+y) = re x+re y) (addIm : ∀ x y, im (x+y) = im x+im y)
    (mulRe : ∀ x y, re (x*y) = re x*re y-im x*im y)
    (mulIm : ∀ x y, im (x*y) = re x*im y+im x*re y)
    (acc m v : R) :
    update (·+·) (·-·) (·*·) (re acc,im acc) (re m,im m) (re v,im v) =
      (re (acc+m*v),im (acc+m*v)) := by
  simp [update,addRe,addIm,mulRe,mulIm]

theorem gpu_exact_action {R : Type} [Lean.Grind.CommSemiring R] (re im : R → Rat)
    (zeroRe : re 0 = 0) (zeroIm : im 0 = 0)
    (addRe : ∀ x y, re (x+y) = re x+re y) (addIm : ∀ x y, im (x+y) = im x+im y)
    (mulRe : ∀ x y, re (x*y) = re x*re y-im x*im y)
    (mulIm : ∀ x y, im (x*y) = re x*im y+im x*re y)
    (matrix : Nat → Nat → R) (input : Nat → R)
    (n out : Nat) (qs : List Nat) (active : out < 2^n) :
    let dim := 2^qs.length
    let coeff := fun flat => matrix (flat / dim) (flat % dim)
    let full := fun col => NativeDensityCell.replaceBits out col qs
    let row := NativeDensityCell.extractBits out qs
    let target := (List.range dim).foldl (fun a col => a + matrix row col * input (full col)) 0
    execute (2^n) dim out (qs.map (1 <<< ·)) 0 (·+·) (·-·) (·*·)
      (fun f => (re (coeff f), im (coeff f))) (fun i => (re (input i), im (input i))) =
      some (out,(re target,im target)) := by
  simp only [execute, active, ↓reduceIte, Option.some.injEq, Prod.mk.injEq, true_and]
  let d := 2^qs.length
  let row := NativeDensityCell.extractBits out qs
  let P := fun x : R => (re x,im x)
  have z : P 0 = (0,0) := by simp [P, zeroRe, zeroIm]
  rw [← z]
  have eq : ∀ (acc : Rat × Rat) col, col ∈ List.range d →
      (let (e, src) := locations out d col (qs.map (1 <<< ·))
       update (·+·) (·-·) (·*·) acc (P (matrix (e/d) (e%d))) (P (input src))) =
      update (·+·) (·-·) (·*·) acc (P (matrix row col))
        (P (input (NativeDensityCell.replaceBits out col qs))) := by
    intro acc col inside
    have lt : col < d := List.mem_range.mp inside
    have positive : 0 < d := Nat.two_pow_pos _
    simp only [locations, packed, column_replacement]
    have hDiv : (row*d+col)/d = row := by
      rw [Nat.mul_comm row d, Nat.add_comm (d*row) col, Nat.add_mul_div_left _ _ positive,
          Nat.div_eq_of_lt lt, Nat.zero_add]
    have hMod : (row*d+col)%d = col := by
      rw [Nat.mul_comm row d, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt lt]
    rw [hDiv, hMod]
  simp only [← show d = 2^qs.length from rfl]
  have f := fold_eq (List.range d) (P 0) _ _ eq
  change _ = P _
  rw [f]
  apply projection
  intro a c
  exact lowering_exact re im addRe addIm mulRe mulIm a _ _

-- No allocation is performed: the backend must distinguish state length,
-- matrix length and index range instead of relying on a small state alone.
theorem arity_16_storage_widens :
    let dim := (2^16 : Nat)
    dim < 2^32 ∧ dim*dim = 2^32 := by decide

theorem arity_17_element_wraps :
    let d := (2^17 : Nat)
    let addr := (d-1)*d + (d-1)
    addr < d*d ∧ addr ≥ 2^32 ∧ addr % 2^32 ≠ addr := by decide

-- The former scalar CPU loop visits one all-zeros target block at a time, copies all incoming
-- columns into immutable temporaries, and only then starts writing rows.
def cpuInsert (base column : Nat) (qs : List Nat) : Nat :=
  (qs.zipIdx 0).foldl (fun acc (q,j) =>
    if ((column >>> j) &&& 1)=1 then acc ||| (1 <<< q) else acc) base

private theorem zero_or_xor (x q : Nat) (zero : x.testBit q = false) :
    x ||| (1 <<< q) = x ^^^ (1 <<< q) := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases h : i=q <;> simp [Nat.testBit_or,Nat.testBit_xor,Nat.shiftLeft_eq,
    Ne.symm,h,zero]

private theorem inserts_eq_replaces (base localIndex start : Nat) (qs : List Nat)
    (distinct : qs.Nodup) (baseZero : ∀ q ∈ qs, base.testBit q = false)
    (accumulator : Nat) (frontier : ∀ q ∈ qs, accumulator.testBit q = false) :
    (qs.zipIdx start).foldl
      (fun acc (q,j) => if ((localIndex >>> j) &&& 1) = 1
        then acc ||| (1 <<< q) else acc) accumulator =
    (qs.zipIdx start).foldl
      (fun acc (q,j) => if ((base >>> q) &&& 1) ≠ ((localIndex >>> j) &&& 1)
        then acc ^^^ (1 <<< q) else acc) accumulator := by
  induction qs generalizing start accumulator with
  | nil => rfl
  | cons q tail ih =>
    rw [List.nodup_cons] at distinct
    have h := baseZero q (by simp)
    have f := frontier q (by simp)
    have tailBase : ∀ a ∈ tail, base.testBit a = false := by
      intro a ha
      exact baseZero a (List.mem_cons_of_mem _ ha)
    simp only [picked] at ih
    simp only [List.zipIdx_cons,List.foldl_cons,picked,h,Bool.toNat_false]
    cases p : localIndex.testBit start with
    | false =>
      simp only [Bool.toNat_false, Nat.zero_ne_one, ne_eq, not_true_eq_false, ↓reduceIte]
      exact ih (start+1) distinct.2 tailBase _ (fun a ha => frontier a (List.mem_cons_of_mem _ ha))
    | true =>
      simp only [Bool.toNat_true, Nat.zero_ne_one, ne_eq, not_false_eq_true, ↓reduceIte]
      rw [← zero_or_xor accumulator q f]
      have frontier' : ∀ a ∈ tail, (accumulator ||| 1 <<< q).testBit a = false := by
        intro a ha
        have neq : q ≠ a := fun e => distinct.1 (e.symm ▸ ha)
        rw [Nat.testBit_or,Nat.shiftLeft_eq,Nat.one_mul]
        simp [neq, frontier a (List.mem_cons_of_mem _ ha)]
      exact ih (start+1) distinct.2 tailBase _ frontier'

theorem cpu_insert_matches_spec (qs : List Nat) (ordered : qs.Nodup)
    (base col : Nat) (zero : ∀ q ∈ qs, base.testBit q = false) :
    cpuInsert base col qs = NativeDensityCell.replaceBits base col qs := by
  exact inserts_eq_replaces base col 0 qs ordered zero base zero

theorem same_cpu_gpu_columns (qs : List Nat) (ordered : qs.Nodup)
    (out col : Nat) :
    cpuInsert (NativeDensityCell.replaceBits out 0 qs) col qs =
    replace out col (qs.map (1 <<< ·)) := by
  have zero : ∀ q ∈ qs, (NativeDensityCell.replaceBits out 0 qs).testBit q = false := by
    intro q h
    obtain ⟨j,hj,qAt⟩ := List.getElem_of_mem h
    rw [← qAt]
    simpa using source_replace_selected out 0 qs ordered ⟨j,hj⟩
  rw [cpu_insert_matches_spec qs ordered _ _ zero, column_replacement]
  apply Nat.eq_of_testBit_eq
  intro q
  by_cases h : q ∈ qs
  · obtain ⟨j,hj,qAt⟩ := List.getElem_of_mem h
    rw [← qAt]
    rw [source_replace_selected _ _ _ ordered ⟨j,hj⟩,
        source_replace_selected _ _ _ ordered ⟨j,hj⟩]
  · simp only [source_replace_other _ _ _ _ h]

-- Model of the immutable temporary input block in the former scalar CPU
-- loop. Every accessed column is in List.range dim, corresponding to the
-- push order, and every write happens after that block has been copied.
def cpuRow {F : Type} (base row dim : Nat) (qs : List Nat) (zero : F)
    (add sub mul : F → F → F) (matrix initial : Nat → F × F) : F × F :=
  let snapshot := fun col => initial (cpuInsert base col qs)
  (List.range dim).foldl (fun acc col =>
    update add sub mul acc (matrix (row*dim+col)) (snapshot col)) (zero,zero)

theorem generic_cpu_gpu_match_model {F : Type} (n out : Nat) (qs : List Nat)
    (distinct : qs.Nodup) (active : out < 2^n) (zero : F) (add sub mul : F → F → F)
    (matrix initial : Nat → F × F) :
    let d := 2^qs.length
    execute (2^n) d out (qs.map (1 <<< ·)) zero add sub mul matrix initial =
    some (out,cpuRow (NativeDensityCell.replaceBits out 0 qs)
      (NativeDensityCell.extractBits out qs) d qs zero add sub mul matrix initial) := by
  simp only [execute,active,↓reduceIte,Option.some.injEq,Prod.mk.injEq,true_and]
  unfold cpuRow
  apply fold_eq
  intro acc col _
  simp only [locations, packed, same_cpu_gpu_columns qs distinct]

end UnitaryProof
