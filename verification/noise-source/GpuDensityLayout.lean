import NativeDensityCell
namespace GpuDensityLayout
open NativeDensityCell

private def picked (v p : Nat) : Nat := (v >>> p) &&& 1
private theorem picked_value (v p : Nat) : picked v p = (v.testBit p).toNat := by
  rw [picked,Nat.shiftRight_eq_div_pow,Nat.and_one_is_mod,Nat.testBit_eq_decide_div_mod_eq]
  rcases Nat.mod_two_eq_zero_or_one (v / 2^p) with h | h <;> simp [h]

private def patch (output localIndex acc : Nat) (s : Nat × Nat) : Nat :=
  if picked output s.1 ≠ picked localIndex s.2 then acc ^^^ (1 <<< s.1) else acc

private theorem patch_other (output localIndex acc qubit position k : Nat) (unused : k ≠ qubit) :
    (patch output localIndex acc (qubit,position)).testBit k = acc.testBit k := by
  unfold patch
  split
  · simp [Nat.testBit_xor,Nat.shiftLeft_eq,Ne.symm unused]
  · rfl

private theorem patch_selected (output localIndex acc qubit position : Nat)
    (before : acc.testBit qubit = output.testBit qubit) :
    (patch output localIndex acc (qubit,position)).testBit qubit = localIndex.testBit position := by
  unfold patch
  simp only [picked_value,Nat.shiftLeft_eq,Nat.one_mul]
  cases h1 : output.testBit qubit <;> cases h2 : localIndex.testBit position <;>
    simp [h1,Nat.testBit_xor,before]

private theorem patch_fold_other (output localIndex acc k start : Nat) (targets : List Nat)
    (unused : k ∉ targets) :
    ((targets.zipIdx start).foldl (patch output localIndex) acc).testBit k = acc.testBit k := by
  induction targets generalizing acc start with
  | nil => rfl
  | cons q rest ih =>
    have absent : k ≠ q ∧ k ∉ rest := by simpa [List.mem_cons] using unused
    simp only [List.zipIdx_cons,List.foldl_cons]
    rw [ih _ _ absent.2,patch_other _ _ _ _ _ _ absent.1]

theorem source_replace_other (output localIndex k : Nat) (targets : List Nat)
    (unused : k ∉ targets) :
    (replaceBits output localIndex targets).testBit k = output.testBit k :=
  patch_fold_other output localIndex output k 0 targets unused

private theorem patch_fold_selected (output localIndex acc start : Nat) (targets : List Nat)
    (distinct : targets.Nodup) (j : Fin targets.length)
    (before : acc.testBit targets[j.val] = output.testBit targets[j.val]) :
    ((targets.zipIdx start).foldl (patch output localIndex) acc).testBit targets[j.val] =
      localIndex.testBit (start+j.val) := by
  induction targets generalizing acc start with
  | nil => exact Fin.elim0 j
  | cons q rest ih =>
    rw [List.nodup_cons] at distinct
    rcases j with ⟨j,hj⟩
    cases j with
    | zero =>
      simp only [List.getElem_cons_zero,List.zipIdx_cons,List.foldl_cons,Nat.add_zero] at before ⊢
      rw [patch_fold_other _ _ _ _ _ _ distinct.1, patch_selected _ _ _ _ _ before]
    | succ j =>
      simp only [List.getElem_cons_succ,List.zipIdx_cons,List.foldl_cons] at before ⊢
      have h : j < rest.length := by simp only [List.length_cons] at hj; omega
      have different : rest[j]'h ≠ q := fun eq =>
        distinct.1 (eq ▸ List.getElem_mem h)
      rw [show start+(j+1) = (start+1)+j by omega]
      exact ih _ _ distinct.2 ⟨j,h⟩
        ((patch_other output localIndex acc q start _ different).trans before)

theorem source_replace_selected (output localIndex : Nat) (targets : List Nat)
    (distinct : targets.Nodup) (j : Fin targets.length) :
    (replaceBits output localIndex targets).testBit targets[j.val] = localIndex.testBit j.val := by
  have h := patch_fold_selected output localIndex output 0 targets distinct j rfl
  rw [Nat.zero_add] at h
  exact h

private theorem bound_from_bits (x n : Nat) (high : ∀ k, n ≤ k → x.testBit k = false) :
    x < 2^n := by
  by_cases h : x < 2^n
  · exact h
  · obtain ⟨k,hk,ht⟩ := Nat.exists_ge_and_testBit_of_ge_two_pow (x:=x) (n:=n) (by omega)
    exact False.elim (Bool.noConfusion ((high k hk).symm.trans ht))

theorem source_replace_in_register (n output localIndex : Nat) (targets : List Nat)
    (valid : ∀ k ∈ targets, k < n) (within : output < 2^n) :
    replaceBits output localIndex targets < 2^n := by
  apply bound_from_bits
  intro k hk
  have unused : k ∉ targets := fun member => (Nat.not_lt_of_ge hk) (valid k member)
  rw [source_replace_other _ _ _ _ unused]
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le within (Nat.pow_le_pow_right (by decide) hk))

private theorem packed_fold (output acc k : Nat) (entries : List (Nat × Nat)) :
    (entries.foldl (fun acc (q,j) => acc ||| (picked output q <<< j)) acc).testBit k =
      (acc.testBit k || entries.any (fun (q,j) => decide (k=j) && output.testBit q)) := by
  induction entries generalizing acc with
  | nil => simp
  | cons elem rest ih =>
    rcases elem with ⟨q,j⟩
    simp only [List.foldl_cons,List.any_cons]
    rw [ih,Nat.testBit_or,picked_value]
    cases hb : output.testBit q
    · simp [Nat.shiftLeft_eq]
    · simp [Nat.shiftLeft_eq,Nat.testBit_two_pow,eq_comm,Bool.or_assoc]

theorem source_pack_bits (output k : Nat) (targets : List Nat) :
    (extractBits output targets).testBit k =
      (targets.zipIdx 0).any (fun (q,j) => decide (k=j) && output.testBit q) := by
  have h := packed_fold output 0 k (targets.zipIdx 0)
  rw [show (0 : Nat).testBit k = false by simp,Bool.false_or] at h
  exact h

theorem source_pack_selected (output : Nat) (targets : List Nat) (j : Fin targets.length) :
    (extractBits output targets).testBit j.val = output.testBit targets[j.val] := by
  rw [source_pack_bits]
  apply Bool.eq_iff_iff.mpr
  rw [List.any_eq_true]
  constructor
  · rintro ⟨⟨q,k⟩,m,h⟩
    obtain ⟨_,hk,hq⟩ := List.mem_zipIdx m
    simp only [Nat.zero_add,Nat.sub_zero] at hk hq
    simp only [Bool.and_eq_true,decide_eq_true_eq] at h
    obtain ⟨eq,bit⟩ := h
    subst k
    rwa [hq] at bit
  · intro bit
    have inside : j.val < (targets.zipIdx 0).length := by simp [j.isLt]
    have mem := List.getElem_mem inside
    simp only [List.getElem_zipIdx,Nat.zero_add] at mem
    exact ⟨(targets[j.val],j.val),mem,by simp [bit]⟩

theorem source_pack_in_range (output : Nat) (targets : List Nat) :
    extractBits output targets < 2^targets.length := by
  apply bound_from_bits
  intro k hk
  rw [source_pack_bits]
  apply Bool.eq_false_iff.mpr
  intro h
  rcases List.any_eq_true.mp h with ⟨⟨q,j⟩,m,entry⟩
  obtain ⟨_,hj,_⟩ := List.mem_zipIdx m
  simp only [Nat.zero_add] at hj
  simp only [Bool.and_eq_true,decide_eq_true_eq] at entry
  omega

theorem source_pack_after_replace (output localIndex : Nat) (targets : List Nat)
    (distinct : targets.Nodup) (within : localIndex < 2^targets.length) :
    extractBits (replaceBits output localIndex targets) targets = localIndex := by
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases hk : k < targets.length
  · exact (source_pack_selected _ _ ⟨k,hk⟩).trans (source_replace_selected _ _ _ distinct ⟨k,hk⟩)
  · have wide : 2^targets.length ≤ 2^k := Nat.pow_le_pow_right (by decide) (by omega)
    rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (source_pack_in_range _ _) wide),
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le within wide)]

private theorem flat_bound (rows cols r c : Nat) (hr : r < rows) (hc : c < cols) :
    r*cols+c < rows*cols := by
  have bound := Nat.mul_le_mul_right cols (show r+1 ≤ rows by omega)
  rw [Nat.add_mul, Nat.one_mul] at bound
  omega

theorem source_addresses_bounded (n index ops op innerRow innerCol : Nat) (targets : List Nat)
    (valid : ∀ k ∈ targets, k < n)
    (active : index < (2^n)*(2^n)) (hop : op < ops)
    (insideRow : innerRow < 2^targets.length) (insideCol : innerCol < 2^targets.length) :
    let len := 2^n
    let dim := 2^targets.length
    let (left, source, right) := addresses len dim index op innerRow innerCol targets
    left < ops*(dim*dim) ∧ source < len*len ∧ right < ops*(dim*dim) := by
  let len := 2^n
  let dim := 2^targets.length
  have row : index / len < len := by
    exact (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos n)).2 active
  have col : index % len < len := Nat.mod_lt _ (Nat.two_pow_pos n)
  have leftLocal := flat_bound dim dim (extractBits (index / len) targets) innerRow
    (source_pack_in_range _ _) insideRow
  have rightLocal := flat_bound dim dim (extractBits (index % len) targets) innerCol
    (source_pack_in_range _ _) insideCol
  have left := flat_bound ops (dim*dim) op _ hop leftLocal
  have right := flat_bound ops (dim*dim) op _ hop rightLocal
  exact ⟨by simpa [addresses,Nat.add_assoc] using left,
    flat_bound len len _ _ (source_replace_in_register n _ _ _ valid row)
      (source_replace_in_register n _ _ _ valid col),
    by simpa [addresses,Nat.add_assoc] using right⟩

theorem source_cell_no_overlapping_writes {F : Type} (left right len dim ops : Nat)
    (different : left ≠ right) (targets : List Nat) (zero : F)
    (add sub mul : F → F → F) (rho kraus : Nat → F × F)
    (i j : Nat) (x y : F × F)
    (a : effects len dim ops left targets zero add sub mul rho kraus = some (i,x))
    (b : effects len dim ops right targets zero add sub mul rho kraus = some (j,y)) :
    i ≠ j := by
  unfold effects at a b
  split at a <;> split at b <;> simp_all

theorem source_padded_lanes_write_nothing {F : Type} (len dim ops index : Nat)
    (padding : len*len ≤ index) (targets : List Nat) (zero : F)
    (add sub mul : F → F → F) (rho kraus : Nat → F × F) :
    effects len dim ops index targets zero add sub mul rho kraus = none := by
  simp [effects, Nat.not_lt_of_ge padding]

-- If both buffer cardinalities are representable (not merely the density
-- cardinality), then every active source address and the output offset fit.
-- The guard still relies on the physical launch assigning unique lane IDs.
theorem source_width_covers_addresses (width n index ops op innerRow innerCol : Nat)
    (targets : List Nat) (valid : ∀ k ∈ targets, k < n)
    (active : index < (2^n)*(2^n)) (hop : op < ops)
    (insideRow : innerRow < 2^targets.length) (insideCol : innerCol < 2^targets.length)
    (chosen : max ((2^n)*(2^n))
      (ops*((2^targets.length)*(2^targets.length))) < 2^width) :
    let (left, source, right) := addresses (2^n) (2^targets.length) index op innerRow innerCol targets
    index < 2^width ∧ left < 2^width ∧ source < 2^width ∧ right < 2^width := by
  have stateFits := Nat.lt_of_le_of_lt (Nat.le_max_left _ _) chosen
  have tableFits := Nat.lt_of_le_of_lt (Nat.le_max_right _ _) chosen
  have ⟨left,source,right⟩ :=
    source_addresses_bounded n index ops op innerRow innerCol targets valid active hop insideRow insideCol
  exact ⟨Nat.lt_trans active stateFits,Nat.lt_trans left tableFits,
    Nat.lt_trans source stateFits,Nat.lt_trans right tableFits⟩

-- The subsequent real-plane readback consumes the same flattened cell
-- certified for the channel, rather than e.g. the first column of each row.
theorem source_diagonal_observable {F : Type} (len basis : Nat) (valid : basis < len)
    (rhoRe : Nat → F) :
    let written := basis*len+basis
    written < len*len ∧ written/len = basis ∧ written % len = basis ∧
      diagonalRead len basis rhoRe = some (basis,rhoRe written) := by
  simp only [diagonalRead,valid,↓reduceIte]
  refine ⟨flat_bound _ _ _ _ valid valid,?_,?_,True.intro⟩
  · have positive : 0 < len := by omega
    rw [Nat.mul_comm basis len,Nat.mul_add_div positive,Nat.div_eq_of_lt valid,Nat.add_zero]
  · rw [Nat.mul_comm basis len,Nat.mul_add_mod,Nat.mod_eq_of_lt valid]

-- The host reads the real plane after a successful nonaliasing handoff.
-- This retains the caller's widening operation, without modeling byte transport.
theorem source_diagonal_after_cell {F R : Type} (len basis : Nat) (valid : basis < len)
    (freshReal : Nat → F) (widen : F → R) (re : F)
    (handoff : freshReal (basis*len+basis) = re) :
    diagonalRead len basis (fun index => widen (freshReal index)) = some (basis,widen re) := by
  have result := (source_diagonal_observable len basis valid (fun index => widen (freshReal index))).2.2.2
  rw [result,handoff]

#print axioms source_replace_selected
#print axioms source_replace_in_register
#print axioms source_pack_after_replace
#print axioms source_addresses_bounded
#print axioms source_cell_no_overlapping_writes
#print axioms source_width_covers_addresses
#print axioms source_diagonal_observable
end GpuDensityLayout
