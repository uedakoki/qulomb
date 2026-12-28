import Grid
import ActualWideRank
import ActualGpuShotHandoff

namespace WideRank
open ActualWideRank

def radix : Nat := 2 ^ digitBits

-- Interpret a little-endian vector of words, independently of how they
-- were computed. An extra carry word follows each schoolbook column.
def value : List Nat → Nat
  | [] => 0
  | w :: ws => w + radix * value ws

def mulColumn (digit : Nat) : List Nat → List Nat → Nat → List Nat
  | [], [], carry => [carry]
  | a :: as, p :: ps, carry =>
    let z := a * digit + p + carry
    z % radix :: mulColumn digit as ps (z / radix)
  | _, _, _ => []

theorem mulColumn_value (digit carry : Nat) (mass stored : List Nat)
    (same : mass.length = stored.length) :
    value (mulColumn digit mass stored carry) =
      value mass * digit + value stored + carry := by
  induction mass generalizing carry stored with
  | nil =>
    have empty : stored = [] := List.length_eq_zero_iff.mp (by simpa using same.symm)
    simp [empty, mulColumn, value]
  | cons a as ih =>
    cases stored with
    | nil => simp at same
    | cons p ps =>
      have sizes : as.length = ps.length := by simpa using same
      let z := a * digit + p + carry
      change z % radix + radix * value (mulColumn digit as ps (z / radix)) = _
      rw [ih _ _ sizes]
      simp only [value, Nat.add_mul, Nat.mul_add, Nat.mul_assoc]
      have digitSplit := Nat.mod_add_div z radix
      omega

theorem mulColumn_length (digit carry : Nat) (mass stored : List Nat)
    (same : mass.length = stored.length) :
    (mulColumn digit mass stored carry).length = mass.length + 1 := by
  induction mass generalizing carry stored with
  | nil =>
    have empty : stored = [] := List.length_eq_zero_iff.mp (by simpa using same.symm)
    simp [empty, mulColumn]
  | cons a as ih =>
    cases stored with
    | nil => simp at same
    | cons p ps =>
      have sizes : as.length = ps.length := by simpa using same
      simp [mulColumn, ih _ _ sizes]

theorem mulColumn_bounded (digit carry : Nat) (mass stored : List Nat)
    (same : mass.length = stored.length)
    (hcarry : carry < radix) (hdigit : digit < radix)
    (hm : ∀ w ∈ mass, w < radix) (hp : ∀ p ∈ stored, p < radix) :
    ∀ w ∈ mulColumn digit mass stored carry, w < radix := by
  induction mass generalizing carry stored with
  | nil =>
    have empty : stored = [] := List.length_eq_zero_iff.mp (by simpa using same.symm)
    simpa [empty, mulColumn] using hcarry
  | cons a as ih =>
    cases stored with
    | nil => simp at same
    | cons p ps =>
      have sizes : as.length = ps.length := by simpa using same
      have room : a * digit + p + carry < radix^2 := by
        simpa [radix, digitBits] using
          WideGrid.multiplyWordFits a digit p carry (hm a (by simp)) hdigit
            (hp p (by simp)) hcarry
      have pos : 0 < radix := by decide
      intro w mem
      simp only [mulColumn, List.mem_cons] at mem
      rcases mem with rfl | tail
      · exact Nat.mod_lt _ pos
      · exact ih _ _ sizes (Nat.div_lt_of_lt_mul (by simpa [Nat.pow_two] using room))
          (fun x hx => hm x (by simp [hx])) (fun x hx => hp x (by simp [hx])) w tail

private theorem value_zero_columns (xs : List Nat) : value (xs.map fun _ => 0) = 0 := by
  induction xs <;> simp_all [value]

-- j=0 writes products [0..11]; j=1 starts at index 1, hence it
-- must use the previous column's tail, including its carry word.
def productWords (mass : List Nat) (draw : Nat) : List Nat :=
  let lo := mulColumn (draw % radix) mass (mass.map fun _ => 0) 0
  lo.headD 0 :: mulColumn (draw / radix) mass lo.tail 0

theorem product_value (mass : List Nat) (draw : Nat) :
    value (productWords mass draw) = value mass * draw := by
  let lo := mulColumn (draw % radix) mass (mass.map fun _ => 0) 0
  have hlen : lo.length = mass.length + 1 :=
    mulColumn_length _ _ _ _ (by simp)
  have hlo : value lo = value mass * (draw % radix) := by
    simp [lo, mulColumn_value, value_zero_columns]
  obtain ⟨first, tail, shape⟩ : ∃ first tail, lo = first :: tail := by
    cases shape : lo with
    | nil => simp [shape] at hlen
    | cons h t => exact ⟨h, t, rfl⟩
  have ht : mass.length = tail.length := by simp [shape] at hlen; omega
  change value (lo.headD 0 :: mulColumn (draw / radix) mass lo.tail 0) = _
  rw [shape]
  simp only [List.headD_cons, List.tail_cons, value, mulColumn_value _ _ _ _ ht, Nat.add_zero]
  have split := congrArg (value mass * ·) (Nat.mod_add_div draw radix)
  simp only [Nat.mul_add, Nat.mul_left_comm (value mass), shape, value] at split hlo
  rw [← split, Nat.mul_add]
  omega

theorem product_bounded (mass : List Nat) (draw : Nat) (drawFits : draw < radix^2)
    (valid : ∀ w ∈ mass, w < radix) :
    ∀ w ∈ productWords mass draw, w < radix := by
  let lo := mulColumn (draw % radix) mass (mass.map fun _ => 0) 0
  have pos : 0 < radix := by decide
  have below : ∀ w ∈ lo, w < radix :=
    mulColumn_bounded _ _ _ _ (by simp) pos (Nat.mod_lt _ pos) valid (by simp [pos])
  have hlen : lo.length = mass.length + 1 :=
    mulColumn_length _ _ _ _ (by simp)
  obtain ⟨first, tail, shape⟩ : ∃ first tail, lo = first :: tail := by
    cases shape : lo with
    | nil => simp [shape] at hlen
    | cons h t => exact ⟨h, t, rfl⟩
  have ht : mass.length = tail.length := by simp [shape] at hlen; omega
  have tailBelow : ∀ w ∈ tail, w < radix := fun w h => below w (by simp [shape, h])
  intro w mem
  change w ∈ lo.headD 0 :: mulColumn (draw / radix) mass lo.tail 0 at mem
  simp only [shape, List.headD_cons, List.tail_cons, List.mem_cons] at mem
  rcases mem with rfl | more
  · exact below _ (by simp [shape])
  · exact mulColumn_bounded _ _ _ _ ht pos
      (Nat.div_lt_of_lt_mul (by simpa [Nat.pow_two] using drawFits)) valid tailBelow w more

theorem value_drop (words : List Nat) (n : Nat) (valid : ∀ w ∈ words, w < radix) :
    value (words.drop n) = value words / radix^n := by
  induction n generalizing words with
  | zero => simp
  | succ n ih =>
    cases words with
    | nil => simp [value]
    | cons w ws =>
      have p : 0 < radix := by decide
      have small := valid w (by simp)
      have tail : ∀ x ∈ ws, x < radix := fun x hm => valid x (by simp [hm])
      rw [List.drop_succ_cons, ih _ tail, Nat.pow_succ, ← Nat.div_div_eq_div_mul]
      rw [Nat.div_div_eq_div_mul, Nat.mul_comm (radix ^ n) radix, ← Nat.div_div_eq_div_mul]
      simp [value, Nat.add_mul_div_left _ _ p, Nat.div_eq_of_lt small]

def threshold (mass : List Nat) (draw : Nat) : Nat :=
  value ((productWords mass draw).drop dropWords)

theorem threshold_value (mass : List Nat) (draw : Nat) (fits : draw < 2^64)
    (valid : ∀ w ∈ mass, w < radix) :
    threshold mass draw = (draw * value mass) / 2^64 := by
  unfold threshold
  rw [value_drop _ _ (product_bounded _ _ (by simpa [radix, digitBits] using fits) valid), product_value]
  rw [Nat.mul_comm (value mass)]
  rfl

-- The low u32 of the unsigned subtraction is written even on borrow.
-- Adding the radix before taking the low digit is the same operation in Nat.
def minusWord (left mass borrow : Nat) : Nat × Nat :=
  let right := mass + borrow
  ((left + radix - right) % radix,
    if (if strictBorrow then left < right else left ≤ right) then 1 else 0)

theorem minusWord_balance (l m borrow : Nat)
    (hl : l < radix) (hm : m < radix) (hb : borrow ≤ 1) :
    let cell := minusWord l m borrow
    cell.1 + m + borrow = l + radix * cell.2 ∧ cell.1 < radix ∧ cell.2 ≤ 1 := by
  have pos : 0 < radix := by decide
  have strict : strictBorrow = true := rfl
  simp only [minusWord, strict, ite_true]
  by_cases under : l < m + borrow
  · have below : l + radix - (m + borrow) < radix := by omega
    have right : m + borrow ≤ l + radix := by omega
    simp only [under, ite_true, Nat.mul_one, Nat.mod_eq_of_lt below]
    omega
  · have normal : l + radix - (m + borrow) = radix + (l - (m + borrow)) := by omega
    have below : l - (m + borrow) < radix := by omega
    simp only [under, ite_false, Nat.mul_zero, Nat.add_zero, normal, Nat.add_mod_left,
      Nat.mod_eq_of_lt below]
    omega

def diffWords : List Nat → List Nat → Nat → List Nat × Nat
  | [], [], borrow => ([], borrow)
  | l :: ls, w :: ws, borrow =>
    let (digit, next) := minusWord l w borrow
    let (tail, last) := diffWords ls ws next
    (digit :: tail, last)
  | _, _, borrow => ([], borrow)

theorem diffWords_balance (left mass : List Nat) (borrow : Nat)
    (same : left.length = mass.length) (hb : borrow ≤ 1)
    (hl : ∀ x ∈ left, x < radix) (hm : ∀ x ∈ mass, x < radix) :
    let out := diffWords left mass borrow
    value out.1 + value mass + borrow = value left + radix^left.length * out.2 ∧
      out.1.length = left.length ∧ (∀ x ∈ out.1, x < radix) ∧ out.2 ≤ 1 := by
  induction left generalizing mass borrow with
  | nil =>
    have empty : mass = [] := List.length_eq_zero_iff.mp (by simpa using same.symm)
    simp [empty, diffWords, value, hb]
  | cons l ls ih =>
    cases mass with
    | nil => simp at same
    | cons w ws =>
      have lengths : ls.length = ws.length := by simpa using same
      obtain ⟨balance, digitFit, nextFit⟩ := minusWord_balance l w borrow
        (hl _ (by simp)) (hm _ (by simp)) hb
      let cell := minusWord l w borrow
      let out := diffWords ls ws cell.2
      obtain ⟨rest, size, below, outFit⟩ := ih _ _ lengths nextFit
        (fun x h => hl x (by simp [h])) (fun x h => hm x (by simp [h]))
      change cell.1 + w + borrow = l + radix * cell.2 at balance
      change value out.1 + value ws + cell.2 =
        value ls + radix ^ ls.length * out.2 at rest
      change out.1.length = ls.length at size
      change value (cell.1 :: out.1) + value (w :: ws) + borrow =
          value (l :: ls) + radix^(ls.length + 1) * out.2 ∧
          (cell.1 :: out.1).length = (l :: ls).length ∧
          (∀ x ∈ cell.1 :: out.1, x < radix) ∧ out.2 ≤ 1
      refine ⟨?_, by simp [size], ?_, outFit⟩
      · have rest' := congrArg (radix * ·) rest
        simp only [value, Nat.pow_succ', Nat.mul_add, Nat.mul_assoc] at rest' ⊢
        omega
      · intro x h
        simp only [List.mem_cons] at h
        rcases h with rfl | ht
        · exact digitFit
        · exact below x ht

theorem value_fits (words : List Nat) (valid : ∀ w ∈ words, w < radix) :
    value words < radix^words.length := by
  induction words with
  | nil => simp [value]
  | cons w ws ih =>
    have fit := ih (fun x h => valid x (by simp [h]))
    have headFit := valid w (by simp)
    have next := Nat.mul_le_mul_left radix (show value ws + 1 ≤ radix^ws.length by omega)
    simp only [value, List.length_cons, Nat.pow_succ']
    rw [Nat.mul_add, Nat.mul_one] at next
    omega

def skip (rank mass : List Nat) : Option Nat :=
  let difference := diffWords rank mass 0
  if difference.2 = 0 then some (value difference.1) else none

theorem skip_value (rank mass : List Nat) (same : rank.length = mass.length)
    (hr : ∀ w ∈ rank, w < radix) (hm : ∀ w ∈ mass, w < radix) :
    skip rank mass =
      if value rank < value mass then none else some (value rank - value mass) := by
  let d := diffWords rank mass 0
  obtain ⟨bal, size, valid, last⟩ := diffWords_balance rank mass 0 same (by decide) hr hm
  change value d.1 + value mass + 0 = value rank + radix^rank.length * d.2 at bal
  change d.2 ≤ 1 at last
  have limit := value_fits d.1 valid
  rw [size] at limit
  change (if d.2 = 0 then some (value d.1) else none) = _
  by_cases noBorrow : d.2 = 0
  · have b : value d.1 + value mass = value rank := by simpa [noBorrow] using bal
    have order : ¬value rank < value mass := by omega
    have exactDiff : value d.1 = value rank - value mass := by omega
    simp [noBorrow, order, exactDiff]
  · have one : d.2 = 1 := by omega
    have b : value d.1 + value mass = value rank + radix^rank.length := by simpa [one] using bal
    have order : value rank < value mass := by omega
    simp [noBorrow, order]

-- add_mass splits one binary32 significand into two words at its
-- exponent's word and bit offsets. The resulting value is in units 2^-149.
def insertMass (significand shift : Nat) : Nat :=
  let chunk := significand * 2^(shift % digitBits)
  (chunk % radix + radix * (chunk / radix)) * radix^(shift / digitBits)

theorem insert_mass_value (significand shift : Nat) :
    insertMass significand shift = significand * 2^shift := by
  dsimp only [insertMass]
  rw [Nat.mod_add_div, radix, ← Nat.pow_mul, Nat.mul_assoc, ← Nat.pow_add, Nat.mod_add_div]

-- A parent represents the sums of its successive children, not a
-- reordered list of candidates. This tree denotes that ordered grouping;
-- its leaves denote the corresponding consecutive bins of the same row.
inductive Blocks where
  | bins (weights : List Nat)
  | split (first remaining : Blocks)

def Blocks.binsInOrder : Blocks → List Nat
  | .bins weights => weights
  | .split first remaining => first.binsInOrder ++ remaining.binsInOrder

private theorem value_append (xs ys : List Nat) :
    value (xs ++ ys) = value xs + radix^xs.length * value ys := by
  induction xs with
  | nil => simp [value]
  | cons x tail ih =>
    simp only [List.cons_append, value, List.length_cons, Nat.pow_succ', ih,
      Nat.mul_add, Nat.mul_assoc, Nat.add_assoc]

def encode (x : Nat) : Nat → List Nat
  | 0 => []
  | n+1 => x % radix :: encode (x / radix) n

theorem encode_shape (x n : Nat) :
    (encode x n).length = n ∧ ∀ w ∈ encode x n, w < radix := by
  induction n generalizing x with
  | zero => simp [encode]
  | succ n ih =>
    obtain ⟨size, rest⟩ := ih (x / radix)
    refine ⟨by simp [encode, size], ?_⟩
    intro w h
    simp only [encode, List.mem_cons] at h
    rcases h with rfl | t
    · exact Nat.mod_lt _ (by decide)
    · exact rest w t

theorem encode_value (x n : Nat) (fits : x < radix^n) : value (encode x n) = x := by
  induction n generalizing x with
  | zero => simp [Nat.pow_zero] at fits; simp [encode, value]; omega
  | succ n ih =>
    have quot : x / radix < radix^n :=
      Nat.div_lt_of_lt_mul (by simpa [Nat.pow_succ'] using fits)
    simp only [encode, value, ih _ quot, Nat.mod_add_div]

-- add_word / parent_kernel below the checked capacity have no final carry.
-- Parent addition uses the same column with one multiplier digit.
def addRecord (left right : List Nat) : List Nat :=
  (mulColumn 1 left right 0).take left.length

theorem add_record (left right : List Nat) (same : left.length = right.length)
    (hl : ∀ w ∈ left, w < radix) (hr : ∀ w ∈ right, w < radix)
    (fits : value left + value right < radix^left.length) :
    let record := addRecord left right
    record.length = left.length ∧ (∀ w ∈ record, w < radix) ∧
      value record = value left + value right ∧ value ((mulColumn 1 left right 0).drop left.length) = 0 := by
  let words := mulColumn 1 left right 0
  have bound : ∀ w ∈ words, w < radix :=
    mulColumn_bounded _ _ _ _ same (by decide) (by decide) hl hr
  have combined : value words = value left + value right := by
    simp [words, mulColumn_value _ _ _ _ same]
  have noCarry : value (words.drop left.length) = 0 := by
    rw [value_drop _ _ bound, combined, Nat.div_eq_of_lt fits]
  have parts := value_append (words.take left.length) (words.drop left.length)
  rw [List.take_append_drop, noCarry] at parts
  have size : (words.take left.length).length = left.length := by
    simp [words, List.length_take, mulColumn_length _ _ _ _ same]
  refine ⟨size, ?_, ?_, noCarry⟩
  · intro w h
    exact bound w (List.mem_of_mem_take h)
  · simpa [addRecord, words, combined] using parts.symm

def accumulate (start : List Nat) (masses : List Nat) : List Nat :=
  masses.foldl (fun record w => addRecord record (encode w record.length)) start

theorem accumulate_exact (start : List Nat) (masses : List Nat)
    (startValid : ∀ w ∈ start, w < radix)
    (fits : value start + masses.sum < radix^start.length) :
    let res := accumulate start masses
    res.length = start.length ∧ (∀ w ∈ res, w < radix) ∧ value res = value start + masses.sum := by
  induction masses generalizing start with
  | nil => simpa [accumulate] using startValid
  | cons w rest ih =>
    let incoming := encode w start.length
    have wf : w < radix^start.length := by simp at fits; omega
    obtain ⟨len, valid⟩ := encode_shape w start.length
    have valueIn : value incoming = w := encode_value _ _ wf
    have sumFit : value start + value incoming < radix^start.length := by
      simp [valueIn] at fits ⊢
      omega
    let step := addRecord start incoming
    obtain ⟨size, bounded, stepped, _⟩ := add_record start incoming len.symm startValid valid sumFit
    have available : value step + rest.sum < radix^step.length := by
      change step.length = start.length at size
      change value step = value start + value incoming at stepped
      rw [size, stepped, valueIn]
      simpa [List.sum_cons, Nat.add_assoc] using fits
    obtain ⟨outLen, outBounded, outValue⟩ := ih step bounded available
    change (accumulate step rest).length = start.length ∧
      (∀ x ∈ accumulate step rest, x < radix) ∧
      value (accumulate step rest) = value start + (w :: rest).sum
    exact ⟨outLen.trans size, outBounded, outValue.trans (by rw [stepped, valueIn, List.sum_cons, Nat.add_assoc])⟩

def records : Blocks → List Nat
  | .bins weights => accumulate (encode 0 limbs) weights
  | .split first remaining => addRecord (records first) (records remaining)

-- Exact storage of the same in-order sums at every subtree. Here the host
-- layout and absence of a stale/aliased record are separate route conditions.
theorem tree_records (tree : Blocks) (fits : tree.binsInOrder.sum < radix^limbs) :
    let row := records tree
    row.length = limbs ∧ (∀ w ∈ row, w < radix) ∧ value row = tree.binsInOrder.sum := by
  induction tree with
  | bins weights =>
    obtain ⟨size, valid⟩ := encode_shape 0 limbs
    have zero : value (encode 0 limbs) = 0 := encode_value _ _ (Nat.pow_pos (by decide))
    have total : value (encode 0 limbs) + weights.sum < radix^(encode 0 limbs).length := by
      simpa [zero, size, Blocks.binsInOrder] using fits
    obtain ⟨resLen, resFit, resEq⟩ := accumulate_exact _ _ valid total
    exact ⟨resLen.trans size, resFit, by simpa [records, Blocks.binsInOrder, zero] using resEq⟩
  | split first remaining ihFirst ihRemaining =>
    simp only [Blocks.binsInOrder, List.sum_append] at fits
    obtain ⟨la, va, ea⟩ := ihFirst (by omega)
    obtain ⟨lb, vb, eb⟩ := ihRemaining (by omega)
    have combine : value (records first) + value (records remaining) <
        radix^(records first).length := by simpa [la, ea, eb] using fits
    obtain ⟨la', fit, sum, _⟩ := add_record _ _ (la.trans lb.symm) va vb combine
    exact ⟨la'.trans la, fit, by simpa [records, Blocks.binsInOrder, List.sum_append, ea, eb] using sum⟩

def select (blocks : Blocks) (rank : Nat) : Nat :=
  match blocks with
  | .bins weights => CDF.select weights rank
  | .split first remaining =>
    if rank < first.binsInOrder.sum then select first rank
    else first.binsInOrder.length + select remaining (rank - first.binsInOrder.sum)

theorem select_ordered (blocks : Blocks) (rank : Nat) :
    select blocks rank = CDF.select blocks.binsInOrder rank := by
  induction blocks generalizing rank with
  | bins weights => rfl
  | split first remaining ihFirst ihRemaining =>
    simp only [select, Blocks.binsInOrder, WideGrid.skipBlock, ihFirst, ihRemaining]

-- Both the tree loop and the final bin loop share the very same subtraction
-- and keep the incoming encoded rank on the branch that borrows.
def scanBins : List Nat → Nat → Nat
  | [], _ => 0
  | w :: ws, rank =>
    match skip (encode rank limbs) (encode w limbs) with
    | none => 0
    | some next => (scanBins ws next).succ

def scanTree (tree : Blocks) (rank : Nat) : Nat :=
  match tree with
  | .bins weights => scanBins weights rank
  | .split first remaining =>
    match skip (encode rank limbs) (records first) with
    | none => scanTree first rank
    | some next => first.binsInOrder.length + scanTree remaining next

private theorem skip_rank (rank : Nat) (record : List Nat)
    (bounded : rank < radix^limbs) (size : record.length = limbs)
    (valid : ∀ w ∈ record, w < radix) :
    skip (encode rank limbs) record =
      if rank < value record then none else some (rank - value record) := by
  obtain ⟨width, fit⟩ := encode_shape rank limbs
  rw [skip_value _ _ (width.trans size.symm) fit valid, encode_value _ _ bounded]

theorem scan_bins (weights : List Nat) (rank : Nat) (bound : rank < radix^limbs)
    (fits : weights.sum < radix^limbs) : scanBins weights rank = CDF.select weights rank := by
  induction weights generalizing rank with
  | nil => rfl
  | cons w rest ih =>
    simp only [List.sum_cons] at fits
    have wf : w < radix^limbs := by omega
    obtain ⟨size, valid⟩ := encode_shape w limbs
    simp only [scanBins, CDF.select, skip_rank _ _ bound size valid, encode_value _ _ wf]
    by_cases inside : rank < w
    · simp [inside]
    · simpa [inside] using congrArg Nat.succ (ih (rank - w) (by omega) (by omega))

theorem scan_tree (tree : Blocks) (rank : Nat) (bound : rank < radix^limbs)
    (fits : tree.binsInOrder.sum < radix^limbs) :
    scanTree tree rank = select tree rank := by
  induction tree generalizing rank with
  | bins weights => exact scan_bins _ _ bound fits
  | split first remaining ihFirst ihRemaining =>
    simp only [Blocks.binsInOrder, List.sum_append] at fits
    obtain ⟨size, valid, data⟩ := tree_records first (by omega)
    simp only [scanTree, select, skip_rank _ _ bound size valid, data]
    by_cases inside : rank < first.binsInOrder.sum
    · simpa [inside] using ihFirst rank bound (by omega)
    · simp [inside, ihRemaining (rank - first.binsInOrder.sum) (by omega) (by omega)]

theorem strict_rank_intersects (blocks : Blocks) (mass : List Nat) (raw : Nat)
    (accepted : value mass = blocks.binsInOrder.sum) (pos : 0 < value mass)
    (drawFits : raw < 2^64) (valid : ∀ w ∈ mass, w < radix) :
    let chosen := select blocks (threshold mass raw)
    chosen < blocks.binsInOrder.length ∧
    ∀ left w right, blocks.binsInOrder = left ++ w :: right →
      (chosen = left.length ↔
        left.sum * 2^64 ≤ raw * value mass ∧ raw * value mass < (left.sum + w) * 2^64) := by
  let rank := raw * value mass / 2^64
  rw [threshold_value _ _ drawFits valid, select_ordered]
  refine ⟨(CDF.in_range _ _).2 ?_, ?_⟩
  · rw [← accepted, WideGrid.strictCut]
    simpa [Nat.mul_comm (2^64) (value mass)] using Nat.mul_lt_mul_of_pos_right drawFits pos
  · intro left w right h
    rw [h, CDF.interval, WideGrid.strictCut]
    have lo := WideGrid.strictCut raw (value mass) left.sum
    omega

set_option exponentiation.threshold 352 in
theorem actual_wide_rank (tree : Blocks) (raw : Nat)
    (outcomes : tree.binsInOrder.length ≤ 2^63)
    (bins : ∀ w ∈ tree.binsInOrder, w < 2^277)
    (pos : 0 < tree.binsInOrder.sum) (draw : raw < 2^64) :
    let chosen := scanTree tree (threshold (records tree) raw)
    chosen < tree.binsInOrder.length ∧
    ∀ pre weight post, tree.binsInOrder = pre ++ weight :: post →
      (chosen = pre.length ↔ pre.sum * 2^64 ≤ raw * tree.binsInOrder.sum ∧
        raw * tree.binsInOrder.sum < (pre.sum + weight) * 2^64) := by
  have exactCap : radix^limbs = 2^352 := by rfl
  have cap : tree.binsInOrder.sum < radix^limbs := by
    rw [exactCap]
    exact WideGrid.massWordsFit _ outcomes bins
  obtain ⟨_, valid, total⟩ := tree_records tree cap
  have rankFit : threshold (records tree) raw < radix^limbs := by
    rw [threshold_value _ _ draw valid, total]
    have rankLt : raw * tree.binsInOrder.sum / 2^64 < tree.binsInOrder.sum := by
      rw [WideGrid.strictCut, Nat.mul_comm tree.binsInOrder.sum]
      exact Nat.mul_lt_mul_of_pos_right draw pos
    exact Nat.lt_trans rankLt cap
  rw [scan_tree _ _ rankFit cap]
  simpa only [total] using strict_rank_intersects tree (records tree) raw total
    (by rwa [total]) draw valid

open ActualGpuShotHandoff

-- Shared source gives the same probabilities and tree to every stage, and
-- both admitted backend callers consume its emitted pair of selected words.
theorem same_tree_and_wide_route :
    launchBindings = [
      ("probabilities_kernel", ["real", "imaginary", "bins", "targets"]),
      ("leaf_kernel", ["bins", "tree_handle"]),
      ("parent_kernel", ["tree_handle"]),
      ("select_write_kernel", ["bins", "tree_handle", "selected", "classical", "status", "cbits"])] ∧
    metalWideSelect = ["bins", "tree", "choice", "classical", "status", "cbits"] ∧
    cudaWideSelect = metalWideSelect ∧ wideSelectedWords = 2 ∧
    metalCollapse = ["re", "im", "choice", "bins", "targets"] ∧ cudaCollapse = metalCollapse ∧
    limbs = 11 ∧ columns = 2 ∧ productLimbs = limbs + columns ∧ dropWords = columns ∧
    tileSize = 2^12 := by decide

-- For an admitted host level marked with its checked contiguous offset,
-- the reverse walk visits its actual child records, not ranks from a
-- neighboring row. Does not assert that the device allocated the extent.
theorem source_previous_level (arity level row start child : Nat)
    (inside : child < (2^arity >>> (levelShift * level))) :
    let count := 2^arity / tileSize^level
    ((row + ((start + count) - (2^arity >>> (levelShift * level))) + child) * (limbs + 1)) =
      (row + start + child) * (limbs + 1) ∧ child < count := by
  have count : (2^arity >>> (levelShift * level)) = 2^arity / tileSize^level := by
    rw [Nat.shiftRight_eq_div_pow, levelShift, tileSize,
      show (4096 : Nat) = 2^12 by decide, Nat.pow_mul]
  rw [count] at inside
  simp [count, inside]

-- The actual collapse uses one decoded wide value twice: a mismatching
-- projected basis zeroes the planes without reading a norm; a match reads
-- the corresponding bin of this shot. Interpret the admitted U64 address.
def collapseBin (shot arity projected lo hi : Nat) : Option Nat :=
  let selected := (lo ||| (hi <<< collapseShift)) % 2^64
  let lhs := collapseComparisonOperand projected
  let rhs := collapseComparisonOperand selected
  if (if collapseRejectUnequal then lhs ≠ rhs else lhs = rhs) then none
  else some (shot * 2^arity + selected)

theorem source_collapse_reads_selected (shot arity projected lo hi : Nat) :
    let decoded := (lo ||| (hi <<< 32)) % 2^64
    collapseBin shot arity projected lo hi =
      if projected = decoded then some (shot * 2^arity + decoded) else none := by
  have shift : collapseShift = 32 := rfl
  have rejects : collapseRejectUnequal = true := rfl
  have full (word : Nat) : collapseComparisonOperand word = word := rfl
  by_cases same : projected = (lo ||| (hi <<< 32)) % 2^64
    <;> simp [collapseBin, shift, rejects, full, same]

#print axioms actual_wide_rank
#print axioms skip_value
#print axioms same_tree_and_wide_route
end WideRank
