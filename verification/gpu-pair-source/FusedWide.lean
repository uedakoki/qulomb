import FusedModel

namespace FusedMetal.Wide

-- The host enumerates the product in order: slot zero consumes bit zero,
-- and the source index is XORed by the selected target bit at each slot.
def neighbor : List Nat → Nat → Nat → Nat
  | [], j, _ => j
  | q :: qs, j, combo =>
    neighbor qs (flipAt j q (combo.testBit 0)) (combo >>> 1)

theorem neighbor_bounded {j n : Nat} (qs : List Nat) (combo : Nat)
    (admitted : ∀ q ∈ qs, q < n) (valid : j < 2^n) : neighbor qs j combo < 2^n := by
  induction qs generalizing j combo with
  | nil => exact valid
  | cons q qs ih =>
    exact ih _ (fun x hx => admitted x (List.mem_cons_of_mem _ hx))
      (flip_bounded valid (admitted q List.mem_cons_self) _)

theorem untouched {r : Nat} (qs : List Nat) (j combo : Nat) (outside : r ∉ qs) :
    (neighbor qs j combo).testBit r = j.testBit r := by
  induction qs generalizing j combo with
  | nil => rfl
  | cons q qs ih =>
    rw [List.mem_cons, not_or] at outside
    rw [neighbor, ih _ _ outside.2, test_flip]
    simp [Ne.symm outside.1]

theorem selected_bit {r : Nat} (qs : List Nat) (unique : qs.Nodup)
    (j combo k : Nat) (slot : qs[k]? = some r) :
    (neighbor qs j combo).testBit r = (j.testBit r ^^ combo.testBit k) := by
  induction qs generalizing j combo k with
  | nil => simp at slot
  | cons q qs ih =>
    obtain ⟨notIn, uniqueTail⟩ := List.nodup_cons.mp unique
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at slot
      subst r
      rw [neighbor, untouched _ _ _ notIn, flip_bit_selection]
    | succ k =>
      simp only [List.getElem?_cons_succ] at slot
      obtain ⟨inRange, eq⟩ := List.getElem?_eq_some_iff.mp slot
      have memR : r ∈ qs := by rw [← eq]; exact List.getElem_mem inRange
      have distinct : q ≠ r := by intro h; exact notIn (h ▸ memR)
      rw [neighbor, ih uniqueTail _ _ _ slot, test_flip]
      simp [distinct, Nat.testBit_shiftRight, Nat.add_comm]

theorem no_duplicate_input {j c d : Nat} (qs : List Nat)
    (unique : qs.Nodup) (cBound : c < 2^qs.length) (dBound : d < 2^qs.length)
    (same : neighbor qs j c = neighbor qs j d) : c = d := by
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases active : k < qs.length
  · have picked := List.getElem?_eq_getElem active
    have eq := congrArg (fun (v : Nat) => v.testBit qs[k]) same
    rw [selected_bit _ unique _ _ _ picked, selected_bit _ unique _ _ _ picked] at eq
    cases hb : j.testBit qs[k] <;> simp_all
  · have b₁ : c.testBit k = false := by
      simpa [Nat.mod_eq_of_lt cBound, active] using Nat.testBit_mod_two_pow c qs.length k
    have b₂ : d.testBit k = false := by
      simpa [Nat.mod_eq_of_lt dBound, active] using Nat.testBit_mod_two_pow d qs.length k
    rw [b₁, b₂]

theorem machine_bounds {threads n block lane : Nat} (qs : List Nat)
    (width : n ≤ 31) (blockBound : (block + 1) * threads ≤ 2^32) (laneBound : lane < threads)
    (active : block * threads + lane < 2^n)
    (admitted : ∀ q ∈ qs, q < n) (k : Nat) (limit : qs.length ≤ 4) (inLoop : k < 2^qs.length) :
    let j := CapturedU32.u32 (CapturedU32.u32 (block * threads) + lane)
    let i := neighbor qs j k
    j = block * threads + lane ∧ i < 2^n ∧ CapturedU32.u32 i = i ∧
      4 * i + 4 ≤ 4 * 2^n ∧ k < 16 := by
  rw [Nat.add_mul, Nat.one_mul] at blockBound
  have jBound : block * threads + lane < 2^32 := by omega
  have kBound : k < 16 := Nat.lt_of_lt_of_le inLoop (Nat.pow_le_pow_right (by decide) limit)
  have inputBound := neighbor_bounded qs k admitted active
  have input32 := Nat.lt_trans inputBound (Nat.pow_lt_pow_right (by decide : 1 < 2) (show n < 32 by omega))
  simp [CapturedU32.u32, Nat.mod_eq_of_lt jBound,
    Nat.mod_eq_of_lt (show block * threads < 2^32 by omega), inputBound,
    Nat.mod_eq_of_lt input32, kBound]
  omega

theorem linear_grid_covers {j count groups threads : Nat}
    (positive : 0 < threads) (active : j < count) (capacity : count ≤ groups * threads) :
    ∃ block < groups, ∃ lane < threads, block * threads + lane = j := by
  refine ⟨j / threads, (Nat.div_lt_iff_lt_mul positive).2 (Nat.lt_of_lt_of_le active capacity),
    j % threads, Nat.mod_lt _ positive, ?_⟩
  simpa [Nat.mul_comm, Nat.add_comm] using Nat.mod_add_div j threads

theorem linear_grid_unique {threads x y r s : Nat} (pos : 0 < threads)
    (hr : r < threads) (hs : s < threads) (same : x * threads + r = y * threads + s) :
    x = y ∧ r = s := by
  have index (b l : Nat) (h : l < threads) : (b * threads + l) / threads = b := by
    rw [Nat.add_comm, Nat.mul_comm b threads, Nat.add_mul_div_left _ _ pos,
      Nat.div_eq_of_lt h, Nat.zero_add]
  have both := congrArg (fun j : Nat => j / threads) same
  rw [index _ _ hr, index _ _ hs] at both
  refine ⟨both, ?_⟩
  rw [both] at same
  omega


abbrev Stage := Nat × Matrix
abbrev State := Nat → C

def zero : C := (0,0)
def one : C := (1,0)

private theorem mul_one' (a : C) : mul a one = a := by
  apply Prod.ext <;> simp [mul, one] <;> grind
private theorem one_mul' (a : C) : mul one a = a := by
  apply Prod.ext <;> simp [mul, one] <;> grind
private theorem mul_assoc' (a b c : C) : mul (mul a b) c = mul a (mul b c) := by
  apply Prod.ext <;> simp [mul] <;> grind
private theorem mul_distrib' (a b c : C) : mul a (add b c) = add (mul a b) (mul a c) := by
  apply Prod.ext <;> simp [mul,add] <;> grind
private theorem mul_zero' (a : C) : mul a zero = zero := by
  apply Prod.ext <;> simp [mul, zero] <;> grind
private theorem add_comm' (a b : C) : add a b = add b a := by
  apply Prod.ext <;> simp [add] <;> grind
private theorem interchange (a b c d : C) :
    add (add a b) (add c d) = add (add a c) (add b d) := by
  apply Prod.ext <;> simp [add] <;> grind

def sum : List C → C
  | [] => zero
  | x :: xs => add x (sum xs)

private theorem scale_sum (a : C) (terms : List C) :
    sum (terms.map (mul a)) = mul a (sum terms) := by
  induction terms with
  | nil => simp [sum, mul_zero']
  | cons x xs ih => simp [sum, ih, mul_distrib']

private theorem sum_interleave (xs : List Nat) (f g : Nat → C) :
    sum (xs.flatMap (fun n => [f n,g n])) = add (sum (xs.map f)) (sum (xs.map g)) := by
  induction xs with
  | nil => apply Prod.ext <;> simp [sum,zero,add] <;> grind
  | cons n xs ih =>
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.map_cons, sum, ih]
    apply Prod.ext <;> simp [add] <;> grind

theorem range_pairs (n : Nat) :
    (List.range n).flatMap (fun k => [2*k,2*k+1]) = List.range (2*n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ (n := n), List.flatMap_append, ih]
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
    have count : 2 * (n+1) = (2*n+1)+1 := by omega
    rw [count, List.range_succ, List.range_succ, List.append_assoc]
    rfl

def coefficient : List Stage → Nat → Nat → C
  | [], _, _ => one
  | (q,m) :: gs, j, c =>
      mul (m (j.testBit q) (j.testBit q ^^ c.testBit 0)) (coefficient gs j (c >>> 1))

-- The source multiplies into a running accumulator in increasing slot order.
-- This lemma justifies associating that product in the preceding way before
-- any actual f32 rounding.
def productFrom : List Stage → Nat → Nat → C → C
  | [], _, _, acc => acc
  | (q,m) :: gs, j, c, acc =>
      productFrom gs j (c >>> 1) (mul acc (m (j.testBit q) (j.testBit q ^^ c.testBit 0)))

theorem product_association (gs : List Stage) (j c : Nat) (acc : C) :
    productFrom gs j c acc = mul acc (coefficient gs j c) := by
  induction gs generalizing c acc with
  | nil => exact (mul_one' acc).symm
  | cons g gs ih => obtain ⟨q,m⟩ := g; simp [productFrom, coefficient, ih, mul_assoc']

private theorem coefficient_unchanged (gs : List Stage) (q : Nat)
    (absent : q ∉ gs.map Prod.fst) (j c : Nat) (f : Bool) :
    coefficient gs (flipAt j q f) c = coefficient gs j c := by
  induction gs generalizing c with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨r,m⟩ := g
    simp only [List.map_cons, List.mem_cons, not_or] at absent
    simp [coefficient, test_flip, absent.1, ih absent.2]

def contribution (gs : List Stage) (j c : Nat) (s : State) : C :=
  mul (coefficient gs j c) (s (neighbor (gs.map Prod.fst) j c))

def tensor (gs : List Stage) (s : State) (j : Nat) : C :=
  sum ((List.range (2^gs.length)).map (fun c => contribution gs j c s))

private theorem ordinal (m : Nat) (f : Bool) :
    (2*m+f.toNat).testBit 0 = f ∧ ((2*m+f.toNat) >>> 1) = m := by
  have a : (2*m+f.toNat) % 2 = f.toNat := by cases f <;> simp <;> omega
  have b : (2*m+f.toNat) / 2 = m := by cases f <;> simp <;> omega
  constructor
  · simp only [Nat.testBit_zero, a, Bool.toNat_eq_one, Bool.decide_eq_true]
  · simpa [Nat.shiftRight_eq_div_pow] using b

private theorem split_contribution (q : Nat) (m : Matrix) (gs : List Stage)
    (distinct : q ∉ gs.map Prod.fst) (j k : Nat) (f : Bool) (s : State) :
    contribution ((q,m) :: gs) j (2*k+f.toNat) s =
      mul (m (j.testBit q) (j.testBit q ^^ f)) (contribution gs (flipAt j q f) k s) := by
  obtain ⟨bit, shift⟩ := ordinal k f
  simp only [contribution, coefficient, List.map_cons, neighbor, bit, shift, mul_assoc']
  rw [coefficient_unchanged _ _ distinct]

theorem tensor_cons (q : Nat) (m : Matrix) (gs : List Stage)
    (distinct : q ∉ gs.map Prod.fst) (s : State) :
    tensor ((q,m) :: gs) s = applyAt m q (tensor gs s) := by
  funext j
  unfold tensor
  rw [List.length_cons, Nat.pow_succ, Nat.mul_comm (2^gs.length) 2, ← range_pairs]
  rw [List.map_flatMap]
  simp only [List.map_cons, List.map_nil]
  rw [sum_interleave]
  have z (k : Nat) := split_contribution q m gs distinct j k false s
  have o (k : Nat) := split_contribution q m gs distinct j k true s
  simp only [Bool.toNat_false, Nat.add_zero] at z
  simp only [Bool.toNat_true] at o
  simp only [z,o, ← Function.comp_def, ← List.map_map]
  rw [scale_sum,scale_sum]
  simp only [applyAt, flip_select, Bool.xor_false, Bool.xor_true]
  cases j.testBit q <;> simp [add_comm']

theorem commute_at (q r : Nat) (different : q ≠ r) (a b : Matrix) (s : State) :
    applyAt b r (applyAt a q s) = applyAt a q (applyAt b r s) := by
  funext j
  simp only [applyAt, set_other different, set_other (Ne.symm different), ← set_swap different j]
  apply Prod.ext <;> simp [add,mul] <;> grind

def forward (gs : List Stage) (s : State) : State :=
  gs.foldl (fun state (q,m) => applyAt m q state) s

private theorem forward_commutes (q : Nat) (m : Matrix) (gs : List Stage)
    (absent : q ∉ gs.map Prod.fst) (s : State) :
    forward gs (applyAt m q s) = applyAt m q (forward gs s) := by
  induction gs generalizing s with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨r,a⟩ := g
    simp only [List.map_cons, List.mem_cons, not_or] at absent
    change forward gs (applyAt a r (applyAt m q s)) = applyAt m q (forward gs (applyAt a r s))
    rw [commute_at _ _ absent.1]
    exact ih absent.2 (applyAt a r s)

theorem tensor_is_sequence (gs : List Stage) (unique : (gs.map Prod.fst).Nodup)
    (s : State) : tensor gs s = forward gs s := by
  induction gs generalizing s with
  | nil =>
    funext j
    apply Prod.ext <;> simp [tensor, contribution, coefficient, neighbor, sum, one_mul', zero, add, forward] <;> grind
  | cons g gs ih =>
    obtain ⟨q,m⟩ := g
    obtain ⟨out, rest⟩ := List.nodup_cons.mp unique
    rw [tensor_cons _ _ _ out, ih rest s]
    exact (forward_commutes _ _ _ out s).symm

private theorem left_accumulation (terms : List C) (acc : C) :
    terms.foldl add acc = add acc (sum terms) := by
  induction terms generalizing acc with
  | nil => apply Prod.ext <;> simp [add,sum,zero] <;> grind
  | cons x xs ih =>
    simp only [List.foldl_cons, sum, ih]
    apply Prod.ext <;> simp [add] <;> grind

-- This model folds combinations in ascending order. FusedWideReceipt binds it
-- to the data extracted from each captured shader.
def modeledLoop (gs : List Stage) (s : State) (j : Nat) : C :=
  (List.range (2^gs.length)).foldl
    (fun acc c =>
      add acc (mul (productFrom gs j c one) (s (neighbor (gs.map Prod.fst) j c)))) zero

theorem modeled_loop_matches_sequence (gs : List Stage) (unique : (gs.map Prod.fst).Nodup)
    (s : State) (j : Nat) : modeledLoop gs s j = forward gs s j := by
  rw [← tensor_is_sequence _ unique]
  simp only [modeledLoop, product_association, one_mul', tensor, contribution]
  rw [← List.foldl_map, left_accumulation]
  apply Prod.ext <;> simp [add,zero] <;> grind

/-- info: 'FusedMetal.Wide.modeled_loop_matches_sequence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms modeled_loop_matches_sequence


/-- Host ABI: eight consecutive scalars per target, in row-major (real,imag) pairs. -/
def abiSlot (stage : Nat) (row col : Bool) : Nat × Nat :=
  let base := 8 * stage + 2 * (2 * row.toNat + col.toNat)
  (base, base + 1)

def abiAtlas (n : Nat) : List (List (Nat × Nat)) :=
  (List.range n).map (fun k =>
    [abiSlot k false false, abiSlot k false true, abiSlot k true false, abiSlot k true true])

def atlasSlot (atlas : List (List (Nat × Nat))) (i : Nat) (r c : Bool) : Nat × Nat :=
  (((atlas[i]?).getD [])[2 * r.toNat + c.toNat]?).getD (0,0)

theorem abi_atlas_lookup {n i : Nat} (bound : i < n) (r c : Bool) :
    atlasSlot (abiAtlas n) i r c = abiSlot i r c := by
  have atRange : i < (List.range n).length := by simpa using bound
  cases r <;> cases c <;> simp [atlasSlot, abiAtlas, List.getElem?_eq_getElem atRange]

def pairScalars (uploaded : Nat → Rat) (slots : Nat × Nat) : C :=
  (uploaded slots.1, uploaded slots.2)

-- The source launch shows this binding; the capture did not dump individual
-- scalar values. Retain it as an explicit hypothesis of the artifact proof.
def Uploaded (uploaded : Nat → Rat) : Nat → List Stage → Prop
  | _, [] => True
  | k, (_,m) :: gs =>
    (∀ r c, pairScalars uploaded (abiSlot k r c) = m r c) ∧ Uploaded uploaded (k+1) gs

def bindAtlas (atlas : List (List (Nat × Nat))) (uploaded : Nat → Rat) :
    Nat → List Stage → List Stage
  | _, [] => []
  | k, (q,_) :: gs =>
    (q, fun r c => pairScalars uploaded (atlasSlot atlas k r c)) ::
      bindAtlas atlas uploaded (k+1) gs

theorem bind_abi_atlas (uploaded : Nat → Rat) (gs : List Stage) {k n : Nat}
    (fits : k + gs.length ≤ n) (uploadedAsSpecified : Uploaded uploaded k gs) :
    bindAtlas (abiAtlas n) uploaded k gs = gs := by
  induction gs generalizing k with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨q,m⟩ := g
    have kBound : k < n := by simp only [List.length_cons] at fits; omega
    have restFits : k+1+gs.length ≤ n := by simp only [List.length_cons] at fits; omega
    obtain ⟨head,tail⟩ := uploadedAsSpecified
    have matrix :
        (fun r c => pairScalars uploaded (atlasSlot (abiAtlas n) k r c)) = m := by
      funext r c
      rw [abi_atlas_lookup kBound, head]
    simp only [bindAtlas, matrix, ih restFits tail]

theorem atlas_loop_matches (atlas : List (List (Nat × Nat))) (n : Nat)
    (sameSlots : atlas = abiAtlas n) (gs : List Stage) (fitted : gs.length = n)
    (unique : (gs.map Prod.fst).Nodup) (uploaded : Nat → Rat)
    (binds : Uploaded uploaded 0 gs) (s : State) (j : Nat) :
    modeledLoop (bindAtlas atlas uploaded 0 gs) s j = forward gs s j := by
  subst atlas
  rw [bind_abi_atlas uploaded gs (by omega) binds, modeled_loop_matches_sequence _ unique]

/-- info: 'FusedMetal.Wide.atlas_loop_matches' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms atlas_loop_matches

end FusedMetal.Wide
