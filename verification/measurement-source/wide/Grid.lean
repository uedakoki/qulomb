import Std
import MeasurementProbability

namespace WideGrid

-- Integer cut beats the threshold exactly when it beats the unrounded
-- rational grid point; no common-backend f64 support is required.
theorem strictCut (draw total cut : Nat) :
    draw * total / 2^64 < cut ↔ draw * total < cut * 2^64 :=
  Nat.div_lt_iff_lt_mul (by decide)

theorem uniformCut (k draw j weight : Nat) (fits : k ≤ 64) (pos : 0 < weight) :
    draw * (2^k * weight) / 2^64 < (j+1) * weight ↔ draw / 2^(64-k) < j+1 := by
  rw [strictCut, Nat.div_lt_iff_lt_mul (Nat.pow_pos (by decide))]
  have width : (2 : Nat)^64 = 2^k * 2^(64-k) := by
    rw [← Nat.pow_add, Nat.add_sub_of_le fits]
  rw [width]
  have lhs : draw * (2^k * weight) = (2^k * weight) * draw := Nat.mul_comm ..
  have rhs : (j+1) * weight * (2^k * 2^(64-k)) =
      (2^k * weight) * ((j+1) * 2^(64-k)) := by ac_rfl
  rw [lhs, rhs]
  exact Nat.mul_lt_mul_left (Nat.mul_pos (Nat.pow_pos (by decide)) pos)

-- Skipping one complete block subtracts exactly its mass; descending into it
-- leaves the rank unchanged. Repeated application gives the hierarchy law.
theorem skipBlock (left right : List Nat) (rank : Nat) :
    CDF.select (left ++ right) rank =
      if rank < left.sum then CDF.select left rank
      else left.length + CDF.select right (rank-left.sum) := by
  induction left generalizing rank with
  | nil => simp
  | cons x xs ih =>
    by_cases h : rank < x
    · have h' : rank < x + xs.sum := by omega
      simp [CDF.select, h, h']
    · simp only [List.cons_append, List.length_cons, List.sum_cons, CDF.select, ite_eq_right h]
      rw [ih]
      by_cases h' : rank - x < xs.sum
      · have h'' : rank < x + xs.sum := by omega
        simp [h', h'']
      · have h'' : ¬rank < x + xs.sum := by omega
        have hsub : rank - x - xs.sum = rank - (x + xs.sum) := by omega
        simp only [ite_eq_right h', ite_eq_right h'', hsub]
        omega

theorem gridBinError {s lo hi : Nat} (pos : 0 < s) (ordered : lo ≤ hi) :
    let count := CDF.ceilDiv (hi * 2^64) s - CDF.ceilDiv (lo * 2^64) s
    count * s < (hi-lo)*2^64 + s ∧ (hi-lo)*2^64 < count * s + s := by
  rw [Nat.sub_mul]
  exact CDF.grid_count_error pos (Nat.mul_le_mul_right _ ordered)

theorem multiplyWordFits (a b stored carry : Nat) (ha : a < 2^32)
    (hb : b < 2^32) (hs : stored < 2^32) (hc : carry < 2^32) :
    a*b + stored + carry < 2^64 := by
  have bound := Nat.mul_le_mul (show a ≤ 2^32-1 by omega) (show b ≤ 2^32-1 by omega)
  omega

set_option exponentiation.threshold 352 in
theorem massWordsFit (weights : List Nat)
    (width : weights.length ≤ 2^63) (valid : ∀ w ∈ weights, w < 2^277) :
    weights.sum < 2^352 := by
  have sumBound (xs : List Nat) (each : ∀ w ∈ xs, w < 2^277) :
      xs.sum ≤ xs.length * (2^277-1) := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have xBound := each x (by simp)
      have rest := ih (fun w mem => each w (by simp [mem]))
      simp only [List.sum_cons, List.length_cons, Nat.succ_mul]
      omega
  have maxBound := Nat.mul_le_mul_right (2^277-1) width
  have bound := sumBound weights valid
  omega

-- Midpoint exact draw hits the mass between two much larger weights, though
-- flooring the inputs to 96 fractional bits eliminates that middle mass.
example :
    let p : Nat := 2^100
    let threshold := 2^63 * (p+1+p) / 2^64
    p ≤ threshold ∧ threshold < p+1 := by decide

-- Even exact cumulative sums cannot make a very small last bin reachable.
-- Monotonicity extends this largest-draw case to every smaller draw.
example : (2^64 - 1 : Nat) * (2^100+1) / 2^64 < 2^100 := by decide

-- Rectangular ranges in element units. Host checked byte conversions and
-- GPU dispatch/padding are additional obligations, not implied by this lemma.
private theorem pairIndex_lt (outer inner height width : Nat)
    (a : outer < height) (b : inner < width) :
    outer * width + inner < height * width := by
  calc
    _ < outer * width + width := Nat.add_lt_add_left b _
    _ = (outer+1) * width := by rw [Nat.add_mul, Nat.one_mul]
    _ ≤ height * width := Nat.mul_le_mul_right _ (by omega)

theorem treeWord_lt (row block limb rows blocks words : Nat)
    (hr : row < rows) (hb : block < blocks) (hl : limb < words) :
    (row * blocks + block) * words + limb < rows * blocks * words :=
  pairIndex_lt _ _ _ _ (pairIndex_lt _ _ _ _ hr hb) hl

private theorem unpair (outer inner width : Nat) (h : inner < width) :
    (outer * width + inner) / width = outer ∧
      (outer * width + inner) % width = inner := by
  have pw : 0 < width := by omega
  rw [Nat.mul_comm outer width, Nat.mul_add_div pw, Nat.div_eq_of_lt h, Nat.add_zero]
  rw [Nat.add_comm (width * outer), Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h]
  exact ⟨rfl, rfl⟩

theorem treeWord_injective (r b i r' b' i' blocks words : Nat)
    (hb : b < blocks) (hb' : b' < blocks) (hi : i < words) (hi' : i' < words)
    (eq : (r * blocks + b) * words + i = (r' * blocks + b') * words + i') :
    r = r' ∧ b = b' ∧ i = i' := by
  have left := unpair (r * blocks + b) i words hi
  have right := unpair (r' * blocks + b') i' words hi'
  have rb := left.1.symm.trans ((congrArg (· / words) eq).trans right.1)
  have ii := left.2.symm.trans ((congrArg (· % words) eq).trans right.2)
  have pl := unpair r b blocks hb
  have pr := unpair r' b' blocks hb'
  exact ⟨pl.1.symm.trans ((congrArg (· / blocks) rb).trans pr.1),
    pl.2.symm.trans ((congrArg (· % blocks) rb).trans pr.2), ii⟩

#print axioms treeWord_lt
#print axioms treeWord_injective
#print axioms strictCut
#print axioms uniformCut
#print axioms skipBlock
#print axioms gridBinError
#print axioms multiplyWordFits
#print axioms massWordsFit
end WideGrid
namespace Stratified

def countBelow (n : Nat) (p : Nat → Nat) (x : Nat) :=
  (List.range n).countP (fun i => decide (p i < x))

theorem endpoint (n step : Nat) (p : Nat → Nat) (x : Nat) (positive : 0 < step)
    (cover : x ≤ n * step)
    (bands : ∀ i, i < n → i * step ≤ p i ∧ p i < (i + 1) * step) :
    countBelow n p x * step < x + step ∧ x < countBelow n p x * step + step := by
  induction n with
  | zero =>
    simp only [Nat.zero_mul, Nat.le_zero] at cover
    simp [countBelow, cover, positive]
  | succ n ih =>
    have here := bands n (by omega)
    have prev (i : Nat) (lt : i < n) := bands i (by omega)
    by_cases h : x ≤ n*step
    · have notIn : ¬p n < x := by omega
      simpa [countBelow, List.range_succ, List.countP_append, notIn] using ih h prev
    · have all : countBelow n p x = n := by
        unfold countBelow
        apply Eq.trans (List.countP_eq_length.mpr ?_) List.length_range
        intro i mem
        have lt := List.mem_range.mp mem
        have room := (prev i lt).2
        have le := Nat.mul_le_mul_right step (show i + 1 ≤ n by omega)
        exact decide_eq_true (by omega)
      have splitCount : countBelow (n+1) p x =
          countBelow n p x + (if p n < x then 1 else 0) := by
        simp [countBelow, List.range_succ, List.countP_append]
      rw [splitCount, all]
      by_cases inside : p n < x
      · rw [ite_eq_left inside, Nat.add_mul, Nat.one_mul]
        rw [Nat.add_mul, Nat.one_mul] at cover
        omega
      · rw [ite_eq_right inside, Nat.add_zero]
        have room : p n < n*step + step := by
          simpa only [Nat.add_mul, Nat.one_mul] using here.2
        omega

private theorem interval_decompose (is : List Nat) (p : Nat → Nat) {a b : Nat}
    (h : a ≤ b) :
    is.countP (fun i => decide (a ≤ p i ∧ p i < b)) +
      is.countP (fun i => decide (p i < a)) = is.countP (fun i => decide (p i < b)) := by
  induction is with
  | nil => rfl
  | cons q rest ih =>
    simp only [List.countP_cons]
    by_cases lo : p q < a
    · have hi : p q < b := by omega
      have outside : ¬ (a ≤ p q ∧ p q < b) := by omega
      rw [decide_eq_false outside, decide_eq_true lo, decide_eq_true hi]
      simp only [Bool.false_eq_true, ite_false, ite_true, Nat.add_zero]
      omega
    · by_cases hi : p q < b
      · have inside : a ≤ p q ∧ p q < b := by omega
        rw [decide_eq_true inside, decide_eq_false lo, decide_eq_true hi]
        simp only [Bool.false_eq_true, ite_false, ite_true, Nat.add_zero]
        omega
      · have outside : ¬ (a ≤ p q ∧ p q < b) := by omega
        rw [decide_eq_false outside, decide_eq_false lo, decide_eq_false hi]
        simp only [Bool.false_eq_true, ite_false, Nat.add_zero, ih]

-- Integer units: step = 2^32 * totalStoredMass. With 2^32 strata,
-- divide this inequality by step * 2^32 to obtain the bin bound.
theorem interval (n step : Nat) (p : Nat → Nat) (a b : Nat) (pos : 0 < step)
    (ordered : a ≤ b) (cover : b ≤ n*step)
    (bands : ∀ i, i < n → i*step ≤ p i ∧ p i < (i+1)*step) :
    let hits := (List.range n).countP (fun i => decide (a ≤ p i ∧ p i < b))
    hits * step < (b-a) + 2*step ∧ (b-a) < hits*step + 2*step := by
  dsimp
  have lo := endpoint n step p a pos (Nat.le_trans ordered cover) bands
  have hi := endpoint n step p b pos cover bands
  have e := congrArg (· * step) (interval_decompose (List.range n) p ordered)
  change ((List.range n).countP (fun i => decide (a ≤ p i ∧ p i < b)) +
    countBelow n p a) * step = countBelow n p b * step at e
  rw [Nat.add_mul] at e
  omega

-- Multiplying the raw word by the exact total does not move it out of
-- its own stratum. Thus the actual strict integer CDF uses these units.
theorem storedBin {n total lo hi : Nat} (word : Nat → Nat) (nPos : 0 < n)
    (totalPos : 0 < total) (ordered : lo ≤ hi) (bounded : hi ≤ n*(n*total))
    (hasBand : ∀ i, i < n → i*n ≤ word i ∧ word i < (i+1)*n) :
    let hits := (List.range n).countP (fun i => decide (lo ≤ word i*total ∧ word i*total < hi))
    hits*(n*total) < (hi-lo) + 2*(n*total) ∧ (hi-lo) < hits*(n*total) + 2*(n*total) := by
  apply interval n (n*total) (fun i => word i*total) lo hi
    (Nat.mul_pos nPos totalPos) ordered bounded
  intro i inside
  obtain ⟨first, last⟩ := hasBand i inside
  simpa only [Nat.mul_assoc] using
    And.intro (Nat.mul_le_mul_right total first) (Nat.mul_lt_mul_of_pos_right last totalPos)

#print axioms endpoint
#print axioms interval
#print axioms storedBin
end Stratified
