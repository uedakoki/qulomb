import Std

set_option exponentiation.threshold 512

namespace MidFloat

-- Weights and accumulated masses are in units of 2^-298, so the
-- square of a finite f32 component (whose unit is 2^-149) is exact.
-- Rounding may be RN, or RN with monotone flushing only below the
-- normal range. These are local primitive obligations, not device claims.
structure MassRound (round : Nat → Nat) : Prop where
  mono : ∀ {x y}, x ≤ y → round x ≤ round y
  stable : ∀ x, round (round x) = round x
  tinyZero : ∀ x, x ≤ 2^148 → round x = 0
  positiveSquare : ∀ x, 0 < round x → round x < 2^426 → x < 2 * round x
  -- Normal powers of two have forward half-spacing B * 2^-24.
  normalMidpoint : ∀ k w, 172 ≤ k → k < 426 → 2^24 * w < 2^k →
    round (2^k + w) = 2^k

def addWeight (round : Nat → Nat) (total weight : Nat) := round (total + weight)

def mass (round : Nat → Nat) (weights : List Nat) := weights.foldl (addWeight round) 0

-- This is the sequence of the two *ordered* FMA updates per accepted basis.
def squares (components : List (Nat × Nat)) :=
  components.flatMap (fun (re, im) => [re*re, im*im])

theorem mass_eq_serial_fma (round : Nat → Nat) (components : List (Nat × Nat)) :
    mass round (squares components) =
      components.foldl (fun acc (re, im) => round (round (acc + re*re) + im*im)) 0 := by
  have go (xs : List (Nat × Nat)) (acc : Nat) :
      (squares xs).foldl (addWeight round) acc =
        xs.foldl (fun old (re, im) => round (round (old + re*re) + im*im)) acc := by
    induction xs generalizing acc with
    | nil => rfl
    | cons pair tail ih =>
      obtain ⟨re, im⟩ := pair
      simp only [squares, List.flatMap_cons, List.foldl_append, List.foldl_cons, List.foldl_nil,
        addWeight] at ih ⊢
      exact ih _
  exact go components 0

private theorem fold_mono (round : Nat → Nat) (law : MassRound round)
    (ws : List Nat) {a b : Nat} (h : a ≤ b) :
    ws.foldl (addWeight round) a ≤ ws.foldl (addWeight round) b := by
  induction ws generalizing a b with
  | nil => simpa
  | cons w ws ih =>
    simp only [List.foldl_cons, addWeight]
    exact ih (law.mono (Nat.add_le_add_right h w))

private theorem preserves_floor (round : Nat → Nat) (law : MassRound round)
    (ws : List Nat) (floor acc : Nat) (fixed : round floor = floor) (lo : floor ≤ acc) :
    floor ≤ ws.foldl (addWeight round) acc := by
  induction ws generalizing acc with
  | nil => simpa
  | cons w ws ih =>
    simp only [List.foldl_cons, addWeight]
    exact ih _ (fixed ▸ law.mono (show floor ≤ acc + w by omega))

private theorem round_weight_le_fold (round : Nat → Nat) (law : MassRound round)
    (ws : List Nat) (w acc : Nat) (member : w ∈ ws) :
    round w ≤ ws.foldl (addWeight round) acc := by
  induction ws generalizing acc with
  | nil => simp at member
  | cons x xs ih =>
    simp only [List.mem_cons] at member
    simp only [List.foldl_cons, addWeight]
    rcases member with rfl | rest
    · apply preserves_floor round law xs (round w) _ (law.stable w)
      exact law.mono (show w ≤ acc + w by omega)
    · exact ih _ rest

private theorem fold_below (round : Nat → Nat) (law : MassRound round)
    (ws : List Nat) (bound maxWeight acc : Nat) (lo : acc ≤ bound)
    (largest : ∀ w ∈ ws, w ≤ maxWeight)
    (ceiling : round (bound + maxWeight) ≤ bound) :
    ws.foldl (addWeight round) acc ≤ bound := by
  induction ws generalizing acc with
  | nil => simpa
  | cons w ws ih =>
    simp only [List.foldl_cons, addWeight]
    exact ih _ (Nat.le_trans (law.mono
      (Nat.add_le_add lo (largest w (by simp)))) ceiling) (fun x hx => largest x (by simp [hx]))

theorem mass_relative_to_largest (round : Nat → Nat) (law : MassRound round)
    (ws : List Nat) (m : Nat) (member : m ∈ ws) (largest : ∀ w ∈ ws, w ≤ m)
    (positive : 0 < mass round ws) (finite : mass round ws < 2^426) :
    m < 2 * mass round ws ∧ mass round ws ≤ 2^25 * m := by
  have hm : 0 < round m := by
    by_cases h : round m = 0
    · have bad := fold_below round law ws 0 m 0 (by decide) largest (by simp [h])
      exact False.elim ((Nat.not_lt_of_ge bad) positive)
    · omega
  have mLower : 2^148 < m := by
    by_cases h : m ≤ 2^148
    · have z := law.tinyZero m h
      omega
    · omega
  have ml := round_weight_le_fold round law ws m 0 member
  have low := Nat.lt_of_lt_of_le (law.positiveSquare m hm (Nat.lt_of_le_of_lt ml finite))
    (Nat.mul_le_mul_left 2 ml)
  refine ⟨low, ?_⟩
  let x := 2^24 * m
  let k := x.log2 + 1
  have hx : x ≠ 0 := by dsimp [x]; omega
  have strict : x < 2^k := Nat.lt_log2_self
  have bound : 2^k ≤ 2^25 * m := by
    calc
      2^k = 2^x.log2 * 2 := by simp [k, Nat.pow_succ]
      _ ≤ x * 2 := Nat.mul_le_mul_right 2 (Nat.log2_self_le hx)
      _ = 2^25 * m := by omega
  have normal : 172 ≤ k := by
    have h : 2^172 ≤ x := by dsimp [x]; omega
    have l := (Nat.le_log2 hx).2 h
    dsimp [k]
    omega
  by_cases finiteBarrier : k < 426
  · have stall := law.normalMidpoint k m normal finiteBarrier strict
    exact Nat.le_trans (fold_below round law ws (2^k) m 0 (Nat.zero_le _) largest (Nat.le_of_eq stall)) bound
  · have h : (2:Nat)^426 ≤ 2^k := Nat.pow_le_pow_right (by decide) (by omega)
    exact Nat.le_trans (Nat.le_trans (Nat.le_of_lt finite) h) bound

theorem replay_bin_mass (round : Nat → Nat) (law : MassRound round)
    (weights : List Nat) (retained : ∃ w ∈ weights, 2^270 ≤ w)
    (normalizationCap : ∀ w ∈ weights, w ≤ 2^300) :
    2^270 ≤ mass round weights ∧ mass round weights ≤ 2^325 := by
  have lower : round (2^270) = 2^270 := by
    simpa only [Nat.add_zero] using law.normalMidpoint 270 0 (by decide) (by decide) (by decide)
  obtain ⟨w, member, large⟩ := retained
  refine ⟨?_, ?_⟩
  · rw [← lower]
    exact Nat.le_trans (law.mono large) (round_weight_le_fold round law weights w 0 member)
  · have stall := law.normalMidpoint 325 (2^300) (by decide) (by decide) (by decide)
    exact fold_below round law weights (2^325) (2^300) 0 (Nat.zero_le _) normalizationCap (Nat.le_of_eq stall)


-- Each variable here is a square in units of 2^-298. The broad ratios
-- allow conservative per-primitive error envelopes; no error bound is
-- assumed for tiny discarded components. q represents exactly 1.
theorem scale_square_envelope {q p root inv x result : Nat} (unitPos : 0 < q)
    (sqrtLo : 7 * p ≤ 8 * root) (sqrtHi : 8 * root ≤ 9 * p)
    (recipLo : 7 * q * q ≤ 8 * inv * root)
    (recipHi : 8 * inv * root ≤ 9 * q * q)
    (productLo : 7 * x * inv ≤ 8 * q * result)
    (productHi : 8 * q * result ≤ 9 * x * inv) :
    49 * x * q ≤ 72 * result * p ∧ 56 * result * p ≤ 81 * x * q := by
  constructor
  · apply Nat.le_of_mul_le_mul_right _ unitPos
    calc
      (49 * x * q) * q = (7 * q * q) * (7 * x) := by
        simp only [show 49 = 7 * 7 by decide]; ac_rfl
      _ ≤ (8 * inv * root) * (7 * x) := Nat.mul_le_mul_right _ recipLo
      _ = (7 * x * inv) * (8 * root) := by ac_rfl
      _ ≤ (8 * q * result) * (8 * root) := Nat.mul_le_mul_right _ productLo
      _ ≤ (8 * q * result) * (9 * p) := Nat.mul_le_mul_left _ sqrtHi
      _ = (72 * result * p) * q := by
        simp only [show 72 = 8 * 9 by decide]; ac_rfl
  · apply Nat.le_of_mul_le_mul_right _ unitPos
    calc
      (56 * result * p) * q = (8 * q * result) * (7 * p) := by
        simp only [show 56 = 8 * 7 by decide]; ac_rfl
      _ ≤ (8 * q * result) * (8 * root) := Nat.mul_le_mul_left _ sqrtLo
      _ ≤ (9 * x * inv) * (8 * root) := Nat.mul_le_mul_right _ productHi
      _ = (8 * inv * root) * (9 * x) := by ac_rfl
      _ ≤ (9 * q * q) * (9 * x) := Nat.mul_le_mul_right _ recipHi
      _ = (81 * x * q) * q := by
        simp only [show 81 = 9 * 9 by decide]; ac_rfl

theorem normalized_largest_bounds {p x result : Nat} (nonzero : 0 < x)
    (providerLo : x < 2 * p) (providerHi : p ≤ 2^25 * x)
    (lo : 49 * x * 2^298 ≤ 72 * result * p)
    (hi : 56 * result * p ≤ 81 * x * 2^298) :
    2^270 ≤ result ∧ result ≤ 2^300 := by
  constructor
  · have lower : 49 * 2^298 ≤ 72 * result * 2^25 := by
      apply Nat.le_of_mul_le_mul_right _ nonzero
      calc
        (49 * 2^298) * x = 49 * x * 2^298 := by ac_rfl
        _ ≤ 72 * result * p := lo
        _ ≤ (72 * result) * (2^25 * x) := Nat.mul_le_mul_left _ providerHi
        _ = (72 * result * 2^25) * x := by ac_rfl
    omega
  · have ppos : 0 < p := by omega
    have upper : 56 * result < 81 * 2 * 2^298 := by
      apply Nat.lt_of_mul_lt_mul_right (a := p)
      calc
        (56 * result) * p ≤ (81 * x) * 2^298 := hi
        _ < (81 * (2 * p)) * 2^298 := Nat.mul_lt_mul_of_pos_right
          (Nat.mul_lt_mul_of_pos_left providerLo (by decide)) (by decide)
        _ = (81 * 2 * 2^298) * p := by ac_rfl
    omega


def distance (x y : Nat) := (x - y) + (y - x)

-- A normal total is large enough that the maximum allowed exact product
-- lies below the midpoint to its lower neighbor. This also suffices
-- when a subsequent monotone output flush can only decrease a value.
theorem threshold_below_total {total gap exactProduct roundedThreshold : Nat}
    (positiveGap : 0 < gap) (gapValid : gap ≤ total) (relativeGap : 2^23 * gap < total)
    (uniformCap : 2^24 * exactProduct ≤ (2^24 - 1) * total)
    (nearest : distance exactProduct roundedThreshold ≤ distance exactProduct (total - gap)) :
    roundedThreshold < total := by
  have below : exactProduct < total := by omega
  have midpoint : 2 * exactProduct < 2 * total - gap := by omega
  unfold distance at nearest
  by_cases h : total ≤ roundedThreshold
  · have after : exactProduct ≤ roundedThreshold := by omega
    simp only [Nat.sub_eq_zero_of_le after, Nat.zero_add] at nearest
    by_cases older : total - gap ≤ exactProduct
    · rw [Nat.sub_eq_zero_of_le older, Nat.add_zero] at nearest
      omega
    · rw [Nat.sub_eq_zero_of_le (show exactProduct ≤ total - gap by omega),
        Nat.zero_add] at nearest
      omega
  · omega

def normal (e m : Nat) := m * 2^(e - 23)

def lowerSpacing (e m : Nat) := if m = 2^23 then 2^(e - 24) else 2^(e - 23)

theorem normal_lower_neighbor (e m : Nat) (minExp : 173 ≤ e)
    (minMant : 2^23 ≤ m) (maxMant : m < 2^24) :
    let total := normal e m
    let gap := lowerSpacing e m
    0 < gap ∧ gap ≤ total ∧ 2^23 * gap < total ∧
      ∃ e' m', 172 ≤ e' ∧ 2^23 ≤ m' ∧ m' < 2^24 ∧ total - gap = normal e' m' := by
  dsimp only [normal, lowerSpacing]
  by_cases h : m = 2^23
  · rw [ite_eq_left h, h]
    have shift : e - 23 = (e - 24) + 1 := by omega
    have twice : (2:Nat)^(e-23) = 2^(e-24) * 2 := by rw [shift, Nat.pow_succ]
    rw [twice]
    have pos : 0 < (2:Nat)^(e-24) := Nat.pow_pos (by decide)
    refine ⟨pos, ?_, ?_, e-1, 2^24-1, by omega, by decide, by decide, ?_⟩
    · have larger : (2:Nat)^(e-24) ≤ 2^(e-24) * 2 :=
        Nat.le_mul_of_pos_right _ (by decide : 0 < 2)
      exact Nat.le_trans larger (Nat.le_mul_of_pos_left _ (by decide : 0 < 2^23))
    · have hmul := Nat.mul_lt_mul_of_pos_left (show (2:Nat)^(e-24) < 2^(e-24)*2 by omega)
        (show 0 < (2:Nat)^23 by decide)
      exact hmul
    · rw [show e - 1 - 23 = e - 24 by omega]
      have mul2 : 2 ^ 23 * (2^(e-24) * 2) = 2 ^ 24 * 2^(e-24) := by
        rw [Nat.mul_comm (2^(e-24)) 2, ← Nat.mul_assoc]
      rw [mul2, Nat.sub_mul, Nat.one_mul]
  · rw [ite_eq_right h]
    have pos : 0 < (2:Nat)^(e-23) := Nat.pow_pos (by decide)
    refine ⟨pos, ?_, ?_, e, m-1, by omega, by omega, by omega, ?_⟩
    · exact Nat.le_mul_of_pos_left _ (by omega)
    · exact Nat.mul_lt_mul_of_pos_right (by omega) pos
    · rw [Nat.sub_mul, Nat.one_mul]

def scan (round : Nat → Nat) (threshold running index : Nat) : List Nat → Option Nat
  | [] => none
  | w :: tail =>
    if w = 0 then scan round threshold running (index + 1) tail else
      let next := addWeight round running w
      if threshold < next then some index else scan round threshold next (index + 1) tail

theorem scan_single_supported (round : Nat → Nat) {threshold weight index before : Nat}
    (above : threshold < weight) (fixed : round weight = weight) (tail : List Nat) :
    scan round threshold 0 index (List.replicate before 0 ++ weight :: tail) =
      some (index + before) := by
  induction before generalizing index with
  | zero =>
    have positive : weight ≠ 0 := by omega
    simp [scan, addWeight, positive, fixed, above]
  | succ n ih =>
    simp only [List.replicate_succ, List.cons_append, scan, ↓reduceIte]
    rw [ih]
    congr 1
    omega


private theorem round_mass_fixed (round : Nat → Nat) (law : MassRound round)
    (weights : List Nat) : round (mass round weights) = mass round weights := by
  have result (xs : List Nat) (initial : Nat) (fixed : round initial = initial) :
      let finish := xs.foldl (addWeight round) initial
      round finish = finish := by
    induction xs generalizing initial with
    | nil => exact fixed
    | cons w ws ih =>
      simp only [List.foldl_cons, addWeight]
      exact ih _ (law.stable (initial+w))
  exact result weights 0 (law.tinyZero _ (by decide))

private theorem fold_zeros (round : Nat → Nat) (n w : Nat) (fixed : round w = w) :
    (List.replicate n 0).foldl (addWeight round) w = w := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, addWeight, Nat.add_zero,
      fixed, ih]

theorem replay_after_valid_collapse (round : Nat → Nat) (law : MassRound round)
    (original kept : List (Nat × Nat)) (x z root inv before after e m exactProduct rawThreshold threshold : Nat)
    (largest : x ∈ squares original ∧ ∀ w ∈ squares original, w ≤ x)
    (oldMass : 0 < mass round (squares original) ∧ mass round (squares original) < 2^426)
    (scaledLargest : z ∈ squares kept ∧ ∀ w ∈ squares kept, w ≤ z)
    (sqrtBounds : 7 * mass round (squares original) ≤ 8 * root ∧ 8 * root ≤ 9 * mass round (squares original))
    (recipBounds : 7 * 2^298 * 2^298 ≤ 8 * inv * root ∧ 8 * inv * root ≤ 9 * 2^298 * 2^298)
    (productBounds : 7 * x * inv ≤ 8 * 2^298 * z ∧ 8 * 2^298 * z ≤ 9 * x * inv)
    (encoding : mass round (squares kept) = normal e m ∧ 172 ≤ e ∧ 2^23 ≤ m ∧ m < 2^24)
    (cap : 2^24 * exactProduct ≤ (2^24 - 1) * mass round (squares kept))
    (nearest : distance exactProduct rawThreshold ≤ distance exactProduct (normal e m - lowerSpacing e m))
    (onlyFlush : threshold ≤ rawThreshold) :
    let bins := List.replicate before 0 ++ mass round (squares kept) :: List.replicate after 0
    mass round bins = mass round (squares kept) ∧
      2^270 ≤ mass round (squares kept) ∧ mass round (squares kept) ≤ 2^325 ∧
      scan round threshold 0 0 bins = some before := by
  have ⟨boundLo, boundHi⟩ :=
    mass_relative_to_largest round law (squares original) x largest.1 largest.2 oldMass.1 oldMass.2
  have xpos : 0 < x := by
    have p := oldMass.1
    omega
  have ⟨lo, hi⟩ := scale_square_envelope (show (0:Nat) < 2^298 by decide)
    sqrtBounds.1 sqrtBounds.2 recipBounds.1 recipBounds.2 productBounds.1 productBounds.2
  have ⟨zLo, zHi⟩ := normalized_largest_bounds xpos boundLo boundHi lo hi
  have ⟨newLo, newHi⟩ :=
    replay_bin_mass round law (squares kept) ⟨z, scaledLargest.1, zLo⟩
      (fun w m => Nat.le_trans (scaledLargest.2 w m) zHi)
  have minExp : 173 ≤ e := by
    by_cases h : e = 172
    · have enc := encoding.1
      rw [h] at enc
      unfold normal at enc
      have maxMant := encoding.2.2.2
      omega
    · have min := encoding.2.1
      omega
  have ⟨gapPos, gapValid, relativeGap, _⟩ :=
    normal_lower_neighbor e m minExp encoding.2.2.1 encoding.2.2.2
  have below := threshold_below_total gapPos gapValid relativeGap (encoding.1 ▸ cap) nearest
  have safe : threshold < mass round (squares kept) :=
    encoding.1.symm ▸ Nat.lt_of_le_of_lt onlyFlush below
  have fixed := round_mass_fixed round law (squares kept)
  refine ⟨?_, newLo, newHi, ?_⟩
  · simp only [mass, List.foldl_append, fold_zeros round before 0 (law.tinyZero 0 (by decide)),
      List.foldl_cons, addWeight, Nat.zero_add]
    simp only [mass] at fixed
    rw [fixed]
    simpa only [mass] using fold_zeros round after (mass round (squares kept)) fixed
  · simpa only [Nat.zero_add] using
      scan_single_supported round safe fixed (List.replicate after 0) (index := 0) (before := before)

#print axioms mass_eq_serial_fma
#print axioms replay_after_valid_collapse
end MidFloat
