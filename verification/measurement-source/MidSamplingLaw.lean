import Std
import MidFloat
import MeasurementProbability

namespace MidSamplingLaw

open MidFloat (MassRound addWeight mass scan distance)

-- In the finite nonnegative model R(0+x) need not recover x for an
-- unrounded input; the scan only sees stored bins. A rounded prefix is
-- stable, so skipping a stored zero has the same effect as adding it.
private theorem accumulator_mono {round : Nat → Nat} (law : MassRound round)
    (items : List Nat) (start : Nat) (fixed : round start = start) :
    start ≤ items.foldl (addWeight round) start := by
  induction items generalizing start with
  | nil => simp
  | cons x xs ih =>
    refine Nat.le_trans ?_ (ih _ (law.stable (start+x)))
    have hy : round start ≤ round (start + x) := law.mono (Nat.le_add_right start x)
    simpa [fixed, addWeight] using hy

private theorem scan_index_lower (round : Nat → Nat) (items : List Nat)
    (t acc index chosen : Nat) (hit : scan round t acc index items = some chosen) :
    index ≤ chosen := by
  induction items generalizing acc index with
  | nil => simp [scan] at hit
  | cons w ws ih =>
    simp only [scan] at hit
    split at hit
    · exact Nat.le_trans (Nat.le_succ _) (ih _ _ hit)
    · split at hit
      · simp at hit
        omega
      · exact Nat.le_trans (Nat.le_succ _) (ih _ _ hit)

theorem scan_interval {round : Nat → Nat} (law : MassRound round)
    (pre : List Nat) (w : Nat) (post : List Nat) (t acc index : Nat)
    (stable : round acc = acc) (inside : acc ≤ t) :
    scan round t acc index (pre ++ w :: post) = some (index + pre.length) ↔
      let before := pre.foldl (addWeight round) acc
      before ≤ t ∧ t < addWeight round before w := by
  induction pre generalizing acc index with
  | nil =>
    simp only [List.nil_append, List.length_nil, Nat.add_zero, List.foldl_nil, inside, true_and]
    by_cases h : w = 0
    · simp only [scan, h, ↓reduceIte, addWeight, Nat.add_zero, stable]
      constructor
      · intro hit
        have impossible := scan_index_lower round post t acc (index+1) index hit
        omega
      · intro false
        omega
    · simp only [scan, h, ↓reduceIte]
      split
      · simp_all
      · constructor
        · intro hit
          have impossible := scan_index_lower round post t _ (index+1) index hit
          omega
        · intro false
          exact False.elim (by contradiction)
  | cons p ps ih =>
    let a := addWeight round acc p
    have aFixed : round a = a := law.stable _
    have stable_zero : p = 0 → a = acc := by rintro rfl; simp [a, addWeight, stable]
    have lower : a ≤ ps.foldl (addWeight round) a := accumulator_mono law ps a aFixed
    have step (h : a ≤ t) := ih a (index+1) aFixed h
    by_cases zero : p = 0
    · have eq : a = acc := stable_zero zero
      simp only [List.cons_append, List.length_cons, List.foldl_cons, scan, zero, ↓reduceIte]
      have ax : addWeight round acc 0 = acc := by simp [addWeight, stable]
      rw [ax]
      simpa [eq, Nat.add_assoc, Nat.add_comm 1] using step (eq.symm ▸ inside)
    · by_cases cross : t < a
      · simp only [List.cons_append, List.length_cons, List.foldl_cons, scan, zero, ↓reduceIte]
        have miss : ¬ ps.foldl (addWeight round) a ≤ t := by omega
        simp [a, cross, miss]
      · simp only [List.cons_append, List.length_cons, List.foldl_cons, scan, zero, ↓reduceIte]
        have h : a ≤ t := Nat.not_lt.mp cross
        simpa [a, cross, Nat.add_assoc, Nat.add_comm 1] using step h

def gridCount (d : Nat) (p : Nat → Bool) := (List.range d).countP p

private theorem within_grid_count {d lo hi : Nat} :
    gridCount d (fun q => decide (lo ≤ q ∧ q < hi)) = min d hi - min d lo := by
  induction d with
  | zero => simp [gridCount]
  | succ n ih =>
    unfold gridCount at *
    rw [List.range_succ, List.countP_append, ih, List.countP_singleton]
    by_cases h : lo ≤ n ∧ n < hi
    · have q : decide (lo ≤ n ∧ n < hi) = true := decide_eq_true h
      rw [q, ite_eq_left rfl]
      omega
    · rw [ite_eq_right (show decide (lo ≤ n ∧ n < hi) ≠ true from fun x => h (of_decide_eq_true x))]
      omega

private theorem gridCount_le {d : Nat} {p q : Nat → Bool}
    (h : ∀ n, n < d → p n = true → q n = true) : gridCount d p ≤ gridCount d q := by
  unfold gridCount
  apply List.countP_mono_left
  intro n hn hp
  exact h n (List.mem_range.mp hn) hp

-- A raw tick contributes to one selected branch unless rounding moves
-- its threshold into one of the two endpoint bands. This theorem counts
-- the two bands without enumerating ticks or assuming IID.
theorem rounded_grid_error {d s a b el eu : Nat} (nonempty : 0 < s)
    (order : a ≤ b) (withinTotal : b ≤ d*s) (actual : Nat → Bool)
    (inside : ∀ q, q < d → a + el ≤ q*s → q*s + eu < b → actual q = true)
    (outside : ∀ q, q < d → actual q = true → a ≤ q*s + el ∧ q*s < b + eu) :
    let count := gridCount d actual
    count * s < b - a + el + eu + s ∧ b - a < count * s + el + eu + s := by
  let low := CDF.ceilDiv (a+el) s
  let high := CDF.ceilDiv (b-eu) s
  let outerLo := CDF.ceilDiv (a-el) s
  let outerHi := CDF.ceilDiv (b+eu) s
  have lowerCount : min d high - min d low ≤ gridCount d actual := by
    rw [← within_grid_count]
    apply gridCount_le
    intro q qRange ok
    have h : low ≤ q ∧ q < high := of_decide_eq_true ok
    have lo : a+el ≤ q*s := by
      have n : ¬ q < low := by omega
      exact Nat.not_lt.mp (fun x => n ((CDF.tick_lt_ceil nonempty).mpr x))
    have hi := (CDF.tick_lt_ceil (n := b-eu) nonempty).mp h.2
    exact inside q qRange lo (by omega)
  have upperCount : gridCount d actual ≤ min d outerHi - min d outerLo := by
    rw [← within_grid_count]
    apply gridCount_le
    intro q qRange yes
    have h := outside q qRange yes
    apply decide_eq_true
    refine ⟨?_, (CDF.tick_lt_ceil nonempty).mpr h.2⟩
    exact Nat.not_lt.mp (fun n => by have bad := (CDF.tick_lt_ceil nonempty).mp n; omega)
  have belowTotal (x : Nat) (h : x ≤ d*s) : CDF.ceilDiv x s ≤ d :=
    Nat.not_lt.mp (fun l => (Nat.not_lt_of_ge h) ((CDF.tick_lt_ceil nonempty).mp l))
  have hiRange : high ≤ d := belowTotal (b-eu) (by omega)
  have outRange : outerLo ≤ d := belowTotal (a-el) (by omega)
  have countLower := Nat.mul_le_mul_right s lowerCount
  have countUpper := Nat.mul_le_mul_right s upperCount
  simp only [Nat.sub_mul, Nat.min_eq_right hiRange] at countLower
  simp only [Nat.sub_mul, Nat.min_eq_right outRange] at countUpper
  obtain ⟨highLo, _⟩ := CDF.ceil_grid_error (x := b-eu) nonempty
  obtain ⟨_, lowHi⟩ := CDF.ceil_grid_error (x := a+el) nonempty
  obtain ⟨outerLoLo, _⟩ := CDF.ceil_grid_error (x := a-el) nonempty
  obtain ⟨_, outerHiHi⟩ := CDF.ceil_grid_error (x := b+eu) nonempty
  have clampLow : min d low * s ≤ low * s :=
    Nat.mul_le_mul_right s (Nat.min_le_right ..)
  have clampHi : min d outerHi * s ≤ outerHi * s :=
    Nat.mul_le_mul_right s (Nat.min_le_right ..)
  dsimp [low, high, outerLo, outerHi] at *
  omega


private theorem distance_triangle (a b c : Nat) :
    distance a c ≤ distance a b + distance b c := by
  unfold distance
  omega

private theorem distance_mul_right (a b c : Nat) :
    distance (a*c) (b*c) = distance a b * c := by
  unfold distance
  rw [Nat.add_mul, Nat.sub_mul, Nat.sub_mul]

private theorem distance_mul_left (a b c : Nat) :
    distance (a*b) (a*c) = a*distance b c := by
  rw [Nat.mul_comm a b, Nat.mul_comm a c, distance_mul_right, Nat.mul_comm]

-- The pair is (weight fed to the machine, mathematically exact weight).
-- For an RN fused square-add the weight is the exact square itself.
-- A low-level multiply or a flush can instead use a certified weight error.
def foldBudget (round stepRadius : Nat → Nat) : List (Nat × Nat) → Nat → Nat
  | [], _ => 0
  | (stored, trueWeight) :: tail, old =>
    distance stored trueWeight + stepRadius (old+stored) +
      foldBudget round stepRadius tail (addWeight round old stored)

def foldInputs (round : Nat → Nat) : List (Nat × Nat) → Nat → List Nat
  | [], _ => []
  | (stored, _) :: tail, acc => (acc + stored) ::
      foldInputs round tail (addWeight round acc stored)

theorem accumulation_error (round stepRadius : Nat → Nat)
    (weights : List (Nat × Nat)) (running exactRunning : Nat)
    (localBound : ∀ x ∈ foldInputs round weights running, distance (round x) x ≤ stepRadius x) :
    let result := (weights.map Prod.fst).foldl (addWeight round) running
    distance result (exactRunning + (weights.map Prod.snd).sum) ≤
      distance running exactRunning + foldBudget round stepRadius weights running := by
  induction weights generalizing running exactRunning with
  | nil => simp [foldBudget]
  | cons pair tail ih =>
    obtain ⟨stored, truth⟩ := pair
    have inputDifference : distance (running + stored) (exactRunning + truth) ≤
        distance running exactRunning + distance stored truth := by unfold distance; omega
    have next := distance_triangle (round (running+stored)) (running+stored) (exactRunning+truth)
    have err := localBound (running+stored) (by simp [foldInputs])
    have step : distance (addWeight round running stored) (exactRunning+truth) ≤
          distance running exactRunning + distance stored truth + stepRadius (running+stored) := by
      unfold addWeight
      omega
    have suffix := ih (addWeight round running stored) (exactRunning + truth)
      (fun x hx => localBound x (by simp [foldInputs, hx]))
    simp only [List.map_cons, List.foldl_cons, List.sum_cons, foldBudget]
    rw [← Nat.add_assoc]
    dsimp only at suffix
    omega

def rngSize : Nat := 2^32

-- high*2^-24 + low*2^-32 uses exact small-integer conversions before
-- the fused accumulation. In tick units the unrounded sum is raw.
def wordDraw (raw : Nat) := (raw / 256) * 256 + raw % 256

theorem wordDraw_exact (raw : Nat) : wordDraw raw = raw := by
  unfold wordDraw
  rw [Nat.mul_comm]
  exact Nat.div_add_mod ..

def draw (roundTick : Nat → Nat) (raw : Nat) :=
  min (rngSize - 256) (roundTick (wordDraw raw))

-- The floor-aligned multiple of 256 is a representable binary32 draw
-- throughout the domain. Nearest rounding is no farther away than it.
theorem raw_draw_error (roundTick : Nat → Nat) (raw : Nat) (domain : raw < rngSize)
    (nearest : distance (roundTick raw) raw ≤ distance (raw / 256 * 256) raw) :
    distance (draw roundTick raw) raw ≤ 256 ∧ draw roundTick raw < rngSize := by
  unfold draw distance at *
  rw [wordDraw_exact]
  have lower := Nat.div_mul_le_self raw 256
  have rem := Nat.mod_lt raw (show 0 < 256 by decide)
  have reconstruct := wordDraw_exact raw
  unfold wordDraw at reconstruct
  unfold rngSize at *
  omega

-- Multiplication is performed once at the rounded draw and machine
-- total. All three error sources have the same units after scaling by d.
theorem threshold_error {stored exactSum q ticks computed mulError eTotal eDraw d : Nat}
    (drawRange : ticks ≤ d) (drawError : distance ticks q ≤ eDraw)
    (massError : distance stored exactSum ≤ eTotal)
    (mulRound : distance (d*computed) (ticks*stored) ≤ mulError) :
    distance (d*computed) (q*exactSum) ≤ mulError + d*eTotal + eDraw*exactSum := by
  have ha := distance_triangle (d*computed) (ticks*stored) (q*exactSum)
  have hb := distance_triangle (ticks*stored) (ticks*exactSum) (q*exactSum)
  rw [distance_mul_left, distance_mul_right] at hb
  have tm := Nat.mul_le_mul drawRange massError
  have dr := Nat.mul_le_mul_right exactSum drawError
  omega

theorem probability_error {round : Nat → Nat} (law : MassRound round)
    (pre : List Nat) (bin : Nat) (post : List Nat) (threshold : Nat → Nat)
    (d s exactPrefix exactBin tErr preErr upperErr : Nat)
    (valid : 0 < s) (sized : exactPrefix + exactBin ≤ s)
    (roundedThreshold : ∀ q, q < d → distance (d * threshold q) (q*s) ≤ tErr)
    (roundedPre : distance (d * mass round pre) (d*exactPrefix) ≤ preErr)
    (roundedUpper : distance (d * mass round (pre ++ [bin])) (d*(exactPrefix+exactBin)) ≤ upperErr) :
    let chooses := fun tick => decide
      (scan round (threshold tick) 0 0 (pre ++ bin :: post) = some pre.length)
    let count := gridCount d chooses
    count*s < d*exactBin + (tErr+preErr) + (tErr+upperErr) + s ∧
      d*exactBin < count*s + (tErr+preErr) + (tErr+upperErr) + s := by
  dsimp only
  let a := d*exactPrefix
  let b := d*(exactPrefix+exactBin)
  have ao : a ≤ b := Nat.mul_le_mul_left _ (Nat.le_add_right _ _)
  have bo : b ≤ d*s := Nat.mul_le_mul_left _ sized
  have diff : b-a = d*exactBin := by
    dsimp [a,b]
    rw [Nat.mul_add, Nat.add_sub_cancel_left]
  have bound {q : Nat} :
      scan round (threshold q) 0 0 (pre ++ bin :: post) = some pre.length ↔
      mass round pre ≤ threshold q ∧ threshold q < mass round (pre ++ [bin]) := by
    have h := scan_interval law pre bin post (threshold q) 0 0 (law.tinyZero _ (by decide)) (Nat.zero_le _)
    simpa [mass, List.foldl_append, Nat.zero_add] using h
  have hPos : 0 < d ∨ d = 0 := by omega
  rcases hPos with ⟨dp⟩ | rfl
  · have hs := rounded_grid_error valid ao bo
      (fun tick => decide (scan round (threshold tick) 0 0 (pre ++ bin :: post) = some pre.length))
      (el := tErr+preErr) (eu := tErr+upperErr)
    rw [diff] at hs
    refine hs ?_ ?_
    · intro q qRange lower upper
      apply decide_eq_true (bound.mpr ?_)
      have h := roundedThreshold q qRange
      unfold distance at h roundedPre roundedUpper
      refine ⟨?_, ?_⟩
      · apply Nat.le_of_mul_le_mul_left _ dp
        dsimp [a] at lower
        omega
      · apply Nat.lt_of_mul_lt_mul_left (a := d)
        dsimp [b] at upper
        omega
    · intro q qRange h
      obtain ⟨lower, upper⟩ := bound.mp (of_decide_eq_true h)
      have tl := Nat.mul_le_mul_left d lower
      have tu := Nat.mul_lt_mul_of_pos_left upper dp
      have h := roundedThreshold q qRange
      dsimp [a,b]
      unfold distance at h roundedPre roundedUpper
      omega
  · simp [gridCount]; omega

-- The measured outcome statement with a local rounding certificate.
-- Pair each actually stored bin with the exact Born mass of that same
-- partition. The FMA recurrence is covered by the same accumulation
-- lemma; this theorem then composes between-bin prefixes and threshold.
theorem measured_branch_error (round tickRound productRound addRadius : Nat → Nat)
    (law : MassRound round) (pre post : List (Nat × Nat)) (branch : Nat × Nat)
    (mulRadius : Nat)
    (valid : 0 < ((pre ++ branch :: post).map Prod.snd).sum)
    (gridRound : ∀ q, q < rngSize →
      distance (tickRound q) q ≤ distance (q / 256 * 256) q)
    (addRounded : ∀ xs : List (Nat × Nat), xs <+: (pre ++ branch :: post) →
      ∀ x ∈ foldInputs round xs 0, distance (round x) x ≤ addRadius x)
    (productRounded : ∀ q, q < rngSize →
      let full := mass round ((pre ++ branch :: post).map Prod.fst)
      let input := draw tickRound q * full
      distance (rngSize * productRound input) input ≤ mulRadius) :
    let realTotal := ((pre ++ branch :: post).map Prod.snd).sum
    let machineTotal := mass round ((pre ++ branch :: post).map Prod.fst)
    let generates := fun q => productRound (draw tickRound q * machineTotal)
    let chooses := fun q => decide (scan round (generates q) 0 0
      ((pre ++ branch :: post).map Prod.fst) = some pre.length)
    let count := gridCount rngSize chooses
    let thresholdRadius := mulRadius + rngSize * foldBudget round addRadius (pre ++ branch :: post) 0 +
      256 * realTotal
    let radius := 2 * thresholdRadius + rngSize * (foldBudget round addRadius pre 0 +
      foldBudget round addRadius (pre ++ [branch]) 0) + realTotal
    count * realTotal < rngSize * branch.2 + radius ∧
      rngSize * branch.2 < count * realTotal + radius := by
  let all := pre ++ branch :: post
  have beforeIsPrefix : pre <+: all := ⟨branch :: post, rfl⟩
  have thru : pre ++ [branch] <+: all := ⟨post, by simp [all]⟩
  have width : (pre.map Prod.snd).sum + branch.2 ≤ (all.map Prod.snd).sum := by
    simp only [all, List.map_append, List.map_cons, List.sum_append, List.sum_cons]
    omega
  have a1 := accumulation_error round addRadius all 0 0
    (addRounded all ⟨[], by simp [all]⟩)
  have p1 := accumulation_error round addRadius pre 0 0 (addRounded pre beforeIsPrefix)
  have p2 := accumulation_error round addRadius (pre ++ [branch]) 0 0 (addRounded _ thru)
  have allWithin : distance (mass round (all.map Prod.fst)) (all.map Prod.snd).sum ≤
      foldBudget round addRadius all 0 := by
    simpa [mass, distance] using a1
  have beforeWithin : distance (mass round (pre.map Prod.fst)) (pre.map Prod.snd).sum ≤
      foldBudget round addRadius pre 0 := by simpa [mass, distance] using p1
  have afterWithin : distance (mass round ((pre.map Prod.fst) ++ [branch.1]))
      ((pre.map Prod.snd).sum + branch.2) ≤
        foldBudget round addRadius (pre ++ [branch]) 0 := by simpa [mass, distance] using p2
  have threshold (q : Nat) (qRange : q < rngSize) :=
    threshold_error (Nat.le_of_lt (raw_draw_error _ q qRange (gridRound q qRange)).2)
      (raw_draw_error _ q qRange (gridRound q qRange)).1 allWithin (productRounded q qRange)
  have hp := probability_error law (pre.map Prod.fst) branch.1 (post.map Prod.fst)
    (fun q => productRound (draw tickRound q * mass round (all.map Prod.fst))) rngSize
    (all.map Prod.snd).sum (pre.map Prod.snd).sum branch.2
    (mulRadius + rngSize * foldBudget round addRadius all 0 + 256 * (all.map Prod.snd).sum)
    (rngSize * foldBudget round addRadius pre 0) (rngSize * foldBudget round addRadius (pre ++ [branch]) 0)
    valid width threshold
    (by rw [distance_mul_left]; exact Nat.mul_le_mul_left _ beforeWithin)
    (by rw [distance_mul_left]; exact Nat.mul_le_mul_left _ afterWithin)
  simp only [List.length_map, ← List.map_cons, ← List.map_append] at hp
  dsimp only
  simp only [Nat.mul_add]
  dsimp [all] at hp
  obtain ⟨lower, upper⟩ := hp
  exact ⟨by omega, by omega⟩


-- Pigeonhole on the finite raw grid; Lean does not evaluate this list.
theorem gridMapPerm {d : Nat} (f : Nat → Nat)
    (into : ∀ n, n < d → f n < d)
    (inj : ∀ a b, a < d → b < d → f a = f b → a = b) :
    ((List.range d).map f).Perm (List.range d) := by
  have nd : ((List.range d).map f).Nodup := by
    unfold List.Nodup
    rw [List.pairwise_map]
    exact List.nodup_range.imp_of_mem (fun hl hr ne eq =>
      ne (inj _ _ (List.mem_range.mp hl) (List.mem_range.mp hr) eq))
  have sub : (List.range d).map f ⊆ List.range d := by
    intro n hn
    obtain ⟨q, qRange, rfl⟩ := List.mem_map.mp hn
    exact List.mem_range.mpr (into q (List.mem_range.mp qRange))
  apply (List.perm_ext_iff_of_nodup nd List.nodup_range).2
  intro n
  constructor
  · exact fun h => sub h
  · intro hn
    by_cases h : n ∈ (List.range d).map f
    · exact h
    · exfalso
      have sub' : (List.range d).map f ⊆ (List.range d).erase n := by
        intro x hx
        have ne : x ≠ n := by
          rintro rfl
          exact h hx
        exact (List.mem_erase_of_ne ne).2 (sub hx)
      have shorter := nd.length_le_of_subset sub'
      rw [List.length_erase_of_mem hn, List.length_map, List.length_range] at shorter
      have pos := List.mem_range.mp hn
      omega

theorem gridCount_reindex {d : Nat} (raw : Nat → Nat) (hit : Nat → Bool)
    (into : ∀ n, n < d → raw n < d)
    (inj : ∀ a b, a < d → b < d → raw a = raw b → a = b) :
    gridCount d (fun q => hit (raw q)) = gridCount d hit := by
  unfold gridCount
  change (List.range d).countP (hit ∘ raw) = _
  rw [← List.countP_map]
  exact (gridMapPerm raw into inj).countP_eq hit

#print axioms measured_branch_error
#print axioms gridCount_reindex

end MidSamplingLaw
