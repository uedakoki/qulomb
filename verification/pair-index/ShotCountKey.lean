import Init.Data.Nat.Bitwise.Lemmas

-- SOURCE EXTRACTOR

def positional : List Nat → Nat
  | [] => 0
  | x :: xs => x + 2 ^ 64 * positional xs

theorem concat_eq_add (limb acc s : Nat) (h : acc < 2 ^ s) :
    acc ||| (limb <<< s) = 2 ^ s * limb + acc := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_two_pow_mul_add _ h]
  by_cases hj : j < s
  · simp [hj, Nat.not_le_of_gt hj]
  · have hs : s ≤ j := Nat.le_of_not_gt hj
    simp [hj, hs, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) hs))]

theorem decode_inductive (xs : List Nat) (hw : ∀ x ∈ xs, x < 2 ^ 64)
    (i acc : Nat) (ha : acc < 2 ^ (64 * i)) :
    sourceKey i acc xs = 2 ^ (64 * i) * positional xs + acc := by
  induction xs generalizing i acc with
  | nil => simp [sourceKey, positional]
  | cons x xs ih =>
    have hx := hw x (by simp)
    have hrs : ∀ y ∈ xs, y < 2 ^ 64 := fun y hy => hw y (by simp [hy])
    have hn : 64 * (i + 1) = 64 * i + 64 := by omega
    have hb : 2 ^ (64 * i) * x + acc < 2 ^ (64 * (i + 1)) := by
      rw [hn, Nat.pow_add]
      have hp : 2 ^ (64 * i) * (x + 1) ≤ 2 ^ (64 * i) * 2 ^ 64 :=
        Nat.mul_le_mul_left _ (Nat.succ_le_of_lt hx)
      rw [Nat.mul_add, Nat.mul_one] at hp
      omega
    rw [sourceKey, concat_eq_add x acc (64 * i) ha, ih hrs _ _ hb, positional, hn, Nat.pow_add,
      Nat.mul_assoc, Nat.mul_add]
    omega

theorem python_count_key_eq_positional (xs : List Nat) (hw : ∀ x ∈ xs, x < 2 ^ 64) :
    sourceKey 0 0 xs = positional xs := by
  simpa using decode_inductive xs hw 0 0 (by decide)

theorem positional_inj_of_same_width
    (xs ys : List Nat) (hlen : xs.length = ys.length)
    (hx : ∀ x ∈ xs, x < 2 ^ 64) (hy : ∀ y ∈ ys, y < 2 ^ 64)
    (hval : positional xs = positional ys) : xs = ys := by
  induction xs generalizing ys with
  | nil => simpa using hlen.symm
  | cons x xs ih =>
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      have hx' := hx x (by simp)
      have hy' := hy y (by simp)
      have hxy : x = y := by
        have hh := congrArg (· % (2 ^ 64 : Nat)) hval
        simpa [positional, Nat.add_mod, Nat.mod_eq_of_lt hx', Nat.mod_eq_of_lt hy'] using hh
      have ht : positional xs = positional ys := by
        have hh := congrArg (· / (2 ^ 64 : Nat)) hval
        simpa only [positional, Nat.add_comm x, Nat.add_comm y, Nat.mul_add_div (Nat.two_pow_pos 64),
          Nat.div_eq_of_lt hx', Nat.div_eq_of_lt hy', Nat.add_zero] using hh
      have he := ih ys (by simpa using hlen)
        (fun w hw => hx w (by simp [hw])) (fun w hw => hy w (by simp [hw])) ht
      simp [hxy, he]

theorem python_count_key_injective_of_same_width
    (xs ys : List Nat) (hlen : xs.length = ys.length)
    (hx : ∀ x ∈ xs, x < 2 ^ 64) (hy : ∀ y ∈ ys, y < 2 ^ 64)
    (hval : sourceKey 0 0 xs = sourceKey 0 0 ys) : xs = ys := by
  apply positional_inj_of_same_width xs ys hlen hx hy
  simpa only [python_count_key_eq_positional xs hx, python_count_key_eq_positional ys hy] using hval

#print axioms python_count_key_eq_positional
#print axioms python_count_key_injective_of_same_width

theorem positional_testBit
    (xs : List Nat) (hw : ∀ x ∈ xs, x < 2 ^ 64)
    (i j : Nat) (hi : i < xs.length) (hj : j < 64) :
    (positional xs).testBit (64 * i + j) = xs[i].testBit j := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x xs ih =>
    have hx := hw x (by simp)
    have hrs : ∀ y ∈ xs, y < 2 ^ 64 := fun y hy => hw y (by simp [hy])
    rw [positional, Nat.add_comm x, Nat.testBit_two_pow_mul_add _ hx]
    cases i with
    | zero => simp [hj]
    | succ i =>
      have h1 : ¬ 64 * (i + 1) + j < 64 := by omega
      have h2 : 64 * (i + 1) + j - 64 = 64 * i + j := by omega
      simpa only [h1, ite_false, h2, List.getElem_cons_succ] using ih hrs i (by simpa using hi)

theorem python_count_key_testBit
    (xs : List Nat) (hw : ∀ x ∈ xs, x < 2 ^ 64)
    (i j : Nat) (hi : i < xs.length) (hj : j < 64) :
    (sourceKey 0 0 xs).testBit (64 * i + j) = xs[i].testBit j := by
  rw [python_count_key_eq_positional xs hw, positional_testBit xs hw i j hi hj]

#print axioms python_count_key_testBit

namespace ShotHistogram

variable {K : Type} [DecidableEq K]

/-- Lookup treats absent keys as zero; entries represent only nonzero counts. -/
def lookup (key : K) : List (K × Nat) → Nat
  | [] => 0
  | (candidate, count) :: tail => if candidate = key then count else lookup key tail

/-- Ordered rows: only the matching row's count changes, or a new row is appended. -/
def record (shot : K) : List (K × Nat) → List (K × Nat)
  | [] => [(shot, 1)]
  | (candidate, count) :: tail =>
      if candidate = shot then (candidate, count + 1) :: tail
      else (candidate, count) :: record shot tail

theorem lookup_record (shot query : K) (rows : List (K × Nat)) :
    lookup query (record shot rows) = lookup query rows + if shot = query then 1 else 0 := by
  induction rows with
  | nil => simp [lookup, record]
  | cons pair rows ih =>
      obtain ⟨head, count⟩ := pair
      by_cases hs : head = shot
      · subst shot
        by_cases hq : head = query <;> simp [lookup, record, hq]
      · by_cases hq : head = query
        · subst query
          simp [lookup, record, hs, Ne.symm hs]
        · rw [record, ite_eq_right hs, lookup, ite_eq_right hq, lookup, ite_eq_right hq, ih]

theorem total_record (shot : K) (rows : List (K × Nat)) :
    ((record shot rows).map Prod.snd).sum = (rows.map Prod.snd).sum + 1 := by
  induction rows with
  | nil => rfl
  | cons pair rows ih =>
      obtain ⟨head, count⟩ := pair
      by_cases hs : head = shot <;> simp [record, hs, ih] <;> omega

theorem record_has_key (shot q : K) (rows : List (K × Nat)) :
    q ∈ (record shot rows).map Prod.fst ↔ q = shot ∨ q ∈ rows.map Prod.fst := by
  induction rows with
  | nil => simp [record]
  | cons pair rows ih =>
      obtain ⟨head, count⟩ := pair
      by_cases hs : head = shot
      · subst shot; simp [record]
      · simp [record, hs, ih, or_left_comm]

theorem record_unique (shot : K) (rows : List (K × Nat))
    (unique : (rows.map Prod.fst).Nodup) : ((record shot rows).map Prod.fst).Nodup := by
  induction rows with
  | nil => simp [record]
  | cons pair rows ih =>
      obtain ⟨head, count⟩ := pair
      by_cases hs : head = shot
      · simpa [record, hs] using unique
      · simp only [List.map_cons, List.nodup_cons] at unique
        simpa [record, hs, record_has_key, unique.1] using ih unique.2

theorem record_preserves_positive (shot : K) (rows : List (K × Nat))
    (p : ∀ row ∈ rows, 0 < row.2) : ∀ row ∈ record shot rows, 0 < row.2 := by
  induction rows with
  | nil => simp [record]
  | cons pair rows ih =>
      obtain ⟨head, count⟩ := pair
      intro row hr
      rw [record] at hr
      split at hr
      · rcases List.mem_cons.mp hr with rfl | hr
        · simp
        · exact p row (List.mem_cons_of_mem _ hr)
      · rcases List.mem_cons.mp hr with rfl | hr
        · exact p _ (by simp)
        · exact ih (fun c hc => p c (List.mem_cons_of_mem _ hc)) row hr

def aggregate (shots : List K) : List (K × Nat) :=
  shots.foldl (fun rows shot => record shot rows) []

theorem count_shots (query : K) (shots : List K) :
    lookup query (aggregate shots) = (shots.filter (· = query)).length := by
  have fold (rows : List (K × Nat)) (xs : List K) :
      lookup query (xs.foldl (fun rows shot => record shot rows) rows) =
        lookup query rows + (xs.filter (· = query)).length := by
    induction xs generalizing rows with
    | nil => simp
    | cons shot xs ih =>
      rw [List.foldl_cons, ih, lookup_record]
      by_cases h : shot = query <;> simp [h] <;> omega
  simpa [aggregate, lookup] using fold [] shots

theorem all_shots (shots : List K) : ((aggregate shots).map Prod.snd).sum = shots.length := by
  have fold (rows : List (K × Nat)) (xs : List K) :
      ((xs.foldl (fun rows shot => record shot rows) rows).map Prod.snd).sum =
        (rows.map Prod.snd).sum + xs.length := by
    induction xs generalizing rows with
    | nil => simp
    | cons shot xs ih => rw [List.foldl_cons, ih, total_record]; simp; omega
  simpa [aggregate] using fold [] shots

#print axioms count_shots
#print axioms record_unique
#print axioms all_shots

theorem aggregate_unique (shots : List K) : ((aggregate shots).map Prod.fst).Nodup := by
  have fold (rows : List (K × Nat)) (xs : List K) (h : (rows.map Prod.fst).Nodup) :
      ((xs.foldl (fun rows shot => record shot rows) rows).map Prod.fst).Nodup := by
    induction xs generalizing rows with
    | nil => exact h
    | cons shot xs ih => exact ih _ (record_unique shot rows h)
  exact fold [] shots (by simp)

theorem aggregate_valid_keys (p : K → Prop) (shots : List K) (hs : ∀ key ∈ shots, p key) :
    ∀ key ∈ (aggregate shots).map Prod.fst, p key := by
  have fold (rows : List (K × Nat)) (xs : List K) (h : ∀ key ∈ rows.map Prod.fst, p key)
      (hl : ∀ key ∈ xs, p key) :
      ∀ key ∈ (xs.foldl (fun rows shot => record shot rows) rows).map Prod.fst, p key := by
    induction xs generalizing rows with
    | nil => exact h
    | cons shot xs ih =>
      apply ih _ _ (fun key hk => hl key (List.mem_cons_of_mem _ hk))
      intro key hk
      rcases (record_has_key shot key rows).mp hk with rfl | hm
      · exact hl key (by simp)
      · exact h key hm
  exact fold [] shots (by simp) hs

#print axioms aggregate_unique
#print axioms aggregate_valid_keys

end ShotHistogram

-- The common width and digit bound are premises supplied by the row producer.
theorem python_histogram_keys_unique
    (shots : List (List Nat)) (width : Nat)
    (valid : ∀ key ∈ shots, key.length = width ∧ ∀ limb ∈ key, limb < 2 ^ 64) :
    (((ShotHistogram.aggregate shots).map Prod.fst).map (sourceKey 0 0)).Nodup := by
  let rows := (ShotHistogram.aggregate shots).map Prod.fst
  have stored (key : List Nat) (hk : key ∈ rows) :
      key.length = width ∧ ∀ limb ∈ key, limb < 2 ^ 64 :=
    ShotHistogram.aggregate_valid_keys _ shots valid key hk
  rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
  have unique : List.Pairwise (fun x y => x ≠ y) rows :=
    List.nodup_iff_pairwise_ne.mp (ShotHistogram.aggregate_unique shots)
  apply List.Pairwise.imp_of_mem _ unique
  intro a b ha hb hne hkey
  exact hne (python_count_key_injective_of_same_width a b
    ((stored a ha).1.trans (stored b hb).1.symm) (stored a ha).2 (stored b hb).2 hkey)

#print axioms python_histogram_keys_unique

namespace ShotInput

theorem normalize_result_iff (lo hi i : Int) (v : Option Int) :
    normalize v lo hi = .ok i ↔ v = some i ∧ lo ≤ i ∧ i ≤ hi := by
  cases v with
  | none => simp [normalize]
  | some a =>
    simp only [normalize]
    split <;> simp_all <;> omega

theorem handoff_values_iff (ssizeMax : Int) (shots : Option Int) (seed : Option (Option Int))
      (s : Int) (r : Option Int) :
    handoff ssizeMax shots seed = .ok (s, r) ↔
      (shots = some s ∧ 0 ≤ s ∧ s ≤ ssizeMax) ∧
      (seed = none ∧ r = none ∨ ∃ n : Int, seed = some (some n) ∧ r = some n ∧ 0 ≤ n ∧ n < 2 ^ 64) := by
  unfold handoff
  cases hs : normalize shots 0 ssizeMax with
  | error e =>
    have hn : ¬(shots = some s ∧ 0 ≤ s ∧ s ≤ ssizeMax) := by
      intro hv
      rw [← normalize_result_iff, hs] at hv
      contradiction
    simp [hn]
  | ok a =>
    have ha := (normalize_result_iff ..).mp hs
    cases seed with
    | none => cases r <;> simp [ha.1, Prod.ext_iff] <;> grind
    | some v =>
      cases v with
      | none => simp [normalize]
      | some b =>
        simp [normalize]
        by_cases hb : b < 0 ∨ b > 18446744073709551615
        · simp [hb]
          omega
        · cases r <;> simp [hb, ha.1, Prod.ext_iff] <;> grind

#print axioms normalize_result_iff
#print axioms handoff_values_iff
end ShotInput
