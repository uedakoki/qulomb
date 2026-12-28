namespace FrameRows

structure Row where
  key : Nat
  count : Nat

structure Summary where
  previous : Option Nat := none
  total : Nat := 0
  maxCount : Nat := 0

inductive Fault
  | zero | order | range | overflow
  deriving DecidableEq

def acceptedAfter (previous : Option Nat) (key : Nat) : Prop :=
  previous.isNone ∨ ∃ p, previous = some p ∧ p < key

def step (states limit : Nat) (s : Summary) (r : Row) : Except Fault Summary :=
  if r.count = 0 then .error .zero
  else if s.previous.any (fun p => r.key ≤ p) then .error .order
  else if states ≤ r.key then .error .range
  else if limit ≤ s.total+r.count then .error .overflow
  else .ok ⟨some r.key, s.total+r.count, max s.maxCount r.count⟩

def scan (states limit : Nat) (seed : Summary) : List Row → Except Fault Summary
  | [] => .ok seed
  | row :: rest =>
    match step states limit seed row with
    | .error e => .error e
    | .ok s => scan states limit s rest

def expectedPrevious (prior : Option Nat) (rows : List Row) : Option Nat :=
  rows.foldl (fun _ r => some r.key) prior

def mass (rows : List Row) : Nat := (rows.map Row.count).sum

def legal (states : Nat) (prior : Option Nat) (rows : List Row) : Prop :=
  (∀ r ∈ rows, 0 < r.count ∧ r.key < states ∧ acceptedAfter prior r.key) ∧
  rows.Pairwise (fun a b => a.key < b.key)

theorem previousCons (prior : Option Nat) (r : Row) (rs : List Row) :
    expectedPrevious prior (r::rs) = expectedPrevious (some r.key) rs := by
  rfl

private theorem acceptedAfter_trans (p : Option Nat) (a b : Nat) (ha : acceptedAfter p a) (ab : a < b) :
      acceptedAfter p b := by
    cases p <;> simp [acceptedAfter] at *; omega

private theorem legalCons (states : Nat) (seed : Summary) (r : Row) (rs : List Row) :
    legal states seed.previous (r :: rs) ↔
      0 < r.count ∧ r.key < states ∧ acceptedAfter seed.previous r.key ∧
      legal states (some r.key) rs := by
  simp only [legal, List.mem_cons, forall_eq_or_imp, List.pairwise_cons]
  constructor
  · intro h
    exact ⟨h.1.1.1, h.1.1.2.1, h.1.1.2.2,
      fun x hx => ⟨(h.1.2 x hx).1, (h.1.2 x hx).2.1,
        (by simpa [acceptedAfter] using h.2.1 x hx)⟩, h.2.2⟩
  · rintro ⟨hp, hi, hk, tail, pair⟩
    have order : ∀ b ∈ rs, r.key < b.key := fun b h => by
      simpa [acceptedAfter] using (tail b h).2.2
    exact ⟨⟨⟨hp, hi, hk⟩, fun b h =>
      ⟨(tail b h).1, (tail b h).2.1, acceptedAfter_trans _ _ _ hk (order b h)⟩⟩, order, pair⟩

theorem scan_spec {states limit : Nat} {seed final : Summary} {rows : List Row}
    (validSeed : seed.total < limit) :
    scan states limit seed rows = .ok final ↔
    legal states seed.previous rows ∧ seed.total+mass rows < limit ∧
      final = ⟨expectedPrevious seed.previous rows, seed.total+mass rows,
        rows.foldl (fun acc r => max acc r.count) seed.maxCount⟩ := by
  induction rows generalizing seed with
  | nil => simp [scan, legal, mass, expectedPrevious, validSeed]; constructor <;> intro h <;> cases h <;> rfl
  | cons r rs ih =>
    have prev (p : Option Nat) (k : Nat) :
        p.any (fun prior => k ≤ prior) = false ↔ acceptedAfter p k := by
      cases p <;> simp [acceptedAfter]
    by_cases hzero : r.count = 0
    · simp [scan, step, hzero, legalCons]
    by_cases horder : seed.previous.any (fun prior => r.key ≤ prior) = true
    · have no : ¬ acceptedAfter seed.previous r.key := by
        intro h
        have hf := (prev _ _).mpr h
        simp_all
      simp [scan, step, hzero, horder, legalCons, no]
    have ha : acceptedAfter seed.previous r.key := (prev _ _).mp (Bool.eq_false_iff.mpr horder)
    by_cases hrange : states ≤ r.key
    · have nx : ¬ r.key < states := by omega
      simp [scan, step, hzero, horder, hrange, legalCons, nx]
    by_cases hover : limit ≤ seed.total+r.count
    · have tooMany : ¬ seed.total+mass (r::rs) < limit := by
        simp [mass]
        omega
      simp [scan, step, hzero, horder, hrange, hover, legalCons, tooMany]
    have hp' : 0 < r.count := by omega
    have hrange' : r.key < states := by omega
    have seed' : seed.total + r.count < limit := by omega
    simp [scan, step, hzero, horder, hrange, hover, ih (seed := ⟨some r.key, seed.total+r.count, max seed.maxCount r.count⟩) seed', legalCons, hp', hrange', ha,
      expectedPrevious, mass, Nat.add_assoc]


-- Strict order means the last decoded index, or zero for an empty table,
-- is sufficient to choose the canonical index width. Count width still
-- uses the maximum over all counts, not the last count.
theorem last_is_max {states : Nat} {seed : Summary} {rows : List Row}
    (ok : legal states seed.previous rows) :
    (expectedPrevious seed.previous rows).getD 0 =
      rows.foldl (fun acc r => max acc r.key) (seed.previous.getD 0) := by
  induction rows generalizing seed with
  | nil => rfl
  | cons row rs ih =>
    obtain ⟨_, _, order, tail⟩ := (legalCons states seed row rs).mp ok
    have monotone : seed.previous.getD 0 ≤ row.key := by
      cases h : seed.previous with
      | none => simp
      | some last =>
        simp [acceptedAfter, h] at order
        simpa only [h, Option.getD_some] using Nat.le_of_lt order
    rw [previousCons, List.foldl_cons, Nat.max_eq_right monotone]
    exact ih (seed := {previous := some row.key}) tail

theorem row_in_table (row entries indexWidth countWidth : Nat) (h : row < entries) :
    32 + row*(indexWidth+countWidth) + indexWidth + countWidth ≤
      32 + entries*(indexWidth+countWidth) := by
  have it := Nat.mul_le_mul_right (indexWidth+countWidth) (Nat.succ_le_of_lt h)
  rw [Nat.succ_mul] at it
  omega

-- The dense bridge starts at zero and writes the already-validated rows.
-- The adapter drops exactly those zero slots. Representability of count as a
-- u32 and index as a host offset is checked before each actual assignment.
def store (rows : List Row) (query acc : Nat) : Nat :=
  rows.foldl (fun slot row => if row.key = query then row.count else slot) acc

private theorem store_absent (rows : List Row) (query acc : Nat)
    (absent : ∀ row ∈ rows, row.key ≠ query) : store rows query acc = acc := by
  induction rows with
  | nil => rfl
  | cons row rest ih =>
    have head := absent row List.mem_cons_self
    have tail := fun x h => absent x (List.mem_cons_of_mem row h)
    simp [store, head] at *
    exact ih tail

theorem dense_recovers_rows (rows : List Row) (query acc : Nat)
    (ordered : rows.Pairwise (fun a b => a.key < b.key)) :
    store rows query acc =
      ((rows.find? (fun row => row.key == query)).map Row.count).getD acc := by
  induction rows generalizing acc with
  | nil => rfl
  | cons row rest ih =>
    have ⟨first, tail⟩ := List.pairwise_cons.mp ordered
    by_cases h : row.key = query
    · have absent : ∀ a ∈ rest, a.key ≠ query := by
        intro a ha contra
        have hh := first a ha
        omega
      simpa [store, h] using store_absent rest query row.count absent
    · simpa [store, h] using ih acc tail

#print axioms scan_spec
#print axioms dense_recovers_rows
#print axioms last_is_max
#print axioms row_in_table
end FrameRows
