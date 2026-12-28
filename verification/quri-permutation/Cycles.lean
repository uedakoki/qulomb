namespace QuriBasis
open Measurement ScalarAngle Marginal

variable {I : Type} [DecidableEq I]

-- Successive destinations in one non-repeating orbit, excluding its anchor.
def follows (p : I → I) (anchor prev : I) : List I → Prop
  | [] => p prev = anchor
  | next :: rest =>
    p prev = next ∧ next ≠ anchor ∧ next ∉ rest ∧ follows p anchor next rest

def swaps (anchor : I) : List I → I → I
  | [], i => i
  | next :: rest, i =>
    swaps anchor rest (if i = anchor then next else if i = next then anchor else i)

theorem orbit (p : I → I) (anchor prev : I) (tail : List I)
    (path : follows p anchor prev tail) (i : I) :
    swaps anchor tail i =
      if i = anchor then p prev else if i ∈ tail then p i else i := by
  induction tail generalizing prev i with
  | nil =>
    simp only [follows] at path
    by_cases h : i = anchor <;> simp [swaps, h, path]
  | cons next rest ih =>
    obtain ⟨edge, distinct, fresh, more⟩ := path
    rw [swaps, ih next more]
    by_cases a : i = anchor
    · simp [a, distinct, fresh, edge]
    by_cases b : i = next
    · simp [b, distinct]
    simp [a, b]

def runCycles : List (I × List I) → I → I
  | [], i => i
  | (a, tail) :: more, i => runCycles more (swaps a tail i)

def covers : List (I × List I) → I → Prop
  | [], _ => False
  | (a, tail) :: more, i => i ∈ a :: tail ∨ covers more i

def validCycles (p : I → I) : List (I × List I) → Prop
  | [] => True
  | (a, tail) :: more =>
    follows p a a tail ∧ (∀ i ∈ a :: tail, ¬covers more (p i)) ∧ validCycles p more

open scoped Classical in
theorem applyCycles (p : I → I) (cycles : List (I × List I))
    (ok : validCycles p cycles) (i : I) :
    runCycles cycles i = if covers cycles i then p i else i := by
  classical
  induction cycles generalizing i with
  | nil => simp [runCycles, covers]
  | cons head more ih =>
    obtain ⟨a, tail⟩ := head
    obtain ⟨path, disjoint, valid⟩ := ok
    rw [runCycles, orbit p a a tail path]
    by_cases member : i ∈ a :: tail
    · have image := disjoint i member
      have h : covers ((a, tail) :: more) i := Or.inl member
      by_cases hit : i = a
      · subst i; simp [h, ih valid, image]
      · have mem := (List.mem_cons.mp member).resolve_left hit
        simp [h, hit, mem, ih valid, image]
    · simp only [List.mem_cons, not_or] at member
      simp [member.1, member.2, covers, ih valid]

-- The anchor is already past the outer cursor. Only the other cycle members
-- are marked visited, so filtering the remaining starts preserves their order.
def walk (p : I → I) (a prev : I) : Nat → List I
  | 0 => []
  | fuel + 1 => if p prev = a then [] else p prev :: walk p a (p prev) fuel

def scan (p : I → I) : Nat → List I → List (I × List I)
  | 0, _ | _, [] => []
  | fuel + 1, a :: rest =>
    let tail := walk p a a rest.length
    (a, tail) :: scan p fuel (rest.filter (· ∉ tail))

section
variable (p : I → I) (inj : ∀ x y, p x = p y → x = y)
include inj

-- The only visited vertex that can still be reached is the anchor.
theorem walk_spec (a prev : I) (remaining : List I) (fuel : Nat)
    (size : remaining.length ≤ fuel) (unique : remaining.Nodup)
    (fresh : prev ∉ remaining)
    (closed : ∀ x ∈ prev :: remaining, p x ∈ a :: remaining) :
    follows p a prev (walk p a prev fuel) ∧ walk p a prev fuel ⊆ remaining := by
  induction fuel generalizing prev remaining with
  | zero =>
    have empty : remaining = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst remaining
    simpa [follows, walk] using closed prev (by simp)
  | succ fuel ih =>
    rw [walk]
    split
    · rename_i h; simp [follows, h]
    · rename_i ne
      have next := (List.mem_cons.mp (closed prev (by simp))).resolve_left ne
      have step : ∀ x ∈ p prev :: remaining.erase (p prev),
          p x ∈ a :: remaining.erase (p prev) := by
        intro x hx
        have mem : x ∈ remaining := (List.mem_cons.mp hx).elim
          (fun e => e.symm ▸ next) (fun h => List.erase_subset h)
        have diff : p x ≠ p prev := fun e => fresh (inj _ _ e ▸ mem)
        simpa only [List.mem_cons, List.mem_erase_of_ne diff] using
          closed x (List.mem_cons_of_mem _ mem)
      obtain ⟨path, sub⟩ := ih (p prev) (remaining.erase (p prev))
        (by rw [List.length_erase_of_mem next]; omega) (unique.erase _) unique.not_mem_erase step
      exact ⟨⟨rfl, ne, fun h => unique.not_mem_erase (sub h), path⟩,
        List.cons_subset.mpr ⟨next, sub.trans List.erase_subset⟩⟩

omit [DecidableEq I] in
theorem cycle_closed (a prev i : I) (tail : List I) (path : follows p a prev tail) :
    p i ∈ a :: tail ↔ i ∈ prev :: tail := by
  induction tail generalizing prev with
  | nil =>
    change p prev = a at path
    simp only [List.mem_singleton]
    exact ⟨fun h => inj _ _ (h.trans path.symm), fun h => h.symm ▸ path⟩
  | cons next rest ih =>
    obtain ⟨edge, _, _, more⟩ := path
    have eq : p i = next ↔ i = prev :=
      ⟨fun h => inj _ _ (h.trans edge.symm), fun h => h.symm ▸ edge⟩
    specialize ih next more
    simp only [List.mem_cons] at ih ⊢
    rw [or_left_comm, eq, ih]

theorem scan_spec (fuel : Nat) (starts : List I) (size : starts.length ≤ fuel)
    (unique : starts.Nodup) (closed : ∀ i ∈ starts, p i ∈ starts) :
    validCycles p (scan p fuel starts) ∧ (∀ i, covers (scan p fuel starts) i ↔ i ∈ starts) := by
  induction fuel generalizing starts with
  | zero =>
    have empty : starts = [] := List.eq_nil_of_length_eq_zero (by omega)
    simp [empty, scan, validCycles, covers]
  | succ fuel ih =>
    cases starts with
    | nil => simp [scan, validCycles, covers]
    | cons a rest =>
      obtain ⟨fresh, distinct⟩ := List.nodup_cons.mp unique
      let tail := walk p a a rest.length
      obtain ⟨path, sub⟩ := walk_spec p inj a a rest rest.length (by omega) distinct fresh closed
      have same := fun i => cycle_closed p inj a a i tail path
      let left := rest.filter (· ∉ tail)
      have mem (i : I) : i ∈ left ↔ i ∈ a :: rest ∧ i ∉ a :: tail := by
        have h : i ∈ rest → i ≠ a := fun m e => fresh (e ▸ m)
        simp [left]; grind
      have smaller : left.length ≤ fuel :=
        Nat.le_trans (List.length_filter_le _ rest) (by simp at size; omega)
      obtain ⟨valid, full⟩ := ih left smaller (distinct.sublist List.filter_sublist)
        (fun i h => (mem _).mpr ⟨closed i ((mem i).mp h).1, fun bad =>
          ((mem i).mp h).2 ((same i).mp bad)⟩)
      rw [scan]
      refine ⟨⟨path, ?_, valid⟩, ?_⟩
      · exact fun i h bad => ((mem _).mp ((full _).mp bad)).2 ((same i).mpr h)
      · intro i
        change i ∈ a :: tail ∨ covers (scan p fuel left) i ↔ _
        rw [full, mem]
        have incl : i ∈ a :: tail → i ∈ a :: rest := fun h => List.cons_subset_cons a sub h
        grind

end

abbrev Cycles (n : Nat) := List (Fin (2^n) × List (Fin (2^n)))

-- Interpret the swaps in emitted order, then the output diagonal.
def execute (qs cs : List Nat) (v : Nat) (t : Table qs.length)
    (cycles : Cycles qs.length) (x : Nat) (a : Rat × Rat) :=
  if pack x cs = v then
    let j := runCycles cycles ⟨pack x qs, pack_lt x qs⟩
    ((x ^^^ write (pack x qs) qs) ||| write j.val qs, phaseMul (t.phase j) a)
  else (x, a)

theorem decomposed (qs cs : List Nat) (v : Nat) (t : Table qs.length)
    (cycles : Cycles qs.length) (ok : validCycles t.perm cycles)
    (full : ∀ i, covers cycles i) (x : Nat) (a : Rat × Rat) :
    execute qs cs v t cycles x a = applyBasis qs cs v t x a := by
  simp [execute, applyCycles t.perm cycles ok, full, applyBasis, destination]

#print axioms decomposed

variable {n : Nat}
-- Boolean wires in target-list order. The pivot is the highest differing bit.
-- CNOTs clear the differing lower bits relative to the pivot, then X gates
-- turn the common zero controls into ones.
def prepare (l r : Fin n → Bool) (k : Fin n) (x : Fin n → Bool) (i : Fin n) : Bool :=
  let y := if i < k && l i != r i then x i ^^ x k else x i
  let common := if l k then r else l
  if i ≠ k ∧ common i = false then !y else y

theorem prepare_pivot (l r : Fin n → Bool) (k : Fin n) (x : Fin n → Bool) :
    prepare l r k x k = x k := by simp [prepare]

theorem undo (l r : Fin n → Bool) (k : Fin n) (x : Fin n → Bool) :
    prepare l r k (prepare l r k x) = x := by
  funext i
  unfold prepare
  simp only [show (k < k) = False by simp, decide_false, Bool.false_and,
    ite_false, ne_eq, not_true_eq_false, false_and]
  split <;> split <;> split <;> cases x k <;> cases x i <;> simp_all

theorem selected_pair (l r : Fin n → Bool) (k : Fin n)
    (different : l k ≠ r k) (above : ∀ i, k < i → l i = r i) (x : Fin n → Bool) :
    (∀ i, i ≠ k → prepare l r k x i = true) ↔ x = l ∨ x = r := by
  have labels (i : Fin n) (ne : i ≠ k) :
      prepare l r k l i = true ∧ prepare l r k r i = true := by
    unfold prepare
    by_cases lt : i < k
    · cases hl : l k <;> cases hr : r k <;> cases hlb : l i <;> cases hrb : r i <;>
        simp_all
    · have same := above i (by omega)
      cases l k <;> cases h : r i <;> simp [lt, same, h, ne]
  constructor
  · intro yes
    have matchLabel (y : Fin n → Bool) (same : x k = y k)
        (other : ∀ i, i ≠ k → prepare l r k y i = true) : x = y := by
      have eq : prepare l r k x = prepare l r k y := by
        funext i
        by_cases h : i = k
        · subst i; simp [prepare_pivot, same]
        · rw [yes i h, other i h]
      calc
        x = prepare l r k (prepare l r k x) := (undo ..).symm
        _ = y := by rw [eq, undo]
    by_cases e : x k = l k
    · exact Or.inl (matchLabel l e (fun i h => (labels i h).1))
    · have er : x k = r k := by
        cases hx : x k <;> cases hl : l k <;> cases hr : r k <;> simp_all
      exact Or.inr (matchLabel r er (fun i h => (labels i h).2))
  · rintro (rfl | rfl) i h
    · exact (labels i h).1
    · exact (labels i h).2

def pairX (l r : Fin n → Bool) (k : Fin n) (x : Fin n → Bool) : Fin n → Bool :=
  let before := prepare l r k x
  let after := if ∀ i, i ≠ k → before i = true then
    fun i => if i = k then !before i else before i
    else before
  prepare l r k after

open scoped Classical in
theorem pair_swap (l r : Fin n → Bool) (k : Fin n)
    (different : l k ≠ r k) (above : ∀ i, k < i → l i = r i) (x : Fin n → Bool) :
    pairX l r k x = if x = l then r else if x = r then l else x := by
  have hit := selected_pair l r k different above
  have neq : r ≠ l := fun e => different (congrFun e.symm k)
  have neg (u v : Fin n → Bool) (hu : u = l ∨ u = r) (hv : v = l ∨ v = r)
      (h : u k ≠ v k) :
      (fun i => if i = k then !(prepare l r k u i) else prepare l r k u i) =
        prepare l r k v := by
    funext i
    by_cases eq : i = k
    · subst i; simp only [ite_true, prepare_pivot]
      cases a : u k <;> cases b : v k <;> simp_all
    · simp [eq, (hit u).mpr hu i eq, (hit v).mpr hv i eq]
  by_cases left : x = l
  · subst x
    simp [pairX, hit, neg l r (.inl rfl) (.inr rfl) different, undo]
  by_cases right : x = r
  · subst x
    simp [pairX, hit, neq, neg r l (.inr rfl) (.inl rfl) (Ne.symm different), undo]
  simp [pairX, hit, left, right, undo]

theorem negative_controls (values bits : Fin n → Bool) :
    (∀ i, (if values i then bits i else !(bits i)) = true) ↔ bits = values := by
  constructor
  · intro ok; funext i
    specialize ok i
    cases h : values i <;> simp [h] at ok <;> exact ok
  · rintro rfl i
    cases bits i <;> rfl

#print axioms pair_swap
#print axioms negative_controls

-- Injectivity and the finite range suffice, including singleton cycles.
theorem from_table (qs cs : List Nat) (v : Nat) (t : Table qs.length)
    (x : Nat) (a : Rat × Rat) :
    execute qs cs v t (scan t.perm (2^qs.length) (List.finRange _)) x a =
      applyBasis qs cs v t x a := by
  have spec := scan_spec t.perm t.injective (2^qs.length) (List.finRange _)
    (by simp) (List.nodup_finRange _) (fun _ _ => List.mem_finRange _)
  exact decomposed qs cs v t _ spec.1 (fun i => (spec.2 i).mpr (List.mem_finRange i)) x a

#print axioms from_table
end QuriBasis
