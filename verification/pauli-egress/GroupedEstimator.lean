namespace GroupedEstimator
open ScalarAngle

-- QURI's BSV labels X=(1,0), Y=(1,1), Z=(0,1), I=(0,0).
-- The OR mask must account for Y once, not zero or twice.
theorem mask_bit (basis x z q : Nat) :
    (sourceMask basis x z).testBit q =
      (basis.testBit q && (x.testBit q || z.testBit q)) := by
  rw [sourceMask, Nat.testBit_and, Nat.testBit_or, Bool.or_comm]

-- A mask has one independent Pauli axis at each site. Zero means I.
abbrev Mask := Nat × Nat
abbrev LocalAxis := Bool × Bool

def axisAt (p : Mask) (i : Nat) : LocalAxis := (p.1.testBit i, p.2.testBit i)

-- Python counts all nonzero bits of the extracted basis mask.
def sourceDecode (p : Mask) (basis : Nat) : Rat :=
  let mask := sourceMask basis p.1 p.2
  sourceParitySign (if mask = 0 then [] else
    (List.range (mask.log2 + 1)).map mask.testBit)

-- Independently: each nonidentity factor contributes its own +/-1 from
-- the corresponding basis site, and an identity site contributes one.
def labelSign (width : Nat) (p : Mask) (basis : Nat) : Rat :=
  ((List.range width).map fun i => if axisAt p i = (false,false)
    then 1 else zSign (basis.testBit i)).prod

private theorem parity_count (bits : List Bool) : sourceParitySign bits = (bits.map zSign).prod := by
  unfold sourceParitySign
  induction bits with
  | nil => decide +kernel
  | cons bit rest ih =>
    cases bit with
    | false => simpa [zSign, Rat.one_mul] using ih
    | true =>
      have flip : (rest.count true + 1) % 2 = 1 - rest.count true % 2 := by omega
      simp only [List.count_cons, beq_self_eq_true, ite_true, flip, List.map_cons, List.prod_cons,
        zSign] at *
      rcases Nat.mod_two_eq_zero_or_one (rest.count true) with zero | one
      · rw [zero] at ih ⊢
        rw [← ih]
        decide +kernel
      · rw [one] at ih ⊢
        rw [← ih]
        decide +kernel

private theorem popcount_width (mask width : Nat) (fits : mask < 2^width) :
    (if mask = 0 then [] else (List.range (mask.log2 + 1)).map mask.testBit).count true =
      ((List.range width).map mask.testBit).count true := by
  by_cases h : mask = 0
  · subst mask
    simp only [ite_true, List.count_nil]
    symm
    exact List.count_eq_zero_of_not_mem (by simp [List.mem_map])
  simp only [ite_eq_right h]
  let bits := mask.log2 + 1
  have le : bits ≤ width := (Nat.log2_lt h).mpr fits
  have bounded : mask < 2^bits := (Nat.log2_lt h).mp (Nat.lt_succ_self _)
  have zeros (i : Nat) (hi : bits ≤ i) : mask.testBit i = false :=
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le bounded (Nat.pow_le_pow_right (by decide) hi))
  have widthEq : width = bits + (width - bits) := by omega
  change ((List.range bits).map mask.testBit).count true = _
  conv =>
    rhs
    rw [widthEq, List.range_add, List.map_append, List.count_append]
  have padding : ((List.range (width - bits)).map
      (fun x => bits + x) |>.map mask.testBit).count true = 0 := by
    apply List.count_eq_zero_of_not_mem
    simp [List.mem_map, zeros, Nat.le_add_right]
  rw [padding, Nat.add_zero]

theorem decoded_sign (width : Nat) (p : Mask) (basis : Nat)
    (fits : p.1 < 2^width ∧ p.2 < 2^width) :
    sourceDecode p basis = labelSign width p basis := by
  have bounded : sourceMask basis p.1 p.2 < 2^width := by
    apply Nat.lt_pow_two_of_testBit
    intro i hi
    rw [mask_bit,
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le fits.1 (Nat.pow_le_pow_right (by decide) hi)),
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le fits.2 (Nat.pow_le_pow_right (by decide) hi))]
    simp
  unfold sourceDecode sourceParitySign
  dsimp only
  rw [popcount_width _ _ bounded]
  change sourceParitySign ((List.range width).map (fun i =>
    (sourceMask basis p.1 p.2).testBit i)) = labelSign width p basis
  rw [parity_count, List.map_map]
  unfold labelSign
  congr 1
  apply List.map_congr_left
  intro i _
  simp only [Function.comp_def, mask_bit, axisAt]
  have h (bit x z : Bool) : zSign (bit && (x || z)) =
      (if (x,z) = (false,false) then 1 else zSign bit) := by
    cases bit <;> cases x <;> cases z <;> decide +kernel
  exact h _ _ _

def signDot (width : Nat) (p : Mask) (probabilities : List Rat) : Rat :=
  (probabilities.zipIdx.map fun (mass, basis) => mass * labelSign width p basis).sum

theorem source_sign_dot (width : Nat) (p : Mask) (probabilities : List Rat)
    (fits : p.1 < 2^width ∧ p.2 < 2^width) :
    sourceExpectation probabilities (sourceDecode p) = signDot width p probabilities := by
  simp [ordered_probability_sum, signDot, decoded_sign _ _ _ fits]

def siteCompatible (a b : LocalAxis) : Prop :=
  a = (false, false) ∨ b = (false, false) ∨ a = b

-- Independent contract: on any given site, both nonidentity axes agree.
def compatible (p q : Mask) : Prop := ∀ i, siteCompatible (axisAt p i) (axisAt q i)

private theorem local_compatible (a b c d : Bool) :
    ((a && d) ^^ (b && c)) = false ↔ siteCompatible (a,b) (c,d) := by
  unfold siteCompatible
  cases a <;> cases b <;> cases c <;> cases d <;> decide

theorem source_compatible (p q : Mask) : sourceCommutes p q = true ↔ compatible p q := by
  simp only [sourceCommutes, beq_iff_eq, compatible]
  constructor
  · intro h i
    have bit := congrArg (fun n : Nat => n.testBit i) h
    exact (local_compatible _ _ _ _).mp (by simpa using bit)
  · intro h
    apply Nat.eq_of_testBit_eq
    intro i
    simpa using (local_compatible _ _ _ _).mpr (h i)

abbrev Group := Mask × List Mask

-- The summary may contain spectators, but cannot forget or replace
-- a nonidentity axis of any of its members.
def represents (summary member : Mask) : Prop :=
  ∀ i, axisAt member i ≠ (false, false) → axisAt summary i = axisAt member i

private theorem represents_join (p q : Mask) (h : compatible p q) :
    represents (sourceJoin p q) p ∧ represents (sourceJoin p q) q := by
  constructor <;> intro i active <;> have bit := h i <;>
    simp only [sourceJoin, axisAt, Nat.testBit_or] at * <;>
    generalize p.1.testBit i = a at bit active ⊢ <;>
    generalize p.2.testBit i = b at bit active ⊢ <;>
    generalize q.1.testBit i = c at bit active ⊢ <;>
    generalize q.2.testBit i = d at bit active ⊢ <;>
    cases a <;> cases b <;> cases c <;> cases d <;> simp_all [siteCompatible]

private theorem represents_trans {a b c : Mask} (ab : represents a b) (bc : represents b c) :
    represents a c := by
  intro i active
  rw [ab i (by simpa [bc i active] using active), bc i active]

def coherent (g : Group) : Prop := ∀ p ∈ g.2, represents g.1 p

-- Exact first-fit control: append once to the first compatible group;
-- a miss preserves the other groups, and at the end creates one group.
def mixedInsert (p : Mask) : List Group → List Group
  | [] => [(p, [p])]
  | g :: gs =>
    if sourceCommutes p g.1 then (sourceJoin p g.1, sourceAppend g.2 p) :: gs
    else g :: mixedInsert p gs

theorem mixed_insert_sound (p : Mask) (gs : List Group) (valid : ∀ g ∈ gs, coherent g) :
    (∀ g ∈ mixedInsert p gs, coherent g) ∧
      ∀ key, ((mixedInsert p gs).flatMap Prod.snd).count key =
        (gs.flatMap Prod.snd).count key + if p = key then 1 else 0 := by
  induction gs with
  | nil =>
    refine ⟨?_, ?_⟩
    · intro g mem q member i _
      have gEq : g = (p,[p]) := List.mem_singleton.mp mem
      subst g
      have qEq : q = p := List.mem_singleton.mp member
      subst q
      rfl
    · intro key
      by_cases same : p = key <;> simp [mixedInsert, same]
  | cons g gs ih =>
    have good := valid g (by simp)
    have rest : ∀ v ∈ gs, coherent v := fun v hv => valid v (by simp [hv])
    obtain ⟨keep, count⟩ := ih rest
    by_cases fits : sourceCommutes p g.1 = true
    · have joined := represents_join p g.1 ((source_compatible p g.1).mp fits)
      have extended : coherent (sourceJoin p g.1, sourceAppend g.2 p) := by
        intro q mem
        simp only [sourceAppend, List.mem_append, List.mem_singleton] at mem
        rcases mem with old | rfl
        · exact represents_trans joined.2 (good q old)
        · exact joined.1
      refine ⟨by simpa [mixedInsert, fits] using And.intro extended rest, ?_⟩
      intro key
      simp only [mixedInsert, fits, ite_true, List.flatMap_cons, sourceAppend, List.count_append]
      by_cases same : p = key <;> simp [same] <;> omega
    · refine ⟨by simpa [mixedInsert, fits] using And.intro good keep, ?_⟩
      intro key
      simp [mixedInsert, fits, List.count_append, count, Nat.add_assoc]

theorem coherent_pair (g : Group) (good : coherent g) (p q : Mask)
    (hp : p ∈ g.2) (hq : q ∈ g.2) : compatible p q := by
  intro i
  by_cases a : axisAt p i = (false, false)
  · exact Or.inl a
  by_cases b : axisAt q i = (false, false)
  · exact Or.inr (Or.inl b)
  exact Or.inr (Or.inr (((good p hp) i a).symm.trans ((good q hq) i b)))

private theorem mixed_fold_sound (input : List Mask) (gs : List Group)
    (valid : ∀ g ∈ gs, coherent g) :
    (∀ g ∈ input.foldl (fun acc p => mixedInsert p acc) gs, coherent g) ∧
      ∀ key, ((input.foldl (fun acc p => mixedInsert p acc) gs).flatMap Prod.snd).count key =
        (gs.flatMap Prod.snd).count key + input.count key := by
  induction input generalizing gs with
  | nil => simpa using valid
  | cons p tail ih =>
    obtain ⟨good, counts⟩ := mixed_insert_sound p gs valid
    obtain ⟨later, total⟩ := ih (mixedInsert p gs) good
    refine ⟨later, ?_⟩
    intro key
    simp only [List.foldl_cons, total, counts, List.count_cons, beq_iff_eq]
    omega

private theorem pure_axis (p : Mask) (kind : LocalAxis) (h : sourceClass p = some kind) :
    ∀ i, axisAt p i = (false, false) ∨ axisAt p i = kind := by
  intro i
  rcases p with ⟨x,z⟩
  simp only [sourceClass] at h
  split at h
  · rename_i zero
    rw [zero]
    simp [axisAt]
  · split at h
    · rename_i zero
      obtain rfl := Option.some.inj h
      simp only [axisAt, zero, Nat.zero_testBit]
      cases x.testBit i <;> simp
    · split at h
      · rename_i same
        obtain rfl := Option.some.inj h
        simp only [axisAt, same]
        cases z.testBit i <;> simp
      · split at h
        · rename_i zero
          obtain rfl := Option.some.inj h
          simp only [axisAt, zero, Nat.zero_testBit]
          cases z.testBit i <;> simp
        · contradiction

private def kinds : List LocalAxis := [(false,false), (true,false), (true,true), (false,true)]

private def pureRows (input : List Mask) (k : LocalAxis) : List Mask :=
  input.filter fun p => sourceClass p == some k

-- Frozen set insertion on the producer side is read as unordered groups.
-- Empty pure buckets are omitted. The label representation is injective
-- for the normalized input keys of the Operator used by the real caller.
def sourcePartition (input : List Mask) : List (List Mask) :=
  let mixed := input.filter fun p => (sourceClass p).isNone
  ((mixed.foldl (fun acc p => mixedInsert p acc) []).map Prod.snd) ++
    (kinds.map (pureRows input)).filter (! ·.isEmpty)

private theorem cover_buckets (input : List Mask) (key : Mask) :
    (input.filter (fun p => (sourceClass p).isNone)).count key +
      ((kinds.map (pureRows input)).filter (! ·.isEmpty)).flatten.count key =
      input.count key := by
  have skip_empty (rows : List (List Mask)) :
      (rows.filter (! ·.isEmpty)).flatten = rows.flatten := by
    induction rows with
    | nil => rfl
    | cons row rest ih =>
      cases row <;> simp [ih]
  rw [skip_empty]
  simp only [kinds, List.map_cons, List.map_nil, List.flatten_cons,
    List.flatten_nil, List.count_append, List.count_nil]
  induction input with
  | nil => rfl
  | cons p rest ih =>
    cases hc : sourceClass p with
    | none =>
      simp [pureRows, hc, List.count_cons] at *
      omega
    | some kind =>
      rcases kind with ⟨a,b⟩
      cases a <;> cases b <;>
        simp [pureRows, hc, List.count_cons] at * <;> omega

theorem partition_sound (input : List Mask) :
    (∀ group ∈ sourcePartition input, ∀ p ∈ group, ∀ q ∈ group, compatible p q) ∧
    ∀ key, (sourcePartition input).flatten.count key = input.count key := by
  let mixed := input.filter fun p => (sourceClass p).isNone
  obtain ⟨good, occurrences⟩ := mixed_fold_sound mixed [] (by simp)
  constructor
  · intro group belongs p hp q hq
    simp only [sourcePartition, List.mem_append] at belongs
    rcases belongs with computed | pure
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.mp computed
      exact coherent_pair g (good g hg) p q hp hq
    · obtain ⟨kind, _, rfl⟩ := List.mem_map.mp (List.mem_filter.mp pure).1
      have pp := pure_axis p kind (beq_iff_eq.mp (List.mem_filter.mp hp).2)
      have qq := pure_axis q kind (beq_iff_eq.mp (List.mem_filter.mp hq).2)
      intro i
      rcases pp i with id | axis
      · exact Or.inl id
      rcases qq i with id | same
      · exact Or.inr (Or.inl id)
      exact Or.inr (Or.inr (axis.trans same.symm))
  · intro key
    have fold_flatten (gs : List Group) : (gs.map Prod.snd).flatten = gs.flatMap Prod.snd := by
      induction gs <;> simp_all
    simp only [sourcePartition, List.flatten_append, List.count_append, fold_flatten]
    rw [occurrences]
    simpa using cover_buckets input key

private theorem matching_score (scores : List (Nat × Rat)) (key : Nat) (value : Rat)
    (prior : Option Rat) (seen : (key,value) ∈ scores)
    (consistent : ∀ s ∈ scores, s.1 = key → s.2 = value) :
    expectedSlot scores (key,prior) = (key,some value) := by
  have keeps (rows : List (Nat × Rat)) (matching : ∀ s ∈ rows, s.1 = key → s.2 = value) :
      rows.foldl (fun old (label, score) => if label = key then some score else old)
        (some value) = some value := by
    induction rows with
    | nil => rfl
    | cons row rows ih =>
      rw [List.foldl_cons]
      have tail : ∀ s ∈ rows, s.1 = key → s.2 = value :=
        fun s hs => matching s (by simp [hs])
      obtain ⟨label, score⟩ := row
      by_cases eq : label = key
      · have v := matching (label,score) (by simp) eq
        change score = value at v
        subst score
        simpa only [eq, ite_true] using ih tail
      · simpa only [eq, ite_false] using ih tail
  obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp seen
  simp only [expectedSlot, List.foldl_append, List.foldl_cons, ite_true]
  rw [keeps after (fun s hs => consistent s (by simp [hs]))]

-- One reached probability vector per group; decode each configured label
-- from that vector before returning to the original term slots.
def groupedScores (input : List Mask) (encode : Mask → Nat)
    (probabilities : List Mask → List Rat) : List (Nat × Rat) :=
  (sourcePartition input).flatMap fun g =>
    g.map fun p => (encode p, sourceExpectation (probabilities g) (sourceDecode p))

private theorem unique_group {groups : List (List Mask)} {g : List Mask} {p : Mask}
    (nodup : groups.flatten.Nodup) (hg : g ∈ groups) (hp : p ∈ g) :
    groups.find? (·.contains p) = some g := by
  induction groups with
  | nil => contradiction
  | cons first tail ih =>
    obtain ⟨_, rest, disjoint⟩ := List.nodup_append.mp nodup
    rcases List.mem_cons.mp hg with rfl | later
    · simp [hp]
    · have notFirst : p ∉ first := by
        intro earlier
        exact disjoint p earlier p (List.mem_flatten.mpr ⟨g, later, hp⟩) rfl
      simpa [List.find?_cons, notFirst] using ih rest later

def referenceScore (width : Nat) (input : List Mask) (probabilities : List Mask → List Rat)
    (p : Mask) : Rat :=
  if p = (0,0) then 1 else
    match (sourcePartition input).find? (·.contains p) with
    | none => 0  -- Not reached for an admitted nonidentity request.
    | some g => signDot width p (probabilities g)

private theorem scores_are_labelled (groups : List (List Mask)) (encode : Mask → Nat)
    (read : List Mask → Mask → Rat) (value : Mask → Rat)
    (agrees : ∀ g ∈ groups, ∀ p ∈ g, read g p = value p) :
    groups.flatMap (fun g => g.map fun p => (encode p, read g p)) =
      groups.flatten.map fun p => (encode p, value p) := by
  induction groups with
  | nil => rfl
  | cons g tail ih =>
    simp only [List.flatMap_cons, List.flatten_cons, List.map_append,
      ih (fun grp h => agrees grp (by simp [h]))]
    congr 1
    exact List.map_congr_left (fun p hp => by rw [agrees g (by simp) p hp])

theorem grouped_result (width : Nat) (terms : List (Mask × C)) (input : List Mask)
    (encode : Mask → Nat) (injective : ∀ p q, encode p = encode q → p = q)
    (probabilities : List Mask → List Rat) (unique : input.Nodup)
    (fits : ∀ p ∈ input, p.1 < 2^width ∧ p.2 < 2^width)
    (inputKeys : ∀ p, p ∈ input ↔ p ≠ (0,0) ∧ p ∈ terms.map Prod.fst) :
    let scores := groupedScores input encode probabilities
    let slots := sourceInitial (encode (0,0)) (terms.map fun row => encode row.1)
    let resolved := (scores.foldl sourceWrite slots).map Prod.snd
    let intended := terms.map fun row => referenceScore width input probabilities row.1
    resolved = intended.map some ∧
      sourceResult resolved (terms.map Prod.snd) =
        .ok (sumC ((intended.zip (terms.map Prod.snd)).map fun (v,w) => scale v w)) := by
  dsimp only
  let value := referenceScore width input probabilities
  have cover : (sourcePartition input).flatten.Perm input :=
    List.perm_iff_count.mpr (partition_sound input).2
  unfold groupedScores
  have read : ∀ g ∈ sourcePartition input, ∀ p ∈ g,
      sourceExpectation (probabilities g) (sourceDecode p) = value p := by
    intro g hg p hp
    have reached : p ∈ input := cover.mem_iff.mp (List.mem_flatten.mpr ⟨g, hg, hp⟩)
    have notId := ((inputKeys p).mp reached).1
    rw [source_sign_dot _ _ _ (fits p reached)]
    unfold value referenceScore
    rw [ite_eq_right notId, unique_group (cover.nodup_iff.mpr unique) hg hp]
  rw [scores_are_labelled _ _ _ value read]
  have occurs (p : Mask) (hp : p ∈ input) :
      p ∈ (sourcePartition input).flatten :=
    List.count_pos_iff.mp (by rw [(partition_sound input).2]; exact List.count_pos_iff.mpr hp)
  have only (p : Mask) (row : Nat × Rat) (mem : row ∈ (sourcePartition input).flatten.map (fun p => (encode p, value p)))
      (key : row.1 = encode p) : row.2 = value p := by
    obtain ⟨q, _, rfl⟩ := List.mem_map.mp mem
    rw [injective q p key]
  have slots :
      (((sourcePartition input).flatten.map (fun p => (encode p, value p))).foldl sourceWrite
        (sourceInitial (encode (0,0)) (terms.map fun row => encode row.1))).map Prod.snd =
      (terms.map fun row => value row.1).map some := by
    rw [source_original_slots]
    simp only [sourceInitial, List.map_map, Function.comp_def]
    apply List.map_congr_left
    intro term member
    by_cases identity : term.1 = (0,0)
    · simp only [identity, ite_true, expectedSlot, value, referenceScore]
      rw [unrelated_scores _ (encode (0,0)) (some 1)]
      intro row hr eq
      obtain ⟨q, qmem, rfl⟩ := List.mem_map.mp hr
      have hq : q ∈ input := List.count_pos_iff.mp (by
        rw [← (partition_sound input).2 q]
        exact List.count_pos_iff.mpr qmem)
      exact ((inputKeys q).mp hq).1 (injective q (0,0) eq)
    · have memberInput := (inputKeys term.1).mpr ⟨identity, List.mem_map_of_mem member⟩
      have inScores : (encode term.1, value term.1) ∈
          (sourcePartition input).flatten.map (fun p => (encode p, value p)) :=
        List.mem_map_of_mem (occurs term.1 memberInput)
      rw [matching_score _ _ _ _ inScores (only term.1)]
  refine ⟨slots, ?_⟩
  rw [slots]
  rw [sourceResult, finish_some]
  change Except.ok (sourceWeighted _ _) = _
  rw [source_weighted_sum]


-- The normal checker requires the full return, not merely the theorem
-- name or the correctly reconstructed (but not yet weighted) slots.
example (width : Nat) (terms : List (Mask × C)) (input : List Mask)
    (encode : Mask → Nat) (injective : ∀ p q, encode p = encode q → p = q)
    (probabilities : List Mask → List Rat) (unique : input.Nodup)
    (fits : ∀ p ∈ input, p.1 < 2^width ∧ p.2 < 2^width)
    (inputKeys : ∀ p, p ∈ input ↔ p ≠ (0,0) ∧ p ∈ terms.map Prod.fst) :
    let scores := groupedScores input encode probabilities
    let slots := sourceInitial (encode (0,0)) (terms.map fun term => encode term.1)
    let resolved := (scores.foldl sourceWrite slots).map Prod.snd
    sourceResult resolved (terms.map Prod.snd) =
      .ok (sumC (terms.map fun (label, weight) =>
        scale (referenceScore width input probabilities label) weight)) := by
  have positioned (rows : List (Mask × C)) :
      (((rows.map fun r => referenceScore width input probabilities r.1).zip
        (rows.map Prod.snd)).map fun (v,w) => scale v w) =
      rows.map (fun (label, weight) => scale (referenceScore width input probabilities label) weight) := by
    induction rows with
    | nil => rfl
    | cons r rest ih =>
      simp only [List.map_cons, List.zip_cons_cons, ih]
  simpa only [positioned terms] using
    (grouped_result width terms input encode injective probabilities unique fits inputKeys).2

theorem missing_result_does_not_publish (done tail : List (Option Rat)) (weights : List C) :
    sourceResult (done ++ none :: tail) weights = .error .missingTerm := by
  simp [sourceResult, missing_slot_fails]
  rfl

-- An equal-size duplicate cannot pass the actual partition-to-slot boundary:
-- X on site 0 / Z on site 1, with and without an extra compatible X on site 2.
example : (sourcePartition [(1,2), (5,2)]).flatten.count (5,2) = 1 := by decide

#print axioms source_sign_dot
#print axioms partition_sound
#print axioms grouped_result
#print axioms missing_result_does_not_publish

end GroupedEstimator
