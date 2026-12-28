namespace GroupedEstimator

-- One response per reached circuit. Both label order and decoder are external.
structure Response where
  bins : List Rat
  labels : List Nat
  decode : Nat → Nat → Rat

def writes (groups : List Response) : List (Nat × Rat) :=
  groups.flatMap fun g => (g.labels.filter (· != 0)).map fun k =>
    (k, sourceExpectation g.bins (g.decode k))

-- Zero denotes identity. Look up the last response independently of the
-- forward updates, including repeated input slots and uncovered labels.
def lookup (groups : List Response) (k : Nat) : Option Rat :=
  if k = 0 then some 1 else
    ((groups.reverse.find? fun g => k ∈ g.labels)).map fun g =>
      Observables.moment g.bins (g.decode k)

def resolved (groups : List Response) (keys : List Nat) :=
  ((writes groups).foldl sourceWrite (sourceInitial 0 keys)).map Prod.snd

theorem response_order (groups : List Response) (keys : List Nat) :
    resolved groups keys = keys.map (lookup groups) := by
  rw [resolved, source_original_slots, sourceInitial, List.map_map, List.map_map]
  apply List.map_congr_left
  intro k _
  simp only [Function.comp_apply, expectedSlot, lookup]
  rw [← List.reverse_reverse groups]
  generalize groups.reverse = rev
  induction rev with
  | nil => simp [writes]
  | cons g gs ih =>
    simp only [writes, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.foldl_append, List.reverse_cons, List.reverse_reverse] at ih ⊢
    have update (ls : List Nat) (v : Option Rat) :
        ((ls.filter (· != 0)).map fun j => (j, sourceExpectation g.bins (g.decode j))).foldl
          (fun acc row => if row.1 = k then some row.2 else acc) v =
        if k ≠ 0 ∧ k ∈ ls then some (Observables.moment g.bins (g.decode k)) else v := by
      induction ls generalizing v with
      | nil => simp
      | cons x xs hx =>
        by_cases zero : x = 0
        · subst x; simp [hx]; grind
        · rw [List.filter_cons_of_pos (by simp [zero]), List.map_cons, List.foldl_cons, hx]
          simp only [ordered_probability_sum, Observables.moment, List.mem_cons]; grind
    rw [update]
    split <;> simp_all <;> grind

theorem missing_response (gs : List Response) (pre tail : List Nat) (k : Nat)
    (nonzero : k ≠ 0) (missing : ∀ g ∈ gs, k ∉ g.labels) (weights : List C) :
    sourceResult (resolved gs (pre ++ k :: tail)) weights = .error .missingTerm := by
  have absent : (gs.reverse.find? fun g => k ∈ g.labels) = none := by
    simpa [List.find?_eq_none] using missing
  have miss : lookup gs k = none := by simp [lookup, nonzero, absent]
  simp [response_order, miss, sourceResult, missing_slot_fails]
  rfl

-- The internal grouped path and the public prepared path use the same
-- positional complex reduction when their real responses agree.
theorem same_public_value (gs : List Response) (keys : List Nat) (weights : List C)
    (scores : List Rat)
    (responses : keys.map (lookup gs) = scores.map some) :
    sourceResult (resolved gs keys) weights =
      .ok (WeightedReduction.reference (scores.map (·, 0)) weights) := by
  rw [response_order, responses, sourceResult, finish_some]
  change Except.ok (sourceWeighted scores weights) = _
  rw [source_weighted_sum]
  congr 1
  clear responses
  induction scores generalizing weights with
  | nil => simp [WeightedReduction.reference, sumC]
  | cons x xs ih =>
    cases weights with
    | nil => simp [WeightedReduction.reference, sumC]
    | cons w ws =>
      simp only [List.zip_cons_cons, List.map_cons, sumC, ih]
      simp [WeightedReduction.reference, plus, ScalarAngle.scale, Rat.mul_zero,
        Rat.sub_eq_add_neg, Rat.neg_zero, Rat.zero_add, Rat.mul_comm, Rat.add_zero]

#print axioms tensor_gram
#print axioms response_order
#print axioms missing_response
#print axioms same_public_value
end GroupedEstimator

namespace ObservableRoutes
open PauliReduction PreparedCallTrace PreparedOwnership GroupedEstimator

open SparseOperator (Term sourceGeneralTerm sourceZTerm)

-- Translate the checked adapter tags to the factors used by selected_call.
def word (t : Term) : Word :=
  t.filterMap fun
    | (.i, _) => none
    | (.x, q) => some (.x, q)
    | (.y, q) => some (.y, q)
    | (.z, q) => some (.z, q)

-- The general parser, Z payload and parity loop keep the original targets.
theorem projected_factors (t : Term) :
    (sourceGeneralTerm t).map word = some (word t) ∧
    sourceZTerm t = ((word t).filter (·.1 == .z)).map Prod.snd ∧
    sourceMeasured t = (word t).map Prod.snd := by
  rw [show sourceGeneralTerm t = some (t.filter fun f => f.1 != .i) by
        simpa using SparseOperator.general_slot [t] 0, Option.map_some]
  induction t with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons f tail ih =>
    obtain ⟨tag,q⟩ := f
    cases tag <;> simp_all [word, sourceZTerm, sourceMeasured]

theorem projected_batch (rows : List (Term × PauliReduction.C)) :
    rows.map (fun r => (sourceGeneralTerm r.1).map word) =
      (converted (rows.map fun r => (word r.1, r.2))).route.requestedWords.map some := by
  simp only [converted, words_preserved, List.map_map, Function.comp_def,
    (projected_factors _).1]

-- Each measured bit contributes one sign, including for mixed X/Y/Z words.
theorem per_term_parity (t : Term) (bins : List Rat) :
    sourcePerTerm t bins =
      if word t = [] then 1 else
        Observables.moment bins fun i =>
          ((word t).map fun f => zSign (i.testBit f.2)).prod := by
  rw [sourcePerTerm, (projected_factors t).2.2]
  change (if (word t).map Prod.snd = [] then 1 else sourceExpectation bins fun i =>
    zSign ((((word t).map Prod.snd).map i.testBit).foldl (· ^^ ·) false)) = _
  simp only [List.map_eq_nil_iff, ordered_probability_sum, Observables.moment,
    parity_product, List.map_map, Function.comp_def]

#print axioms projected_batch
#print axioms projected_factors
#print axioms per_term_parity

-- Compare the local rotated readback with the public raw word action, including
-- the direction of the Y phase and the target bit after X/Y.
theorem rotated_factor (axis : Factor) (i q : Nat) (row : Bool) :
    let site : Site := ⟨match axis with | .x => .x | .y => .y | .z => .z,
      true, row, i.testBit q⟩
    GroupedEstimator.plus (elem site false) (elem site true) =
      ScalarAngle.scale (normaliser site.axis)
        (if row = (match axis with | .z => i.testBit q | _ => !(i.testBit q))
          then localPhase i (axis,q) else (0,0)) := by
  intro site
  rw [local_gram]
  cases axis <;> simp only [site, localPhase]
  all_goals cases row <;> cases i.testBit q <;> decide +kernel

-- For a normalized circuit state, the external measurement contract is per
-- word. No ordering or agreement of the final scalar is assumed.
theorem grouped_call (r : Route) (n limit key h : Nat) (rows : List (Word × PauliReduction.C))
    (slot : Slot) (release : Except E Unit) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → RetainedCpuPauli.Planes)
    (bad : E) (cleanup : Except E Unit) (gs : List Response) (label : Word → Nat)
    (legal : ∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w)
    (selection : (match slot.handle with
      | none => prepare
      | some prior => if sourceHit slot.key true key then .ok prior
        else release.bind fun _ => prepare) = .ok h)
    (shape : (stored h).precision = storage r ∧
      (stored h).re.length = 2^n ∧ (stored h).im.length = 2^n)
    (decode : ∀ w ∈ rows.map Prod.fst, lookup gs (label w) =
      some (term (stored h).amplitude (List.range (2^n)) w)) :
    let acquired := acquire slot key release.isOk prepare.toOption
    ∃ value, sourceResult (resolved gs ((rows.map Prod.fst).map label)) (rows.map Prod.snd) =
        .ok value ∧
      invoke limit false bad (.ok ()) slot key release prepare account stored
        (completed r n (converted rows).route) (converted rows).weights bad cleanup (.ok ()) =
        ⟨acquired.1, acquired.2, .ok value⟩ := by
  have call := (selected_call r n limit key rows slot release prepare account stored bad cleanup
    (.ok ()) legal (.ok h) selection (by rintro _ eq; cases eq; exact shape)).1
  let scores := (rows.map Prod.fst).map (term (stored h).amplitude (List.range (2^n)))
  have aligned := same_public_value gs ((rows.map Prod.fst).map label)
    (rows.map Prod.snd) scores (by
      simp only [scores, List.map_map, Function.comp_def]
      exact List.map_congr_left fun row mem => decode _ (List.mem_map_of_mem mem))
  exact ⟨_, aligned, by simpa [scores, List.map_map, Function.comp_def, Except.bind, Except.map] using call⟩

#print axioms rotated_factor
#print axioms grouped_call
end ObservableRoutes
