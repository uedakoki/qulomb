import ActualCount
import ActualRepeat
import ActualSourceKey

open Aeneas Aeneas.Std
open QulombExistingCount.simulator.cpu.sampling
open Qulomb_try_each_shot.simulator.cpu.sampling

namespace ActualHistogram

-- Only the successful new-row push remains outside the translated update leaf.
-- The caller must establish resource checks and allocation success separately.
def appendIfMissing {K : Type} (key : K) : CountUpdate × List (K × Nat) → List (K × Nat)
  | (.Missing, rows) => rows ++ [(key,1)]
  | (_, rows) => rows

theorem model_records_with_room {K : Type} [DecidableEq K]
    (rows : List (K × Nat)) (key : K) (limit : Nat) (room : (rows.map Prod.snd).sum < limit) :
    (ActualCount.model key limit rows).1 ≠ .Overflow ∧
      appendIfMissing key (ActualCount.model key limit rows) = ShotHistogram.record key rows := by
  induction rows with
  | nil => simp [ActualCount.model, appendIfMissing, ShotHistogram.record]
  | cons pair rest ih =>
    obtain ⟨k,n⟩ := pair
    simp only [List.map_cons, List.sum_cons] at room
    by_cases same : k = key
    · have hn : n < limit := by omega
      simp [ActualCount.model, appendIfMissing, ShotHistogram.record, same, hn]
    · have rr : (rest.map Prod.snd).sum < limit := by omega
      obtain ⟨safe, correct⟩ := ih rr
      rcases hm : ActualCount.model key limit rest with ⟨tag, tail⟩
      cases tag with
      | Overflow => exact False.elim (safe (congrArg Prod.fst hm))
      | Missing =>
        simp [hm, appendIfMissing] at correct
        simp [ActualCount.model, appendIfMissing, ShotHistogram.record, same, hm, ← correct]
      | Incremented =>
        simp [hm, appendIfMissing] at correct
        simp [ActualCount.model, appendIfMissing, ShotHistogram.record, same, hm, correct]

theorem generated_hit_or_append_model {K : Type} [DecidableEq K]
    (inst : core.cmp.PartialEq K K) (eqSpec : ∀ k l, inst.eq k l = .ok (decide (k = l)))
    (counts : Slice (K × Usize)) (key : K)
    (room : ((counts.val.map ActualCount.decodeRow).map Prod.snd).sum < Usize.max) :
    update_existing_count inst counts key
      ⦃ out => out.1 ≠ .Overflow ∧
        appendIfMissing key (out.1, out.2.val.map ActualCount.decodeRow) =
          ShotHistogram.record key (counts.val.map ActualCount.decodeRow) ⦄ := by
  apply WP.spec_mono (ActualCount.update_source inst eqSpec counts key)
  intro out h
  have result := model_records_with_room _ key _ room
  rw [← h] at result
  exact result

-- Independent finite successful trace contracts: each shot supplies a single
-- independently specified word-list key in order and updates its accumulator.
-- A separate source theorem connects the controller itself to this trace.
theorem valid_count_trace {K : Type} [DecidableEq K] {E : Type}
    (inst : core.ops.function.FnMut (List K × List (K × Nat)) Unit (core.result.Result Unit E))
    (action : (List K × List (K × Nat)) → core.result.Result Unit E × (List K × List (K × Nat)))
    (leaf : ∀ s, inst.call_mut s () = .ok (action s))
    (records : ∀ (k : K) (tail : List K) (rows : List (K × Nat)),
      action (k::tail, rows) = (.Ok (), (tail, ShotHistogram.record k rows)))
    (keys : List K) (shots : Usize) (len : shots.val = keys.length) :
    try_each_shot inst shots (keys, [])
      ⦃ out => out = (.Ok (), ([], ShotHistogram.aggregate keys)) ⦄ := by
  have fold (rest : List K) (rows : List (K × Nat)) :
      ActualRepeat.replay action rest.length (rest,rows) =
        (.Ok (), ([], rest.foldl (fun acc key => ShotHistogram.record key acc) rows)) := by
    induction rest generalizing rows with
    | nil => rfl
    | cons head tail ih =>
      simp only [List.length_cons, ActualRepeat.replay, records, List.foldl_cons]
      exact ih _
  apply WP.spec_mono (ActualRepeat.repeated_source_exact inst action leaf shots (keys, []))
  intro out ho
  rw [ho, len]
  exact fold keys []

private def validKey (width : Nat) (key : List Nat) : Prop :=
  key.length = width ∧ ∀ limb ∈ key, limb < 2^64

-- Native Vec, tuple, u64 and usize convey these row values unmodified.
def encodeRow (row : List Nat × Nat) : Nat × Nat :=
  (sourceKey 0 0 row.1, row.2)

private theorem encode_record (width : Nat) (key : List Nat) (rows : List (List Nat × Nat))
    (valid : validKey width key)
    (stored : ∀ row ∈ rows, validKey width row.1) :
    (ShotHistogram.record key rows).map encodeRow =
      ShotHistogram.record (sourceKey 0 0 key) (rows.map encodeRow) := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    obtain ⟨other,n⟩ := row
    have hother : validKey width other := stored (other,n) (by simp)
    have rest : ∀ row ∈ rows, validKey width row.1 := fun row hr => stored row (by simp [hr])
    have matching : sourceKey 0 0 other = sourceKey 0 0 key ↔ other = key := by
      constructor
      · exact python_count_key_injective_of_same_width _ _
          (hother.1.trans valid.1.symm) hother.2 valid.2
      · intro eq
        rw [eq]
    by_cases eq : other = key
    · have m := matching.mpr eq
      simp [ShotHistogram.record, eq, encodeRow]
    · have nm : sourceKey 0 0 other ≠ sourceKey 0 0 key := fun hm => eq (matching.mp hm)
      simp [ShotHistogram.record, eq, nm, encodeRow, ← ih rest]

theorem encoded_counts (width : Nat) (keys : List (List Nat))
    (valid : ∀ key ∈ keys, validKey width key) :
    (ShotHistogram.aggregate keys).map encodeRow =
      ShotHistogram.aggregate (keys.map (sourceKey 0 0)) := by
  have fold (xs : List (List Nat)) (rows : List (List Nat × Nat))
      (hs : ∀ key ∈ xs, validKey width key)
      (hr : ∀ row ∈ rows, validKey width row.1) :
      (xs.foldl (fun acc key => ShotHistogram.record key acc) rows).map encodeRow =
        (xs.map (sourceKey 0 0)).foldl (fun acc key => ShotHistogram.record key acc)
          (rows.map encodeRow) := by
    induction xs generalizing rows with
    | nil => rfl
    | cons key xs ih =>
      have hk := hs key (by simp)
      rw [List.foldl_cons, List.map_cons, List.foldl_cons,
        ← encode_record width key rows hk hr]
      refine ih _ (fun k hm => hs k (by simp [hm])) (fun row hm => ?_)
      have contains : row.1 ∈ (ShotHistogram.record key rows).map Prod.fst := List.mem_map.mpr ⟨row,hm,rfl⟩
      rcases (ShotHistogram.record_has_key key row.1 rows).mp contains with same | old
      · rwa [same]
      · obtain ⟨prior,hprior,eq⟩ := List.mem_map.mp old
        rw [← eq]
        exact hr prior hprior
  exact fold keys [] valid (by simp)

theorem generated_repeated_public_counts {E : Type}
    (inst : core.ops.function.FnMut (List (List Nat) × List (List Nat × Nat)) Unit
      (core.result.Result Unit E))
    (action : (List (List Nat) × List (List Nat × Nat)) →
      core.result.Result Unit E × (List (List Nat) × List (List Nat × Nat)))
    (leaf : ∀ s, inst.call_mut s () = .ok (action s))
    (records : ∀ (k : List Nat) (tail : List (List Nat)) (rows : List (List Nat × Nat)),
      action (k::tail, rows) = (.Ok (), (tail, ShotHistogram.record k rows)))
    (keys : List (List Nat)) (shots : Usize) (len : shots.val = keys.length)
    (wordWidth : Nat)
    (valid : ∀ key ∈ keys, validKey wordWidth key) :
    try_each_shot inst shots (keys, [])
      ⦃ out => out.1 = .Ok () ∧
        (out.2.2.map Prod.snd).sum = shots.val ∧
        (∀ key : Nat, ShotHistogram.lookup key (out.2.2.map encodeRow) =
          ((keys.map (sourceKey 0 0)).filter (· = key)).length) ∧
        ((out.2.2.map Prod.fst).map (sourceKey 0 0)).Nodup ⦄ := by
  apply WP.spec_mono (valid_count_trace inst action leaf records keys shots len)
  intro out h
  rw [h, encoded_counts wordWidth keys valid]
  exact ⟨rfl, (ShotHistogram.all_shots keys).trans len.symm, fun key => ShotHistogram.count_shots key _,
    python_histogram_keys_unique keys wordWidth valid⟩

-- Prior successful shots, not an arbitrary externally constructed row table,
-- supply enough headroom for every existing count in the next call.
theorem next_valid_prefix {K : Type} [DecidableEq K]
    (inst : core.cmp.PartialEq K K) (eqSpec : ∀ k l, inst.eq k l = .ok (decide (k = l)))
    (counts : Slice (K × Usize)) (key : K) (previous : List K) (shots : Usize)
    (counted : counts.val.map ActualCount.decodeRow = ShotHistogram.aggregate previous)
    (oneMore : previous.length < shots.val) :
    update_existing_count inst counts key
      ⦃ out => out.1 ≠ .Overflow ∧
        appendIfMissing key (out.1, out.2.val.map ActualCount.decodeRow) =
          ShotHistogram.aggregate (previous ++ [key]) ⦄ := by
  have hs : shots.val ≤ Usize.max := by scalar_tac
  have room : ((counts.val.map ActualCount.decodeRow).map Prod.snd).sum < Usize.max := by
    rw [counted, ShotHistogram.all_shots]
    omega
  apply WP.spec_mono (generated_hit_or_append_model inst eqSpec counts key room)
  intro out hm
  refine ⟨hm.1, ?_⟩
  rw [hm.2, counted]
  simp [ShotHistogram.aggregate, List.foldl_append]

#print axioms next_valid_prefix
#print axioms generated_repeated_public_counts
#print axioms generated_hit_or_append_model
#print axioms valid_count_trace
end ActualHistogram
