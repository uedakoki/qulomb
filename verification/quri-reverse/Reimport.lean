-- Checked after Reverse.lean and the concrete adapter's actual sourceLoop and ordered.
namespace QuriReverse

variable {N M P A B E : Type} [DecidableEq M]

-- A skipped gate must be an identity on the state. Both the payload and its
-- local obligation are indexed by the position observed in the forward loop.
theorem reimport (a : Actions N M P A) (execute : State A → B → State A)
    (translate : Nat × Operation N M P → Except E (Option B))
    (payload : Nat × Operation N M P → Option B)
    (q c q' c' : Nat) (gs : List (Record N M P)) (ops : List (Operation N M P))
    (s : State A) (ok : exportCircuit q c gs = .ok (q',c',ops))
    (valid : ∀ i ∈ ops.zipIdx.map Prod.swap, translate i = .ok (payload i))
    (localAction : ∀ i ∈ ops.zipIdx.map Prod.swap, ∀ v,
      (match payload i with | some b => execute v b | none => v) = converted a v i.2) :
    (ConcreteCircuit.sourceLoop translate ops).map (fun bs => bs.foldl execute s) =
      .ok (gs.foldl (original a) s) := by
  obtain ⟨_, _, _, _, action⟩ := roundtrip a q c q' c' gs ops s ok
  rw [ConcreteCircuit.ordered translate ops payload valid, ← action]
  have steps (items : List (Nat × Operation N M P)) (v : State A)
      (subset : ∀ i ∈ items, i ∈ ops.zipIdx.map Prod.swap) :
      (items.filterMap payload).foldl execute v = (items.map Prod.snd).foldl (converted a) v := by
    induction items generalizing v with
    | nil => rfl
    | cons i tail ih =>
      have stepAt := localAction i (subset i (by simp)) v
      have next := ih (subset := fun j hj => subset j (by simp [hj]))
      cases h : payload i <;> simp [h] at stepAt <;>
        simp only [List.filterMap_cons, h, List.map_cons, List.foldl_cons, next] <;> rw [← stepAt]
  simp only [Except.map, steps _ s (fun _ h => h), List.map_map]
  change Except.ok ((ops.zipIdx.map Prod.fst).foldl (converted a) s) = _
  rw [List.zipIdx_map_fst]

end QuriReverse

namespace QuriReverse

variable {C N P A : Type} [DecidableEq C]

-- Accepted named operands already contain the builder's ordered arguments.
-- A dense input is sliced on export and flattened in C order on import.
def rebuild : Operation N (MatrixPayload C) P → Operation N (MatrixPayload C) P
  | .dense m =>
    let dim := 2 ^ m.targets.length
    .dense { m with entries := (rows dim dim m.entries).flatten }
  | other => other

def admitted : Operation N (MatrixPayload C) P → Prop
  | .dense m => m.entries.length = 2 ^ m.targets.length * 2 ^ m.targets.length
  | _ => True

theorem reimport_payloads (a : Actions N (MatrixPayload C) P A)
    (q c q' c' : Nat) (gs : List (Record N (MatrixPayload C) P))
    (ops : List (Operation N (MatrixPayload C) P)) (s : State A)
    (ok : exportCircuit q c gs = .ok (q',c',ops)) (sizes : ∀ op ∈ ops, admitted op) :
    (ConcreteCircuit.sourceLoop (E := Fault) (fun i => .ok (some (rebuild i.2))) ops).map
      (fun bs => bs.foldl (converted a) s) = .ok (gs.foldl (original a) s) := by
  apply reimport a _ _ (fun i => some (rebuild i.2)) q c q' c' gs ops s ok (by intros; rfl)
  intro i hi v
  have mem : i.2 ∈ ops := by
    have h := List.mem_map_of_mem (f := Prod.snd) hi
    simp only [List.map_map] at h
    change i.2 ∈ ops.zipIdx.map Prod.fst at h
    rwa [List.zipIdx_map_fst] at h
  have size := sizes _ mem
  suffices rebuild i.2 = i.2 by rw [this]
  cases heq : i.2 with
  | dense m =>
    rw [heq] at size
    simp [rebuild, row_major _ _ _ (show m.entries.length = 2 ^ m.targets.length * 2 ^ m.targets.length from size)]
  | _ => rfl

end QuriReverse
