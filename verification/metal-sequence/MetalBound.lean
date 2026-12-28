import MetalExecution
import MetalFusedRoundoff

namespace MetalAction
open FusedMetal FusedMetal.Wide MetalInterval MetalFusedRoundoff GateRoundoff

-- The drift uses only two exact tensor evaluations on the same input.
-- Neither the rounded device output nor a measured residual enters it.
def drift (rnd : Rat → Rat) (ds : List (List Gate)) (x : State) (i : Nat) : ℚ :=
  let a := forward (ds.map (packed rnd)) x i
  let b := forward (ds.map pack) x i
  max |a.1 - b.1| |a.2 - b.2|

theorem fused_store (p : Plan) (ds : List (List Gate))
    (member : Job.chunk ds ∈ jobs view target (blocks p.gates p.fused))
    (wide : 2 ≤ ds.length) (rnd : Rat → Rat) (f : Format) (x : State) (i B : Nat)
    (coeff : ∀ g ∈ ds.map (packed rnd), ∀ r t, mag (g.2 r t) B)
    (state : ∀ k, mag (x k) B) (productFits : headroom f B ds.length)
    (sumFits : rowFits f B ds.length) :
    let ms := ds.map (packed rnd)
    encode slot (packed rnd) (.chunk ds) = (.fused ms : Req) ∧
    ∃ y, row f.round (bound ms) x i = some y ∧
      close y (meaning act view x (.chunk ds) i)
        ((rowSteps B ds.length : ℚ)*f.quantum + drift rnd ds x i) := by
  intro ms
  obtain ⟨unique, ideal⟩ := job_checked _ _ _ member x
  change ((ds.map pack).map Prod.fst).Nodup at unique
  have distinct := (stored_targets _ _ _ member rnd x).1
  have n : 2 ≤ ms.length := by simpa [ms]
  have request : encode slot (packed rnd) (.chunk ds) = (.fused ms : Req) := by
    change requestChunk ms = _
    rcases ms with _ | ⟨_, _ | _⟩ <;> first | rfl | simp at n
  refine ⟨request, ?_⟩
  rw [bound_eq]
  have live : ms ≠ [] := by intro e; simp [e] at n
  obtain ⟨y,hy,h⟩ := row_bound f ms x i B live distinct coeff state
    (by simpa [ms]) (by simpa [ms])
  refine ⟨y,hy,?_⟩
  rw [← ideal, encode, chunk_forward _ unique]
  simp only [ms, List.length_map] at h
  unfold drift
  exact ⟨(abs_sub_le _ _ _).trans (add_le_add h.1 (le_max_left _ _)),
    (abs_sub_le _ _ _).trans (add_le_add h.2 (le_max_right _ _))⟩

#print axioms fused_store
end MetalAction
