import ArrayReset
import CpuImage

namespace DistributionImage
open DistributionArray DistributionPublic AcceptedBranches

-- The shared decoder cannot take its default branch on a frozen f32 input.
theorem checked_input {n : Nat} (rows : CpuContinuation.Rows) (p : AcceptedBranches.Planes)
    (ok : Frozen n rows p) :
    let v := decode n (decodeRow .f32) p
    v = initial n p ∧
    start n (.vector .f32 (rows.map (decodeRow .f32))) =
      .ok (.vector (fun i => input v (i,false)) (fun i => input v (i,true))) ∧
    ∀ i : Fin (2^n), ((ownedRows p).map (decodeRow .f32))[i.val]? = some (some (v i)) := by
  intro v
  obtain ⟨_,_,_,re,im,started,same⟩ := ok
  have atIndex (i : Fin (2^n)) :
      ((ownedRows p).map (decodeRow .f32))[i.val]? = some (some (re i, im i)) := by
    simp [same,GpuShotRestore.owned,i.isLt]
  have paired : v = fun i => (re i,im i) := by
    funext i
    change (((ownedRows p).map (decodeRow .f32))[i.val]?.join).getD (0,0) = _
    rw [atIndex]; rfl
  refine ⟨rfl,?_,?_⟩
  · rw [paired]; exact started
  · rw [paired]; exact atIndex

#print axioms checked_input
end DistributionImage
