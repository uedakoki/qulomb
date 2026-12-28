import ActualMixedSeed
import Draw

namespace MixedSeed

-- Shot zero, one certain narrow measurement, then two nonzero wide bins
-- at ranks 0 and 2^32. Equal masses give the exact boundary 2^63.
#eval show Nat × List (Nat × Nat) from
  let word := (raw (2^32) 0 0 1).toNat
  let rank := if word < 2^63 then 0 else 2^32
  (word, [(Measurement.write rank (List.range 32 ++ [65]), 1)])

theorem launch_roles (offset ordinal : Word) :
    uniforms (offset, ordinal) = (offset, ordinal) := rfl

theorem actual_draw (seed : BitVec 64) (offset lane ordinal : Word) :
    raw seed offset lane ordinal =
      WideDraw.draw (seed.extractLsb' 0 32) (seed.extractLsb' 32 32) (offset + lane) ordinal := by
  unfold raw
  rw [launch_roles]
  rfl

theorem batch_draw (seed : BitVec 64) (start lane ordinal : Word) :
    let shot := start + lane
    let draws := WideDraw.draw (seed.extractLsb' 0 32) (seed.extractLsb' 32 32) shot ordinal
    raw seed (metalBase start) lane ordinal = draws ∧
    raw seed (cudaBase start) lane ordinal = draws ∧
    sourceBatchShot start lane = sourceNarrowMetalShot shot ∧
    sourceBatchShot start lane = sourceNarrowCudaShot shot := by
  simp [actual_draw, metalBase, cudaBase, batch_coordinate, sourceNarrowMetalShot,
    sourceNarrowCudaShot]

#print axioms batch_draw

end MixedSeed
