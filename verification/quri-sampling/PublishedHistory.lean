import MeasurementHistory
import Publication

namespace QuriSampling
open MeasurementHistory GpuMixedReplay GpuMeasurementReplay GpuShotDescriptor MixedSeed WideRank
open GpuAdjacentConditional ShotHistogram

def hit (r : Readout) : Hit := (r.basis, r.targets, r.cbits)

-- Each histogram key and each selected bit refer to the same completed shots.
theorem published_history (h : Host) (r : Request) (ops : List Op)
    (shotsFit : r.shots ≤ 2^32) (ordinalsFit : ops.countP measured ≤ 2^32)
    (checked : h.check = .ok []) (covered : h.codes.length = r.shots)
    (reads : Nat → List Readout)
    (completed : ∀ s < r.shots, observed r h.backend ops s = .ok ((reads s).map hit))
    (fits : ∀ s < r.shots, ∀ a ∈ reads s, ∀ c ∈ a.cbits, c / 32 < r.words) :
    let perShot := fun s => key r.words ((reads s).map hit)
    let keys := (List.range r.shots).map perShot
    publicCounts h r ops = some (.ok (aggregate keys)) ∧
    ((aggregate keys).map Prod.snd).sum = r.shots ∧
    (∀ k, lookup k (aggregate keys) = (keys.filter (· = k)).length) ∧
    ∀ s < r.shots, ∀ q, q / 32 < r.words →
      (perShot s).testBit q =
        Measurement.applyClassicalWrites (fun _ => false) ((reads s).flatMap placed) q := by
  obtain ⟨pub, mass, counts⟩ :=
    history_counts h r ops shotsFit ordinalsFit checked covered _ completed
  refine ⟨pub, mass, counts, ?_⟩
  intro s hs q inside
  have eq : writes ((reads s).map hit) = (reads s).flatMap direct := by
    rw [writes, List.flatMap_map]
    rfl
  rw [last_bit _ _ _ _ inside, eq, public_bit]
  rw [eq]
  intro w hw
  obtain ⟨a, ha, member⟩ := List.mem_flatMap.mp hw
  obtain ⟨⟨c, t⟩, pair, rfl⟩ := List.mem_map.mp member
  exact fits s hs a ha c (List.of_mem_zip pair).1

end QuriSampling
