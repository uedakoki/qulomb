import ActualGpuShotHandoff
import ActualShotSchedule

namespace GpuShotHandoff
open ActualGpuShotHandoff

-- Slots refer to the opaque live allocations, not numbers manufactured from
-- old contents. Both address widths of a launcher use the same bindings.
theorem classical_writer_and_collapse_agree :
    metalSelect = ["bins", "choice", "classical", "status", "targets", "cbits"] ∧
    cudaSelect = metalSelect ∧
    metalWideSelect = ["bins", "tree", "choice", "classical", "status", "cbits"] ∧
    cudaWideSelect = metalWideSelect ∧
    wideSelectedWords = 2 ∧
    metalCollapse = ["re", "im", "choice", "bins", "targets"] ∧
    cudaCollapse = metalCollapse := by decide

def metalFenceSlot : Nat → String
  | 0 => "metadata"
  | 1 => "rows"
  | 2 => "re"
  | 3 => "im"
  | _ => "not a fence slot"

def cudaFenceSlot : Nat → String
  | 0 => "status"
  | 1 => "classical"
  | 2 => "re"
  | 3 => "im"
  | _ => "not a fence slot"

-- A status proof must concern the same allocation as the writer and
-- reader. Fencing only those two outputs would miss an unsuccessful final
-- collapse that left the key intact but damaged one state plane.
theorem terminal_allocations_agree :
    metalAggregate = ["classical", "status", "rows", "metadata"] ∧
    metalRead = ["metadata", "rows"] ∧
    cudaRead = ["status", "classical"] ∧
    ShotSchedule.sourceMetalFence.map metalFenceSlot = metalRead ++ ["re", "im"] ∧
    ShotSchedule.sourceCudaFence.map cudaFenceSlot = cudaRead ++ ["re", "im"] := by decide

def prefixBytes (rows wordsPerRow : Nat) : Nat := rows * wordsPerRow * 4

-- On the checked usize path the subtraction succeeds iff enough bytes
-- were allocated. This models Handle::offset_end on the fresh rows handle.
def requestedMetalRead (rows wordsPerRow allocated : Nat) : Option Nat :=
  let extent := prefixBytes rows wordsPerRow + metalTrimAdjustment
  if extent ≤ allocated then some (allocated - (allocated - extent)) else none

theorem metal_prefix_is_exact (rows wordsPerRow allocated : Nat) :
    requestedMetalRead rows wordsPerRow allocated =
      if prefixBytes rows wordsPerRow ≤ allocated
      then some (prefixBytes rows wordsPerRow) else none := by
  have adjustment : metalTrimAdjustment = 0 := rfl
  simp only [requestedMetalRead, adjustment, Nat.add_zero]
  split
  · congr 1
    omega
  · rfl

-- Every emitted lane, including either high word of a key or count, is in
-- the checked prefix. A padding row after those emitted cannot enter it.
theorem metal_word_is_inside_exact_read (rows width row lane : Nat)
    (emitted : row < rows) (validLane : lane < width) :
    (row * width + lane) * 4 + 4 ≤ prefixBytes rows width := by
  have rowEnd : row * width + width ≤ rows * width := by
    rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right width (Nat.succ_le_of_lt emitted)
  unfold prefixBytes
  omega

-- Resolve the first failed fence/read/status check instead of returning
-- even a well-shaped payload from the already written result buffer.
def deliver {E T : Type} (fence check : Except E Unit) (read : Except E T) : Except E T := do
  fence
  check
  read

theorem no_rows_on_fence_or_status_error {E T : Type} (failure : E)
    (s : Except E Unit) (read : Except E T) :
    deliver (.error failure) s read = .error failure ∧
    deliver (.ok ()) (.error failure) read = .error failure := ⟨rfl, rfl⟩

theorem successful_fenced_read {E T : Type} (rows : T) :
    deliver (.ok ()) (.ok ()) (.ok rows) = (.ok rows : Except E T) := rfl

#print axioms classical_writer_and_collapse_agree
#print axioms terminal_allocations_agree
#print axioms metal_prefix_is_exact
#print axioms metal_word_is_inside_exact_read
#print axioms no_rows_on_fence_or_status_error
end GpuShotHandoff
