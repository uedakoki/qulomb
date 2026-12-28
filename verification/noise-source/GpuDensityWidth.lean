import GpuDensityLayout
import NativeDensityHost
namespace GpuDensityWidth
open NativeDensityHost NativeDensityCell

-- Device capabilities are checked after choosing the required width, not a
-- reason to retry the same launch with a smaller address type.
def supportedWidth (supports : Nat → Bool) (state table : Nat) (metadata : List Nat) : Option Nat :=
  let width := addressWidth state table metadata
  if supports width then some width else none

theorem u32_iff (state table : Nat) (metadata : List Nat) :
    addressWidth state table metadata = 32 ↔
      state < 2^32 ∧ table < 2^32 ∧ ∀ a ∈ metadata, a < 2^32 := by
  unfold addressWidth
  split <;> rename_i h
  · exact ⟨fun _ => ⟨(Nat.max_lt.mp h.1).1,(Nat.max_lt.mp h.1).2,h.2⟩,fun _ => rfl⟩
  · exact ⟨fun impossible => by omega, fun a => False.elim (h ⟨Nat.max_lt.mpr ⟨a.1,a.2.1⟩,a.2.2⟩)⟩

theorem u64_when_table_crosses (state table : Nat) (metadata : List Nat)
    (boundary : 2^32 ≤ table) :
    addressWidth state table metadata = 64 := by
  unfold addressWidth
  split <;> rename_i h
  · have tableSmall := (Nat.max_lt.mp h.1).2
    omega
  · rfl

theorem no_downgrade_when_width_unsupported (supports : Nat → Bool) (state table : Nat)
    (metadata : List Nat) (boundary : 2^32 ≤ table) (not64 : supports 64 = false) :
    supportedWidth supports state table metadata = none := by
  simp [supportedWidth, u64_when_table_crosses state table metadata boundary, not64]

theorem admitted_width_covers_lengths (supports : Nat → Bool) (state table width : Nat)
    (metadata : List Nat) (hostState : state < 2^64) (hostTable : table < 2^64)
    (hostMeta : ∀ a ∈ metadata, a < 2^64)
    (chosen : supportedWidth supports state table metadata = some width) :
    max state table < 2^width ∧ ∀ a ∈ metadata, a < 2^width := by
  dsimp only [supportedWidth] at chosen
  split at chosen
  · simp only [Option.some.injEq] at chosen
    rw [← chosen]
    unfold addressWidth
    split
    · assumption
    · exact ⟨Nat.max_lt.mpr ⟨hostState,hostTable⟩,hostMeta⟩
  · contradiction

-- A host wrap is already rejected by checked multiplication. These natural
-- numbers model only its exact successful values, not arbitrary wrapped words.
theorem admitted_covers_cell (supports : Nat → Bool) (width n index ops op r c : Nat)
    (targets : List Nat) (metadata : List Nat) (valid : ∀ k ∈ targets, k < n)
    (active : index < (2^n)*(2^n)) (hop : op < ops)
    (hr : r < 2^targets.length) (hc : c < 2^targets.length)
    (hostState : (2^n)*(2^n) < 2^64)
    (hostTable : ops*((2^targets.length)*(2^targets.length)) < 2^64)
    (hostMeta : ∀ a ∈ metadata, a < 2^64)
    (chosen : supportedWidth supports ((2^n)*(2^n))
      (ops*((2^targets.length)*(2^targets.length))) metadata = some width) :
    let (left, source, right) := addresses (2^n) (2^targets.length) index op r c targets
    index < 2^width ∧ left < 2^width ∧ source < 2^width ∧ right < 2^width := by
  have lengths := admitted_width_covers_lengths supports _ _ _ metadata
    hostState hostTable hostMeta chosen
  exact GpuDensityLayout.source_width_covers_addresses width n index ops op r c
    targets valid active hop hr hc lengths.1

-- For an active operator, all non-negative partial address sums are bounded
-- by their complete offsets. The loop stride and final counter *also* fit.
theorem admitted_stride_and_counters (width dim ops : Nat) (dimPositive : 0 < dim)
    (opsPositive : 0 < ops) (tableFits : ops*(dim*dim) < 2^width) :
    dim*dim < 2^width ∧ dim < 2^width ∧ ops < 2^width := by
  have strideFits : dim*dim < 2^width := by
    have le := Nat.mul_le_mul_right (dim*dim) (show 1 ≤ ops by omega)
    rw [Nat.one_mul] at le
    exact Nat.lt_of_le_of_lt le tableFits
  have dimLe : dim ≤ dim*dim := by
    simpa using Nat.mul_le_mul_left dim (show 1 ≤ dim by omega)
  have opsLe : ops ≤ ops*(dim*dim) := by
    have positive : 0 < dim*dim := Nat.mul_pos dimPositive dimPositive
    simpa using Nat.mul_le_mul_left ops (show 1 ≤ dim*dim by omega)
  exact ⟨strideFits,Nat.lt_of_le_of_lt dimLe strideFits,Nat.lt_of_le_of_lt opsLe tableFits⟩

-- The diagonal launch has a distinct width choice: its destination has
-- len elements but it must be able to read offsets of the len² input.
theorem admitted_diagonal (supports : Nat → Bool) (width len basis : Nat)
    (active : basis < len) (host : len*len < 2^64)
    (chosen : supportedWidth supports (len*len) 0 [len] = some width) :
    basis < 2^width ∧ basis*len+basis < 2^width := by
  have lenLe : len ≤ len*len := by
    simpa using Nat.mul_le_mul_left len (show 1 ≤ len by omega)
  have bounded := admitted_width_covers_lengths supports _ _ _ [len] host (by decide)
    (by simpa using Nat.lt_of_le_of_lt lenLe host) chosen
  have offset := (GpuDensityLayout.source_diagonal_observable len basis active (fun i => i)).1
  exact ⟨Nat.lt_trans active (bounded.2 len (by simp)),
    Nat.lt_trans offset (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) bounded.1)⟩

-- A fixed width is a count of bits, not a largest allowable buffer size.
-- U32 requires the lengths themselves (stored in metadata), including the
-- first excluded offset, to fit. Neither example performs any allocation.
example : addressWidth 4 (2^32-1) [2] = 32 := by decide
example : addressWidth 4 (2^32) [2] = 64 := by decide

#print axioms admitted_covers_cell
#print axioms admitted_diagonal
#print axioms admitted_stride_and_counters
end GpuDensityWidth
