import ActualShotDescriptors
import Measurement

namespace GpuShotDescriptor
open ActualShotDescriptors

abbrev Descriptor := List Nat × List Nat

def upload (targetOrder : List Nat → List Nat) (descriptor : Descriptor) : Descriptor :=
  ((targetOrder descriptor.1).map (· % 2^32), descriptor.2.map (· % 2^32))

-- CUDA's prepared vector contains measurement occurrences only. Metal
-- consumes the current circuit gate directly with the same filtered ordinal.
def prepare (targetOrder : List Nat → List Nat) (gates : List (Option Descriptor)) :
    List Descriptor :=
  gates.filterMap fun gate => gate.map (upload targetOrder)

private def fixture : List (Option Descriptor) :=
  [some ([32], [65]), none, some (List.range 33, [65] ++ List.range' 3 31 ++ [67]),
    some ([34, 33], [3, 66])]

private def syntheticKey (targetOrder : List Nat → List Nat) : Nat :=
  let writes := (prepare targetOrder fixture).flatMap fun (targets, cbits) =>
    cbits.zipIdx.map fun (dest, slot) => (dest, (Measurement.pack (2^32) targets).testBit slot)
  let bits := Measurement.applyClassicalWrites (fun _ => false) writes
  ((List.range 68).map fun bit => if bits bit then 2^bit else 0).sum

-- Changes one published key without changing shape, counts, or the
-- physical support of the selected branch. No quantum array is constructed.
theorem metal_mixed_descriptor_key : syntheticKey metalTargetOrder = 2^67 := by decide
theorem cuda_mixed_descriptor_key : syntheticKey cudaTargetOrder = 2^67 := by decide
example : syntheticKey List.reverse = 2^65 := by decide

theorem original_target_order (targets : List Nat) :
    metalTargetOrder targets = targets ∧ cudaTargetOrder targets = targets := ⟨rfl, rfl⟩

def Fits (d : Descriptor) : Prop :=
  (∀ t ∈ d.1, t < 2^32) ∧ (∀ c ∈ d.2, c < 2^32)

theorem upload_same (order : List Nat → List Nat) (d : Descriptor)
    (ordered : order d.1 = d.1) (valid : Fits d) :
    upload order d = d := by
  unfold upload
  rw [ordered]
  have exactWords (xs : List Nat) (fits : ∀ a ∈ xs, a < 2^32) :
      xs.map (· % 2^32) = xs := by
    induction xs with
    | nil => rfl
    | cons x rest ih =>
      simp [ih (fun a ha => fits a (by simp [ha]))]
      exact fits x (by simp)
  rw [exactWords _ valid.1, exactWords _ valid.2]

theorem reached_descriptor (prior suffix : List (Option Descriptor)) (d : Descriptor)
    (valid : Fits d) :
    let ordinal := (prior.filterMap id).length
    (prepare metalTargetOrder (prior ++ some d :: suffix))[ordinal]? = some d ∧
    (prepare cudaTargetOrder (prior ++ some d :: suffix))[ordinal]? = some d := by
  dsimp only
  have occurrence (order : List Nat → List Nat) (stock : order d.1 = d.1) :
      (prepare order (prior ++ some d :: suffix))[(prior.filterMap id).length]? = some d := by
    have len : (prepare order prior).length = (prior.filterMap id).length := by
      induction prior with
      | nil => rfl
      | cons head tail ih =>
        unfold prepare at ih
        cases head <;> simp [prepare, ih]
    rw [← len]
    simp [prepare, List.filterMap_append, upload_same _ _ stock valid]
  exact ⟨occurrence _ (original_target_order _).1, occurrence _ (original_target_order _).2⟩

end GpuShotDescriptor
