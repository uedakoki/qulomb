namespace FoldedPauli

-- These definitions are projected from the selected Rust operands, not
-- postulated by the abstract model. No associativity assumption is needed.
theorem source_eight {α : Type} (add : α → α → α) (m : Nat) (v : Nat → α) (i : Nat) :
    gpuEight add m v i = eight (fun _ _ => add) m v i := by rfl

theorem source_planes {A : Type} (real imag : A) :
    metalFoldedPlanes real imag = (real, imag) ∧
    cudaFoldedPlanes real imag = (real, imag) := by
  exact ⟨rfl, rfl⟩

theorem source_phase : gpuFoldedPhase = gpuGeneralPhase := by
  funext y
  simp [gpuFoldedPhase, gpuFoldedDecode]
theorem source_leaf : gpuFoldedLeaf = PauliReduction.sourceGpu := by rfl
theorem source_pitch : gpuNextSlot = nextSlot := by rfl
theorem source_slots : gpuReturnSlot = outputSlot := by rfl
theorem source_serial_slots : gpuSerialSlot = outputSlot := by rfl
theorem source_mask : gpuPacked = packed := by rfl

end FoldedPauli

#print axioms FoldedPauli.source_planes
#print axioms FoldedPauli.source_phase
#print axioms FoldedPauli.source_leaf
#print axioms FoldedPauli.source_eight
#print axioms FoldedPauli.source_pitch
#print axioms FoldedPauli.source_slots
#print axioms FoldedPauli.source_serial_slots
#print axioms FoldedPauli.source_mask
