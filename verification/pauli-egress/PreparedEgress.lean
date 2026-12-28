namespace PreparedEgress

-- At this layer a successful callback supplies one already-correct real scalar.
-- The outer error represents native failure including quota, read or sync.
def collect (slot : Nat → Nat) (abort : Bool) (i : Nat) :
    List (Except ε Rat) → Except ε (List (Rat × Nat))
  | [] => .ok []
  | .ok value :: rest => (collect slot abort (i + 1) rest).map ((value, slot i) :: ·)
  | .error failure :: rest =>
    if abort then .error failure else collect slot abort (i + 1) rest

def metalSlot (i : Nat) := kernelSlot (metalLaunchSlot (metalHostSlot i))
def cudaSlot (i : Nat) := kernelSlot (cudaLaunchSlot (cudaHostSlot i))

private theorem identity_slots (values : List Rat) (abort : Bool) (start : Nat) :
    collect id abort start (values.map (Except.ok (ε := ε))) = .ok (values.zipIdx start) := by
  induction values generalizing start with
  | nil => rfl
  | cons value tail ih =>
    simp only [List.map_cons, collect, ih, List.zipIdx_cons]
    rfl

theorem emitted_slots (values : List Rat) :
    collect metalSlot metalAbort 0 (values.map (Except.ok (ε := ε))) = .ok values.zipIdx ∧
      collect cudaSlot cudaAbort 0 (values.map (Except.ok (ε := ε))) = .ok values.zipIdx := by
  exact ⟨identity_slots values metalAbort 0, identity_slots values cudaAbort 0⟩

-- zipIdx binds exactly one value to every legal index and no value outside.
theorem slot_contents (values : List Rat) (i : Nat) :
    values.zipIdx[i]? = values[i]?.map (·, i) := by
  rw [List.getElem?_zipIdx]
  simp

private theorem abort_after_prefix (slot : Nat → Nat) (pre : List Rat) (i : Nat)
    (failure : ε) (tail : List (Except ε Rat)) :
    collect slot true i (pre.map Except.ok ++ .error failure :: tail) = .error failure := by
  induction pre generalizing i with
  | nil => rfl
  | cons value rest ih =>
    simp only [List.map_cons, List.cons_append, collect, ih]
    rfl

theorem emitted_first_failure (pre : List Rat) (failure : ε) (tail : List (Except ε Rat)) :
    collect metalSlot metalAbort 0 (pre.map Except.ok ++ .error failure :: tail) = .error failure ∧
      collect cudaSlot cudaAbort 0 (pre.map Except.ok ++ .error failure :: tail) = .error failure := by
  exact ⟨abort_after_prefix metalSlot pre 0 failure tail, abort_after_prefix cudaSlot pre 0 failure tail⟩

-- The typed decoder returns the written slots in address order. Driver, buffer
-- lifetimes, valid ABI and finite scalar computation remain assumptions.
def publicResult (reply : Except ε (List Rat)) (weights : List WeightedReduction.C) :
    Except (Option ε) WeightedReduction.C :=
  match reply with
  | .error primary => .error (some primary)
  | .ok scores =>
    match WeightedReduction.run WeightedReduction.sourceOperation
        (scores.map (·, (0 : Rat))) weights with
    | none => .error none
    | some total => .ok total

def observed (decode : List Rat → List Rat) (rows : List (Rat × Nat)) : List Rat :=
  decode (rows.map Prod.fst)

theorem source_readback (values : List Rat) :
    cpuZ values = values ∧ cpuPauli values = values ∧
      observed metalReadback values.zipIdx = values ∧ observed cudaReadback values.zipIdx = values := by
  exact ⟨rfl, rfl, List.zipIdx_map_fst 0 values, List.zipIdx_map_fst 0 values⟩

theorem public_preserves_complex_weights (values : List Rat) (weights : List WeightedReduction.C)
    (shape : values.length = weights.length) :
    let expected := WeightedReduction.reference (values.map (·, (0 : Rat))) weights
    publicResult (ε := ε) (.ok (cpuZ values)) weights = .ok expected ∧
    publicResult (ε := ε) (.ok (cpuPauli values)) weights = .ok expected ∧
    publicResult (ε := ε)
        ((collect metalSlot metalAbort 0 ((gpuPauliMasks values).map Except.ok)).map
          (observed metalReadback))
        weights = .ok expected ∧
    publicResult (ε := ε)
        ((collect cudaSlot cudaAbort 0 ((gpuPauliMasks values).map Except.ok)).map
          (observed cudaReadback))
        weights = .ok expected := by
  obtain ⟨metal, cuda⟩ := emitted_slots (ε := ε) values
  obtain ⟨cpu1, cpu2, metalRead, cudaRead⟩ := source_readback values
  have weight := WeightedReduction.source_matches (values.map (·, (0 : Rat))) weights
    (by simpa using shape)
  have maskOrder : gpuPauliMasks values = values := rfl
  rw [maskOrder, metal, cuda]
  simp [publicResult, Except.map, cpu1, cpu2, metalRead, cudaRead, weight]

theorem rejected_public_result (failure : ε)
    (weights : List WeightedReduction.C) (pre : List Rat) (tail : List (Except ε Rat)) :
    publicResult ((collect metalSlot metalAbort 0 (pre.map Except.ok ++ .error failure :: tail)).map
        (observed metalReadback)) weights = .error (some failure) ∧
    publicResult ((collect cudaSlot cudaAbort 0 (pre.map Except.ok ++ .error failure :: tail)).map
        (observed cudaReadback)) weights = .error (some failure) ∧
    publicResult (.error failure) weights = .error (some failure) := by
  obtain ⟨metal, cuda⟩ := emitted_first_failure pre failure tail
  rw [metal, cuda]
  exact ⟨rfl, rfl, rfl⟩

#print axioms slot_contents
#print axioms public_preserves_complex_weights
#print axioms rejected_public_result
end PreparedEgress
