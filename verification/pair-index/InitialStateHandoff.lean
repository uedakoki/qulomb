namespace InitialStateHandoff

/-- Narrowing applies to each component; successful splitting and public
    widening cannot replace that component by its original unrounded value. -/
theorem roundtrip_components (select : A → B) (widen : B → C)
    (values : List (A × A)) (i : Nat) :
    (sourceRoundtrip select widen values)[i]? =
      values[i]?.map (fun z => (widen (select z.1), widen (select z.2))) := by
  rw [sourceRoundtrip, List.getElem?_zipWith]
  simp only [List.getElem?_map]
  cases values[i]? <;> rfl

theorem payload_length (select : A → B) (widen : B → C) (values : List (A × A)) :
    (sourceRoundtrip select widen values).length = values.length := by
  simp [sourceRoundtrip]

/-- Once a normal typed array reaches the native boundary, its first
    content failure wins over requested precision or SoA reservation. -/
theorem admission_iff (n count : Nat) (finite norm dtype memory : Bool) :
    sourceAdmission n count finite norm dtype memory = .accepted ↔
      count = n ∧ finite = true ∧ norm = true ∧ dtype = true ∧ memory = true := by
  by_cases cardinality : count = n <;> cases finite <;> cases norm <;>
    cases dtype <;> cases memory <;> simp [sourceAdmission, cardinality]

theorem malformed_precedes_dtype (n count : Nat) (finite norm memory : Bool) :
    (count ≠ n ∨ finite = false ∨ norm = false) →
      sourceAdmission n count finite norm false memory =
        sourceAdmission n count finite norm true memory := by
  intro h
  rcases h with h | h | h
  · simp [sourceAdmission, h]
  · simp [sourceAdmission, h]
  · simp [sourceAdmission, h]

/-- The QURI cast removes dtype mismatch on the supported ndarray path.
    It does not rescue the already cast payload from native admission. -/
theorem quri_admission_iff (requested stored : Precision) (n count : Nat)
    (finiteAfterCast normAfterCast memory : Bool) :
    sourceAdmission n count finiteAfterCast normAfterCast
      (decide (sourcePrecision true requested stored = requested)) memory = .accepted ↔
      count = n ∧ finiteAfterCast = true ∧ normAfterCast = true ∧ memory = true := by
  rw [admission_iff]
  simp [sourcePrecision]

theorem python_mismatch (requested stored : Precision) (n : Nat) (memory : Bool)
    (mismatch : stored ≠ requested) :
    sourceAdmission n n true true
      (decide (sourcePrecision false requested stored = requested)) memory = .precision := by
  simp [sourceAdmission, sourcePrecision, mismatch]

abbrev Amp := Rat × Rat

def mass (values : List Amp) : Rat :=
  (values.map ScalarAngle.normSquared).sum

def entryChange (source target : Amp) : Rat :=
  (target.1 - source.1) * (target.1 + source.1) +
  (target.2 - source.2) * (target.2 + source.2)

/-- Signed, exact vector mass change induced by component quantization;
    not a claim about the finite norm accumulator's acceptance threshold. -/
theorem quantization_mass_delta (round : Rat → Rat) (values : List Amp) :
    mass (sourceRoundtrip round id values) - mass values =
      (values.map (fun z => entryChange z (round z.1, round z.2))).sum := by
  induction values with
  | nil => simp [mass, sourceRoundtrip, Rat.sub_self]
  | cons z rest ih =>
    change (ScalarAngle.normSquared (round z.1, round z.2) +
        mass (sourceRoundtrip round id rest)) - (ScalarAngle.normSquared z + mass rest) =
      entryChange z (round z.1, round z.2) +
        (rest.map (fun z => entryChange z (round z.1, round z.2))).sum
    rw [← ih]
    generalize mass (sourceRoundtrip round id rest) = m₁
    generalize mass rest = m₂
    unfold entryChange ScalarAngle.normSquared
    grind

end InitialStateHandoff
