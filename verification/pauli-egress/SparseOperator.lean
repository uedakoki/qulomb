namespace SparseOperator

theorem sourceParse_encodes (tag : Tag) (q : Nat) (nonIdentity : tag ≠ .i) :
    sourceParse (glyph tag, q) = some (tag, q) := by
  cases tag <;> simp_all [sourceParse, glyph]

private theorem parse_filtered (term : Term) :
    sourceGeneralTerm term = some (term.filter fun factor => factor.1 != .i) := by
  induction term with
  | nil => rfl
  | cons factor rest ih =>
    rcases factor with ⟨tag, q⟩
    cases tag <;> simp_all [sourceGeneralTerm, sourceParse, glyph, List.mapM_cons]

theorem general_slot (terms : List Term) (i : Nat) :
    (terms.map sourceGeneralTerm)[i]? =
      terms[i]?.map (some ∘ (List.filter fun factor => factor.1 != .i)) := by
  rw [List.getElem?_map]
  cases terms[i]? <;> simp [parse_filtered]

theorem z_slot (terms : List Term) (i : Nat) :
    (terms.map sourceZTerm)[i]? =
      terms[i]?.map (fun term => (term.filter fun factor => factor.1 == .z).map Prod.snd) := by
  rw [List.getElem?_map]
  rfl

theorem empty_term_keeps_slot (terms : List Term) (i : Nat)
    (identity : terms[i]? = some []) :
    (terms.map sourceGeneralTerm)[i]? = some (some []) ∧
    (terms.map sourceZTerm)[i]? = some [] := by
  rw [general_slot, z_slot, identity]
  exact ⟨rfl, rfl⟩

theorem range_check_iff (width : Nat) (terms : List Term) :
    sourceInRange width terms = true ↔
      ∀ term ∈ terms, ∀ factor ∈ term, factor.2 < width := by
  simp [sourceInRange, List.all_eq_true]

theorem malformed_skips_prepare (width : Nat) (terms : List Term)
    (prepare : List Term → Except Error A)
    (term : Term) (member : term ∈ terms)
    (factor : Tag × Nat) (inside : factor ∈ term) (outside : width ≤ factor.2) :
    sourceEstimate width terms prepare = .error .index := by
  have rejected : sourceInRange width terms = false := by
    cases h : sourceInRange width terms
    · rfl
    · have hq := (range_check_iff width terms).mp h term member factor inside
      omega
  simp [sourceEstimate, rejected]

theorem sort_preserves_support (original sorted : Term) (sort : original.Perm sorted)
    (q : Tag × Nat) : q ∈ sorted ↔ q ∈ original := sort.mem_iff.symm

theorem positional_coefficients (terms : List (Term × WeightedReduction.C))
    (score : Term → WeightedReduction.C) :
    (terms.mapM (fun row => (sourceGeneralTerm row.1).map score)).map
        (fun scores => WeightedReduction.run WeightedReduction.sourceOperation
          scores (terms.map Prod.snd)) =
      some (some (WeightedReduction.reference
        (terms.map (fun row => score (row.1.filter fun factor => factor.1 != .i)))
        (terms.map Prod.snd))) := by
  have transform : terms.mapM (fun row => (sourceGeneralTerm row.1).map score) =
        some (terms.map (fun row => score (row.1.filter fun factor => factor.1 != .i))) := by
    induction terms with
    | nil => rfl
    | cons row rows ih =>
      rw [List.mapM_cons, parse_filtered, Option.map_some, ih]
      rfl
  rw [transform, Option.map_some, WeightedReduction.source_matches]
  simp

end SparseOperator
