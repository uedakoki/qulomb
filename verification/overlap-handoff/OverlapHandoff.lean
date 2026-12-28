namespace OverlapHandoff

open Overlap

-- Once raw f32 or f64 has been decoded and the supported widening is exact,
-- the readonly adapter adds neither basis reordering nor mass repair.
theorem vector_keeps_basis (v : List C) (i : Nat) :
    (sourceVector v)[i]? = v[i]? := by rfl

theorem transported_pair (n : Nat) (kr ki br bi : List Rat)
    (hkr : kr.length = 2^n) (hki : ki.length = 2^n)
    (hbr : br.length = 2^n) (hbi : bi.length = 2^n) :
    let k := HostStateNumbers.sourceAmp kr ki
    let b := HostStateNumbers.sourceAmp br bi
    let paired := (sourceVector b).zip (sourceVector k)
    paired.length = 2^n ∧ pyValue paired = reference (b.zip k) := by
  change (HostStateNumbers.sourceAmp br bi |>.zip (HostStateNumbers.sourceAmp kr ki)).length
      = 2^n ∧ pyValue ((HostStateNumbers.sourceAmp br bi).zip (HostStateNumbers.sourceAmp kr ki))
      = reference ((HostStateNumbers.sourceAmp br bi).zip (HostStateNumbers.sourceAmp kr ki))
  exact ⟨no_truncation n (HostStateNumbers.amplitude_shape kr ki n hkr hki)
    (HostStateNumbers.amplitude_shape br bi n hbr hbi), single _⟩

-- The checked native stages supply their actual resource/error alternatives.
-- Success of the remaining runtime/library operations is not assumed here.
theorem ordinary_routes_stop : sourceStops = [true, true, true] := by rfl

def sourceRun (stop : Bool) :
    List (Except E Unit) → Except E (List C) → Except E (List C)
  | [], materialized => materialized
  | .error e :: rest, materialized =>
      if stop then .error e else sourceRun stop rest materialized
  | .ok () :: rest, materialized => sourceRun stop rest materialized

theorem first_run_error (checks : List (Except E Unit)) (failure : E)
    (rest : List (Except E Unit)) (materialized : Except E (List C))
    (clean : ∀ step ∈ checks, step = .ok ()) :
    sourceRun true (checks ++ .error failure :: rest) materialized = .error failure := by
  induction checks with
  | nil => rfl
  | cons next tail ih =>
    have pass := clean next (by simp)
    have passed : ∀ step ∈ tail, step = .ok () := by
      intro step member
      exact clean step (by simp [member])
    simp [pass, sourceRun, ih passed]

theorem failed_bra_no_public_sum (stop : Bool) (route : stop ∈ sourceStops)
    (checks : List (Except E Unit))
    (failure : E) (rest : List (Except E Unit))
    (materialized : Except E (List C)) (ket : Except E (List C))
    (weight z : C) (later : List (Job E))
    (clean : ∀ step ∈ checks, step = .ok ()) :
    pyLoop ((ket, sourceRun stop (checks ++ .error failure :: rest) materialized, weight) :: later) z =
      match ket with
      | .error earlier => .error earlier
      | .ok _ => .error failure := by
  have stopped : stop = true := by simpa [ordinary_routes_stop] using route
  subst stop
  rw [first_run_error checks failure rest materialized clean]
  cases ket <;> rfl

#print axioms vector_keeps_basis
#print axioms transported_pair
#print axioms ordinary_routes_stop
#print axioms first_run_error
#print axioms failed_bra_no_public_sum

end OverlapHandoff
