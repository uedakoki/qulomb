namespace RawPublication

-- Source-produced pairs are stored in the original bit representation; the
-- two components are not rounded, renormalized, or reindexed at this boundary.
theorem published_shape_and_basis (input : Except E U) (run : U → Except E (List A × List A))
    (reserve : Nat → Except E Unit) (translate : E → F) (request : U)
    (real imag : List A) (width n i : Nat)
    (hinput : input = .ok request) (hrun : run request = .ok (real, imag))
    (hreserve : reserve (2^n * width) = .ok ())
    (hr : real.length = 2^n) (hi : imag.length = 2^n)
    (idx : i < 2^n) :
    ∃ host, sourcePublish input run reserve width translate = .ok host ∧
      host.length = 2^n ∧ host[i]? = some (real[i]'(hr ▸ idx), imag[i]'(hi ▸ idx)) := by
  refine ⟨HostStateNumbers.sourceAmp real imag, ?_, ?_, ?_⟩
  · simp [sourcePublish, hinput, hrun, hr, hreserve]
  · exact HostStateNumbers.amplitude_shape real imag n hr hi
  · exact HostStateNumbers.amplitude_index real imag i (hr ▸ idx) (hi ▸ idx)

theorem input_failure_skips_execution (run : U → Except E (List A × List A))
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) (e : E) :
    sourcePublish (.error e) run reserve width translate = .error (translate e) := rfl

theorem kernel_failure_skips_materialization (run : U → Except E (List A × List A))
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) (request : U)
    (e : E) (hrun : run request = .error e) :
    sourcePublish (.ok request) run reserve width translate = .error (translate e) := by
  simp [sourcePublish, hrun]

theorem materialization_failure_skips_publication (run : U → Except E (List A × List A))
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) (request : U)
    (real imag : List A) (e : E) (hrun : run request = .ok (real, imag))
    (hreserve : reserve (real.length * width) = .error e) :
    sourcePublish (.ok request) run reserve width translate = .error (translate e) := by
  simp [sourcePublish, hrun, hreserve]

-- A generation labels a distinct owned value, not a concrete memory address.
-- A view refers to the generation it borrowed, even after the wrapper dies.
def successAt (call : Except F A × Nat) : Option (Nat × A) :=
  match call with
  | (.ok value, ordinal) => some (ordinal, value)
  | (.error _, _) => none

def publishedAfter (prior : List (Nat × A)) (start : Nat) (calls : List (Except F A)) :
    List (Nat × A) :=
  prior ++ (calls.zipIdx start).filterMap successAt

theorem view_retains_result (prior : List (Nat × A)) (start : Nat) (calls : List (Except F A))
    (i : Nat) (hi : i < prior.length) :
    (publishedAfter prior start calls)[i]? = prior[i]? := by
  unfold publishedAfter
  rw [List.getElem?_append_left hi]

theorem failed_call_does_not_publish (prior : List (Nat × A)) (start : Nat)
    (e : F) (remaining : List (Except F A)) :
    publishedAfter prior start (.error e :: remaining) =
      publishedAfter prior (start + 1) remaining := by
  simp [publishedAfter, List.zipIdx_cons, List.filterMap_cons, successAt]

theorem successful_retry_uses_new_generation (prior : List (Nat × A)) (start : Nat)
    (e : F) (value : A) (remaining : List (Except F A)) :
    publishedAfter prior start (.error e :: .ok value :: remaining) =
      publishedAfter (prior ++ [(start + 1, value)]) (start + 2) remaining := by
  simp [publishedAfter, List.zipIdx_cons, List.filterMap_cons, successAt, List.append_assoc, Nat.add_assoc]

theorem later_generation_id (calls : List (Except F A)) (start : Nat) (i : Nat)
    (value : A) (atCall : calls[i]? = some (.ok value)) :
    ((calls.zipIdx start)[i]?).bind successAt = some (start + i, value) := by
  simp [List.getElem?_zipIdx, atCall, successAt]

-- Call ordinals label distinct generations only when the counter is
-- newer than every retained generation.
theorem later_generation_fresh (prior : List (Nat × A))
    (calls : List (Except F A)) (start i : Nat) (value : A)
    (older : ∀ old ∈ prior, old.1 < start)
    (atCall : calls[i]? = some (.ok value)) :
    ((calls.zipIdx start)[i]?).bind successAt = some (start + i, value) ∧
      ∀ old ∈ prior, old.1 ≠ start + i := by
  refine ⟨later_generation_id calls start i value atCall, ?_⟩
  intro old mem
  have lt := older old mem
  omega

-- The caller invokes the same request again. The two calls have their own
-- reached execution and reserve outcomes; this is not an automatic retry.
theorem after_failed_conversion_and_retry (prior : List (Nat × List (A × A)))
    (start : Nat) (request : U) (run rerun : U → Except E (List A × List A))
    (reserve rereserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (real imag retryReal retryImag : List A) (e : E)
    (hrun : run request = .ok (real, imag))
    (hreserve : reserve (real.length * width) = .error e)
    (hrerun : rerun request = .ok (retryReal, retryImag))
    (hrereserve : rereserve (retryReal.length * width) = .ok ()) :
    let fault := sourcePublish (.ok request) run reserve width translate
    let retry := sourcePublish (.ok request) rerun rereserve width translate
    fault = .error (translate e) ∧ retry = .ok (retryReal.zip retryImag) ∧
      publishedAfter prior start [fault, retry] = prior ++ [(start + 1, retryReal.zip retryImag)] := by
  have stopped := materialization_failure_skips_publication run reserve width translate request
    real imag e hrun hreserve
  have packed : sourcePublish (.ok request) rerun rereserve width translate =
      .ok (retryReal.zip retryImag) := by
    simp [sourcePublish, hrerun, hrereserve]
    rfl
  exact ⟨stopped, packed, by
    simp only [stopped, packed]
    simpa [publishedAfter] using
      successful_retry_uses_new_generation prior start (translate e) (retryReal.zip retryImag) []⟩

#print axioms published_shape_and_basis
#print axioms input_failure_skips_execution
#print axioms kernel_failure_skips_materialization
#print axioms materialization_failure_skips_publication
#print axioms view_retains_result
#print axioms failed_call_does_not_publish
#print axioms successful_retry_uses_new_generation
#print axioms later_generation_id
#print axioms later_generation_fresh
#print axioms after_failed_conversion_and_retry

end RawPublication
