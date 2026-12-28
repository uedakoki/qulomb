import ActualCompactBoundary
import TerminalRoutes

namespace CompactBoundary

-- Model of the reviewed validate_metadata branch, over-approximating u16 by Nat.
theorem qubit_width_matches_v1 (width : Nat) :
    (¬ (width = 0 ∨ width > sourceMaxQubits)) ↔ 1 ≤ width ∧ width ≤ 63 := by
  unfold sourceMaxQubits
  omega

-- The same live usize constant controls decoder admission and both producers.
theorem entry_limit_matches_v1 : sourceEntryLimit = 2 ^ 24 := by decide

#print axioms entry_limit_matches_v1
#print axioms qubit_width_matches_v1

theorem crc_precedes_table_and_allocation (good : Gate → Bool)
    (envelope : good .prefix = true) (layout : good .layout = true) (crc : good .crc = false) :
    firstFailure good sourceFrame = some .crc ∧
      completed good sourceFrame = [.prefix, .layout] := by
  exact first_failed_gate good [.prefix, .layout] _ _ (by simp [envelope, layout]) crc

theorem table_precedes_sparse_allocation (good : Gate → Bool)
    (earlier : ∀ g ∈ [.prefix, .layout, .crc, .frameMetadata], good g = true)
    (table : good .table = false) :
    firstFailure good sourceFrame = some .table ∧
      completed good sourceFrame = [.prefix, .layout, .crc, .frameMetadata] :=
  first_failed_gate good [.prefix, .layout, .crc, .frameMetadata] _ _ earlier table

theorem mismatched_request_precedes_dense_allocation (good : Gate → Bool)
    (decoded : good .decode = true) (request : good .request = false) :
    firstFailure good sourceDense = some .request ∧ completed good sourceDense = [.decode] :=
  first_failed_gate good [.decode] _ _ (by simp [decoded]) request

-- Translation is on the error branch of the verified fallible barrier, before
-- any ndarray is exposed; "translate" labels that barrier, not an Ok exposure.
theorem rejected_decode_never_publishes_array (good : Gate → Bool)
    (input : good .input = true) (producer : good .producer = true)
    (decode : good .decode = false) :
    firstFailure good sourceExtension = some .decode ∧
      completed good sourceExtension = [.input, .producer] :=
  first_failed_gate good [.input, .producer] _ _ (by simp [input, producer]) decode

theorem rejected_frame_not_retried (device : String) (f64 : Bool) (shots : Nat)
    (native : device = "cpu" ∨ device = "metal") (mode : ¬ (device = "cpu" ∧ f64))
    (positive : 0 < shots) (width : shots ≤ 2^32 - 1) :
    TerminalRoutes.Action.multinomial ∉
      TerminalRoutes.sourceStandard device f64 shots .other := by
  intro acted
  have wrong := (TerminalRoutes.native_standard_fallback_code device f64 shots .other native mode
    positive width).mp acted
  cases wrong

#print axioms crc_precedes_table_and_allocation
#print axioms table_precedes_sparse_allocation
#print axioms mismatched_request_precedes_dense_allocation
#print axioms rejected_decode_never_publishes_array
#print axioms rejected_frame_not_retried
end CompactBoundary
