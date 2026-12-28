import TerminalHeader
import ConcurrentSampler

namespace TerminalBatch
open CompactConsumer CompactProducer ConcurrentSampler TerminalRoutes

-- Called only after conversion and a native attempt. Keep the cursor returned
-- by that attempt, including any consumed seed, even if decoding fails.
structure Frame where
  bytes : List Nat
  sparse : Bool
  dense : Bool

abbrev Attempt (S A : Type) := S → A × Metadata → S × Frame

def pending (crc : Checksum) (attempt : Attempt S A) : Base S (A × Metadata) Fault Public :=
  fun cursor req =>
    let (next, frame) := attempt cursor req
    (next, consume actual crc frame.bytes req.2 frame.sparse frame.dense)

-- Distinguish the first malformed field from a valid frame for another request.
-- In particular, a failed sparse allocation precedes the metadata comparison.
inductive Rejected (crc : Checksum) (f : Frame) (req : Metadata) : Fault → Prop
  | header (why) (bad : readLayout actual f.bytes = .error why) : Rejected crc f req (.codec why)
  | crcMismatch (l) (read : readLayout actual f.bytes = .ok l)
      (bad : f.bytes.drop (f.bytes.length-4) ≠ checksumBytes crc (f.bytes.take (f.bytes.length-4))) :
      Rejected crc f req (.codec .checksum)
  | invalid (l why) (read : readLayout actual f.bytes = .ok l)
      (bad : validate actual crc f.bytes l = .error why) : Rejected crc f req (.codec why)
  | mismatch (l rows) (read : decode actual crc f.bytes f.sparse = .ok (l,rows))
      (bad : ¬ agrees l.metadata req) : Rejected crc f req .requestMismatch
  | allocation (l) (read : readLayout actual f.bytes = .ok l)
      (ok : validate actual crc f.bytes l = .ok ()) (failed : f.sparse = false) :
      Rejected crc f req (.codec .sparseAllocation)
  | dense (l rows) (read : decode actual crc f.bytes f.sparse = .ok (l,rows))
      (ok : agrees l.metadata req) (failed : f.dense = false) : Rejected crc f req .denseAllocation

theorem rejected_iff (crc : Checksum) (f : Frame) (req : Metadata) (why : Fault) :
    Rejected crc f req why ↔ consume actual crc f.bytes req f.sparse f.dense = .error why := by
  constructor
  · intro rejected
    cases rejected with
    | header why bad => apply first_codec_failure; simp [decode, bad, Bind.bind, Except.bind]
    | crcMismatch l read bad => exact first_codec_failure _ _ _ _ _ _ _ (crc_first _ _ _ _ read bad)
    | invalid l why read bad =>
      apply first_codec_failure; simp [decode, read, bad, Bind.bind, Except.bind]
    | mismatch l rows read bad => exact first_request_mismatch _ _ _ _ _ _ _ _ read bad
    | allocation l read ok failed =>
      apply first_codec_failure; simp [decode, read, ok, failed, Bind.bind, Except.bind]
    | dense l rows read ok failed => simp [consume, read, ok, failed]
  · intro err
    unfold consume at err
    cases dec : decode actual crc f.bytes f.sparse with
    | error fault =>
      rw [dec] at err
      cases err
      unfold decode at dec
      cases hdr : readLayout actual f.bytes with
      | error why =>
        simp [hdr, Bind.bind, Except.bind] at dec
        subst fault
        exact .header _ hdr
      | ok l =>
        cases check : validate actual crc f.bytes l with
        | error why =>
          simp [hdr, check, Bind.bind, Except.bind] at dec
          subst fault
          exact .invalid _ _ hdr check
        | ok u =>
          cases u
          cases alloc : f.sparse <;> simp [hdr, check, alloc, Bind.bind, Except.bind,
            Pure.pure, Except.pure] at dec
          subst fault
          exact .allocation _ hdr check alloc
    | ok pair =>
      rcases pair with ⟨l,rows⟩
      by_cases agree : agrees l.metadata req
      · cases alloc : f.dense <;> simp [dec, agree, alloc] at err
        subst why
        exact .dense _ _ dec agree alloc
      · simp [dec, agree] at err
        subst why
        exact .mismatch _ _ dec agree

theorem stop_batch (crc : Checksum) (circuit state : Attempt S A) (factory : Bool)
    (start reached next : S) (prior : List (A × Metadata)) (values : List Public)
    (subject : A) (req : Metadata) (frame : Frame) (why : Fault) (tail : List (Pull (A × Metadata) Fault))
    (device : String) (f64 : Bool) (native : device = "cpu" ∨ device = "metal")
    (mode : ¬ (device = "cpu" ∧ f64)) (positive : 0 < req.shots) (limit : req.shots < 2^32)
    (ordered : Seen (if factory then pending crc state else pending crc circuit)
      start prior reached values)
    (attempted : (if factory then state else circuit) reached (subject, req) = (next, frame))
    (bad : Rejected crc frame req why) :
    sourceStandard device f64 req.shots (routeReply why) =
      [.convert, .nextNativeSeed, .nativeCount, .propagate] ∧
    observe factory (pending crc circuit) (pending crc state) start
      (prior.map Pull.item ++ .item (subject, req) :: tail) =
        ⟨next, pulls prior ++ [.pull, .sample (subject, req)], .error why⟩ := by
  have failed := (rejected_iff _ _ _ _).mp bad
  refine ⟨(source_failure_no_retry _ _ _ _ _ _ _ _ native mode positive (by omega) failed).2.2.2,
    first_public_error factory _ _ start reached next prior values (subject, req) why ordered ?_ tail⟩
  cases factory <;> simp at attempted <;> simp [pending, attempted, failed]

open FrameRows

private theorem max_column (rs : List Row) (col : Column) (acc : Nat) :
    rs.foldl (fun m r => max m (columnValue col r)) acc =
      max acc (maximum (rs.map (columnValue col))) := by
  induction rs generalizing acc with
  | nil => simp [maximum]
  | cons r rs ih => simp [ih, maximum, Nat.max_assoc]

private theorem checksum_ok (crc : Checksum) (fs : List (Nat × Nat)) :
    let raw := encodeFrame crc fs
    raw.drop (raw.length-4) = checksumBytes crc (raw.take (raw.length-4)) := by
  have len : (encodeFrame crc fs).length - 4 = (writeFields fs).length := by
    simp [encodeFrame, checksumBytes]
  dsimp only
  rw [len, encodeFrame, List.drop_left, List.take_left]

-- Starting at the same producer bytes, derive the two
-- canonical widths, checksum, ordered scan and total from the producer.
theorem chosen_public (crc : Checksum) (req : Metadata) (chosen : List Nat)
    (valid : ∀ k ∈ chosen, k < 2^req.qubits) (total : chosen.length = req.shots)
    (native : req.shots < 2^32) (positive : 0 < req.shots)
    (qubits : 0 < req.qubits) (width : req.qubits ≤ 63)
    (prec : req.precision = 1 ∨ req.precision = 2) :
    let rs := denseRows 0 (TerminalHistogram.counts (2^req.qubits) chosen)
    let raw := encodeFrame crc (sourceFrameFields req rs)
    rs.length ≤ 2^24 →
      ∃ pub, consume actual crc raw req true true = .ok pub ∧
        pub.1.sum = req.shots ∧ ∀ k, pub.2 k =
          if chosen.count k = 0 then none else some (chosen.count k) := by
  intro rs raw cap
  let l : Layout := ⟨req, rs.length, columnWidth rs .index, columnWidth rs .count⟩
  have legalRows : legal (2^req.qubits) none rs := by
    refine ⟨?_, dense_rows_sorted _ _⟩
    intro row hr
    obtain ⟨j, atJ, key, pos⟩ := (dense_member _ _ _).mp hr
    simp only [TerminalHistogram.counts, List.getElem?_ofFn] at atJ
    split at atJ
    · exact ⟨by omega, by omega, by simp [acceptedAfter]⟩
    · contradiction
  have massEq : mass rs = req.shots := (dense_rows_mass _ _).trans
    ((TerminalHistogram.preserves_shots _ chosen valid).trans total)
  have rowFit : ∀ r ∈ rs, r.key < 2^64 ∧ r.count < 2^64 := by
    intro r hr
    have bound := (legalRows.1 r hr).2.1
    have maxKey := Nat.pow_le_pow_right (n := 2) (by decide) width
    have count := CompactBoundary.admitted_counts_fit _ _ massEq native r hr
    omega
  have hdr : readLayout actual raw = .ok l := read_header crc req rs prec cap
    (v1_fields_fit req rs prec width cap (by omega) rowFit)
  have parsed : rowsOf raw l = rs := canonical_rows_at_egress crc req rs rowFit
  let summary : Summary := ⟨expectedPrevious none rs, req.shots,
      rs.foldl (fun acc r => max acc r.count) 0⟩
  have scanOk : scan (2^req.qubits) (2^64) {} rs = .ok summary := by
    apply (scan_spec (by decide : ({} : Summary).total < 2^64)).mpr
    exact ⟨legalRows, by simp [massEq]; omega, by simp [summary, massEq]⟩
  have index : l.indexWidth = canonicalWidth (summary.previous.getD 0) := by
    change columnWidth rs .index = canonicalWidth ((expectedPrevious none rs).getD 0)
    rw [last_is_max (seed := {}) legalRows]
    have h := max_column rs .index 0
    simpa [columnWidth, columnValue] using congrArg canonicalWidth h.symm
  have count : l.countWidth = canonicalWidth summary.maxCount := by
    simpa [l, columnWidth, columnValue, summary] using
      congrArg canonicalWidth (max_column rs .count 0).symm
  have passed : validate actual crc raw l = .ok () := by
    have maxQ : actual.maxQubits = 63 := rfl
    have good : raw.drop (raw.length-4) = checksumBytes crc (raw.take (raw.length-4)) :=
      checksum_ok _ _
    unfold validate
    simp only [good, ne_eq, not_true_eq_false, ↓reduceIte, parsed, maxQ, show l.metadata = req by rfl,
      Nat.ne_of_gt qubits, Nat.not_lt_of_ge width, or_self, scanOk, index, count,
      show summary.total = req.shots by rfl, Nat.ne_of_gt positive, false_and]
  exact ⟨_, publish_exact _ _ _ _ _ hdr passed ⟨rfl,rfl,rfl⟩,
    source_metal_histogram_public crc req chosen valid total native width⟩

-- Reusing exactly the same accepted bytes for a different request must
-- stop before dense allocation, even with unchanged shots and row sum.
theorem changed_request (crc : Checksum) (raw : List Nat) (a b : Metadata) (pub : Public)
    (ok : consume actual crc raw a true true = .ok pub)
    (changed : a ≠ b) (denseOk : Bool) :
    Rejected crc ⟨raw,true,denseOk⟩ b .requestMismatch := by
  unfold consume at ok
  cases dec : decode actual crc raw true with
  | error e => simp [dec] at ok
  | ok pair =>
    rcases pair with ⟨l,rs⟩
    have same : agrees l.metadata a := by
      apply Classical.byContradiction
      intro no
      simp [dec, no] at ok
    refine .mismatch l rs dec ?_
    intro also
    apply changed
    cases a; cases b
    simp [agrees] at same also
    grind

end TerminalBatch
