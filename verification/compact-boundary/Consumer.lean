import Producer
import Source

namespace CompactConsumer
open CompactBoundary CompactProducer FrameRows

-- Preserve the stages relevant to the caller. Individual Rust diagnostic
-- payloads within a layout or table error are not erased by the real API.
inductive CodecFault
  | prefix | layout | checksum | qubits | rows | indexWidth | countWidth | shots | sparseAllocation
  deriving DecidableEq

inductive Fault
  | codec (why : CodecFault) | requestMismatch | denseAllocation
  deriving DecidableEq

structure Layout where
  metadata : Metadata
  entries : Nat
  indexWidth : Nat
  countWidth : Nat

structure Wire where
  precision : Nat → Option Nat
  stochastic : Nat → Bool
  -- Indexing here is from the beginning of the same borrowed frame.
  positions : List Nat
  limit : Nat
  maxQubits : Nat

private def fieldOffset (field : HeaderField) : Nat :=
  ((header.takeWhile fun earlier => decide (earlier ≠ field)).map headerFieldWidths).sum

private def headerBytes : Nat := (header.map headerFieldWidths).sum

def v1 : Wire where
  precision tag := if tag = 1 then some 1 else if tag = 2 then some 2 else none
  stochastic tag := decide (tag = 1)
  positions := [.precision, .strategy, .qubits, .entries, .shots].map fieldOffset
  limit := 2^24
  maxQubits := 63

def actual : Wire :=
  ⟨sourceDecodePrecision, sourceDecodeStochastic, sourceLayoutOffsets,
    sourceEntryLimit, sourceMaxQubits⟩

theorem source_wire : actual = v1 := by
  have p : sourceDecodePrecision = v1.precision := by
    funext tag
    simp [sourceDecodePrecision, v1]
  have s : sourceDecodeStochastic = v1.stochastic := by
    funext tag
    simp [sourceDecodeStochastic, v1]
  have o : sourceLayoutOffsets = v1.positions := by decide
  have m : sourceMaxQubits = 63 := by decide
  simp [actual, p, s, o, entry_limit_matches_v1, m, v1]

def readLayout (wire : Wire) (raw : List Nat) : Except CodecFault Layout :=
  let b := atByte raw
  let iw := b (fieldOffset .indexWidth)
  let cw := b (fieldOffset .countWidth)
  if raw.length < headerBytes + 4 then .error .prefix
  else if littleEndian b (fieldOffset .magic) 4 ≠ 0x434e4c51 ∨
      b (fieldOffset .version) ≠ 1 ∨ b (fieldOffset .headerSize) ≠ headerBytes ∨
      ¬ (iw = 4 ∨ iw = 8) ∨ ¬ (cw = 4 ∨ cw = 8) then .error .layout
  else match wire.positions with
  | [p, s, q, count, shots] =>
    match wire.precision (b p) with
    | none => .error .layout
    | some precision =>
      let n := littleEndian b count 8
      if !wire.stochastic (b s) ∨ littleEndian b (fieldOffset .qubits - 2) 2 ≠ 0 ∨
          littleEndian b (fieldOffset .entries - 2) 2 ≠ 0 ∨
          wire.limit < n ∨ raw.length ≠ headerBytes + n * (iw+cw) + 4 then .error .layout
      else .ok ⟨⟨precision, littleEndian b q 2, littleEndian b shots 8⟩, n, iw, cw⟩
  | _ => .error .layout

def rowsOf (raw : List Nat) (layout : Layout) : List Row :=
  readRows (atByte raw) layout.entries layout.indexWidth layout.countWidth

def validate (wire : Wire) (checksum : Checksum) (raw : List Nat) (l : Layout) :
    Except CodecFault Unit :=
  let stop := raw.length - 4
  if raw.drop stop ≠ checksumBytes checksum (raw.take stop) then .error .checksum
  else if l.metadata.qubits = 0 ∨ l.metadata.qubits > wire.maxQubits then .error .qubits
  else match scan (2^l.metadata.qubits) (2^64) {} (rowsOf raw l) with
  | .error _ => .error .rows
  | .ok summary =>
    if l.indexWidth ≠ canonicalWidth (summary.previous.getD 0) then .error .indexWidth
    else if l.countWidth ≠ canonicalWidth summary.maxCount then .error .countWidth
    else if summary.total ≠ l.metadata.shots ∨ (l.metadata.shots = 0 ∧ l.entries ≠ 0) then
      .error .shots
    else .ok ()

def agrees (l : Metadata) (requested : Metadata) : Prop :=
  l.precision = requested.precision ∧ l.qubits = requested.qubits ∧ l.shots = requested.shots

instance (l requested : Metadata) : Decidable (agrees l requested) :=
  inferInstanceAs (Decidable
    (l.precision = requested.precision ∧ l.qubits = requested.qubits ∧ l.shots = requested.shots))

-- As in the actual codec, the reserve is after the scan, then the same
-- immutable bytes and dimensions are read again. The real allocator is
-- external; its success/failure is not inferred from the frame.
def decode (w : Wire) (checksum : Checksum) (raw : List Nat) (sparseOk : Bool) :
    Except CodecFault (Layout × List Row) := do
  let l ← readLayout w raw
  validate w checksum raw l
  if sparseOk then pure (l,rowsOf raw l) else .error .sparseAllocation

abbrev Public := List Nat × (Nat → Option Nat)

def consume (w : Wire) (checksum : Checksum) (raw : List Nat) (requested : Metadata)
    (sparseOk denseOk : Bool) : Except Fault Public :=
  match decode w checksum raw sparseOk with
  | .error failure => .error (.codec failure)
  | .ok (layout, rows) =>
    if agrees layout.metadata requested then
      if denseOk then
        .ok (dense (2^requested.qubits) rows, publicCount (2^requested.qubits) rows)
      else .error .denseAllocation
    else .error .requestMismatch

private theorem validated_table (w : Wire) (checksum : Checksum) (raw : List Nat) (l : Layout)
    (success : validate w checksum raw l = .ok ()) :
    legal (2^l.metadata.qubits) none (rowsOf raw l) ∧ mass (rowsOf raw l) = l.metadata.shots := by
  unfold validate at success
  dsimp only at success
  split at success
  · contradiction
  split at success
  · contradiction
  split at success
  · contradiction
  · rename_i summary scanned
    have spec := (scan_spec (seed := ({} : Summary)) (by decide : ({} : Summary).total < 2^64)).mp scanned
    split at success
    · contradiction
    split at success
    · contradiction
    split at success
    · contradiction
    · rename_i accepted
      have ht := spec.2.2
      have goodTotal : summary.total = l.metadata.shots :=
        Classical.byContradiction (fun h => accepted (Or.inl h))
      rw [ht] at goodTotal
      exact ⟨spec.1, by simpa using goodTotal⟩

theorem successful_frame (w : Wire) (checksum : Checksum) (raw : List Nat)
    (request : Metadata) (layout : Layout) (published : Public)
    (header : readLayout w raw = .ok layout)
    (shots : request.shots < 2^32)
    (result : consume w checksum raw request true true = .ok published) :
    agrees layout.metadata request ∧
      published.1 = dense (2^request.qubits) (rowsOf raw layout) ∧
      published.1.sum = request.shots ∧
      (∀ key, published.2 key =
        ((rowsOf raw layout).find? (fun k => k.key == key)).map Row.count) ∧
      (∀ row ∈ rowsOf raw layout, row.count < 2^32) := by
  unfold consume decode at result
  simp only [header, Bind.bind, Except.bind] at result
  cases v : validate w checksum raw layout with
  | error e => simp [v] at result
  | ok passed =>
    cases passed
    simp only [v, ite_true, Pure.pure, Except.pure] at result
    split at result
    · rename_i agreement
      have same := Except.ok.inj result
      subst published
      have legalRows := validated_table w checksum raw layout v
      have bound := agreement.2.1
      have total := agreement.2.2
      rw [bound, total] at legalRows
      exact ⟨agreement, rfl,
        (dense_conserves _ _ legalRows.1).trans legalRows.2,
        public_exact _ _ legalRows.1,
        admitted_counts_fit _ _ legalRows.2 shots⟩
    · contradiction

theorem publish_exact (w : Wire) (checksum : Checksum) (raw : List Nat)
    (request : Metadata) (layout : Layout)
    (header : readLayout w raw = .ok layout) (validated : validate w checksum raw layout = .ok ())
    (agreed : agrees layout.metadata request) :
    consume w checksum raw request true true =
      .ok (dense (2^request.qubits) (rowsOf raw layout),
        publicCount (2^request.qubits) (rowsOf raw layout)) := by
  simp [consume, decode, header, validated, agreed, Bind.bind, Except.bind, Pure.pure, Except.pure]

theorem first_codec_failure (w : Wire) (checksum : Checksum) (raw : List Nat)
    (request : Metadata) (sparseOk denseOk : Bool) (fault : CodecFault)
    (failed : decode w checksum raw sparseOk = .error fault) :
    consume w checksum raw request sparseOk denseOk = .error (.codec fault) := by
  simp [consume, failed]

theorem first_request_mismatch (w : Wire) (checksum : Checksum) (raw : List Nat)
    (request : Metadata) (layout : Layout) (rows : List Row) (sparseOk denseOk : Bool)
    (decoded : decode w checksum raw sparseOk = .ok (layout,rows))
    (bad : ¬ agrees layout.metadata request) :
    consume w checksum raw request sparseOk denseOk = .error .requestMismatch := by
  simp [consume, decoded, bad]

theorem crc_first (w : Wire) (checksum : Checksum) (raw : List Nat) (l : Layout)
    (header : readLayout w raw = .ok l)
    (bad : raw.drop (raw.length-4) ≠ checksumBytes checksum (raw.take (raw.length-4))) :
    decode w checksum raw sparseOk = .error .checksum := by
  simp [decode, header, validate, bad, Bind.bind, Except.bind]

-- The two Rust variants have the same stable public runtime category.
-- There is no capability code on either branch, unlike the one permitted
-- same-backend multinomial alternate. Allocation is separately modeled.
def routeReply : Fault → TerminalRoutes.Reply
  | .codec _ | .requestMismatch =>
    if sourceFrameErrorCode = "unsupported_capability" then .unsupported none else .other
  | .denseAllocation => .other

theorem source_failure_no_retry (checksum : Checksum) (raw : List Nat)
    (request : Metadata) (sparseOk denseOk f64 : Bool) (device : String) (fault : Fault)
    (native : device = "cpu" ∨ device = "metal") (mode : ¬ (device = "cpu" ∧ f64))
    (positive : 0 < request.shots) (width : request.shots ≤ 2^32-1)
    (failed : consume actual checksum raw request sparseOk denseOk = .error fault) :
    consume actual checksum raw request sparseOk denseOk = .error fault ∧
    sourceFrameErrorCode = "backend_execution_failed" ∧ sourceFrameErrorCategory = "runtime" ∧
    TerminalRoutes.sourceStandard device f64 request.shots (routeReply fault) =
      [.convert, .nextNativeSeed, .nativeCount, .propagate] := by
  refine ⟨failed, by decide, by decide, ?_⟩
  have other : routeReply fault = .other := by cases fault <;> rfl
  have eligible : device ∈ sourceNativeDevices := by
    simpa [sourceNativeDevices] using native
  have hostFits : request.shots ≤ hostLimit := by
    simp only [hostLimit]
    omega
  have nativeFits : request.shots ≤ nativeLimit := width
  simp [TerminalRoutes.sourceStandard, eligible, Nat.ne_of_gt positive, mode, nativeFits, hostFits,
    other, Nat.not_lt_of_ge]

end CompactConsumer
