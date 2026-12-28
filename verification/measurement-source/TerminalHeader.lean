import Consumer
import ProducerSource

namespace TerminalBatch
open CompactConsumer CompactProducer CompactBoundary FrameRows

private theorem field_at (fs : List (Nat × Nat)) (crc : Checksum) (fit : valuesFit fs)
    (i : Nat) (hi : i < fs.length) :
    littleEndian (atByte (encodeFrame crc fs)) (((fs.take i).map Prod.fst).sum) fs[i].1 =
      fs[i].2 := by
  let pre := writeFields (fs.take i)
  let part := digits fs[i].2 fs[i].1
  let post := writeFields (fs.drop (i+1)) ++ checksumBytes crc (writeFields fs)
  have eq : encodeFrame crc fs = pre ++ part ++ post := by
    have split := List.take_append_drop i fs
    rw [List.drop_eq_getElem_cons hi] at split
    dsimp only [encodeFrame]
    conv => lhs; lhs; arg 1; rw [← split]
    rw [write_append]
    simp only [pre, part, post, writeFields, List.append_assoc]
  rw [eq, ← write_length]
  have h := littleEndian_segment pre part post
  rw [show part.length = fs[i].1 from digits_length _ _] at h
  exact h.trans (read_digits _ _ (fit _ (List.getElem_mem hi)))

private theorem frame_length (crc : Checksum) (req : Metadata) (rs : List Row) :
    (encodeFrame crc (frameFields req rs)).length =
      32 + rs.length * (columnWidth rs .index + columnWidth rs .count) + 4 := by
  have body (xs : List Row) :
      ((xs.flatMap (serializeRow tableColumns (columnWidth rs))).map Prod.fst).sum =
        xs.length * (columnWidth rs .index + columnWidth rs .count) := by
    induction xs with
    | nil => simp
    | cons r xs ih =>
      rw [List.flatMap_cons, List.map_append, List.sum_append, ih, same_index_count]
      simp [Nat.succ_mul]; omega
  simp only [encodeFrame, List.length_append, checksumBytes, digits_length, write_length,
    frameFields, List.map_append, List.sum_append, body]
  rfl

-- Reducing the twelve header projections also checks the private decoder offsets.
set_option maxHeartbeats 800000 in
theorem read_header (crc : Checksum) (req : Metadata) (rs : List Row)
    (prec : req.precision = 1 ∨ req.precision = 2) (cap : rs.length ≤ 2^24)
    (fit : valuesFit (frameFields req rs)) :
    readLayout actual (encodeFrame crc (frameFields req rs)) =
      .ok ⟨req,rs.length,columnWidth rs .index,columnWidth rs .count⟩ := by
  let fs := frameFields req rs
  let raw := encodeFrame crc fs
  let b := atByte raw
  have len := frame_length crc req rs
  have first : 12 ≤ fs.length := by simp [fs, frameFields, header]
  have atI := field_at fs crc fit
  have magic : littleEndian b 0 4 = 0x434e4c51 := atI 0 (by omega)
  have byte (i v : Nat) (h : littleEndian b i 1 = v) : b i = v := by simpa [littleEndian] using h
  have ver := byte 4 1 (atI 1 (by omega))
  have size := byte 5 32 (atI 2 (by omega))
  have iw := byte 6 (columnWidth rs .index) (atI 3 (by omega))
  have cw := byte 7 (columnWidth rs .count) (atI 4 (by omega))
  have tag := byte 8 req.precision (atI 5 (by omega))
  have strategy := byte 9 1 (atI 6 (by omega))
  have pad : littleEndian b 10 2 = 0 := atI 7 (by omega)
  have q : littleEndian b 12 2 = req.qubits := atI 8 (by omega)
  have pad' : littleEndian b 14 2 = 0 := atI 9 (by omega)
  have entries : littleEndian b 16 8 = rs.length := atI 10 (by omega)
  have shots : littleEndian b 24 8 = req.shots := atI 11 (by omega)
  have widths (c : Column) : columnWidth rs c = 4 ∨ columnWidth rs c = 8 := by
    unfold columnWidth canonicalWidth; split <;> simp
  have pre : ¬ raw.length < 32 + 4 := by unfold raw fs; omega
  have layout : ¬ (littleEndian b 0 4 ≠ 0x434e4c51 ∨ b 4 ≠ 1 ∨ b 5 ≠ 32 ∨
      ¬ (b 6 = 4 ∨ b 6 = 8) ∨ ¬ (b 7 = 4 ∨ b 7 = 8)) := by
    simp [magic, ver, size, iw, cw, widths]
  have precision : actual.precision (b 8) = some req.precision := by
    rw [tag]
    rcases prec with h | h <;> rw [h] <;> rfl
  have stochastic : actual.stochastic (b 9) = true := by rw [strategy]; rfl
  have rest : ¬ ((!actual.stochastic (b 9)) = true ∨ littleEndian b 10 2 ≠ 0 ∨
      littleEndian b 14 2 ≠ 0 ∨ 2^24 < littleEndian b 16 8 ∨
      raw.length ≠ 32 + littleEndian b 16 8 * (b 6 + b 7) + 4) := by
    rw [stochastic, pad, pad', entries, iw, cw]
    change ¬ (false = true ∨ (0 : Nat) ≠ 0 ∨ (0 : Nat) ≠ 0 ∨ 2^24 < rs.length ∨
      (encodeFrame crc (frameFields req rs)).length ≠ _)
    simp [len, Nat.not_lt_of_ge cap]
  change (if raw.length < 32+4 then .error CodecFault.prefix
    else if littleEndian b 0 4 ≠ 0x434e4c51 ∨ b 4 ≠ 1 ∨ b 5 ≠ 32 ∨
      ¬ (b 6 = 4 ∨ b 6 = 8) ∨ ¬ (b 7 = 4 ∨ b 7 = 8) then .error .layout
    else match actual.precision (b 8) with
    | none => .error .layout
    | some p =>
      if (!actual.stochastic (b 9)) = true ∨ littleEndian b 10 2 ≠ 0 ∨
        littleEndian b 14 2 ≠ 0 ∨ 2^24 < littleEndian b 16 8 ∨
        raw.length ≠ 32 + littleEndian b 16 8 * (b 6 + b 7) + 4 then .error .layout
      else .ok ⟨⟨p, littleEndian b 12 2, littleEndian b 24 8⟩,
        littleEndian b 16 8, b 6, b 7⟩ : Except CodecFault Layout) = _
  rw [ite_eq_right pre, ite_eq_right layout, precision]
  dsimp only
  rw [ite_eq_right rest, q, shots, entries, iw, cw]
end TerminalBatch
