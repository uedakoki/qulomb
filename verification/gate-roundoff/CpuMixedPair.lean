import CpuMixedSource
import CpuScalarPairCaller

/-! Pair arithmetic at the same coordinates as the circuit reference.
Block and offset are unchanged. A lane encodes the target bit and complex
component in low.re/low.im/high.re/high.im order. -/
namespace CpuMixedSource

open CpuMixedSchedule FusionAssembly
open scoped BigOperators

private def lane (member : Fin 2) (imag : Bool) : Lane :=
  ⟨2 * member.val + imag.toNat, by have := member.isLt; cases imag <;> simp <;> omega⟩

private theorem lane_member (i : Lane) :
    lane ⟨i.val / 2, by have := i.isLt; omega⟩ (i.val % 2 == 1) = i := by decide +revert

def readPairCell {n q : Nat} (hq : q < n) (block : Fin (2^(n-(q+1))))
    (off : Fin (2^q)) (i : Lane) : Cell n :=
  let c : PairIndex.Coord q := (block, ⟨i.val / 2, by have := i.isLt; omega⟩, off)
  (⟨PairIndex.encode c, (PairIndex.encode_lt_iff hq c).2 block.isLt⟩, i.val % 2 != 0)

private def pairCoords {n q : Nat} (hq : q < n) (cell : Cell n) :
    Fin (2^(n-(q+1))) × Fin (2^q) × Lane :=
  let c := PairIndex.decode q cell.1.val
  have fits : PairIndex.encode c < 2^n := by
    simpa only [c, PairIndex.encode_decode] using cell.1.isLt
  (⟨c.1, (PairIndex.encode_lt_iff hq c).1 fits⟩, c.2.2, lane c.2.1 cell.2)

private theorem decode_cell {n q : Nat} (hq : q < n)
    (block : Fin (2^(n-(q+1)))) (off : Fin (2^q)) (i : Lane) :
    pairCoords hq (readPairCell hq block off i) = (block, off, i) := by
  simp [pairCoords, readPairCell, PairIndex.decode_encode, lane_member]

private theorem encode_cell {n q : Nat} (hq : q < n) (cell : Cell n) :
    let (block, off, i) := pairCoords hq cell
    readPairCell hq block off i = cell := by
  obtain ⟨basis, imag⟩ := cell
  dsimp only [pairCoords, readPairCell]
  have coord (member : Fin 2) (imag : Bool) :
      (lane member imag).val / 2 = member.val ∧ ((lane member imag).val % 2 != 0) = imag := by
    decide +revert
  rw [(coord _ _).2]
  congr 1
  apply Fin.ext
  change PairIndex.encode (_, ⟨(lane _ _).val / 2, _⟩, _) = _
  simp only [(coord _ _).1]
  exact PairIndex.encode_decode q basis.val

def pairCoordinates {n q : Nat} (hq : q < n) :
    Cell n ≃ Fin (2^(n-(q+1))) × Fin (2^q) × Lane where
  toFun := pairCoords hq
  invFun := fun (block,off,i) => readPairCell hq block off i
  left_inv := encode_cell hq
  right_inv := fun (block,off,i) => decode_cell hq block off i

def pairRows {n q : Nat} (hq : q < n) (localRows : Lane → Lane → ℚ)
    (out inp : Cell n) : ℚ :=
  let (block, off, i) := pairCoords hq out
  ∑ j, if inp = readPairCell hq block off j then localRows i j else 0

theorem pair_row_action {n q : Nat} (hq : q < n) (rows : Lane → Lane → ℚ)
    (input : State n) (block : Fin (2^(n-(q+1)))) (off : Fin (2^q)) (i : Lane) :
    GateRoundoff.act (pairRows hq rows) input (readPairCell hq block off i) =
      GateRoundoff.act rows (fun j => input (readPairCell hq block off j)) i := by
  simp only [GateRoundoff.act, pairRows, decode_cell, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp [ite_mul]

/-- The same local row magnitude bounds the lifted operator in the
    circuit's coordinates, without an extra factor for spectator states. -/
theorem pair_row_gain {n q : Nat} (hq : q < n) (rows : Lane → Lane → ℚ)
    (gain : ℚ) (bound : ∀ i, ∑ j, |rows i j| ≤ gain) (out : Cell n) :
    ∑ inp, |pairRows hq rows out inp| ≤ gain := by
  rcases witnessed : pairCoords hq out with ⟨block, off, i⟩
  simp only [pairRows, witnessed]
  calc
    _ ≤ ∑ inp : Cell n, ∑ j, |if inp = readPairCell hq block off j then rows i j else 0| :=
      Finset.sum_le_sum fun _ _ => Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j, |rows i j| := by rw [Finset.sum_comm]; simp [apply_ite (fun r : ℚ => |r|)]
    _ ≤ gain := bound i

/-- Bounds from an actual pair callback can be consumed by the same pointwise
    global-state budget used at the ordered circuit fold. No spectator
    permutation or extra precision-conversion assumption. -/
theorem pair_bound_on_state {n q : Nat} (hq : q < n) (rows : Lane → Lane → ℚ)
    (input output : State n) (bound : ℚ)
    (atPair : ∀ block off i,
      |output (readPairCell hq block off i) -
        GateRoundoff.act rows (fun j => input (readPairCell hq block off j)) i| ≤ bound) :
    ∀ out, |output out - GateRoundoff.act (pairRows hq rows) input out| ≤ bound := by
  intro out
  rcases h : pairCoords hq out with ⟨block, off, i⟩
  have coord := encode_cell hq out
  rw [h] at coord
  dsimp only at coord
  rw [← coord, pair_row_action]
  exact atPair block off i

open Aeneas Aeneas.Std QulombPair CpuPairRefinement CpuScalarRoundoff

def decodeState {T : Type} [Inhabited T] {n : Nat}
    (decode : T → ℚ) (planes : Buffers T) : State n :=
  fun (b, im) => component (decode (amplitude planes b).1, decode (amplitude planes b).2) im

theorem decode_pair_cell {T : Type} [Inhabited T] {n q : Nat} (hq : q < n)
    (decode : T → ℚ) (planes : Buffers T) (block : Fin (2^(n-(q+1))))
    (off : Fin (2^q)) (i : Lane) :
    decodeState decode planes (readPairCell hq block off i) =
      pairColumnAt decode planes (PairIndex.encode (block.val, 0, off))
        (PairIndex.encode (block.val, 1, off)) i := by
  have choice : i.val / 2 = 0 ∨ i.val / 2 = 1 := by have := i.isLt; omega
  rcases choice with pick | pick <;>
    simp [decodeState, readPairCell, pairColumnAt, pairColumn, Array.make, pick]

open CpuDenseRoundoff (Nearest radius checkedFormat) in
/-- The existing f64 WP for the actual Pair loop now has a global-state
    conclusion usable by the mixed schedule; the premises still apply only
    to the actual original pairs and certified finite callback results. -/
theorem f64_pair_on_state {T F : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T) (decode : T → ℚ)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n q : Nat} (hq : q < n) (stride : Usize) (hstride : stride.val = 2 ^ q)
    (re im : Slice T) (hre : re.val.length = 2 ^ n) (him : im.val.length = 2 ^ n)
    (r : ℚ → Option ℚ) (binade : ℤ) (lo : -1022 ≤ binade) (hi : binade ≤ 1023)
    (primitive : Nearest .f64 r (radius .f64 binade)) (mr mi : Plane) (K : ℚ)
    (decodeCallback : ∀ (block : Nat) (off : Fin (2^q)) lane, block < 2^(n-(q+1)) →
      let low := PairIndex.encode (target := q) (block, 0, off)
      let high := PairIndex.encode (target := q) (block, 1, off)
      let inputs := Array.make 2#usize [amplitude (re.val, im.val) low, amplitude (re.val, im.val) high]
      ∀ rounded, applyPair r mr mi (pairColumn decode inputs) lane = some rounded →
        pairColumn decode (model inputs) lane = rounded)
    (products : ∀ (block : Nat) (off : Fin (2^q)) i j, block < 2^(n-(q+1)) →
      let low := PairIndex.encode (target := q) (block, 0, off)
      let high := PairIndex.encode (target := q) (block, 1, off)
      |matrix mr mi i j * pairColumnAt decode (re.val, im.val) low high j| ≤ K)
    (fits : 4*K + 6*(checkedFormat .f64 binade lo hi r primitive).quantum ≤ radius .f64 binade) :
    simulator.cpu.kernels.pair.apply copy inst re im stride transform ⦃ final =>
      ∀ out, |decodeState decode (final.1.val, final.2.val) out -
        GateRoundoff.act (pairRows hq (matrix mr mi)) (decodeState decode (re.val, im.val)) out| ≤
          7*(checkedFormat .f64 binade lo hi r primitive).quantum ⦄ := by
  apply WP.spec_mono (f64_live_pair copy inst transform model decode hfun hq stride hstride
    re im hre him r binade lo hi primitive mr mi K decodeCallback products fits)
  intro final certified
  apply pair_bound_on_state hq
  intro block off lane
  simp only [decode_pair_cell]
  exact certified block.val off lane block.isLt

open CpuDenseRoundoff (Nearest radius checkedFormat) in
/-- f32 uses the actually assembled coefficients, not the exact product
    as machine input. Bounds on columns are supplied by the source target
    fold; the distinct pair-store premise covers only finite, reached cells. -/
theorem f32_packed_pair_on_state {T F : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T) (decode : T → ℚ)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n q : Nat} (hq : q < n) (stride : Usize) (hstride : stride.val = 2 ^ q)
    (re im : Slice T) (hre : re.val.length = 2 ^ n) (him : im.val.length = 2 ^ n)
    (r : ℚ → Option ℚ) (binade : ℤ) (lo : -126 ≤ binade) (hi : binade ≤ 127)
    (primitive : Nearest .f32 r (radius .f32 binade))
    (packedRe packedIm exactRe exactIm : Plane)
    (E M K : ℚ) (nonnegative : 0 ≤ M)
    (cols : ∀ (c : Fin 2) j, |column packedRe packedIm c j - column exactRe exactIm c j| ≤ E)
    (state : ∀ i, |decodeState decode (re.val, im.val) (n := n) i| ≤ M)
    (products : ∀ block off i j, |matrix packedRe packedIm i j *
      decodeState decode (re.val, im.val) (readPairCell hq block off j)| ≤ K)
    (decoded : ∀ (block : Fin (2^(n-(q+1)))) (off : Fin (2^q)) (i : Lane),
      let low := PairIndex.encode (block.val, 0, off)
      let high := PairIndex.encode (block.val, 1, off)
      let inputs := Array.make 2#usize [amplitude (re.val, im.val) low, amplitude (re.val, im.val) high]
      ∀ y, applyPair r packedRe packedIm (pairColumn decode inputs) i = some y →
        pairColumn decode (model inputs) i = y)
    (fits : 4*K + 6*(checkedFormat .f32 binade lo hi r primitive).quantum ≤ radius .f32 binade) :
    simulator.cpu.kernels.pair.apply copy inst re im stride transform ⦃ final =>
      ∀ out, |decodeState decode (final.1.val, final.2.val) out -
        GateRoundoff.act (pairRows hq (matrix exactRe exactIm))
          (decodeState decode (re.val, im.val)) out| ≤
          7*(checkedFormat .f32 binade lo hi r primitive).quantum + 4*E*M ⦄ := by
  apply WP.spec_mono (actual_pair_loop_applies_to_every_original_pair
    copy inst transform model hfun hq stride hstride re im hre him)
  rintro final ⟨_, _, coverage⟩
  apply pair_bound_on_state hq
  intro block off i
  let low := PairIndex.encode (block.val, 0, off)
  let high := PairIndex.encode (block.val, 1, off)
  let values := Array.make 2#usize [amplitude (re.val, im.val) low, amplitude (re.val, im.val) high]
  have initial (j : Lane) :
      decodeState decode (re.val, im.val) (readPairCell hq block off j) = pairColumn decode values j :=
    decode_pair_cell hq decode _ block off j
  obtain ⟨y, rounded, error⟩ :=
    fused_pair_from_columns r binade lo hi primitive packedRe packedIm exactRe exactIm
      (pairColumn decode values) i E M K nonnegative cols
      (fun j => initial j ▸ state (readPairCell hq block off j))
      (fun j => initial j ▸ products block off i j) fits
  have installed :
      decodeState decode (final.1.val, final.2.val) (readPairCell hq block off i) =
        pairColumn decode (model values) i := by
    have step := decode_pair_cell hq decode (final.1.val, final.2.val) block off i
    rw [step]
    rcases coverage block.val off block.isLt with ⟨a,b⟩
    change amplitude (final.1.val, final.2.val) low = (model values).val[0]! at a
    change amplitude (final.1.val, final.2.val) high = (model values).val[1]! at b
    have pick : i.val / 2 = 0 ∨ i.val / 2 = 1 := by have := i.isLt; omega
    rcases pick with h | h <;> simp [pairColumnAt, pairColumn, Array.make, h, low, high, a, b]
  rw [installed, decoded block off i y rounded]
  simpa only [initial] using error

def columnPlane (cols : Fin 2 → Column) (imag : Bool) : Plane :=
  fun p => cols ⟨p % 2, Nat.mod_lt _ (by decide)⟩
    (lane ⟨p / 2 % 2, Nat.mod_lt _ (by decide)⟩ imag)

theorem exact_column_plane (cols : Fin 2 → Column) (c : Fin 2) (i : Lane) :
    column (columnPlane cols false) (columnPlane cols true) c i = cols c i := by
  have atColumn (c : Fin 2) (i : Lane) :
      ((i.val / 2 * 2 + c.val) % 2) = c.val := by decide +revert
  have atLane (c : Fin 2) (i : Lane) :
      lane ⟨(i.val / 2 * 2 + c.val) / 2 % 2, Nat.mod_lt _ (by decide)⟩ (i.val % 2 != 0) = i := by
    decide +revert
  have columnIndex :
      (⟨(i.val / 2 * 2 + c.val) % 2, Nat.mod_lt _ (by decide)⟩ : Fin 2) = c :=
    Fin.ext (atColumn c i)
  dsimp only [column, columnPlane]
  rw [columnIndex]
  by_cases h : i.val % 2 = 0
  · simp only [h, ↓reduceIte]
    have localLane := atLane c i
    simpa [h] using congrArg (cols c) localLane
  · simp only [h, ↓reduceIte]
    have localLane := atLane c i
    have toImag : (i.val % 2 != 0) = true := by simp; omega
    rw [toImag] at localLane
    exact congrArg (cols c) localLane

open CpuDenseRoundoff (Nearest radius checkedFormat) in
#print axioms pair_row_action
#print axioms pair_row_gain
#print axioms pair_bound_on_state
#print axioms f64_pair_on_state
#print axioms f32_packed_pair_on_state
end CpuMixedSource
