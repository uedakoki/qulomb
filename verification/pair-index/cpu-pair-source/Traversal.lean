import Pair.Compose

open Aeneas Aeneas.Std Result WP QulombPair
namespace CpuPairRefinement

abbrev PairValues (T : Type) := Array (T × T) 2#usize
abbrev Buffers (T : Type) := List T × List T

def updatePair {T : Type} [Inhabited T] (transform : PairValues T → PairValues T)
    (stride base : Nat) (inputs : Buffers T) (offset : Nat) : Buffers T :=
  let lo := base + offset
  let hi := lo + stride
  let result := transform (Array.make 2#usize [
    (inputs.1[lo]!, inputs.2[lo]!), (inputs.1[hi]!, inputs.2[hi]!)])
  let (loRe, loIm) := result.val[0]!
  let (hiRe, hiIm) := result.val[1]!
  (inputs.1.set lo loRe |>.set hi hiRe, inputs.2.set lo loIm |>.set hi hiIm)

private theorem inner_continue {T F : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    (re im : Slice T) (base off stride : Usize)
    (valid : off.val < stride.val) (hsize : base.val + 2 * stride.val ≤ re.val.length)
    (hmatch : im.val.length = re.val.length) :
    simulator.cpu.kernels.pair.apply_loop0_loop0.body copy inst stride transform base re im off
      ⦃ r => ∃ (re' im' : Slice T) (off' : Usize),
        r = .cont (re', im', off') ∧ off'.val = off.val + 1 ∧
        (re'.val, im'.val) = updatePair model stride.val base.val (re.val, im.val) off.val ⦄ := by
  unfold simulator.cpu.kernels.pair.apply_loop0_loop0.body
  have hin : off < stride := by scalar_tac
  simp only [hin, ↓reduceIte]
  have hword := Slice.length_ineq re
  have hsum : base.val + off.val + stride.val ≤ Usize.max := by omega
  apply WP.spec_bind (indices_correct base off stride hsum)
  rintro ⟨lo, hi⟩ ⟨hlo, hhi⟩
  change lo.val = base.val + off.val at hlo
  change hi.val = base.val + off.val + stride.val at hhi
  have hrl : lo.val < re.val.length := by omega
  have hrh : hi.val < re.val.length := by omega
  have hil : lo.val < im.val.length := by omega
  have hih : hi.val < im.val.length := by omega
  apply WP.spec_bind (read_correct copy re im lo hi hrl hrh hil hih)
  intro input hinput
  have hinput' : input = Array.make 2#usize [
      (re.val[lo.val]!, im.val[lo.val]!), (re.val[hi.val]!, im.val[hi.val]!)] := by
    apply Std.Array.ext
    rw [hinput]
    simp [Array.make, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hrl,
      List.getElem?_eq_getElem hrh, List.getElem?_eq_getElem hil, List.getElem?_eq_getElem hih]
  have hmodel : inst.call transform input ⦃ output => output = model input ⦄ := by
    rw [hfun]
    exact (WP.spec_ok _).mpr rfl
  apply WP.spec_bind hmodel
  intro vals hvmodel
  have hlen : vals.val.length = 2 := by simp
  have hv : vals = Array.make 2#usize [vals.val[0]!, vals.val[1]!] := by
    apply Std.Array.ext
    simp only [Array.make, Array.from_val]
    obtain ⟨a,b,hab⟩ := List.length_eq_two.mp hlen
    rw [hab]
    rfl
  rw [hv]
  apply WP.spec_bind (write_correct copy re im lo hi hrl hrh hil hih
    vals.val[0]!.1 vals.val[0]!.2 vals.val[1]!.1 vals.val[1]!.2)
  rintro ⟨re', im'⟩ ⟨hre', him'⟩
  step
  refine ⟨re', im', _, rfl, ?_, ?_⟩
  · exact r_post
  · rw [hre', him', hvmodel, hinput', hlo, hhi]; rfl

private theorem updatePair_lengths {T : Type} [Inhabited T] (model : PairValues T → PairValues T)
    (stride base off : Nat) (state : Buffers T) :
    (updatePair model stride base state off).1.length = state.1.length ∧
    (updatePair model stride base state off).2.length = state.2.length := by
  simp [updatePair]

def foldOffsets {T : Type} [Inhabited T] (model : PairValues T → PairValues T)
    (stride base off : Nat) (state : Buffers T) : Buffers T :=
  ((List.range stride).take off).foldl (updatePair model stride base) state

/-- The actual inner loop updates each offset in this block and preserves both lengths. -/
theorem inner_loop_refines {T F : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    (base stride : Usize) (re im : Slice T)
    (hsize : base.val + 2 * stride.val ≤ re.val.length)
    (hmatch : im.val.length = re.val.length) :
    simulator.cpu.kernels.pair.apply_loop0_loop0 copy inst re im stride transform base 0#usize
      ⦃ r => (r.1.val, r.2.val) = foldOffsets model stride.val base.val stride.val (re.val, im.val) ∧
        r.1.val.length = re.val.length ∧ r.2.val.length = im.val.length ⦄ := by
  let inv : Slice T × Slice T × Usize → Prop := fun (curRe, curIm, off) =>
    off.val ≤ stride.val ∧ curRe.val.length = re.val.length ∧ curIm.val.length = im.val.length ∧
    (curRe.val, curIm.val) = foldOffsets model stride.val base.val off.val (re.val, im.val)
  let phase : Slice T × Slice T × Usize → Nat := fun (_, _, off) => stride.val - off.val
  unfold simulator.cpu.kernels.pair.apply_loop0_loop0
  apply loop.spec_decr_nat phase inv
  · rintro ⟨cr, ci, off⟩ ⟨hle, hlr, hli, hfold⟩
    by_cases hlt : off.val < stride.val
    · apply WP.spec_mono (inner_continue copy inst transform model hfun cr ci base off stride
        hlt (by simpa [hlr] using hsize) (by simpa [hli, hlr] using hmatch))
      rintro _ ⟨re', im', off', rfl, hoff, hstep⟩
      have hlens := updatePair_lengths model stride.val base.val off.val (cr.val, ci.val)
      have hlens' : re'.val.length = cr.val.length ∧ im'.val.length = ci.val.length := by rw [← hstep] at hlens; exact hlens
      refine ⟨⟨by omega, hlens'.1.trans hlr, hlens'.2.trans hli, ?_⟩, ?_⟩
      · unfold foldOffsets at hfold ⊢
        have hj : off.val < (List.range stride.val).length := by simpa using hlt
        rw [hoff, List.take_succ_eq_append_getElem hj, List.foldl_append, List.foldl_cons,
          List.foldl_nil, List.getElem_range, ← hfold]
        exact hstep
      · change stride.val - off'.val < stride.val - off.val
        omega
    · unfold simulator.cpu.kernels.pair.apply_loop0_loop0.body
      have hnot : ¬ off < stride := by scalar_tac
      simp only [hnot, ↓reduceIte, WP.spec_ok]
      have heq : off.val = stride.val := by omega
      exact ⟨by simpa only [heq] using hfold, hlr, hli⟩
  · simp [foldOffsets, inv]

def foldBlocks {T : Type} [Inhabited T] (model : PairValues T → PairValues T)
    (stride blocks count : Nat) (state : Buffers T) : Buffers T :=
  ((List.range blocks).take count).foldl
    (fun state block => foldOffsets model stride (block * (2 * stride)) stride state) state

/-- The actual outer loop runs every block in order, as long as a whole number of blocks fits. -/
theorem apply_refines {T F : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    (stride : Usize) (re im : Slice T) (blocks : Nat)
    (hstride : 0 < stride.val) (hstep : 2 * stride.val ≤ Usize.max)
    (hsize : re.val.length = blocks * (2 * stride.val))
    (hmatch : im.val.length = re.val.length) :
    simulator.cpu.kernels.pair.apply copy inst re im stride transform
      ⦃ r => (r.1.val, r.2.val) = foldBlocks model stride.val blocks blocks (re.val, im.val) ∧
        r.1.val.length = re.val.length ∧ r.2.val.length = im.val.length ⦄ := by
  let inv : Slice T × Slice T × Usize → Prop := fun (curRe, curIm, base) =>
    ∃ block, block ≤ blocks ∧ base.val = block * (2 * stride.val) ∧
      curRe.val.length = re.val.length ∧ curIm.val.length = im.val.length ∧
      (curRe.val, curIm.val) = foldBlocks model stride.val blocks block (re.val, im.val)
  let phase : Slice T × Slice T × Usize → Nat := fun (_, _, base) => re.val.length - base.val
  unfold simulator.cpu.kernels.pair.apply simulator.cpu.kernels.pair.apply_loop0
  apply loop.spec_decr_nat phase inv
  · rintro ⟨cr, ci, base⟩ ⟨block, hblock, hbase, hlr, hli, hfold⟩
    unfold simulator.cpu.kernels.pair.apply_loop0.body
    by_cases hlt : block < blocks
    · have hpos : 0 < 2 * stride.val := by omega
      have hnxt := Nat.mul_le_mul_right (2 * stride.val) (show block + 1 ≤ blocks by omega)
      have hbuf : base.val + 2 * stride.val ≤ cr.val.length := by
        simpa [Nat.add_mul, hbase, hlr, hsize] using hnxt
      have hbuf' : base < Slice.len cr := by scalar_tac
      simp only [hbuf', ↓reduceIte]
      apply WP.spec_bind (inner_loop_refines copy inst transform model hfun base stride cr ci
        hbuf (by simpa [hli, hlr] using hmatch))
      rintro ⟨re', im'⟩ ⟨hinner, hlr', hli'⟩
      step
      · rcases System.Platform.numBits_eq with h | h <;> simp [h]
      have hr : r.val = 2 * stride.val := by
        rw [r_post, Nat.shiftLeft_eq]
        simp only [Nat.pow_one, Usize.size_scalarTac_eq.1]
        rw [Nat.mod_eq_of_lt] <;> omega
      step
      refine ⟨⟨block + 1, by omega, ?_, hlr'.trans hlr, hli'.trans hli, ?_⟩, ?_⟩
      · rw [base1_post, hr, hbase, Nat.add_mul, Nat.one_mul]
      · unfold foldBlocks at hfold ⊢
        have hj : block < (List.range blocks).length := by simpa using hlt
        rw [List.take_succ_eq_append_getElem hj, List.foldl_append, List.foldl_cons,
          List.foldl_nil, List.getElem_range, ← hfold, ← hbase]
        exact hinner
      · change re.val.length - base1.val < re.val.length - base.val
        omega
    · have heq : block = blocks := by omega
      have hnot : ¬ base < Slice.len cr := by
        have : base.val = cr.val.length := by rw [hbase, hlr, hsize, heq]
        scalar_tac
      simp only [hnot, ↓reduceIte, WP.spec_ok]
      exact ⟨by simpa only [heq] using hfold, hlr, hli⟩
  · refine ⟨0, by omega, ?_, rfl, rfl, ?_⟩ <;> simp [foldBlocks]

/-- info: 'CpuPairRefinement.apply_refines' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms apply_refines

end CpuPairRefinement
