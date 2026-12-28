import Pair.Basis

open Aeneas Aeneas.Std QulombPair

open CpuPairRefinement

namespace CpuStateBuffers

theorem actual_f32_input_output_parts (re im : alloc.vec.Vec F32) :
    statevector.StateVector.parts_mut ⟨.F32 re im⟩ ⦃ lens =>
      lens.1 = .F32 re.deref im.deref ∧
      ∀ (outRe outIm : Slice F32),
        (lens.2 (.F32 outRe outIm)).parts = .ok (.F32 outRe outIm) ⦄ := by
  simp [statevector.StateVector.parts_mut, statevector.StateVector.parts, alloc.vec.Vec.deref,
    alloc.vec.Vec.deref_mut, alloc.vec.Vec.val, Slice.val_from, Std.lift, WP.spec_ok]

theorem actual_f64_input_output_parts (re im : alloc.vec.Vec F64) :
    statevector.StateVector.parts_mut ⟨.F64 re im⟩ ⦃ lens =>
      lens.1 = .F64 re.deref im.deref ∧
      ∀ (outRe outIm : Slice F64),
        (lens.2 (.F64 outRe outIm)).parts = .ok (.F64 outRe outIm) ⦄ := by
  simp [statevector.StateVector.parts_mut, statevector.StateVector.parts, alloc.vec.Vec.deref,
    alloc.vec.Vec.deref_mut, alloc.vec.Vec.val, Slice.val_from, Std.lift, WP.spec_ok]

/-- The explicit composition of the three extracted source operations (not a translated caller).
    This covers all output positions assuming the closure is a mathematical matrix action. -/
theorem transferred_f32_pair {M S : Type} [Lean.Grind.Semiring S]
    (copy : core.marker.Copy F32) (inst : core.ops.function.Fn M (PairValues F32) (PairValues F32))
    (transform : M) (model : PairValues F32 → PairValues F32)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n : Nat} (q : Usize) (hq : q.val < n) (stride : Usize) (hstride : stride.val = 2 ^ q.val)
    (re im : alloc.vec.Vec F32) (hre : re.deref.val.length = 2 ^ n)
    (him : im.deref.val.length = 2 ^ n)
    (represent : F32 × F32 → S) (matrix : Fusion.Matrix S) (state : (Usize → Bool) → S)
    (input : ∀ j < 2 ^ n, represent (amplitude (re.deref.val, im.deref.val) j) = state (bits j))
    (arithmetic : ∀ (a b : F32 × F32),
      let vals := model (Array.make 2#usize [a,b])
      let expected := Fusion.act matrix (represent a, represent b)
      represent vals.val[0]! = expected.1 ∧ represent vals.val[1]! = expected.2) :
    (do
      let (view, putBack) ← statevector.StateVector.parts_mut ⟨.F32 re im⟩
      match view with
      | .F32 rv iv =>
        let (ro, io) ← simulator.cpu.kernels.pair.apply copy inst rv iv stride transform
        (putBack (.F32 ro io)).parts
      | .F64 _ _ => .fail .panic)
      ⦃ output => ∃ (ro io : Slice F32), output = .F32 ro io ∧
        ∀ j < 2 ^ n, represent (amplitude (ro.val, io.val) j) =
          Fusion.applyAt q matrix state (bits j) ⦄ := by
  apply WP.spec_bind (actual_f32_input_output_parts re im)
  rintro ⟨label, putBack⟩ ⟨hview, out⟩
  change label = _ at hview
  subst label
  apply WP.spec_bind (pair_loop_realizes_matrix_action copy inst transform model hfun
    q hq stride hstride re.deref im.deref hre him represent matrix state input arithmetic)
  rintro ⟨ro,io⟩ effect
  have doneView := out ro io
  change (putBack (.F32 ro io)).parts = _ at doneView
  change WP.spec ((putBack (.F32 ro io)).parts) _
  rw [doneView]
  exact (WP.spec_ok _).mpr ⟨ro, io, rfl, effect⟩

/-- The explicit composition of the three extracted source operations (not a translated caller).
    This covers all output positions assuming the closure is a mathematical matrix action. -/
theorem transferred_f64_pair {M S : Type} [Lean.Grind.Semiring S]
    (copy : core.marker.Copy F64) (inst : core.ops.function.Fn M (PairValues F64) (PairValues F64))
    (transform : M) (model : PairValues F64 → PairValues F64)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n : Nat} (q : Usize) (hq : q.val < n) (stride : Usize) (hstride : stride.val = 2 ^ q.val)
    (re im : alloc.vec.Vec F64) (hre : re.deref.val.length = 2 ^ n)
    (him : im.deref.val.length = 2 ^ n)
    (represent : F64 × F64 → S) (matrix : Fusion.Matrix S) (state : (Usize → Bool) → S)
    (input : ∀ j < 2 ^ n, represent (amplitude (re.deref.val, im.deref.val) j) = state (bits j))
    (arithmetic : ∀ (a b : F64 × F64),
      let vals := model (Array.make 2#usize [a,b])
      let expected := Fusion.act matrix (represent a, represent b)
      represent vals.val[0]! = expected.1 ∧ represent vals.val[1]! = expected.2) :
    (do
      let (view, putBack) ← statevector.StateVector.parts_mut ⟨.F64 re im⟩
      match view with
      | .F64 rv iv =>
        let (ro, io) ← simulator.cpu.kernels.pair.apply copy inst rv iv stride transform
        (putBack (.F64 ro io)).parts
      | .F32 _ _ => .fail .panic)
      ⦃ output => ∃ (ro io : Slice F64), output = .F64 ro io ∧
        ∀ j < 2 ^ n, represent (amplitude (ro.val, io.val) j) =
          Fusion.applyAt q matrix state (bits j) ⦄ := by
  apply WP.spec_bind (actual_f64_input_output_parts re im)
  rintro ⟨label, putBack⟩ ⟨hview, out⟩
  change label = _ at hview
  subst label
  apply WP.spec_bind (pair_loop_realizes_matrix_action copy inst transform model hfun
    q hq stride hstride re.deref im.deref hre him represent matrix state input arithmetic)
  rintro ⟨ro,io⟩ effect
  have doneView := out ro io
  change (putBack (.F64 ro io)).parts = _ at doneView
  change WP.spec ((putBack (.F64 ro io)).parts) _
  rw [doneView]
  exact (WP.spec_ok _).mpr ⟨ro, io, rfl, effect⟩

/-- info: 'CpuStateBuffers.actual_f32_input_output_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_f32_input_output_parts
/-- info: 'CpuStateBuffers.actual_f64_input_output_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_f64_input_output_parts
/-- info: 'CpuStateBuffers.transferred_f32_pair' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms transferred_f32_pair
/-- info: 'CpuStateBuffers.transferred_f64_pair' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms transferred_f64_pair

end CpuStateBuffers
