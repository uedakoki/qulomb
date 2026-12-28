import Pair.Funs

open Aeneas Aeneas.Std QulombPair
namespace CpuPairRefinement

/-- All in-range indices produce the two original complex amplitudes in low/high order. -/
theorem read_correct {T : Type} (copy : core.marker.Copy T) (re im : Slice T) (lo hi : Usize)
    (hrl : lo.val < re.val.length) (hrh : hi.val < re.val.length)
    (hil : lo.val < im.val.length) (hih : hi.val < im.val.length) :
    simulator.cpu.kernels.pair.read copy re im lo hi
      ⦃ values => values.val =
        [(re.val[lo.val], im.val[lo.val]), (re.val[hi.val], im.val[hi.val])] ⦄ := by
  unfold simulator.cpu.kernels.pair.read
  step
  step
  step
  step
  simp_all [Array.make]

/-- Replacing the pair affects only the specified entries and preserves both lengths. -/
theorem write_correct {T : Type} (copy : core.marker.Copy T) (re im : Slice T) (lo hi : Usize)
    (hrl : lo.val < re.val.length) (hrh : hi.val < re.val.length)
    (hil : lo.val < im.val.length) (hih : hi.val < im.val.length)
    (r0 i0 r1 i1 : T) :
    simulator.cpu.kernels.pair.write copy re im lo hi (Array.make 2#usize [(r0, i0), (r1, i1)])
      ⦃ buffers => buffers.1.val = (re.val.set lo.val r0).set hi.val r1 ∧
        buffers.2.val = (im.val.set lo.val i0).set hi.val i1 ⦄ := by
  unfold simulator.cpu.kernels.pair.write
  step
  step
  step
  step
  step
  step
  simp_all [Array.make]

/-- Register sizing bounds are sufficient to exclude usize overflow for an actual pair step. -/
theorem indices_correct (base offset stride : Usize)
    (hf : base.val + offset.val + stride.val ≤ Usize.max) :
    simulator.cpu.kernels.pair.indices base offset stride
      ⦃ pair => pair.1.val = base.val + offset.val ∧
        pair.2.val = base.val + offset.val + stride.val ⦄ := by
  unfold simulator.cpu.kernels.pair.indices
  step
  step
  simp_all

/-- info: 'CpuPairRefinement.read_correct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms read_correct
/-- info: 'CpuPairRefinement.write_correct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms write_correct
/-- info: 'CpuPairRefinement.indices_correct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms indices_correct

end CpuPairRefinement
