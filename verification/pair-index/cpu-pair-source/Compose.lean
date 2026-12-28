import Pair.Step
import Pair.Coordinatization

open Aeneas Aeneas.Std QulombPair Result WP
namespace CpuPairRefinement

private def generatedPairStep {T : Type} (copy : core.marker.Copy T)
    (transform : ((T × T) × (T × T)) → ((T × T) × (T × T)))
    (re im : Slice T) (base offset stride : Usize) :
    Result ((Slice T) × (Slice T)) := do
  let (lo, hi) ← simulator.cpu.kernels.pair.indices base offset stride
  let input ← simulator.cpu.kernels.pair.read copy re im lo hi
  let oldLo ← input.index_usize 0#usize
  let oldHi ← input.index_usize 1#usize
  let (newLo, newHi) := transform (oldLo, oldHi)
  simulator.cpu.kernels.pair.write copy re im lo hi (Array.make 2#usize [newLo, newHi])

/-- An admitted block/offset matches the mathematical basis pair, reads it in
    order, and commits only its transformed amplitudes. Arithmetic is a parameter. -/
theorem generated_step_at_basis_pair {T : Type} [Inhabited T] (copy : core.marker.Copy T)
    (transform : ((T × T) × (T × T)) → ((T × T) × (T × T)))
    (re im : Slice T) (base offset stride : Usize) {n q block : Nat}
    (hq : q < n) (hblock : block < 2 ^ (n - (q + 1))) (r : Fin (2 ^ q))
    (hre : re.val.length = 2 ^ n) (him : im.val.length = 2 ^ n)
    (hw : 2 ^ n ≤ Usize.max + 1)
    (hb : base.val = 2 ^ q * (2 * block)) (ho : offset.val = r.val) (hs : stride.val = 2 ^ q) :
    let lo := PairIndex.encode (target := q) (block, 0, r)
    let hi := PairIndex.encode (target := q) (block, 1, r)
    generatedPairStep copy transform re im base offset stride ⦃ buffers =>
      ∃ low high : T × T,
        low = (re.val[lo]!, im.val[lo]!) ∧ high = (re.val[hi]!, im.val[hi]!) ∧
        let (low', high') := transform (low, high)
        buffers.1.val = (re.val.set lo low'.1).set hi high'.1 ∧
        buffers.2.val = (im.val.set lo low'.2).set hi high'.2 ⦄ := by
  dsimp only
  let loNat := PairIndex.encode (target := q) (block, 0, r)
  let hiNat := PairIndex.encode (target := q) (block, 1, r)
  have hlo : loNat < 2 ^ n := (PairIndex.encode_lt_iff hq _).2 hblock
  have hhi : hiNat < 2 ^ n := (PairIndex.encode_lt_iff hq _).2 hblock
  have hle : base.val + offset.val = loNat := by
    simp [loNat, PairIndex.encode, hb, ho, Nat.add_comm]
  have hhe : base.val + offset.val + stride.val = hiNat := by
    simp [hiNat, PairIndex.encode, hb, ho, hs, Nat.mul_add]; omega
  have hf : base.val + offset.val + stride.val ≤ Usize.max := by rw [hhe]; omega
  unfold generatedPairStep
  apply spec_bind (indices_correct base offset stride hf)
  intro indices hidx
  obtain ⟨lo, hi⟩ := indices
  have hlot : lo.val = loNat := hidx.1.trans hle
  have hhit : hi.val = hiNat := hidx.2.trans hhe
  have hrl : lo.val < re.val.length := by omega
  have hrh : hi.val < re.val.length := by omega
  have hil : lo.val < im.val.length := by omega
  have hih : hi.val < im.val.length := by omega
  apply spec_bind (read_correct copy re im lo hi hrl hrh hil hih)
  intro input hinput
  step
  step
  rcases hp : transform (oldLo, oldHi) with ⟨r0, r1⟩
  apply spec_mono (write_correct copy re im lo hi hrl hrh hil hih r0.1 r0.2 r1.1 r1.2)
  intro buffers hbuffers
  simp_all [loNat, hiNat]


/-- info: 'CpuPairRefinement.generated_step_at_basis_pair' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms generated_step_at_basis_pair

end CpuPairRefinement
