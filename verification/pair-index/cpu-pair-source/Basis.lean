import Pair.Action
import Pair.Fusion

open Aeneas Aeneas.Std QulombPair
namespace CpuPairRefinement

def bits (i : Nat) (q : Usize) : Bool := i.testBit q.val

private theorem low_bit_clear (q : Usize) (b : Nat) (off : Fin (2 ^ q.val)) :
    bits (PairIndex.encode (target := q.val) (b, 0, off)) q = false := by
  rw [bits, PairIndex.encode, Nat.add_comm, Nat.testBit_two_pow_mul_add _ off.isLt]
  simp

private theorem force_bit {q : Usize} (value : Bool) (source expected : Usize → Bool)
    (target : expected q = value) (other : ∀ k, k ≠ q → source k = expected k) :
    Fusion.setBit source q value = expected := by
  funext k
  unfold Fusion.setBit
  split
  · rename_i eq
    simpa only [eq] using target.symm
  · exact other _ ‹k ≠ q›

theorem frame_for_pair {n : Nat} (q : Usize) (hq : q.val < n)
    (b : Nat) (hb : b < 2 ^ (n - (q.val + 1))) (off : Fin (2 ^ q.val)) :
    let lo := PairIndex.encode (target := q.val) (b, 0, off)
    let hi := PairIndex.encode (target := q.val) (b, 1, off)
    bits lo q = false ∧ bits hi q = true ∧
    Fusion.setBit (bits lo) q false = bits lo ∧
    Fusion.setBit (bits hi) q false = bits lo ∧
    Fusion.setBit (bits lo) q true = bits hi ∧
    Fusion.setBit (bits hi) q true = bits hi := by
  dsimp only
  let lo := PairIndex.encode (target := q.val) (b, 0, off)
  let hi := PairIndex.encode (target := q.val) (b, 1, off)
  have flip : lo ^^^ 2 ^ q.val = hi := (PairIndex.pair_spec hq hb off).2.2
  have h0 : bits lo q = false := low_bit_clear q b off
  have h1 : bits hi q = true := by
    rw [← flip, bits, Nat.testBit_xor, Nat.testBit_two_pow_self]
    change (bits lo q ^^ true) = true
    simp [h0]
  have same (k : Usize) (hk : k ≠ q) : bits lo k = bits hi k := by
    have hd : q.val ≠ k.val := by
      intro h
      exact hk (by scalar_tac)
    rw [← flip]
    change lo.testBit k.val = (lo ^^^ 2 ^ q.val).testBit k.val
    rw [Nat.testBit_xor, Nat.testBit_two_pow_of_ne hd]
    simp
  exact ⟨h0, h1,
    force_bit false _ _ h0 (fun _ _ => rfl),
    force_bit false _ _ h0 (fun k hk => (same k hk).symm),
    force_bit true _ _ h1 same,
    force_bit true _ _ h1 (fun _ _ => rfl)⟩

theorem pair_loop_realizes_matrix_action {T F S : Type} [Inhabited T]
    [Lean.Grind.Semiring S]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n : Nat} (q : Usize) (hq : q.val < n)
    (stride : Usize) (hstride : stride.val = 2 ^ q.val)
    (re im : Slice T) (hre : re.val.length = 2 ^ n) (him : im.val.length = 2 ^ n)
    (represent : T × T → S) (matrix : Fusion.Matrix S) (state : (Usize → Bool) → S)
    (input : ∀ j < 2 ^ n, represent (amplitude (re.val, im.val) j) = state (bits j))
    (arithmetic : ∀ (a b : T × T),
      let vals := model (Array.make 2#usize [a,b])
      let expected := Fusion.act matrix (represent a, represent b)
      represent vals.val[0]! = expected.1 ∧ represent vals.val[1]! = expected.2) :
    simulator.cpu.kernels.pair.apply copy inst re im stride transform ⦃ final =>
      ∀ j < 2 ^ n,
        represent (amplitude (final.1.val, final.2.val) j) =
          Fusion.applyAt q matrix state (bits j) ⦄ := by
  apply actual_pair_loop_lifts_pointwise_contract copy inst transform model hfun hq
    stride hstride re im hre him
    (fun j => Fusion.applyAt q matrix state (bits j)) (fun raw ideal => represent raw = ideal)
  intro b off hb
  let lo := PairIndex.encode (target := q.val) (b, 0, off)
  let hi := PairIndex.encode (target := q.val) (b, 1, off)
  obtain ⟨hlo, hhi, _⟩ := PairIndex.pair_spec hq hb off
  obtain ⟨h0,h1,sl0,sh0,sl1,sh1⟩ := frame_for_pair q hq b hb off
  obtain ⟨low, high⟩ := arithmetic (amplitude (re.val, im.val) lo) (amplitude (re.val, im.val) hi)
  rw [input lo hlo, input hi hhi] at low high
  exact ⟨by simpa only [Fusion.applyAt, sl0, sl1, h0, Bool.false_eq_true, ↓reduceIte] using low,
    by simpa only [Fusion.applyAt, sh0, sh1, h1, ↓reduceIte] using high⟩

/-- info: 'CpuPairRefinement.frame_for_pair' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms frame_for_pair
/-- info: 'CpuPairRefinement.pair_loop_realizes_matrix_action' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pair_loop_realizes_matrix_action
end CpuPairRefinement
