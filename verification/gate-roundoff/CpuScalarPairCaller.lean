import Pair.Action
import CpuScalarRoundoff
import Lean.Util.CollectAxioms

open Aeneas Aeneas.Std QulombPair CpuPairRefinement

namespace CpuScalarRoundoff

open FusionAssembly
open GateRoundoff
open CpuDenseRoundoff (Nearest radius checkedFormat)

/-- The two original complex inputs are flattened [low.re, low.im, high.re, high.im].
    Project the same ordering from the retained pair proof's old and new buffers. -/
def pairColumn {T : Type} [Inhabited T] (decode : T → ℚ) (p : PairValues T) : Column :=
  fun lane => component (decode (p.val[lane.val / 2]!).1, decode (p.val[lane.val / 2]!).2)
    (lane.val % 2 != 0)

def pairColumnAt {T : Type} [Inhabited T] (decode : T → ℚ) (st : Buffers T) (lo hi : Nat) : Column :=
  pairColumn decode (Array.make 2#usize [amplitude st lo, amplitude st hi])

/-- Actual f64 pair traversal and finite arithmetic. The audited kernel callback
    supplies the staged operation on the decoded data; the IEEE premise is distinct
    from the Rust/Aeneas borrow-and-store traversal. Decode correspondence is
    required only at an original pair reached by the loop when it has a
    certified finite result; no such output is assumed for arbitrary arrays. -/
theorem f64_live_pair {T F : Type} [Inhabited T]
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
      ∀ (block : Nat) (off : Fin (2^q)) lane, block < 2^(n-(q+1)) →
        let low := PairIndex.encode (target := q) (block, 0, off)
        let high := PairIndex.encode (target := q) (block, 1, off)
        |pairColumnAt decode (final.1.val, final.2.val) low high lane -
          act (matrix mr mi) (pairColumnAt decode (re.val, im.val) low high) lane| ≤
            7*(checkedFormat .f64 binade lo hi r primitive).quantum ⦄ := by
  apply WP.spec_mono (actual_pair_loop_applies_to_every_original_pair copy inst transform model hfun
    hq stride hstride re im hre him)
  rintro final ⟨_, _, hcov⟩ block off lane range
  let low := PairIndex.encode (target := q) (block, 0, off)
  let high := PairIndex.encode (target := q) (block, 1, off)
  let old := Array.make 2#usize [amplitude (re.val, im.val) low, amplitude (re.val, im.val) high]
  obtain ⟨result, evaluated, bound⟩ :=
    f64_pair r binade lo hi primitive mr mi (pairColumn decode old) lane K
      (fun j => products block off lane j range) fits
  have decoded := decodeCallback block off lane range result evaluated
  have hInstall :
      pairColumnAt decode (final.1.val, final.2.val) low high lane =
          pairColumn decode (model old) lane := by
    rcases hcov block off range with ⟨h0, h1⟩
    change amplitude (final.1.val, final.2.val) low = (model old).val[0]! at h0
    change amplitude (final.1.val, final.2.val) high = (model old).val[1]! at h1
    have pick : lane.val / 2 = 0 ∨ lane.val / 2 = 1 := by
      have := lane.isLt
      omega
    rcases pick with pick | pick <;> simp [pairColumnAt, pairColumn, Array.make, pick, h0, h1]
  change |pairColumnAt decode (final.1.val, final.2.val) low high lane -
    act (matrix mr mi) (pairColumn decode old) lane| ≤ _
  rw [hInstall, decoded]
  exact bound

#print axioms f64_live_pair

-- Both scalar entry modes check these actual numerical endpoints in the
-- kernel; none depends on how the diagnostic #print output is wrapped.
run_cmd do
  let endpoints := #[``actual_lanes, ``apply_phase_bound, ``planned_diagonal_slot, ``f64_live_pair]
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for checked in endpoints do
    let axioms ← Lean.collectAxioms checked
    let extra := axioms.filter (fun ax => !allowed.contains ax)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom at CPU scalar endpoint {checked}: {extra.toList}"
    Lean.logInfo m!"CPU scalar endpoint {checked}: {axioms.toList}"

end CpuScalarRoundoff
