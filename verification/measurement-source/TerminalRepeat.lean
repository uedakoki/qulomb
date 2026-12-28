import ActualRepeat
import TerminalCount

open Aeneas Aeneas.Std
open Qulomb_try_each_shot.simulator.cpu.sampling
open QulombBasisCount.simulator.cpu.sampling

namespace TerminalRepeat

private def bases (draw : S → Usize × S) : Nat → S → List Nat → List Nat × S
  | 0, seed, history => (history, seed)
  | n+1, seed, history =>
    let (basis, next) := draw seed
    bases draw n next (basis.val :: history)

private def leaf (draw : S → Usize × S) (state : S × Slice U32) :
    Aeneas.Std.Result (core.result.Result Unit QulombBasisCount.error.CoreError × (S × Slice U32)) := do
  let (basis, next) := draw state.1
  let (result, output) ← increment_terminal_basis_count state.2 basis
  pure (result, (next, output))

-- The fallible iterator itself comes from production. Here the successful CDF
-- leaf is parameterized by its deterministic next basis and RNG state, not by
-- i.i.d. draws or exact floating-point agreement. Record-only callback semantics
-- is explicit, and the histogram doesn't depend on host FFI or allocation.
theorem terminal_replay_histogram {S : Type} {width : Nat}
    (draw : S → Usize × S)
    (validDraw : ∀ seed, (draw seed).1.val < width)
    (inst : core.ops.function.FnMut (S × Slice U32) Unit
      (core.result.Result Unit QulombBasisCount.error.CoreError))
    (realCallback : ∀ context, inst.call_mut context () = leaf draw context)
    (step : (S × Slice U32) → core.result.Result Unit QulombBasisCount.error.CoreError × (S × Slice U32))
    (stepContract : ∀ context, leaf draw context = .ok (step context))
    (shots : Usize)
    (history : List Nat) (hisLen : history.length + shots.val ≤ U32.max)
    (seed : S) (counts : Slice U32)
    (shape : counts.val.length = width)
    (histEq : counts.val.map UScalar.val = TerminalHistogram.counts width history) :
    try_each_shot inst shots (seed, counts)
      ⦃ out => ∃ final,
        out = (core.result.Result.Ok (), ((bases draw shots.val seed history).2, final)) ∧
        final.val.length = width ∧
        final.val.map UScalar.val =
          TerminalHistogram.counts width (bases draw shots.val seed history).1 ⦄ := by
  have replayProof : ∀ (n : Nat) (seed : S) (cs : Slice U32) (past : List Nat),
    past.length + n ≤ U32.max →
    cs.val.length = width →
    cs.val.map UScalar.val = TerminalHistogram.counts width past →
    ∃ (out : Slice U32), ActualRepeat.replay step n (seed,cs) = (core.result.Result.Ok (), ((bases draw n seed past).2,out)) ∧
      out.val.length = width ∧
      out.val.map UScalar.val = TerminalHistogram.counts width (bases draw n seed past).1 := by
    intro n
    induction n with
    | zero =>
      intro seed cs past _ hw heq
      exact ⟨cs, rfl, hw, heq⟩
    | succ n ih =>
      intro seed cs past hsize hw heq
      have hb := validDraw seed
      have bound : past.length < U32.max := by omega
      have wire : (draw seed).1.val < cs.val.length := by rwa [hw]
      have hh := increment_basis_preserves_histogram cs (draw seed).1 past U32.max
        (by rwa [hw]) wire bound (by omega)
      have fallible : leaf draw (seed, cs) ⦃ result => ∃ changed,
          result = (core.result.Result.Ok (), ((draw seed).2, changed)) ∧ changed.val.length = width ∧
          changed.val.map UScalar.val = TerminalHistogram.counts width ((draw seed).1.val :: past) ⦄ := by
        unfold leaf
        rcases hd : draw seed with ⟨index, nextSeed⟩
        simp only [hd] at hh ⊢
        step with hh
        exact ⟨next, result_post, by assumption, result_post1.trans hw,
          by rwa [hw] at result_post2⟩
      rw [stepContract] at fallible
      simp only [WP.spec_ok] at fallible
      obtain ⟨changed, leaves, shape', hist'⟩ := fallible
      obtain ⟨final, hf, lf, vf⟩ :=
        ih (draw seed).2 changed ((draw seed).1.val :: past) (by simp; omega) shape' hist'
      exact ⟨final, by simpa [ActualRepeat.replay, leaves, bases] using hf,
        lf, by simpa [bases] using vf⟩
  have h := ActualRepeat.repeated_source_exact inst step (fun a => (realCallback a).trans (stepContract a))
    shots (seed,counts)
  apply WP.spec_mono h
  intro out hout
  rw [hout]
  exact replayProof shots.val seed counts history hisLen shape histEq

#print axioms terminal_replay_histogram
end TerminalRepeat
