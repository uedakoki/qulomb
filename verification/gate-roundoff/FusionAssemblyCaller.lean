import Pair.AssemblyOrder
import FusionAssembly

open Aeneas Aeneas.Std QulombPair

namespace FusionAssembly

/-- Successive evaluated matrices for one target, before and after any prefix
    of the remaining operands. The first is copied, not multiplied by identity. -/
def prefixProduct {M : Type} (mul : M → M → M) (first : M)
    (rest : List M) (k : ℕ) : M :=
  (rest.take k).foldl (fun previous later => mul later previous) first

theorem one_more_matrix {M : Type} (mul : M → M → M) (first : M) (rest : List M)
    (k : ℕ) (within : k < rest.length) :
    prefixProduct mul first rest (k+1) = mul rest[k] (prefixProduct mul first rest k) := by
  simp only [prefixProduct, List.take_succ_eq_append_getElem within, List.foldl_append,
    List.foldl_cons, List.foldl_nil]

private theorem filter_first {M : Type} (target : Usize) (mul : M → M → M)
    (xs : List (Usize × M)) (before : Option M) :
    xs.foldl (CpuAssemblyRefinement.composeStep target mul) before =
      ((xs.filter fun x => x.1 == target).map Prod.snd).foldl
        (CpuAssemblyRefinement.appendMatrix mul) before := by
  induction xs generalizing before with
  | nil => rfl
  | cons g tail ih =>
    by_cases matchTarget : g.1 = target
    · simp [CpuAssemblyRefinement.composeStep, matchTarget, ih]
    · simp [CpuAssemblyRefinement.composeStep, matchTarget, ih]

theorem live_target_fold {G F B M : Type} (copy : core.marker.Copy M)
    (gi : core.ops.function.Fn F G (Option (Usize × M)))
    (mi : core.ops.function.Fn B (M × M) M)
    (get : F) (multiply : B) (gate : G → Usize × M) (mul : M → M → M)
    (xs : Slice G) (target : Usize) (first : M) (rest : List M)
    (hget : ∀ g ∈ xs.val, gi.call get g = .ok (some (gate g)))
    (hmul : ∀ later earlier, mi.call multiply (later, earlier) = .ok (mul later earlier))
    (source : (((xs.val.map gate).filter fun x => x.1 == target).map Prod.snd) = first :: rest) :
    simulator.fusion.assembly.order.compose_target copy gi mi xs target get multiply
      ⦃ out => out = .Ok (some (prefixProduct mul first rest rest.length)) ⦄ := by
  apply WP.spec_mono (CpuAssemblyRefinement.actual_compose_target
    copy gi mi get multiply gate mul xs target hget hmul)
  intro out correct
  rw [correct, ← List.foldl_map, filter_first, source]
  have accum (p : M) (ts : List M) :
      ts.foldl (CpuAssemblyRefinement.appendMatrix mul) (some p) =
        some (ts.foldl (fun previous later => mul later previous) p) := by
    induction ts generalizing p with
    | nil => rfl
    | cons g tail ih => simpa [CpuAssemblyRefinement.appendMatrix] using ih (mul g p)
  simp [CpuAssemblyRefinement.appendMatrix, prefixProduct, accum]

open CpuDenseRoundoff (Nearest checkedFormat radius)
open scoped BigOperators

-- End-to-end at the generated target-fold boundary: each active callback
-- supplies its decoded cell, then the finite-column certificate follows.
theorem live_target_column_budget {G F B M : Type}
    (copy : core.marker.Copy M)
    (gi : core.ops.function.Fn F G (Option (Usize × M)))
    (mi : core.ops.function.Fn B (M × M) M)
    (get : F) (multiply : B) (gate : G → Usize × M) (mul : M → M → M)
    (xs : Slice G) (target : Usize) (first : M) (rest : List M)
    (re im : M → Plane)
    (hget : ∀ g ∈ xs.val, gi.call get g = .ok (some (gate g)))
    (hmul : ∀ later earlier, mi.call multiply (later, earlier) = .ok (mul later earlier))
    (source : (((xs.val.map gate).filter fun x => x.1 == target).map Prod.snd) = first :: rest)
    (binade : ℤ) (lo : -126 ≤ binade) (hi : binade ≤ 127) (r : ℚ → Option ℚ)
    (primitive : Nearest .f32 r (radius .f32 binade))
    (signed : ∀ x, r (-x) = (r x).map Neg.neg)
    (gain product : ℕ → ℚ) :
    let n := rest.length
    let next := fun (k : ℕ) => rest[k]?.getD first
    let running := prefixProduct mul first rest
    let f := checkedFormat .f32 binade lo hi r primitive
    (∀ k < n, 0 ≤ gain k) →
    (∀ k < n, ∀ o, ∑ j, |matrix (re (next k)) (im (next k)) o j| ≤ gain k) →
    (∀ k < n, 4*product k + 7*f.quantum ≤ f.radius) →
    (∀ k < n, ∀ (c : Fin 2) o j,
      |matrix (re (next k)) (im (next k)) o j * column (re (running k)) (im (running k)) c j| ≤ product k) →
    (∀ k < n, ∀ (c : Fin 2) (o : Lane),
      NativeFusionAssembly.entry r (re (next k)) (im (next k)) (re (running k)) (im (running k))
        (o.val / 2) c (o.val % 2 != 0) =
      some (column (re (mul (next k) (running k))) (im (mul (next k) (running k))) c o)) →
    simulator.fusion.assembly.order.compose_target copy gi mi xs target get multiply
      ⦃ out => ∃ packed, out = .Ok (some packed) ∧ ∀ (c : Fin 2) o,
        |column (re packed) (im packed) c o -
        exactColumn (re ∘ next) (im ∘ next) (column (re first) (im first) c) n o| ≤
          GateRoundoff.total gain (fun _ => 8*f.quantum) 0 n ⦄ := by
  let next := fun (k : ℕ) => rest[k]?.getD first
  let running := prefixProduct mul first rest
  dsimp only
  intro nonnegative mass fits inputs machine
  have ready k (inside : k < rest.length) (c : Fin 2) (o : Lane) :
      NativeFusionAssembly.entry r (re (next k)) (im (next k)) (re (running k)) (im (running k))
        (o.val / 2) c (o.val % 2 != 0) = some (column (re (running (k+1))) (im (running (k+1))) c o) := by
    have same : running (k+1) = mul (next k) (running k) := by
      simpa [next, List.getElem?_eq_getElem inside] using one_more_matrix mul first rest k inside
    simpa only [same] using machine k inside c o
  apply WP.spec_mono (live_target_fold copy gi mi get multiply gate mul xs target first rest
    hget hmul source)
  intro out result
  refine ⟨running rest.length, result, ?_⟩
  intro c o
  exact f32_assembly_run r binade lo hi primitive signed (re ∘ next) (im ∘ next)
    (re ∘ running) (im ∘ running) rest.length gain product nonnegative mass fits inputs ready
    rest.length le_rfl c o

#print axioms one_more_matrix
#print axioms live_target_fold
#print axioms live_target_column_budget

end FusionAssembly
