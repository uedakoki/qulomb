import Pair.Funs
import Pair.GroupOrder

open Aeneas Aeneas.Std QulombPair

namespace CpuAssemblyRefinement

def appendMatrix {M : Type} (mul : M → M → M) (acc : Option M) (m : M) : Option M :=
  some (match acc with | none => m | some p => mul m p)

def composeStep {M : Type} (target : Usize) (mul : M → M → M)
    (acc : Option M) (t : Usize × M) : Option M :=
  if t.1 = target then appendMatrix mul acc t.2 else acc

private theorem actual_step {G M F B : Type}
    (gi : core.ops.function.Fn F G (Option (Usize × M)))
    (mi : core.ops.function.Fn B (M × M) M)
    (get : F) (multiply : B) (gate : G → Usize × M) (mul : M → M → M)
    (xs : Slice G) (target index : Usize) (acc : Option M)
    (hlt : index.val < xs.val.length)
    (hget : ∀ g ∈ xs.val, gi.call get g = .ok (some (gate g)))
    (hmul : ∀ x y, mi.call multiply (x, y) = .ok (mul x y)) :
    simulator.fusion.assembly.order.compose_target_loop.body gi mi xs target get multiply index false acc
      ⦃ r => ∃ i : Usize, i.val = index.val + 1 ∧
        r = .cont (i, false, composeStep target mul acc (gate xs.val[index.val])) ⦄ := by
  unfold simulator.fusion.assembly.order.compose_target_loop.body
  have hin : index < Slice.len xs := by scalar_tac
  have hmax : xs.val.length ≤ Usize.max := Slice.length_ineq xs
  simp only [hin, Bool.false_eq_true, ↓reduceIte]
  step
  have hg : t ∈ xs.val := by rw [t_post]; exact List.getElem_mem hlt
  simp [hget t hg]
  cases er : gate t with
  | mk q m =>
    by_cases h : q = target
    · simp only [h]
      cases acc with
      | none =>
        simp
        step
        exact ⟨index1, index1_post, by simp [composeStep, appendMatrix, ← t_post, er, h]⟩
      | some previous =>
        simp [hmul]
        step
        exact ⟨index1, index1_post, by simp [composeStep, appendMatrix, ← t_post, er, h]⟩
    · simp [h]
      step
      exact ⟨index1, index1_post, by simp [composeStep, ← t_post, er, h]⟩

theorem actual_compose_target {G M F B : Type} (copy : core.marker.Copy M)
    (gi : core.ops.function.Fn F G (Option (Usize × M)))
    (mi : core.ops.function.Fn B (M × M) M)
    (get : F) (multiply : B) (gate : G → Usize × M) (mul : M → M → M)
    (xs : Slice G) (target : Usize)
    (hget : ∀ g ∈ xs.val, gi.call get g = .ok (some (gate g)))
    (hmul : ∀ x y, mi.call multiply (x, y) = .ok (mul x y)) :
    simulator.fusion.assembly.order.compose_target copy gi mi xs target get multiply
      ⦃ r => r = .Ok (xs.val.foldl (fun acc g => composeStep target mul acc (gate g)) none) ⦄ := by
  let folding := fun acc g => composeStep target mul acc (gate g)
  let inv : Usize × Bool × Option M → Prop := fun (index, invalid, acc) =>
    index.val ≤ xs.val.length ∧ invalid = false ∧ acc = (xs.val.take index.val).foldl folding none
  let phase : Usize × Bool × Option M → Nat := fun (index, _, _) => xs.val.length - index.val
  have loop_correct :
      simulator.fusion.assembly.order.compose_target_loop gi mi xs target get multiply 0#usize false none
        ⦃ r => r = (false, xs.val.foldl folding none) ⦄ := by
    unfold simulator.fusion.assembly.order.compose_target_loop
    apply loop.spec_decr_nat phase inv
    · rintro ⟨i, bad, acc⟩ ⟨hle, rfl, hacc⟩
      by_cases hlt : i.val < xs.val.length
      · apply WP.spec_mono (actual_step gi mi get multiply gate mul xs target i acc hlt hget hmul)
        rintro _ ⟨i', hi', rfl⟩
        refine ⟨⟨by omega, rfl, ?_⟩, ?_⟩
        · rw [hi', List.take_succ_eq_append_getElem hlt, List.foldl_append,
              List.foldl_cons, List.foldl_nil, ← hacc]
        · change xs.val.length - i'.val < xs.val.length - i.val
          omega
      · unfold simulator.fusion.assembly.order.compose_target_loop.body
        have hn : ¬ i < Slice.len xs := by scalar_tac
        simp only [hn, ↓reduceIte, WP.spec_ok]
        have e : i.val = xs.val.length := by omega
        simpa [e] using hacc
    · simp [inv]
  unfold simulator.fusion.assembly.order.compose_target
  apply WP.spec_bind loop_correct
  rintro ⟨b, a⟩ h
  simp_all [WP.spec_ok, folding]


open Lean.Grind

def applyOptional {I S : Type} [DecidableEq I] [Lean.Grind.CommSemiring S] (t : I)
    (m : Option (Fusion.Matrix S)) (state : Fusion.State I S) : Fusion.State I S :=
  match m with
  | none => state
  | some matrix => Fusion.applyAt t matrix state

private theorem mul_then_act {I S : Type} [DecidableEq I] [Lean.Grind.CommSemiring S] (q : I)
    (earlier later : Fusion.Matrix S) (s : Fusion.State I S) :
    Fusion.applyAt q (Fusion.mul later earlier) s =
      Fusion.applyAt q later (Fusion.applyAt q earlier s) := by
  simpa [Fusion.sequenceMatrix, Fusion.mul, Lean.Grind.Semiring.one_mul, Lean.Grind.Semiring.zero_mul,
    Lean.Grind.AddCommMonoid.zero_add, Lean.Grind.AddCommMonoid.add_zero] using
      Fusion.applyAt_same_target_sequence q [earlier, later] s

private theorem composed_sequence_act {S : Type} [Lean.Grind.CommSemiring S] (t : Usize)
    (gs : List (Usize × Fusion.Matrix S)) (acc : Option (Fusion.Matrix S))
    (state : Fusion.State Usize S) :
    applyOptional t (gs.foldl (composeStep t Fusion.mul) acc) state =
      Fusion.run (Fusion.select t gs) (applyOptional t acc state) := by
  induction gs generalizing acc with
  | nil => rfl
  | cons g tail ih =>
    by_cases ht : g.1 = t
    · simp only [List.foldl_cons, composeStep, ht, ↓reduceIte]
      rw [ih]
      cases acc with
      | none => simp [Fusion.run, Fusion.select, ht, appendMatrix, applyOptional]
      | some a =>
        simp only [appendMatrix, applyOptional, mul_then_act]
        simp [Fusion.run, Fusion.select, ht]
    · simp [Fusion.select, ht, composeStep, ih]

theorem actual_composed_target_acts_in_source_order {G F B S : Type} [Lean.Grind.CommSemiring S]
    (copy : core.marker.Copy (Fusion.Matrix S))
    (gi : core.ops.function.Fn F G (Option (Usize × Fusion.Matrix S)))
    (mi : core.ops.function.Fn B (Fusion.Matrix S × Fusion.Matrix S) (Fusion.Matrix S))
    (get : F) (multiply : B) (gate : G → Usize × Fusion.Matrix S)
    (xs : Slice G) (target : Usize) (state : Fusion.State Usize S)
    (hget : ∀ g ∈ xs.val, gi.call get g = .ok (some (gate g)))
    (hmul : ∀ x y, mi.call multiply (x, y) = .ok (Fusion.mul x y)) :
    simulator.fusion.assembly.order.compose_target copy gi mi xs target get multiply
      ⦃ r => ∃ composed, r = .Ok composed ∧
        applyOptional target composed state =
          Fusion.applyAt target
            (Fusion.sequenceMatrix ((Fusion.select target (xs.val.map gate)).map Prod.snd)) state ⦄ := by
  apply WP.spec_mono (actual_compose_target copy gi mi get multiply gate Fusion.mul xs target hget hmul)
  intro r hr
  refine ⟨_, hr, ?_⟩
  rw [← List.foldl_map, composed_sequence_act]
  exact (Fusion.apply_selected_matrix target (xs.val.map gate) state).symm

/-- info: 'CpuAssemblyRefinement.actual_compose_target' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_compose_target
/-- info: 'CpuAssemblyRefinement.actual_composed_target_acts_in_source_order' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in
#print axioms actual_composed_target_acts_in_source_order
end CpuAssemblyRefinement
