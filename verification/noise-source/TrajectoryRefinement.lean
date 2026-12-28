import TrajectorySpec
import TrajectoryStatePath

/-! Relations from existing checked operational projections to the independent
trajectory specification. Assumed transport and per-operation residuals here
are not statements about the accuracy of arbitrary device instructions. -/
namespace TrajectoryRefinement

-- Select by the already-proven exact heap/reference law, but state the result
-- in the independent flat Born interval. This lemma does not identify actual
-- finite device reductions or the finite encoded draw with the reference.
theorem ideal_terminal {n : Nat} (state : TrajectorySpec.State n ℚ)
    (tree : TrajectoryTerminal.Tree) (draw : ℚ)
    (leaves : TrajectoryTerminal.leaves tree = List.ofFn (TrajectorySpec.born state))
    (nonnegative : TrajectoryTerminal.nonnegative tree)
    (positive : 0 < TrajectoryTerminal.mass tree) (lower : 0 ≤ draw) (upper : draw < 1) :
    ∃ key : Fin n, key.val = TrajectoryTerminal.choose tree (draw*TrajectoryTerminal.mass tree) ∧
      TrajectorySpec.terminal state draw key := by
  let key := TrajectoryTerminal.choose tree (draw*TrajectoryTerminal.mass tree)
  have i := TrajectoryTerminal.choose_interval tree (draw*TrajectoryTerminal.mass tree) nonnegative
    (mul_nonneg lower positive.le) (by simpa using mul_lt_mul_of_pos_right upper positive)
  have picked : TrajectorySpec.interval (List.ofFn (TrajectorySpec.born state)) key
      (draw*(List.ofFn (TrajectorySpec.born state)).sum) := by
    rw [← leaves]
    exact i
  have bound : key < n := by simpa using picked.1
  exact ⟨⟨key,bound⟩,rfl,lower,upper,picked⟩

theorem reference_shot {n : Nat} (ops : List (TrajectorySpec.Operation n ℚ))
    (initial last : TrajectorySpec.State n ℚ) (draws : List ℚ) (draw : ℚ)
    (run : TrajectorySpec.Run ops (draws,initial) ([draw],last))
    (tree : TrajectoryTerminal.Tree)
    (leaves : TrajectoryTerminal.leaves tree = List.ofFn (TrajectorySpec.born last))
    (nonnegative : TrajectoryTerminal.nonnegative tree)
    (positive : 0 < TrajectoryTerminal.mass tree) (lower : 0 ≤ draw) (upper : draw < 1) :
    TrajectorySpec.shotOutcome (E := Empty) ops initial (.ok draws)
      (.ok (TrajectoryTerminal.choose tree (draw*TrajectoryTerminal.mass tree))) := by
  obtain ⟨key, value, endpoint⟩ := ideal_terminal last tree draw leaves nonnegative positive lower upper
  exact ⟨key, value, last, draw, run, endpoint⟩

section
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

-- Attach the independent normalized step to the actual generated lane update.
-- The independently selected branch must already be reconciled to the host's
-- selection. The divisor is the checked *used* mass, not a guess that cached
-- CUDA and freshly measured Metal will produce equal values.
theorem selected_source_state {n : Nat} (ks : List (TrajectorySpec.Matrix n F))
    (v : TrajectorySpec.State n F) (j : Fin ks.length) (draw : F) (rest : List F)
    (picked : TrajectorySpec.pick (TrajectorySpec.weights ks v) draw j.val)
    (mul : F → F → F) (scratch : Nat → TrajectorySpec.Cell F)
    {pRoot qRoot floor s massErr hostErr actionErr mag mulErr : F}
    (normalizeIdeal : TrajectorySpec.mass (TrajectorySpec.act ks[j] v) = pRoot^2)
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (massErrBound : |pRoot^2-qRoot^2| ≤ massErr) (host : |s-1/qRoot| ≤ hostErr)
    (action : ∀ i : Fin n, TrajectoryNormalizationBound.close actionErr
      (scratch i) (TrajectorySpec.act ks[j] v i))
    (fits : ∀ i : Fin n, |(TrajectorySpec.act ks[j] v i).1| ≤ mag ∧
      |(TrajectorySpec.act ks[j] v i).2| ≤ mag)
    (multiply : ∀ i : Fin n, let (re,im) := scratch i
      |mul re s-re*s| ≤ mulErr ∧ |mul im s-im*s| ≤ mulErr) :
    ∃ ideal : TrajectorySpec.State n F,
      TrajectorySpec.Step (.inr ks) (draw::rest,v) (rest,ideal) ∧
      ∀ i : Fin n, ∃ stored,
        NativeTrajectory.normalize n i mul s scratch = some (i.val,stored) ∧
        TrajectoryNormalizationBound.close
          (mulErr+(hostErr+1/floor)*actionErr+mag*(hostErr+massErr/(2*floor^3)))
          stored (ideal i) := by
  let ideal := TrajectorySpec.scale (1/pRoot) (TrajectorySpec.act ks[j] v)
  have pos := positive.trans_le pFloor
  have unit : TrajectorySpec.mass (TrajectorySpec.act ks[j] v)*(1/pRoot)^2 = 1 := by
    rw [normalizeIdeal, ← mul_pow, mul_one_div, div_self pos.ne', one_pow]
  refine ⟨ideal, .channel ks draw rest v j (1/pRoot) picked (one_div_pos.mpr pos) unit, ?_⟩
  intro i
  exact TrajectoryNormalizationBound.native_lane_error n i i.isLt mul scratch
    (TrajectorySpec.act ks[j] v i) positive pFloor qFloor massErrBound host (action i) (fits i)
    (multiply i).1 (multiply i).2
end

-- The public histogram is a function from keys to multiplicity, independent
-- of native row ordering/representation.
def visible : TrajectoryTerminal.Rows → Nat → Nat
  | [], _ => 0
  | (key, count)::rest, query => (if key = query then count else 0)+visible rest query

private theorem add_visible (rows : TrajectoryTerminal.Rows) (key query : Nat) :
    visible (TrajectoryTerminal.addRow key rows) query =
      visible rows query+(if key = query then 1 else 0) := by
  induction rows with
  | nil => simp [visible, TrajectoryTerminal.addRow]
  | cons r rs ih =>
    rcases r with ⟨rk,n⟩
    by_cases hlt : key < rk
    · simp only [TrajectoryTerminal.addRow, hlt, ite_eq_left, visible]
      omega
    · by_cases heq : key = rk
      · subst rk
        by_cases h : key = query <;> simp [TrajectoryTerminal.addRow, visible, h]
        omega
      · simp only [TrajectoryTerminal.addRow, hlt, heq, ite_false, visible, ih]
        omega

private theorem prefix_observations {E : Type} (key : Nat) (rest : List (Except E Nat)) :
    TrajectorySpec.observations (.ok key :: rest) =
      (TrajectorySpec.observations rest).map (fun counts query => counts query+(if key = query then 1 else 0)) := by
  unfold TrajectorySpec.observations
  cases h : rest.mapM id with
  | error e => simp [List.mapM_cons, h, Bind.bind, Except.bind, Except.map]
  | ok ks =>
    simp [List.mapM_cons, h, Bind.bind, Except.bind, Pure.pure, Except.pure, Except.map]
    funext query
    by_cases eq : key = query <;> simp_all

-- Any actual sequence (not assumed to have correct sampled keys) refines
-- the visible histogram of that sequence, including the first typed error.
-- A separate shot-level refinement is what licenses supplying ideal keys.
theorem collect_visible {E : Type} (runShot : Nat → Except E Nat) (ids : List Nat)
    (rows : TrajectoryTerminal.Rows) :
    (TrajectoryTerminal.collect runShot rows ids).map visible =
    (TrajectorySpec.observations (ids.map runShot)).map
      (fun added query => visible rows query+added query) := by
  induction ids generalizing rows with
  | nil => rfl
  | cons i ids ih =>
    cases h : runShot i with
    | error e => simp [TrajectoryTerminal.collect, TrajectorySpec.observations, h,
        List.mapM_cons, Bind.bind, Except.bind, Except.map]
    | ok key =>
      rw [TrajectoryTerminal.collect, h, ih]
      simp only [List.map_cons, h, prefix_observations]
      cases Trail : TrajectorySpec.observations (List.map runShot ids) with
      | error e => rfl
      | ok added =>
        simp only [Except.map, Except.ok.injEq]
        funext query
        rw [add_visible]
        omega

-- Assemble a whole batch from per-shot conformance, rather than assuming
-- two separately defined per-shot keys are equal. The certificate for each
-- actual shot still needs its schedule, draws, launch and terminal witnesses.
theorem public_after_local_refinement {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : Nat} (ops : List (TrajectorySpec.Operation n F)) (initial : TrajectorySpec.State n F)
    (input : Nat → Except E (List F)) (actual model : Nat → Except E Nat) (ids : List Nat)
    (actualConforms : ∀ i ∈ ids, TrajectorySpec.shotOutcome ops initial (input i) (actual i))
    (modelConforms : ∀ i ∈ ids, TrajectorySpec.shotOutcome ops initial (input i) (model i)) :
    (TrajectoryTerminal.collect actual [] ids).map visible =
    TrajectorySpec.observations (ids.map model) := by
  have same : ids.map actual = ids.map model := by
    apply List.map_congr_left
    intro i hi
    exact TrajectorySpec.outcome_deterministic (actualConforms i hi) (modelConforms i hi)
  rw [collect_visible, same]
  cases h : TrajectorySpec.observations (ids.map model) <;> simp only [Except.map, visible, zero_add]

#print axioms ideal_terminal
#print axioms reference_shot
#print axioms selected_source_state
#print axioms collect_visible
#print axioms public_after_local_refinement
end TrajectoryRefinement
