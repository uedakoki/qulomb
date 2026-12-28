import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring.List
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Ideal trajectory semantics, independent of backend layout and selection code.
Mathematical roots: finite-dimensional Kraus action and Born's rule. The
public boundary is a histogram of repeated basis measurements (QURI Parts
0.28 Sampler/StateSampler), not the order of a backend's sparse rows. -/
namespace TrajectorySpec

open scoped BigOperators

abbrev Cell (F : Type) := F × F
abbrev State (n : Nat) (F : Type) := Fin n → Cell F
abbrev Matrix (n : Nat) (F : Type) := Fin n → Fin n → Cell F
abbrev Operation (n : Nat) (F : Type) := Matrix n F ⊕ List (Matrix n F)

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}

-- Full basis matrices act on ordered registers. The placement/embedding
-- refinement is separate; neither layout nor host launch order defines this.
def act (a : Matrix n F) (v : State n F) : State n F := fun i =>
  ((∑ j : Fin n, ((a i j).1*(v j).1-(a i j).2*(v j).2)),
   (∑ j : Fin n, ((a i j).1*(v j).2+(a i j).2*(v j).1)))

def born (v : State n F) (i : Fin n) : F := (v i).1^2+(v i).2^2

def mass (v : State n F) : F := (List.ofFn (born v)).sum

def scale (s : F) (v : State n F) : State n F := fun i => ((v i).1*s,(v i).2*s)

-- Independent flat CDF; this is not a Rust scan or a GPU reduction tree.
-- Ideal draw lies in [0,1); a rounded device draw or tie is not given a
-- product policy by this exact relation.
def interval (weights : List F) (i : Nat) (x : F) : Prop :=
  i < weights.length ∧
  (weights.take i).sum ≤ x ∧ x < (weights.take (i+1)).sum

def pick (weights : List F) (draw : F) (i : Nat) : Prop :=
  0 ≤ draw ∧ draw < 1 ∧ interval weights i (draw*weights.sum)

def weights (ops : List (Matrix n F)) (v : State n F) : List F :=
  ops.map fun a => mass (act a v)

theorem interval_positive {weights : List F} {j : Nat} {x : F}
    (h : interval weights j x) : ∃ hj : j < weights.length, 0 < weights[j]'hj := by
  obtain ⟨hj,lo,hi⟩ := h
  refine ⟨hj,?_⟩
  rw [List.take_succ_eq_append_getElem hj, List.sum_append] at hi
  simp only [List.sum_cons,List.sum_nil,add_zero] at hi
  linarith

theorem prefix_mono (weights : List F) (nonnegative : ∀ x ∈ weights, 0 ≤ x)
    {i j : Nat} (ordered : i ≤ j) : (weights.take i).sum ≤ (weights.take j).sum := by
  induction weights generalizing i j with
  | nil => simp
  | cons w ws ih =>
    have hw := nonnegative w (by simp)
    have hs : ∀ x ∈ ws, 0 ≤ x := fun x hx => nonnegative x (by simp [hx])
    cases i with
    | zero =>
      simp only [List.take_zero, List.sum_nil]
      exact List.sum_nonneg fun x hx => nonnegative x (List.mem_of_mem_take hx)
    | succ i =>
      cases j with
      | zero => omega
      | succ j => simpa using add_le_add_left (ih hs (Nat.le_of_succ_le_succ ordered)) w

theorem interval_unique {weights : List F} {i j : Nat} {x : F}
    (nonnegative : ∀ w ∈ weights, 0 ≤ w)
    (a : interval weights i x) (b : interval weights j x) : i = j := by
  by_contra different
  rcases Nat.lt_or_gt_of_ne different with h | h
  · exact (not_lt_of_ge ((prefix_mono weights nonnegative h).trans b.2.1)) a.2.2
  · exact (not_lt_of_ge ((prefix_mono weights nonnegative h).trans a.2.1)) b.2.2

theorem born_nonnegative (v : State n F) (i : Fin n) : 0 ≤ born v i := by
  exact add_nonneg (sq_nonneg _) (sq_nonneg _)

omit [LinearOrder F] [IsStrictOrderedRing F] in
theorem born_scale (s : F) (v : State n F) (i : Fin n) : born (scale s v) i = born v i*s^2 := by
  unfold born scale
  ring

omit [LinearOrder F] [IsStrictOrderedRing F] in
theorem mass_scale (s : F) (v : State n F) : mass (scale s v) = mass v*s^2 := by
  unfold mass
  rw [show List.ofFn (born (scale s v)) = (List.ofFn (born v)).map (· * s^2) from by
    rw [List.map_ofFn]
    congr 1
    funext i
    exact born_scale s v i]
  simpa using (List.sum_map_mul_right (List.ofFn (born v)) id (s^2))

theorem mass_nonnegative (v : State n F) : 0 ≤ mass v := by
  apply List.sum_nonneg
  intro x hx
  obtain ⟨i,hi⟩ := List.mem_ofFn.mp hx
  exact hi ▸ born_nonnegative v i

theorem weights_nonnegative (ks : List (Matrix n F)) (v : State n F) :
    ∀ w ∈ weights ks v, 0 ≤ w := by
  intro w hw
  obtain ⟨k,_,rfl⟩ := List.mem_map.mp hw
  exact mass_nonnegative _

theorem normalized_scale_unique {p a b : F} (pa : 0 < a) (pb : 0 < b)
    (ha : p*a^2 = 1) (hb : p*b^2 = 1) : a = b := by
  have pn : p ≠ 0 := by intro zero; simp [zero] at ha
  have factor : p*(a-b)*(a+b) = 0 := by
    calc
      _ = p*a^2-p*b^2 := by ring
      _ = 0 := sub_eq_zero.mpr (ha.trans hb.symm)
  have prod : p*(a-b) = 0 := (mul_eq_zero.mp factor).resolve_right (add_pos pa pb).ne'
  exact sub_eq_zero.mp ((mul_eq_zero.mp prod).resolve_left pn)

-- Draws are arguments, so this specification requires neither IID nor
-- a particular RNG or seed equality. A gate consumes no supplied draw.
inductive Step : Operation n F → (List F × State n F) → (List F × State n F) → Prop where
  | gate (u : Matrix n F) (draws : List F) (v : State n F) :
      Step (.inl u) (draws,v) (draws,act u v)
  | channel (ks : List (Matrix n F)) (draw : F) (rest : List F) (v : State n F)
      (j : Fin ks.length) (s : F) (picked : pick (weights ks v) draw j.val)
      (positive : 0 < s) (unit : mass (act ks[j] v)*s^2 = 1) :
      Step (.inr ks) (draw::rest,v) (rest,scale s (act ks[j] v))

/-- Weighting every operator and recomputing just the selected action
    cannot normalize a zero-mass branch under the exact CDF relation. -/
theorem selected_replay (ks : List (Matrix n F)) (v : State n F)
    (draw s : F) (j : Fin ks.length) (rest : List F)
    (picked : pick (weights ks v) draw j.val)
    (positive : 0 < s) (unit : mass (act ks[j] v) * s^2 = 1) :
    0 < mass (act ks[j] v) ∧ mass (scale s (act ks[j] v)) = 1 ∧
      Step (.inr ks) (draw :: rest, v) (rest, scale s (act ks[j] v)) := by
  obtain ⟨_, pos⟩ := interval_positive picked.2.2
  refine ⟨?_, (mass_scale _ _).trans unit, .channel ks draw rest v j s picked positive unit⟩
  simpa [weights] using pos

#print axioms selected_replay

theorem step_deterministic {op : Operation n F} {a b c : List F × State n F}
    (x : Step op a b) (y : Step op a c) : b = c := by
  cases x with
  | gate u draws v => cases y; rfl
  | channel ks draw rest v index scale₁ picked₁ pos₁ unit₁ =>
    cases y with
    | channel =>
      rename_i scale₂ pos₂ j unit₂ picked₂
      have eq : index = j := Fin.ext (interval_unique (weights_nonnegative ks v) picked₁.2.2 picked₂.2.2)
      subst j
      rw [normalized_scale_unique pos₁ pos₂ unit₁ unit₂]

inductive Run : List (Operation n F) → (List F × State n F) → (List F × State n F) → Prop where
  | done (state : List F × State n F) : Run [] state state
  | next {op : Operation n F} {ops : List (Operation n F)} {a b c : List F × State n F}
      (step : Step op a b) (rest : Run ops b c) : Run (op::ops) a c

theorem run_deterministic {ops : List (Operation n F)} {a b c : List F × State n F}
    (x : Run ops a b) (y : Run ops a c) : b = c := by
  induction x generalizing c with
  | done state => cases y; rfl
  | next x first ih =>
    cases y with
    | next y second =>
      cases step_deterministic x y
      exact ih second

def terminal (v : State n F) (draw : F) (key : Fin n) : Prop :=
  pick (List.ofFn (born v)) draw key.val

def shot (ops : List (Operation n F)) (initial : State n F) (draws : List F) (key : Fin n) : Prop :=
  ∃ last draw, Run ops (draws,initial) ([draw],last) ∧ terminal last draw key

theorem shot_deterministic {ops : List (Operation n F)} {initial : State n F}
    {draws : List F} {a b : Fin n} (x : shot ops initial draws a) (y : shot ops initial draws b) : a = b := by
  obtain ⟨s₁,d₁,run₁,pick₁⟩ := x
  obtain ⟨s₂,d₂,run₂,pick₂⟩ := y
  have eq := run_deterministic run₁ run₂
  cases Prod.mk.inj eq with
  | intro d s =>
    cases List.cons.inj d |>.1
    subst s₂
    apply Fin.ext
    exact interval_unique (fun w hm => by obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hm; exact born_nonnegative s₁ i)
      pick₁.2.2 pick₂.2.2

-- An operation/admission layer supplies a typed failure or the admitted draws
-- for this shot. The mathematical relation does not invent which error or
-- resolution to use for an input outside the admitted contract.
def shotOutcome {E : Type} (ops : List (Operation n F)) (initial : State n F)
    (input : Except E (List F)) (result : Except E Nat) : Prop :=
  match input, result with
  | .ok draws, .ok key => ∃ i : Fin n, i.val = key ∧ shot ops initial draws i
  | .error e, .error reported => e = reported
  | _, _ => False

theorem outcome_deterministic {E : Type} {ops : List (Operation n F)} {initial : State n F}
    {input : Except E (List F)} {actual ideal : Except E Nat}
    (a : shotOutcome ops initial input actual) (b : shotOutcome ops initial input ideal) : actual = ideal := by
  cases input <;> cases actual <;> cases ideal <;> simp only [shotOutcome] at a b
  · exact congrArg Except.error (a.symm.trans b)
  · obtain ⟨i, rfl, ai⟩ := a
    obtain ⟨j, rfl, bj⟩ := b
    rw [shot_deterministic ai bj]

-- Report repeats by observed computational-basis key, irrespective of
-- storage ordering. A typed failure is supplied by the admission/transport
-- relation, not chosen by the ideal mathematics. mapM selects the first
-- supplied error in shot order; no partial rows are made observable.
def observations {E : Type} (shots : List (Except E Nat)) : Except E (Nat → Nat) :=
  (shots.mapM id).map fun keys => fun key => keys.count key

@[simp] theorem observations_ok {E : Type} (keys : List Nat) :
    observations (keys.map (Except.ok (ε := E))) = .ok (fun key => keys.count key) := by
  have unwrap : (keys.map (Except.ok (ε := E))).mapM id = .ok keys := by
    induction keys with
    | nil => rfl
    | cons key tail ih => simp [List.mapM_cons, ih, Bind.bind, Except.bind, Pure.pure, Except.pure]
  simp [observations, unwrap, Except.map]

theorem first_failure {E : Type} (keys : List Nat) (e : E) (pending : List (Except E Nat)) :
    observations (keys.map Except.ok ++ Except.error e :: pending) = .error e := by
  have unwrap : (keys.map Except.ok ++ Except.error e :: pending).mapM id = .error e := by
    induction keys with
    | nil => rfl
    | cons key tail ih => simp [List.mapM_cons, ih, Bind.bind, Except.bind]
  rw [observations, unwrap]
  rfl

#print axioms interval_positive
#print axioms shot_deterministic
#print axioms outcome_deterministic
#print axioms mass_scale
#print axioms first_failure

end TrajectorySpec
