import Kraus
import Schedule
import Measurement
import DensityTrajectoryLaw
import TerminalPayload
import NativeCpuHistoryRoute
import NativeCpuTrajectory
import Lean.Util.CollectAxioms

namespace CpuDensityHistory

open scoped BigOperators
open Kraus

abbrev Vec (n : Nat) := Fin (2^n) → ℚ
abbrev Matrix (n : Nat) := Kraus.Mat (Fin (2^n)) ℚ

def basis (n : Nat) : List (Fin (2^n)) := List.finRange (2^n)

-- The coefficients and their occurrence/target order are inputs at the
-- accepted stored-payload seam. This specialization is for real stored
-- amplitudes and operators; the two-plane exact decode is a local premise.
structure Channel where
  targets : List Nat
  operators : List (Nat → Nat → ℚ)

def embedded (targets : List Nat) (k : Nat → Nat → ℚ) : Matrix n :=
  fun i j =>
    if (List.range n).all (fun q => targets.contains q || (i.val.testBit q == j.val.testBit q))
    then k (Measurement.pack i.val targets) (Measurement.pack j.val targets)
    else 0

def operators : Matrix n ⊕ Channel → List (Matrix n)
  | .inl k => [k]
  | .inr c => c.operators.map (embedded c.targets)

def steps (tail : List Channel) (ss : List (Schedule.GateStep (Matrix n) Channel)) :
    List (List (Matrix n)) :=
  (Schedule.source tail ss).map operators

def square (v : Vec n) (i : Fin (2^n)) : ℚ := v i * v i

def mass (v : Vec n) : ℚ := total (basis n) (square v)

def TP (ks : List (Matrix n)) : Prop :=
  ∀ r c, (total ks fun k => total (basis n) fun j => k j r * k j c) =
    if r = c then 1 else 0

private theorem total_is_sum (xs : List A) (f : A → ℚ) :
    total xs f = (xs.map f).sum := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    change f a + total rest f = f a + (rest.map f).sum
    rw [ih]

theorem mass_nonnegative (v : Vec n) : 0 ≤ mass v := by
  unfold mass
  rw [total_is_sum]
  exact List.sum_nonneg (by intro x hx; obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx; exact mul_self_nonneg _)

theorem ordered_branch_total (ks : List (Matrix n)) (v : Vec n) (tp : TP ks) :
    (ks.map (fun k => mass (act (basis n) k v))).sum = mass v := by
  have preserved := trace_preserved (basis n) id ks (mix id [v]) (List.nodup_finRange _)
    (fun r _ c _ => tp r c)
  rw [channel_mix (basis n) id rfl (fun _ _ => rfl) (fun _ _ => rfl)] at preserved
  have ss : paths (basis n) ks [v] = ks.map (fun k => act (basis n) k v) := by
    clear preserved tp
    induction ks with
    | nil => rfl
    | cons k rest ih => simpa [paths] using ih
  rw [ss] at preserved
  have traces (xs : List (Vec n)) : trace (basis n) (mix id xs) = total xs mass := by
    unfold trace mix
    rw [exchange]
    rfl
  rw [traces, traces, total_is_sum] at preserved
  simpa [total, List.map_map, Function.comp_def] using preserved

-- With exact reached primitives the live selector normalizes the list of
-- this event's operator masses by the parent mass, not by an unrelated
-- externally provided total. No law for the actual draw is assumed.
theorem reached_total_and_threshold (ks : List (Matrix n)) (v : Vec n)
    (tp : TP ks) (draw : ℚ) (positive : 0 < mass v) :
    let ordered := ks.map (fun k => mass (act (basis n) k v))
    ordered.sum / mass v = 1 ∧
      NativeCpuTrajectory.branchThreshold List.sum (·*·) draw ordered = draw * mass v := by
  simp [NativeCpuTrajectory.branchThreshold, ordered_branch_total ks v tp, ne_of_gt positive]

def planDensity (ks : List (List (Matrix n))) (v : Vec n) : Matrix n :=
  ks.foldl (fun rho op => channel (basis n) id op rho) (outer id v)

structure History (n : Nat) where
  current : Vec n
  reachedMasses : List (ℚ × ℚ)

def relativeTotal (ks : List (Matrix n)) (v : Vec n) : ℚ :=
  if 0 < mass v then (ks.map (fun k => mass (act (basis n) k v))).sum / mass v else 1

theorem exact_relative_total (ks : List (Matrix n)) (v : Vec n) (tp : TP ks) :
    relativeTotal ks v = 1 := by
  unfold relativeTotal
  split
  · rename_i positive
    exact (reached_total_and_threshold ks v tp 0 positive).1
  · rfl

def appendBranch (ks : List (Matrix n)) (k : Matrix n) (h : History n) : History n :=
  let child := act (basis n) k h.current
  ⟨child, h.reachedMasses ++ [(mass child, relativeTotal ks h.current)]⟩

-- Each occurrence owns its own list; flatMap preserves repeated operator
-- indices (including identical coefficient tables), never set-deduplicates.
def histories (ks : List (List (Matrix n))) (hs : List (History n)) : List (History n) :=
  ks.foldl (fun old op => op.flatMap fun k => old.map (appendBranch op k)) hs

theorem histories_subset (ks : List (List (Matrix n))) {small large : List (History n)}
    (included : small ⊆ large) : histories ks small ⊆ histories ks large := by
  induction ks generalizing small large with
  | nil => exact included
  | cons op rest ih =>
    apply ih
    intro h hh
    obtain ⟨k, hk, hrow⟩ := List.mem_flatMap.mp hh
    obtain ⟨prev, found, rfl⟩ := List.mem_map.mp hrow
    exact List.mem_flatMap.mpr ⟨k, hk, List.mem_map.mpr ⟨prev, included found, rfl⟩⟩

theorem history_values (ks : List (List (Matrix n))) (hs : List (History n)) :
    (histories ks hs).map History.current =
      ks.foldl (fun old op => paths (basis n) op old) (hs.map History.current) := by
  induction ks generalizing hs with
  | nil => rfl
  | cons op rest ih =>
    simp only [histories, List.foldl_cons]
    rw [← histories, ih]
    simp [paths, List.map_flatMap, List.map_map, appendBranch, Function.comp_def]

theorem density_is_history_mix (ks : List (List (Matrix n))) (v : Vec n) :
    planDensity ks v = mix id ((histories ks [⟨v, []⟩]).map History.current) := by
  have init : outer id v = mix id [v] := by ext i j; simp [mix, total]
  simp only [planDensity, history_values, List.map_cons, List.map_nil]
  rw [init, sequence_mix (basis n) id rfl (fun _ _ => rfl) (fun _ _ => rfl)]

private theorem trace_fold (ks : List (List (Matrix n))) (initial : Matrix n)
    (tp : ∀ op ∈ ks, TP op) :
    trace (basis n) (ks.foldl (fun rho op => channel (basis n) id op rho) initial) =
      trace (basis n) initial := by
  induction ks generalizing initial with
  | nil => rfl
  | cons op rest ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun k found => tp k (List.mem_cons_of_mem _ found))]
    exact trace_preserved (basis n) id op initial (List.nodup_finRange _)
      (fun r _ c _ => tp op List.mem_cons_self r c)

theorem density_unit (ks : List (List (Matrix n))) (v : Vec n)
    (tp : ∀ op ∈ ks, TP op) (normalized : mass v = 1) :
    trace (basis n) (planDensity ks v) = 1 := by
  rw [planDensity, trace_fold _ _ tp]
  exact normalized

private theorem member_zero (xs : List ℚ) (nn : ∀ x ∈ xs, 0 ≤ x)
    (zero : xs.sum = 0) (x : ℚ) (found : x ∈ xs) : x = 0 := by
  induction xs with
  | nil => simp at found
  | cons a rest ih =>
    have restNN y (hy : y ∈ rest) := nn y (List.mem_cons_of_mem _ hy)
    have a0 := nn a List.mem_cons_self
    have r0 := List.sum_nonneg restNN
    rw [List.sum_cons] at zero
    rcases List.mem_cons.mp found with rfl | later
    · linarith
    · exact ih restNN (by linarith) later

theorem mass_zero (v : Vec n) (zero : mass v = 0) : v = 0 := by
  unfold mass at zero
  rw [total_is_sum] at zero
  funext i
  have sq := member_zero _ (by
    intro x hx; obtain ⟨j, _, rfl⟩ := List.mem_map.mp hx
    exact mul_self_nonneg _) zero (square v i) (List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩)
  simpa [square] using sq

private theorem zero_branch (k : Matrix n) : act (basis n) k (0 : Vec n) = 0 := by
  ext i
  simp [act, total_zero]

def ValidHistory (h : History n) : Prop :=
  (∀ p ∈ h.reachedMasses, 0 ≤ p.1 ∧ p.2 = 1) ∧
  (∀ p ∈ h.reachedMasses, p.1 = 0 → h.current = 0)

private theorem branch_valid (ks : List (Matrix n)) (k : Matrix n) (h : History n)
    (tp : TP ks) (valid : ValidHistory h) : ValidHistory (appendBranch ks k h) := by
  constructor
  · intro p hp
    rcases List.mem_append.mp hp with old | fresh
    · exact valid.1 p old
    · obtain rfl := List.mem_singleton.mp fresh
      exact ⟨mass_nonnegative _, exact_relative_total ks _ tp⟩
  · intro p hp hz
    rcases List.mem_append.mp hp with old | fresh
    · change act (basis n) k h.current = 0
      rw [valid.2 p old hz, zero_branch]
    · obtain rfl := List.mem_singleton.mp fresh
      exact mass_zero _ hz

theorem histories_valid (ks : List (List (Matrix n))) (hs : List (History n))
    (tp : ∀ op ∈ ks, TP op) (valid : ∀ h ∈ hs, ValidHistory h) :
    ∀ h ∈ histories ks hs, ValidHistory h := by
  induction ks generalizing hs with
  | nil => exact valid
  | cons op rest ih =>
    apply ih _ (fun k hk => tp k (List.mem_cons_of_mem _ hk))
    intro h hh
    obtain ⟨k, _, found⟩ := List.mem_flatMap.mp hh
    obtain ⟨prev, hp, rfl⟩ := List.mem_map.mp found
    exact branch_valid op k prev (tp op List.mem_cons_self) (valid prev hp)

-- For an actually enumerated history a zero event drops its entire
-- contribution. Positive events have exact TP relative total 1, so the
-- ordered local conditional probabilities telescope; no RNG is modelled.
noncomputable def theoretical (h : History n) (i : Fin (2^n)) : ℚ :=
  if ∀ p ∈ h.reachedMasses, 0 < p.1 then
    DensityTrajectoryLaw.pathProbability 1 (square h.current i) h.reachedMasses
  else 0

theorem exact_history (h : History n) (valid : ValidHistory h) (i : Fin (2^n)) :
    theoretical h i = square h.current i := by
  classical
  unfold theoretical
  split
  · rename_i pos
    have totals : DensityTrajectoryLaw.pathTotal h.reachedMasses = 1 := by
      unfold DensityTrajectoryLaw.pathTotal
      apply List.prod_eq_one
      intro p hp
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hp
      exact (valid.1 x hx).2
    rw [DensityTrajectoryLaw.path_probability _ _ _ zero_lt_one
      (fun p hp => ⟨pos p hp, by rw [(valid.1 p hp).2]; exact zero_lt_one⟩)]
    simp [totals]
  · rename_i dead
    push Not at dead
    obtain ⟨p, member, np⟩ := dead
    rw [valid.2 p member (le_antisymm np (valid.1 p member).1)]
    simp [square]

noncomputable def trajectory (ks : List (List (Matrix n))) (v : Vec n) (i : Fin (2^n)) : ℚ :=
  total (histories ks [⟨v, []⟩]) (theoretical · i)

theorem trajectory_matches_density (ks : List (List (Matrix n))) (v : Vec n) (i : Fin (2^n))
    (tp : ∀ op ∈ ks, TP op) :
    planDensity ks v i i = trajectory ks v i := by
  rw [density_is_history_mix]
  simp only [trajectory, mix, outer, id_eq, total, List.foldr_map]
  change total _ (fun (h : History n) => square h.current i) = total _ _
  apply total_congr
  intro h hp
  exact (exact_history h (histories_valid ks _ tp (by simp [ValidHistory]) _ hp) i).symm

def diagonal (rho : Matrix n) : List ℚ := (basis n).map fun i => rho i i

theorem public_ideal_from_histories (ks : List (List (Matrix n))) (v : Vec n)
    (rho : Matrix n) (observed : rho = planDensity ks v)
    (tp : ∀ op ∈ ks, TP op) (norm : mass v = 1) (shots : Nat) (positive : 0 < shots) :
    let ds := diagonal rho
    ds.sum = 1 ∧ ∃ rows,
      TerminalPayload.ideal (.ok (TerminalPayload.normalize ds ds.sum)) shots = .ok rows ∧
      ∀ (i : Fin (2^n)) weight, (i.val, weight) ∈ rows ↔
        weight = trajectory ks v i * (shots : ℚ) ∧ 0 < weight := by
  subst rho
  dsimp only
  have unit := density_unit ks v tp norm
  rw [trace, total_is_sum] at unit
  change (diagonal (planDensity ks v)).sum = 1 at unit
  obtain ⟨rows, encoded, _, members⟩ := TerminalPayload.ideal_public
    (diagonal (planDensity ks v)) (diagonal (planDensity ks v)).sum shots positive
  refine ⟨unit, rows, encoded, ?_⟩
  intro i weight
  rw [members, unit]
  have item : (diagonal (planDensity ks v))[i.val]? = some (trajectory ks v i) := by
    simp [diagonal, basis, i.isLt, trajectory_matches_density _ _ _ tp]
  rw [item]
  simp only [Option.some.injEq, exists_eq_left', div_one]
  exact and_congr_left fun _ => eq_comm

inductive Precision where | f32 | f64

def returned (precision : Precision) (live : S) (spare : Option S) : S :=
  match precision with
  | .f32 => NativeCpuHistoryRoute.finish32 live spare
  | .f64 => NativeCpuHistoryRoute.finish64 live spare

theorem returned_is_live (precision : Precision) (live : S) (spare : Option S) :
    returned precision live spare = live := by
  cases precision <;> rfl

noncomputable def publicRows (precision : Precision) (live : Matrix n)
    (spare : Option (Matrix n)) (shots : Nat) : Except Unit (List (Nat × ℚ)) :=
  let ds := diagonal (returned precision live spare)
  TerminalPayload.ideal (.ok (TerminalPayload.normalize ds ds.sum)) shots

theorem same_accepted_request (precision : Precision) (v : Vec n)
    (tail : List Channel) (placement : List (Schedule.GateStep (Matrix n) Channel))
    (live : Matrix n) (spare : Option (Matrix n))
    (observed : live = planDensity (steps tail placement) v)
    (tp : ∀ ks ∈ steps tail placement, TP ks) (norm : mass v = 1)
    (fits : 2^n ≤ 2^64) (shots : Nat) (positive : 0 < shots) :
    (diagonal (returned precision live spare)).sum = 1 ∧ ∃ rows,
      publicRows precision live spare shots = .ok rows ∧
      ∀ (i : Fin (2^n)) w,
        NativeCpuTrajectory.key () i.val = .ok i.val ∧
          ((i.val, w) ∈ rows ↔ w = trajectory (steps tail placement) v i * (shots : ℚ) ∧ 0 < w) := by
  rw [returned_is_live]
  obtain ⟨one, rows, handed, each⟩ := public_ideal_from_histories _ _ live observed tp norm shots positive
  have publ : publicRows precision live spare shots = .ok rows := by
    unfold publicRows
    rw [returned_is_live]
    exact handed
  exact ⟨one, rows, publ, fun i w => ⟨by
    unfold NativeCpuTrajectory.key
    rw [ite_eq_left (i.isLt.trans_le fits)], each i w⟩⟩

-- Keep the public claim positional, and require a typed result over the
-- actual projected owner, not the name of an independent ensemble theorem.
example (precision : Precision) (v : Vec n)
    (tail : List Channel) (placement : List (Schedule.GateStep (Matrix n) Channel))
    (live : Matrix n) (spare : Option (Matrix n))
    (observed : live = planDensity (steps tail placement) v)
    (tp : ∀ ks ∈ steps tail placement, TP ks) (norm : mass v = 1)
    (fits : 2^n ≤ 2^64) (shots : Nat) (positive : 0 < shots) :
    (diagonal (returned precision live spare)).sum = 1 ∧ ∃ rows,
      publicRows precision live spare shots = .ok rows ∧
      ∀ (i : Fin (2^n)) w, NativeCpuTrajectory.key () i.val = .ok i.val ∧
        ((i.val, w) ∈ rows ↔ w = trajectory (steps tail placement) v i * (shots : ℚ) ∧ 0 < w) :=
  same_accepted_request precision v tail placement live spare observed tp norm fits shots positive

open Lean Elab Command in
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``history_values, ``ordered_branch_total, ``reached_total_and_threshold,
      ``exact_relative_total, ``density_unit, ``exact_history, ``trajectory_matches_density,
      ``returned_is_live, ``same_accepted_request] do
    let extra := (← Lean.collectAxioms name).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do throwError "unexpected CPU density-history axiom: {name} {extra}"
  logInfo "CPU density histories: exact committed diagonal, complete branch mass and original key"

end CpuDensityHistory
