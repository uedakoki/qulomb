import Pair.Fusion

namespace Fusion

open Lean.Grind

variable {I S : Type} [DecidableEq I] [CommSemiring S]
abbrev Gate (I S : Type) := I × Matrix S
abbrev State (I S : Type) := (I → Bool) → S

def run (gates : List (Gate I S)) (state : State I S) : State I S :=
  gates.foldl (fun s g => applyAt g.1 g.2 s) state

def select (target : I) (gates : List (Gate I S)) : List (Gate I S) :=
  gates.filter (fun g => g.1 == target)

def excludeTarget (target : I) (gates : List (Gate I S)) : List (Gate I S) :=
  gates.filter (fun g => g.1 != target)

omit [CommSemiring S] in
private theorem select_cons_yes (t : I) (g : Gate I S) (gs : List (Gate I S)) (h : g.1 = t) :
    select t (g :: gs) = g :: select t gs := by simp [select, h]

omit [CommSemiring S] in
private theorem select_cons_no (t : I) (g : Gate I S) (gs : List (Gate I S)) (h : g.1 ≠ t) :
    select t (g :: gs) = select t gs := by simp [select, h]

omit [CommSemiring S] in
private theorem excludeTarget_cons_yes (t : I) (g : Gate I S) (gs : List (Gate I S)) (h : g.1 = t) :
    excludeTarget t (g :: gs) = excludeTarget t gs := by simp [excludeTarget, h]

omit [CommSemiring S] in
private theorem excludeTarget_cons_no (t : I) (g : Gate I S) (gs : List (Gate I S)) (h : g.1 ≠ t) :
    excludeTarget t (g :: gs) = g :: excludeTarget t gs := by simp [excludeTarget, h]

private theorem run_cons (g : Gate I S) (rest : List (Gate I S)) (s : State I S) :
    run (g :: rest) s = run rest (applyAt g.1 g.2 s) := rfl

private theorem select_commutes (t : I) (g : Gate I S) (h : g.1 ≠ t)
    (gates : List (Gate I S)) (s : State I S) :
    run (select t gates) (applyAt g.1 g.2 s) =
      applyAt g.1 g.2 (run (select t gates) s) := by
  induction gates generalizing s with
  | nil => rfl
  | cons head tail ih =>
    by_cases ht : head.1 = t
    · have hh : g.1 ≠ head.1 := fun en => h (en.trans ht)
      rw [select_cons_yes _ _ _ ht, run_cons, run_cons, different_targets hh, ih]
    · simpa only [select_cons_no _ _ _ ht] using ih s

theorem stable_target_partition (t : I) (gates : List (Gate I S)) (s : State I S) :
    run gates s = run (excludeTarget t gates) (run (select t gates) s) := by
  induction gates generalizing s with
  | nil => rfl
  | cons head tail ih =>
    rw [run_cons, ih]
    by_cases h : head.1 = t
    · rw [select_cons_yes _ _ _ h, excludeTarget_cons_yes _ _ _ h, run_cons]
    · rw [select_cons_no _ _ _ h, excludeTarget_cons_no _ _ _ h,
          select_commutes t head h tail s, run_cons]

theorem apply_selected_matrix (t : I) (gs : List (Gate I S)) (s : State I S) :
    applyAt t (sequenceMatrix ((select t gs).map Prod.snd)) s = run (select t gs) s := by
  rw [applyAt_same_target_sequence]
  induction gs generalizing s with
  | nil => rfl
  | cons g gs ih =>
    by_cases h : g.1 = t
    · rw [select_cons_yes _ _ _ h, List.map_cons, List.foldl_cons, run_cons, h, ih]
    · simpa only [select_cons_no _ _ _ h] using ih s

def runGrouped (order : List I) (gates : List (Gate I S)) (s : State I S) : State I S :=
  order.foldl (fun state t =>
    applyAt t (sequenceMatrix ((select t gates).map Prod.snd)) state) s

omit [CommSemiring S] in
private theorem select_excludeTarget (t other : I) (h : t ≠ other) (gs : List (Gate I S)) :
    select t (excludeTarget other gs) = select t gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    by_cases ho : g.1 = other
    · have ht : g.1 ≠ t := fun ht => h (ht.symm.trans ho)
      rw [excludeTarget_cons_yes _ _ _ ho, select_cons_no _ _ _ ht, ih]
    · rw [excludeTarget_cons_no _ _ _ ho]
      by_cases ht : g.1 = t
      · rw [select_cons_yes _ _ _ ht, select_cons_yes _ _ _ ht, ih]
      · rw [select_cons_no _ _ _ ht, select_cons_no _ _ _ ht, ih]

private theorem grouped_excludeTarget (order : List I) (t : I) (ht : t ∉ order)
    (gates : List (Gate I S)) (s : State I S) :
    runGrouped order (excludeTarget t gates) s = runGrouped order gates s := by
  induction order generalizing s with
  | nil => rfl
  | cons head tail ih =>
    have hh : t ≠ head ∧ t ∉ tail := by simpa using ht
    have ne : head ≠ t := Ne.symm hh.1
    simp only [runGrouped, List.foldl_cons, select_excludeTarget head t ne]
    exact ih hh.2 _

theorem grouped_execution_eq_source
    (order : List I) (gates : List (Gate I S)) (s : State I S) (unique : order.Nodup)
    (allTargets : ∀ g ∈ gates, g.1 ∈ order) :
    runGrouped order gates s = run gates s := by
  induction order generalizing gates s with
  | nil =>
    cases gates with
    | nil => rfl
    | cons g rest => exact (List.not_mem_nil (allTargets g List.mem_cons_self)).elim
  | cons t order ih =>
    have u := List.nodup_cons.mp unique
    have h : ∀ g ∈ excludeTarget t gates, g.1 ∈ order := by
      intro g hg
      have hh := List.mem_filter.mp hg
      have n : g.1 ≠ t := by simpa using hh.2
      exact (List.mem_cons.mp (allTargets g hh.1)).resolve_left n
    change runGrouped order gates (applyAt t (sequenceMatrix ((select t gates).map Prod.snd)) s) = _
    rw [apply_selected_matrix, ← grouped_excludeTarget order t u.1, ih _ _ u.2 h, ← stable_target_partition]

end Fusion

/-- info: 'Fusion.grouped_execution_eq_source' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Fusion.grouped_execution_eq_source
