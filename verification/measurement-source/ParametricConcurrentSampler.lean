import ConcurrentSampler
import ParametricSamplerSource
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace ParametricConcurrentSampler

open ConcurrentSampler

-- T records the binder's own effects, S the retained direct sampler cursor.
-- H stores the original unvalidated shot field, not a normalized Nat.
abbrev Bind (T P B E : Type) := T → P → T × Except E B

def bindPair {T H P B E : Type} (bind : Bind T P B E) :
    Base T (H × P) E (B × H) := fun t (shot, param) =>
  let (after, value) := bind t param
  (after, value.map fun bound => (bound, shot))

inductive DirectCall (A : Type) where
  | bound (rows : List A)
  | stream

structure Result (T S H P B E C : Type) where
  binder : T
  visits : List (Event (H × P))
  direct : Option (DirectCall (B × H))
  cursor : S
  output : Except E (List C)

-- The projected generator alternative interleaves actual bind and direct
-- calls per row because the downstream direct factory pulls its input lazily.
private def interleaved {T S H P B E C : Type} (bind : Bind T P B E)
    (base : Base S (B × H) E C) : Base (T × S) (H × P) E C := fun (binder, cursor) pair =>
  match bindPair bind binder pair with
  | (after, .error e) => ((after, cursor), .error e)
  | (after, .ok row) =>
    let (advanced, value) := base cursor row
    ((after, advanced), value)

def observe {T S H P B E C : Type} (factory : Bool) (bind : Bind T P B E)
    (circuit state : Base S (B × H) E C) (t : T) (s : S) (input : List (Pull (H × P) E)) :
    Result T S H P B E C :=
  if quriParametricPrebind factory then
    let bound := run (bindPair bind) t input
    match bound.output with
    | .error err => ⟨bound.cursor, bound.events, none, s, .error err⟩
    | .ok rows =>
      let out := ConcurrentSampler.observe factory circuit state s (rows.map Pull.item)
      ⟨bound.cursor, bound.events, some (.bound rows), out.cursor, out.output⟩
  else
    let out := run (interleaved bind (selected factory circuit state)) (t,s) input
    ⟨out.cursor.1, out.events, some .stream, out.cursor.2, out.output⟩

-- The accepted-prefix relation uses bindPair only to record an actual
-- successful bind and its exact original shot/returned identity.
theorem bound_prefix {T H P B E : Type} (bind : Bind T P B E)
    (t t' : T) (past : List (H × P)) (rows : List (B × H))
    (ordered : Seen (bindPair bind) t past t' rows) :
    rows.map Prod.snd = past.map Prod.fst := by
  induction ordered with
  | nil => rfl
  | cons start after _ pair row _ _ one _ ih =>
    cases pair with
    | mk shot param =>
      cases h : bind start param with
      | mk next ans =>
        cases ans <;> simp [bindPair, Except.map, h] at one
        obtain ⟨_, rfl⟩ := one
        simp [ih]

theorem complete_then_call {T S H P B E C : Type} (factory : Bool) (bind : Bind T P B E)
    (circuit state : Base S (B × H) E C) (t t' : T) (s : S)
    (past : List (H × P)) (rows : List (B × H))
    (ordered : Seen (bindPair bind) t past t' rows) :
    let x := observe factory bind circuit state t s (past.map Pull.item)
    let below := run (if factory then state else circuit) s (rows.map Pull.item)
    x = ⟨t', pulls past ++ [.pull], some (.bound rows), below.cursor, below.output⟩ ∧
      rows.map Prod.snd = past.map Prod.fst := by
  have bound : run (bindPair bind) t (past.map Pull.item) =
      ⟨t', pulls past ++ [.pull], .ok rows⟩ := by
    simpa [run, Except.map] using arbitrary_suffix _ _ _ _ _ ordered []
  have src : quriParametricPrebind factory = true := by cases factory <;> rfl
  have routes := public_routes circuit state s (rows.map Pull.item)
  refine ⟨?_, bound_prefix bind t t' past rows ordered⟩
  cases factory <;> simp only [observe, src, bound, routes.1, routes.2, Bool.false_eq_true,
    ↓reduceIte]

theorem first_bind_error {T S H P B E C : Type} (factory : Bool) (bind : Bind T P B E)
    (circuit state : Base S (B × H) E C) (t t' failed : T) (s : S)
    (past : List (H × P)) (rows : List (B × H)) (pair : H × P) (err : E)
    (ordered : Seen (bindPair bind) t past t' rows)
    (error : bind t' pair.2 = (failed, .error err)) (tail : List (Pull (H × P) E)) :
    observe factory bind circuit state t s (past.map Pull.item ++ .item pair :: tail) =
      ⟨failed, pulls past ++ [.pull, .sample pair], none, s, .error err⟩ := by
  have src : quriParametricPrebind factory = true := by cases factory <;> rfl
  obtain ⟨shot, param⟩ := pair
  have stopped := arbitrary_suffix _ _ _ _ _ ordered (.item (shot,param) :: tail)
  simp [observe, src, stopped, bindPair, run, error, Except.map]

theorem first_input_error {T S H P B E C : Type} (factory : Bool) (bind : Bind T P B E)
    (circuit state : Base S (B × H) E C) (t t' : T) (s : S)
    (past : List (H × P)) (rows : List (B × H)) (err : E)
    (ordered : Seen (bindPair bind) t past t' rows) (tail : List (Pull (H × P) E)) :
    observe factory bind circuit state t s (past.map Pull.item ++ .iterErr err :: tail) =
      ⟨t', pulls past ++ [.pull], none, s, .error err⟩ ∧
    observe factory bind circuit state t s (past.map Pull.item ++ .unpackErr err :: tail) =
      ⟨t', pulls past ++ [.pull], none, s, .error err⟩ := by
  have src : quriParametricPrebind factory = true := by cases factory <;> rfl
  have endedIter := arbitrary_suffix _ _ _ _ _ ordered (.iterErr err :: tail)
  have endedUnpack := arbitrary_suffix _ _ _ _ _ ordered (.unpackErr err :: tail)
  exact ⟨by simp [observe, src, endedIter, run, Except.map],
    by simp [observe, src, endedUnpack, run, Except.map]⟩

theorem reached_direct_error {T S H P B E C : Type} (factory : Bool) (bind : Bind T P B E)
    (circuit state : Base S (B × H) E C)
    (t t' : T) (s reached failed : S) (past : List (H × P))
    (earlier later : List (B × H)) (row : B × H) (values : List C) (err : E)
    (allBound : Seen (bindPair bind) t past t' (earlier ++ row :: later))
    (sampled : Seen (if factory then state else circuit) s earlier reached values)
    (refused : (if factory then state else circuit) reached row = (failed, .error err)) :
    observe factory bind circuit state t s (past.map Pull.item) =
      ⟨t', pulls past ++ [.pull], some (.bound (earlier ++ row :: later)), failed, .error err⟩ := by
  have stopped := first_public_error factory circuit state s reached failed earlier values row err
    sampled refused (later.map Pull.item)
  have seenDirect : run (if factory then state else circuit) s (List.map Pull.item (earlier ++ row :: later)) =
      ⟨failed, pulls earlier ++ [.pull, .sample row], .error err⟩ := by
    cases factory <;>
      simpa [ConcurrentSampler.observe, selected, concurrentBaseIsState, List.map_append] using stopped
  rw [(complete_then_call factory bind circuit state t t' s past _ allBound).1, seenDirect]

-- Bind uses the returned bound value and the unchanged original shot, not
-- a replacement or an already-validated shot. Rejects on either phase do
-- not give an output prefix, and the complete call inherits even failures
-- and the actual reached cursor of the separate direct contract.
example {T S H P B E C : Type} (factory : Bool) (bind : Bind T P B E)
    (circuit state : Base S (B × H) E C)
    (t t' failed : T) (s : S) (past : List (H × P)) (rows : List (B × H))
    (pair : H × P) (bound : B) (err : E) (tail : List (Pull (H × P) E))
    (ordered : Seen (bindPair bind) t past t' rows)
    (next : bind t pair.2 = (t', .ok bound))
    (bad : bind t' pair.2 = (failed, .error err)) :
    bindPair bind t pair = (t', .ok (bound, pair.1)) ∧
    (let x := observe factory bind circuit state t s (past.map Pull.item)
     let below := run (if factory then state else circuit) s (rows.map Pull.item)
     x = ⟨t', pulls past ++ [.pull], some (.bound rows), below.cursor, below.output⟩) ∧
    observe factory bind circuit state t s (past.map Pull.item ++ .item pair :: tail) =
      ⟨failed, pulls past ++ [.pull, .sample pair], none, s, .error err⟩ ∧
    observe factory bind circuit state t s (past.map Pull.item ++ .iterErr err :: tail) =
      ⟨t', pulls past ++ [.pull], none, s, .error err⟩ ∧
    observe factory bind circuit state t s (past.map Pull.item ++ .unpackErr err :: tail) =
      ⟨t', pulls past ++ [.pull], none, s, .error err⟩ := by
  exact ⟨by cases pair; simp [bindPair, next, Except.map],
    (complete_then_call factory bind circuit state t t' s past rows ordered).1,
    first_bind_error factory bind circuit state t t' failed s past rows pair err ordered bad tail,
    first_input_error factory bind circuit state t t' s past rows err ordered tail⟩

example {T S H P B E C : Type} (factory : Bool) (bind : Bind T P B E)
    (circuit state : Base S (B × H) E C)
    (t t' : T) (s reached failed : S) (past : List (H × P))
    (earlier later : List (B × H)) (row : B × H) (values : List C) (err : E)
    (allBound : Seen (bindPair bind) t past t' (earlier ++ row :: later))
    (sampled : Seen (if factory then state else circuit) s earlier reached values)
    (refused : (if factory then state else circuit) reached row = (failed, .error err)) :
    let out := observe factory bind circuit state t s (past.map Pull.item)
    out.direct = some (.bound (earlier ++ row :: later)) ∧
      out.cursor = failed ∧ out.output = .error err := by
  dsimp
  rw [reached_direct_error factory bind circuit state t t' s reached failed past earlier later row
    values err allBound sampled refused]
  exact ⟨rfl, rfl, rfl⟩

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``bound_prefix, ``complete_then_call, ``first_bind_error, ``first_input_error,
      ``reached_direct_error] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun n => !allowed.contains n)
    unless extra.isEmpty do Lean.throwError m!"unexpected QURI parametric endpoint axiom {endpoint}: {extra}"
  Lean.logInfo "QURI parametric composition: before-call errors and same batch handoff checked"

end ParametricConcurrentSampler
