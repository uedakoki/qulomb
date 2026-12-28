import TerminalRoutes
import TerminalPayloadSource
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace ConcurrentSampler

-- A finite observed iterable prior, including exceptions distinct from exhaustion.
-- Each item is the original unpacked pair; even intentionally invalid shots are
-- passed unchanged to the selected standard callable.
inductive Pull (A E : Type) where
  | item (request : A)
  | iterErr (error : E)
  | unpackErr (error : E)

inductive Event (A : Type) where
  | pull
  | sample (request : A)

structure Result (S A E C : Type) where
  cursor : S
  events : List (Event A)
  output : Except E (List C)

abbrev Base (S A E C : Type) := S → A → S × Except E C

-- The return of a failed callback may carry cursor changes. A batch has no
-- transaction that reinitializes or rolls back its retained standard sampler.
def run {S A E C : Type} (base : Base S A E C) : S → List (Pull A E) → Result S A E C
  | s, [] => ⟨s, [.pull], .ok []⟩
  | s, .iterErr e :: _ => ⟨s, [.pull], .error e⟩
  | s, .unpackErr e :: _ => ⟨s, [.pull], .error e⟩
  | s, .item req :: rest =>
    match base s req with
    | (after, .error e) => ⟨after, [.pull, .sample req], .error e⟩
    | (after, .ok value) =>
      let later := run base after rest
      ⟨later.cursor, .pull :: .sample req :: later.events, later.output.map (value :: ·)⟩

-- The independent law for accepted requests remembers exactly which response
-- and next sampler state came from each request in the prior.
inductive Seen {S A E C : Type} (base : Base S A E C) :
    S → List A → S → List C → Prop where
  | nil (s) : Seen base s [] s []
  | cons (s next endAt : S) (req : A) (value : C) (reqs : List A) (values : List C) :
      base s req = (next, .ok value) → Seen base next reqs endAt values →
      Seen base s (req :: reqs) endAt (value :: values)

def pulls {A : Type} (requests : List A) : List (Event A) :=
  requests.flatMap fun req => [.pull, .sample req]

theorem arbitrary_suffix {S A E C : Type} (base : Base S A E C)
    (start next : S) (prior : List A) (values : List C)
    (order : Seen base start prior next values) (tail : List (Pull A E)) :
    run base start (prior.map Pull.item ++ tail) =
      let result := run base next tail
      ⟨result.cursor, pulls prior ++ result.events, result.output.map (values ++ ·)⟩ := by
  induction order with
  | nil s =>
    change run base s tail = ⟨(run base s tail).cursor, (run base s tail).events,
      (run base s tail).output.map id⟩
    generalize run base s tail = result
    cases result with
    | mk cursor events output => cases output <;> rfl
  | cons start after finish req value reqs values h _ ih =>
    simp only [List.map_cons, List.cons_append, run, h, ih, pulls, List.flatMap_cons,
      List.nil_append]
    cases (run base finish tail).output <;> rfl

def selected {S A E C : Type} (factory : Bool) (circuit state : Base S A E C) : Base S A E C :=
  if concurrentBaseIsState factory then state else circuit

def observe {S A E C : Type} (factory : Bool) (circuit state : Base S A E C)
    (cursor : S) (batch : List (Pull A E)) : Result S A E C :=
  run (selected factory circuit state) cursor batch

theorem public_routes {S A E C : Type} (circuit state : Base S A E C)
    (cursor : S) (batch : List (Pull A E)) :
    observe false circuit state cursor batch = run circuit cursor batch ∧
    observe true circuit state cursor batch = run state cursor batch := ⟨rfl, rfl⟩

theorem public_commit {S A E C : Type} (factory : Bool) (circuit state : Base S A E C)
    (start next : S) (prior : List A) (values : List C)
    (ordered : Seen (if factory then state else circuit) start prior next values) :
    observe factory circuit state start (prior.map Pull.item) =
      ⟨next, pulls prior ++ [.pull], .ok values⟩ := by
  cases factory <;>
    simpa [observe, selected, concurrentBaseIsState, run, Except.map] using
      arbitrary_suffix _ start next prior values ordered []

theorem first_public_error {S A E C : Type} (factory : Bool) (circuit state : Base S A E C)
    (start reached failed : S) (prior : List A) (values : List C) (req : A) (err : E)
    (ordered : Seen (if factory then state else circuit) start prior reached values)
    (failedStep : (if factory then state else circuit) reached req = (failed, .error err))
    (tail : List (Pull A E)) :
    observe factory circuit state start (prior.map Pull.item ++ .item req :: tail) =
      ⟨failed, pulls prior ++ [.pull, .sample req], .error err⟩ := by
  cases factory <;> simp at failedStep
  all_goals
    exact (arbitrary_suffix _ start reached prior values ordered _).trans (by
      simp [run, failedStep, Except.map])

theorem first_iteration_error {S A E C : Type} (factory : Bool) (circuit state : Base S A E C)
    (start reached : S) (prior : List A) (values : List C) (err : E)
    (ordered : Seen (if factory then state else circuit) start prior reached values)
    (tail : List (Pull A E)) :
    observe factory circuit state start (prior.map Pull.item ++ .iterErr err :: tail) =
      ⟨reached, pulls prior ++ [.pull], .error err⟩ ∧
    observe factory circuit state start (prior.map Pull.item ++ .unpackErr err :: tail) =
      ⟨reached, pulls prior ++ [.pull], .error err⟩ := by
  cases factory <;> constructor <;>
    exact (arbitrary_suffix _ start reached prior values ordered _).trans (by simp [run, Except.map])

-- Calls on the captured factory resume with the cursor produced by the first
-- call, even after a previous error was caught by its caller. Iterator events
-- stay batch-local; exhaustion of two iterables is not exhaustion of one.
def twoCalls {S A E C : Type} (factory : Bool) (circuit state : Base S A E C)
    (cursor : S) (first second : List (Pull A E)) : Result S A E C × Result S A E C :=
  let one := observe factory circuit state cursor first
  (one, observe factory circuit state one.cursor second)

theorem public_resume {S A E C : Type} (factory : Bool) (circuit state : Base S A E C)
    (start reached : S) (first second : List (Pull A E)) (answer : Except E (List C))
    (events : List (Event A))
    (previous : observe factory circuit state start first = ⟨reached, events, answer⟩) :
    (twoCalls factory circuit state start first second).2 =
      run (if factory then state else circuit) reached second := by
  unfold twoCalls
  rw [previous]
  cases factory <;> rfl

theorem zero_shots {S A E C : Type} (base : Base S A E C) (cursor : S)
    (req : A) (empty : C) (tail : List (Pull A E))
    (zeroLeaf : base cursor req = (cursor, .ok empty))
    (device : String) (f64 : Bool) (reply : TerminalRoutes.Reply) :
    (run base cursor (.item req :: tail)).cursor = (run base cursor tail).cursor ∧
    (run base cursor (.item req :: tail)).output = (run base cursor tail).output.map (empty :: ·) ∧
    concurrentNormalizedShots 0 = 0 ∧
    TerminalRoutes.sourceStandard device f64 (concurrentNormalizedShots 0) reply = [] := by
  simp only [run, zeroLeaf, true_and]
  exact ⟨rfl, (TerminalRoutes.empty_draws_no_work device f64 reply).1⟩

-- This boundary is the admitted ordinary integral zero, not the model for
-- type/range rejection or arbitrary Python integer conversion.
example {S A E C : Type} (base : Base S A E C) (cursor : S)
    (req : A) (empty : C) (tail : List (Pull A E))
    (zeroLeaf : base cursor req = (cursor, .ok empty)) (device : String)
    (f64 : Bool) (reply : TerminalRoutes.Reply) :
    concurrentNormalizedShots 0 = 0 ∧
    TerminalRoutes.sourceStandard device f64 (concurrentNormalizedShots 0) reply = [] ∧
    (run base cursor (.item req :: tail)).cursor = (run base cursor tail).cursor ∧
    (run base cursor (.item req :: tail)).output = (run base cursor tail).output.map (empty :: ·) := by
  have h := zero_shots base cursor req empty tail zeroLeaf device f64 reply
  exact ⟨h.2.2.1, h.2.2.2, h.1, h.2.1⟩

-- The ordinary check consumes the exact ordering and failure result, not the
-- names of the preceding lemmas or an axiom list alone.
example {S A E C : Type} (entry : Bool) (circuit state : Base S A E C)
    (initial ready failed : S) (past : List A) (counts : List C) (bad : A) (err : E)
    (order : Seen (if entry then state else circuit) initial past ready counts)
    (refusal : (if entry then state else circuit) ready bad = (failed, .error err))
    (suffix following : List (Pull A E)) :
    let first := past.map Pull.item ++ .item bad :: suffix
    let got := observe entry circuit state initial first
    got.cursor = failed ∧
    got.events = pulls past ++ [.pull, .sample bad] ∧
    got.output = .error err ∧
    (twoCalls entry circuit state initial first following).2 =
      run (if entry then state else circuit) failed following := by
  dsimp
  have ended := first_public_error entry circuit state initial ready failed past counts bad err
    order refusal suffix
  have reuse := public_resume entry circuit state initial failed (past.map Pull.item ++ .item bad :: suffix)
    following (.error err) (pulls past ++ [.pull, .sample bad]) ended
  rw [ended]
  exact ⟨rfl, rfl, rfl, reuse⟩

example {S A E C : Type} (entry : Bool) (circuit state : Base S A E C)
    (initial reached : S) (past : List A) (counts : List C) (err : E)
    (order : Seen (if entry then state else circuit) initial past reached counts)
    (suffix following : List (Pull A E)) :
    let input := past.map Pull.item
    let resumed := run (if entry then state else circuit) reached following
    let afterIteration := input ++ .iterErr err :: suffix
    let afterUnpack := input ++ .unpackErr err :: suffix
    observe entry circuit state initial input = ⟨reached, pulls past ++ [.pull], .ok counts⟩ ∧
    (twoCalls entry circuit state initial input following).2 = resumed ∧
    observe entry circuit state initial afterIteration = ⟨reached, pulls past ++ [.pull], .error err⟩ ∧
    (twoCalls entry circuit state initial afterIteration following).2 = resumed ∧
    observe entry circuit state initial afterUnpack = ⟨reached, pulls past ++ [.pull], .error err⟩ ∧
    (twoCalls entry circuit state initial afterUnpack following).2 = resumed := by
  have ready := public_commit entry circuit state initial reached past counts order
  have ⟨iteration, unpack⟩ := first_iteration_error entry circuit state initial reached past counts
    err order suffix
  exact ⟨ready,
    public_resume entry circuit state initial reached _ following (.ok counts) _ ready,
    iteration, public_resume entry circuit state initial reached _ following (.error err) _ iteration,
    unpack, public_resume entry circuit state initial reached _ following (.error err) _ unpack⟩

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for name in [`ConcurrentSampler.public_routes, `ConcurrentSampler.public_commit,
      `ConcurrentSampler.first_public_error, `ConcurrentSampler.first_iteration_error,
      `ConcurrentSampler.public_resume, `ConcurrentSampler.zero_shots] do
    let extra := (← Lean.collectAxioms name).filter (fun n => !allowed.contains n)
    unless extra.isEmpty do Lean.throwError m!"unexpected concurrent sampler axiom {name}: {extra}"
  Lean.logInfo "Concurrent sampler: ordered return, first error and retained cursor checked"
end ConcurrentSampler
