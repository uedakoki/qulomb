import ActualSamplingEstimator
import EstimatorHelperSource
import ConcurrentSampler
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace SamplingEstimator
open ConcurrentSampler

inductive Estimate (W G D : Type) where
  | constant (value : W)
  | captured (groups : List G) (counts : List D)

inductive Event (C : Type) where
  | width | group | allocate (total : Nat) | prepare | sample (rows : List (C × Nat))

structure Row (S C W G D E : Type) where
  cursor : S
  calls : List (Event C)
  output : Except E (Estimate W G D)

-- The default prep looks up the allocation in group order. A zero allocation
-- omits the request; it does not remove a group from the later lazy estimate.
def prepare (shots : G → Except E Nat) (build : G → Except E C) :
    List G → Except E (List (C × Nat))
  | [] => .ok []
  | g :: rest => do
    let n ← shots g
    if n = 0 then prepare shots build rest
    else
      let c ← build g
      return (c,n) :: (← prepare shots build rest)

theorem positive_groups (groups : List G) (shots : G → Nat) (build : G → Except E C)
    (circuit : G → C) (positive : ∀ g ∈ groups, shots g ≠ 0)
    (prepared : ∀ g ∈ groups, build g = .ok (circuit g)) :
    prepare (fun g => .ok (shots g)) build groups =
      .ok (groups.map fun g => (circuit g, shots g)) := by
  induction groups with
  | nil => rfl
  | cons g gs ih =>
    have h := positive g (by simp)
    have b := prepared g (by simp)
    have tail := ih (fun t ht => positive t (List.mem_cons_of_mem _ ht))
      (fun t ht => prepared t (List.mem_cons_of_mem _ ht))
    simp [prepare, h, b, Bind.bind, Except.bind, Pure.pure, Except.pure, tail]

-- Width checks, grouping, allocation and construction retain their original
-- eager errors as callback replies. Only the sampler's cursor is tracked.
-- The allocated map has already keyed each setting by its Pauli group.
def nonconstant (group : Except E (List G)) (identityOnly : G → Bool)
    (allocator : List G → Nat → Except E (G → Except E Nat)) (build : G → Except E C)
    (sampler : Base S (C × Nat) E D) (s : S) (total : Nat) : Row S C W G D E :=
  match group with
  | .error e => ⟨s, [.width, .group], .error e⟩
  | .ok measurements =>
    let groups := measurements.filter (fun g => !identityOnly g)
    let budget := sourceEstimateBudget total
    let initial := [.width, .group, .allocate budget]
    match allocator groups budget with
    | .error e => ⟨s, initial, .error e⟩
    | .ok shots =>
      match prepare shots build groups with
      | .error e => ⟨s, initial ++ [.prepare], .error e⟩
      | .ok requests =>
        let out := observe false sampler sampler s (requests.map Pull.item)
        ⟨out.cursor, initial ++ [.prepare, .sample requests],
          out.output.map (.captured groups)⟩

def leaf [DecidableEq P] (width : Except E Unit) (terms : List (P × W)) (identity : P) (zero : W)
    (group : Except E (List G)) (identityOnly : G → Bool)
    (allocator : List G → Nat → Except E (G → Except E Nat)) (build : G → Except E C)
    (sampler : Base S (C × Nat) E D) (s : S) (total : Nat) : Row S C W G D E :=
  match width with
  | .error e => ⟨s, [.width], .error e⟩
  | .ok () =>
    match terms with
    | [] => ⟨s, [.width], .ok (.constant zero)⟩
    | [(p,c)] =>
      if p = identity then ⟨s, [.width], .ok (.constant c)⟩
      else nonconstant group identityOnly allocator build sampler s total
    | _ :: _ :: _ => nonconstant group identityOnly allocator build sampler s total

theorem width_and_constants [DecidableEq P] (terms : List (P × W)) (identity : P) (zero c : W)
    (group : Except E (List G)) (identityOnly : G → Bool)
    (allocator : List G → Nat → Except E (G → Except E Nat)) (build : G → Except E C)
    (sampler : Base S (C × Nat) E D) (s : S) (total : Nat) (e : E) :
    leaf (.error e) terms identity zero group identityOnly allocator build sampler s total =
        ⟨s, [.width], .error e⟩ ∧
    leaf (.ok ()) [] identity zero group identityOnly allocator build sampler s total =
        ⟨s, [.width], .ok (.constant zero)⟩ ∧
    leaf (.ok ()) [(identity,c)] identity zero group identityOnly allocator build sampler s total =
        ⟨s, [.width], .ok (.constant c)⟩ := ⟨rfl, rfl, by simp [leaf]⟩

theorem same_configured_budget (total : Nat) : sourceEstimateBudget total = total := rfl

theorem reached_row_uses_original_batch (measurements : List G) (identityOnly : G → Bool)
    (allocator : List G → Nat → Except E (G → Except E Nat)) (build : G → Except E C)
    (sampler : Base S (C × Nat) E D) (s : S) (total : Nat) (shots : G → Except E Nat)
    (requests : List (C × Nat))
    (allocated : allocator (measurements.filter (fun g => !identityOnly g)) total = .ok shots)
    (prepared : prepare shots build (measurements.filter (fun g => !identityOnly g)) = .ok requests) :
    let groups := measurements.filter (fun g => !identityOnly g)
    let out := observe false sampler sampler s (requests.map Pull.item)
    nonconstant (.ok measurements) identityOnly allocator build sampler s total =
      (⟨out.cursor, [.width, .group, .allocate total, .prepare, .sample requests],
        out.output.map (.captured groups)⟩ : Row S C W G D E) := by
  simp [nonconstant, same_configured_budget, allocated, prepared]

theorem rejected_allocator (measurements : List G) (identityOnly : G → Bool)
    (allocator : List G → Nat → Except E (G → Except E Nat)) (build : G → Except E C)
    (sampler : Base S (C × Nat) E D) (s : S) (total : Nat) (e : E)
    (bad : allocator (measurements.filter (fun g => !identityOnly g)) total = .error e) :
    nonconstant (.ok measurements) identityOnly allocator build sampler s total =
      (⟨s, [.width, .group, .allocate total], .error e⟩ : Row S C W G D E) := by
  simp [nonconstant, same_configured_budget, bad]

-- Reuse the generic broadcast and eager ordered traversal of the actual
-- general factory rather than accidentally verifying the separate direct
-- concurrent_sampling_estimate entry. The budget is captured once.
def batch (operators : List A) (states : List B)
    (row : Base S (A × B) E R) (cursor : S) :
    Except EstimatorHelpers.Rejection (Result S (A × B) E R) :=
  (EstimatorHelpers.sourcePairs operators states).map fun jobs => run row cursor (jobs.map Pull.item)

structure Callbacks (P W Q G C S D E : Type) where
  identity : P
  zero : W
  width : List (P × W) → Q → Except E Unit
  group : List (P × W) → Except E (List G)
  identityOnly : G → Bool
  allocate : List (P × W) → List G → Nat → Except E (G → Except E Nat)
  build : Q → G → Except E C
  sample : Base S (C × Nat) E D

def capturedRow [DecidableEq P] (p : Callbacks P W Q G C S D E)
    (total : Nat) (s : S) (job : List (P × W) × Q) : Row S C W G D E :=
  leaf (p.width job.1 job.2) job.1 p.identity p.zero (p.group job.1) p.identityOnly
    (p.allocate job.1) (p.build job.2) p.sample s total

def rowCall [DecidableEq P] (p : Callbacks P W Q G C S D E) (total : Nat) :
    Base S (List (P × W) × Q) E (Estimate W G D) := fun s job =>
  let out := capturedRow p total s job
  (out.cursor, out.output)

def general [DecidableEq P] (p : Callbacks P W Q G C S D E) (total : Nat)
    (operators : List (List (P × W))) (states : List Q) (cursor : S) :=
  batch operators states (rowCall p total) cursor

theorem actual_job_uses_unchanged_budget [DecidableEq P] (p : Callbacks P W Q G C S D E)
    (total : Nat) (terms : List (P × W)) (state : Q) (s : S) (measurements : List G)
    (shots : G → Except E Nat) (requests : List (C × Nat))
    (nonempty : terms ≠ []) (other : ∀ c, terms ≠ [(p.identity,c)])
    (width : p.width terms state = .ok ()) (groups : p.group terms = .ok measurements)
    (allocated : p.allocate terms (measurements.filter (fun g => !p.identityOnly g)) total =
      .ok shots)
    (prepared : prepare shots (p.build state) (measurements.filter (fun g => !p.identityOnly g)) =
      .ok requests) :
    let out := observe false p.sample p.sample s (requests.map Pull.item)
    capturedRow p total s (terms, state) =
      ⟨out.cursor, [.width, .group, .allocate total, .prepare, .sample requests],
        out.output.map (.captured (measurements.filter (fun g => !p.identityOnly g)))⟩ := by
  have reached := reached_row_uses_original_batch (W := W) measurements p.identityOnly
    (p.allocate terms) (p.build state) p.sample s total shots requests allocated prepared
  unfold capturedRow
  dsimp only
  rw [width, groups]
  cases terms with
  | nil => exact (nonempty rfl).elim
  | cons first tail =>
    cases tail with
    | nil =>
      obtain ⟨label, coeff⟩ := first
      have distinct : label ≠ p.identity := by
        intro h
        exact other coeff (by simp [h])
      simpa [leaf, distinct] using reached
    | cons second rest => exact reached

theorem positive_job_sends_same_requests [DecidableEq P]
    (p : Callbacks P W Q G C S D E) (total : Nat) (terms : List (P × W)) (state : Q) (s : S)
    (measurements : List G) (shots : G → Nat) (circuit : G → C)
    (nonempty : terms ≠ []) (other : ∀ c, terms ≠ [(p.identity,c)])
    (width : p.width terms state = .ok ()) (grouped : p.group terms = .ok measurements)
    (allocated : p.allocate terms (measurements.filter (fun g => !p.identityOnly g)) total =
      .ok fun g => .ok (shots g))
    (positive : ∀ g ∈ measurements.filter (fun g => !p.identityOnly g), shots g ≠ 0)
    (built : ∀ g ∈ measurements.filter (fun x => !p.identityOnly x),
      p.build state g = .ok (circuit g)) :
    let groups := measurements.filter (fun g => !p.identityOnly g)
    let requests := groups.map fun g => (circuit g, shots g)
    let out := observe false p.sample p.sample s (requests.map Pull.item)
    capturedRow p total s (terms, state) =
      ⟨out.cursor, [.width, .group, .allocate total, .prepare, .sample requests],
        out.output.map (.captured groups)⟩ :=
  actual_job_uses_unchanged_budget p total terms state s measurements _ _ nonempty other
    width grouped allocated (positive_groups _ shots (p.build state) circuit positive built)

theorem general_width_or_same_jobs [DecidableEq P] (p : Callbacks P W Q G C S D E)
    (total : Nat) (operators : List (List (P × W))) (states : List Q) (cursor : S)
    (valid : EstimatorHelpers.compatible operators.length states.length) :
    ∃ jobs : List (List (P × W) × Q), jobs.length = max operators.length states.length ∧
      (∀ i, jobs[i]? = EstimatorHelpers.expectedAt operators states i) ∧
      general p total operators states cursor =
        .ok (run (rowCall p total) cursor (jobs.map Pull.item)) := by
  obtain ⟨jobs, paired, count, each⟩ := EstimatorHelpers.paired_positions operators states valid
  exact ⟨jobs, count, each, by simp [general, batch, paired, Except.map]⟩

theorem reached_batch_error (operators : List A) (states : List B)
    (row : Base S (A × B) E R) (cursor reached failed : S)
    (before after : List (A × B)) (bad : A × B) (prior : List R) (e : E)
    (ordered : EstimatorHelpers.sourcePairs operators states = .ok (before ++ bad :: after))
    (visited : Seen row cursor before reached prior)
    (rejected : row reached bad = (failed, .error e)) :
    batch operators states row cursor =
      .ok ⟨failed, pulls before ++ [.pull, .sample bad], .error e⟩ := by
  simp only [batch, ordered, Except.map, List.map_append, List.map_cons, Except.ok.injEq]
  rw [arbitrary_suffix _ _ _ _ _ visited]
  simp [run, rejected, Except.map]

theorem general_first_reached_error [DecidableEq P] (p : Callbacks P W Q G C S D E)
    (total : Nat) (operators : List (List (P × W))) (states : List Q)
    (start reached failed : S) (before after : List (List (P × W) × Q))
    (bad : List (P × W) × Q) (prior : List (Estimate W G D)) (e : E)
    (paired : EstimatorHelpers.sourcePairs operators states = .ok (before ++ bad :: after))
    (visited : Seen (rowCall p total) start before reached prior)
    (rejected : rowCall p total reached bad = (failed, .error e)) :
    general p total operators states start = .ok ⟨failed, pulls before ++ [.pull, .sample bad],
      .error e⟩ :=
  reached_batch_error operators states (rowCall p total) start reached failed before after bad prior
    e paired visited rejected

-- Check the required result type, not just the presence of a theorem name.
example (total : Nat) : sourceEstimateBudget total = total := same_configured_budget total

-- Pin the original group/request/count association independently of the producer.
example [DecidableEq P] (p : Callbacks P W Q G C S D E)
    (total : Nat) (terms : List (P × W)) (state : Q) (s : S)
    (measurements : List G) (shots : G → Nat) (circuit : G → C)
    (nonempty : terms ≠ []) (other : ∀ c, terms ≠ [(p.identity,c)])
    (width : p.width terms state = .ok ()) (grouped : p.group terms = .ok measurements)
    (allocated : p.allocate terms (measurements.filter (fun g => !p.identityOnly g)) total =
      .ok fun g => .ok (shots g))
    (positive : ∀ g ∈ measurements.filter (fun g => !p.identityOnly g), shots g ≠ 0)
    (built : ∀ g ∈ measurements.filter (fun g => !p.identityOnly g),
      p.build state g = .ok (circuit g)) :
    let groups := measurements.filter (fun g => !p.identityOnly g)
    let requests := groups.map fun g => (circuit g, shots g)
    let out := observe false p.sample p.sample s (requests.map Pull.item)
    capturedRow p total s (terms, state) =
      ⟨out.cursor, [.width, .group, .allocate total, .prepare, .sample requests],
        out.output.map (.captured groups)⟩ :=
  positive_job_sends_same_requests p total terms state s measurements shots circuit
    nonempty other width grouped allocated positive built

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``positive_groups, ``width_and_constants, ``same_configured_budget,
      ``reached_row_uses_original_batch, ``rejected_allocator, ``reached_batch_error,
      ``actual_job_uses_unchanged_budget, ``positive_job_sends_same_requests, ``general_width_or_same_jobs, ``general_first_reached_error] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun name => !allowed.contains name)
    unless extra.isEmpty do Lean.throwError m!"unexpected QURI sampling estimator axiom {endpoint}: {extra}"
  Lean.logInfo "QURI sampling estimator: original budget, payload and eager error checked"

end SamplingEstimator

namespace SamplingEstimator
namespace LazyResult
open ConcurrentSampler

abbrev ComplexScore := Rat × Rat
abbrev Counts := List (Nat × Nat)
abbrev Histogram (A : Type) := List (A × Nat)

def plus (a b : ComplexScore) : ComplexScore := (a.1 + b.1, a.2 + b.2)
def minus (a b : ComplexScore) : ComplexScore := (a.1 - b.1, a.2 - b.2)
def scale (x : Rat) (a : ComplexScore) : ComplexScore := (x * a.1, x * a.2)

structure Term where
  coefficient : ComplexScore
  sign : Nat → Rat

def total (h : Histogram A) : Nat := (h.map Prod.snd).sum

def moment (h : Histogram A) (f : A → Rat) : Rat :=
  (h.map fun (a, n) => (n : Rat) * f a).sum

def average (h : Histogram A) (f : A → Rat) : Rat := moment h f / (total h : Rat)

def complexAverage (h : Histogram A) (f : A → ComplexScore) : ComplexScore :=
  (average h (fun a => (f a).1), average h (fun a => (f a).2))

-- Independent, shot-local score: non-identity group's original signs/coefficients.
def score (terms : List Term) (key : Nat) : ComplexScore :=
  terms.foldr (fun t z => plus (scale (t.sign key) t.coefficient) z) (0, 0)

def valueSpec (terms : List Term) (h : Counts) : ComplexScore :=
  complexAverage h (score terms)

def squared (z : ComplexScore) : Rat := z.1*z.1 + z.2*z.2

def squaredErrorSpec (terms : List Term) (h : Counts) : Rat :=
  average h (fun a => squared (minus (score terms a) (valueSpec terms h))) / (total h : Rat)

-- The checked QURI value loop estimates one sign mean per term, then uses inner.
def sourceValue (terms : List Term) (h : Counts) : ComplexScore :=
  terms.foldr (fun t z => plus (scale (average h t.sign) t.coefficient) z) (0, 0)

private theorem moment_add (h : Histogram A) (f g : A → Rat) :
    moment h (fun a => f a + g a) = moment h f + moment h g := by
  induction h with
  | nil => simp [moment, Rat.zero_add]
  | cons row rest ih =>
    simp only [moment, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    grind

private theorem moment_mul (h : Histogram A) (f : A → Rat) (c : Rat) :
    moment h (fun a => f a * c) = moment h f * c := by
  induction h with
  | nil => simp [moment]
  | cons row rest ih =>
    simp only [moment, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    grind

theorem source_value (terms : List Term) (h : Counts) :
    sourceValue terms h = valueSpec terms h := by
  induction terms with
  | nil =>
    have zero : moment h (fun _ => 0) = 0 := by
      induction h with
      | nil => rfl
      | cons a as ih => simp [moment, Rat.zero_add] at ih ⊢; exact ih
    simp [sourceValue, valueSpec, complexAverage, score, average, zero, Rat.div_def, Rat.zero_mul]
  | cons t ts ih =>
    change plus (scale (average h t.sign) t.coefficient) (sourceValue ts h) =
      valueSpec (t :: ts) h
    rw [ih]
    ext <;>
      simp only [valueSpec, complexAverage, score, List.foldr_cons, plus, scale, average,
        moment_add, moment_mul] <;> grind

-- QURI bins equal complex scores together before calculating dispersion.
def insertScore (z : ComplexScore) (n : Nat) : Histogram ComplexScore → Histogram ComplexScore
  | [] => [(z, n)]
  | a :: rest =>
    if a.1 = z then (a.1, a.2 + n) :: rest else a :: insertScore z n rest

def sourceScoreHistogram (terms : List Term) (h : Counts) : Histogram ComplexScore :=
  h.foldr (fun (a,n) tail => insertScore (score terms a) n tail) []

private theorem insert_moment (h : Histogram ComplexScore) (f : ComplexScore → Rat)
    (z : ComplexScore) (n : Nat) :
    moment (insertScore z n h) f = (n : Rat) * f z + moment h f := by
  induction h with
  | nil => simp [insertScore, moment]
  | cons row rest ih =>
    by_cases hit : row.1 = z
    · simp [insertScore, moment, hit, Rat.natCast_add]
      grind
    · simp only [insertScore, hit, ite_false, moment, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih]
      grind

private theorem grouped_moment (terms : List Term) (h : Counts) (f : ComplexScore → Rat) :
    moment (sourceScoreHistogram terms h) f = moment h (fun a => f (score terms a)) := by
  induction h with
  | nil => rfl
  | cons row rest ih =>
    change moment (insertScore (score terms row.1) row.2 (sourceScoreHistogram terms rest)) f =
      (row.2 : Rat) * f (score terms row.1) + moment rest (fun a => f (score terms a))
    rw [insert_moment, ih]

private theorem insert_total (h : Histogram ComplexScore) (z : ComplexScore) (n : Nat) :
    total (insertScore z n h) = n + total h := by
  induction h with
  | nil => simp [insertScore, total]
  | cons row rest ih =>
    by_cases hit : row.1 = z <;>
      simp [insertScore, total, hit, show ((insertScore z n rest).map Prod.snd).sum =
        n + (rest.map Prod.snd).sum from ih] <;> omega

private theorem grouped_total (terms : List Term) (h : Counts) :
    total (sourceScoreHistogram terms h) = total h := by
  induction h with
  | nil => rfl
  | cons row rest ih =>
    change total (insertScore (score terms row.1) row.2 (sourceScoreHistogram terms rest)) =
      row.2 + total rest
    rw [insert_total, ih]

-- Read both divisors and the complex magnitude from active source projections.
def sourceSquaredError (terms : List Term) (h : Counts) : Rat :=
  let byScore := sourceScoreHistogram terms h
  let mean := complexAverage byScore id
  average byScore (fun z =>
    let d := minus z mean
    sourceSamplingSquare d.1 d.2) / (sourceSamplingErrorDenominator (total h) : Rat)

theorem source_error (terms : List Term) (h : Counts) :
    sourceSquaredError terms h = squaredErrorSpec terms h := by
  simp [sourceSquaredError, squaredErrorSpec, average, complexAverage, minus, squared,
    sourceSamplingSquare, sourceSamplingErrorDenominator, grouped_moment, grouped_total, valueSpec]

-- All within-shot terms are centered as one complex score. Its bilinear
-- cross term is retained; it is not a sum of independent Pauli variances.
theorem within_group_cross (u v : ComplexScore) :
    squared (plus u v) = squared u + squared v + 2*(u.1*v.1 + u.2*v.2) := by
  simp only [squared, plus]
  grind

-- The existing proof supplies a same-position count result for each positive planned group.
-- The checked properties zip that original group/reconstructor row with counts.
def sourceResults (constant : ComplexScore) (terms : List (List Term)) (counts : List Counts) :
    ComplexScore × Rat :=
  let rows := terms.zip counts
  (rows.foldl (fun v (ts,h) => plus v (sourceValue ts h)) constant,
    (rows.map fun (ts,h) => sourceSquaredError ts h).sum)

def resultSpec (constant : ComplexScore) (paired : List (List Term × Counts)) :
    ComplexScore × Rat :=
  (paired.foldl (fun v (ts,h) => plus v (valueSpec ts h)) constant,
    (paired.map fun (ts,h) => squaredErrorSpec ts h).sum)

theorem published_pair (constant : ComplexScore) (paired : List (List Term × Counts)) :
    sourceResults constant (paired.map Prod.fst) (paired.map Prod.snd) =
      resultSpec constant paired := by
  have joined : (paired.map Prod.fst).zip (paired.map Prod.snd) = paired := by
    induction paired with
    | nil => rfl
    | cons a as ih => simpa using congrArg (a :: ·) ih
  simp only [sourceResults, resultSpec, joined]
  congr 1
  · congr 1
    funext v row
    rw [source_value]
  · congr 2
    funext row
    exact source_error row.1 row.2

-- The fixed upper accessor calls sqrt once, after summing these squared
-- contributions. Executable NumPy rounding and the sqrt implementation are
-- outside this exact arithmetic model.
theorem published_accessors (root : Rat → R) (c : ComplexScore)
    (rows : List (List Term × Counts)) :
    let observed := sourceResults c (rows.map Prod.fst) (rows.map Prod.snd)
    let expected := resultSpec c rows
    (observed.1, root observed.2) = (expected.1, root expected.2) := by
  rw [published_pair]

example (root : Rat → R) (c : ComplexScore) (rows : List (List Term × Counts)) :
    let observed := sourceResults c (rows.map Prod.fst) (rows.map Prod.snd)
    let expected := resultSpec c rows
    (observed.1, root observed.2) = (expected.1, root expected.2) :=
  published_accessors root c rows

def readAccessors (root : Rat → R) (constant : ComplexScore) (terms : G → List Term) :
    Estimate ComplexScore G Counts → ComplexScore × R
  | .constant c => (c, root 0)
  | .captured groups counts =>
    let row := sourceResults constant (groups.map terms) counts
    (row.1, root row.2)

-- Keep the exact returned rows of the successful positive request.  Seen
-- relates every count vector to the original request at the same position.
theorem reached_accessors (root : Rat → R) (constant : ComplexScore) (terms : G → List Term)
    (groups : List G) (shots : G → Nat) (circuit : G → C)
    (allocator : List G → Nat → Except E (G → Except E Nat)) (build : G → Except E C)
    (base : Base S (C × Nat) E Counts) (start finish : S) (budget : Nat) (counts : List Counts)
    (alloc : allocator groups budget = .ok (fun g => .ok (shots g)))
    (positive : ∀ g ∈ groups, shots g ≠ 0)
    (built : ∀ g ∈ groups, build g = .ok (circuit g))
    (visited : Seen base start (groups.map (fun g => (circuit g, shots g))) finish counts) :
    let row : Row S C ComplexScore G Counts E :=
      nonconstant (.ok groups) (fun _ => false) allocator build base start budget
    let expect := resultSpec constant ((groups.map terms).zip counts)
    row.output.map (readAccessors root constant terms) = .ok (expect.1, root expect.2) := by
  have prepared := positive_groups groups shots build circuit positive built
  have kept : groups.filter (fun _ => true) = groups := List.filter_eq_self.mpr (fun _ _ => rfl)
  have route := reached_row_uses_original_batch (W := ComplexScore) groups (fun _ => false) allocator build base start
    budget (fun g => .ok (shots g)) (groups.map fun g => (circuit g, shots g))
    (by simpa [kept] using alloc) (by simpa [kept] using prepared)
  have received := public_commit false base base start finish _ counts (by simpa using visited)
  have size : groups.length = counts.length := by
    have request_size {reqs doneCounts} {before after : S}
        (done : Seen base before reqs after doneCounts) : reqs.length = doneCounts.length := by
      induction done <;> simp_all
    simpa using request_size visited
  let pairs := (groups.map terms).zip counts
  have term_rows : pairs.map Prod.fst = groups.map terms :=
    List.map_fst_zip (by simp [size])
  have count_rows : pairs.map Prod.snd = counts :=
    List.map_snd_zip (by simp [size])
  have accessor := published_accessors root constant pairs
  simp only [term_rows, count_rows] at accessor
  dsimp only
  rw [route]
  simp only [Bool.not_false, kept]
  rw [received]
  simpa only [readAccessors, Except.map, pairs] using congrArg (Except.ok (ε := E)) accessor

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``source_value, ``source_error, ``published_pair, ``published_accessors, ``reached_accessors, ``within_group_cross] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun name => !allowed.contains name)
    unless extra.isEmpty do Lean.throwError m!"unexpected sampling result axiom {endpoint}: {extra}"
  Lean.logInfo "QURI sampling result: same group/counts, complex score and empirical error checked"


-- Guard both public accessors at the reached seam, before either side may
-- permute a group/reconstructor or a returned row. Equal totals are no excuse.
example (root : Rat → R) (constant : ComplexScore) (terms : G → List Term)
    (groups : List G) (shots : G → Nat) (circuit : G → C)
    (allocator : List G → Nat → Except E (G → Except E Nat)) (build : G → Except E C)
    (base : Base S (C × Nat) E Counts) (start finish : S) (budget : Nat) (counts : List Counts)
    (alloc : allocator groups budget = .ok (fun g => .ok (shots g)))
    (positive : ∀ g ∈ groups, shots g ≠ 0)
    (built : ∀ g ∈ groups, build g = .ok (circuit g))
    (visited : Seen base start (groups.map (fun g => (circuit g, shots g))) finish counts) :
    let reached : Row S C ComplexScore G Counts E :=
      nonconstant (.ok groups) (fun _ => false) allocator build base start budget
    let original := resultSpec constant ((groups.map terms).zip counts)
    reached.output.map (readAccessors root constant terms) = .ok (original.1, root original.2) :=
  reached_accessors root constant terms groups shots circuit allocator build base start finish
    budget counts alloc positive built visited

end LazyResult
end SamplingEstimator
