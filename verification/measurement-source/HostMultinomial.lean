import TerminalPayload
import HostMultinomialSource
import Lean.Util.CollectAxioms
import Lean.Elab.Command

namespace HostMultinomial

structure Run (G : Type) where
  counts : List Nat
  left : Nat
  generator : G
  calls : Nat

abbrev Draw (G : Type) := G → Nat → Rat → Nat × G

-- One normalized vector, a scalar shot count, and no size argument. NumPy
-- initializes the dense output to zero, including slots after exhaustion.
-- All but the last basis are visited; the final destination is a C store.
def drawPrefix (draw : Draw G) (divide subtract : Rat → Rat → Rat) :
    List Rat → Nat → Rat → G → Run G
  | [], n, _, gen => ⟨[], n, gen, 0⟩
  | [_], n, _, gen => ⟨[0], n, gen, 0⟩
  | p :: q :: rest, n, mass, gen =>
    if n = 0 then ⟨List.replicate (rest.length + 2) 0, 0, gen, 0⟩ else
      let (count, left, remaining, next) := numpyVisit draw divide subtract gen n p mass
      let tail := drawPrefix draw divide subtract (q :: rest) left remaining next
      ⟨count :: tail.counts, tail.left, tail.generator, tail.calls+1⟩

theorem exhausted_tail (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (probabilities : List Rat) (mass : Rat) (gen : G) :
    drawPrefix draw divide subtract probabilities 0 mass gen =
      ⟨List.replicate probabilities.length 0, 0, gen, 0⟩ := by
  cases probabilities with
  | nil => rfl
  | cons p rest => cases rest <;> rfl

theorem ends_after_last_draw (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (p q : Rat) (rest : List Rat) (n : Nat) (mass : Rat) (gen : G)
    (positive : 0 < n) (spent : (draw gen n (divide p mass)).1 = n) :
    drawPrefix draw divide subtract (p :: q :: rest) n mass gen =
      ⟨n :: List.replicate (q :: rest).length 0, 0, (draw gen n (divide p mass)).2, 1⟩ := by
  simp [drawPrefix, show n ≠ 0 by omega, spent, exhausted_tail, numpyVisit]

-- Exact counts and shape do not rely on machine probabilities summing to
-- 1. They use only the bounded result of each actual primitive call.
theorem prefix_invariant (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (bounded : ∀ gen n p, (draw gen n p).1 ≤ n) (probabilities : List Rat)
    (shots : Nat) (mass : Rat) (gen : G) :
    let r := drawPrefix draw divide subtract probabilities shots mass gen
    r.counts.length = probabilities.length ∧ r.counts.sum + r.left = shots ∧
      r.calls ≤ probabilities.length - 1 ∧
      (probabilities ≠ [] → r.counts.getLast? = some 0) := by
  induction probabilities generalizing shots mass gen with
  | nil => simp [drawPrefix]
  | cons p tail ih =>
    cases tail with
    | nil => simp [drawPrefix]
    | cons q rest =>
      by_cases zero : shots = 0
      · subst shots
        simp [drawPrefix, List.getLast?_replicate]
      · have h := ih (shots-(draw gen shots (divide p mass)).1) (subtract mass p)
          (draw gen shots (divide p mass)).2
        have bound := bounded gen shots (divide p mass)
        simp only [drawPrefix, zero, ite_false, numpyVisit, List.length_cons, List.sum_cons]
        obtain ⟨length, count, calls, last⟩ := h
        have islast := last (by simp)
        have existsTail : (drawPrefix draw divide subtract (q :: rest)
            (shots-(draw gen shots (divide p mass)).1) (subtract mass p)
            (draw gen shots (divide p mass)).2).counts ≠ [] := by
          intro empty
          simp [empty] at length
        rw [List.getLast?_cons_of_ne_nil existsTail]
        simp only [List.length_cons] at length calls
        exact ⟨by omega, by omega, by omega, fun _ => islast⟩

-- Independent rule for a retained generator: each visited basis consumes
-- the predecessor's updated state, including the binomial cache. Finishing
-- the prefix does not rewind it or run another draw.
inductive DrawHistory (draw : Draw G) (divide sub : Rat → Rat → Rat) :
    List Rat → Nat → Rat → G → List Nat → G → Prop where
  | empty : DrawHistory draw divide sub [] n mass gen [] gen
  | single : DrawHistory draw divide sub [p] n mass gen [0] gen
  | exhausted :
      DrawHistory draw divide sub probabilities 0 mass gen (List.replicate probabilities.length 0) gen
  | visit (positive : 0 < n)
      (later : DrawHistory draw divide sub (q :: rest) (n - (draw gen n (divide p mass)).1)
        (sub mass p) (draw gen n (divide p mass)).2 counts final) :
      DrawHistory draw divide sub (p :: q :: rest) n mass gen
        ((draw gen n (divide p mass)).1 :: counts) final

theorem draw_history (draw : Draw G) (divide sub : Rat → Rat → Rat)
    (probabilities : List Rat) (n : Nat) (mass : Rat) (gen : G) :
    let r := drawPrefix draw divide sub probabilities n mass gen
    DrawHistory draw divide sub probabilities n mass gen r.counts r.generator := by
  induction probabilities generalizing n mass gen with
  | nil => exact .empty
  | cons p tail ih =>
    cases tail with
    | nil => exact .single
    | cons q rest =>
      by_cases zero : n = 0
      · subst n
        rw [exhausted_tail]
        exact .exhausted
      · simpa only [drawPrefix, zero, ite_false, numpyVisit] using
          (DrawHistory.visit (show 0 < n by omega)
            (ih (n - (draw gen n (divide p mass)).1) (sub mass p) (draw gen n (divide p mass)).2))

-- Source formula for the final C assignment. The overlaid negative is
-- also a legal write within the same dense signed-array width.
def store (counts : List Nat) (left : Nat) : List Nat :=
  if left = 0 then counts else
    let i := numpyResidualIndex counts.length
    counts.set i (if numpyResidualAdd counts.length then counts[i]?.getD 0 + left else left)

-- Independent keyed definition: every prefix slot is unchanged and the
-- unvisited last basis owns precisely the still unassigned shots.
def reference (r : Run G) : List Nat := r.counts.dropLast ++ [r.left]

private theorem append_last {xs : List Nat} (last : xs.getLast? = some 0) :
    xs = xs.dropLast ++ [0] := by
  obtain ⟨ys, rfl⟩ := List.getLast?_eq_some_iff.mp last
  simp

theorem store_fills_last (r : Run G) (last : r.counts.getLast? = some 0) :
    store r.counts r.left = reference r := by
  have shape := append_last last
  unfold store reference
  rw [shape]
  rw [List.dropLast_append_of_ne_nil (show [0] ≠ [] by simp)]
  rw [show [0].dropLast = ([] : List Nat) from rfl, List.append_nil]
  by_cases zero : r.left = 0
  · simp [zero]
  · simp [zero, numpyResidualIndex, numpyResidualAdd, List.set_append_right]

theorem source_keyed {G : Type} (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (bounded : ∀ gen n p, (draw gen n p).1 ≤ n)
    (probabilities : List Rat) (nonempty : probabilities ≠ []) (shots : Nat) (gen : G) :
    let r := drawPrefix draw divide subtract probabilities shots 1 gen
    let dense := store r.counts r.left
    dense = reference r ∧ dense.length = probabilities.length ∧ dense.sum = shots := by
  dsimp only
  let r := drawPrefix draw divide subtract probabilities shots 1 gen
  have ⟨shape, mass, _, last⟩ := prefix_invariant draw divide subtract bounded probabilities shots 1 gen
  have split : r.counts = r.counts.dropLast ++ [0] := append_last (last nonempty)
  change r.counts.length = probabilities.length at shape
  change r.counts.sum + r.left = shots at mass
  rw [store_fills_last _ (last nonempty)]
  change (reference r = reference r ∧ (reference r).length = probabilities.length ∧ (reference r).sum = shots)
  have lengths : r.counts.length = r.counts.dropLast.length + 1 := by
    exact (congrArg List.length split).trans (by simp)
  have totals : r.counts.sum = r.counts.dropLast.sum := by
    exact (congrArg List.sum split).trans (by simp)
  refine ⟨rfl, ?_, ?_⟩
  · rw [reference, List.length_append, List.length_singleton, ← lengths]; exact shape
  · simpa [reference, List.sum_append_nat, ← totals] using mass

-- The same independent source invocation supplies the head counts, tail
-- remainder and next generator. No new RNG is made by the public sampler.
def sample (draw : Draw G) (divide subtract : Rat → Rat → Rat) (probabilities : List Rat)
    (shots : Nat) (gen : G) : List (Nat × Nat) × G :=
  if shots = 0 then ([], gen) else
    let r := drawPrefix draw divide subtract probabilities shots 1 gen
    (TerminalPayload.sparseRows 0 (store r.counts r.left), r.generator)

theorem public_counts {G : Type} (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (bounded : ∀ gen n p, (draw gen n p).1 ≤ n)
    (probabilities : List Rat) (nonempty : probabilities ≠ []) (shots : Nat)
    (positive : 0 < shots) (gen : G) :
    let r := drawPrefix draw divide subtract probabilities shots 1 gen
    let result := sample draw divide subtract probabilities shots gen
    DrawHistory draw divide subtract probabilities shots 1 gen r.counts result.2 ∧
      (result.1.map Prod.snd).sum = shots ∧
      ∀ key count, (key,count) ∈ result.1 ↔
        key < probabilities.length ∧ (reference r)[key]? = some count ∧ 0 < count := by
  dsimp only
  let r := drawPrefix draw divide subtract probabilities shots 1 gen
  let dense := store r.counts r.left
  have ⟨keyed, shape, mass⟩ := source_keyed draw divide subtract bounded probabilities nonempty shots gen
  obtain ⟨_, eq, _, total, keys⟩ := TerminalPayload.standard_public probabilities (fun _ => dense) shots shape mass
  have nz : shots ≠ 0 := by omega
  simp only [TerminalPayload.standard, Except.map, Except.ok.injEq] at eq
  simp only [sample, nz, ite_false]
  rw [eq, ← keyed]
  exact ⟨draw_history draw divide subtract probabilities shots 1 gen, total, keys⟩

-- Conversion/backend/probability validation failure precedes host work.
-- Only the route's admitted draw may use the one supplied generator.
def admittedSample (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (input : Except E (List Rat)) (shots : Nat) (gen : G) :
    Except E (List (Nat × Nat) × G) :=
  if shots = 0 then .ok ([], gen) else
    input.map fun probabilities => sample draw divide subtract probabilities shots gen

theorem no_draw_on_zero_or_rejection (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (input : Except E (List Rat)) (error : E) (shots : Nat) (positive : 0 < shots) (gen : G) :
    admittedSample draw divide subtract input 0 gen = .ok ([], gen) ∧
    admittedSample draw divide subtract (.error error) shots gen = .error error := by
  simp [admittedSample, show shots ≠ 0 by omega, Except.map]

-- The public ordered factories have one Generator. The alternate shares
-- the advanced state after drawing the initial native seed; the direct
-- path must not consume such a seed. Contents of either primitive are
-- separate version-dependent obligations.
def hostForRoute (route : List TerminalRoutes.Action) (nativeAdvance : G → G)
    (draw : Draw G) (divide subtract : Rat → Rat → Rat)
    (input : Except E (List Rat)) (shots : Nat) (gen : G) :
    Option (Except E (List (Nat × Nat) × G)) :=
  if .multinomial ∈ route then some (admittedSample draw divide subtract input shots
    (if .nextNativeSeed ∈ route then nativeAdvance gen else gen)) else none

theorem direct_same_generator (advance : G → G) (draw : Draw G) (divide sub : Rat → Rat → Rat)
    (input : Except E (List Rat)) (shots : Nat) (positive : 0 < shots) (fits : shots ≤ 2^63 - 1)
    (gen : G) (reply : TerminalRoutes.Reply) :
    let expected := some (admittedSample draw divide sub input shots gen)
    hostForRoute (TerminalRoutes.sourceStandard "cpu" true shots reply)
      advance draw divide sub input shots gen = expected ∧
    hostForRoute (TerminalRoutes.sourceStandard "cuda" false shots reply)
      advance draw divide sub input shots gen = expected := by
  obtain ⟨cpu, cuda⟩ := TerminalRoutes.host_paths_do_not_consume_native_seed shots positive fits reply
  rw [cpu, cuda]
  exact ⟨rfl, rfl⟩

-- The wide Metal admission selects the already-reached same-device
-- probability route directly. The exact first checked input error leaves
-- this host draw impossible, not an invitation to try a different route.
theorem wide_metal_same_generator_and_first_error
    (advance : G → G) (draw : Draw G) (divide sub : Rat → Rat → Rat)
    (input : Except E (List Rat)) (err : E) (shots : Nat) (wide : 2^32 - 1 < shots)
    (fits : shots ≤ 2^63 - 1) (gen : G) (reply : TerminalRoutes.Reply) :
    let route := TerminalRoutes.sourceStandard "metal" false shots reply
    hostForRoute route advance draw divide sub input shots gen =
      some (admittedSample draw divide sub input shots gen) ∧
    hostForRoute route advance draw divide sub (.error err) shots gen = some (.error err) := by
  dsimp only
  rw [TerminalRoutes.wide_metal_standard_selects_probability shots wide fits reply]
  have positive : 0 < shots := by omega
  have noDraw := (no_draw_on_zero_or_rejection draw divide sub input err shots positive gen).2
  simp [hostForRoute, noDraw]

theorem alternate_only_original_advanced (device : String) (f64 : Bool) (shots : Nat)
    (reply : TerminalRoutes.Reply) (native : device = "cpu" ∨ device = "metal")
    (mode : ¬ (device = "cpu" ∧ f64)) (positive : 0 < shots) (fits : shots ≤ 2^32 - 1)
    (advance : G → G) (draw : Draw G) (divide sub : Rat → Rat → Rat)
    (input : Except E (List Rat)) (gen : G) :
    hostForRoute (TerminalRoutes.sourceStandard device f64 shots reply)
      advance draw divide sub input shots gen =
      if reply = .unsupported (some "native_sampler_unavailable") then
        some (admittedSample draw divide sub input shots (advance gen)) else none := by
  have exactCode := TerminalRoutes.native_standard_fallback_code device f64 shots reply
    native mode positive fits
  by_cases supported : reply = .unsupported (some "native_sampler_unavailable")
  · have choose := exactCode.mpr supported
    have seed : TerminalRoutes.Action.nextNativeSeed ∈ TerminalRoutes.sourceStandard device f64 shots reply := by
      have dev : device ∈ sourceNativeDevices := by simpa [sourceNativeDevices] using native
      have host : shots ≤ hostLimit := by simp only [hostLimit]; omega
      have cap : shots ≤ nativeLimit := fits
      have nz : shots ≠ 0 := by omega
      simp [TerminalRoutes.sourceStandard, dev, nz, mode, host, cap, Nat.not_lt_of_ge]
    simp only [hostForRoute, ite_eq_left choose, ite_eq_left seed, ite_eq_left supported]
  · have skip : TerminalRoutes.Action.multinomial ∉ TerminalRoutes.sourceStandard device f64 shots reply :=
      fun takes => supported (exactCode.mp takes)
    simp [hostForRoute, skip, supported]

private theorem value_le_sum (xs : List Nat) {v : Nat} (member : v ∈ xs) : v ≤ xs.sum := by
  induction xs with
  | nil => contradiction
  | cons x tail ih =>
    rw [List.sum_cons]
    rcases List.mem_cons.mp member with h | h
    · omega
    · have lower := ih h
      omega

theorem signed_public_count (draw : Draw G) (divide sub : Rat → Rat → Rat)
    (bounded : ∀ gen n p, (draw gen n p).1 ≤ n) (probabilities : List Rat)
    (nonempty : probabilities ≠ []) (shots : Nat) (positive : 0 < shots)
    (fits : shots < 2^63) (gen : G) (row : Nat × Nat)
    (member : row ∈ (sample draw divide sub probabilities shots gen).1) :
    row.2 < 2^63 := by
  have ⟨_, total, _⟩ := public_counts draw divide sub bounded probabilities nonempty shots positive gen
  have h := value_le_sum _ (List.mem_map_of_mem (f := Prod.snd) member)
  omega

-- Independent conditional identity for ideal categorical probabilities.
-- This is not an assertion that a rounded C ratio or BTPE draw is ideal.
theorem conditional_mass {p tail mass : Rat} (parts : p + tail = mass) (positive : 0 < mass) :
    mass * (p / mass) = p ∧ mass * (1 - p / mass) = tail := by
  have nz : mass ≠ 0 := (Rat.ne_of_lt positive).symm
  have mul : mass * (p / mass) = p := by
    rw [Rat.div_def, show mass * (p * mass⁻¹) = p * (mass * mass⁻¹) by grind,
      Rat.mul_inv_cancel _ nz, Rat.mul_one]
  have sub : mass * (1 - p / mass) = mass - mass * (p / mass) := by grind
  exact ⟨mul, by rw [sub, mul]; grind⟩

-- After any earlier basis prefix, the ideal mass of selecting this
-- basis is still its original probability, not the renormalized ratio.
theorem ideal_key_mass (earlier tail : List Rat) (p : Rat)
    (normalized : (earlier ++ p :: tail).sum = 1) (positive : 0 < p + tail.sum) :
    let survival := earlier.foldl (· - ·) (1 : Rat)
    survival * (p / survival) = p ∧ survival * (1 - p / survival) = tail.sum := by
  have left (ps : List Rat) (start : Rat) : ps.foldl (· - ·) start = start - ps.sum := by
    induction ps generalizing start with
    | nil => simp only [List.foldl_nil, List.sum_nil]; grind
    | cons value rest ih =>
      simp only [List.foldl_cons, List.sum_cons, ih]
      grind
  have equals : 1 - earlier.sum = p + tail.sum := by
    rw [List.sum_append, List.sum_cons] at normalized
    grind
  dsimp only
  rw [left, equals]
  exact conditional_mass rfl positive

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``prefix_invariant, ``ends_after_last_draw, ``draw_history, ``source_keyed, ``public_counts,
                    ``no_draw_on_zero_or_rejection,
                    ``direct_same_generator, ``wide_metal_same_generator_and_first_error,
                    ``alternate_only_original_advanced, ``signed_public_count,
                    ``ideal_key_mass] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun a => !allowed.contains a)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in host multinomial endpoint {endpoint}: {extra.toList}"
  Lean.logInfo "Host multinomial endpoints: foundation axiom allowlist checked"

-- Require the keyed outcome and its draw history at the same public endpoint.
example (draw : Draw G) (divide sub : Rat → Rat → Rat) (bounded : ∀ g n p, (draw g n p).1 ≤ n)
    (probabilities : List Rat) (nonempty : probabilities ≠ []) (shots : Nat)
    (positive : 0 < shots) (gen : G) (key count : Nat) :
    let r := drawPrefix draw divide sub probabilities shots 1 gen
    let result := sample draw divide sub probabilities shots gen
    DrawHistory draw divide sub probabilities shots 1 gen r.counts result.2 ∧
      ((key,count) ∈ result.1 ↔
        key < probabilities.length ∧ (reference r)[key]? = some count ∧ 0 < count) := by
  obtain ⟨history, _, keyed⟩ := public_counts draw divide sub bounded probabilities nonempty shots positive gen
  exact ⟨history, keyed key count⟩

#print axioms store_fills_last
end HostMultinomial
