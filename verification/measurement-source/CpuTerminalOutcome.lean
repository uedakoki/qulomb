import CpuMixedExecution
import CpuTerminalSource
import CpuMeasurementCallback
import TerminalRepeat
import ProducerSource
import Consumer
import HostMultinomial

namespace CpuTerminal
open CpuMixedSchedule Aeneas Aeneas.Std GateLoop.simulator.cpu.sequence
open TerminalRoutes TerminalPayload HostMultinomial

variable {n : Nat}

def zeroState (i : Cell n) : ℚ := if i.1.val = 0 ∧ i.2 = false then 1 else 0

def mass (v : State n) (i : Basis n) := born (v (i,false)) (v (i,true))

def law (v : State n) := normalize (List.ofFn (mass v)) (List.ofFn (mass v)).sum

-- Error identity before normalization; no assumption of preserved norm.
theorem born_gap (stored ψ : State n) (i : Basis n) :
    mass stored i - mass ψ i =
      (stored (i,false) - ψ (i,false)) * (stored (i,false) + ψ (i,false)) +
      (stored (i,true) - ψ (i,true)) * (stored (i,true) + ψ (i,true)) := by
  unfold mass born
  ring

-- Transport the gate budget to the Born numerator without assuming
-- unitarity of a rounded state or any relation to observed frequencies.
theorem mass_error (v ψ : State n) (budget : ℚ)
    (bound : ∀ i, |v i - ψ i| ≤ budget) (i : Basis n) :
    |mass v i - mass ψ i| ≤ budget *
      (|v (i,false) + ψ (i,false)| + |v (i,true) + ψ (i,true)|) := by
  rw [born_gap, mul_add budget]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_right (bound _) (abs_nonneg _))
    (mul_le_mul_of_nonneg_right (bound _) (abs_nonneg _))

-- Finite lifted host operations. The sum is the float64 reduction of the
-- exposed dtype, not the exact sum of the original circuit's probabilities.
structure Host where
  round : CpuRaw.Precision → ℚ → ℚ
  sum64 : List ℚ → ℚ

def Host.divide64 (h : Host) (x total : ℚ) := h.round .f64 (x / total)

def Host.scale64 (h : Host) (x : ℚ) (shots : Nat) :=
  h.round .f64 (x * h.round .f64 shots)

def Host.close (h : Host) (p : CpuRaw.Precision) (total : ℚ) :=
  let tol := h.round .f64 (match p with | .f32 => 1 / 10^5 | .f64 => 1 / 10^12)
  decide (|h.round .f64 (total - 1)| ≤ h.round .f64 (tol + tol))

-- Both guarded Rust formulas project to the same mathematical operation.
def sourceMass (p : CpuRaw.Precision) (r j : ℚ) :=
  match p with
  | .f32 => terminalCpu32Born r j
  | .f64 => terminalHost64Born r j

theorem source_mass (p : CpuRaw.Precision) (r j : ℚ) : sourceMass p r j = born r j := by
  cases p
  · exact (source_born_terms r j).1
  · exact (source_born_terms r j).2.1

def exposed (h : Host) (p : CpuRaw.Precision) (v : State n) :=
  List.ofFn fun i : Basis n =>
    let r := h.round p
    let x := v (i,false)
    let y := v (i,true)
    r (r (x*x) + r (y*y))

def ExactTerms (h : Host) (p : CpuRaw.Precision) (v : State n) : Prop :=
  (∀ i, h.round p (v i * v i) = v i * v i) ∧
  (∀ i, h.round p (mass v i) = mass v i)

theorem exposed_exact (h : Host) (p : CpuRaw.Precision) (v : State n)
    (exactOps : ExactTerms h p v) :
    exposed h p v = List.ofFn (mass v) := by
  unfold exposed
  apply congrArg List.ofFn
  funext i
  dsimp only
  rw [exactOps.1, exactOps.1]
  change h.round p (born _ _) = _
  rw [← source_mass p]
  cases p <;> exact exactOps.2 i

inductive Invalid where
  | vector | nonfinite | negative | total | numpy
  deriving DecidableEq

def validate (h : Host) (p : CpuRaw.Precision) (v : State n)
    (shape finite totalFinite : Bool) : Except Invalid (List ℚ) :=
  let xs := exposed h p v
  if !shape then .error .vector
  else if !finite then .error .nonfinite
  else if xs.any (· < 0) then .error .negative
  else if !totalFinite || !h.close p (h.sum64 xs) then .error .total
  else .ok (xs.map fun x => h.divide64 x (h.sum64 xs))

def normalized (h : Host) (p : CpuRaw.Precision) (v : State n) :=
  let xs := exposed h p v
  xs.map fun x => h.divide64 x (h.sum64 xs)

theorem validated (h : Host) (p : CpuRaw.Precision) (v : State n)
    (shape finite totalFinite : Bool) (ps : List ℚ)
    (ok : validate h p v shape finite totalFinite = .ok ps) :
    h.close p (h.sum64 (exposed h p v)) = true ∧ totalFinite = true ∧
      ps = normalized h p v ∧ ps.length = 2^n := by
  simp only [validate] at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  rename_i good
  cases ok
  simp at good
  exact ⟨good.2, good.1, rfl, by simp [exposed]⟩

-- Admission at the locked scalar NumPy boundary includes bounded pvals
-- and the Kahan prefix check. Allocation and binomial arithmetic are external.
def numpyInput (h : Host) (kahan : List ℚ → ℚ) (ps : List ℚ) : Except Invalid (List ℚ) :=
  if ps.all (fun x => decide (0 ≤ x ∧ x ≤ 1)) &&
      decide (kahan ps.dropLast ≤ h.round .f64 (1 + h.round .f64 (1 / 10^12))) then
    .ok ps
  else .error .numpy

def isWide : CpuRaw.Precision → Bool | .f32 => false | .f64 => true

-- Public shot normalization has already classified bool, non-integral,
-- negative and non-usize inputs. Keep this failure ahead of all effects.
inductive Failure (E : Type) where
  | shots | convert (cause : E) | counts (cause : E) | execution (cause : E)
  | probabilities (cause : E)

def request {C E R : Type} (shots : Option Nat) (convert : Except E C)
    (run : C → Nat → Except (Failure E) (List R)) : Except (Failure E) (List R) := do
  let some k := shots | throw .shots
  if k = 0 then return []
  if k > hostLimit then throw .shots
  let c ← convert.mapError Failure.convert
  run c k

theorem request_accepted {C E R : Type} (c : C)
    (run : C → Nat → Except (Failure E) (List R)) (k : Nat)
    (positive : 0 < k) (fits : k ≤ hostLimit) :
    request (some k) (.ok c) run = run c k := by
  simp [request, positive.ne', Nat.not_lt.mpr fits]
  rfl

-- Observe the successful continuation as a route and its execution argument.
-- The postconditions below still refer to the original public request.
def Dispatch (shots : Nat) (selectRoute : Nat → List Action)
    (route : List Action) (actual : Nat) : Prop :=
  request (some shots) (Except.ok (ε := Unit) ())
    (fun _ k => .ok [(selectRoute k, k)]) = .ok [(route, actual)] ∧ actual = shots

theorem dispatch_at (shots : Nat) (positive : 0 < shots) (fits : shots ≤ hostLimit)
    (selectRoute : Nat → List Action) :
    Dispatch shots selectRoute (selectRoute shots) shots := by
  unfold Dispatch
  rw [request_accepted _ _ _ positive fits]
  exact ⟨rfl, rfl⟩

def Standard (h : Host) (p : CpuRaw.Precision) (v : State n) : Prop :=
  ∀ (G : Type) (shots : Nat) (_positive : 0 < shots) (_fits : shots ≤ 2^63-1)
    (_host : p = .f64 ∨ 2^32-1 < shots)
    (kahan : List ℚ → ℚ) (ps : List ℚ)
    (_ok : validate h p v true true true = .ok ps)
    (_admitted : numpyInput h kahan ps = .ok ps)
    (advance : G → G) (draw : Draw G) (divide sub : ℚ → ℚ → ℚ)
    (_bounded : ∀ gen m x, (draw gen m x).1 ≤ m) (gen : G),
    let xs := normalized h p v
    let result := sample draw divide sub xs shots gen
    let r := drawPrefix draw divide sub xs shots 1 gen
    ∃ route actual, Dispatch shots (fun k => sourceStandard "cpu" (isWide p) k .ok) route actual ∧
    route = [.convert,.probability,.multinomial] ∧
    hostForRoute route advance draw divide sub (numpyInput h kahan ps) actual gen = some (.ok result) ∧
    DrawHistory draw divide sub xs shots 1 gen r.counts result.2 ∧
    (result.1.map Prod.snd).sum = shots ∧
    ∀ key count, (key,count) ∈ result.1 ↔
      key < 2^n ∧ (reference r)[key]? = some count ∧ 0 < count

theorem host_standard (h : Host) (p : CpuRaw.Precision) (v : State n) : Standard h p v := by
  intro G shots positive fits host kahan ps ok admitted advance draw divide sub bounded gen
  obtain ⟨_, _, same, len⟩ := validated h p v _ _ _ ps ok
  subst ps
  have ne : normalized h p v ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at len
    exact (Nat.two_pow_pos n).ne len
  have route : sourceStandard "cpu" (isWide p) shots .ok =
      [.convert, .probability, .multinomial] := by
    rcases host with rfl | wide
    · exact (host_paths_do_not_consume_native_seed shots positive fits .ok).1
    · simp [sourceStandard, positive.ne', show ¬ shots > hostLimit from Nat.not_lt.mpr fits,
        show ¬ shots ≤ nativeLimit from Nat.not_le.mpr wide]
  dsimp only
  refine ⟨_, shots, dispatch_at shots positive fits _, route, ?_⟩
  rw [route, admitted]
  refine ⟨by simp [hostForRoute, admittedSample, positive.ne', Except.map], ?_⟩
  have proof := public_counts draw divide sub bounded _ ne shots positive gen
  dsimp only at proof
  rwa [len] at proof

def weighted (h : Host) (ps : List ℚ) (shots : Nat) :=
  (sparseRows 0 ps).map fun row => (row.1, h.scale64 row.2 shots)

def Ideal (h : Host) (p : CpuRaw.Precision) (v : State n) : Prop :=
  ∀ (shots : Nat) (_positive : 0 < shots) (_fits : shots ≤ 2^63-1)
    (ps : List ℚ) (_ok : validate h p v true true true = .ok ps),
    ∃ actual, Dispatch shots (sourceIdeal "cpu") [.convert,.probability,.hostWeights] actual ∧
    ∀ key weight, (key,weight) ∈ weighted h ps actual ↔
      ∃ x, (exposed h p v)[key]? = some x ∧
        let prob := h.divide64 x (h.sum64 (exposed h p v))
        0 < prob ∧ h.scale64 prob shots = weight

theorem host_ideal (h : Host) (p : CpuRaw.Precision) (v : State n) : Ideal h p v := by
  intro shots positive fits ps ok
  have route : sourceIdeal "cpu" shots = [.convert,.probability,.hostWeights] := by
    simp [sourceIdeal, positive.ne', show ¬ shots > hostLimit from Nat.not_lt.mpr fits]
  refine ⟨shots, route ▸ dispatch_at shots positive fits (sourceIdeal "cpu"), ?_⟩
  rw [(validated h p v _ _ _ ps ok).2.2.1]
  intro key weight
  simp only [weighted, List.mem_map, Prod.exists, Prod.mk.injEq, sparse_exact,
    normalized, List.getElem?_map, Option.map_eq_some_iff, Nat.zero_add]
  grind

-- Native F32 stores are widened before *both* squares. Alias only the
-- stored word operations, not the selector or its output distribution.
open CpuMeasurementCallback (Binary64 Word contribution plane32 selector event
  weightedTotal binRejected totalRejected selector_checked actual_scan_matches_selector)
open CpuShotTrace (Cursor sourceAdvance)
open Qulomb_try_each_shot.simulator.cpu.sampling
open CompactProducer CompactBoundary FrameRows

abbrev Buffer (n : Nat) := Cell n → BitVec 32

def weights (f : Binary64) (widen : BitVec 32 → Word) (buf : Buffer n) :=
  (sourcePairs fun i b => buf (i,b)).map
    (contribution f (plane32 widen (fun _ => 0)))

theorem same_basis {A : Type} (read : Basis n → Bool → A) :
    sourcePairs read = List.ofFn (fun i => (read i false, read i true)) := by
  rfl

theorem native_operands (f : Binary64) (widen : BitVec 32 → Word) (buf : Buffer n) :
    weights f widen buf = List.ofFn (fun i : Basis n =>
      let r := widen (buf (i,false))
      let j := widen (buf (i,true))
      f.add (f.mul r r) (f.mul j j)) := by
  rw [weights, same_basis, List.map_ofFn]
  rfl

-- Decode only reached products and sums. The F32 squares fit the
-- promoted format on this premise; the final F64 addition can round.
theorem native_mass (buf : Buffer n) (widen : BitVec 32 → Word)
    (v : State n) (round : ℚ → ℚ)
    (represented : ∀ i, f.decode (widen (buf i)) = some (v i))
    (square : ∀ (i : Cell n) x, f.decode (widen (buf i)) = some x →
      f.decode (f.mul (widen (buf i)) (widen (buf i))) = some (x*x))
    (add : ∀ (i : Basis n) x y,
      let sq := fun b => f.mul (widen (buf (i,b))) (widen (buf (i,b)))
      f.decode (sq false) = some x → f.decode (sq true) = some y →
      f.decode (f.add (sq false) (sq true)) = some (round (x+y))) :
    (weights f widen buf).map f.decode = List.ofFn (fun i => some (round (mass v i))) := by
  rw [native_operands, List.map_ofFn]
  apply congrArg List.ofFn
  funext i
  exact add i _ _ (square _ _ (represented (i,false))) (square _ _ (represented (i,true)))

-- A previous supported candidate is retained even after the last
-- subtraction. A positive bin suffices independently of the threshold.
private theorem visit_bound (f : Binary64) (ws : List Word) (t : Word) (i : Nat)
    (last : Option Nat) (prior : ∀ j, last = some j → j < i)
    (support : last ≠ none ∨ ∃ w ∈ ws, f.lt (0#64) w = true) :
    ∃ j, (SourceScan.visit (event f) t i last ws).1 = some j ∧ j < i + ws.length := by
  induction ws generalizing t i last with
  | nil =>
    cases last with
    | none => simp at support
    | some j => exact ⟨j, rfl, prior j rfl⟩
  | cons w ws ih =>
    by_cases pos : f.lt (0#64) w = true
    · by_cases cross : f.lt t w = true
      · exact ⟨i, by simp [SourceScan.visit, event, pos, cross], by simp⟩
      · obtain ⟨j, hit, bound⟩ := ih (f.sub t w) (i+1) (some i)
          (by simp) (by simp)
        exact ⟨j, by simpa [SourceScan.visit, event, pos, cross] using hit, by simp; omega⟩
    · have tail : last ≠ none ∨ ∃ x ∈ ws, f.lt (0#64) x = true := by
        simpa [pos] using support
      obtain ⟨j, hit, bound⟩ := ih (f.sub t w) (i+1) last
        (fun j eq => Nat.lt_succ_of_lt (prior j eq)) tail
      exact ⟨j, by simpa [SourceScan.visit, event, pos] using hit, by simp; omega⟩

structure Ready (f : Binary64) (ws : List Word) : Prop where
  bins : ws.any (binRejected f) = false
  total : totalRejected f (weightedTotal f ws) = false
  support : ∃ w ∈ ws, f.lt (0#64) w = true
  fits : ws.length ≤ 2^UScalarTy.Usize.numBits

variable {f : Binary64} {ws : List Word}

theorem selected (ok : Ready f ws) (seed : Cursor) :
    ∃ j : Usize, selector f ws seed = (.ok j.val, sourceAdvance seed) ∧ j.val < ws.length := by
  obtain ⟨j, hit, bound⟩ := visit_bound f ws
    (f.mul (CpuMeasurementCallback.draw f seed) (weightedTotal f ws)) 0 none
    (by simp) (.inr ok.support)
  rw [Nat.zero_add] at bound
  refine ⟨UScalar.ofNatCore j (bound.trans_le ok.fits), ?_, ?_⟩
  · rw [UScalar.ofNatCore_val_eq, selector_checked]
    simp [ok.bins, ok.total, hit]
  · rwa [UScalar.ofNatCore_val_eq]

noncomputable def pick (ok : Ready f ws) (seed : Cursor) : Usize × Cursor :=
  ((selected ok seed).choose, sourceAdvance seed)

theorem scan_pick (slice : Slice Word) (ok : Ready f slice.val)
    (inst : core.ops.function.FnMut Word Word (Option Bool))
    (live : ∀ t w, inst.call_mut t w = .ok (CpuMeasurementCallback.emittedEvent f t w))
    (seed : Cursor) :
    QulombScan.simulator.cpu.measurement.scan_distribution inst slice
      (f.mul (CpuMeasurementCallback.draw f seed) (weightedTotal f slice.val))
      ⦃ out => out.1.map UScalar.val = some (pick ok seed).1.val ⦄ := by
  apply WP.spec_mono (actual_scan_matches_selector f inst live slice seed ok.bins ok.total)
  intro out hit
  rw [(selected ok seed).choose_spec.1] at hit
  cases eq : out.1.map UScalar.val <;> simp [eq, pick] at hit ⊢
  exact hit

-- Reverse history matches the iterator's cons order. Every transition
-- records the actual checked selector and its returned cursor.
inductive Trace (f : Binary64) (ws : List Word) :
    Nat → Cursor → List Nat → List Nat × Cursor → Prop where
  | stop (s past) : Trace f ws 0 s past (past,s)
  | next {s j nextSeed k past out} :
      selector f ws s = (.ok j, nextSeed) →
      Trace f ws k nextSeed (j :: past) out → Trace f ws (k+1) s past out

def choices (f : Binary64) (ws : List Word) :
    Nat → Cursor → List Nat → Except CpuMeasurementCallback.Fault (List Nat × Cursor)
  | 0, s, past => .ok (past,s)
  | k+1, s, past => match selector f ws s with
    | (.error e, _) => .error e
    | (.ok j, next) => choices f ws k next (j :: past)

theorem Trace.choices_ok {k s past out} (trace : Trace f ws k s past out) :
    choices f ws k s past = .ok out := by
  induction trace with
  | stop => rfl
  | next hit _ ih => simp [choices, hit, ih]

theorem replay (draw : Cursor → Usize × Cursor)
    (advance : Cursor → Cursor)
    (step : ∀ s, selector f ws s = (.ok (draw s).1.val, (draw s).2))
    (next : ∀ s, (draw s).2 = advance s) (bound : ∀ s, (draw s).1.val < ws.length)
    (k : Nat) (s : Cursor) (past : List Nat) (valid : ∀ j ∈ past, j < ws.length) :
    let out := TerminalRepeat.bases draw k s past
    Trace f ws k s past out ∧ out.2 = advance^[k] s ∧
      out.1.length = past.length + k ∧ ∀ j ∈ out.1, j < ws.length := by
  induction k generalizing s past with
  | zero =>
    simp only [TerminalRepeat.bases, Function.iterate_zero_apply, Nat.add_zero]
    exact ⟨.stop _ _, trivial, trivial, valid⟩
  | succ k ih =>
    obtain ⟨trace, cursor, len, inside⟩ := ih (draw s).2 ((draw s).1.val :: past)
      (List.forall_mem_cons.mpr ⟨bound s, valid⟩)
    simp only [TerminalRepeat.bases, Function.iterate_succ_apply, ← next]
    refine ⟨.next (step s) trace, cursor, ?_, inside⟩
    rw [len, List.length_cons]; omega

abbrev Context := Cursor × Slice U32
abbrev CountStatus := core.result.Result Unit QulombBasisCount.error.CoreError

-- The only callback body is the selected basis followed by the generated
-- checked increment. The external string allocation must return on error
-- paths for TerminalRepeat's total-step interface.
noncomputable def callback (ok : Ready f ws) :
    core.ops.function.FnMut Context Unit CountStatus :=
  ⟨⟨fun c _ => do let (tag, _) ← TerminalRepeat.leaf (pick ok) c; pure tag⟩,
    fun c _ => TerminalRepeat.leaf (pick ok) c⟩

def Strings : Prop :=
  ∀ msg fit, Str.Insts.AllocBorrowToOwnedString.to_owned (toStr msg fit) = .ok msg

open QulombBasisCount.simulator.cpu.sampling in
private theorem leaf_returns {S : Type} (strings : Strings)
    (d : S → Usize × S) (c : S × Slice U32) :
    ∃ out, TerminalRepeat.leaf d c = .ok out := by
  unfold Strings at strings
  unfold TerminalRepeat.leaf increment_terminal_basis_count
  rcases hd : d c.1 with ⟨i,s⟩
  simp [core.slice.Slice.get_mut, lift]
  cases hi : c.2.val[i.val]? with
  | none => simp [strings]; exact ⟨_, _, _, rfl⟩
  | some x =>
    simp
    cases hx : U32.checked_add x 1#u32 <;> simp [strings] <;> exact ⟨_, _, _, rfl⟩

-- CPU counts every nonzero entry before attempting the sparse allocation.
-- Preserve that exact cardinality on refusal (it can exceed limit + 1).
inductive EncodeFault (E : Type) where
  | entryCountLimit (actual maximum : Nat)
  | reserve (cause : E)
  | encode (cause : E)

def encode {E : Type} (checksum : Checksum) (request : Metadata) (counts : List Nat)
    (reserve : Nat → Except E Unit) (finish : Except E Unit) :
    Except (EncodeFault E) (List Nat) := do
  let rows := denseRows 0 counts
  if rows.length > sourceEntryLimit then throw (.entryCountLimit rows.length sourceEntryLimit)
  let _ ← (reserve rows.length).mapError EncodeFault.reserve
  let _ ← finish.mapError EncodeFault.encode
  return encodeFrame checksum (sourceFrameFields request rows)

theorem encode_order {E : Type} (checksum : Checksum) (request : Metadata) (counts : List Nat)
    (reserve : Nat → Except E Unit) (finish : Except E Unit) (e : E) :
    let rows := denseRows 0 counts
    let result := encode checksum request counts reserve finish
    if rows.length > sourceEntryLimit then result = .error (.entryCountLimit rows.length sourceEntryLimit)
    else (reserve rows.length = .error e → result = .error (.reserve e)) ∧
      (reserve rows.length = .ok () → finish = .error e → result = .error (.encode e)) ∧
      (reserve rows.length = .ok () → finish = .ok () →
        result = .ok (encodeFrame checksum (sourceFrameFields request rows))) := by
  dsimp only [encode]
  split
  · rfl
  · refine ⟨fun h => ?_, fun h hf => ?_, fun h hf => ?_⟩ <;> rw [h] <;> first | rfl | rw [hf]; rfl

def published (checksum : Checksum) (request : Metadata) (counts : List Nat) :=
  let rows := denseRows 0 counts
  let raw := encodeFrame checksum (sourceFrameFields request rows)
  let observed := readRows (atByte raw) rows.length
    (columnWidth rows .index) (columnWidth rows .count)
  publicCount (2^request.qubits) observed

-- Bind the decoded header to this request and its actual column widths.
-- On a failed header or table the consumer returns only the typed fault.
open CompactConsumer in
def Decoded (checksum : Checksum) (request : Metadata) (counts : List Nat) : Prop :=
  ∀ sparseOk denseOk,
    let rows := denseRows 0 counts
    let raw := encodeFrame checksum (sourceFrameFields request rows)
    let layout : Layout := ⟨request, rows.length, columnWidth rows .index, columnWidth rows .count⟩
    match consume actual checksum raw request sparseOk denseOk with
    | .error fault => sourceStandard "cpu" false request.shots (routeReply fault) =
        [.convert,.nextNativeSeed,.nativeCount,.propagate]
    | .ok result => readLayout actual raw = .ok layout →
        result.2 = published checksum request counts

open CompactConsumer in
theorem compact_result (checksum : Checksum) (request : Metadata) (counts : List Nat)
    (positive : 0 < request.shots) (limit : request.shots < 2^32) :
    Decoded checksum request counts := by
  intro sparseOk denseOk
  dsimp only
  split
  · rename_i failure
    exact (source_failure_no_retry checksum _ request sparseOk denseOk false "cpu" _
      (.inl rfl) (by simp) positive (by omega) failure).2.2.2
  · rename_i success
    intro header
    unfold consume decode at success
    simp only [header, Bind.bind, Except.bind] at success
    generalize CompactConsumer.validate _ _ _ _ = checked at success
    cases checked <;> cases sparseOk <;> cases denseOk <;>
      simp [Pure.pure, Except.pure, agrees] at success
    cases success
    rfl

def Native (f : Binary64) (buf : Buffer n) (widen : BitVec 32 → Word) : Prop :=
  ∀ (ok : Ready f (weights f widen buf)) (shots : Usize)
    (_positive : 0 < shots.val) (_limit : shots.val < 2^32) (_width : n ≤ 63)
    (seed : BitVec 32) (_generated : seed.toNat < 2^32 - 1) (counts : Slice U32)
    (_shape : counts.val.length = 2^n)
    (_zeros : counts.val.map UScalar.val = TerminalHistogram.counts (2^n) [])
    (checksum : Checksum) (_strings : Strings),
    let start := seed.zeroExtend 64
    let request : Metadata := ⟨1,n,shots.val⟩
    ∃ actual : Usize, Dispatch shots.val (fun k => sourceStandard "cpu" false k .ok)
      [.convert,.nextNativeSeed,.nativeCount] actual.val ∧
    try_each_shot (callback ok) actual (start, counts) ⦃ out =>
      ∃ chosen, out.1 = .Ok () ∧ Trace f (weights f widen buf) shots.val start [] (chosen,out.2.1) ∧
        choices f (weights f widen buf) shots.val start [] = .ok (chosen,out.2.1) ∧
        out.2.1 = sourceAdvance^[shots.val] start ∧
        (out.2.2.val.map UScalar.val).sum = shots.val ∧
        ((denseRows 0 (out.2.2.val.map UScalar.val)).length ≤ sourceEntryLimit →
        Decoded checksum request (out.2.2.val.map UScalar.val) ∧
        ∀ key, published checksum request (out.2.2.val.map UScalar.val) key =
          if chosen.count key = 0 then none else some (chosen.count key)) ⦄

theorem native_public (buf : Buffer n) (widen : BitVec 32 → Word) : Native f buf widen := by
  intro ok shots positive limit width seed _generated counts shape zeros checksum strings
  obtain ⟨step, returns⟩ := Classical.axiomOfChoice (leaf_returns strings (pick ok))
  have size : (weights f widen buf).length = 2^n := by simp [weights, sourcePairs]
  have valid (s : Cursor) : (pick ok s).1.val < 2^n := by
    rw [← size]; exact (selected ok s).choose_spec.2
  have hostFits : ¬ shots.val > hostLimit := by unfold hostLimit; omega
  have nativeFits : shots.val ≤ nativeLimit := by unfold nativeLimit; omega
  have route : sourceStandard "cpu" false shots.val .ok = [.convert,.nextNativeSeed,.nativeCount] := by
    simp [sourceStandard, sourceNativeDevices, positive.ne', hostFits, nativeFits]
  refine ⟨shots, ?_, ?_⟩
  · rw [← route]
    exact dispatch_at _ positive (Nat.le_of_not_lt hostFits) _
  apply WP.spec_mono (TerminalRepeat.terminal_replay_histogram (pick ok) valid
    (callback ok) (fun _ => rfl) step returns shots [] (by simp [U32.max_eq]; omega)
    (seed.zeroExtend 64) counts shape zeros)
  rintro out ⟨final, rfl, _, hist⟩
  obtain ⟨trace, cursor, len, inside⟩ := replay (f := f) (ws := weights f widen buf)
    (pick ok) sourceAdvance (fun s => (selected ok s).choose_spec.1) (fun _ => rfl)
    (fun s => (selected ok s).choose_spec.2) shots.val (seed.zeroExtend 64) [] (by simp)
  rw [size] at inside
  rw [List.length_nil, Nat.zero_add] at len
  refine ⟨_, rfl, trace, trace.choices_ok, cursor, ?_, ?_⟩
  · rw [hist, TerminalHistogram.preserves_shots _ _ inside, len]
  · intro _admitted
    refine ⟨compact_result _ _ _ positive limit, ?_⟩
    rw [hist]
    -- The shared histogram corollary uses source_public; its statement
    -- has no Metal dispatch, race or schedule premise.
    exact (source_metal_histogram_public checksum ⟨1,n,shots.val⟩ _ inside len limit width).2

-- Preserve the two observed operands even when arithmetic rounds.
theorem decoded_pairs (buf : Buffer n) (widen : BitVec 32 → Word) (v : State n)
    (represented : ∀ i, f.decode (widen (buf i)) = some (v i)) :
    (sourcePairs fun i b => buf (i,b)).map
        (fun z => (f.decode (widen z.1), f.decode (widen z.2))) =
      List.ofFn fun i : Basis n => (some (v (i,false)),some (v (i,true))) := by
  rw [same_basis, List.map_ofFn]
  simp [Function.comp_def, represented]

-- A separate exact specialization. The actual denominator can differ
-- from the mathematical sum, and scale64 includes shot conversion.
theorem exact_ideal (h : Host) (p : CpuRaw.Precision) (v ψ : State n)
    (same : v = ψ) (exactOps : ExactTerms h p v)
    (den : h.sum64 (exposed h p v) = (exposed h p v).sum)
    (divide : ∀ x ∈ exposed h p v, h.divide64 x (exposed h p v).sum = x / (exposed h p v).sum)
    (shots : Nat) (scale : ∀ row ∈ sparseRows 0 (law ψ),
      h.scale64 row.2 shots = row.2 * (shots : ℚ)) :
    normalized h p v = law ψ ∧
      ideal (.ok (law ψ)) shots = .ok (weighted h (normalized h p v) shots) := by
  subst ψ
  have eq : normalized h p v = law v := by
    unfold normalized law TerminalPayload.normalize
    dsimp only
    rw [den, ← exposed_exact h p v exactOps]
    exact List.map_congr_left divide
  rw [eq]
  refine ⟨rfl, ?_⟩
  unfold ideal weighted
  apply congrArg Except.ok
  apply List.map_congr_left
  intro row mem
  rw [scale row mem]

-- The original gate matrices act on real/imaginary coordinates. Local
-- lowering, stores and representability on the reached path are hypotheses.
-- The continuation receives the very same successful return, including its
-- buffers, rather than an independently quantified terminal state.
theorem ordered_terminal {G A E S : Type} (precision : CpuRaw.Precision)
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : S → A → core.result.Result Unit E × S)
    (observe : S → State n) (step : State n → A → State n)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (stores : ∀ start op changed, effect start op = (.Ok (), changed) →
      observe changed = step (observe start) op)
    (ops : Slice A) (initial : S) (start : observe initial = zeroState) (gates : List G)
    (sections : List (PlanModel.Block G × List A))
    (loweredOrder : sections.flatMap Prod.snd = ops.val)
    (sourceOrder : sections.flatMap (fun s => s.1.payload) = gates)
    (source : G → Cell n → Cell n → ℚ) (lowered : A → Cell n → Cell n → ℚ)
    (gain : A → ℚ) (localRound : State n → A → ℚ)
    (exactChunk : ∀ s ∈ sections, ∀ x,
      s.2.foldl (fun v a => GateRoundoff.act (lowered a) v) x =
        s.1.payload.foldl (fun v g => GateRoundoff.act (source g) v) x)
    (numeric : ∀ finish, GateOrder.visit effect initial ops.val = (.Ok (),finish) →
      ReachedBounds lowered step gain localRound ops.val (observe initial))
    (h : Host) (read32 : S → Buffer n) :
    let ψ := gates.foldl (fun v g => GateRoundoff.act (source g) v) zeroState
    try_gates inst ops initial ⦃ result =>
      match result.1 with
      | .Err e => CpuGateBoundary.executePlanTail result = .error e
      | .Ok () => CpuGateBoundary.executePlanTail result = .ok result.2 ∧
          (0 < (List.ofFn (mass ψ)).sum → (law ψ).sum = 1) ∧
          (∀ i, |observe result.2 i - ψ i| ≤ reachedBudget step gain localRound ops.val zeroState 0) ∧
          (∀ i, |mass (observe result.2) i - mass ψ i| ≤
            reachedBudget step gain localRound ops.val zeroState 0 *
            (|observe result.2 (i,false) + ψ (i,false)| + |observe result.2 (i,true) + ψ (i,true)|)) ∧
          Ideal h precision (observe result.2) ∧ Standard h precision (observe result.2) ∧
          (precision = .f32 → let buf := read32 result.2
            ∀ (f : Binary64) (widen : BitVec 32 → Word),
            (∀ i, f.decode (widen (buf i)) = some (observe result.2 i)) →
            Native f buf widen ∧
            (sourcePairs fun i b => buf (i,b)).map
              (fun z => (f.decode (widen z.1), f.decode (widen z.2))) =
              List.ofFn (fun i : Basis n =>
                (some (observe result.2 (i,false)),some (observe result.2 (i,true)))) ∧
            ∀ i : Basis n, (weights f widen buf)[i.val]? = some
              (contribution f (plane32 widen (fun _ => 0)) (buf (i,false),buf (i,true)))) ⦄ := by
  have run := (CpuMixedSource.source_actual_lowered_observed precision inst effect observe step
    live stores ops initial gates sections loweredOrder sourceOrder source lowered gain localRound
    exactChunk numeric).2
  rw [start] at run
  apply WP.spec_mono run
  rintro ⟨tag, finish⟩ h
  cases tag with
  | Err => exact h
  | Ok u =>
    cases u
    exact ⟨h.1, normalize_unit _ _ rfl, h.2, mass_error _ _ _ h.2, host_ideal _ _ _,
      host_standard _ _ _, fun _ f widen represented =>
        ⟨native_public (read32 finish) widen, decoded_pairs (read32 finish) widen _ represented, fun i => by
          simp [weights, same_basis, i.isLt]⟩⟩

theorem request_order {C E R : Type} (convert : Except E C)
    (run : C → Nat → Except (Failure E) (List R)) (e : E) (k : Nat) (positive : 0 < k) :
    request none convert run = .error .shots ∧ request (some 0) convert run = .ok [] ∧
    (∀ f64 reply, sourceStandard "cpu" f64 0 reply = []) ∧ sourceIdeal "cpu" 0 = [] ∧
    (hostLimit < k → request (some k) convert run = .error .shots) ∧
    (k ≤ hostLimit → request (some k) (.error e) run = .error (.convert e)) := by
  refine ⟨rfl, rfl, fun _ _ => rfl, rfl, ?_, ?_⟩
  · intro wide; simp [request, positive.ne', wide]; rfl
  · intro fits; simp [request, positive.ne', Nat.not_lt.mpr fits]; rfl

def prepare {E S : Type} (reserve : Except E Unit) (execute : Except E S)
    (allocate : Except E Unit) : Except (Failure E) S := do
  let _ ← reserve.mapError Failure.counts
  let state ← execute.mapError Failure.execution
  let _ ← allocate.mapError Failure.probabilities
  return state

theorem prepare_first {E S R : Type} (e : E) (state : S)
    (execute : Except E S) (allocate : Except E Unit) (publish : S → Except (Failure E) R) :
    (prepare (.error e) execute allocate >>= publish) = .error (.counts e) ∧
    (prepare (.ok ()) (.error e) allocate >>= publish) = .error (.execution e) ∧
    (prepare (.ok ()) (.ok state) (.error e) >>= publish) = .error (.probabilities e) ∧
    (prepare (.ok ()) (.ok state) (.ok ()) >>= publish) = publish state :=
  ⟨rfl,rfl,rfl,rfl⟩

theorem first_selection_error {R : Type} {k s past before cursor}
    (trace : Trace f ws k s past (before,cursor)) (more : Nat)
    (err : CpuMeasurementCallback.Fault) (next : Cursor)
    (bad : selector f ws cursor = (.error err, next))
    (publish : List Nat × Cursor → R) :
    (choices f ws (k + (more+1)) s past).map publish = .error err := by
  generalize eq : (before,cursor) = out at trace
  induction trace with
  | stop =>
    cases eq
    simp [choices, bad, Except.map]
  | next hit _ ih =>
    rw [Nat.succ_add, choices, hit]
    exact ih eq

theorem bad_mass (f : Binary64) (ws : List Word) (s : Cursor) (k : Nat) :
    (ws.any (binRejected f) = true → choices f ws (k+1) s [] = .error .bin) ∧
    (ws.any (binRejected f) = false → totalRejected f (weightedTotal f ws) = true →
      choices f ws (k+1) s [] = .error .total) := by
  constructor
  · intro bad; rw [choices, CpuMeasurementCallback.selector_rejects_bad_bin f ws s bad]
  · intro valid bad
    rw [choices, CpuMeasurementCallback.selector_rejects_bad_total f ws s valid bad]

theorem invalid_host {R : Type} (h : Host) (p : CpuRaw.Precision) (v : State n)
    (publish : List ℚ → R) (finite totalFinite : Bool)
    (bad : validate h p v true finite totalFinite = .error err) :
    (validate h p v true finite totalFinite).map publish = .error err ∧
    (validate h p v false finite totalFinite).map publish = .error .vector ∧
    (validate h p v true false totalFinite).map publish = .error .nonfinite := by
  rw [bad]
  exact ⟨rfl,rfl,rfl⟩

theorem validation_order (h : Host) (p : CpuRaw.Precision) (v : State n)
    (totalFinite : Bool) :
    let xs := exposed h p v
    (xs.any (· < 0) = true → validate h p v true true totalFinite = .error .negative) ∧
    (xs.any (· < 0) = false →
      (totalFinite = false ∨ h.close p (h.sum64 xs) = false) →
      validate h p v true true totalFinite = .error .total) := by
  dsimp only
  constructor
  · intro negative; simp [validate, negative]
  · intro good bad; rcases bad with e | e <;> simp [validate, good, e]

theorem known_alternate {G : Type} (h : Host) (v : State n) (kahan : List ℚ → ℚ)
    (shots : Nat) (positive : 0 < shots) (fits : shots ≤ 2^32-1)
    (reply : Reply) (advance : G → G) (draw : Draw G) (divide sub : ℚ → ℚ → ℚ) (gen : G) :
    let input := validate h .f32 v true true true >>= numpyInput h kahan
    ∃ route actual, Dispatch shots (fun k => sourceStandard "cpu" false k reply) route actual ∧
    hostForRoute route advance draw divide sub input actual gen =
      if reply = .unsupported (some "native_sampler_unavailable") then
        some (admittedSample draw divide sub input shots (advance gen)) else none := by
  have bound : shots ≤ hostLimit := by unfold hostLimit; omega
  refine ⟨_, shots, dispatch_at shots positive bound _, ?_⟩
  exact alternate_only_original_advanced "cpu" false shots reply (.inl rfl) (by simp)
    positive fits advance draw divide sub _ gen

-- Concrete phase control. X exchanges adjacent basis coordinates. S on
-- low-bit one maps (r,j) to (-j,r). The isolated alternate still has unit
-- mass and one hit. Only the published basis distinguishes it.
private def x0 (v : State 2) : State 2 := fun (i,b) =>
  v (⟨(i.val ^^^ 1) % 4, Nat.mod_lt _ (by decide)⟩, b)

private def s0 (v : State 2) : State 2 := fun (i,b) =>
  if i.val % 2 = 0 then v (i,b) else if b then v (i,false) else -v (i,true)

-- The reached primitives here only need exact zero, one, the grid
-- denominator and a zero quotient (seed zero). This is not an IEEE model.
private def small : Binary64 where
  decode w := some w.toNat
  add := (· + ·)
  sub := (· - ·)
  mul := (· * ·)
  div := (· / ·)
  sqrt := id
  lt a b := decide (a < b)
  le a b := decide (a ≤ b)
  fromNat := BitVec.ofNat 64

private def phaseWeights :=
  weights (n := 2) small (BitVec.zeroExtend 64)
    (fun i => if s0 (x0 zeroState) i = 1 then 1 else 0)

private def phaseCounts :=
  TerminalHistogram.counts 4 (selector small phaseWeights 0).1.toOption.toList

private def phaseRows :=
  let lookup := published (fun _ => 0) ⟨1,2,1⟩ phaseCounts
  (List.range 4).filterMap fun i => (lookup i).map (i, ·)

#eval ((weightedTotal small phaseWeights).toNat, phaseRows)
theorem phase_control :
    (weightedTotal small phaseWeights).toNat = 1 ∧ phaseRows = [(1,1)] := by decide +kernel

end CpuTerminal

open CpuTerminal in
run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``ordered_terminal, ``native_mass, ``scan_pick, ``native_public, ``compact_result,
      ``encode_order,
      ``host_standard, ``host_ideal, ``exact_ideal, ``request_order, ``request_accepted, ``prepare_first,
      ``first_selection_error, ``bad_mass, ``source_mass, ``invalid_host, ``validation_order,
      ``known_alternate, ``same_basis, ``phase_control] do
    let extra := (← Lean.collectAxioms endpoint).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do Lean.throwError m!"unexpected axioms at {endpoint}: {extra.toList}"
    Lean.logInfo m!"checked {endpoint}"
