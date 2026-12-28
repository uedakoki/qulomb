import GateSource
import MetalTerminalScore
import TerminalBatch
import MeasurementHistory

namespace MetalTerminalCall
open CompactBoundary CompactProducer CompactConsumer FrameRows
open MetalTerminalScore ActualTerminalScore TerminalRoutes TerminalPayload JointMeasurement
noncomputable section

-- The same converted circuit and optional state are passed to the selected
-- execution. The two routes may use different plans and numerical operations.
def pick (round log : Rat → Rat) (seed : Lane) (n : Nat) (v : State) (shot : Nat) :=
  selected round log seed shot (2^n) (fun i => (v i).1) (fun i => (v i).2)

-- No frame may reach the decoder after a failed dispatch, fence or read.
def finish (good : Gate → Bool) (crc : Checksum) (raw : List Nat) (req : Metadata) :=
  match firstFailure good sourceMetalEffects with
  | some stage => Except.error stage
  | none => Except.ok (consume actual crc raw req true true)

theorem stopped (good : Gate → Bool) (before after : List Gate) (bad : Gate)
    (order : sourceMetalEffects = before ++ bad :: after)
    (passed : ∀ stage ∈ before, good stage = true) (failed : good bad = false)
    (crc : Checksum) (raw : List Nat) (req : Metadata) :
    finish good crc raw req = .error bad ∧
      completed good (sourceMetalEffects ++ sourceExtension.drop 2) = before := by
  refine ⟨?_, (source_metal_first_failure good before after bad order passed failed).2.1⟩
  rw [finish, order, (first_failed_gate good before after bad passed failed).1]

theorem frame (crc : Checksum) (input : NativeIdeal.Input C V)
    (execute : C × Option V → Except E State) (v : State)
    (done : execute (NativeIdeal.request input) = .ok v)
    (round log : Rat → Rat) (seed : Lane) (n shots : Nat)
    (schedule : List Nat) (good : Gate → Bool)
    (coverage : (schedule.filter fun s => sourceTerminalActive s shots).Perm (List.range shots))
    (pos : 0 < n) (width : n ≤ 32) (positive : 0 < shots) (limit : shots < 2^32) :
    sourceStandard "metal" false shots .ok = [.convert, .nextNativeSeed, .nativeCount] ∧
    (execute (standardInput input)).map (pick round log seed n) = .ok (pick round log seed n v) ∧
    let req : Metadata := ⟨1,n,shots⟩
    let choose := pick round log seed n v
    let chosen := (List.range shots).map choose
    let counts := terminalCounters (2^n)
      ((schedule.filter fun s => sourceTerminalActive s shots).map choose)
    let cap := sourceTerminalCap (2^n) shots sourceEntryLimit
    let packed := terminalPacked counts cap
    let reply := terminalMetadataReply cap sourceEntryLimit shots
      (sourceTerminalMetadata packed.2 packed.1.length)
    let canonical := denseRows 0 (TerminalHistogram.counts (2^n) chosen)
    let raw := encodeFrame crc (sourceFrameFields req (terminalRows packed))
    if canonical.length ≤ sourceEntryLimit then
      reply = .ok canonical.length ∧
      ∃ pub, (finish good crc raw req = .ok (.ok pub) ↔
        firstFailure good sourceMetalEffects = none) ∧
        pub.1.sum = shots ∧
        (∀ k, pub.2 k = if chosen.count k = 0 then none else some (chosen.count k)) ∧
        ∀ other, req ≠ other → TerminalBatch.Rejected crc ⟨raw,true,true⟩ other .requestMismatch
    else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit) := by
  have same : standardInput input = NativeIdeal.request input := by
    cases input with
    | inl => rfl
    | inr pair => cases pair; rfl
  have host : ¬ shots > hostLimit := by unfold hostLimit; omega
  have native : shots ≤ nativeLimit := by unfold nativeLimit; omega
  refine ⟨by simp [sourceStandard, sourceNativeDevices, Nat.ne_of_gt positive, host, native],
    by rw [same, done]; rfl, ?_⟩
  intro req choose chosen counts cap packed reply canonical raw
  have valid (s : Nat) (_ : s < shots) : choose s < 2^n := by
    rcases represented_selected round log seed s (2^n) (fun i => (v i).1) (fun i => (v i).2)
      with win | fallback
    · exact List.mem_range.mp win.1
    · rw [show choose s = 2^n-1 from fallback.2]; exact Nat.sub_lt (Nat.two_pow_pos n) (by decide)
  have inside : ∀ k ∈ chosen, k < 2^n := by
    intro k hk
    obtain ⟨s, active, rfl⟩ := List.mem_map.mp hk
    exact valid s (List.mem_range.mp active)
  have total : chosen.length = shots := by simp [chosen]
  have result := terminal_selected_result crc req schedule choose coverage valid positive limit width
  dsimp only [req] at result
  split
  next fits =>
    rw [ite_eq_left fits] at result
    have room : canonical.length ≤ cap := by
      obtain ⟨len, mass⟩ := live_bounds (TerminalHistogram.counts (2^n) chosen) 0
      rw [TerminalHistogram.counts_length] at len
      rw [TerminalHistogram.preserves_shots _ _ inside, total] at mass
      exact Nat.le_min.mpr ⟨Nat.le_min.mpr ⟨len, mass⟩, fits⟩
    have rows : terminalRows packed = canonical := by
      unfold packed counts
      rw [terminal_packed_history _ _ _ _ _ coverage valid limit (Nat.pow_le_pow_right (by decide) width)]
      rw [List.take_of_length_le (by simpa only [List.length_map] using room)]
      simp only [terminalRows, List.map_map, Function.comp_def, source_metal_rows]
      rfl
    obtain ⟨pub, decoded, sum, keys⟩ := TerminalBatch.chosen_public crc req chosen inside total
      limit positive pos (by change n ≤ 63; omega) (.inl rfl) fits
    unfold raw
    rw [rows]
    refine ⟨result.1, pub, ?_, sum, keys, fun other diff =>
      TerminalBatch.changed_request crc _ req other pub decoded diff true⟩
    unfold finish
    cases firstFailure good sourceMetalEffects <;> simp [decoded, canonical, chosen, req]
  next large => rw [ite_eq_right large] at result; exact result

-- A single successful device return fixes the inputs of both planes. Later
-- failures are still observed in native and host check order.
theorem weights (failed : IdealStage → Bool) (n shots : Nat) (host : NativeIdeal.Host Rat β)
    (input : NativeIdeal.Input C V) (execute : C × Option V → State)
    (positive : 0 < shots) (fits : shots ≤ 2^24) :
    let v := execute (standardInput input)
    let xs := List.ofFn fun i : Fin (2^n) =>
      normOn (List.range (2^n)) (MeasurementHistory.terminal n v i.val) * (shots : Rat)
    let response := NativeIdeal.run failed n shots host input
      (fun req (i : Fin (2^n)) => execute req i.val) Nat.cast
    response = NativeIdeal.result failed n shots host xs ∧
      ∀ rows, response = .ok rows → ∀ k w, (k,w) ∈ rows ↔
        k < 2^n ∧ normOn (List.range (2^n)) (MeasurementHistory.terminal n v k) *
          (shots : Rat) = w ∧ 0 < w := by
  have same : standardInput input = NativeIdeal.request input := by cases input <;> rfl
  rw [same]
  refine ⟨?_, fun rows ok =>
    MeasurementHistory.terminal_ideal failed n shots host input execute positive fits rows ok⟩
  rw [(NativeIdeal.public_alignment failed n shots host input
    (fun req (i : Fin (2^n)) => execute req i.val) Nat.cast positive fits).2.1]
  apply congrArg (NativeIdeal.result failed n shots host)
  apply congrArg List.ofFn
  funext i
  rw [(MeasurementHistory.terminal_born n _ i.val i.isLt).1]
  rfl

-- CUDA terminal sampling consumes a validated host payload. No native
-- QLNC attempt or additional seed is inserted in this route.
theorem cuda (n shots : Nat) (v : State) (draw : List Rat → List Nat)
    (positive : 0 < shots) (fits : shots ≤ 2^63-1) (reply : Reply) :
    let payload := List.ofFn fun i : Fin (2^n) => terminalDevice32Born (v i.val).1 (v i.val).2
    let ps := normalize payload payload.sum
    sourceStandard "cuda" false shots reply = [.convert, .probability, .multinomial] ∧
    sourceIdeal "cuda" shots = [.convert, .probability, .hostWeights] ∧
    ((draw ps).length = ps.length → (draw ps).sum = shots →
      ∃ rows, standard (.ok ps) draw = .ok rows ∧ (rows.map Prod.snd).sum = shots ∧
        ∀ k x, (k,x) ∈ rows ↔ k < ps.length ∧ (draw ps)[k]? = some x ∧ 0 < x) ∧
    ∃ rows, ideal (.ok ps) shots = .ok rows ∧
      ∀ k w, (k,w) ∈ rows ↔ k < 2^n ∧
        normOn (List.range (2^n)) (MeasurementHistory.terminal n v k) /
          payload.sum * (shots : Rat) = w ∧ 0 < w := by
  intro payload ps
  have bound : ¬ shots > hostLimit := Nat.not_lt_of_ge fits
  refine ⟨(host_paths_do_not_consume_native_seed shots positive fits reply).2,
    by simp [sourceIdeal, Nat.ne_of_gt positive, bound], ?_, ?_⟩
  · intro shape mass
    obtain ⟨rows, ok, _, total, keys⟩ := standard_public ps draw shots shape mass
    exact ⟨rows, ok, total, keys⟩
  obtain ⟨rows, ok, _, keys⟩ := ideal_public payload payload.sum shots positive
  refine ⟨rows, ok, fun k w => ?_⟩
  rw [keys]
  by_cases hk : k < 2^n
  · rw [(MeasurementHistory.terminal_born n v k hk).2.2]
    simp [payload, hk]
  · simp [payload, hk]

#print axioms stopped
#print axioms frame
#print axioms weights
#print axioms cuda
end
end MetalTerminalCall
