import MixedSeed
import JointMeasurement
import TerminalPayload
import EncodedCounts
import SeedOrigin

namespace MeasurementHistory
open GpuMixedReplay GpuMeasurementReplay GpuShotDescriptor MixedSeed WideRank

abbrev Hit := Nat × Descriptor

def writes (hs : List Hit) :=
  hs.flatMap fun (basis, targets, cbits) => physicalWrites basis targets cbits

-- Observe the reached branch before the register update. No classical
-- storage, stale high word or key conversion is used to choose a branch.
def history (pos : Location) (p : Plane × Plane) :
    List (Event Unit) → Except Unit ((Plane × Plane) × List Hit)
  | [] => .ok (p, [])
  | .gate _ step :: rest => do history pos (← step p) rest
  | .measure d choose _ :: rest => do
    let (basis, factor) ← choose p d.1
    let post := fun plane => collapsePlane factor plane d.1
      (Measurement.pack basis d.1) pos.base pos.stateLen
    let (final, hits) ← history pos (post p.1, post p.2) rest
    return (final, (basis, d) :: hits)

def store (prior : Register) (hs : List Hit) :=
  (writes hs).foldl MidMeasurement.writeRegister prior

theorem replay (pos : Location) (events : List (Event Unit)) (p : Plane × Plane)
    (prior : Register) :
    events.foldlM (expectedStep pos) (p, prior) =
      (history pos p events).map fun (final, hs) => (final, store prior hs) := by
  induction events generalizing p prior with
  | nil => rfl
  | cons event rest ih =>
    rw [List.foldlM_cons]
    cases event with
    | gate k step =>
      cases h : step p with
      | error e => simp [expectedStep, history, h, Bind.bind, Except.bind, Except.map]
      | ok pair => simpa [expectedStep, history, h, Bind.bind, Except.bind, Except.map] using ih pair prior
    | measure d choose stale =>
      cases h : choose p d.1 with
      | error e => simp [expectedStep, reference, history, h, Bind.bind, Except.bind, Except.map]
      | ok out =>
        rcases out with ⟨basis, factor⟩
        simp only [expectedStep, reference, history, h, Bind.bind, Except.bind, Pure.pure,
          Except.pure, ih]
        generalize history pos _ rest = result
        cases result <;> simp [Except.map, store, writes, List.foldl_append]

theorem key_bit (words : Register) (q : Nat) (inside : q / 32 < words.length) :
    (publicKey words).testBit q = MidMeasurement.wordBit words q := by
  have lim : ∀ v ∈ nativeLimbs words, v < 2^64 := by
    intro v hv
    obtain ⟨pair, hp, rfl⟩ := List.mem_map.mp hv
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp
    exact MetalWire.word_is_in_range _ _ (BitVec.isLt _) (BitVec.isLt _)
  have idx : q / 64 < (nativeLimbs words).length := by
    simp only [nativeLimbs, registerPairs, List.length_map, List.length_range]; omega
  have bit := python_count_key_testBit _ lim _ (q%64) idx (by omega)
  rw [Nat.div_add_mod] at bit
  rw [publicKey, bit]
  simp only [nativeLimbs, registerPairs, List.getElem_map, List.getElem_range,
    MetalWire.word_is_exact _ _ (BitVec.isLt _), MidMeasurement.wordBit]
  rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ (BitVec.isLt _)]
  split
  · rw [show 2*(q/64) = q/32 by omega, show q%64 = q%32 by omega, BitVec.testBit_toNat]
  · rw [show 2*(q/64)+1 = q/32 by omega, show q%64-32 = q%32 by omega, BitVec.testBit_toNat]

theorem length_store (prior : Register) (hs : List Hit) :
    (store prior hs).length = prior.length := by
  unfold store
  induction writes hs generalizing prior with
  | nil => rfl
  | cons w ws ih => rw [List.foldl_cons, ih]; simp [MidMeasurement.writeRegister]

def key (words : Nat) (hs : List Hit) :=
  publicKey (store (List.replicate words 0) hs)

theorem last_bit (words : Nat) (hs : List Hit) (q : Nat)
    (fits : ∀ w ∈ writes hs, w.1 / 32 < words) (inside : q / 32 < words) :
    (key words hs).testBit q =
      (((writes hs).reverse.find? (fun w => w.1 == q)).map Prod.snd).getD false := by
  rw [key, key_bit _ _ (by simpa [length_store] using inside), store,
    MidMeasurement.gpu_last_write _ _ _ (by simpa using fits),
    Measurement.classical_last_write_wins]
  simp [MidMeasurement.wordBit, inside]

def trace (r : Request) (b : GpuShotTrajectory.Backend) (ops : List Op) (s : Nat) :=
  let l := layout r b s
  history (position l) (start r l).read.1 (specification r b s [] ops)

theorem traced_row (r : Request) (b : GpuShotTrajectory.Backend) (ops : List Op) (s : Nat) :
    actualRow r b ops s = (trace r b ops s).map fun (p, hs) =>
      (p, store (List.replicate r.words 0) hs) := by
  rw [same_row]
  exact replay _ _ (start r (layout r b s)).read.1 (List.replicate r.words 0)

open GpuAdjacentConditional ShotHistogram

def observed (r : Request) (b : GpuShotTrajectory.Backend) (ops : List Op) (s : Nat) :=
  (trace r b ops s).map Prod.snd

theorem history_counts (h : Host) (r : Request) (ops : List Op)
    (shotsFit : r.shots ≤ 2^32) (ordinalsFit : ops.countP measured ≤ 2^32)
    (checked : h.check = .ok []) (covered : h.codes.length = r.shots)
    (hs : Nat → List Hit)
    (completed : ∀ s < r.shots, observed r h.backend ops s = .ok (hs s)) :
    let keys := (List.range r.shots).map fun s => key r.words (hs s)
    publicCounts h r ops = some (.ok (aggregate keys)) ∧
    ((aggregate keys).map Prod.snd).sum = r.shots ∧
    ∀ k, lookup k (aggregate keys) = (keys.filter (· = k)).length := by
  let reg := fun s => store (List.replicate r.words 0) (hs s)
  let registers := (List.range r.shots).map reg
  have done (xs : List Nat) (valid : ∀ s ∈ xs, s < r.shots) :
      xs.mapM (fun s => (expectedRow r h.backend ops s).map Prod.snd) = .ok (xs.map reg) := by
    induction xs with
    | nil => rfl
    | cons s xs ih =>
      have ok := completed s (valid s (by simp))
      unfold observed at ok
      rw [List.mapM_cons, ← same_row, traced_row, ih (fun t ht => valid t (by simp [ht]))]
      cases eq : trace r h.backend ops s with
      | error e => simp [eq, Except.map] at ok
      | ok pair =>
        simp [eq, Except.map] at ok
        simp [Except.map, Bind.bind, Except.bind, ok, reg, Pure.pure, Except.pure]
  have width (w : Register) (hw : w ∈ registers) : (registerPairs w).length = (r.words+1)/2 := by
    obtain ⟨s, _, rfl⟩ := List.mem_map.mp hw
    simp [registerPairs, reg, length_store]
  have result := (seeded_publication h r ops shotsFit ordinalsFit checked covered registers
    (done _ (fun _ hs => List.mem_range.mp hs)) width).1
  rw [← sparse_public_positions] at result
  have shape (x : List Nat) (hx : x ∈ regsToKeys registers) :
      x.length = (r.words+1)/2 ∧ ∀ w ∈ x, w < 2^64 := by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    refine ⟨by simpa [nativeLimbs] using width row hr, ?_⟩
    intro v hv
    obtain ⟨pair, hp, rfl⟩ := List.mem_map.mp hv
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp
    exact MetalWire.word_is_in_range _ _ (BitVec.isLt _) (BitVec.isLt _)
  have encoded := ActualHistogram.encoded_counts _ _ shape
  change fromNative (aggregate (regsToKeys registers)) = _ at encoded
  rw [encoded] at result
  refine ⟨?_, by rw [all_shots]; simp, fun k => count_shots k _⟩
  simpa only [regsToKeys, registers, List.map_map, Function.comp_def, reg, key, publicKey] using result

open JointMeasurement TerminalPayload

-- One nonzero branch of a normalized trajectory. A gate block acts before
-- the measurement, so the first block may prepare the input.
structure Branch where
  hit : Hit
  gate : State → State
  homogeneous : ∀ c v, gate (scale c v) = scale c (gate v)
  factor : Rat

def restrict (e : Branch) (v : State) :=
  project (fun i => Measurement.pack i e.hit.2.1 == Measurement.pack e.hit.1 e.hit.2.1)
    (e.gate v)

def jointNorm (basis : List Nat) (v : State) : List Branch → Rat
  | [] => normOn basis v
  | e :: rest => jointNorm basis (restrict e v) rest

def probability (basis : List Nat) (v : State) : List Branch → Rat
  | [] => 1
  | e :: rest => normOn basis (restrict e v) *
      probability basis (scale e.factor (restrict e v)) rest

def normalized (basis : List Nat) (v : State) : List Branch → Prop
  | [] => normOn basis v = 1
  | e :: rest => e.factor * e.factor * normOn basis (restrict e v) = 1 ∧
      normalized basis (scale e.factor (restrict e v)) rest

theorem joint_scale (basis : List Nat) (v : State) (path : List Branch) (c : Rat) :
    jointNorm basis (scale c v) path = c*c * jointNorm basis v path := by
  induction path generalizing v with
  | nil => exact norm_scale basis c v
  | cons e path ih =>
    simp only [jointNorm, restrict, e.homogeneous, project_scale, ih]

theorem product_eq_joint (basis : List Nat) (v : State) (path : List Branch)
    (ok : normalized basis v path) :
    probability basis v path = jointNorm basis v path := by
  induction path generalizing v with
  | nil => exact Eq.symm ok
  | cons e path ih =>
    rw [normalized] at ok
    rw [probability, jointNorm, ih _ ok.2, joint_scale, ← Rat.mul_assoc,
      Rat.mul_comm _ (e.factor * e.factor), ok.1, Rat.one_mul]

-- Histories are summed after overwrites. The input support must enumerate
-- physical alternatives once, not once per representative of a fiber.
def payload (words bins : Nat) (paths : List (List Branch)) (mass : List Branch → Rat) :=
  List.ofFn fun k : Fin bins =>
    ((paths.filter fun path => key words (path.map Branch.hit) == k.val).map mass).sum

theorem ideal_history (basis : List Nat) (v : State) (paths : List (List Branch))
    (words bins shots : Nat) (positive : 0 < shots)
    (ok : ∀ path ∈ paths, normalized basis v path)
    (unit : (payload words bins paths (jointNorm basis v)).sum = 1)
    (nonneg : ∀ p ∈ normalize (payload words bins paths (jointNorm basis v)) 1, 0 ≤ p) :
    let masses := payload words bins paths (jointNorm basis v)
    ∃ rows, ideal (.ok (normalize (payload words bins paths (probability basis v)) 1)) shots =
        .ok rows ∧ (rows.map Prod.snd).sum = (shots : Rat) ∧
      ∀ k weight, (k,weight) ∈ rows ↔
        ∃ mass, masses[k]? = some mass ∧ mass * (shots : Rat) = weight ∧ 0 < weight := by
  have same : payload words bins paths (probability basis v) =
      payload words bins paths (jointNorm basis v) := by
    unfold payload
    apply congrArg List.ofFn
    funext k
    apply congrArg List.sum
    exact List.map_congr_left fun path mem =>
      product_eq_joint _ _ _ (ok path (List.mem_filter.mp mem).1)
  rw [same]
  obtain ⟨rows, published, _, spec⟩ := ideal_public
    (payload words bins paths (jointNorm basis v)) 1 shots positive
  obtain ⟨other, published', total⟩ := ideal_expected_mass _ _ shots unit (by decide) nonneg
  rw [published] at published'
  cases published'
  have one : (1 : Rat)⁻¹ = 1 := Rat.inv_eq_of_mul_eq_one (Rat.one_mul _)
  exact ⟨rows, published, total, by simpa only [Rat.div_def, one, Rat.mul_one] using spec⟩

-- A full natural-order terminal measurement has singleton fibers. This
-- does not need a normalization factor for the final (possibly zero) bin.
theorem full_pack (n i : Nat) (inside : i < 2^n) :
    Measurement.pack i (List.range n) = i := by
  apply Nat.eq_of_testBit_eq
  intro q
  by_cases h : q < n
  · exact Measurement.full_basis_bit i n q h
  have fit := MidMeasurement.pack_fits i (List.range n)
  rw [List.length_range] at fit
  have le := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_of_not_gt h)
  rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le fit le),
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le inside le)]

def terminal (n : Nat) (v : State) (k : Nat) :=
  project (fun i => Measurement.pack i (List.range n) == k) v

theorem terminal_born (n : Nat) (v : State) (k : Nat) (valid : k < 2^n) :
    let p := normOn (List.range (2^n)) (terminal n v k)
    p = terminalCpu32Born (v k).1 (v k).2 ∧ p = terminalHost64Born (v k).1 (v k).2 ∧
    p = terminalDevice32Born (v k).1 (v k).2 := by
  have mass (xs : List Nat) (inside : ∀ i ∈ xs, i < 2^n) (unique : xs.Nodup) :
      normOn xs (terminal n v k) = if k ∈ xs then born (v k).1 (v k).2 else 0 := by
    induction xs with
    | nil => simp [normOn]
    | cons i xs ih =>
      obtain ⟨absent, tail⟩ := List.nodup_cons.mp unique
      have rest := ih (fun j hj => inside j (by simp [hj])) tail
      simp only [normOn, List.foldr_cons] at rest ⊢
      rw [rest]
      by_cases eq : i = k
      · subst i
        simp [terminal, project, full_pack n k valid, absent, born, Rat.add_zero]
      · simp [terminal, project, full_pack n i (inside i (by simp)), eq, Ne.symm eq, Rat.zero_add]
  have eq := mass (List.range (2^n)) (fun _ h => List.mem_range.mp h) List.nodup_range
  rw [ite_eq_left (List.mem_range.mpr valid)] at eq
  obtain ⟨a,b,c⟩ := source_born_terms (v k).1 (v k).2
  exact ⟨eq.trans a.symm, eq.trans b.symm, eq.trans c.symm⟩

open SeedOrigin GpuShotTrajectory

-- Nonces are the observed old values of the respective relaxed fetch_add.
-- A nonnegative clock is not an admission condition on Metal.
theorem seed_effects (s nonce : U64) (ns : BitVec 128) (pid : BitVec 32)
    (clock : Option (BitVec 128)) :
    let folded := ns.extractLsb' 0 64 ^^^ ns.extractLsb' 64 64
    let next := nonce + 0x9e3779b97f4a7c15
    let seed := folded ^^^ nonce.rotateLeft 17 ^^^ pid.zeroExtend 64
    (∀ resolve ∈ [initialize_rng, cuda_shot_seed, metal],
      resolve (some s) clock pid nonce = (.ok s, nonce)) ∧
    (∀ resolve ∈ [initialize_rng, cuda_shot_seed],
      resolve none none pid nonce = (.error .beforeEpoch, nonce) ∧
      resolve none (some ns) pid nonce = (.ok seed, next)) ∧
    metal none clock pid nonce =
      (.ok ((clock.getD 0).extractLsb' 0 64 ^^^ (pid.zeroExtend 64 <<< 32) ^^^ nonce), nonce+1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro resolve mem
    simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl | rfl <;> rfl
  · intro resolve mem
    simp only [List.mem_cons, List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl <;> exact ⟨rfl, rfl⟩
  · cases clock <;> rfl

def submitted (h : Host) (r : Request) (ops : List Op) (input : Option U64)
    (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64) :=
  let resolve := match h.backend with
    | .metal => metal
    | .cuda => cuda_shot_seed
  (resolve input clock pid nonce).1.map fun s => publicCounts h {r with seed := s} ops

theorem resolved_replay (h : Host) (r : Request) (ops : List Op) (clock : Option (BitVec 128))
    (pid : BitVec 32) (nonce : U64) (s : U64)
    (selected : ((match h.backend with
      | .metal => metal
      | .cuda => cuda_shot_seed) none clock pid nonce).1 = .ok s) :
    submitted h r ops none clock pid nonce =
      submitted h r ops (some s) none 0 0 ∧
    submitted h r ops (some s) none 0 0 = .ok (publicCounts h {r with seed := s} ops) := by
  unfold submitted
  simp only [selected]
  cases h.backend <;> exact ⟨rfl, rfl⟩

theorem terminal_ideal (failed : IdealStage → Bool) (n shots : Nat) (host : NativeIdeal.Host Rat β)
    (input : NativeIdeal.Input C V) (prepared : C × Option V → State)
    (positive : 0 < shots) (fits : shots ≤ 2^24) (rows : List (Nat × Rat))
    (ok : NativeIdeal.run failed n shots host input
      (fun req (i : Fin (2^n)) => prepared req i.val) Nat.cast = .ok rows) :
    let v := prepared (NativeIdeal.request input)
    ∀ k w, (k,w) ∈ rows ↔ k < 2^n ∧
      normOn (List.range (2^n)) (terminal n v k) * (shots : Rat) = w ∧ 0 < w := by
  intro v k w
  rw [(NativeIdeal.public_keys _ _ _ _ _ _ _ positive fits _ ok).2 k w]
  constructor
  · rintro ⟨hk, weight, pos⟩
    exact ⟨hk, by rw [(terminal_born n v k hk).1]; exact weight, pos⟩
  · rintro ⟨hk, weight, pos⟩
    rw [(terminal_born n v k hk).1] at weight
    exact ⟨hk, weight, pos⟩

-- A high last write witnesses a real change in the public number, even
-- though truncation preserves the number of shots.
theorem lost_high_bit (words : Nat) (hs : List Hit) (q : Nat)
    (fits : ∀ w ∈ writes hs, w.1 / 32 < words) (inside : q / 32 < words) (high : 32 ≤ q)
    (set : (writes hs).reverse.find? (fun w => w.1 == q) = some (q,true)) :
    key words hs % 2^32 ≠ key words hs := by
  intro same
  have small := Nat.mod_lt (key words hs) (by decide : 0 < 2^32)
  rw [same] at small
  have bit := last_bit words hs q fits inside
  rw [set, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le small
    (Nat.pow_le_pow_right (by decide) high))] at bit
  contradiction

end MeasurementHistory
