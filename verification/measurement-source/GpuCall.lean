import GateSource
import MeasurementHistory

namespace GpuCall
open MixedSeed GpuMixedReplay GpuMeasurementReplay GpuAdjacentConditional
open GpuShotTrajectory (Backend)
open MeasurementHistory (Hit history key store)
open ShotHistogram

-- Keep the actual gate as an argument, not just its arity or an independently
-- chosen post-state. Each request uses one ordered snapshot and one backend.
abbrev Instruction (G : Type) := Sum G MeasurementOp
abbrev Launch (G : Type) := Backend → G → Layout → Planes → Except Unit Planes

variable (arity : G → Option Nat) (launch : Launch G)

def arguments (b : Backend) (k : Option Nat) (p : Planes) : Planes :=
  match b, k with
  | .metal, none => metalPair p
  | .cuda, _ => cudaPair p
  | .metal, some _ => metalUnitaryPair p

theorem same_planes (b : Backend) (k : Option Nat) (p : Planes) :
    arguments b k p = p := by
  cases b <;> cases k <;> rfl

def lower (b : Backend) : Instruction G → Op
  | .inl g => .gate (arity g) (fun l p => launch b g l (arguments b (arity g) p))
  | .inr m => .measure m

-- An execution witness in original circuit order. The occurrence index is
-- advanced by measurements only. A gate does not touch classical storage.
inductive Path (r : Request) (b : Backend) (s : Nat) :
    Nat → Planes → List (Instruction G) → Planes → List Hit → Prop where
  | done : Path r b s i p [] p []
  | gate (call : launch b g (layout r b s) p = .ok q)
      (tail : Path r b s i q rest out hits) :
      Path r b s i p (.inl g :: rest) out hits
  | measure (m : MeasurementOp) (basis : Nat) (factor : BitVec 32 → BitVec 32)
      (pick : choose true r (layout r b s) (cut r b s i) m p m.d.1 = .ok (basis, factor))
      (tail : let pos := position (layout r b s)
              let project := fun plane => collapsePlane factor plane m.d.1
                (Measurement.pack basis m.d.1) pos.base pos.stateLen
              Path r b s (i+1) (project p.1, project p.2) rest out hits) :
      Path r b s i p (.inr m :: rest) out ((basis,m.d) :: hits)

theorem reached (r : Request) (b : Backend) (s i : Nat) (p : Planes)
    (code : List (Instruction G)) (out : Planes) (hits : List Hit)
    (ok : history (position (layout r b s)) p
      (schedule r b s i (code.map (lower arity launch b))) = .ok (out, hits)) :
    Path launch r b s i p code out hits := by
  induction code generalizing i p hits with
  | nil => cases ok; exact .done
  | cons cmd rest ih =>
    cases cmd with
    | inl g =>
      simp only [List.map_cons, lower, schedule, history, Bind.bind, same_planes] at ok
      cases call : launch b g (layout r b s) p <;> rw [call] at ok
      · contradiction
      exact .gate call (ih _ _ _ ok)
    | inr m =>
      simp only [List.map_cons, lower, schedule, history, Bind.bind, counter_source] at ok
      cases pick : choose true r (layout r b s) (cut r b s i) m p m.d.1 <;> rw [pick] at ok
      · contradiction
      rename_i answer
      obtain ⟨basis, factor⟩ := answer
      simp only [Except.bind, Pure.pure, Except.pure] at ok
      split at ok
      · contradiction
      next pair he =>
        obtain ⟨final, tail⟩ := pair
        cases ok
        exact .measure m basis factor pick (ih _ _ _ he)

private theorem complete (row : Nat → Except Unit LocalRow) (xs : List Nat) (ws : List Register)
    (ok : xs.mapM (fun s => (row s).map Prod.snd) = .ok ws) :
    ∀ s ∈ xs, ∃ result, row s = .ok result := by
  induction xs generalizing ws with
  | nil => simp
  | cons x xs ih =>
    rw [List.mapM_cons] at ok
    cases h : row x <;> rw [h] at ok
    · contradiction
    cases t : xs.mapM (fun s => (row s).map Prod.snd) <;> rw [t] at ok
    · contradiction
    intro s mem
    rcases List.mem_cons.mp mem with eq | later
    · subst s; exact ⟨_, h⟩
    · exact ih _ t s later

-- Success of the actual publication supplies every history, including
-- the last one. No list of selected indices is presumed.
theorem published (h : Host) (r : Request) (code : List (Instruction G))
    (shots : r.shots ≤ 2^32)
    (indices : (code.map (lower arity launch h.backend)).countP measured ≤ 2^32)
    (result : Counts)
    (ok : publicCounts h r (code.map (lower arity launch h.backend)) = some (.ok result)) :
    h.check = .ok [] ∧ h.codes.length = r.shots ∧
    ∃ hs : Nat → List Hit,
      (∀ s < r.shots, ∃ final,
        Path launch r h.backend s 0 (start r (layout r h.backend s)).read.1 code final (hs s) ∧
        actualRow r h.backend (code.map (lower arity launch h.backend)) s =
          .ok (final, store (List.replicate r.words 0) (hs s))) ∧
      let keys := (List.range r.shots).map fun s => key r.words (hs s)
      result = aggregate keys ∧ (result.map Prod.snd).sum = r.shots ∧
      ∀ k, lookup k result = (keys.filter (· = k)).length := by
  let ops := code.map (lower arity launch h.backend)
  change publicCounts h r ops = _ at ok
  have raw := ok
  unfold publicCounts at raw
  cases checked : h.check <;> rw [checked] at raw
  · cases raw
  rename_i returned
  have empty : returned = [] := by
    cases h <;> simp only [Host.check, GpuShotPublication.metalPublish,
      GpuShotPublication.cudaPublish, GpuShotPublication.publish] at checked <;>
      split at checked <;> cases checked <;> rfl
  subst returned
  dsimp only at raw
  split at raw
  next covered =>
    cases done : rows (actualRow r h.backend ops) r.shots <;> rw [done] at raw
    · contradiction
    let hs := fun s => (MeasurementHistory.observed r h.backend ops s).toOption.getD []
    have success (s : Nat) (valid : s < r.shots) :
        ∃ final, MeasurementHistory.trace r h.backend ops s = .ok (final, hs s) := by
      obtain ⟨_, row⟩ := complete _ _ _ done s (List.mem_range.mpr valid)
      rw [MeasurementHistory.traced_row] at row
      cases tr : MeasurementHistory.trace r h.backend ops s <;> rw [tr] at row
      · contradiction
      rename_i reachedPair
      exact ⟨reachedPair.1, by simp [hs, MeasurementHistory.observed, tr, Except.map, Except.toOption]⟩
    have observed (s : Nat) (valid : s < r.shots) :
        MeasurementHistory.observed r h.backend ops s = .ok (hs s) := by
      obtain ⟨_, tr⟩ := success s valid
      rw [MeasurementHistory.observed, tr]; rfl
    obtain ⟨counts, total, perKey⟩ :=
      MeasurementHistory.history_counts h r ops shots indices checked covered hs observed
    rw [ok] at counts
    cases counts
    refine ⟨rfl, covered, hs, ?_, rfl, total, perKey⟩
    intro s valid
    obtain ⟨final, tr⟩ := success s valid
    refine ⟨final, reached arity launch r h.backend s 0 _ code final _ ?_, ?_⟩
    · unfold MeasurementHistory.trace at tr
      rw [← same_schedule] at tr
      exact tr
    change actualRow r h.backend ops s = _
    rw [MeasurementHistory.traced_row, tr]
    rfl
  · contradiction

-- Host.check uses the ordered Metal stages or the first failing CUDA shot.
-- Missing evidence (none) must never be turned into a typed device error.
theorem refused (h : Host) (r : Request) (code : List (Instruction G))
    (e : GpuShotPublication.ErrorView) :
    publicCounts h r (code.map (lower arity launch h.backend)) = some (.error e) ↔
      h.check = .error e := by
  unfold publicCounts
  cases h.check with
  | error => simp
  | ok => simp [Option.map_eq_some_iff]

#print axioms published
end GpuCall
