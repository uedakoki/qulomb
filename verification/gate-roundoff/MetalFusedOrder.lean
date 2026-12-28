import MetalFusedCommit
import ActualMetalFusedOrder
import Lean.Util.CollectAxioms

namespace MetalFusedOrder
open MetalSchedule FusedMetal.Wide

variable {D H E : Type} [DecidableEq H]

-- In the model a bank label denotes a *pair* of live handles. Its stored
-- value is both planes. Physical non-overlap and settled reads are premises.
structure Snapshot (H : Type) where
  banks : Banks H
  store : H → State

def Snapshot.live (s : Snapshot H) : State := s.store s.banks.active

private def publish (s : Snapshot H) (next : Banks H) (dst : H) (y : State) :
    Snapshot H := ⟨next, fun bank => if bank = dst then y else s.store bank⟩

structure Leaves (D H E : Type) where
  single : D → H → State → Except E State
  fused : List D → H → H → State → Except E State

-- Rust slice::chunks(k+1), including the unpadded final chunk.
def groups (k : Nat) (xs : List D) : List (List D) :=
  match xs with
  | [] => []
  | d :: ds => (d :: ds.take k) :: groups k (ds.drop k)
termination_by xs.length
decreasing_by simp; omega

theorem groups_flatten (k : Nat) (xs : List D) : (groups k xs).flatten = xs := by
  cases xs with
  | nil => rw [groups]; rfl
  | cons d ds =>
    rw [groups, List.flatten_cons, groups_flatten k (ds.drop k)]
    simp [List.take_append_drop]
termination_by xs.length
decreasing_by simp; omega

theorem groups_legal (k : Nat) (xs : List D) :
    ∀ chunk ∈ groups k xs, 0 < chunk.length ∧ chunk.length ≤ k+1 := by
  cases xs with
  | nil => simp [groups]
  | cons d ds =>
    rw [groups]
    intro chunk member
    rcases List.mem_cons.mp member with rfl | next
    · have bound := List.length_take_le k ds
      simp only [List.length_cons]
      omega
    · exact groups_legal k (ds.drop k) chunk next
termination_by xs.length
decreasing_by simp; omega

def borrowedChunks (descriptors : List D) :=
  groups (ActualMetalFusedOrder.width - 1) descriptors

-- A full launch consumes exactly four original descriptors. A shorter
-- suffix is one launch, not just some partition with the correct flatten.
def fourSchedule : List D → List (List D)
  | a :: b :: c :: d :: rest => [a, b, c, d] :: fourSchedule rest
  | [] => []
  | tail => [tail]

theorem actual_four_schedule (descriptors : List D) :
    borrowedChunks descriptors = fourSchedule descriptors := by
  have width : ActualMetalFusedOrder.width = 4 := by decide
  simp only [borrowedChunks, width]
  rcases descriptors with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, rest⟩⟩⟩⟩
  · rw [groups]; rfl
  · rw [groups]; simp [groups]; rfl
  · rw [groups]; simp [groups]; rfl
  · rw [groups]; simp [groups]; rfl
  · rw [groups]
    change [a, b, c, d] :: borrowedChunks rest = [a, b, c, d] :: fourSchedule rest
    rw [actual_four_schedule rest]
termination_by descriptors.length
decreasing_by simp; omega

-- A singleton runs in place on the active pair. A fused launch passes that
-- pair and the distinct scratch pair and uses the existing commit gate.
def attempt (leaf : Leaves D H E) (s : Snapshot H) : List D → Except E (Snapshot H)
  | [] => .ok s
  | [d] =>
    let src := ActualMetalFusedOrder.inputBank s.banks
    (leaf.single d src (s.store src)).map fun y => publish s s.banks src y
  | a :: b :: rest =>
    let src := ActualMetalFusedOrder.inputBank s.banks
    let dst := s.banks.fused
    let bank := ((advance (s.banks, s.banks) .fused).1)
    (MetalFusedRoundoff.commit s.banks (leaf.fused (a :: b :: rest) src dst (s.store src))).map
      (fun committed => publish s bank committed.1.1 committed.2)

def execute (leaf : Leaves D H E) (s : Snapshot H) (descriptors : List D) :
    Except E (Snapshot H) :=
  tryStages s ((borrowedChunks descriptors).map (fun chunk st => attempt leaf st chunk))

-- The reference operates on the whole local chunk and an independently chosen
-- value, without consulting the source's bank selection or publication rule.
def Admitted (leaf : Leaves D H E) (action : List D → State → Except E State) :=
  (∀ b d x, leaf.single d (b : Banks H).active x = action [d] x) ∧
  (∀ b a d rest x, rest.length ≤ 2 → leaf.fused (a :: d :: rest) (b : Banks H).active b.fused x =
    action (a :: d :: rest) x)

theorem attempt_matches (leaf : Leaves D H E) (action : List D → State → Except E State)
    (admitted : Admitted leaf action) (s : Snapshot H) (chunk : List D) (nonempty : chunk ≠ [])
    (width : chunk.length ≤ 4) :
    (attempt leaf s chunk).map Snapshot.live = action chunk s.live := by
  rcases chunk with _ | ⟨a, _ | ⟨b, rest⟩⟩
  · exact (nonempty rfl).elim
  · have ref := admitted.1 s.banks a s.live
    simp only [attempt, ActualMetalFusedOrder.inputBank, Snapshot.live] at ref ⊢
    rw [ref]
    cases result : action [a] (s.store s.banks.active) <;>
      simp [publish, Snapshot.live, Except.map]
  · have ref := admitted.2 s.banks a b rest s.live (by simp at width; omega)
    simp only [attempt, ActualMetalFusedOrder.inputBank, Snapshot.live] at ref ⊢
    rw [ref]
    cases result : action (a :: b :: rest) (s.store s.banks.active) <;>
      simp [MetalFusedRoundoff.commit, publish, Snapshot.live, Except.map]

theorem execute_chunks (leaf : Leaves D H E) (action : List D → State → Except E State)
    (admitted : Admitted leaf action) (s : Snapshot H) (chunks : List (List D))
    (legal : ∀ chunk ∈ chunks, chunk ≠ [] ∧ chunk.length ≤ 4) :
    (tryStages s (chunks.map (fun chunk st => attempt leaf st chunk))).map Snapshot.live =
      tryStages s.live (chunks.map action) := by
  induction chunks generalizing s with
  | nil => rfl
  | cons chunk rest ih =>
    have step := attempt_matches leaf action admitted s chunk (legal chunk (by simp)).1 (legal chunk (by simp)).2
    simp only [List.map_cons, tryStages]
    cases result : attempt leaf s chunk with
    | error cause =>
      simp only [result, Except.map] at step
      rw [← step]
      rfl
    | ok out =>
      simp only [result, Except.map] at step
      rw [← step]
      exact ih out (fun tail mem => legal tail (List.mem_cons_of_mem _ mem))

theorem executes_original_chunks (leaf : Leaves D H E) (action : List D → State → Except E State)
    (admitted : Admitted leaf action) (s : Snapshot H) (descriptors : List D) :
    (execute leaf s descriptors).map Snapshot.live =
      tryStages s.live ((fourSchedule descriptors).map action) := by
  rw [← actual_four_schedule descriptors]
  unfold execute borrowedChunks
  apply execute_chunks leaf action admitted
  intro chunk mem
  have legal := groups_legal (ActualMetalFusedOrder.width - 1) descriptors chunk mem
  change 0 < chunk.length ∧ chunk.length ≤ 4 at legal
  exact ⟨fun empty => by simp [empty] at legal, legal.2⟩

private theorem successful_stages (apply : State → D → State) (x : State)
    (chunks : List (List D)) :
    tryStages x (chunks.map (fun chunk value => Except.ok (chunk.foldl apply value))) =
      (.ok (staged apply x chunks) : Except E State) := by
  induction chunks generalizing x with
  | nil => rfl
  | cons chunk rest ih => exact ih (chunk.foldl apply x)

-- With the *exact* local matrix action, the same public payload is the
-- original descriptor fold. This corollary is not an assertion that
-- independently rounded leaves compose without additional numerical error.
theorem original_descriptor_value (leaf : Leaves D H E) (apply : State → D → State)
    (admitted : Admitted leaf (fun chunk x => .ok (chunk.foldl apply x)))
    (s : Snapshot H) (descriptors : List D) :
    (execute leaf s descriptors).map Snapshot.live = .ok (descriptors.foldl apply s.live) := by
  rw [executes_original_chunks leaf _ admitted, successful_stages,
    checked_chunk_composition, ← actual_four_schedule descriptors, borrowedChunks, groups_flatten]

-- A known successful prefix reaches exactly the state given to the first
-- failing descriptor group, and the suffix cannot publish any result.
theorem first_launch_error (leaf : Leaves D H E) (action : List D → State → Except E State)
    (admitted : Admitted leaf action) (s : Snapshot H) (descriptors : List D)
    (before after : List (List D)) (failed : List D) (split : fourSchedule descriptors = before ++ failed :: after)
    (reached : State) (cause : E) (good : tryStages s.live (before.map action) = .ok reached)
    (bad : action failed reached = .error cause) :
    execute leaf s descriptors = .error cause := by
  have routed := executes_original_chunks leaf action admitted s descriptors
  rw [split, List.map_append, List.map_cons,
    terminal_error s.live reached (before.map action) (after.map action)
      cause (action failed) good bad] at routed
  cases final : execute leaf s descriptors <;> simp_all [Except.map]

-- The normal gate consumes the endpoints; checking their names would
-- allow a theorem that kept the bank labels but lost its returned payload.
example (leaf : Leaves D H E) (apply : State → D → State)
    (admitted : Admitted leaf (fun chunk x => .ok (chunk.foldl apply x)))
    (s : Snapshot H) (descriptors : List D) :
    (execute leaf s descriptors).map Snapshot.live = .ok (descriptors.foldl apply s.live) :=
  original_descriptor_value leaf apply admitted s descriptors

example (leaf : Leaves D H E) (action : List D → State → Except E State)
    (admitted : Admitted leaf action) (s : Snapshot H) (descriptors : List D)
    (before after : List (List D)) (failed : List D)
    (split : fourSchedule descriptors = before ++ failed :: after)
    (reached : State) (cause : E) (good : tryStages s.live (before.map action) = .ok reached)
    (bad : action failed reached = .error cause) :
    execute leaf s descriptors = .error cause :=
  first_launch_error leaf action admitted s descriptors before after failed split reached cause good bad

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for theoremName in [``original_descriptor_value, ``first_launch_error] do
    let extra := (← Lean.collectAxioms theoremName).filter (fun use => !allowed.contains use)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in {theoremName}: {extra.toList}"

end MetalFusedOrder
