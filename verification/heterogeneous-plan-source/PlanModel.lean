import Std

namespace PlanModel

inductive Kind
  | diagonal | fused | capabilityBarrier | inventoryBarrier | otherBarrier
  deriving DecidableEq, Repr

inductive Family
  | eligible (supported : Bool)
  | outOfInventory
  | notDiagonal (single : Bool)
  deriving DecidableEq

def contract : Family → Kind
  | .eligible true => .diagonal
  | .eligible false => .capabilityBarrier
  | .outOfInventory => .inventoryBarrier
  | .notDiagonal true => .fused
  | .notDiagonal false => .otherBarrier

structure Block (G : Type) where
  kind : Kind
  payload : List G
  deriving DecidableEq

def membership (policy : G → Family) (kind : Kind) (g : G) : Bool :=
  contract (policy g) == kind

-- One owner claims a maximal consecutive run; a barrier claims only itself.
def next (policy : G → Family) (g : G) (tail : List G) : Block G × List G :=
  match contract (policy g) with
  | .diagonal =>
    (⟨.diagonal, g :: tail.takeWhile (membership policy .diagonal)⟩,
      tail.dropWhile (membership policy .diagonal))
  | .fused =>
    (⟨.fused, g :: tail.takeWhile (membership policy .fused)⟩,
      tail.dropWhile (membership policy .fused))
  | k => (⟨k, [g]⟩, tail)

theorem next_partition (policy : G → Family) (g : G) (tail : List G) :
    (next policy g tail).1.payload ++ (next policy g tail).2 = g :: tail := by
  unfold next
  split <;> simp [List.takeWhile_append_dropWhile]

theorem next_nonempty (policy : G → Family) (g : G) (tail : List G) :
    (next policy g tail).1.payload ≠ [] := by
  unfold next
  split <;> simp

theorem next_decreases (policy : G → Family) (g : G) (tail : List G) :
    (next policy g tail).2.length < (g :: tail).length := by
  have total := congrArg List.length (next_partition policy g tail)
  have live := List.length_pos_iff.mpr (next_nonempty policy g tail)
  simp only [List.length_append] at total
  omega

theorem covers_run {test : G → Bool} {xs : List G} {g : G}
    (member : g ∈ xs.takeWhile test) : test g = true := by
  induction xs with
  | nil => simp at member
  | cons a as ih =>
    by_cases h : test a
    · rcases List.mem_cons.mp (by simpa [List.takeWhile_cons, h] using member) with rfl | tail
      · exact h
      · exact ih tail
    · simp [h] at member

theorem stops_before_barrier {test : G → Bool} {xs : List G} {g : G} {rest : List G}
    (cut : xs.dropWhile test = g :: rest) : test g = false := by
  induction xs with
  | nil => simp at cut
  | cons a as ih =>
    by_cases h : test a
    · exact ih (by simpa [List.dropWhile_cons,h] using cut)
    · simp [h] at cut
      simpa [← cut.1] using h

def plan (policy : G → Family) : List G → List (Block G)
  | [] => []
  | g :: gs => (next policy g gs).1 :: plan policy (next policy g gs).2
termination_by source => source.length
decreasing_by exact next_decreases policy g gs

theorem source_order (policy : G → Family) (source : List G) :
    (plan policy source).flatMap Block.payload = source := by
  cases source with
  | nil => simp [plan]
  | cons g gs =>
    rw [plan]
    simp only [List.flatMap_cons]
    rw [source_order policy (next policy g gs).2, next_partition]
termination_by source.length
decreasing_by exact next_decreases policy g gs

def exactAction (gate : S → G → S) (gates : List G) (state : S) : S :=
  gates.foldl gate state

theorem compose (blocks : List (Block G)) (gate : S → G → S) (dispatch : S → Block G → S)
    (implemented : ∀ b s, dispatch s b = exactAction gate b.payload s) (initial : S) :
    blocks.foldl dispatch initial = exactAction gate (blocks.flatMap Block.payload) initial := by
  induction blocks generalizing initial with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.foldl_cons, List.flatMap_cons, exactAction, List.foldl_append]
    rw [ih, implemented]
    rfl

inductive Preflight
  | circuit | width | initial | capability | extra | hostPlan
  deriving DecidableEq

def requirements : List Preflight :=
  [.circuit, .width, .initial, .capability, .extra, .hostPlan]

def firstError (check : Preflight → Option E) (steps : List Preflight) : Option E :=
  steps.findSome? check

-- Do not collapse the two optimized rounding paths into equality with
-- direct arithmetic. A local nonexpansion/error certificate for each route
-- gives its own sum under the shared exact operator.
theorem sum_error (distance : S → S → Rat) (triangle : ∀ a b c,
    distance a c ≤ distance a b + distance b c)
    (direct : G → S → S) (native : G → S → S) (budget : G → Rat)
    (contractive : ∀ g a b, distance (direct g a) (direct g b) ≤ distance a b)
    (localBound : ∀ g s, distance (native g s) (direct g s) ≤ budget g)
    (gates : List G) (approx ideal : S) :
    distance (gates.foldl (fun s g => native g s) approx)
      (gates.foldl (fun s g => direct g s) ideal) ≤
      distance approx ideal + (gates.map budget).sum := by
  induction gates generalizing approx ideal with
  | nil => simp <;> grind
  | cons g gs ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    have tail := ih (native g approx) (direct g ideal)
    have step := triangle (native g approx) (direct g approx) (direct g ideal)
    grind [localBound g approx, contractive g approx ideal]

end PlanModel
