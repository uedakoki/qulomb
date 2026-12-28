import Std
import NativeCuda
import PlanModel

namespace CudaSchedule

def policyForCuda (classify : G → PlanModel.Family) (g : G) : PlanModel.Family :=
  match classify g with
  | .eligible _ => .eligible NativeCuda.diagonalEligible
  | family => family

theorem no_diagonal_run (classify : G → PlanModel.Family) (source : List G) :
    ∀ block ∈ PlanModel.plan (policyForCuda classify) source, block.kind ≠ .diagonal := by
  cases source with
  | nil => simp [PlanModel.plan]
  | cons g gs =>
    rw [PlanModel.plan]
    intro b h
    rcases List.mem_cons.mp h with rfl | rest
    · simp only [PlanModel.next, policyForCuda]
      cases classify g with
      | eligible flag => simp [NativeCuda.diagonalEligible, PlanModel.contract]
      | outOfInventory => simp [PlanModel.contract]
      | notDiagonal single => cases single <;> simp [PlanModel.contract]
    · exact no_diagonal_run classify (PlanModel.next (policyForCuda classify) g gs).2 b rest
termination_by source.length
decreasing_by exact PlanModel.next_decreases (policyForCuda classify) g gs

-- One bank contains both planes. Physical disjointness and stream ordering are
-- premises at this seam, not consequences of treating a vector as one value.
structure Banks (S : Type) where
  current : S
  scratch : S

inductive Dispatch (G : Type)
  | inPlace (gate : G)
  | outOfPlace (gate : G)

def gateOf : Dispatch G → G
  | .inPlace g | .outOfPlace g => g

def step (act : S → G → Except E S) (b : Banks S) : Dispatch G → Except E (Banks S)
  | .inPlace g => (act b.current g).map fun result => ⟨result, b.scratch⟩
  | .outOfPlace g => (act b.current g).map fun result => ⟨result, b.current⟩

def run (act : S → G → Except E S) (b : Banks S) :
    List (Dispatch G) → Except E (Banks S)
  | [] => .ok b
  | d :: ds => (step act b d).bind fun next => run act next ds

def ideal (act : S → G → Except E S) (initial : S) :
    List G → Except E S
  | [] => .ok initial
  | g :: gs => (act initial g).bind fun next => ideal act next gs

theorem terminal (act : S → G → Except E S) (b : Banks S) (commands : List (Dispatch G)) :
    (run act b commands).map Banks.current = ideal act b.current (commands.map gateOf) := by
  induction commands generalizing b with
  | nil => rfl
  | cons d ds ih =>
    cases d with
    | inPlace g | outOfPlace g =>
      cases h : act b.current g <;>
        simp only [run, step, List.map_cons, gateOf, ideal, h, Except.map, Except.bind]
      all_goals first | rfl | exact ih _

theorem no_result_after_failure (act : S → G → Except E S) (b : Banks S)
    (d : Dispatch G) (ds : List (Dispatch G)) (failure : step act b d = .error e) :
    run act b (d :: ds) = .error e := by
  simp [run, failure, Except.bind]

-- A rotation run can cross several consecutive generic barriers. Its
-- in-place action leaves the scratch bank for the next out-of-place gate.
theorem in_place_prefix (act : S → G → Except E S) (b : Banks S)
    (gs : List G) (tail : List (Dispatch G)) :
    run act b (gs.map Dispatch.inPlace ++ tail) =
      (ideal act b.current gs).bind (fun x => run act ⟨x, b.scratch⟩ tail) := by
  induction gs generalizing b with
  | nil => rfl
  | cons g gs ih =>
    cases h : act b.current g with
    | error e => simp [run, ideal, step, h, Except.map, Except.bind]
    | ok x =>
      simp only [List.map_cons, List.cons_append, run, step, ideal, h, Except.map, Except.bind]
      exact ih ⟨x, b.scratch⟩

theorem rotation_prefix (act : S → G → Except E S) (b : Banks S)
    (first packed : G) (rest : List G) (tail : List (Dispatch G))
    (agreement : act b.current packed = ideal act b.current (first :: rest)) :
    run act b (.inPlace packed :: tail) =
      run act b ((first :: rest).map Dispatch.inPlace ++ tail) := by
  rw [in_place_prefix, ← agreement]
  cases h : act b.current packed <;> simp [run, step, h, Except.map, Except.bind]

theorem ideal_success (act : S → G → S) (initial : S) (gates : List G) :
    ideal (fun s g => (Except.ok (act s g) : Except Unit S)) initial gates =
      .ok (PlanModel.exactAction act gates initial) := by
  induction gates generalizing initial with
  | nil => rfl
  | cons g rest ih => exact ih (act initial g)

-- A per-block certificate can come from the already checked single-qubit,
-- permutation or generic unitary arithmetic. Do not assume that all such
-- certificates include real hardware rounding or the queued runtime semantics.
theorem scheduled_terminal (classify : G → PlanModel.Family) (source : List G)
    (lower : PlanModel.Block G → List (Dispatch H)) (original : S → G → S) (apply : S → H → S)
    (agreement : ∀ block value,
      (lower block).foldl (fun s d => apply s (gateOf d)) value =
        PlanModel.exactAction original block.payload value) (initial : Banks S) :
    (run (fun s g => (Except.ok (apply s g) : Except Unit S)) initial
      ((PlanModel.plan (policyForCuda classify) source).flatMap lower)).map Banks.current =
        .ok (PlanModel.exactAction original source initial.current) := by
  rw [terminal, ideal_success]
  simp only [PlanModel.exactAction, List.foldl_map, List.foldl_flatMap]
  have h := PlanModel.compose (PlanModel.plan (policyForCuda classify) source)
    original (fun s b => (lower b).foldl (fun v d => apply v (gateOf d)) s)
    (fun b s => agreement b s) initial.current
  rw [PlanModel.source_order] at h
  exact congrArg Except.ok h

-- The two plane owners start together, and native unitary launch swaps both.
abbrev Owner := Bool × Bool
def planeStep (outOfPlace : Bool) : Owner → Owner
  | (r, i) => (r ^^ outOfPlace, i ^^ outOfPlace)

def sourcePlaneStep (outOfPlace : Bool) (o : Owner) : Owner :=
  if outOfPlace then NativeCuda.afterUnitary o.1 o.2 else o

theorem source_owners (outOfPlace : Bool) (o : Owner) :
    sourcePlaneStep outOfPlace o = planeStep outOfPlace o := by
  cases outOfPlace <;> rcases o with ⟨r, i⟩ <;> cases r <;> cases i <;> decide

theorem same_bank (o : Owner) (swaps : List Bool) (aligned : o.1 = o.2) :
    let final := swaps.foldl (fun b s => sourcePlaneStep s b) o
    final.1 = final.2 := by
  induction swaps generalizing o with
  | nil => exact aligned
  | cons s rest ih =>
    apply ih
    change (sourcePlaneStep s o).1 = (sourcePlaneStep s o).2
    rw [source_owners]
    exact congrArg (fun x => x ^^ s) aligned

#print axioms no_diagonal_run
#print axioms terminal
#print axioms no_result_after_failure
#print axioms rotation_prefix
#print axioms scheduled_terminal
#print axioms same_bank

end CudaSchedule
