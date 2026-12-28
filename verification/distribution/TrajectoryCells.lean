import TrajectoryBatch
import GpuTrajectoryAction

namespace DistributionRows
open TrajectoryBatch
open QuriTrajectoryBridge (Application)
variable {n : Nat} {E : Type}

-- The scalar ports receive operands, never a completed row or a key.
structure Scalar (E : Type) where
  add : ℚ → ℚ → ℚ
  sub : ℚ → ℚ → ℚ
  mul : ℚ → ℚ → ℚ
  inverse : ℚ → Except E ℚ

def extend (v : V n ℚ) (j : Nat) := if h : j < n then v ⟨j,h⟩ else (0,0)

def coefficient (d : Nat) (k : Nat → Nat → ℚ × ℚ) (off : Nat) := k (off/d) (off%d)

def scratch (p : Scalar E) (qs : List Nat) (k : Nat → Nat → ℚ × ℚ) (v : V n ℚ) : V n ℚ := fun i =>
  let d := 2^qs.length
  ((NativeTrajectory.effect n d i qs 0 p.add p.sub p.mul (extend v)
    (coefficient d k)).getD (0,(0,0))).2

variable (p : Scalar E) (norm : Site → Option Nat → V n ℚ → Except E ℚ) (apps : Nat → Application ℚ)

-- Some j names preview j. None is a separate Metal remeasurement.
def preview (site : Site) (v : V n ℚ) :=
  let app := apps site.op
  app.operators.zipIdx.mapM fun (k,j) => norm site (some j) (scratch p app.targets k v)

abbrev Command (n : Nat) := TrajectorySpec.Matrix n ℚ ⊕ Application ℚ

open GpuDensityExecution (visit drain)

def appendGate (r : Request n ℚ) (i : Nat) (xs : List (Command n)) :=
  xs ++ (r.gates[i]?.map Sum.inl).toList

def appendApp (xs : List (Command n)) (app : Application ℚ) := xs ++ [.inr app]

-- Keep the unembedded payload through the same boundary scan, including repeats.
def commands (r : Request n ℚ) (xs : List (Application ℚ)) :=
  visit (appendGate r) appendApp (List.replicate (r.gates.length + 1) []) 0
    (((List.range r.count).filterMap fun i => xs[i]?).map fun app => (app.boundary,app)) []

-- Select the gate by occurrence. The ideal matrix is not a device descriptor.
abbrev GatePort (n : Nat) (E : Type) := Site → V n ℚ → Except E (V n ℚ)

def attach (gate : GatePort n E) (calls : Actions n ℚ E) : Actions n ℚ E :=
  {calls with gate := fun site _ v => gate site v}

-- Count gates only. Application boundaries and the mixed measurement
-- descriptor ordinal are different coordinate systems.
def ordinal (pre : List (Command n)) := (pre.filterMap Sum.getLeft?).length

variable {G : Type} (gates : List G) (matrix : G → TrajectorySpec.Matrix n ℚ)
  (initial : Option (V n ℚ)) (xs : List (Application ℚ))

def snapshot : Request n ℚ := ⟨initial,gates.map matrix,xs.length⟩

def atSite (site : Site) :=
  let tape := commands (snapshot gates matrix initial xs) xs
  gates[ordinal (tape.take site.op)]?

def dispatchAt (launch : Site → G → V n ℚ → Except E (V n ℚ)) (fault : Site → E) :
    GatePort n E := fun site v =>
  match atSite gates matrix initial xs site with
  | none => .error (fault site)
  | some g => launch site g v

theorem gate_order (r : TrajectoryBatch.Request n ℚ) (xs : List (Application ℚ)) :
    (commands r xs).filterMap Sum.getLeft? = r.gates := by
  have group (ys : List (Application ℚ)) (s : List (Command n)) :
      (ys.foldl appendApp s).filterMap Sum.getLeft? = s.filterMap Sum.getLeft? := by
    induction ys generalizing s with
    | nil => rfl
    | cons y ys ih => simp [List.foldl_cons,ih,appendApp]
  have scan (rows : List (List (Application ℚ))) (i : Nat)
      (q : List (Nat × Application ℚ)) (s : List (Command n))
      (len : rows.length + i = r.gates.length + 1) :
      (visit (appendGate r) appendApp rows i q s).filterMap Sum.getLeft? =
        s.filterMap Sum.getLeft? ++ r.gates.drop i := by
    induction rows generalizing i q s with
    | nil =>
      simp only [List.length_nil] at len
      simp [visit,List.drop_eq_nil_of_le (show r.gates.length ≤ i by omega)]
    | cons row rest ih =>
      simp only [List.length_cons] at len
      simp only [visit]
      split
      next empty =>
        have e := List.isEmpty_iff.mp empty
        subst rest
        simp only [List.length_nil] at len
        rw [group,List.drop_eq_nil_of_le (by omega),List.append_nil]
      next more =>
        have nonempty : 0 < rest.length := List.length_pos_iff.mpr
          (fun h => more (by simp [h]))
        have lt : i < r.gates.length := by omega
        rw [ih _ _ _ (by omega),List.drop_eq_getElem_cons lt]
        simp only [appendGate,List.getElem?_eq_getElem lt,Option.map_some,Option.toList_some,
          List.filterMap_append,group]
        simp
  simpa [commands] using scan (List.replicate (r.gates.length + 1) []) 0
    (((List.range r.count).filterMap fun i => xs[i]?).map fun app => (app.boundary,app)) [] (by simp)

theorem selected (pre tail : List (Command n)) (m : TrajectorySpec.Matrix n ℚ)
    (pos : commands (snapshot gates matrix initial xs) xs = pre ++ .inl m :: tail)
    (shot : Nat) :
    ∃ g, gates[ordinal pre]? = some g ∧ matrix g = m ∧
      atSite gates matrix initial xs ⟨shot,pre.length⟩ = some g := by
  have order := gate_order (snapshot gates matrix initial xs) xs
  rw [pos,List.filterMap_append,List.filterMap_cons] at order
  have atGate := congrArg (fun gs => gs[ordinal pre]?) order.symm
  simp [snapshot,ordinal] at atGate
  obtain ⟨g,h,eq⟩ := atGate
  exact ⟨g,h,eq,by simp [atSite,pos,ordinal,h]⟩

#print axioms gate_order
#print axioms selected
end DistributionRows
