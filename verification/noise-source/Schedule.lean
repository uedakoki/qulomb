import Std
namespace Schedule

variable {G N : Type}

-- A resolved trace is in source order; omitted identity gates are not events.
-- The left injection is a retained gate, the right one an ordered channel application.
def lower (k : Nat) : List (G ⊕ N) → List G × List (Nat × N)
  | [] => ([], [])
  | .inl g :: rest =>
      let (gs, ns) := lower (k+1) rest
      (g :: gs, ns)
  | .inr n :: rest =>
      let (gs, ns) := lower k rest
      (gs, (k, n) :: ns)

theorem lower_ge (k : Nat) (t : List (G ⊕ N)) :
    ∀ p ∈ (lower k t).2, k ≤ p.1 := by
  induction t generalizing k with
  | nil => simp [lower]
  | cons x xs ih =>
    cases x with
    | inl g =>
      intro p hp
      exact Nat.le_trans (Nat.le_succ k) (ih (k + 1) p hp)
    | inr n =>
      intro p hp
      rcases List.mem_cons.mp hp with rfl | h
      · exact Nat.le_refl k
      · exact ih k p h

structure GateStep (G N : Type) where
  depth : List N
  retained : Option G
  gateNoise : List N
  intervals : List N

def source (tail : List N) : List (GateStep G N) → List (G ⊕ N)
  | [] => tail.map .inr
  | s :: ss => s.depth.map .inr ++ s.retained.toList.map .inl ++
      (s.gateNoise ++ s.intervals).map .inr ++ source tail ss

def native : List (GateStep G N) → List G
  | [] => []
  | s :: ss => s.retained.toList ++ native ss

-- The checked adapter success path supplies the definition of plan below.
-- GENERATED_PLAN

theorem pauli_filter (resolved configured : List Nat) :
    pauliTargets 1 resolved configured = resolved := by simp [pauliTargets]

theorem pauli_order (arity : Nat) (resolved configured : List Nat)
    (multi : 1 < arity) (explicit : configured ≠ []) :
    pauliTargets arity resolved configured = configured := by
  simp [pauliTargets,multi,explicit]

theorem prepend_channels (k : Nat) (ns : List N) (t : List (G ⊕ N)) :
    lower k (ns.map .inr ++ t) =
      ((lower k t).1, ns.map (Prod.mk k) ++ (lower k t).2) := by
  induction ns with
  | nil => simp
  | cons n ns ih => simp [lower, ih]

theorem placement (k : Nat) (tail : List N) (ss : List (GateStep G N)) :
    lower k (source tail ss) = (native ss, plan k tail ss) := by
  induction ss generalizing k with
  | nil =>
    simpa [lower,source,native,plan] using prepend_channels k tail ([] : List (G ⊕ N))
  | cons s ss ih =>
    cases h : s.retained <;>
      simp [source,native,plan,h,List.append_assoc,prepend_channels,lower,ih]

/-- info: 'Schedule.pauli_filter' depends on axioms: [propext] -/
#guard_msgs in
#print axioms pauli_filter
/-- info: 'Schedule.pauli_order' depends on axioms: [propext] -/
#guard_msgs in
#print axioms pauli_order
/-- info: 'Schedule.placement' depends on axioms: [propext] -/
#guard_msgs in
#print axioms placement
end Schedule
