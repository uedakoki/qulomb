import Std

namespace QuriReverse

-- N is a complete named payload. M includes ordered targets and controls.
-- P is the evaluated complex scalar. A match is a candidate named matrix,
-- or none if no candidate was found by the upstream catalog search.
inductive Record (N M P : Type) where
  | named (payload : N)
  | dense (matrix : M)
  | controlled (matrix : M) (candidate : Option M)
  | phase (scalar : P)
  | measurement

inductive Operation (N M P : Type) where
  | named (payload : N)
  | dense (matrix : M)
  | controlled (matrix : M)
  | scalarOnZero (diagonal : P × P)

inductive Fault where
  | measurement | unrepresentable

variable {N M P : Type}

def encode [DecidableEq M] : Record N M P → Except Fault (Operation N M P)
  | .named g => .ok (.named g)
  | .dense m => .ok (.dense m)
  | .phase z => .ok (.scalarOnZero (z,z))
  | .measurement => .error .measurement
  | .controlled m candidate =>
    match candidate with
    | some n => if n = m then .ok (.controlled n) else .error .unrepresentable
    | none => .error .unrepresentable

def exportCircuit [DecidableEq M] (q c : Nat) (gs : List (Record N M P)) :=
  (gs.mapM encode).map fun ops => (q,c,ops)

-- A state is indexed by the remaining basis bits and the bit on qubit zero.
-- This is a positive-width model. The two diagonal entries act independently.
abbrev State (A : Type) := Nat → Bool → A

structure Actions (N M P A : Type) where
  named : N → State A → State A
  dense : M → State A → State A
  controlled : M → State A → State A
  mul : P → A → A

variable {A : Type} (a : Actions N M P A)

def original (s : State A) : Record N M P → State A
  | .named g => a.named g s
  | .dense m => a.dense m s
  | .controlled m _ => a.controlled m s
  | .phase z => fun i b => a.mul z (s i b)
  | .measurement => s  -- unreachable after a successful export

def converted (s : State A) : Operation N M P → State A
  | .named g => a.named g s
  | .dense m => a.dense m s
  | .controlled m => a.controlled m s
  | .scalarOnZero d => fun i b => a.mul (if b then d.2 else d.1) (s i b)

variable [DecidableEq M]

theorem step (r : Record N M P) (op : Operation N M P) (s : State A)
    (ok : encode r = .ok op) : converted a s op = original a s r := by
  cases r with
  | controlled m candidate =>
    cases candidate with
    | none => simp [encode] at ok
    | some n => by_cases h : n = m <;> simp [encode, h] at ok
                subst op; rfl
  | phase z =>
    simp [encode] at ok
    subst op
    funext i b
    cases b <;> rfl
  | _ => simp [encode] at ok <;> subst op <;> rfl

-- Widths passed to the ordinary builder after successful integer normalization.
def builderWidths (q : Nat) (c : Option Nat) : Nat × Nat :=
  (q, c.getD 0)

theorem missing_classical (q : Nat) : builderWidths q none = (q, 0) := rfl

theorem roundtrip (q c q' c' : Nat) (gs : List (Record N M P))
    (ops : List (Operation N M P)) (s : State A)
    (ok : exportCircuit q c gs = .ok (q',c',ops)) :
    q' = q ∧ c' = c ∧ builderWidths q' (some c') = (q, c) ∧
      ops.length = gs.length ∧
      ops.foldl (converted a) s = gs.foldl (original a) s := by
  unfold exportCircuit at ok
  cases walk : gs.mapM encode with
  | error e => simp [walk, Except.map] at ok
  | ok xs =>
    simp [walk, Except.map] at ok
    rcases ok with ⟨rfl,rfl,rfl⟩
    refine ⟨rfl,rfl,rfl,?_⟩
    clear q c
    induction gs generalizing xs s with
    | nil => cases walk; simp
    | cons g rest ih =>
      rw [List.mapM_cons] at walk
      cases h : encode g <;> cases t : rest.mapM encode <;>
        simp [h, t, bind, Except.bind, pure, Except.pure] at walk
      subst xs
      simp [step a _ _ s h, (ih (original a s g) _ t).1, (ih (original a s g) _ t).2]

-- Project build(), _circuit_snapshot and the two public register properties.
def snapshotWidths (stored : Nat × Nat) : Nat × Nat := (stored.1, stored.2)

theorem snapshot_widths {Builder : Type}
    (widths : Builder → Nat × Nat) (append : Builder → Operation N M P → Builder)
    (stable : ∀ b op, widths (append b op) = widths b)
    (initial : Builder) (q c q' c' : Nat) (gs : List (Record N M P))
    (ops : List (Operation N M P)) (s : State A)
    (ok : exportCircuit q c gs = .ok (q',c',ops))
    (init : widths initial = builderWidths q' (some c')) :
    snapshotWidths (widths (ops.foldl append initial)) = (q, c) ∧
      ops.foldl (converted a) s = gs.foldl (original a) s := by
  obtain ⟨_, _, regs, _, action⟩ := roundtrip a q c q' c' gs ops s ok
  have keep (xs : List (Operation N M P)) (b : Builder) :
      widths (xs.foldl append b) = widths b := by
    induction xs generalizing b with
    | nil => rfl
    | cons op rest ih => exact (ih (append b op)).trans (stable b op)
  rw [keep, init, regs]
  exact ⟨rfl, action⟩

theorem rejected (m : M) (candidate : Option M) :
    encode (N := N) (P := P) (.controlled m candidate) = .error .unrepresentable ↔
      candidate ≠ some m := by
  cases candidate with
  | none => simp [encode]
  | some n => by_cases h : n = m <;> simp [encode, h]

theorem first_failure (before tail : List (Record N M P)) (g : Record N M P)
    (q c : Nat) (done : List (Operation N M P)) (e : Fault)
    (ok : before.mapM encode = .ok done) (bad : encode g = .error e) :
    exportCircuit q c (before ++ g :: tail) = .error e := by
  unfold exportCircuit
  rw [List.mapM_append, List.mapM_cons, ok, bad]
  rfl

end QuriReverse
