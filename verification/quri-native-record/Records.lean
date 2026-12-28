namespace NativeRecord
open QuriReverse

-- Scalars are the exact values at the f64 boundary, encoded by their bits.
abbrev Wire := String × List Nat × List Nat × List Nat × List Nat × List (Nat × Nat)

structure Matrix where
  targets : List Nat
  re : List Nat
  im : List Nat
  same : re.length = im.length

theorem planes (m : Matrix) : (m.re.zip m.im).unzip = (m.re, m.im) :=
  List.unzip_zip m.same

inductive Axis where
  | X | Y | Z

def axis : Axis → Nat
  | .X => 1
  | .Y => 2
  | .Z => 3

-- INSERT RUST PROJECTION

def expected : Gate → Wire
  | .X t => ("X", [t], [], [], [], [])
  | .Y t => ("Y", [t], [], [], [], [])
  | .Z t => ("Z", [t], [], [], [], [])
  | .H t => ("H", [t], [], [], [], [])
  | .S t => ("S", [t], [], [], [], [])
  | .Sdag t => ("Sdag", [t], [], [], [], [])
  | .T t => ("T", [t], [], [], [], [])
  | .Tdag t => ("Tdag", [t], [], [], [], [])
  | .SqrtX t => ("SqrtX", [t], [], [], [], [])
  | .SqrtXdag t => ("SqrtXdag", [t], [], [], [], [])
  | .SqrtY t => ("SqrtY", [t], [], [], [], [])
  | .SqrtYdag t => ("SqrtYdag", [t], [], [], [], [])
  | .Rx t a => ("RX", [t], [], [a], [], [])
  | .Ry t a => ("RY", [t], [], [a], [], [])
  | .Rz t a => ("RZ", [t], [], [a], [], [])
  | .U1 t l => ("U1", [t], [], [l], [], [])
  | .U2 t p l => ("U2", [t], [], [p,l], [], [])
  | .U3 t a p l => ("U3", [t], [], [a,p,l], [], [])
  | .GlobalPhase p => ("GlobalPhase", [], [], [p], [], [])
  | .Cnot c t => ("CNOT", [t], [c], [], [], [])
  | .Cz c t => ("CZ", [t], [c], [], [], [])
  | .Toffoli a b t => ("TOFFOLI", [t], [a,b], [], [], [])
  | .Swap a b => ("SWAP", [a,b], [], [], [], [])
  | .Pauli ts ps => ("Pauli", ts, [], [], ps.map axis, [])
  | .PauliRotation ts ps a => ("PauliRotation", ts, [], [a], ps.map axis, [])
  | .UnitaryMatrix m => ("UnitaryMatrix", m.targets, [], [], [], m.re.zip m.im)
  | .MultiControlled cs t m => ("MultiControlled", [t], cs, [], [], m.re.zip m.im)
  | .Measurement _ _ => ("Measurement", [], [], [], [], [])

theorem projection (g : Gate) : rust g = expected g := by
  cases g <;> rfl

-- A source entry can itself be none. It still consumes one slot.
def source {S : Type} (g : Gate) (entry : Option S) : Option (Option S) :=
  match g with
  | .MultiControlled _ _ _ => some entry
  | _ => none

theorem metadata {S : Type} (gs : List (Gate × Option S)) :
    gs.filterMap (fun (g, hint) => if (rust g).1 = "MultiControlled" then some hint else none) =
    gs.filterMap (fun (g, hint) => source g hint) := by
  congr 1
  funext ⟨g, hint⟩
  cases g <;> rfl

abbrev Builder := Nat × Nat × List Gate

-- Successful push mutates only the gate buffer.
def push (b : Builder) (g : Gate) : Builder := (b.1, b.2.1, b.2.2 ++ [g])

theorem appended (b : Builder) (gs : List Gate) :
    gs.foldl push b = (b.1, b.2.1, b.2.2 ++ gs) := by
  induction gs generalizing b with
  | nil => simp
  | cons g tail ih => rw [List.foldl_cons, ih]; simp [push]

def snapshot (q c : Nat) (gs : List Gate) :=
  let b := gs.foldl push (q, c, [])
  (b.1, b.2.1, b.2.2.map rust)

theorem handoff (q c : Nat) (gs : List Gate) :
    snapshot q c gs = (q, c, gs.map expected) := by
  simp [snapshot, appended, funext projection]

theorem exported {N M P A : Type} [DecidableEq M]
    (readWire : Wire → Record N M P) (a : Actions N M P A) (s : State A)
    (q c q' c' : Nat) (gs : List Gate) (ops : List (Operation N M P))
    (ok : exportCircuit q c ((snapshot q c gs).2.2.map readWire) = .ok (q', c', ops)) :
    (q', c') = (q, c) ∧ ops.length = gs.length ∧
    ops.foldl (converted a) s = (gs.map (readWire ∘ expected)).foldl (original a) s := by
  rw [handoff] at ok
  obtain ⟨hq,hc,_,count,action⟩ := roundtrip a _ _ _ _ _ _ s ok
  exact ⟨by rw [hq, hc], by simpa using count, by simpa using action⟩

end NativeRecord
