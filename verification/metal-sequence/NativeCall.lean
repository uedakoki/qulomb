import NativeProjection

namespace NativeCall
open MetalEntry hiding build
open MetalAction hiding admit
open MetalPauliRotation GateCache.BuilderLifecycle
open GateCache.NativeBuilderLifecycle

-- Finite represented scalars after PyO3 extraction. Matrix validation and
-- allocation responses are local to the supplied operands, never a gate oracle.
inductive Error where
  | contiguous | label | pauliShape | controls | matrixShape | matrix | wires
  | outOfRange (q : Nat) | invalidCnot | invalidCz | invalidSwap | invalidToffoli
  | index | count | nonfinite | slot | length | bytes | allocation (requested : Nat)

abbrev Item := Except Error Source

def axis : String → Except Error Axis
  | "X" => .ok .x
  | "Y" => .ok .y
  | "Z" => .ok .z
  | _ => .error .label

def paired (qs : List Nat) (axes : List Axis) : Except Error Sites := do
  if qs.isEmpty || qs.length != axes.length || !decide qs.Nodup then throw .pauliShape
  return qs.zip axes

structure MatrixChecks where
  reserve : Nat → Bool → Nat → Bool
  round : Bool → Rat → Rat
  zero : ∀ w, round w 0 = 0
  negOne : ∀ w, round w (-1) = -1
  tolerance : ∀ w, let a := round w (1/100000); round w (a + round w (a * 1)) < 1

inductive Method where
  | named (q : Nat) (k : Named)
  | global (phi : Rat)
  | cnot (c q : Nat)
  | cz (c q : Nat)
  | swap (a b : Nat)
  | toffoli (a b q : Nat)
  | pauli (qs : List Nat) (labels : List String) (angle : Option Rat)
  | controlled (cs : List Nat) (q : Nat) (re im : List Rat)
  | dense (contiguous double : Bool) (qs : List Nat) (cells : List (Rat × Rat))

def planes (wide : Bool) (xs : List (Rat × Rat)) : Payload :=
  ⟨fun i => (xs.map Prod.fst)[i]?.getD 0, fun i => (xs.map Prod.snd)[i]?.getD 0, wide⟩

theorem cell (wide : Bool) (xs : List (Rat × Rat)) (i : Fin xs.length) :
    (planes wide xs).atCell i = xs[i] := by
  simp [planes,Payload.atCell]

-- Only scalar rounding is external. Use the same stored row-major cells.
def gramOK (m : MatrixChecks) (dim : Nat) (p : Payload) (i j : Nat) : Bool :=
  let r := m.round p.double
  let z := (List.range dim).foldl (fun acc row =>
    let (a,b) := p.atCell (row*dim+i)
    let (x,y) := p.atCell (row*dim+j)
    let (u,v) := gramTerm p.double r a b x y
    (r (acc.1 + u), r (acc.2 + v))) ((0,0) : Rat × Rat)
  let expected : Rat := if i = j then 1 else 0
  let a := r (1/100000)
  decide (|r (z.1 - expected)| ≤ r (a + r (a * expected)) ∧ |z.2| ≤ a)

def validMatrix (m : MatrixChecks) (dim : Nat) (p : Payload) :=
  (List.range dim).all fun i => (List.range dim).all (gramOK m dim p i)

def rangeCheck (n : Nat) (qs : List Nat) : Except Error Unit :=
  match qs.find? (· ≥ n) with
  | some q => .error (.outOfRange q)
  | none => .ok ()

def convert (m : MatrixChecks) (n pos : Nat) : Method → Item
  | .named q k => .ok (.named q (fromMethod k))
  | .global phi => .ok (.global phi)
  | .cnot c q => do
      rangeCheck n [c,q]
      if h : q ≠ c then .ok (.cnot c q h) else .error .invalidCnot
  | .cz c q => do
      rangeCheck n [c,q]
      if c = q then .error .invalidCz else .ok (.cz c q)
  | .swap a b => do
      rangeCheck n [a,b]
      if h : a ≠ b then .ok (.swap a b h) else .error .invalidSwap
  | .toffoli a b q => do
      rangeCheck n [a,b,q]
      if a = b then .error .invalidToffoli else if h : q ∉ [a,b] then .ok (.toffoli a b q h) else .error .invalidToffoli
  | .pauli qs labels angle => ((labels.mapM axis).bind (paired qs)).map fun xs =>
      angle.elim (.pauli xs) (.rotation xs)
  | .controlled cs q re im => do
      if re.length != 4 || im.length != 4 then throw .matrixShape
      if cs.isEmpty || !decide cs.Nodup then throw .controls
      if h : q ∉ cs then
        let xs := re.zip im
        if !validMatrix m 2 (planes true xs) then throw .matrix
        return .controlled cs q h (planes true xs).atCell
      else throw .controls
  | .dense contiguous wide qs xs =>
      let bytes := xs.length * (if wide then 8 else 4)
      let dim := 2^qs.length
      if !contiguous then .error .contiguous
      else if bytes ≥ 2^64 then .error .bytes
      else if !m.reserve pos false bytes then .error (.allocation bytes)
      else if !m.reserve pos true bytes then .error (.allocation bytes)
      else if live : qs ≠ [] then
        if nd : qs.Nodup then
          if dim*dim ≥ 2^64 || xs.length != dim*dim then .error .matrixShape
          else if !validMatrix m dim (planes wide xs) then .error .matrix
          else .ok (.unitary qs nd live (planes wide xs))
        else .error .matrixShape
      else .error .matrixShape

theorem named_fields (m : MatrixChecks) (n pos : Nat) (q : Nat) (k : Named) :
    convert m n pos (.named q k) = .ok (.named q k) := by cases k <;> rfl

-- Only the matching payload is populated by each native slot constructor.
abbrev Entry := Template Item (Nat × Sites)

def make (k : Rotation) (d : Nat × Sites) (value : Option Rat) : Item :=
  match value with
  | none => .error .slot
  | some v => .ok (match k with
    | .rx => .named d.1 (.Rx v)
    | .ry => .named d.1 (.Ry v)
    | .rz => .named d.1 (.Rz v)
    | .pauli => .rotation d.2 v)

inductive Stage where | registration (position : Nat) | binding

structure Host where
  n : Nat
  positive : 0 < n
  gateBytes : Nat
  reserve : Stage → Nat → Bool
  prepare : List Source → Except Error Unit
  copy : Source → Except Error Unit

def validate (n : Nat) (x : Item) : Except Error Unit := do
  let g ← x
  if ShotGate.circuitOK n g then .ok () else
    rangeCheck n (ShotGate.wires g)
    throw (match g with
      | .cz .. => .invalidCz
      | .toffoli .. => .invalidToffoli
      | _ => .wires)

def effectsAt (h : Host) (stage : Stage) : AppendEffects Item Error :=
  ⟨validate h.n,2^64-1,h.gateBytes,.length,.bytes,
   fun _ bytes => if h.reserve stage bytes then .ok () else .error (.allocation bytes)⟩

def effects (h : Host) := effectsAt h .binding

inductive ParamMethod where
  | fixed (source : GatePlan.Body) (index : Nat)
  | rx (q slot : Nat)
  | ry (q slot : Nat)
  | rz (q slot : Nat)
  | pauli (qs : List Nat) (labels : List String) (slot : Nat)

-- Static and Pauli entries use a temporary one-gate builder for validation.
-- Single rotations check the slot and target without reserving that builder.
def register (h : Host) (count : Nat) (entry : ParamMethod × Nat) : Except Error Entry :=
  match entry.1 with
  | .fixed src i => do
      let some g := src.gates[i]? | throw .index
      admit (effectsAt h (.registration entry.2)) (.ok g) []
      return .fixed (.ok g)
  | .pauli qs labels i => do
      let axes ← labels.mapM axis
      if i ≥ count then throw .slot
      let xs ← paired qs axes
      admit (effectsAt h (.registration entry.2)) (.ok (.rotation xs 0)) []
      return .rotation .pauli (0,xs) i
  | .rx q i => single .rx q i
  | .ry q i => single .ry q i
  | .rz q i => single .rz q i
where
  single (k : Rotation) (q i : Nat) : Except Error Entry := do
    if i ≥ count then throw .slot
    if q ≥ h.n then throw (.outOfRange q)
    return .rotation k (q,[]) i

def inputs (count : Nat) (vs : List (Option Rat)) : Except Error Unit := do
  if vs.length ≠ count then throw .count
  if vs.any Option.isNone then throw .nonfinite

def readSlot (vs : List (Option Rat)) (i : Nat) := vs[i]?.join

def materialize (vs : List (Option Rat)) (xs : List Entry) :=
  xs.map (instantiate make (readSlot vs))

-- Error-valued candidates are rejected at validate, before charging a push.
-- The temporary list contains only successful candidates on the build path.
def snapshot (h : Host) (xs : List Item) : Except Error GatePlan.Body := do
  let gs ← xs.mapM id
  let saved ← build h.prepare (fun g => (h.copy g).map fun _ => g) gs
  return ⟨h.n,h.positive,saved⟩

def native (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry) :
    Except Error GatePlan.Body := do
  inputs count vs
  let live ← bindLoop (effects h) make (readSlot vs) [] xs
  snapshot h live

def bindSnapshot (h : Host) (count : Nat) (methods : List ParamMethod)
    (vs : List (Option Rat)) :=
  (methods.zipIdx.mapM (register h count)).bind (native h count vs)

theorem first_registration (h : Host) (count : Nat) (front tail : List ParamMethod)
    (bad : ParamMethod) (e : Error) (vs : List (Option Rat)) (done : List Entry)
    (prior : front.zipIdx.mapM (register h count) = .ok done)
    (reject : register h count (bad,front.length) = .error e) :
    bindSnapshot h count (front ++ bad :: tail) vs = .error e := by
  unfold bindSnapshot
  rw [List.zipIdx_append,List.zipIdx_cons,Nat.zero_add,List.mapM_append,List.mapM_cons,prior,reject]
  rfl

theorem vector_first (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry)
    (bad : vs.length ≠ count ∨ vs.any Option.isNone = true) :
    native h count vs xs =
      .error (if vs.length ≠ count then .count else .nonfinite) := by
  by_cases len : vs.length = count
  · have invalid := bad.resolve_left (not_not.mpr len)
    simp only [native,inputs,len,invalid,ne_eq,not_true_eq_false,↓reduceIte]
    rfl
  · simp only [native,inputs,ite_eq_left len]
    rfl

def concrete (m : MatrixChecks) (n : Nat) (methods : List Method) : List Entry :=
  methods.zipIdx.map fun x => .fixed (convert m n x.2 x.1)

theorem concrete_order (m : MatrixChecks) (n : Nat) (methods : List Method) :
    materialize [] (concrete m n methods) = methods.zipIdx.map (fun x => convert m n x.2 x.1) := by
  simp [materialize,concrete,List.map_map,Function.comp_def,instantiate]

-- Eliminate the identity continuation of the existing rebound lemma.
theorem ordered (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry) :
    native h count vs xs = (inputs count vs).bind fun _ =>
      (checkAll (effects h) [] (materialize vs xs)).bind fun _ =>
        snapshot h (materialize vs xs) := by
  have b := rebound (effects h) make (readSlot vs) xs [] (fun _ => .ok ()) Except.ok
  have ident (gs : List Item) : build (E := Error) (fun _ => .ok ()) Except.ok gs = .ok gs :=
    built_keeps_owned_program _ _ _ rfl (fun _ _ => rfl)
  simp only [List.nil_append,ident] at b
  unfold native materialize
  cases inputs count vs with
  | error => rfl
  | ok =>
    cases l : bindLoop (effects h) make (readSlot vs) [] xs <;>
      cases c : checkAll (effects h) [] (xs.map (instantiate make (readSlot vs))) <;>
      simp [l,c,Except.bind,bind,ident] at b ⊢ <;> simp_all

theorem first_rejection (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry)
    (front tail : List Item) (bad : Item) (e : Error)
    (ok : inputs count vs = .ok ())
    (split : materialize vs xs = front ++ bad :: tail)
    (prior : checkAll (effects h) [] front = .ok ())
    (reject : admit (effects h) bad front = .error e) :
    native h count vs xs = .error e := by
  have walk (live pre : List Item) (pass : checkAll (effects h) live pre = .ok ()) :
      checkAll (effects h) live (pre ++ bad :: tail) =
        checkAll (effects h) (live ++ pre) (bad :: tail) := by
    induction pre generalizing live with
    | nil => simp
    | cons x rest ih =>
      simp only [List.cons_append,checkAll] at pass ⊢
      cases a : admit (effects h) x live <;> simp [a,Except.bind] at pass ⊢
      simpa [checkAll,Except.bind] using ih (live ++ [x]) pass
  rw [ordered,ok,split,walk [] front prior,List.nil_append,checkAll,reject]
  rfl

private theorem admitted (h : Host) (live xs : List Item)
    (ok : checkAll (effects h) live xs = .ok ()) :
    ∃ gs : List Source, xs = gs.map Except.ok ∧ ∀ g ∈ gs, ShotGate.circuitOK h.n g = true := by
  induction xs generalizing live with
  | nil => exact ⟨[],rfl,by simp⟩
  | cons x xs ih =>
    rw [checkAll] at ok
    cases a : admit (effects h) x live with
    | error => rw [a] at ok; contradiction
    | ok =>
      rw [a] at ok
      obtain ⟨gs,rfl,valid⟩ := ih (live ++ [x]) ok
      cases x with
      | error => contradiction
      | ok g =>
        have good : ShotGate.circuitOK h.n g = true := by
          by_contra bad
          cases r : rangeCheck h.n (ShotGate.wires g) <;>
            simp [admit,effects,effectsAt,validate,bad,bind,Except.bind,r] at a
        exact ⟨g :: gs,rfl,by simp only [List.forall_mem_cons]; exact ⟨good,valid⟩⟩

private theorem copied (h : Host) (gs : List Source) :
    snapshot h (gs.map Except.ok) = .ok body → body.gates = gs ∧ body.n = h.n := by
  have unwrap : (gs.map (Except.ok (ε := Error))).mapM id = .ok gs := by
    induction gs with
    | nil => rfl
    | cons g gs ih => rw [List.map_cons,List.mapM_cons,ih]; rfl
  unfold snapshot
  rw [unwrap]
  cases p : h.prepare gs with
  | error => simp [build,p,bind,Except.bind]
  | ok =>
    by_cases ok : ∀ g ∈ gs, h.copy g = .ok ()
    · have same := built_keeps_owned_program h.prepare (fun g => (h.copy g).map fun _ => g)
        gs p (fun g hg => by rw [ok g hg]; rfl)
      simp [same,bind,Except.bind,pure,Except.pure]
      rintro rfl; exact ⟨rfl,rfl⟩
    · have failed (ys : List Source) (bad : ¬ ∀ g ∈ ys, h.copy g = .ok ()) :
          ∃ e, HostSnapshot.copies (fun g => (h.copy g).map fun _ => g) ys = .error e := by
        induction ys with
        | nil => simp at bad
        | cons g ys ih =>
          cases c : h.copy g with
          | error e => exact ⟨e,by rw [HostSnapshot.copies,c]; rfl⟩
          | ok =>
            obtain ⟨e,he⟩ := ih (by simpa [c] using bad)
            exact ⟨e,by rw [HostSnapshot.copies,c,he]; rfl⟩
      obtain ⟨e,he⟩ := failed gs ok
      simp [build,p,GateCache.HostSnapshot.source_snapshot_order,he,bind,Except.bind]

private theorem sameBody (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry)
    (body : GatePlan.Body) (success : native h count vs xs = .ok body) :
    body.n = h.n ∧ materialize vs xs = body.gates.map Except.ok ∧
      ∀ g ∈ body.gates, ShotGate.circuitOK h.n g = true := by
  rw [ordered] at success
  cases v : inputs count vs <;> rw [v] at success
  · contradiction
  cases c : checkAll (effects h) [] (materialize vs xs) with
  | error => simp [Except.bind,c] at success
  | ok =>
    obtain ⟨gs,eq,good⟩ := admitted h [] _ c
    simp only [Except.bind,c] at success
    rw [eq] at success
    obtain ⟨gates,width⟩ := copied h gs success
    exact ⟨width,by rw [gates,eq],by rw [gates]; exact good⟩

theorem accepted (h : Host) (count : Nat) (vs : List (Option Rat)) (xs : List Entry)
    (body : GatePlan.Body) (success : native h count vs xs = .ok body)
    (a : Arithmetic) (abi : GatePlan.ABI) (q : GatePlan.Request body E) :
    body.n = h.n ∧ materialize vs xs = body.gates.map Except.ok ∧
    (∀ g ∈ body.gates, ShotGate.gateCheck .metal q.cast body.n g = true ∧
      ShotGate.gateCheck .cuda q.cast body.n g = ShotGate.coefficientsOK q.cast g ∧
      GatePlan.checkGate q false g = .ok ()) ∧
    (GatePlan.image a abi body q.key q.extra).code.targets =
      body.gates.flatMap (GatePlan.dense q.key) := by
  obtain ⟨width,eq,good⟩ := sameBody h count vs xs body success
  refine ⟨width,eq,?_,(GatePlan.resources a abi body q.key q.extra).1⟩
  intro g hg
  simp [ShotGate.gateCheck,GatePlan.checkGate,width,good g hg]

-- Read the slot at the same position in the freshly bound snapshot. Later
-- rebindings may use a different vector without changing the template.
theorem bound_position (h : Host) (count : Nat) (vs : List (Option Rat))
    (methods : List ParamMethod) (xs : List Entry) (body : GatePlan.Body)
    (registered : methods.zipIdx.mapM (register h count) = .ok xs)
    (success : bindSnapshot h count methods vs = .ok body)
    (i : Nat) (entry : Entry) (pos : xs[i]? = some entry) :
    ∃ g, body.gates[i]? = some g ∧ instantiate make (readSlot vs) entry = .ok g := by
  unfold bindSnapshot at success
  rw [registered] at success
  have result : native h count vs xs = .ok body := success
  obtain ⟨_,eq,_⟩ := sameBody h count vs xs body result
  have atIndex := congrArg (fun items => items[i]?) eq
  simp only [materialize,List.getElem?_map,pos,Option.map_some] at atIndex
  cases atGate : body.gates[i]? <;> simp [atGate] at atIndex ⊢
  exact atIndex

#print axioms first_registration
#print axioms vector_first
#print axioms named_fields
#print axioms cell
#print axioms concrete_order
#print axioms ordered
#print axioms first_rejection
#print axioms accepted
#print axioms bound_position
-- Equal byte counts can have different outcomes at each reached request.
private def probeHost (respond : Stage → Nat → Bool) : Host :=
  ⟨1,by decide,8,respond,fun _ => .error .length,fun _ => .error .index⟩

private def probeGate := ParamMethod.pauli [0] ["X"] 0

example : bindSnapshot (probeHost fun s _ => match s with
    | .registration _ => true | .binding => false) 1 [probeGate] [some 0] =
    .error (.allocation 8) := by rfl

example : bindSnapshot (probeHost fun s _ => match s with
    | .registration 0 => true | _ => false) 1 [probeGate,probeGate,.rx 1 2] [] =
    .error (.allocation 8) := by rfl

theorem wire_order (m : MatrixChecks) (pos : Nat) :
    convert m 1 pos (.cnot 1 1) = .error (.outOfRange 1) ∧
    convert m 1 pos (.cnot 0 0) = .error .invalidCnot := by constructor <;> rfl

theorem zero_matrix (m : MatrixChecks) (w : Bool) :
    validMatrix m 2 (planes w [(0,0),(0,0),(0,0),(0,0)]) = false := by
  have lim := m.tolerance w
  let z := planes w [(0,0),(0,0),(0,0),(0,0)]
  have first : gramOK m 2 z 0 0 = false := by
    cases w <;> simp [gramOK,z,planes,Payload.atCell,List.range_succ,gramTerm,
      m.zero,m.negOne,not_le.mpr (by simpa using lim)]
  change (List.range 2).all (fun i => (List.range 2).all (gramOK m 2 z i)) = false
  rw [show List.range 2 = [0,1] by rfl]
  simp [first]

#print axioms zero_matrix
#print axioms wire_order

theorem dense_checked (m : MatrixChecks) (n pos : Nat) (c w : Bool) (qs : List Nat)
    (xs : List (Rat × Rat)) (g : Source)
    (ok : convert m n pos (.dense c w qs xs) = .ok g) :
    validMatrix m (2^qs.length) (planes w xs) = true ∧
      ∃ nd live, g = .unitary qs nd live (planes w xs) := by
  simp only [convert] at ok
  repeat' first | contradiction | split at ok
  all_goals rename_i good
  all_goals exact ⟨by simpa using good,by assumption,by assumption,(Except.ok.inj ok).symm⟩

#print axioms dense_checked
end NativeCall
