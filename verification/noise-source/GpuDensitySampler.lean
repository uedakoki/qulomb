import ActualGpuSampler
import GpuDensityExact
import DensitySampler
import Schedule

namespace GpuDensitySampler
open DensityFactory ActualGpuSampler NativeDensityCell
open GpuDensityExecution (visit placedSpec place)

variable {F G N E P M : Type}
abbrev State F := Nat → F × F
abbrev Input32 := InitialPlanes Rat Rat

structure Circuit (G : Type) where
  n : Nat
  gates : List (Option G) -- none is GlobalPhase

structure Table (F : Type) where
  ops : Nat
  data : State F

abbrev App F := List Nat × Table F
abbrev Q G F (T : Type := Unit) := NativeRequest (Circuit G) Input32 (Table F) T

inductive Stage (G F : Type) (T : Type := Unit) where
  | setup (q : Q G F T)
  | channel (occurrence : Nat) (a : App F)
  | pass (boundary : Nat) (g : G) (offset : Nat)
  | conjugate (boundary : Nat) (second : Bool)
  | outputs | diagonal | reduction | sync | scalarRead | diagonalRead

inductive Fault (N : Type) where
  | native (lane : Lane) (reason : N)
  | cudaTrace | cudaProbability | metalContract

-- F includes nonfinite values. Successful transport preserves each stored cell.
-- Gate kernels and the trace reduction are leaves, not arbitrary final states.
structure Machine (G F N : Type) (T : Type := Unit) where
  zero : F
  one : F
  cast : Rat → F
  add : F → F → F
  sub : F → F → F
  mul : F → F → F
  neg : F → F
  widen : F → Option Rat
  pass : G → Nat → State F → State F
  trace : State F → Option Rat
  status : Stage G F T → Except N Unit

def initialCell (m : Machine G F N T) (d : Nat) (s : Input32) (i : Nat) : F × F :=
  let r := i / d
  let c := i % d
  match s with
  | .f32 re im | .f64 re im =>
    let a := m.cast (re[r]?.getD 0)
    let b := m.cast (im[r]?.getD 0)
    let u := m.cast (re[c]?.getD 0)
    let v := m.cast (im[c]?.getD 0)
    (m.add (m.mul a u) (m.mul b v), m.sub (m.mul b u) (m.mul a v))
  | .zero => (if r = 0 ∧ c = 0 then m.one else m.zero, m.zero)
  | .basis k => (if r = k ∧ c = k then m.one else m.zero, m.zero)

def write (m : Machine G F N T) (d : Nat) (ρ : State F) (a : App F) : State F :=
  fun i => ((effects d (2^a.1.length) a.2.ops i a.1 m.zero m.add m.sub m.mul ρ a.2.data).map
    Prod.snd).getD (ρ i)

abbrev Cursor F := Nat × State F

abbrev Transfer F := F × F → F × F → F × F

def channel (select : Transfer F) (m : Machine G F N T) (d : Nat)
    (s : Except N (Cursor F)) (a : App F) : Except N (Cursor F) := do
  let (j,ρ) ← s
  m.status (.channel j a)
  let next := write m d ρ a
  return (j+1, fun i => select (ρ i) (next i))

def gate (m : Machine G F N T) (c : Circuit G) (axes : Nat × Nat)
    (b : Nat) (s : Except N (Cursor F)) : Except N (Cursor F) := do
  let (j,ρ) ← s
  let some (some g) := c.gates[b]? | return (j,ρ)
  let pass := fun second offset x => do
    m.status (.pass b g offset)
    let y := m.pass g offset x
    m.status (.conjugate b second)
    pure (fun i => ((y i).1, m.neg (y i).2))
  return (j, ← pass true axes.2 (← pass false axes.1 ρ))

def beginState (m : Machine G F N T) (q : Q G F T) :=
  (m.status (.setup q)).map fun _ => ((0 : Nat), initialCell m (2^q.circuit.n) q.state)

def execute (l : Lane) (m : Machine G F N T) (q : Q G F T) :=
  (scan (gate m q.circuit (offsets q.circuit.n l))
    (channel (fun x y => commit x y l) m (2^q.circuit.n)) q.circuit.gates.length
    q.applications (beginState m q)).map Prod.snd

def evolution (m : Machine G F N T) (q : Q G F T) (groups : List (List (App F))) :=
  (placedSpec (gate m q.circuit (q.circuit.n,0))
    (channel (fun _ next => next) m (2^q.circuit.n)) groups 0 (beginState m q)).map Prod.snd

theorem ordered_pair (l : Lane) (x y : F × F) : commit x y l = y := by
  cases l <;> rfl

theorem scheduled (l : Lane) (m : Machine G F N T) (q : Q G F T)
    (groups : List (List (App F))) (size : groups.length = q.circuit.gates.length + 1)
    (queue : q.applications = place 0 groups) :
    execute l m q = evolution m q groups := by
  have shape (xs : List (List (App F))) (b : Nat) (ys : List (Nat × App F))
      (s : Except N (Cursor F)) (g : Nat → Except N (Cursor F) → Except N (Cursor F))
      (k : Except N (Cursor F) → App F → Except N (Cursor F)) :
      visit g k (List.replicate xs.length []) b ys s = visit g k xs b ys s := by
    induction xs generalizing b ys s with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.length_cons, List.replicate_succ, visit, ih]
      cases xs <;> simp
  have axes : offsets q.circuit.n l = (q.circuit.n,0) := by cases l <;> rfl
  simp only [execute, scan, ordered_pair, axes, queue, ← size, shape,
    GpuDensityExecution.placement_refines, evolution]

-- Read the real component from the final pair for each active basis lane.
def read (l : Lane) (d : Nat) (ρ : State F) :=
  (List.range d).map fun i => ((diagonalRead d i (fun j => plane (ρ j) l)).map Prod.snd).getD (ρ i).1

def born (d : Nat) (ρ : State F) := (List.range d).map fun i => (ρ (i*d+i)).1

theorem basis_order (l : Lane) (d : Nat) (ρ : State F) : read l d ρ = born d ρ := by
  apply List.map_congr_left
  intro i hi
  rw [(GpuDensityLayout.source_diagonal_observable d i (List.mem_range.mp hi)
    (fun j => plane (ρ j) l)).2.2.2]
  cases l <;> rfl

def finish (l : Lane) (m : Machine G F N) (ρ : State F) (cells : List F) :
    Except (Fault N) Frame := do
  (GpuDensityExecution.run (fun _ stage => m.status stage) ()
    [.outputs, .diagonal, .reduction, .sync, .scalarRead]).mapError (Fault.native l)
  let t := m.trace ρ
  if traceGuard l && t.isNone then .error .cudaTrace
  (m.status .diagonalRead).mapError (Fault.native l)
  let some xs := cells.mapM m.widen | .error (match l with
    | .metal => .metalContract | .cuda => .cudaProbability)
  -- Samplers discard trace, including a nonfinite Metal scalar.
  return ⟨some xs, [], t.getD 0⟩

structure Host (E : Type) where
  shape : E
  negative : E
  mass : E
  sum64 : List Rat → Option Rat
  round64 : Rat → Rat
  draw : List Rat → Nat → Except E (List Nat)

def total (h : Host E) (c : Circuit G) (p : Precision) (xs : List Rat) : Except E Rat := do
  if xs.length != 2^c.n then .error h.shape
  if xs.any (· < 0) then .error h.negative
  let some t := h.sum64 xs | .error h.mass
  let tol := h.round64 (tolerance p)
  if |h.round64 (t-1)| ≤ h.round64 (tol+tol) then return t else .error h.mass

def divide64 (h : Host E) (xs : List Rat) (t : Rat) :=
  (TerminalPayload.normalize xs t).map h.round64

def normalize (h : Host E) (c : Circuit G) (p : Precision) (xs : List Rat) :=
  (total h c p xs).map (divide64 h xs)

abbrev Hooks G P M F E N := Leaves (Circuit G) Input32 P M Input32 (Table F) Unit E (Fault N) (State F)
abbrev Req G P := Request (Circuit G) Input32 P Unit

def device : Lane → Device | .metal => .metal | .cuda => .cuda

def attach (l : Lane) (machines : Lane → Machine G F N) (h : Host E)
    (a : Hooks G P M F E N) :=
  { a with
    metal := fun q => (execute .metal (machines .metal) q).mapError (Fault.native .metal)
    cuda := fun q => (execute .cuda (machines .cuda) q).mapError (Fault.native .cuda)
    finish := fun q ρ => finish l (machines l) ρ (read l (2^q.circuit.n) ρ)
    normalize := normalize h, draw := h.draw }

def publish (r : Req G P) (shots : Nat) (h : Host E) (a : Hooks G P M F E N)
    (result : Except (Fault N) Frame) : Except E Public := do
  let frame ← result.mapError a.publicError
  let some xs := frame.probabilities | .error a.missing
  let t ← total h r.circuit .f32 xs
  let ps := divide64 h xs t
  match r.mode with
  | .ideal => return .ideal ((TerminalPayload.sparseRows 0 ps).map
      (fun row => (row.1,row.2 * (shots : Rat))))
  | _ => return .standard (TerminalPayload.sparseRows 0 (← h.draw ps shots))

theorem public_sampler (l : Lane) (machines : Lane → Machine G F N) (h : Host E)
    (r : Req G P) (shots : Nat) (a : Hooks G P M F E N) (limit : Option Nat)
    (apps : List (Placement (Table F))) (lookup : P → M) (owners : List (App F))
    (positive : 0 < shots) (dev : r.device = device l)
    (mode : r.mode = .standard ∨ r.mode = .ideal) (prec : r.precision = .f32)
    (quota : a.quota r = .ok ()) (material : a.materialize r = .ok lookup)
    (prep : a.prepare r (initial r.input) (materialized r.placements lookup) =
      .ok ((initial r.input).getD .zero,limit))
    (copies : (materialized r.placements lookup).mapM (fun row =>
      (a.copy row.2.2).map (row.2.1, ·)) = .ok owners)
    (ordered : (materialized r.placements lookup).mapM (fun (b,qs,k) =>
      (a.copy k).map (b,qs, ·)) = .ok apps)
    (valid : a.validate (native r ((initial r.input).getD .zero) apps limit) = .ok ())
    (sorted : apps.Pairwise (fun x y => x.1 ≤ y.1))
    (within : ∀ x ∈ apps, x.1 ≤ r.circuit.gates.length) :
    let q : Q G F := ⟨r.circuit,.f32,(initial r.input).getD .zero,apps,true,[],limit⟩
    ∃ groups, groups.length = r.circuit.gates.length+1 ∧ place 0 groups = apps ∧
      run r shots (attach l machines h a) =
        publish r shots h a (((evolution (machines l) q groups).mapError (Fault.native l)).bind
          (fun ρ => finish l (machines l) ρ (born (2^r.circuit.n) ρ))) := by
  obtain ⟨groups,size,queue⟩ := GpuDensityExecution.place_complete
    (r.circuit.gates.length+1) 0 apps sorted (fun x hx => ⟨Nat.zero_le _, by have := within x hx; omega⟩)
  refine ⟨groups,size,queue,?_⟩
  rw [same_call r shots (attach l machines h a) _ lookup owners apps limit
    (.inl positive) quota material prep copies ordered valid]
  let q : Q G F := ⟨r.circuit,.f32,(initial r.input).getD .zero,apps,true,[],limit⟩
  have order := scheduled l (machines l) q groups size queue.symm
  have tail (result : Except (Fault N) Frame) :
      (match result with
       | .error n => Except.error (a.publicError n)
       | .ok f => deliver r shots f a.missing (normalize h) a.weighted h.draw) =
        publish r shots h a result := by
    cases result with
    | error => rfl
    | ok f =>
      rcases mode with hm | hm <;>
        cases hp : f.probabilities <;>
        simp [deliver, publish, hm, hp, prec, normalize, Except.mapError, Except.map,
          Bind.bind, Except.bind, pure, Except.pure] <;> rename_i xs <;> cases total h r.circuit .f32 xs <;> rfl
  rw [← order]
  cases l <;> rcases mode with hm | hm <;>
    simp only [attach, dev, device, hm, prec, basis_order, q] <;> rw [← tail] <;> split <;> rename_i _ heq <;> rw [heq]


-- Once a callback fails, subsequent groups cannot publish a partial state.
theorem stopped (m : Machine G F N) (c : Circuit G) (groups : List (List (App F)))
    (b : Nat) (e : N) :
    placedSpec (gate m c (c.n,0)) (channel (fun _ next => next) m (2^c.n))
      groups b (.error e) = .error e := by
  have skip (xs : List (App F)) :
      xs.foldl (channel (fun _ next => next) m (2^c.n)) (.error e) = .error e := by
    induction xs with
    | nil => rfl
    | cons _ _ ih => exact ih
  induction groups generalizing b with
  | nil => rfl
  | cons xs rest ih =>
    rw [placedSpec, skip]
    split
    · rfl
    · exact ih (b+1)

theorem requested_band : tolerance .f32 = 1 / 100000 := rfl

theorem first_stage (l : Lane) (m : Machine G F N) (ρ : State F) (xs : List F)
    (before after : List (Stage G F)) (failed : Stage G F) (e : N)
    (order : [.outputs, .diagonal, .reduction, .sync, .scalarRead] = before ++ failed :: after)
    (ok : GpuDensityExecution.run (fun _ stage => m.status stage) () before = .ok ())
    (bad : m.status failed = .error e) :
    finish l m ρ xs = .error (.native l e) := by
  unfold finish
  rw [order, GpuDensityExecution.first_observed_error (fun _ stage => m.status stage)
    () () before after failed e ok bad]
  rfl

theorem after_scalar (m : Machine G F N) (ρ : State F) (xs : List F)
    (ok : GpuDensityExecution.run (fun _ stage => m.status stage) ()
      [.outputs, .diagonal, .reduction, .sync, .scalarRead] = .ok ()) :
    (m.trace ρ = none → finish .cuda m ρ xs = .error .cudaTrace) ∧
    (∀ e, m.status .diagonalRead = .error e →
      finish .metal m ρ xs = .error (.native .metal e) ∧
      ((m.trace ρ).isSome → finish .cuda m ρ xs = .error (.native .cuda e))) ∧
    (m.status .diagonalRead = .ok () → xs.mapM m.widen = none →
      finish .metal m ρ xs = .error .metalContract ∧
      ((m.trace ρ).isSome → finish .cuda m ρ xs = .error .cudaProbability)) := by
  cases ht : m.trace ρ <;> cases hd : m.status .diagonalRead <;> cases hw : xs.mapM m.widen <;>
    simp [finish, ok, traceGuard, ht, hd, hw, Except.mapError, Bind.bind, Except.bind, pure, Except.pure]

theorem no_publication (r : Req G P) (shots : Nat) (h : Host E) (a : Hooks G P M F E N)
    (e : Fault N) (f : Frame) (xs : List Rat) (bad : E)
    (payload : f.probabilities = some xs) (refusal : total h r.circuit .f32 xs = .error bad) :
    publish r shots h a (.error e) = .error (a.publicError e) ∧
    publish r shots h a (.ok f) = .error bad := by
  exact ⟨rfl, by simp [publish, payload, refusal, Except.mapError, Bind.bind, Except.bind]⟩

theorem normalized (l : Lane) (h : Host E) (c : Circuit G) (ρ : State F) (widen : F → Option Rat)
    (xs : List Rat) (decoded : (born (2^c.n) ρ).mapM widen = some xs)
    (t : Rat) (accepted : total h c .f32 xs = .ok t) (positive : 0 < t)
    (p q : Fin xs.length → Rat) (mass : Rat) (nonneg : ∀ i, 0 ≤ q i)
    (unit : ∑ i, q i = 1) (scale : ∀ i, p i = mass * q i) :
    (read l (2^c.n) ρ).mapM widen = some xs ∧
    ∃ ps, normalize h c .f32 xs = .ok ps ∧
      let x := fun i : Fin xs.length => xs.get i
      let y := fun i : Fin xs.length => (ps[i.val]?).getD 0
      t * (∑ i, |y i - q i|) ≤ (∑ i, |t * y i - x i|) +
        2 * (∑ i, |x i - p i|) + |t - ∑ i, x i| := by
  refine ⟨by rwa [basis_order], divide64 h xs t, by simp [normalize, accepted, Except.map], ?_⟩
  exact NoiseDensitySampler.normalized_l1 Finset.univ p q _ _ (M := mass)
    (fun i _ => nonneg i) unit (fun i _ => scale i) positive le_rfl le_rfl le_rfl

-- A local exact instance of the same committed write, with arbitrary Kraus rank.
theorem committed_cell {R : Type} [Lean.Grind.CommSemiring R] (star : R → R)
    (re im : R → ℚ) (zeroRe : re 0 = 0) (zeroIm : im 0 = 0)
    (addRe : ∀ a b, re (a+b) = re a + re b) (addIm : ∀ a b, im (a+b) = im a + im b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (starRe : ∀ a, re (star a) = re a) (starIm : ∀ a, im (star a) = -im a)
    (n i ops : Nat) (targets : List Nat) (state payload : Nat → R)
    (active : i < (2^n)*(2^n)) (l : Lane) (m : Machine G Rat N T)
    (z : m.zero = 0) (ha : m.add = (·+·)) (hs : m.sub = (·-·)) (hm : m.mul = (·*·)) :
    let d := 2^n
    let dim := 2^targets.length
    let matrix := fun op r c => payload (op * (dim*dim) + r*dim + c)
    let block := fun r c => state (replaceBits (i/d) r targets * d + replaceBits (i%d) c targets)
    let val := Kraus.channel (List.range dim) star ((List.range ops).map matrix) block
      (extractBits (i/d) targets) (extractBits (i%d) targets)
    let pair := fun x => (re x,im x)
    let ρ := pair ∘ state
    commit (ρ i) (write m d ρ (targets,⟨ops,pair ∘ payload⟩) i) l = pair val := by
  have cell := GpuDensityExact.source_exact_cell star re im zeroRe zeroIm addRe addIm
    mulRe mulIm starRe starIm n i ops targets state payload active
  simp only [ordered_pair, write, z, ha, hs, hm, Function.comp_def, cell]
  rfl

namespace Witness
-- H on both axes, moving the two factors of 1/√2 to the second pass.
def hadamard (_ : Unit) (offset : Nat) (ρ : State Rat) : State Rat := fun i =>
  let bit := 2^offset
  let base := i &&& bit
  let x := ρ (i-base)
  let y := ρ (i-base+bit)
  let sign : Rat := if base = 0 then 1 else -1
  let scale : Rat := if offset = 0 then 2 else 1
  ((x.1 + sign*y.1)/scale, (x.2 + sign*y.2)/scale)

def machine : Machine Unit Rat Unit where
  zero := 0
  one := 1
  cast := id
  add := (·+·)
  sub := (·-·)
  mul := (·*·)
  neg := Neg.neg
  widen := some
  pass := hadamard
  trace ρ := some ((ρ 0).1 + (ρ 3).1)
  status _ := .ok ()

def phase : App Rat := ([0], ⟨1,fun i => if i = 0 then (1,0) else if i = 3 then (0,1) else (0,0)⟩)
def steps : List (Schedule.GateStep (Option Unit) (App Rat)) :=
  let h := Schedule.GateStep.mk [] (some (some ())) [] []
  let identity := Schedule.GateStep.mk [] none [phase] []
  [h,identity,identity,h]

def request : Q Unit Rat :=
  ⟨⟨1,Schedule.native steps⟩,.f32,.zero,Schedule.plan 0 [] steps,true,[],none⟩

example : request.applications = [(1,phase),(1,phase)] := rfl

def ideal (l : Lane) : Option (Rat × List (Nat × Rat)) := do
  let ρ ← (execute l machine request).toOption
  let f ← (finish l machine ρ (read l 2 ρ)).toOption
  let h : Host Unit := ⟨(),(),(),fun xs => some xs.sum,id,fun _ _ => .error ()⟩
  let r : Req Unit Unit := ⟨request.circuit,device l,.f32,.circuit,[],[],none,.ideal⟩
  let .ideal rows ← (deliver r 16 f () (normalize h) (fun _ _ _ => .error ()) h.draw).toOption
    | none
  return (f.trace,rows)

#eval ideal .metal
#eval ideal .cuda
set_option maxRecDepth 4096 in
theorem ideal16 : ideal .cuda = some (1,[(1,16)]) := by decide +kernel
end Witness

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``public_sampler, ``committed_cell, ``stopped, ``first_stage, ``after_scalar, ``no_publication,
      ``normalized, ``Witness.ideal16] do
    let extra := (← Lean.collectAxioms name).filter (!allowed.contains ·)
    if !extra.isEmpty then Lean.throwError m!"{name}: unexpected axioms {extra.toList}"

#print axioms public_sampler
#print axioms committed_cell
#print axioms normalized
end GpuDensitySampler
