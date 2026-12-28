import DensityCpuLink

namespace DensityExamples
open DensityFactory DensityJoin GpuDensityEstimate GpuDensitySampler

def hooks (error : N) : Leaves G Input32 K K Input32 K T Unit N M where
  quota := fun _ => .ok ()
  materialize := fun _ => .ok id
  prepare := fun r _ _ => .ok (.zero,r.limit.map (· - 3))
  copy := Except.ok
  validate := fun _ => .ok ()
  cpu := fun _ => .error error
  metal := fun _ => .error error
  cuda := fun _ => .error error
  finish := fun _ _ => .error error
  publicError := fun _ => ()
  missing := ()
  normalize := fun _ _ _ => .error ()
  weighted := fun _ _ _ => .error ()
  draw := fun _ _ => .error ()

def x : Word 1 := ⟨[(.x,0)],by simp [PreparedGpuAction.admitted]⟩
def z : Word 1 := ⟨[(.z,0)],by simp [PreparedGpuAction.admitted]⟩

-- One handle for every request. Its logical contents follow the issued writes.
def blank : Effects (Word 1) Unit Unit where
  allocate := fun _ _ => .ok ()
  launch := fun _ _ _ => .ok ()
  fence := fun _ => .ok ()
  read := fun _ _ _ _ => .error ()
  leaf := fun _ _ _ => 0
  finite := fun _ _ => true

def store (l : ActualGpuEstimate.Lane) :=
  {blank with read := fun ρ _ plan _ => .ok (plan.map fun (p : Option (Word 1) × Nat) => cell (pauli 1) (masked l blank) ρ p.1)}

theorem visible (l : ActualGpuEstimate.Lane) : Visible (pauli 1) (masked l (store l)) := by
  intro ρ ts h done xs _ _ _ ok
  cases Except.ok.inj ok
  constructor
  · simp [ActualGpuEstimate.writes]
  · intro j t atJ
    rw [List.getElem?_map, atJ]
    rfl

def readTerms (ts : List (Word 1)) :=
  let ρ : Matrix := fun i j => if i = 0 ∧ j = 0 then (1,0) else (0,0)
  (finish .cuda (masked .cuda (store .cuda)) ρ ts).toOption.map (·.expectations)

#guard readTerms [x] == some [0] && readTerms [z] == some [1]
#guard readTerms [x,z] == some [0,1] && readTerms [z,x] == some [1,0]

-- Replaying the X slot for a Z launch violates visibility even at equal size.
def stale := {store .cuda with
  read := fun ρ h _ n => (store .cuda).read ρ h (ActualGpuEstimate.writes [x]) n}

example : ¬ Visible (pauli 1) (masked .cuda stale) := by
  intro ok
  let ρ : Matrix := fun i j => if i = 0 ∧ j = 0 then (1,0) else (0,0)
  have bad := (ok ρ [z] () [(),()] [(1,true),(0,true)] rfl rfl rfl (by decide +kernel)).2
    1 (some z) rfl
  revert bad
  decide +kernel

def machine : Machine Unit Rat Unit (Word 1) where
  zero := 0
  one := 1
  cast := id
  add := (·+·)
  sub := (·-·)
  mul := (·*·)
  neg := Neg.neg
  widen := some
  pass := fun _ _ => id
  trace := fun _ => none
  status
    | .setup q => if q.limit == some 7 then .ok () else .error ()
    | _ => .ok ()

def terminal : Request (Circuit Unit) Input32 (Table Rat) (Word 1) :=
  let flip : Table Rat := ⟨1,fun i => if i = 1 ∨ i = 2 then (1,0) else (0,0)⟩
  ⟨⟨1,[]⟩,.cuda,.f32,.circuit,[(0,[0],flip)],[(some z,(1,0))],some 10,.estimate⟩

-- Even arbitrary successful or failing copies cannot erase the application.
example (copy : Table Rat → Except Unit (Table Rat)) :
    (materialized terminal.placements id).mapM (fun (b,qs,k) =>
      (copy k).map (b,qs, ·)) ≠ .ok [] := by
  simp only [terminal, materialized, List.map_cons, List.map_nil, List.mapM_cons]
  generalize copy _ = result
  cases result <;> simp [Except.map, Bind.bind, Except.bind, List.mapM_nil, Pure.pure, Except.pure]

def score (alter : Q Unit Rat (Word 1) → Q Unit Rat (Word 1)) : Option Rat :=
  let a := attachEstimate .cuda (fun _ => machine) (store .cuda) (hooks .malformed)
  match run terminal 0 {a with cuda := fun q => a.cuda (alter q)} with
  | .ok (.estimate value _) => some value.1
  | _ => none

#guard score id == some (-1)
#guard score (fun q => {q with applications := []}) == some 1
#guard score (fun q => {q with limit := terminal.limit}) == none

section CPU
open CpuDensitySampler
open CpuDensityEstimateRun (Z Channel)

def cpu : Cpu Unit Channel Z Unit where
  star := id
  pair := fun _ _ => 0
  real := fun _ => none
  unitary := fun _ _ => 0
  kraus := fun _ _ _ => []
  validate := fun _ => .ok ()
  support := fun _ => .ok ()
  resources := fun _ => .ok ()
  initErr := fun _ _ _ _ => 0
  check := fun _ _ _ => .ok ()
  residual := fun _ _ _ _ _ => 0
  dead := fun m _ => m
  trace := Example.cpu.trace
  traceError := ()
  reserve := fun _ => .ok ()
  invalid := ()
  tail := .ok ()

-- Flip local bit zero, including when the target set is unchanged.
def key (qs : List Nat) :=
  let ch : Channel := ⟨[fun i j => if i = j ^^^ 1 then (1,0) else (0,0)],
    ⟨some,4,0,by decide,fun y _ => ⟨y,rfl,by simp⟩⟩,1,1⟩
  let r : Req Unit Planes Channel := ⟨⟨2,0,fun _ => ()⟩,.cpu,.f32,.circuit,[(0,qs,ch)],[],none,.ideal⟩
  match run r 4 (attach (hooks ()) (DensityCpuLink.concrete cpu) Example.host) with
  | .ok (.ideal rows) => rows
  | _ => []

#guard key [1] == [(2,4)] && key [0] == [(1,4)]
#guard key [1,0] == [(2,4)] && key [0,1] == [(1,4)]
end CPU
end DensityExamples
