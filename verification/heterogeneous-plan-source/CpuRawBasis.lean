import Lean.Elab.Command
import Lean.Util.CollectAxioms
import ActualCpuBasis

namespace CpuRawBasis

-- Resource equations concern representability, not permission to allocate.
inductive Fault (E : Type) where
  | earlier (reason : E)
  | width (n : Nat)
  | basis (index length : Nat)
  | scalarBytes | logicalBytes
  | reserve (requested : Nat) (reason : E)

structure Sizes where
  length : Nat
  plane : Nat
  persistent : Nat

def lengthFor {E : Type} (word n : Nat) : Except (Fault E) Nat :=
  if n < word then .ok (2^n) else .error (.width n)

def sizeWith {E : Type} (word length scalar logical : Nat) : Except (Fault E) Sizes :=
  if length * scalar ≥ 2^word then .error .scalarBytes
  else if length * logical ≥ 2^word then .error .logicalBytes
  else .ok ⟨length, length * scalar, length * logical⟩

def sourceSize {E : Type} (word length : Nat) (precision64 : Bool) :
    Except (Fault E) Sizes :=
  let scalar := ActualCpuBasis.scalarBytes (ActualCpuBasis.resourceUses64 precision64)
  sizeWith word length scalar (scalar * 2)

def requestedSize {E : Type} (word length : Nat) (precision64 : Bool) :
    Except (Fault E) Sizes :=
  if precision64 then sizeWith word length 8 16 else sizeWith word length 4 8

theorem chosen_resource_precision (precision64 : Bool) :
    ActualCpuBasis.resourceUses64 precision64 = precision64 := by
  cases precision64 <;> rfl

theorem resource_is_requested {E : Type} (word length : Nat) (precision64 : Bool) :
    (sourceSize word length precision64 : Except (Fault E) Sizes) =
      requestedSize word length precision64 := by
  unfold sourceSize
  rw [chosen_resource_precision]
  cases precision64 <;> rfl

-- Specify the actual checked product stages as independent inequalities,
-- including the field that survives at the first public size refusal.
theorem size_limits {E : Type} (word length : Nat) (precision64 : Bool) :
    let byte := if precision64 then 8 else 4
    let pair := if precision64 then 16 else 8
    (2^word ≤ length * byte →
      (sourceSize word length precision64 : Except (Fault E) Sizes) = .error .scalarBytes) ∧
    (length * byte < 2^word → 2^word ≤ length * pair →
      sourceSize word length precision64 = .error (.logicalBytes : Fault E)) ∧
    (length * byte < 2^word → length * pair < 2^word →
      sourceSize (E := E) word length precision64 = .ok (⟨length,length*byte,length*pair⟩ : Sizes)) := by
  rw [resource_is_requested]
  cases precision64 <;> simp only [requestedSize, sizeWith, Bool.false_eq_true, ite_false, ite_true] <;>
    exact ⟨fun overflow => by simp [overflow],
      fun plane overflow => by simp [Nat.not_le_of_gt plane, overflow],
      fun plane pair => by simp [Nat.not_le_of_gt plane, Nat.not_le_of_gt pair]⟩

def validateIndex {E : Type} (length : Nat) (basis : Option Nat) : Except (Fault E) Unit :=
  match basis with
  | none => .ok ()
  | some index => if index < length then .ok () else .error (.basis index length)

-- At in-range indices this is the value read from the corresponding real or
-- imaginary lane. Zero and one are exact in both selected precisions.
structure Planes where
  length : Nat
  precision64 : Bool
  re : Nat → Nat
  im : Nat → Nat

def requestedPlanes (length : Nat) (precision64 : Bool) (basis : Option Nat) : Planes :=
  ⟨length, precision64, (fun k => if k = basis.getD 0 then 1 else 0), (fun _ => 0)⟩

def sourcePlanes (length : Nat) (precision64 : Bool) (basis : Option Nat) : Planes :=
  let zeroOrigin := fun k : Nat => if k = 0 then 1 else 0
  ⟨length, precision64, (fun k =>
    match basis with
    | none => zeroOrigin k
    | some index => if k = index then 1
      else if k = ActualCpuBasis.clearIndex precision64 index then 0 else zeroOrigin k), (fun _ => 0)⟩

theorem clear_original_origin (precision64 : Bool) (index : Nat) :
    ActualCpuBasis.clearIndex precision64 index = 0 := by
  cases precision64 <;> rfl

theorem planes_are_requested (length : Nat) (precision64 : Bool) (basis : Option Nat) :
    sourcePlanes length precision64 basis = requestedPlanes length precision64 basis := by
  cases basis with
  | none => rfl
  | some index =>
    dsimp only [sourcePlanes, requestedPlanes, Option.getD]
    rw [clear_original_origin]
    congr
    funext k
    by_cases b : k = index <;> by_cases z : k = 0 <;> simp [b, z]

-- Abstract earlier circuit/capability/host plan and post-sizing lifetime
-- checks keep their exact reported errors. Reservation gives a diagnostic,
-- not a claim of physical availability. True names the imaginary plane.
structure Effects (E : Type) where
  circuit : Except (Fault E) Unit
  beforeSizing : Except (Fault E) Unit
  afterSizing : Sizes → Except (Fault E) Unit
  reserve : Bool → Nat → Except E Unit
  gates : Bool → Planes → Except (Fault E) Planes

def execute {E : Type} (word n : Nat) (precision64 fused : Bool) (basis : Option Nat)
    (hooks : Effects E) : Except (Fault E) Planes := do
  hooks.circuit
  let length ← lengthFor word n
  validateIndex length basis
  hooks.beforeSizing
  let size ← sourceSize word length precision64
  hooks.afterSizing size
  (hooks.reserve false size.plane).mapError (.reserve size.plane)
  (hooks.reserve true size.plane).mapError (.reserve size.plane)
  hooks.gates fused (sourcePlanes length precision64 basis)

-- The public raw variants all use the same executor. The explicit no-readback
-- entry keeps its caller's fusion flag and discards only a successful state.
def defaultRun {E : Type} (word n : Nat) (hooks : Effects E) :=
  execute word n ActualCpuBasis.defaultPrecision64 ActualCpuBasis.configuredFusion none hooks

def runWithOptions {E : Type} (word n : Nat) (p : Bool) (basis : Option Nat)
    (hooks : Effects E) := execute word n p ActualCpuBasis.configuredFusion basis hooks

def runUnfused {E : Type} (word n : Nat) (p : Bool) (basis : Option Nat)
    (hooks : Effects E) := execute word n p ActualCpuBasis.unfusedFusion basis hooks

def runNoReadback {E : Type} (word n : Nat) (p fused : Bool) (basis : Option Nat)
    (hooks : Effects E) := (execute word n p fused basis hooks).map (fun _ => ())

theorem gate_receives_exact_owner {E : Type} (word n length : Nat) (p fused : Bool)
    (basis : Option Nat) (size : Sizes) (h : Effects E)
    (circuit : h.circuit = .ok ()) (width : lengthFor (E := E) word n = .ok length)
    (index : validateIndex (E := E) length basis = .ok ()) (planned : h.beforeSizing = .ok ())
    (sized : requestedSize (E := E) word length p = .ok size) (runnable : h.afterSizing size = .ok ())
    (real : h.reserve false size.plane = .ok ()) (imag : h.reserve true size.plane = .ok ()) :
    execute word n p fused basis h = h.gates fused (requestedPlanes length p basis) := by
  simp [execute, circuit, width, index, planned, resource_is_requested, sized, runnable,
    real, imag, planes_are_requested, Bind.bind, Except.bind, Except.mapError]

theorem first_basis_admission_error {E : Type} (word n length index : Nat) (p fused : Bool)
    (h : Effects E) (circuit : h.circuit = .ok ()) (width : lengthFor (E := E) word n = .ok length)
    (outside : length ≤ index) :
    execute word n p fused (some index) h = .error (.basis index length) := by
  simp [execute, circuit, width, validateIndex, Nat.not_lt_of_ge outside, Bind.bind, Except.bind]

theorem first_size_error {E : Type} (word n length : Nat) (p fused : Bool)
    (basis : Option Nat) (h : Effects E) (err : Fault E)
    (circuit : h.circuit = .ok ()) (width : lengthFor (E := E) word n = .ok length)
    (index : validateIndex (E := E) length basis = .ok ()) (planned : h.beforeSizing = .ok ())
    (sized : requestedSize (E := E) word length p = .error err) :
    execute word n p fused basis h = .error err := by
  simp [execute, circuit, width, index, planned, resource_is_requested, sized,
    Bind.bind, Except.bind]

theorem first_plane_error {E : Type} (word n length : Nat) (p fused : Bool) (basis : Option Nat)
    (size : Sizes) (h : Effects E) (err : E)
    (circuit : h.circuit = .ok ()) (width : lengthFor (E := E) word n = .ok length)
    (index : validateIndex (E := E) length basis = .ok ()) (planned : h.beforeSizing = .ok ())
    (sized : requestedSize (E := E) word length p = .ok size) (runnable : h.afterSizing size = .ok ()) :
    (h.reserve false size.plane = .error err →
      execute word n p fused basis h = .error (.reserve size.plane err)) ∧
    (h.reserve false size.plane = .ok () → h.reserve true size.plane = .error err →
      execute word n p fused basis h = .error (.reserve size.plane err)) := by
  constructor
  · intro real
    simp [execute, circuit, width, index, planned, resource_is_requested, sized, runnable, real,
      Bind.bind, Except.bind, Except.mapError]
  · intro real imag
    simp [execute, circuit, width, index, planned, resource_is_requested, sized, runnable, real,
      imag, Bind.bind, Except.bind, Except.mapError]

-- The same admitted call must reach the requested gate path, or preserve the
-- original reservation error before reaching gates, in either fusion mode.
-- Mapping to Unit discards the successful state, never the gate's error.
theorem no_readback_uses_requested_execution {E : Type} (word n length : Nat)
    (p fused : Bool) (basis : Option Nat) (size : Sizes) (h : Effects E) (err : E)
    (circuit : h.circuit = .ok ()) (width : lengthFor (E := E) word n = .ok length)
    (index : validateIndex (E := E) length basis = .ok ()) (planned : h.beforeSizing = .ok ())
    (sized : requestedSize (E := E) word length p = .ok size) (runnable : h.afterSizing size = .ok ()) :
    (h.reserve false size.plane = .error err →
      runNoReadback word n p fused basis h = .error (.reserve size.plane err)) ∧
    (h.reserve false size.plane = .ok () → h.reserve true size.plane = .error err →
      runNoReadback word n p fused basis h = .error (.reserve size.plane err)) ∧
    (h.reserve false size.plane = .ok () → h.reserve true size.plane = .ok () →
      runNoReadback word n p fused basis h =
        (h.gates fused (requestedPlanes length p basis)).map (fun _ => ())) := by
  have first := first_plane_error word n length p fused basis size h err
    circuit width index planned sized runnable
  refine ⟨?_, ?_, ?_⟩
  · intro real
    cases fused <;> simp_all [runNoReadback, Except.map]
  · intro real imag
    cases fused <;> simp_all [runNoReadback, Except.map]
  · intro real imag
    rw [runNoReadback, gate_receives_exact_owner word n length p fused basis size h
      circuit width index planned sized runnable real imag]

-- Require the actual first plane error, from either reserve, in the raw
-- public APIs. A later error or a fabricated successful state cannot pass.
example {E : Type} (word n length : Nat) (p : Bool) (basis : Option Nat)
    (size : Sizes) (h : Effects E) (err : E)
    (circuit : h.circuit = .ok ()) (width : lengthFor (E := E) word n = .ok length)
    (index : validateIndex (E := E) length basis = .ok ()) (planned : h.beforeSizing = .ok ())
    (sized : requestedSize (E := E) word length p = .ok size) (runnable : h.afterSizing size = .ok ()) :
    (h.reserve false size.plane = .error err →
      runWithOptions word n p basis h = .error (.reserve size.plane err)) ∧
    (h.reserve false size.plane = .ok () → h.reserve true size.plane = .error err →
      runUnfused word n p basis h = .error (.reserve size.plane err)) :=
  ⟨(first_plane_error word n length p true basis size h err circuit width index planned sized runnable).1,
    (first_plane_error word n length p false basis size h err circuit width index planned sized runnable).2⟩

example {E : Type} (word n length : Nat) (p : Bool) (basis : Option Nat)
    (size : Sizes) (h : Effects E) (circuit : h.circuit = .ok ())
    (width : lengthFor (E := E) word n = .ok length) (index : validateIndex (E := E) length basis = .ok ())
    (planned : h.beforeSizing = .ok ()) (sized : requestedSize (E := E) word length p = .ok size)
    (runnable : h.afterSizing size = .ok ()) (r : h.reserve false size.plane = .ok ())
    (i : h.reserve true size.plane = .ok ()) :
    runWithOptions word n p basis h = h.gates true (requestedPlanes length p basis) ∧
    runUnfused word n p basis h = h.gates false (requestedPlanes length p basis) :=
  ⟨gate_receives_exact_owner word n length p true basis size h circuit width index planned sized runnable r i,
    gate_receives_exact_owner word n length p false basis size h circuit width index planned sized runnable r i⟩

example {E : Type} (word n length : Nat) (size : Sizes) (h : Effects E)
    (circuit : h.circuit = .ok ()) (width : lengthFor (E := E) word n = .ok length)
    (planned : h.beforeSizing = .ok ()) (sized : requestedSize (E := E) word length false = .ok size)
    (runnable : h.afterSizing size = .ok ()) (r : h.reserve false size.plane = .ok ())
    (i : h.reserve true size.plane = .ok ()) :
    defaultRun word n h = h.gates true (requestedPlanes length false none) :=
  gate_receives_exact_owner word n length false true none size h circuit width rfl planned
    sized runnable r i

-- Independent metadata witness: n=61 requires 2^64 bytes per f64 plane.
-- Wrong f32 sizing would instead report the second (two-plane) overflow.
example (h : Effects Unit) (circuit : h.circuit = .ok ()) (planned : h.beforeSizing = .ok ()) :
    runWithOptions 64 61 true (some 0) h = .error .scalarBytes ∧
    runWithOptions 64 61 true (some (2^61)) h = .error (.basis (2^61) (2^61)) := by
  exact ⟨first_size_error 64 61 (2^61) true true (some 0) h .scalarBytes
    circuit rfl rfl planned rfl,
    first_basis_admission_error 64 61 (2^61) (2^61) true true h circuit rfl (Nat.le_refl _)⟩

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``chosen_resource_precision, ``resource_is_requested, ``size_limits, ``clear_original_origin,
      ``planes_are_requested, ``gate_receives_exact_owner, ``first_basis_admission_error,
      ``first_size_error, ``first_plane_error, ``no_readback_uses_requested_execution] do
    let forbidden := (← Lean.collectAxioms name).filter (fun axiomName => !allowed.contains axiomName)
    if !forbidden.isEmpty then
      Lean.throwError m!"{name}: unexpected axioms {forbidden.toList}"

end CpuRawBasis
