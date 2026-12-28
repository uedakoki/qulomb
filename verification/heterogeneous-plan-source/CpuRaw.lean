import Std

namespace CpuRaw

inductive Precision where | f32 | f64
inductive Backend where | sequential | direct | incompatible
inductive Payload where | planned | original | empty
inductive InitialInput where | invocation | zero
inductive Stage where | resource | width | input
inductive Lowered where | diagonal | singleMatrix | singleGate | barrier | fusedRun
inductive Leaf where | diagonal | pair | gate | invalidLowering
inductive GateLeaf where | pair | twoQubit | diagonal | permutation | phase | pauli
  | controlled | unitary | measurementRefusal

def sourceRoute : Precision → Backend → Option (Precision × Payload)
-- SOURCE_ROUTES
  | _, .incompatible => none

def contractRoute (p : Precision) : Backend → Option (Precision × Payload)
  | .sequential => some (p, .planned)
  | .direct => some (p, .original)
  | .incompatible => none

theorem cpu_raw_routes (p : Precision) (b : Backend) :
    sourceRoute p b = contractRoute p b := by
  cases p <;> cases b <;> rfl

-- Decoded from the actual direct closures and controller result tail.
def sourceDirectCallback : Precision → Precision
-- SOURCE_DIRECT_CALLBACKS

def sourceFinish (status : Except E Unit) (state : S) : Except E S :=
-- SOURCE_DIRECT_FINISH

-- SOURCE_PREFIX
-- SOURCE_INPUT

theorem current_invocation_input : sourceInput = .invocation := rfl

def sourceLeaf : Precision → Lowered → Leaf
-- SOURCE_LEAVES

-- The typed wrappers share a consumer. The planner separately limits which
-- single-qubit payloads it emits for each precision.
def expectedLeaf : Precision → Lowered → Leaf
  | _, .diagonal => .diagonal
  | _, .singleMatrix => .pair
  | _, .singleGate => .gate
  | _, .barrier => .gate
  | _, .fusedRun => .invalidLowering

theorem cpu_raw_lowered (p : Precision) (op : Lowered) :
    sourceLeaf p op = expectedLeaf p op := by
  cases p <;> cases op <;> rfl

-- The input to this projection is the validated Rust plan. These effects carry
-- observed typed errors and the post-kernel state; they do not model unwinding.
def preflight (check : Stage → Except E Unit) : List Stage → Except E Unit
  | [] => .ok ()
  | step :: tail => do
    check step
    preflight check tail

def run (route : Precision → Backend → Option (Precision × Payload))
    (checks : List Stage) (input : InitialInput) (backend : Backend) (check : Stage → Except E Unit)
    (start : InitialInput → S) (precision : S → Precision) (kernel : Precision → Payload → S → Except E S)
    (incompatible : E) : Except E S := do
  preflight check checks
  let state := start input
  match route (precision state) backend with
  | none => .error incompatible
  | some (p, payload) => kernel p payload state

abbrev sourceRun {E S : Type} := @run E S sourceRoute sourcePrefix sourceInput

theorem cpu_raw_refines (backend : Backend) (check : Stage → Except E Unit)
    (start : InitialInput → S) (precision : S → Precision)
    (kernel : Precision → Payload → S → Except E S) (incompatible : E) :
    sourceRun backend check start precision kernel incompatible =
      run contractRoute [.resource, .width, .input] .invocation backend check start precision kernel
        incompatible := by
  have route : sourceRoute = contractRoute := funext fun p => funext (cpu_raw_routes p)
  unfold sourceRun
  rw [route, current_invocation_input]
  rfl

theorem preflight_first (check : Stage → Except E Unit) (err : E)
    (before after : List Stage) (bad : Stage)
    (good : ∀ stage ∈ before, check stage = .ok ()) (failure : check bad = .error err) :
    preflight check (before ++ bad :: after) = .error err := by
  induction before with
  | nil => rw [List.nil_append, preflight, failure]; rfl
  | cons head tail ih =>
    rw [List.cons_append, preflight, good head (List.mem_cons_self ..)]
    exact ih (by intro stage member; exact good stage (List.mem_cons_of_mem head member))

theorem first_typed_error (backend : Backend) (check : Stage → Except E Unit)
    (start : InitialInput → S) (precision : S → Precision) (kernel : Precision → Payload → S → Except E S)
    (incompatible err : E) (before after : List Stage) (bad : Stage)
    (split : sourcePrefix = before ++ bad :: after)
    (good : ∀ stage ∈ before, check stage = .ok ()) (failure : check bad = .error err) :
    sourceRun backend check start precision kernel incompatible = .error err := by
  unfold sourceRun run
  rw [split, preflight_first check err before after bad good failure]
  rfl

-- No constructor or theorem here provides these six unproved facts. Keep
-- selected source families visible rather than declaring one "correct kernel".
inductive OpenObligation where
  | callerPairClosure (p : Precision)
  | diagonalNumeric (p : Precision)
  | permutationStores (p : Precision)
  | getterAndGateCoverage (g : GateLeaf)
  | plannerCallbackAndResources
  | hostAllocatorAndPublicABI

def remaining (p : Precision) : Leaf → List OpenObligation
  | .pair => [.callerPairClosure p]
  | .diagonal => [.diagonalNumeric p]
  | .invalidLowering => [.plannerCallbackAndResources]
  | .gate => [.callerPairClosure p, .permutationStores p, .diagonalNumeric p] ++
    [.pair, .twoQubit, .diagonal, .permutation, .phase, .pauli, .controlled, .unitary,
      .measurementRefusal].map OpenObligation.getterAndGateCoverage

theorem no_lowered_route_discharges_kernel (p : Precision) (op : Lowered) :
    remaining p (sourceLeaf p op) ≠ [] := by
  rw [cpu_raw_lowered]
  cases p <;> cases op <;> simp [expectedLeaf, remaining]

#print axioms current_invocation_input
#print axioms cpu_raw_refines
#print axioms cpu_raw_lowered
#print axioms first_typed_error
#print axioms no_lowered_route_discharges_kernel
end CpuRaw
