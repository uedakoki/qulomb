import ActualGpuShotTrajectory
import GpuShotHandoff

namespace GpuShotTrajectory
open ActualGpuShotTrajectory

-- The gate launch spans all active rows, including a final partial batch.
def activeLength (shots stateLen : Nat) := shots * (stateLen + rowExtra)

theorem packed_lane_is_active (shots shot stateLen basis : Nat)
    (shotValid : shot < shots) (basisValid : basis < stateLen) :
    shot * stateLen + basis < activeLength shots stateLen ∧
      activeLength shots stateLen = shots * stateLen := by
  have stock : rowExtra = 0 := rfl
  have next := Nat.mul_le_mul_right stateLen (Nat.succ_le_of_lt shotValid)
  rw [Nat.succ_mul] at next
  rw [activeLength, stock, Nat.add_zero]
  exact ⟨Nat.lt_of_lt_of_le (Nat.add_lt_add_left basisValid _) next, rfl⟩

theorem earlier_row_does_not_touch_later (shot later stride logical : Nat)
    (order : shot < later) (fitsRow : logical ≤ stride) :
    shot * stride + logical ≤ later * stride := by
  have next := Nat.mul_le_mul_right stride (Nat.succ_le_of_lt order)
  rw [Nat.succ_mul] at next
  omega

theorem view_lane_is_shader_lane (shot elements basis : Nat) :
    shot * (elements * 4) + basis * 4 = (shot * elements + basis) * 4 := by
  rw [Nat.add_mul, Nat.mul_assoc]

theorem packed_state_feeds_the_generic_launch :
    metalUnitaryCall = ["self.client", "&mut state.real", "&mut state.imag",
      "len", "unitary", "&mut spare"] := by decide

theorem both_measurement_widths_observe_the_active_pair :
    metalProbability = ["re", "im", "bins", "targets"] ∧
    cudaProbability = metalProbability ∧ wideProbability = metalProbability ∧
    metalProbabilityExtents = ["shots", "state_len", "state_len"] ∧
    wideProbabilityExtents = ["state_len", "state_len"] := by decide

inductive Backend where
  | metal | cuda

inductive Operation where
  | inPlace | collapse | unitary (arity : Nat)

structure Route where
  reWrite : Bool
  imWrite : Bool
  reSwap : Bool
  imSwap : Bool

def nativeRoute (backend : Backend) (op : Operation) : Route :=
  match op, backend with
  | .unitary _, .metal =>
    ⟨metalUnitaryBuffers[2]? == some "scratch.re", metalUnitaryBuffers[3]? == some "scratch.im",
     metalSwaps[0]? == some "re_handle:scratch.re", metalSwaps[1]? == some "im_handle:scratch.im"⟩
  | .unitary arity, .cuda =>
    if arity = cudaInPlaceArity then ⟨false, false, false, false⟩ else
      ⟨cudaUnitaryBuffers[2]? == some "scratch.real", cudaUnitaryBuffers[3]? == some "scratch.imag",
       cudaSwaps[0]? == some "buffers.real:scratch.real",
       cudaSwaps[1]? == some "buffers.imag:scratch.imag"⟩
  | _, _ => ⟨false, false, false, false⟩

theorem native_generic_reads_the_prior_pair :
    metalUnitaryBuffers.take 2 = ["re_handle", "im_handle"] ∧
    cudaUnitaryBuffers.take 2 = ["buffers.real", "buffers.imag"] ∧
    cudaInPlaceArity = 1 := by decide

theorem native_explicit_unitary_routes (arity : Nat) :
    nativeRoute .metal (.unitary arity) = ⟨true, true, true, true⟩ ∧
    nativeRoute .cuda (.unitary arity) =
      (if arity = 1 then ⟨false, false, false, false⟩ else ⟨true, true, true, true⟩) := by
  change (⟨metalUnitaryBuffers[2]? == some "scratch.re", metalUnitaryBuffers[3]? == some "scratch.im",
    metalSwaps[0]? == some "re_handle:scratch.re", metalSwaps[1]? == some "im_handle:scratch.im"⟩ :
    Route) = _ ∧ _
  refine ⟨rfl, ?_⟩
  simp only [nativeRoute, show cudaInPlaceArity = 1 from rfl]
  rfl

theorem native_rotates_both_owners (backend : Backend) (op : Operation) :
    let r := nativeRoute backend op
    r.reWrite = r.reSwap ∧ r.imWrite = r.imSwap ∧ r.reSwap = r.imSwap := by
  cases op with
  | inPlace => cases backend <;> decide
  | collapse => cases backend <;> decide
  | unitary arity =>
    have ⟨metal, cuda⟩ := native_explicit_unitary_routes arity
    cases backend
    · rw [metal]
      decide
    · rw [cuda]
      split <;> decide


-- A Bool selects the active or alternate backing for one plane, not
-- an address. Allocator separation and checked local floating-point effect
-- are independent requirements. Each shot uses a disjoint packed row.
abbrev Row (V C : Type) := (V × V) × C

structure Shot (V C : Type) where
  reOwner : Bool
  imOwner : Bool
  real : Bool → V
  imag : Bool → V
  classical : C

def Shot.read (s : Shot V C) : Row V C :=
  ((s.real s.reOwner, s.imag s.imOwner), s.classical)

def select (owner scratch : Bool) : Bool :=
  if scratch then !owner else owner

def write (old : Bool → V) (slot : Bool) (v : V) : Bool → V :=
  fun b => if b = slot then v else old b

def commit (s : Shot V C) (r : Route) (value : Row V C) : Shot V C :=
  ⟨select s.reOwner r.reSwap, select s.imOwner r.imSwap,
   write s.real (select s.reOwner r.reWrite) value.1.1,
   write s.imag (select s.imOwner r.imWrite) value.1.2,
   value.2⟩

theorem commit_feeds_next_measurement (backend : Backend) (op : Operation)
    (s : Shot V C) (result : Row V C) (paired : s.reOwner = s.imOwner) :
    let next := commit s (nativeRoute backend op) result
    next.read = result ∧ next.reOwner = next.imOwner := by
  have ⟨re, im, owners⟩ := native_rotates_both_owners backend op
  simp [commit, Shot.read, write, re, im, paired, owners]

abbrev Command (E V C : Type) := Operation × (Row V C → Except E (Row V C))

def stage (backend : Backend) (s : Shot V C) (command : Command E V C) :
    Except E (Shot V C) := do
  let result ← command.2 s.read
  pure (commit s (nativeRoute backend command.1) result)

-- Local effects are arbitrary: their arithmetic and the measurement writer's
-- existing classical/status contract are not re-proved here. Our argument
-- shows what current pair and local register are supplied to every effect.
theorem delivered_after_each_successful_prefix (backend : Backend) (start : Shot V C)
    (commands : List (Command E V C)) (paired : start.reOwner = start.imOwner) :
    Except.map Shot.read (commands.foldlM (stage backend) start) =
      commands.foldlM (fun value command => command.2 value) start.read := by
  induction commands generalizing start with
  | nil => rfl
  | cons command rest ih =>
    cases h : command.2 start.read with
    | error e => simp only [List.foldlM_cons, stage, h]; rfl
    | ok result =>
      obtain ⟨nextRead, nextPair⟩ :=
        commit_feeds_next_measurement backend command.1 start result paired
      simp only [List.foldlM_cons, stage, h]
      change Except.map Shot.read (rest.foldlM (stage backend) _) =
        rest.foldlM (fun value command => command.2 value) result
      rw [ih _ nextPair, nextRead]

-- The published value is made from the classical register, not the final
-- quantum amplitudes. A separate check supplies the separate fence/status/read proof.
def publicResult (operations : Except E (Shot V C)) (fence status : Except E Unit)
    (publish : C → Except E Rows) : Except E Rows := do
  let final ← Except.map Shot.read operations
  GpuShotHandoff.deliver fence status (publish final.2)

theorem public_uses_the_logical_classical_register (backend : Backend) (start : Shot V C)
    (commands : List (Command E V C)) (paired : start.reOwner = start.imOwner)
    (fence status : Except E Unit) (publish : C → Except E Rows) :
    publicResult (commands.foldlM (stage backend) start) fence status publish =
      (do
        let result ← commands.foldlM (fun value command => command.2 value) start.read
        GpuShotHandoff.deliver fence status (publish result.2)) := by
  unfold publicResult
  rw [delivered_after_each_successful_prefix backend start commands paired]

theorem first_failed_phase_blocks_publication (failure : E) (s : Shot V C)
    (publish : C → Except E Rows) (fence status : Except E Unit) :
    publicResult (.error failure : Except E (Shot V C)) fence status publish = .error failure ∧
    publicResult (.ok s) (.error failure) status publish = .error failure ∧
    publicResult (.ok s) (.ok ()) (.error failure) publish = .error failure := ⟨rfl, rfl, rfl⟩

#print axioms packed_lane_is_active
#print axioms earlier_row_does_not_touch_later
#print axioms view_lane_is_shader_lane
#print axioms both_measurement_widths_observe_the_active_pair
#print axioms native_explicit_unitary_routes
#print axioms delivered_after_each_successful_prefix
#print axioms public_uses_the_logical_classical_register
#print axioms first_failed_phase_blocks_publication
end GpuShotTrajectory
