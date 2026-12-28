import Lean.Util.CollectAxioms
import Lean.Elab.Command
import NativeCudaProbability
import TerminalPayload
import TerminalRoutes

namespace CudaTerminalProbability

open NativeCudaProbability

-- The exact norm-square expression already has a source-linked scalar law.
-- The cell primitive below is the actually represented result on these two
-- operands; it need not implement exact rational arithmetic or separate RN.
theorem exact_probability_expression (r i : Rat) :
    terminalDevice32Born r i = r * r + i * i :=
  (TerminalPayload.source_born_terms r i).2.2

def writes (len : Nat) (cell : Rat → Rat → Rat) (real imag : Nat → Rat) :
    List (Nat × Rat) :=
  List.ofFn (n := len) fun lane =>
    (destination lane.val, cell (real lane.val) (imag lane.val))

-- Addressed writes, not a List.map that ignores the actual destination.
def decodedCells (len : Nat) (cell : Rat → Rat → Rat) (real imag : Nat → Rat) : List Rat :=
  List.ofFn (n := len) fun key =>
    (((writes len cell real imag).find? fun row => row.1 == key.val).map Prod.snd).getD 0

theorem unique_live_destination (i j len : Nat) (hi : i < len) :
    destination i < len ∧ (destination i = destination j ↔ i = j) := by
  simpa [destination] using hi

theorem writer_same_basis (len key : Nat) (cell : Rat → Rat → Rat) (real imag : Nat → Rat)
    (inside : key < len) :
    (writes len cell real imag).find? (fun row => row.1 == key) =
      some (key, cell (real key) (imag key)) := by
  rw [List.find?_eq_some_iff_getElem]
  refine ⟨by simp, key, by simpa [writes] using inside, ?_, ?_⟩
  · simp [writes, destination]
  · intro j earlier
    simp [writes, destination, Nat.ne_of_lt earlier]

theorem decoded_probability_same_basis (len : Nat) (cell : Rat → Rat → Rat) (real imag : Nat → Rat) :
    decodedCells len cell real imag =
      List.ofFn (n := len) (fun k => cell (real k.val) (imag k.val)) := by
  simp only [decodedCells]
  congr
  funext k
  simp [writer_same_basis len k.val cell real imag k.isLt]

-- Successes from device transport are explicit, and retain the same allocated
-- buffer. This is not a proof of the physical fence, byte ABI, or kernel JIT.
structure Port (E State Owner Bytes : Type) where
  execute : Except E State
  len : State → Nat
  checkedBytes : Nat → Except E Nat
  allocate : Nat → Except E Owner
  launch : State → Owner → Except E Unit
  fence : Owner → Except E Unit
  read : Owner → Except E Bytes
  decode : Nat → Bytes → Except E (List Rat)

def afterAllocation {E S O B : Type} (p : Port E S O B) (state : S) (owner : O) :
    Except E (List Rat) :=
  (p.launch state owner).bind fun _ =>
  (p.fence owner).bind fun _ => (p.read owner).bind (p.decode (p.len state))

def terminal {E S O B : Type} (p : Port E S O B) : Except E (List Rat) :=
  p.execute.bind fun state =>
  (p.checkedBytes (p.len state)).bind fun size =>
  (p.allocate size).bind (afterAllocation p state)

def normalizeChecked {E : Type} (validate : List Rat → Except E Unit) (sum : List Rat → Rat)
    (divide : Rat → Rat → Rat) (raw : List Rat) : Except E (List Rat) :=
  (validate raw).map fun _ => raw.map (fun value => divide value (sum raw))

def standard {E : Type} (p : Except E (List Rat)) (draw : List Rat → Except E (List Nat)) :
    Except E (List (Nat × Nat)) :=
  p.bind fun raw => (draw raw).map (TerminalPayload.sparseRows 0)

def ideal {E : Type} (p : Except E (List Rat)) (shots : Nat) (scale : Rat → Nat → Rat) :
    Except E (List (Nat × Rat)) :=
  p.map fun raw => (TerminalPayload.sparseRows 0 raw).map fun (key, value) =>
    (key, scale value shots)

theorem host_routes (shots : Nat) (positive : 0 < shots) (width : shots ≤ 2^63 - 1)
    (reply : TerminalRoutes.Reply) :
    TerminalRoutes.sourceStandard "cuda" false shots reply =
        [.convert, .probability, .multinomial] ∧
      TerminalRoutes.sourceIdeal "cuda" shots = [.convert, .probability, .hostWeights] := by
  have host : ¬ shots > hostLimit := Nat.not_lt_of_ge width
  refine ⟨(TerminalRoutes.host_paths_do_not_consume_native_seed shots positive width reply).2, ?_⟩
  simp [TerminalRoutes.sourceIdeal, Nat.ne_of_gt positive, host]

theorem exact_shared_cuda_egress {E S O B : Type} (p : Port E S O B)
    (state : S) (bytes : Nat) (owner : O) (raw : B)
    (cell : Rat → Rat → Rat) (real imag : Nat → Rat)
    (check : List Rat → Except E Unit) (sum : List Rat → Rat) (divide : Rat → Rat → Rat)
    (draw : List Rat → Except E (List Nat)) (shots : Nat) (scale : Rat → Nat → Rat)
    (executed : p.execute = .ok state) (sized : p.checkedBytes (p.len state) = .ok bytes)
    (allocated : p.allocate bytes = .ok owner) (launched : p.launch state owner = .ok ())
    (fenced : p.fence owner = .ok ()) (read : p.read owner = .ok raw)
    (transport : p.decode (p.len state) raw = .ok (decodedCells (p.len state) cell real imag)) :
    sourceStages = [.execute, .size, .allocate, .launch, .fence, .read, .decode, .publish] ∧
    let reference := List.ofFn (n := p.len state) (fun k => cell (real k.val) (imag k.val))
    let validated := (terminal p).bind (normalizeChecked check sum divide)
    standard validated draw = standard (normalizeChecked check sum divide reference) draw ∧
    ideal validated shots scale = ideal (normalizeChecked check sum divide reference) shots scale := by
  refine ⟨rfl, ?_⟩
  simp [terminal, afterAllocation, executed, sized, allocated, launched, fenced, read, transport,
    decoded_probability_same_basis, Except.bind]

-- The shared GPU reduction and the f32 runtime have different host implementations.
theorem shared_stages : sourceStages64 = sourceStages := by rfl

-- Independent host key observations, not merely shape or total.
theorem standard_count_key {E : Type} (probabilities : List Rat)
    (draw : List Rat → Except E (List Nat)) (counts : List Nat)
    (sameDraw : draw probabilities = .ok counts) (key value : Nat) :
    standard (.ok probabilities) draw = .ok (TerminalPayload.sparseRows 0 counts) ∧
      ((key, value) ∈ TerminalPayload.sparseRows 0 counts ↔
        counts[key]? = some value ∧ 0 < value) := by
  refine ⟨by simp [standard, sameDraw, Except.bind, Except.map], ?_⟩
  rw [TerminalPayload.sparse_exact]
  simp only [Nat.zero_add]
  constructor
  · rintro ⟨i, atI, rfl, positive⟩
    exact ⟨atI, positive⟩
  · rintro ⟨atI, positive⟩
    exact ⟨key, atI, rfl, positive⟩

theorem ideal_weight_key {E : Type} (probabilities : List Rat) (shots key : Nat)
    (scale : Rat → Nat → Rat) (weighted : Rat) :
    ∃ rows, ideal (E := E) (.ok probabilities) shots scale = .ok rows ∧
      ((key, weighted) ∈ rows ↔ ∃ value, probabilities[key]? = some value ∧
        0 < value ∧ scale value shots = weighted) := by
  refine ⟨_, rfl, ?_⟩
  rw [List.mem_map]
  constructor
  · rintro ⟨⟨k,v⟩, hv, equal⟩
    obtain ⟨i, atI, keyI, positive⟩ := (TerminalPayload.sparse_exact _ _ _ _).mp hv
    simp only [Prod.mk.injEq] at equal
    have hk : k = i := by simpa using keyI
    exact ⟨v, equal.1 ▸ (hk ▸ atI), positive, equal.2⟩
  · rintro ⟨v, hv, positive, equal⟩
    refine ⟨(key,v), (TerminalPayload.sparse_exact _ _ _ _).mpr ⟨key,hv,by simp,positive⟩, ?_⟩
    simp [equal]

theorem first_cuda_error {E S O B : Type} (p : Port E S O B)
    (state : S) (bytes : Nat) (owner : O) (raw : B) (err : E) :
    (p.execute = .error err → terminal p = .error err) ∧
    (p.execute = .ok state → p.checkedBytes (p.len state) = .error err →
      terminal p = .error err) ∧
    (p.execute = .ok state → p.checkedBytes (p.len state) = .ok bytes → p.allocate bytes = .error err →
      terminal p = .error err) ∧
    (p.launch state owner = .error err → afterAllocation p state owner = .error err) ∧
    (p.launch state owner = .ok () → p.fence owner = .error err →
      afterAllocation p state owner = .error err) ∧
    (p.launch state owner = .ok () → p.fence owner = .ok () → p.read owner = .error err →
      afterAllocation p state owner = .error err) ∧
    (p.launch state owner = .ok () → p.fence owner = .ok () → p.read owner = .ok raw →
      p.decode (p.len state) raw = .error err → afterAllocation p state owner = .error err) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    intros <;> simp_all [terminal, afterAllocation, Except.bind]

theorem failed_probability_never_publishes {E : Type} (e : E) (draw : List Rat → Except E (List Nat))
    (shots : Nat) (scale : Rat → Nat → Rat) :
    standard (.error e) draw = .error e ∧ ideal (.error e) shots scale = .error e :=
  ⟨rfl, rfl⟩

theorem public_rejects_first_fault_before_draw {E : Type} (native : Except E (List Rat))
    (check : List Rat → Except E Unit) (sum : List Rat → Rat) (divide : Rat → Rat → Rat)
    (draw : List Rat → Except E (List Nat)) (shots : Nat) (scale : Rat → Nat → Rat)
    (e : E) (payload : List Rat) :
    let validated := native.bind (normalizeChecked check sum divide)
    (native = .error e →
      standard validated draw = .error e ∧ ideal validated shots scale = .error e) ∧
    (native = .ok payload → check payload = .error e →
      standard validated draw = .error e ∧ ideal validated shots scale = .error e) := by
  dsimp only
  refine ⟨?_, ?_⟩
  · intro fault
    rw [fault]
    exact failed_probability_never_publishes e draw shots scale
  · intro received failed
    rw [received]
    change standard (normalizeChecked check sum divide payload) draw = .error e ∧
      ideal (normalizeChecked check sum divide payload) shots scale = .error e
    have validation : normalizeChecked check sum divide payload = .error e := by
      simp [normalizeChecked, failed, Except.map]
    rw [validation]
    exact failed_probability_never_publishes e draw shots scale

-- Keep the public error endpoint checked at its independent type, even
-- if an implementation and its named theorem are weakened together.
example {E : Type} (native : Except E (List Rat))
    (check : List Rat → Except E Unit) (sum : List Rat → Rat) (divide : Rat → Rat → Rat)
    (draw : List Rat → Except E (List Nat)) (shots : Nat) (scale : Rat → Nat → Rat)
    (e : E) (payload : List Rat) :
    let validated := native.bind (normalizeChecked check sum divide)
    (native = .error e →
      standard validated draw = .error e ∧ ideal validated shots scale = .error e) ∧
    (native = .ok payload → check payload = .error e →
      standard validated draw = .error e ∧ ideal validated shots scale = .error e) :=
  public_rejects_first_fault_before_draw native check sum divide draw shots scale e payload

open Lean Elab Command in
run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``exact_probability_expression, ``writer_same_basis, ``unique_live_destination,
      ``decoded_probability_same_basis, ``host_routes, ``shared_stages, ``exact_shared_cuda_egress, ``standard_count_key,
      ``ideal_weight_key, ``first_cuda_error, ``public_rejects_first_fault_before_draw] do
    let unexpected := (← Lean.collectAxioms name).filter fun a => !allowed.contains a
    unless unexpected.isEmpty do throwError "unexpected axiom at {name}"
  logInfo "CUDA terminal writes, same basis readback and public consumers checked"

end CudaTerminalProbability
