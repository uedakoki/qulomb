import DensityMasks
import UnitaryProof
import DensityPayload
import CpuDensityEstimateRun
import CpuDensitySampler
import GpuDensitySampler
import GpuDensityEstimate
import Measurement

namespace DensityJoin
open DensityFactory
variable {G K N E T P M R : Type}

-- Replay the same resolved event stream as the trajectory scheduler.
theorem boundaries (tail : List K) (steps : List (Schedule.GateStep G K)) :
    (Schedule.plan 0 tail steps).Pairwise (fun x y => x.1 ≤ y.1) ∧
      ∀ x ∈ Schedule.plan 0 tail steps, x.1 ≤ (Schedule.native steps).length := by
  have bounds (k : Nat) (xs : List (G ⊕ K)) :
      (Schedule.lower k xs).2.Pairwise (fun x y => x.1 ≤ y.1) ∧
      ∀ x ∈ (Schedule.lower k xs).2, x.1 ≤ k + (Schedule.lower k xs).1.length := by
    induction xs generalizing k with
    | nil => simp [Schedule.lower]
    | cons x xs ih =>
      cases x with
      | inl g =>
        simp only [Schedule.lower, List.length_cons]
        exact ⟨(ih (k+1)).1, fun x hx => by have := (ih (k+1)).2 x hx; omega⟩
      | inr a =>
        simp only [Schedule.lower, List.pairwise_cons, List.mem_cons]
        refine ⟨⟨Schedule.lower_ge k xs, (ih k).1⟩, ?_⟩
        rintro x (rfl | hx)
        · simp
        · exact (ih k).2 _ hx
  simpa only [Schedule.placement, Nat.zero_add] using bounds 0 (Schedule.source tail steps)

theorem target_order (basis : Nat) (qs : List Nat) (j : Fin qs.length) :
    (NativeDensityCell.extractBits basis qs).testBit j.val =
      (Measurement.pack basis qs).testBit j.val :=
  (GpuDensityLayout.source_pack_selected basis qs j).trans
    (Measurement.packed_bit basis qs j.val j.isLt).symm

section GPU
open GpuDensitySampler GpuDensityEstimate GpuDensityObservable

def lane : ActualGpuEstimate.Lane → ActualGpuSampler.Lane
  | .metal => .metal
  | .cuda => .cuda

def matrix (n : Nat) (s : State Rat) : Matrix := fun i j => s (i * 2^n + j)

-- The same stored amplitudes and row-major indices in both projections.
-- Exact operations are hypotheses here, not consequences of f32 admission.
theorem initial_outer (m : Machine G Rat N T) (n i j : Nat) (inside : j < 2^n)
    (s : Input32) (p : Precision)
    (zero : m.zero = 0) (one : m.one = 1) (cast : m.cast = id)
    (add : m.add = (·+·)) (sub : m.sub = (·-·)) (mul : m.mul = (·*·)) :
    matrix n (initialCell m (2^n) s) i j = CpuDensityEstimateRun.outer s i j ∧
      CpuDensityEstimateRun.outer s i j = CpuDensityEstimateRun.initialized p s i j := by
  have eq := CpuDensityEstimateRun.initial_outer p s i j
  refine ⟨?_, eq⟩
  rw [eq]
  obtain ⟨row,col⟩ := GpuDensityExecution.row_major i j (2^n) inside
  cases s <;> cases p <;>
    simp only [matrix, initialCell, row, col, zero, one, cast, add, sub, mul, id_eq,
      CpuDensityEstimateRun.initialized, CpuDensityEstimateRun.psi, ActualEstimate.outer,
      ActualEstimate.outer32, ActualEstimate.outer64] <;> split <;> rfl

-- Repeated, unsorted and empty target lists need no permutation assumption.
theorem cpu_slot (qs : List Nat) (i : Nat) :
    CpuDensityEstimateRun.slot qs i = NativeDensityCell.extractBits i qs := by
  unfold CpuDensityEstimateRun.slot NativeDensityCell.extractBits
  congr 1
  funext s ⟨q,b⟩
  have bit : (i >>> q) &&& 1 = (i.testBit q).toNat := by
    rw [Nat.shiftRight_eq_div_pow,Nat.and_one_is_mod,Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (i / 2^q) with h | h <;> simp [h]
  dsimp only
  rw [bit]
  cases i.testBit q <;> simp

-- The estimator used to accept an arbitrary executor. Keep the complete
-- estimator request (including terms and budget) at the setup boundary.
def executor (l : ActualGpuEstimate.Lane) (m : Machine G Rat N T) (q : Q G Rat T) :=
  (execute (lane l) m q).map (matrix q.circuit.n)

-- The external boundary only observes a successful read of this allocation
-- after submission and synchronization. Derive the public slot contract from
-- the actual write list, including duplicate terms and the empty request.
def Visible (b : Basis T) (e : Effects T H N) : Prop :=
  ∀ ρ (ts : List T) h done xs,
    e.allocate ρ (ts.length+1) = .ok h →
    (ActualGpuEstimate.writes ts).mapM (e.launch ρ h) = .ok done →
    e.fence h = .ok () → e.read ρ h (ActualGpuEstimate.writes ts) (ts.length+1) = .ok xs →
    xs.length = ts.length+1 ∧ ∀ (j : Nat) t, (ActualGpuEstimate.writes ts)[j]? = some (t,j) →
      xs[j]? = some (cell b e ρ t)

theorem scalar_transfer (b : Basis T) (e : Effects T H N) (visible : Visible b e) :
    GpuDensityEstimate.Transfer b e := by
  intro ρ ts xs ok
  unfold stages at ok
  cases a : e.allocate ρ (ts.length+1) <;> simp [a, Bind.bind, Except.bind] at ok
  rename_i h
  cases q : (ActualGpuEstimate.writes ts).mapM (e.launch ρ h) <;> simp [q] at ok
  rename_i done
  cases f : e.fence h <;> simp [f] at ok
  obtain ⟨size, readAt⟩ := visible ρ ts h done xs a q f ok
  refine ⟨size, fun t j hj => readAt j t ?_⟩
  rw [GpuDensityEstimate.dense] at hj ⊢
  rw [List.getElem?_zipIdx, List.mk_mem_zipIdx_iff_getElem?.mp hj]
  simp

-- The CPU error bound and GPU trace contract use one basis action, including
-- the imaginary phase. Both public validators reject repeated indices.
abbrev Word (n : Nat) := {w : PauliReduction.Word // (∀ t ∈ w, t.2 < n) ∧ PreparedGpuAction.admitted w}

def pauli (n : Nat) : Basis (Word n) where
  n := n
  target w i := (CpuDensityObservable.action i w.val).1
  phase w i := (CpuDensityObservable.action i w.val).2
  valid w i hi := CpuDensityObservable.target_range n i w.val (i,(1,0)) w.property.1 hi

def masked (l : ActualGpuEstimate.Lane) (e : Effects (Word n) H N) : Effects (Word n) H N :=
  {e with leaf := fun ρ t i =>
    let back := match l with
      | .metal => PreparedGpuPauli.Backend.metal
      | .cuda => PreparedGpuPauli.Backend.cuda
    let (column, phase) := PreparedGpuAction.action back (t.elim [] Subtype.val) i
    realProduct phase (ρ i column)}

theorem mask_leaf (l : ActualGpuEstimate.Lane) (e : Effects (Word n) H N)
    (ρ : Matrix) (t : Option (Word n)) (i : Nat) :
    (masked l e).leaf ρ t i = realProduct (t.elim (fun _ => (1,0)) (pauli n).phase i)
      (ρ i (t.elim id (pauli n).target i)) := by
  cases t with
  | none =>
    have empty : PreparedGpuAction.admitted [] := by simp [PreparedGpuAction.admitted]
    simp only [masked, Option.elim, PreparedGpuAction.same_action _ _ _ empty]
    rfl
  | some w =>
    simp only [masked, Option.elim, PreparedGpuAction.same_action _ _ _ w.property.2]
    rfl

abbrev EstimateHooks (G P M E N : Type) (n : Nat) :=
  Leaves (Circuit G) Input32 P M Input32 (Table Rat) (Word n) E (GpuDensityEstimate.Fault N) Matrix

def attachEstimate (l : ActualGpuEstimate.Lane)
    (machines : ActualGpuEstimate.Lane → Machine G Rat N (Word n))
    (e : Effects (Word n) H N) (h : EstimateHooks G P M E N n) : EstimateHooks G P M E N n :=
  let bad := h.publicError .malformed
  {h with
    cpu := fun _ => .error .malformed
    metal := fun q => (executor .metal (machines .metal) q).mapError GpuDensityEstimate.Fault.native
    cuda := fun q => (executor .cuda (machines .cuda) q).mapError GpuDensityEstimate.Fault.native
    finish := fun q ρ => GpuDensityEstimate.finish l (masked l e) ρ q.terms
    missing := bad, normalize := fun _ _ _ => .error bad
    weighted := weight bad, draw := fun _ _ => .error bad}

theorem estimate (l : ActualGpuEstimate.Lane) (n : Nat)
    (machines : ActualGpuEstimate.Lane → Machine G Rat N (Word n))
    (e : Effects (Word n) H N) (r : Request (Circuit G) Input32 P (Word n))
    (h : EstimateHooks G P M E N n) (lookup : P → M) (owners : List (App Rat))
    (apps : List (Placement (Table Rat))) (overhead : Nat)
    (fits : ∀ cap ∈ r.limit, overhead ≤ cap)
    (quota : h.quota r = .ok ()) (material : h.materialize r = .ok lookup)
    (prep : h.prepare r (initial r.input) (materialized r.placements lookup) =
      .ok ((initial r.input).getD .zero, r.limit.map (· - overhead)))
    (copies : (materialized r.placements lookup).mapM (fun row =>
      (h.copy row.2.2).map (row.2.1, ·)) = .ok owners)
    (ordered : (materialized r.placements lookup).mapM (fun (b,qs,k) =>
      (h.copy k).map (b,qs, ·)) = .ok apps)
    (valid : h.validate (native r ((initial r.input).getD .zero) apps
      (r.limit.map (· - overhead))) = .ok ())
    (deviceEq : r.device = ActualGpuEstimate.device l) (mode : r.mode = .estimate)
    (precision : r.precision = .f32) (width : n = r.circuit.n)
    (tail : List (App Rat)) (steps : List (Schedule.GateStep (Option G) (App Rat)))
    (gates : r.circuit.gates = Schedule.native steps) (placed : apps = Schedule.plan 0 tail steps)
    (visible : Visible (pauli n) (masked l e)) :
    let limit := r.limit.map (· - overhead)
    let s := (initial r.input).getD .zero
    let q : Q G Rat (Word n) := ⟨r.circuit,.f32,s,apps,false,askTerms r.terms,limit⟩
    ∃ groups, groups.length = r.circuit.gates.length+1 ∧ GpuDensityExecution.place 0 groups = apps ∧
      (∀ cap ∈ r.limit, q.limit.map (· + overhead) = some cap) ∧
      run r 0 (attachEstimate l machines e h) =
      contract l (pauli n) (masked l e) r.terms h.publicError ((evolution (machines l) q groups).map (matrix n)) := by
  have ⟨sorted,within⟩ := boundaries tail steps
  rw [← gates, ← placed] at within
  rw [← placed] at sorted
  obtain ⟨groups,size,queue⟩ := GpuDensityExecution.place_complete
    (r.circuit.gates.length+1) 0 apps sorted (fun x hx => ⟨Nat.zero_le _, by have := within x hx; omega⟩)
  let limit := r.limit.map (· - overhead)
  let s := (initial r.input).getD .zero
  refine ⟨groups,size,queue,?_,?_⟩
  · intro cap mem
    change (r.limit.map (· - overhead)).map (· + overhead) = some cap
    have bound := fits cap mem
    change r.limit = some cap at mem
    simp [mem, Nat.sub_add_cancel bound]
  trans publicRun l (masked l e) r s apps limit (executor .metal (machines .metal))
    (executor .cuda (machines .cuda)) h.publicError
  · rw [same_call r 0 (attachEstimate l machines e h) s lookup owners apps limit
      (.inr mode) quota material prep copies ordered valid]
    simp only [publicRun, nativeFrame, native, mode, wantsDiagonal,
      ActualDensityFactory.estimateDiagonal, Bool.false_eq_true, ↓reduceIte, deviceEq, attachEstimate]
    cases l <;> simp only [ActualGpuEstimate.device, choose, ActualDensityFactory.chosen] <;>
      split <;> rename_i result eq <;> rw [eq] <;> rfl
  rw [GpuDensityEstimate.public_estimate _ _ _ _ _ _ _ _ _ _ deviceEq mode precision
    (scalar_transfer _ _ visible) (fun ρ t i _ => mask_leaf l e ρ t i)]
  let q : Q G Rat (Word n) := ⟨r.circuit,.f32,(initial r.input).getD .zero,apps,false,askTerms r.terms,limit⟩
  rw [congrArg matrix width, ← scheduled (lane l) (machines l) q groups size queue.symm]
  cases l <;> rfl

theorem identity (l : ActualGpuSampler.Lane) (b : Basis T) (s : State Rat) :
    trace b (matrix b.n s) none = (read l (2^b.n) s).sum := by
  rw [basis_order]
  change rawTrace _ _ id (fun _ => (1,0)) = _
  rw [identity_is_raw_diagonal]
  simp [born, matrix, ← List.sum_toFinset _ List.nodup_range]
  congr 1
  ext i
  simp

-- Both offsets act on the same flat register. Targets keep their declared
-- order, including when the list is not sorted.
theorem axis_bits (n i j : Nat) (qs : List Nat) (k : Fin qs.length)
    (column : j < 2^n) (inside : qs[k.val] < n) :
    let addr := i * 2^n + j
    (NativeUnitary.pack addr ((qs.map (· + n)).map (1 <<< ·))).testBit k.val =
        i.testBit qs[k.val] ∧
    (NativeUnitary.pack addr (qs.map (1 <<< ·))).testBit k.val =
        j.testBit qs[k.val] := by
  dsimp only
  rw [UnitaryProof.packed, UnitaryProof.packed,
    GpuDensityLayout.source_pack_selected _ _ ⟨k.val, by simp⟩,
    GpuDensityLayout.source_pack_selected _ _ k]
  simpa only [List.getElem_map] using GpuDensityExecution.gate_axes n i j qs[k.val] column inside

-- Reuse the ordered matrix kernel and the independent block gather. Both
-- use the same arithmetic leaves, so this comparison requires no exact FP.
section Unitary
variable {F : Type}

def kernel (m : Machine G F N T) (n : Nat) (targets : G → List Nat)
    (coeff : G → State F) (g : G) (offset : Nat) (s : State F) : State F := fun i =>
  let qs := (targets g).map (· + offset)
  ((NativeUnitary.execute (2^(n+n)) (2^qs.length) i (qs.map (1 <<< ·))
    m.zero m.add m.sub m.mul (coeff g) s).map Prod.snd).getD (s i)

def block (m : Machine G F N T) (n : Nat) (qs : List Nat) (coeff s : State F) : State F :=
  fun i => if i < 2^(n+n) then
    UnitaryProof.cpuRow (NativeDensityCell.replaceBits i 0 qs) (NativeDensityCell.extractBits i qs)
      (2^qs.length) qs m.zero m.add m.sub m.mul coeff s
    else s i

theorem unitary_gate (m : Machine G F N T) (c : Circuit G) (l : ActualGpuSampler.Lane)
    (targets : G → List Nat) (coeff : G → State F) (g : G) (b j : Nat) (s : State F)
    (atGate : c.gates[b]? = some (some g)) (distinct : (targets g).Nodup)
    (out : Cursor F)
    (ok : gate {m with pass := kernel m c.n targets coeff} c
      (ActualGpuSampler.offsets c.n l) b (.ok (j,s)) = .ok out) :
    let conj := fun x : State F => fun i => ((x i).1, m.neg (x i).2)
    let left := block m c.n ((targets g).map (· + c.n)) (coeff g) s
    out = (j, conj (block m c.n (targets g) (coeff g) (conj left))) := by
  have row (offset : Nat) : kernel m c.n targets coeff g offset =
      block m c.n ((targets g).map (· + offset)) (coeff g) := by
    have nd := distinct.map (f := (· + offset)) (fun _ _ h => Nat.add_right_cancel h)
    funext x i
    unfold kernel block
    by_cases h : i < 2^(c.n+c.n)
    · simp only [UnitaryProof.generic_cpu_gpu_match_model _ _ _ nd h, h, ↓reduceIte]
      rfl
    · simp [NativeUnitary.execute, h]
  have axes : ActualGpuSampler.offsets c.n l = (c.n,0) := by cases l <;> rfl
  simp only [gate, axes, Bind.bind, Except.bind, atGate, Pure.pure, Except.pure] at ok
  cases a : m.status (.pass b g c.n) <;> simp [a] at ok
  cases a : m.status (.conjugate b false) <;> simp [a] at ok
  cases a : m.status (.pass b g 0) <;> simp [a] at ok
  cases a : m.status (.conjugate b true) <;> simp [a] at ok
  subst out
  simp [row]

end Unitary

-- A gate boundary needs only the two one-axis contracts from the gate
-- executor. Neither contract assumes the combined adjoint action.
theorem gate_action [CommSemiring R] (m : Machine G Rat N T) (c : Circuit G)
    (l : ActualGpuSampler.Lane) (b j : Nat) (g : G) (ρ : State Rat) (u : Kraus.Mat Nat R)
    (decode : State Rat → Kraus.Mat Nat R) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b) (inv : ∀ a, star (star a) = a)
    (left : ∀ s, decode (m.pass g c.n s) = GpuDensityExecution.rows (List.range (2^c.n)) u (decode s))
    (right : ∀ s, decode (m.pass g 0 s) = GpuDensityExecution.columns (List.range (2^c.n)) u (decode s))
    (conj : ∀ s : State Rat, decode (fun i => ((s i).1, m.neg (s i).2)) =
      GpuDensityExecution.conjugate star (decode s))
    (atGate : c.gates[b]? = some (some g))
    (out : Cursor Rat)
    (ok : gate m c (ActualGpuSampler.offsets c.n l) b (.ok (j,ρ)) = .ok out) :
    out.1 = j ∧ decode out.2 = Kraus.branch (List.range (2^c.n)) star u (decode ρ) := by
  have axes : ActualGpuSampler.offsets c.n l = (c.n,0) := by cases l <;> rfl
  simp only [gate, axes, Bind.bind, Except.bind, atGate, Pure.pure, Except.pure] at ok
  cases a : m.status (.pass b g c.n) <;> simp [a] at ok
  cases a : m.status (.conjugate b false) <;> simp [a] at ok
  cases a : m.status (.pass b g 0) <;> simp [a] at ok
  cases a : m.status (.conjugate b true) <;> simp [a] at ok
  subst out
  refine ⟨rfl, ?_⟩
  dsimp only
  rw [conj, right, conj, left, GpuDensityExecution.gate_conjugations _ _ _ _ z add mul inv]

theorem pauli_error (round : Rat → Rat) (ρ : CpuDensityObservable.Matrix) (n : Nat)
    (s : State Rat) (w : Word n) (δ : Rat)
    (cells : CpuDensityObservable.CellBound ρ (matrix n s) (2^n) δ) :
    |CpuDensityObservable.nativePauli round ρ (2^n) w.val - trace (pauli n) (matrix n s) (some w)| ≤
      CpuDensityObservable.pauliRadius round ρ (2^n) w.val δ :=
  CpuDensityObservable.pauli_bound round ρ _ _ w.val δ cells ⟨n,rfl,w.property.1⟩

-- The trace and every Pauli slot pay for both leaf error and each reached
-- addition. No normalization or trace-preservation premise is used.
theorem reduction_error (b : Basis T) (ρ : Matrix) (t : Option T)
    (actual δ : Nat → Rat) (residual ε : Nat → Nat → Rat)
    (leaves : ∀ i < 2^b.n, |actual i - realProduct (t.elim (fun _ => (1,0)) b.phase i)
      (ρ i (t.elim id b.target i))| ≤ δ i)
    (adds : ∀ n i, n < b.n → i < 2^n → |residual n i| ≤ ε n i) :
    |withResidual residual b.n actual - trace b ρ t| ≤
      budget ε b.n + ∑ i ∈ Finset.range (2^b.n), δ i := by
  have valid : ∀ i < 2^b.n, t.elim id b.target i < 2^b.n := by
    cases t with
    | none => exact fun _ hi => hi
    | some x => exact b.valid x
  have bound (n : Nat) (hn : n ≤ b.n) :
      |residualTotal residual n| ≤ budget ε n := by
    unfold budget
    induction n with
    | zero => simp [residualTotal]
    | succ n ih =>
      rw [residualTotal, residualTotal]
      exact (abs_add_le _ _).trans (add_le_add (ih (by omega))
        ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi =>
          adds n i hn (Finset.mem_range.mp hi))))
  rw [aggregate_residual, add_comm, add_sub_assoc, trace, trace_as_leaves _ _ _ _ valid,
    pairwise_covers_each_leaf, ← Finset.sum_sub_distrib]
  exact (abs_add_le _ _).trans (add_le_add (bound _ le_rfl)
    ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi =>
      leaves i (Finset.mem_range.mp hi))))

-- Exact-shadow counterexample. The f32 host mass guard accepts this
-- diagonal, although a single scaled identity has changed the raw trace.
def drift (l : ActualGpuSampler.Lane) : Option (Rat × List Rat) := do
  let k : Rat := 1 + 1/2^20
  let a : App Rat := ([0], ⟨1, fun i => if i = 0 ∨ i = 3 then (k,0) else (0,0)⟩)
  let q : Q Unit Rat := ⟨⟨1,[]⟩,.f32,.zero,[(0,a)],true,[],none⟩
  let ρ ← (execute l Witness.machine q).toOption
  let f ← (GpuDensitySampler.finish l Witness.machine ρ (read l 2 ρ)).toOption
  let h : Host Unit := ⟨(),(),(),fun xs => some xs.sum,id,fun _ _ => .error ()⟩
  let ps ← (normalize h q.circuit .f32 (← f.probabilities)).toOption
  return (f.trace, ps)

set_option maxRecDepth 4096 in
theorem accepted_drift (l : ActualGpuSampler.Lane) :
    drift l = some ((1+1/2^20)^2,[1,0]) ∧ (1+1/2^20 : Rat)^2 ≠ 1 := by
  cases l <;> decide +kernel

end GPU

section CPU
open CpuDensitySampler
variable [CommSemiring R]

def operators (cpu : Cpu G K R N) (p : Precision) : Event G K → List (Matrix R)
  | .inl g => [cpu.unitary p g]
  | .inr (_,qs,k) => cpu.kraus p qs k

-- This is an exact shadow only. No Gram tolerance or mass check is needed
-- to identify the unnormalized histories, even for non-TP steps.
theorem histories (cpu : Cpu G K R N) (q : Native G K) (xs : List (Event G K))
    (m : Matrix R) (z : cpu.star 0 = 0)
    (add : ∀ a b, cpu.star (a+b) = cpu.star a + cpu.star b)
    (mul : ∀ a b, cpu.star (a*b) = cpu.star a * cpu.star b)
    (init : cpu.initErr q.precision q.state = 0)
    (exactStep : ∀ x ∈ xs, ∀ s, cpu.residual q.precision s x = 0)
    (ok : Schedule.visit (callback ActualSampler.commit cpu q.precision (2^q.circuit.qubits))
      (start cpu q) xs = (.Ok (),m)) :
    let basis := List.range (2^q.circuit.qubits)
    let paths := (xs.map (operators cpu q.precision)).foldl
      (fun vs ks => Kraus.paths basis ks vs) [vector cpu q.state]
    m = Kraus.mix cpu.star paths ∧
      diagonal cpu basis.length m = basis.map (fun i => cpu.real (Kraus.mix cpu.star paths i i)) ∧
      (∀ o, Kraus.observe basis o m =
        Kraus.total paths (fun v => Kraus.observe basis o (Kraus.outer cpu.star v))) ∧
      ((∀ ks ∈ xs.map (operators cpu q.precision), ∀ r ∈ basis, ∀ c ∈ basis,
        (Kraus.total ks fun k => Kraus.total basis fun j => k j r * cpu.star (k j c)) =
          if r = c then 1 else 0) → Kraus.trace basis m = Kraus.trace basis (start cpu q)) := by
  let d := 2^q.circuit.qubits
  have first : start cpu q = Kraus.mix cpu.star [vector cpu q.state] := by
    unfold start
    rw [init]
    cases q.state <;> funext i j <;> simp [Kraus.mix, Kraus.total]
  have fold (es : List (Event G K)) (s : Matrix R)
      (zero : ∀ x ∈ es, ∀ a, cpu.residual q.precision a x = 0) :
      es.foldl (destination cpu q.precision d) s =
        (es.map (operators cpu q.precision)).foldl
          (fun a ks => Kraus.channel (List.range d) cpu.star ks a) s := by
    induction es generalizing s with
    | nil => rfl
    | cons x es ih =>
      rw [List.foldl_cons, ih _ (fun y hy => zero y (by simp [hy])), List.map_cons, List.foldl_cons]
      have h := zero x List.mem_cons_self s
      cases x <;> simp [destination, operators, h]
  rw [current] at ok
  have h := committed cpu q.precision d xs _ m ok
  rw [fold xs _ exactStep, first, Kraus.sequence_mix _ _ z add mul] at h
  refine ⟨h, ?_, ?_, ?_⟩
  · rw [basis_order, List.length_range, h]
  · rw [h]
    exact fun o => Kraus.observe_mix _ _ o _
  · intro tp
    have keep (steps : List (List (Matrix R))) (s : Matrix R)
        (valid : ∀ ks ∈ steps, ∀ r ∈ List.range d, ∀ c ∈ List.range d,
          (Kraus.total ks fun k => Kraus.total (List.range d) fun j => k j r * cpu.star (k j c)) =
            if r = c then 1 else 0) :
        Kraus.trace (List.range d) (steps.foldl
          (fun a ks => Kraus.channel (List.range d) cpu.star ks a) s) = Kraus.trace (List.range d) s := by
      induction steps generalizing s with
      | nil => rfl
      | cons ks steps ih =>
        rw [List.foldl_cons, ih _ (fun x hx => valid x (by simp [hx])),
          Kraus.trace_preserved _ _ _ _ List.nodup_range (valid ks List.mem_cons_self)]
    rw [h, ← Kraus.sequence_mix _ _ z add mul, keep _ _ tp, ← first]

end CPU

section Sampling
-- The upstream call is opaque. Qulomb chooses the arguments, retains the
-- returned generator and publishes precisely the positive slots, in order.
theorem counts (r : Request Ckt X P T)
    (h : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N S)
    (cap : Nat → Except E Unit) (shots : Nat) (fresh g next : R)
    (draw : HostDraw R E)
    (positive : 0 < shots) (allowed : cap shots = .ok ()) (mode : r.mode = .standard)
    (frame : Frame) (raw ps : List Rat)
    (formed : prepareFrame r h = .ok frame) (diag : frame.probabilities = some raw)
    (valid : h.normalize r.circuit r.precision raw = .ok ps)
    (result : Except E (List Nat)) (called : draw g ps shots = (next, result))
    (contract : ∀ ns, result = .ok ns → ns.length = ps.length ∧ ns.sum = shots) :
    let out := result.map (fun ns => Public.standard (TerminalPayload.sparseRows 0 ns))
    retainedCall fresh draw g (densityReady r h cap (.ok shots)) = (next, 1, out) ∧
      run r shots { h with draw := fun xs n => (draw g xs n).2 } = out ∧
      ∀ ns, result = .ok ns →
        ∃ rows, out = .ok (.standard rows) ∧ rows.Pairwise (fun a b => a.1 < b.1) ∧
          (rows.map Prod.snd).sum = shots ∧
          ∀ k n, (k,n) ∈ rows ↔ k < ps.length ∧ ns[k]? = some n ∧ 0 < n := by
  refine ⟨?_, ?_, ?_⟩
  · rw [observed_density_ready r h cap shots frame raw ps positive allowed formed diag valid]
    exact draw_return_is_retained fresh g next draw ps shots result called
  · have same : prepareFrame r { h with draw := fun xs n => (draw g xs n).2 } = .ok frame := formed
    simp only [run, Nat.ne_of_gt positive, ite_false, same, Bind.bind, Except.bind,
      deliver, mode, diag, valid, called]
    cases result <;> rfl
  · intro ns returned
    obtain ⟨size, mass⟩ := contract ns returned
    obtain ⟨rows, encoded, keys⟩ := TerminalPayload.standard_public ps (fun _ => ns) shots size mass
    refine ⟨rows, ?_, keys⟩
    rw [returned]
    have eq : TerminalPayload.sparseRows 0 ns = rows := by
      simpa [TerminalPayload.standard, Except.map] using encoded
    rw [← eq]
    rfl

-- Includes the first resource, execution or transfer error selected by
-- prepareFrame. A later normalization or draw cannot replace it.
theorem refused (r : Request Ckt X P T)
    (h : Leaves Ckt X P M (InitialPlanes F32 F64) K T E N S)
    (cap : Nat → Except E Unit) (shots : Nat) (fresh g : R) (draw : HostDraw R E)
    (positive : 0 < shots) (allowed : cap shots = .ok ()) (err : E)
    (failed : prepareFrame r h = .error err) :
    run r shots h = .error err ∧
      (r.mode = .standard → retainedCall fresh draw g (densityReady r h cap (.ok shots)) =
        (g,0,.error err)) := by
  simp [run, densityReady, readyToDraw, ActualDensityFactory.sourceShotValidation,
    Nat.ne_of_gt positive, allowed, failed, Bind.bind, Except.bind, retainedCall]

end Sampling

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for thm in [``boundaries, ``target_order, ``initial_outer, ``cpu_slot, ``scalar_transfer, ``mask_leaf, ``estimate, ``identity,
      ``axis_bits, ``unitary_gate, ``gate_action, ``reduction_error, ``pauli_error, ``accepted_drift, ``histories, ``counts, ``DensityPayload.public_rows, ``refused] do
    let extra := (← Lean.collectAxioms thm).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do Lean.throwError m!"{thm}: unexpected axioms {extra}"
  Lean.logInfo "Density join checked"

end DensityJoin
