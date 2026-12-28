import CpuSelection
import QuriDispatch

namespace DistributionImage.Entry
open Aeneas.Std CpuWrites CpuGateBoundary CpuPayload DistributionQuri DistributionQuri.Dispatch
open AcceptedBranches GateLoop.simulator.cpu.sequence
variable {E F : Type} {n : Nat}

def named : MetalEntry.Named → CpuNamed.Named
  | .X => .X
  | .Y => .Y
  | .Z => .Z
  | .H => .H
  | .S => .S
  | .Sdag => .Sdag
  | .T => .T
  | .Tdag => .Tdag
  | .Rx a => .Rx a
  | .Ry a => .Ry a
  | .Rz a => .Rz a
  | .SqrtX => .SqrtX
  | .SqrtXdag => .SqrtXdag
  | .SqrtY => .SqrtY
  | .SqrtYdag => .SqrtYdag
  | .U1 a => .U1 a
  | .U2 a b => .U2 a b
  | .U3 a b c => .U3 a b c

theorem named_source (g : MetalEntry.Named) (r : Rat → Rat) (trig : Rat → Rat × Rat) (h : Rat) :
    CpuNamed.eligible (named g) = MetalEntry.eligible g ∧
    CpuNamed.coefficients r trig h (named g) = MetalEntry.coefficients r trig h g := by
  cases g <;> exact ⟨rfl,rfl⟩

#print axioms named_source

def axis : MetalPauliRotation.Axis → PauliBasis.Axis
  | .x => .X
  | .y => .Y
  | .z => .Z

def wire (q : Nat) : Option Usize :=
  if h : q < 2^UScalarTy.Usize.numBits then some (Usize.ofNatCore q h) else none

-- Only the representation bounds are checked here. The builder has already
-- checked the circuit and matrix. No operation table is supplied by the caller.
def operand (ctx : Context E) (n k : Nat) : MetalEntry.Source → Option (Operand n)
  | .named q g => (wire q).map fun t => .named ctx t (named g)
  | .global a => some (.globalPhase ctx a)
  | .cz a b => if h : a < n ∧ b < n then some (.exactGate (.cz ⟨a,h.1⟩ ⟨b,h.2⟩)) else none
  | .cnot a b d => if h : a < n ∧ b < n then some (.exactGate (.cnot ⟨a,h.1⟩ ⟨b,h.2⟩ d)) else none
  | .swap a b d => if h : a < n ∧ b < n then some (.exactGate (.swap ⟨a,h.1⟩ ⟨b,h.2⟩ d)) else none
  | .toffoli a b c d => if h : a < n ∧ b < n ∧ c < n then
      some (.exactGate (.toffoli ⟨a,h.1⟩ ⟨b,h.2.1⟩ ⟨c,h.2.2⟩ d)) else none
  | .controlled cs q _ m => if h : q < n then
      some (.control ⟨q,h⟩ cs (fun j => (m j).1,fun j => (m j).2)) else none
  | .pauli xs => (xs.mapM fun (x : Nat × MetalPauliRotation.Axis) => do
      let t ← wire x.1
      if h : t.val < n then some ((axis x.2,⟨t,h⟩) : AxisSite n)
      else none).map Operand.axes
  | .rotation xs a =>
    let sites := xs.map fun x => (axis x.2,x.1)
    if h : ∀ s ∈ sites, s.2 < n then some (.rotation ctx sites h a) else none
  | .unitary qs _ _ p => do
    let ts ← qs.mapM wire
    let ids := ts.map fun t => t.val
    let size := 2^ts.length * 2^ts.length
    if h : ids.Nodup ∧ ∀ q ∈ ids, q < n then
      let u : Operand.Payload n := ⟨ts,h.1,h.2,p.double,(List.range size).map p.re,
        (List.range size).map p.im,by simp [size],by simp [size]⟩
      some (u.classify ctx k)
    else none

def convert (bits : Nat) (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) :=
  let steps := (raw.map (fields bits)).map (stateStep ∘ dispatch math false h.n)
  (scan (NativeCall.effects h) (fun x => NativeCall.convert m h.n x.2 x.1) [] steps).bind
    fun ys => (circuit h m ys).mapError Sum.inr

def materialize (ctx : Context E) (b : GatePlan.Body) :=
  b.gates.zipIdx.mapM fun x => operand ctx b.n x.2 x.1

-- Classify before narrowing. Equal stored coefficients can have different
-- source families, so a policy on the decoded Operand alone is insufficient.
open MetalEntry in
def family : Source → PlanModel.Family
  | .named _ g => if eligible g then .eligible true else .notDiagonal true
  | .global _ | .cz .. => .eligible true
  | .pauli xs | .rotation xs _ => if allZ xs then .eligible true else .notDiagonal false
  | .controlled _ _ _ m => if strict 2 m then .eligible true else .notDiagonal false
  | .unitary qs _ _ p =>
    if strict (2^qs.length) p.atCell then
      if qs.length ≤ 2 then .eligible true else .outOfInventory
    else .notDiagonal (qs.length == 1)
  | _ => .notDiagonal false

def blocks (b : GatePlan.Body) (gs : List (Operand b.n)) :=
  (Refinement.collect (family ∘ Prod.fst) (b.gates.zip gs)).map fun block =>
    PlanModel.Block.mk block.kind (block.payload.map Prod.snd)

def precision (ctx : Context E) : CpuReturnReentry.Precision :=
  match ctx.precision with | .f32 => .f32 | .f64 => .f64

def width (ctx : Context E) := if wide ctx.precision then 16 else 8

theorem origin (bits : Nat) (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) (b : GatePlan.Body) (ok : convert bits math h m raw = .ok b) :
    let steps := (raw.map (fields bits)).map (stateStep ∘ dispatch math false h.n)
    NativeCall.snapshot h ((steps.filterMap fun x => x.toOption.join).zipIdx.map
      fun x => NativeCall.convert m h.n x.2 x.1) = .ok b := by
  intro steps
  unfold convert at ok
  dsimp only at ok
  cases scanned : scan (NativeCall.effects h) (fun x => NativeCall.convert m h.n x.2 x.1)
      [] steps with
  | error => rw [scanned] at ok; contradiction
  | ok ys =>
    rw [scanned] at ok
    rw [← state math h m (raw.map (fields bits)) ys scanned]
    cases built : circuit h m ys <;> simp [built,Except.bind,Except.mapError] at ok
    exact congrArg Except.ok ok

private theorem mapped {α β : Type} (f : α → Option β) (xs : List α) (ys : List β)
    (ok : xs.mapM f = some ys) : List.Forall₂ (fun x y => f x = some y) xs ys := by
  induction xs generalizing ys with
  | nil => cases ok; exact .nil
  | cons x xs ih =>
    rw [List.mapM_cons] at ok
    cases e : f x <;> rw [e] at ok
    · contradiction
    cases t : xs.mapM f <;> rw [t] at ok
    · contradiction
    cases ok
    exact .cons e (ih _ t)

private def sourceAxis : MetalPauliRotation.Axis → PauliBasis.Axis
  | .x => .X
  | .y => .Y
  | .z => .Z

private theorem axes_eq : axis = sourceAxis := by funext a; cases a <;> rfl

-- Compare with the CPU accessors independently of the option-valued decoder.
def Represents (ctx : Context E) (k : Nat) (g : Operand n) : MetalEntry.Source → Prop
  | .named q a => ∃ t, wire q = some t ∧ g = .single t (Operand.namedMatrix ctx (named a))
  | .global a => g = .phase (Operand.trig ctx a)
  | .cz a b => ∃ h : a < n ∧ b < n, g = .exactGate (.cz ⟨a,h.1⟩ ⟨b,h.2⟩)
  | .cnot a b d => ∃ h : a < n ∧ b < n, g = .exactGate (.cnot ⟨a,h.1⟩ ⟨b,h.2⟩ d)
  | .swap a b d => ∃ h : a < n ∧ b < n, g = .exactGate (.swap ⟨a,h.1⟩ ⟨b,h.2⟩ d)
  | .toffoli a b c d => ∃ h : a < n ∧ b < n ∧ c < n,
      g = .exactGate (.toffoli ⟨a,h.1⟩ ⟨b,h.2.1⟩ ⟨c,h.2.2⟩ d)
  | .controlled cs q _ m => ∃ h : q < n,
      g = .control ⟨q,h⟩ cs (fun j => (m j).1,fun j => (m j).2)
  | .pauli xs => ∃ sites, g = .axes sites ∧
      List.Forall₂ (fun x t => wire x.1 = some t.2.val ∧ t.1 = sourceAxis x.2) xs sites
  | .rotation xs a =>
    let sites := xs.map fun x => (sourceAxis x.2,x.1)
    let phase := Operand.trig ctx (ctx.double (a / 2))
    ∃ h, g = .rotate ⟨sites,h,phase.1,phase.2⟩
  | .unitary qs _ _ p => ∃ u : Operand.Payload n,
      qs.mapM wire = some u.targets ∧ u.stored64 = p.double ∧
      u.re = (List.range (2^qs.length * 2^qs.length)).map p.re ∧
      u.im = (List.range (2^qs.length * 2^qs.length)).map p.im ∧ g = u.classify ctx k

theorem represents (ctx : Context E) (k : Nat) (x : MetalEntry.Source) (g : Operand n)
    (ok : operand ctx n k x = some g) : Represents ctx k g x := by
  cases x <;> simp only [operand,Represents,axes_eq,Option.map_eq_some_iff] at ok ⊢
  case named => obtain ⟨t,w,rfl⟩ := ok; exact ⟨t,w,rfl⟩
  case global => cases ok; rfl
  case pauli xs =>
    obtain ⟨sites,e,rfl⟩ := ok
    refine ⟨sites,rfl,(mapped _ _ _ e).imp ?_⟩
    intro x t eq
    simp only [Bind.bind,Option.bind_eq_some_iff] at eq
    obtain ⟨w,hw,eq⟩ := eq
    split at eq <;> cases eq
    exact ⟨hw,rfl⟩
  case unitary qs _ _ p =>
    simp only [Bind.bind,Option.bind_eq_some_iff] at ok
    obtain ⟨ts,e,ok⟩ := ok
    split at ok <;> cases ok
    have len := (mapped _ _ _ e).length_eq
    exact ⟨_,e,rfl,by simp [len],by simp [len],rfl⟩
  all_goals split at ok <;> cases ok; exact ⟨by assumption,rfl⟩

#print axioms represents

theorem position (ctx : Context E) (b : GatePlan.Body) (gs : List (Operand b.n))
    (ok : materialize ctx b = some gs) :
    List.Forall₂ (fun x g => operand ctx b.n x.2 x.1 = some g) b.gates.zipIdx gs := by
  exact mapped (fun x : MetalEntry.Source × Nat => operand ctx b.n x.2 x.1) _ _ ok

theorem block_order (ctx : Context E) (b : GatePlan.Body) (gs : List (Operand b.n))
    (ok : materialize ctx b = some gs) :
    (blocks b gs).flatMap PlanModel.Block.payload = gs := by
  have size := (position ctx b gs ok).length_eq
  rw [List.length_zipIdx] at size
  have covered := congrArg (List.map Prod.snd)
    (PlanModel.source_order (family ∘ Prod.fst) (b.gates.zip gs))
  rw [List.map_snd_zip size.ge] at covered
  simpa only [blocks,Refinement.collected,List.flatMap_map,Function.comp_def,List.map_flatMap] using covered

private theorem copied (h : NativeCall.Host) (xs ys : List MetalEntry.Source)
    (ok : HostSnapshot.copies (fun g => (h.copy g).map fun _ => g) xs = .ok ys) :
    xs = ys := by
  induction xs generalizing ys with
  | nil => cases ok; rfl
  | cons g gs ih =>
    rw [HostSnapshot.copies] at ok
    cases head : h.copy g <;> rw [head] at ok
    · contradiction
    cases tail : HostSnapshot.copies (fun g => (h.copy g).map fun _ => g) gs <;> rw [tail] at ok
    · contradiction
    cases ok
    exact congrArg (g :: ·) (ih _ tail)

theorem snapshot_order (h : NativeCall.Host) (items : List NativeCall.Item)
    (b : GatePlan.Body) (ok : NativeCall.snapshot h items = .ok b) :
    b.n = h.n ∧ items = b.gates.map Except.ok := by
  unfold NativeCall.snapshot at ok
  cases read : items.mapM id <;> rw [read] at ok
  · contradiction
  rename_i gs
  simp only [GateCache.BuilderLifecycle.build,GateCache.HostSnapshot.source_snapshot_order,
    Bind.bind,Except.bind] at ok
  cases prep : h.prepare gs <;> rw [prep] at ok
  · contradiction
  cases saved : HostSnapshot.copies (fun g => (h.copy g).map fun _ => g) gs <;> rw [saved] at ok
  · contradiction
  cases ok
  obtain rfl := copied h _ _ saved
  refine ⟨rfl,?_⟩
  change items = gs.map Except.ok
  clear prep saved
  induction items generalizing gs with
  | nil => cases read; rfl
  | cons x xs ih =>
    rw [List.mapM_cons] at read
    cases x <;> try contradiction
    cases tail : xs.mapM id <;> rw [tail] at read
    · contradiction
    cases read
    exact congrArg (_ :: ·) (ih _ tail)

#print axioms block_order
#print axioms snapshot_order

def plan (builder : Builder E) (ctx : Context E) (b : GatePlan.Body)
    (gs : List (Operand b.n)) (fusion : Bool) :=
  if fusion then (lowerBlocks builder ctx (blocks b gs)).map some else .ok none

def values (ctx : Context E) (n : Nat) (planes : Planes) (basis : Option (Fin (2^n))) :=
  basis.elim (decode n (decodeRow (precision ctx)) planes) fun j i => if i = j then (1,0) else (0,0)

open PlanModel NativePlan

private def compatible (ctx : Context E) (s : MetalEntry.Source) (g : Operand n) :=
  (contract (family s) = .fused → ∃ t m, g = .single t m) ∧
  (contract (family s) = .diagonal → Operand.valid ctx (.diagonal [g]))

private theorem axesZ (xs : MetalAction.Sites) (z : MetalEntry.allZ xs = true)
    (x : Nat × MetalPauliRotation.Axis) (mem : x ∈ xs) : axis x.2 = .Z := by
  have h := List.all_eq_true.mp z x mem
  rcases x with ⟨q,a⟩
  cases a <;> first | rfl | contradiction

private theorem shapes (ctx : Context E) (k : Nat) (s : MetalEntry.Source) (g : Operand n)
    (ok : operand ctx n k s = some g) : compatible ctx s g := by
  cases s <;> simp only [operand] at ok
  case pauli xs =>
    obtain ⟨ys,read,rfl⟩ := Option.map_eq_some_iff.mp ok
    by_cases z : MetalEntry.allZ xs = true <;> simp [compatible,family,z,contract,Operand.valid]
    intro a t ht ha
    obtain ⟨i,hi,atIndex⟩ := List.getElem_of_mem ha
    obtain ⟨len,rel⟩ := List.forall₂_iff_get.mp (mapped _ _ _ read)
    have ix : i < xs.length := len.symm ▸ hi
    have eq := rel i ix hi
    simp only [List.get_eq_getElem] at eq
    cases w : wire xs[i].1 <;> simp [w] at eq
    obtain ⟨_,e⟩ := eq
    rw [atIndex] at e
    simp at e
    rw [← e.1]
    exact axesZ xs z _ (List.getElem_mem ix)
  case rotation xs a =>
    split at ok <;> cases ok
    by_cases z : MetalEntry.allZ xs = true <;>
      simp [compatible,family,z,Operand.rotation,contract,Operand.valid]
    intro ax q label mem eq
    have h := axesZ xs z (q,label) mem
    simp_all
  case unitary qs nd live p =>
    cases w : qs.mapM wire <;> simp [w] at ok
    rename_i ts
    have len := (mapped _ _ _ w).length_eq
    obtain ⟨_,rfl⟩ := ok
    simp only [compatible,family,Operand.Payload.classify,len]
    split_ifs <;> simp_all [contract,Operand.valid]
    rename_i _ one _
    rw [show (ts.length == 1) = false from beq_eq_false_iff_ne.mpr one]
    decide
  all_goals
    simp only [compatible,family]
    first | (obtain ⟨t,_,rfl⟩ := Option.map_eq_some_iff.mp ok)
          | (split at ok <;> cases ok)
          | cases ok
    try split_ifs
    all_goals simp [contract,Operand.valid,Operand.named,Operand.globalPhase]

private theorem collectedShape {G : Type} (p : G → Family) (xs : List G) (b : Block G)
    (mem : b ∈ Refinement.collect p xs) :
    (∀ g ∈ b.payload, contract (p g) = b.kind) ∧
    (b.kind ≠ .fused → b.kind ≠ .diagonal → ∃ g, b.payload = [g]) := by
  cases hx : xs with
  | nil => simp [hx,Refinement.collect] at mem
  | cons x tail =>
    rw [hx,Refinement.collect] at mem
    rcases List.mem_cons.mp mem with rfl | later
    · cases k : contract (p x) <;> simp [Refinement.next_matches_contract,PlanModel.next,k]
      all_goals
        have run := (Refinement.does_not_cross_boundary p x tail _ k (by simp)).1
        simp only [membership,beq_iff_eq,Refinement.next_matches_contract,PlanModel.next,k] at run
        exact fun a ha => run a (List.mem_cons_of_mem _ ha)
    · exact collectedShape p _ b later
termination_by xs.length
decreasing_by rw [hx]; exact (Refinement.source_cursor_contract p x tail).2.2

private def good (ctx : Context E) (b : Block (Operand n)) : Prop :=
  (b.kind = .fused → ∀ g ∈ b.payload, ∃ t m, g = .single t m) ∧
  (b.kind = .diagonal → Operand.valid ctx (.diagonal b.payload)) ∧
  (b.kind ≠ .fused → b.kind ≠ .diagonal → ∃ g, b.payload = [g])

private theorem blocksGood (ctx : Context E) (b : GatePlan.Body) (gs : List (Operand b.n))
    (ok : materialize ctx b = some gs) : ∀ block ∈ blocks b gs, good ctx block := by
  have rel : List.Forall₂ (compatible ctx) b.gates gs := by
    have lifted : List.Forall₂ (compatible ctx) (b.gates.zipIdx.map Prod.fst) gs :=
      List.forall₂_map_left_iff.mpr ((position ctx b gs ok).imp fun _ _ e => shapes _ _ _ _ e)
    rwa [List.zipIdx_map_fst] at lifted
  intro block mem
  obtain ⟨src,member,rfl⟩ := List.mem_map.mp mem
  obtain ⟨kind,single⟩ := collectedShape _ _ _ member
  have inside (x) (hx : x ∈ src.payload) : compatible ctx x.1 x.2 := by
    apply (List.forall₂_iff_zip.mp rel).2
    have cover := PlanModel.source_order (family ∘ Prod.fst) (b.gates.zip gs)
    rw [← Refinement.collected] at cover
    rw [← cover]
    exact List.mem_flatMap.mpr ⟨src,member,hx⟩
  refine ⟨?_,?_,?_⟩
  · intro fused g hg
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hg
    exact (inside x hx).1 ((kind x hx).trans fused)
  · intro diag g hg
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hg
    exact (inside x hx).2 ((kind x hx).trans diag) _ (List.mem_singleton_self _)
  · intro nf nd
    obtain ⟨x,hx⟩ := single nf nd
    exact ⟨x.2,by simp [hx]⟩

private theorem foldValid {A : Type} (ctx : Context E)
    (step : List (Operand.Op n) → A → Except E (List (Operand.Op n))) (xs : List A)
    (preserve : ∀ x ∈ xs, ∀ before after, step before x = .ok after →
      (∀ g ∈ before, Operand.valid ctx g) → ∀ g ∈ after, Operand.valid ctx g)
    (before after : List (Operand.Op n)) (ok : xs.foldlM step before = .ok after)
    (start : ∀ g ∈ before, Operand.valid ctx g) : ∀ g ∈ after, Operand.valid ctx g := by
  induction xs generalizing before with
  | nil => cases ok; exact start
  | cons x xs ih =>
    rw [List.foldlM_cons] at ok
    cases h : step before x <;> rw [h] at ok
    · contradiction
    exact ih (fun y hy => preserve y (List.mem_cons_of_mem _ hy)) _ ok
      (preserve x (by simp) _ _ h start)

private theorem emitValid (ctx : Context E) (b : Block (Operand n)) (shape : good ctx b)
    (targets : Block (Operand n) → List Usize) (reserve : Nat → Except E Unit)
    (compose : Block (Operand n) → Usize → Except Unit (Option CpuPlannedOutcome.Coefficients))
    (bad missing : E) (ops : List (Operand.Op n))
    (ok : cpuBlock (wide ctx.precision) targets reserve compose bad missing b = .ok ops) :
    ∀ g ∈ ops, Operand.valid ctx g := by
  cases kind : b.kind with
  | diagonal =>
    simp [cpuBlock,kind] at ok
    subst ops
    simpa using shape.2.1 kind
  | fused =>
    cases prec : ctx.precision with
    | f64 =>
      simp [cpuBlock,kind,prec,wide,Refinement.f64_exec_source_order] at ok
      subst ops
      intro g hg
      obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hg
      exact ⟨prec,shape.1 kind x hx⟩
    | f32 =>
      cases h : reserve (targets b).length <;>
        simp [cpuBlock,kind,prec,wide,h,Bind.bind,Except.bind] at ok
      refine foldValid ctx _ _ ?_ [] ops ok (by simp)
      intro t _ before after made prior
      unfold cpuTarget at made
      split at made <;> cases made
      exact List.forall_mem_append.mpr ⟨prior,by simpa only [List.forall_mem_singleton,Operand.valid] using prec⟩
  | _ =>
    simp [cpuBlock,kind] at ok
    subst ops
    simpa only [List.forall_mem_singleton,Operand.valid] using
      shape.2.2 (by simp [kind]) (by simp [kind])

private theorem lowerValid (builder : Builder E) (ctx : Context E) (bs : List (Block (Operand n)))
    (shape : ∀ b ∈ bs, good ctx b) (ops : List (Operand.Op n))
    (ok : lowerBlocks builder ctx bs = .ok ops) : ∀ g ∈ ops, Operand.valid ctx g := by
  simp only [lowerBlocks,cpuPublish,cpuLower,Bind.bind,Except.bind] at ok
  split at ok <;> try contradiction
  rename_i out made
  split at ok <;> cases ok
  split at made <;> try contradiction
  split at made <;> try contradiction
  refine foldValid ctx _ bs ?_ [] ops made (by simp)
  intro b mem before after emitted prior
  unfold cpuAppend at emitted
  simp only [Bind.bind,Except.bind] at emitted
  split at emitted <;> cases emitted
  rename_i chunk success
  exact List.forall_mem_append.mpr ⟨prior,emitValid ctx b (shape b mem) _ _ _ _ _ chunk success⟩

-- Successful publication already implies the tag and payload invariants.
-- No validation pass is added to the executable model.
theorem owner_valid (builder : Builder E) (ctx : Context E) (b : GatePlan.Body)
    (gs : List (Operand b.n)) (made : materialize ctx b = some gs)
    (fusion : Bool) (ops : Option (Slice (Operand.Op b.n)))
    (built : plan builder ctx b gs fusion = .ok (ops.map Slice.val)) :
    ∀ xs, ops = some xs → ∀ g ∈ xs.val, Operand.valid ctx g := by
  rintro xs rfl
  cases fusion with
  | false => simp [plan] at built
  | true =>
    cases h : lowerBlocks builder ctx (blocks b gs) <;> simp [plan,h,Except.map] at built
    subst_vars
    exact lowerValid builder ctx _ (blocksGood ctx b gs made) _ h

#print axioms owner_valid

theorem accepted (bits : Nat) (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) (b : GatePlan.Body) (converted : convert bits math h m raw = .ok b)
    (ctx : Context E) (gs : Slice (Operand b.n)) (made : materialize ctx b = some gs.val)
    (rn : Rat → Rat) (r : Ports E) (rows : CpuContinuation.Rows) (planes : Planes)
    (basis : Option (Fin (2^b.n))) (split : basis = none →
      request rn r 64 b.n (precision ctx) (prec (precision ctx)) rows = .ok planes)
    (builder : Builder E) (fusion : Bool) (ops : Option (Slice (Operand.Op b.n)))
    (built : plan builder ctx b gs.val fusion = .ok (ops.map Slice.val))
    (mismatch : E) (host : Nat → Except E Unit) (translate : E → F) :
    let steps := (raw.map (fields bits)).map (stateStep ∘ dispatch math false h.n)
    let v := values ctx b.n planes basis
    let actual := Closure.run ctx ctx.precision mismatch (banks (input v)) gs ops
    let run := match ops with
      | none => execute (fun x g => outcome (Operand.effect ctx false x g)) gs.val v
      | some xs => outcome (GateOrder.visit (Operand.planned ctx) (input v) xs.val)
    let driver := match ops with
      | none => try_gates (Operand.callback ctx) gs (input v)
      | some xs => try_gates (Operand.planCallback ctx) xs (input v)
    b.n = h.n ∧
    (steps.filterMap fun x => x.toOption.join).zipIdx.map
      (fun x => NativeCall.convert m h.n x.2 x.1) = b.gates.map Except.ok ∧
    (blocks b gs.val).flatMap PlanModel.Block.payload = gs.val ∧
    List.Forall₂ (fun x g => Represents ctx x.2 g x.1) b.gates.zipIdx gs.val ∧
    (if fusion then (lowerBlocks builder ctx (blocks b gs.val)).map some else .ok none) =
      .ok (ops.map Slice.val) ∧
    (basis = none → ∀ i : Fin (2^b.n), ∃ z, rows[i.val]? = some z ∧
      input v (i,false) = number (precision ctx) z.1 ∧
      input v (i,true) = number (precision ctx) z.2) ∧
    WP.spec driver (Connected host (width ctx) translate actual run) := by
  intro steps v actual run driver
  obtain ⟨size,order⟩ := snapshot_order h _ b (origin bits math h m raw b converted)
  refine ⟨size,order,block_order ctx b gs.val made,
    (position ctx b gs.val made).imp (fun _ _ => represents ctx _ _ _),built,?_,?_⟩
  · intro zero
    let q : Request := ⟨0,b.n,precision ctx,planes,fusion⟩
    simpa only [v,values,zero,Option.elim,decoded,q] using
      Selection.stored rn r q (precision ctx) rfl rows (split zero)
  · have valid := owner_valid builder ctx b gs.val made fusion ops built
    have same := Selection.connected_call ctx mismatch gs ops v host (width ctx) translate valid
    unfold driver actual run
    cases ops <;> exact same

#print axioms accepted
-- The dependent result keeps the width, two planes and both slices together.
-- Representation failures are proof-domain failures, not public exceptions.
structure Call where
  body : GatePlan.Body
  planes : Planes
  gates : Slice (Operand body.n)
  ops : Option (Slice (Operand.Op body.n))

inductive Stop (E : Type) where
  | conversion (e : Fault ⊕ NativeCall.Error)
  | copy (e : E)
  | initial (e : AcceptedBranches.Failure E)
  | representation
  | lowering (e : E)

def slice {α : Type} (xs : List α) : Except (Stop E) (Slice α) :=
  if h : xs.length ≤ Usize.max then .ok (Slice.from xs h) else .error .representation

def lowerCall (ctx : Context E) (builder : Builder E) (fusion : Bool) (b : GatePlan.Body)
    (planes : Planes) : Except (Stop E) Call := do
  let some gates := materialize ctx b | throw .representation
  let gs ← slice gates
  let lowered ← (plan builder ctx b gs.val fusion).mapError Stop.lowering
  match lowered with
  | none => return ⟨b,planes,gs,none⟩
  | some ops => return ⟨b,planes,gs,some (← slice ops)⟩

def vectorCall (ctx : Context E) (rn : Rat → Rat) (r : Ports E)
    (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows) (builder : Builder E)
    (fusion : Bool) (b : GatePlan.Body) : Except (Stop E) Call := do
  let p := precision ctx
  let rows := xs.map (castPair (cast.component (DistributionArray.selected p)))
  let planes ← (request rn r 64 b.n p (prec p) rows).mapError Stop.initial
  lowerCall ctx builder fusion b planes

def issue (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) (ctx : Context E) (rn : Rat → Rat) (r : Ports E)
    (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows) (builder : Builder E)
    (fusion : Bool) : Except (Stop E) Call := do
  let b ← (convert 64 math h m raw).mapError Stop.conversion
  let _ ← r.copy.mapError Stop.copy
  vectorCall ctx rn r cast xs builder fusion b

theorem issued (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) (ctx : Context E) (rn : Rat → Rat) (r : Ports E)
    (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows) (builder : Builder E)
    (fusion : Bool) (c : Call)
    (ok : issue math h m raw ctx rn r cast xs builder fusion = .ok c) :
    let p := precision ctx
    let rows := xs.map (castPair (cast.component (DistributionArray.selected p)))
    convert 64 math h m raw = .ok c.body ∧ r.copy = .ok () ∧
    request rn r 64 c.body.n p (prec p) rows = .ok c.planes ∧
    materialize ctx c.body = some c.gates.val ∧
    plan builder ctx c.body c.gates.val fusion = .ok (c.ops.map Slice.val) := by
  intro p rows
  unfold issue vectorCall lowerCall at ok
  cases hc : convert 64 math h m raw <;> rw [hc] at ok
  · contradiction
  rename_i b
  cases copy : r.copy <;> simp only [copy,Except.mapError,Bind.bind,Except.bind] at ok
  · contradiction
  cases init : request rn r 64 b.n p (prec p) rows <;> rw [init] at ok
  · contradiction
  cases mat : materialize ctx b <;> rw [mat] at ok
  · contradiction
  rename_i gates
  dsimp only at ok
  cases hg : slice (E := E) gates <;> rw [hg] at ok
  · contradiction
  rename_i gs
  have same : gs.val = gates := by
    unfold slice at hg
    split at hg <;> cases hg
    exact Slice.from_val ..
  dsimp only at ok
  cases hp : plan builder ctx b gs.val fusion <;> rw [hp] at ok
  · contradiction
  rename_i result
  cases result with
  | none => cases ok; exact ⟨rfl,rfl,init,by rw [same]; exact mat,hp⟩
  | some ops =>
    dsimp only at ok
    cases hs : slice (E := E) ops <;> rw [hs] at ok
    · contradiction
    cases ok
    refine ⟨rfl,rfl,init,by rw [same]; exact mat,?_⟩
    unfold slice at hs
    split at hs <;> cases hs
    simp only [hp,Option.map_some,Slice.from_val]

#print axioms issued

set_option linter.defProp false in
def public_call (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) (ctx : Context E) (rn : Rat → Rat) (r : Ports E)
    (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows) (builder : Builder E)
    (fusion : Bool) (c : Call)
    (ok : issue math h m raw ctx rn r cast xs builder fusion = .ok c)
    (mismatch : E) (host : Nat → Except E Unit) (translate : E → F) :=
  let facts := issued math h m raw ctx rn r cast xs builder fusion c ok
  accepted 64 math h m raw c.body facts.1 ctx c.gates facts.2.2.2.1 rn r
    (xs.map (castPair (cast.component (DistributionArray.selected (precision ctx)))))
    c.planes none (fun _ => facts.2.2.1) builder fusion c.ops facts.2.2.2.2
    mismatch host translate

theorem first_rejection (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) (ctx : Context E) (rn : Rat → Rat) (r : Ports E)
    (cast : DistributionArray.Cast) (xs : CpuContinuation.Rows) (builder : Builder E)
    (fusion : Bool) :
    let out := issue math h m raw ctx rn r cast xs builder fusion
    let p := precision ctx
    let rows := xs.map (castPair (cast.component (DistributionArray.selected p)))
    match convert 64 math h m raw with
    | .error e => out = .error (.conversion e)
    | .ok b => match r.copy with
      | .error e => out = .error (.copy e)
      | .ok () => match request rn r 64 b.n p (prec p) rows with
        | .error e => out = .error (.initial e)
        | .ok _ => ∀ gs, materialize ctx b = some gs → gs.length ≤ Usize.max →
            ∀ e, plan builder ctx b gs fusion = .error e → out = .error (.lowering e) := by
  intro out p rows
  unfold out issue vectorCall lowerCall
  cases convert 64 math h m raw <;> try rfl
  rename_i b
  cases r.copy <;> try rfl
  dsimp only [Except.mapError,Bind.bind,Except.bind]
  cases request rn r 64 b.n p (prec p) rows <;> try rfl
  intro gs made bound e failed
  simp only [made,slice,bound,↓reduceDIte,
    Slice.from_val,failed]

#print axioms public_call
#print axioms first_rejection

open DistributionSampler CompactProducer TerminalRoutes Selection
private def hostPorts {S : Type} (p : DistributionSampler.Ports S Unit Call F)
    (result : Except (Stop E) Call) (tag : Stop E → F) : DistributionSampler.Ports S Unit Call F :=
  {p with device := "cpu", f64 := true, convert := fun _ => result.mapError tag}

-- The sampler must observe issue failure before invoking the host generator.
theorem rejected64 {S : Type} (crc : Checksum) (p : DistributionSampler.Ports S Unit Call F)
    (cursor : S × Nat) (shots : Nat) (pos : 0 < shots) (fits : shots ≤ hostLimit)
    (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks) (raw : List Payload)
    (ctx : Context E) (rn : Rat → Rat) (r : AcceptedBranches.Ports E) (cast : DistributionArray.Cast)
    (xs : CpuContinuation.Rows) (builder : Builder E) (fusion : Bool) (tag : Stop E → F)
    (e : Stop E) (failed : issue math h m raw ctx rn r cast xs builder fusion = .error e) :
    let ports := hostPorts p (issue math h m raw ctx rn r cast xs builder fusion) tag
    submit crc ports (fun x => x.body.n) cursor ((),shots) =
      (cursor,.error (.upstream (tag e))) := by
  simp [hostPorts,submit,job,sample,sourceStandard,Nat.ne_of_gt pos,Nat.not_lt_of_ge fits,failed,
    Except.mapError]

#print axioms rejected64

-- Feed the very same publication to the host route of double_call.
set_option linter.defProp false in
def sampled64 {S W : Type} (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Payload) (ctx : Context E) (double : ctx.precision = .f64)
    (rn : Rat → Rat) (r : AcceptedBranches.Ports E) (cast : DistributionArray.Cast)
    (xs : CpuContinuation.Rows) (builder : Builder E) (fusion : Bool) (c : Call)
    (ok : issue math h m raw ctx rn r cast xs builder fusion = .ok c)
    (mismatch : E) (host : Nat → Except E Unit) (translate : E → F)
    (tag : Stop E → F) (f : Scalar W) (sum : List W → W) (close : W → W → Rat → Bool)
    (draw : S → Nat → List W → S × Except F (List Nat)) (bad : F)
    (crc : Checksum) (p : DistributionSampler.Ports S Unit Call F)
    (cursor : S × Nat) (shots : Nat) (pos : 0 < shots) (fits : shots ≤ hostLimit) :=
  let facts := public_call math h m raw ctx rn r cast xs builder fusion c ok mismatch host translate
  let v := values ctx c.body.n c.planes none
  let actual := Closure.run ctx ctx.precision mismatch (banks (input v)) c.gates c.ops
  let run := match c.ops with
    | none => execute (fun x g => outcome (Operand.effect ctx false x g)) c.gates.val v
    | some ops => outcome (GateOrder.visit (Operand.planned ctx) (input v) ops.val)
  let sampleRows := host64 f sum close draw bad
  WP.spec_mono facts.2.2.2.2.2.2 (fun _ same =>
    show ∀ returned, actual.map (Closure.published host 16 translate) = some returned →
      let ports := {hostPorts p (issue math h m raw ctx rn r cast xs builder fusion) tag with
        host := fun gen _ req => sampleRows gen req.shots returned}
      let reply := sampleRows cursor.1 shots (publication host 16 translate run)
      submit crc ports (fun x => x.body.n) cursor ((),shots) =
        ((reply.1,cursor.2),reply.2.mapError Error.upstream) from by
      intro returned published
      have eq := same.2.2.1
      rw [show width ctx = 16 by simp [width,double,wide]] at eq
      rw [show returned = _ from Option.some.inj (published.symm.trans eq)]
      simp [hostPorts,submit,job,sample,sourceStandard,Nat.ne_of_gt pos,Nat.not_lt_of_ge fits,
        ok,Except.mapError]
      unfold run
      cases c.ops <;> exact ⟨rfl,rfl⟩)

#print axioms sampled64
end DistributionImage.Entry
