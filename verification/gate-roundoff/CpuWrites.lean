import CpuWriteSource

namespace CpuWrites
open Aeneas Aeneas.Std CpuPlannedOutcome CpuMixedSchedule CpuMixedSource
open GateLoop.simulator.cpu.sequence PlanModel NativePlan

-- Finite decoded components. Swapping and multiplication by -1 are exact
-- for either precision; the rational observation forgets the sign of zero.
inductive Gate (n : Nat) where
  | cnot (c t : Fin n) (apart : t.val ≠ c.val)
  | swap (a b : Fin n) (apart : a.val ≠ b.val)
  | toffoli (a b t : Fin n) (apart : t.val ∉ [a.val,b.val])
  | cz (c t : Fin n)

variable {n : Nat}

def kind : Gate n → Kind
  | .cnot .. => .cnot
  | .swap .. => .swap
  | .toffoli .. => .toffoli
  | .cz .. => .cz

def source : Gate n → Cell n → Cell n → Rat
  | .cnot c t h => barrier (cnot c t h)
  | .swap a b h => barrier (swap a b h)
  | .toffoli a b t h => barrier (controlledX [a.val,b.val] t h)
  | .cz c t => diagonalRows fun i =>
      (if i.val.testBit c.val && i.val.testBit t.val then -1 else 1, 0)

abbrev Plane (n : Nat) := Basis n → Rat

def step : Gate n → Plane n → Basis n → Plane n
  | .cnot c t _ => pairStore (cnotPeer t) (fun i => NativeScalarCpu.cnotOwner c.val t.val i.val)
  | .swap a b _ => pairStore (swapPeer a b) (fun i => NativeScalarCpu.swapOwner a.val b.val i.val)
  | .toffoli a b t _ => pairStore (cnotPeer t)
      (fun i => NativeScalarCpu.toffoliOwner a.val b.val t.val i.val)
  | .cz c t => fun v i j => if j = i then v i * NativeScalarCpu.czSign c.val t.val i.val else v j

-- The two independent plane traversals have the same index order. A write
-- reads its captured plane; an omitted destination retains the old value.
def write (g : Gate n) (x now : State n) (lanes : Bool × Bool) : State n :=
  fun i => if i.2 = lanes.2 then
    (List.finRange (2^n)).foldl (step g) (fun j => x (j,lanes.1)) i.1 else now i

def execute (p : CpuRaw.Precision) (planned : Bool) (x : State n) (g : Gate n) :=
  (route p planned (kind g)).foldl (write g x) x

theorem lanes (p : CpuRaw.Precision) (planned : Bool) (g : Gate n) (x : State n) (i : Cell n) :
    execute p planned x g i =
      (List.finRange (2^n)).foldl (step g) (fun j => x (j,i.2)) i.1 := by
  have layout (k : Kind) : route p planned k = [(false,false),(true,true)] := by
    cases p <;> cases planned <;> cases k <;> rfl
  rcases i with ⟨i,b⟩
  cases b <;> simp [execute,layout,write]

private theorem signed (c t : Fin n) (xs : List (Basis n)) (v : Plane n)
    (nd : xs.Nodup) (i : Basis n) :
    xs.foldl (step (.cz c t)) v i =
      if i ∈ xs then v i * NativeScalarCpu.czSign c.val t.val i.val else v i := by
  induction xs generalizing v with
  | nil => simp
  | cons j js ih =>
    rw [List.foldl_cons,ih _ nd.of_cons]
    by_cases h : i = j
    · subst i; simp [step,(List.nodup_cons.mp nd).1]
    · simp [step,h]

theorem row (p : CpuRaw.Precision) (planned : Bool) (fmt : GateRoundoff.Format)
    (x : State n) (g : Gate n) (i : Cell n) :
    RowStore fmt x (fun v => GateRoundoff.act (source g) v i) (execute p planned x g i) 0 := by
  rw [lanes]
  cases g with
  | cnot c t h =>
    rw [step,cnot_is_exact_barrier c t h x i,barrier_reads_same_plane]
    exact permutation_store ..
  | swap a b h =>
    rw [step,swap_is_exact_barrier a b h x i,barrier_reads_same_plane]
    exact permutation_store ..
  | toffoli a b t h =>
    rw [step,toffoli_is_exact_barrier a b t h x i,barrier_reads_same_plane]
    exact permutation_store ..
  | cz c t =>
    rw [signed _ _ _ _ (List.nodup_finRange _),ite_eq_left (List.mem_finRange _)]
    exact cz_store fmt x c t i.1 i.2

def planes (x : State n) : List Rat × List Rat :=
  (List.ofFn fun i => x (i,false),List.ofFn fun i => x (i,true))

theorem observe (x : State n) : readPlane (n := n) (planes x) = x := by
  funext i
  rcases i with ⟨i,b⟩
  cases b <;> simp [readPlane,planes]

def effect (p : CpuRaw.Precision) (x : State n) (g : Gate n) :
    core.result.Result Unit E × State n := (.Ok (),execute p false x g)

theorem stores (p : CpuRaw.Precision) (fmt : GateRoundoff.Format) (gs : List (Gate n))
    (x : State n) :
    LocalStores (effect (E := E) p) (fun s => readPlane (n := n) (planes s))
      (fun s => (planes s).1.length = 2^n ∧ (planes s).2.length = 2^n)
      (fun u v g => ∀ i, ∃ e ≤ (0 : Rat),
        RowStore fmt u (fun w => GateRoundoff.act (source g) w i) (v i) e) gs x := by
  induction gs generalizing x with
  | nil => trivial
  | cons g gs ih =>
    intro y done
    cases done
    exact ⟨by simp [planes],fun i => ⟨0,le_rfl,by simp only [observe]; exact row ..⟩,ih _⟩

-- The planner represents a generic barrier by its singleton source block.
theorem barrier_write (p : CpuRaw.Precision) (fmt : GateRoundoff.Format)
    (x : State n) (g : Gate n) (block : Block (Gate n)) (one : block.payload = [g])
    (wide : Bool) (target : Gate n → Usize) (get : Gate n → Coefficients)
    (factor : Gate n → Basis n → Rat × Rat) :
    Writes wide fmt source target get factor x (execute p true x g) 0 (.barrier block) := by
  intro i
  refine ⟨0,le_rfl,?_⟩
  simp only [one,CpuLoweringExecution.sequence_action,List.foldl_cons,List.foldl_nil]
  exact row ..

def callback (p : CpuRaw.Precision) :
    core.ops.function.FnMut (State n) (Gate n) (core.result.Result Unit E) :=
  ⟨⟨fun s g => .ok (effect p s g).1⟩,fun s g => .ok (effect p s g)⟩

private theorem zero_charge (p : CpuRaw.Precision) (x : State n)
    (entries : List (Block (Gate n) × Gate n)) :
    (entries.foldl (charge source (fun _ => source) (effect (E := E) p)
      (fun s => readPlane (n := n) (planes s)) (fun _ _ => 0)) (x,fun _ => 0)).2 =
      (fun _ => 0) := by
  induction entries generalizing x with
  | nil => rfl
  | cons entry rest ih =>
    rw [List.foldl_cons]
    have first : charge source (fun _ => source) (effect (E := E) p)
        (fun s => readPlane (n := n) (planes s)) (fun _ _ => 0) (x,fun _ => 0) entry =
        ((effect (E := E) p x entry.2).2,fun _ => 0) := by simp [charge]
    rw [first,ih]

theorem direct_rows {E F : Type} (p : CpuRaw.Precision) (fmt : GateRoundoff.Format)
    (gates : Slice (Gate n)) (now : State n) (host : Nat → Except E Unit)
    (width : Nat) (translate : E → F) :
    try_gates (callback (E := E) p) gates now ⦃ raw =>
      ∀ rows, publicResult planes host width translate (CpuGateBoundary.executePlanTail raw) =
        .ok rows → ∀ i : Cell n, ∃ amp, rows[i.1.val]? = some amp ∧
        (if i.2 then amp.2 else amp.1) =
          (gates.val.foldl (fun v g => GateRoundoff.act (source g) v) now) i ⦄ := by
  have direct := direct_public_outcome p gates now callback effect (fun _ _ => rfl)
    planes host width translate
  apply WP.spec_mono direct.2
  intro raw result rows published i
  obtain ⟨amp,atRow,bound⟩ := result.2.2.2 rows published n source fmt (fun _ _ => 0)
    (by simp [planes]) (stores p fmt gates.val now) i
  rw [zero_charge] at bound
  simp only [observe] at bound
  exact ⟨amp,atRow,sub_eq_zero.mp (abs_nonpos_iff.mp bound)⟩

#print axioms lanes
abbrev Command (n : Nat) := CpuCommand (Gate n) Usize Coefficients

-- Keep other leaves opaque. Only the selected gate leaf consumes a singleton barrier.
def plannedEffect (p : CpuRaw.Precision)
    (other : CpuRaw.Leaf → State n → Command n → core.result.Result Unit E × State n)
    (x : State n) (op : Command n) : core.result.Result Unit E × State n :=
  let leaf := CpuRaw.sourceLeaf p (CpuLoweringExecution.tag op)
  match leaf, op with
  | .gate, .barrier b => match b.payload with
    | [g] => (.Ok (), execute p true x g)
    | _ => other leaf x op
  | _, _ => other leaf x op

theorem planned_stores (p : CpuRaw.Precision) (fmt : GateRoundoff.Format)
    (other : CpuRaw.Leaf → State n → Command n → core.result.Result Unit E × State n)
    (wide : Bool) (target : Gate n → Usize) (get : Gate n → Coefficients)
    (factor : Gate n → Basis n → Rat × Rat) (ops : List (Command n)) (x : State n)
    (single : ∀ op ∈ ops, ∃ b g, op = .barrier b ∧ b.payload = [g]) :
    LocalStores (plannedEffect p other) (fun s => readPlane (n := n) (planes s))
      (fun s => (planes s).1.length = 2^n ∧ (planes s).2.length = 2^n)
      (fun u v op => Writes wide fmt source target get factor u v 0 op) ops x := by
  induction ops generalizing x with
  | nil => trivial
  | cons op ops ih =>
    obtain ⟨b,g,rfl,one⟩ := single op (by simp)
    intro y done
    have selected : plannedEffect p other x (.barrier b) = (.Ok (),execute p true x g) := by
      cases p <;> simp [plannedEffect,CpuRaw.sourceLeaf,CpuLoweringExecution.tag,one]
    rw [selected] at done
    cases done
    refine ⟨by simp [planes],?_,ih _ (fun a ha => single a (List.mem_cons_of_mem _ ha))⟩
    simp only [observe]
    exact barrier_write _ _ _ _ _ one _ _ _ _

#print axioms planned_stores
#print axioms row
#print axioms stores
#print axioms barrier_write
#print axioms direct_rows
end CpuWrites
