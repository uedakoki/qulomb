import CpuClosureSource
namespace CpuWrites
open Aeneas Aeneas.Std CpuPlannedOutcome CpuMixedSchedule CpuScalarRoundoff CpuMixedSource
open GateLoop.simulator.cpu.sequence PlanModel NativePlan CircuitOrderSpec

namespace Operand
variable {n : Nat} {E : Type} (ctx : Context E)

def namedMatrix (g : CpuNamed.Named) : Coefficients :=
  let m := CpuNamed.coefficients ctx.double ctx.sinCos (6369051672525773 / 9007199254740992) g
  let atIndex := fun j : Nat => m (j / 2 != 0) (j % 2 != 0)
  castMatrix ctx.precision ctx.narrow (fun j => (atIndex j).1,fun j => (atIndex j).2)

def named (t : Usize) (g : CpuNamed.Named) : Operand n := .single t (namedMatrix ctx g)

def trig (angle : Rat) : Phase :=
  let (s,c) := ctx.sinCos angle
  match ctx.precision with
  | .f32 => (ctx.narrow c,ctx.narrow s)
  | .f64 => (c,s)

def globalPhase (phi : Rat) : Operand n := .phase (trig ctx phi)

def rotation (sites : List CpuRotationWalk.Site) (inside : ∀ s ∈ sites, s.2 < n)
    (angle : Rat) : Operand n :=
  let (c,s) := trig ctx (ctx.double (angle / 2))
  .rotate ⟨sites,inside,c,s⟩

def prepare : Operand n → Except E Unit
  | .dense g k => g.prepare ctx.precision (ctx.scratch k)
  | .measurement => .error ctx.unsupported
  | _ => .ok ()

-- Project a validated payload once, preserving its own target order. Dedicated
-- branches return before the generic scratch path, irrespective of storage width.
structure Payload (n : Nat) where
  targets : List Usize
  distinct : (targets.map (fun q => q.val)).Nodup
  inside : ∀ j ∈ targets.map (fun q => q.val), j < n
  stored64 : Bool
  re : List Rat
  im : List Rat
  sizeRe : re.length = 2^targets.length * 2^targets.length
  sizeIm : im.length = 2^targets.length * 2^targets.length

namespace Payload
variable (u : Payload n)
def cast := (CpuNamed.unitaryCall ctx.precision u.stored64 0 1 ctx.narrow).2.2

theorem converted (a b : Nat) :
    CpuNamed.unitaryCall ctx.precision u.stored64 a b ctx.narrow =
      (a,b,if u.stored64 && !wide ctx.precision then ctx.narrow else id) := by
  cases ctx.precision <;> cases u.stored64 <;> rfl

def matrix : Coefficients :=
  (fun j => u.cast ctx (u.re.getD j 0),fun j => u.cast ctx (u.im.getD j 0))

def dense : Dense n :=
  ⟨u.targets.map (fun q => q.val),u.distinct,u.inside,fun j => ((u.matrix ctx).1 j,(u.matrix ctx).2 j)⟩

def classify (occurrence : Nat) : Operand n :=
  if one : u.targets.length = 1 then
    .single (u.targets[0]'(by omega)) (u.matrix ctx)
  else if two : u.targets.length = 2 then
    .dense (.two (u.dense ctx) (by simp [dense,two])) occurrence
  else .dense (.unitary (u.dense ctx) true) occurrence

theorem requests (k : Nat) :
    prepare ctx (u.classify ctx k) =
      if u.targets.length = 1 ∨ u.targets.length = 2 then .ok ()
      else (do
        (ctx.scratch k).dimension u.targets.length
        (ctx.scratch k).reserve false ctx.precision (2^u.targets.length)
        (ctx.scratch k).reserve true ctx.precision (2^u.targets.length)
        .ok ()) := by
  by_cases one : u.targets.length = 1
  · simp [classify,one,prepare]
  by_cases two : u.targets.length = 2 <;>
    simp [classify,one,two,prepare,DensePath.prepare,dense,Dense.dim]

theorem entry (i : Basis n) (c : Nat) (hc : c < (u.dense ctx).dim) :
    let d := u.dense ctx
    let j := NativeDensityCell.extractBits i.val d.targets * d.dim + c
    ∃ a b, u.re[j]? = some a ∧ u.im[j]? = some b ∧
      d.entry i c = (u.cast ctx a,u.cast ctx b) := by
  intro d j
  have row := (d.destination i).1
  have hj : j < d.dim * d.dim := by
    unfold j
    calc
      _ < (NativeDensityCell.extractBits i.val d.targets + 1) * d.dim := by
        rw [Nat.add_mul,one_mul]; exact Nat.add_lt_add_left hc _
      _ ≤ _ := Nat.mul_le_mul_right _ row
  have hr : j < u.re.length := by rw [u.sizeRe]; simpa [d,dense,Dense.dim] using hj
  have hi : j < u.im.length := by rw [u.sizeIm]; simpa [d,dense,Dense.dim] using hj
  refine ⟨u.re[j],u.im[j],List.getElem?_eq_getElem hr,List.getElem?_eq_getElem hi,?_⟩
  change (u.cast ctx (u.re.getD j 0),u.cast ctx (u.im.getD j 0)) = _
  simp [List.getD,hr,hi]
end Payload

def result (plan : Bool) (x : State n) : Operand n → State n
  | .single t m => pairOutput ctx.precision ctx.fmt t m x
  | .exactGate g => execute ctx.precision plan x g
  | .phase a => global ctx.precision ctx.fmt a x
  | .axes sites => pauli ctx.precision ctx.fmt x sites
  | .rotate r => r.output ctx.precision ctx.fmt x
  | .control t cs m => controlled ctx.precision ctx.fmt t cs (castMatrix ctx.precision ctx.narrow m) x
  | .dense g _ => g.data.output ctx.fmt x
  | .measurement => x

noncomputable def ideal (x : State n) : Operand n → State n
  | .single t m => GateRoundoff.act (exactPairMatrix t (storedMatrix m.1 m.2)) x
  | .exactGate g => GateRoundoff.act (CpuWrites.source g) x
  | .phase a => fun i => idealProduct a i.1 i.2 x
  | .axes sites => sites.foldl axisStep x
  | .rotate r => r.action ctx.precision x
  | .control t cs m => controlledAction t cs (castMatrix ctx.precision ctx.narrow m) x
  | .dense g _ => g.data.action x
  | .measurement => x

noncomputable def reference (g : Operand n) (i j : Cell n) :=
  ideal ctx (basisVector j) g i

def cost : Operand n → Rat
  | .single .. | .control .. => 7*ctx.fmt.quantum
  | .phase .. | .rotate .. => 3*ctx.fmt.quantum
  | .dense g _ => g.data.cost ctx.fmt
  | _ => 0

def exactInput (x : State n) :=
  ∀ i, ctx.fmt.round (x i) = some (x i) ∧ ctx.fmt.round (-x i) = some (-x i)

def domain (x : State n) : Operand n → Prop
  | .single t m => PairInput ctx.fmt t m x (7*ctx.fmt.quantum)
  | .exactGate _ => True
  | .phase a => ∀ i : Basis n, ∃ K : Rat,
      (∀ b c, |component a b * x (i,c)| ≤ K) ∧ 2*K + 2*ctx.fmt.quantum ≤ ctx.fmt.radius
  | .axes _ => exactInput ctx x
  | .rotate r => exactInput ctx x ∧ ∀ i : Cell n, ∃ K : Rat,
      |r.c*x i| ≤ K ∧ |r.s*r.other ctx.precision x i| ≤ K ∧
      2*K + 2*ctx.fmt.quantum ≤ ctx.fmt.radius
  | .control t cs m => ControlInput ctx.fmt t cs (castMatrix ctx.precision ctx.narrow m) x
  | .dense g _ => g.data.Input ctx.fmt x
  | .measurement => False

theorem wrote (plan : Bool) (x : State n) (g : Operand n) (ok : domain ctx x g) (i : Cell n) :
    ∃ e ≤ cost ctx g, RowStore ctx.fmt x (fun v => GateRoundoff.act (reference ctx g) v i)
      (result ctx plan x g i) e := by
  suffices ∃ e ≤ cost ctx g, RowStore ctx.fmt x (fun v => ideal ctx v g i)
      (result ctx plan x g i) e by
    obtain ⟨e,h,w⟩ := this
    have eq : (fun v => GateRoundoff.act (reference ctx g) v i) = fun v => ideal ctx v g i :=
      funext (linear w)
    exact ⟨e,h,eq.symm ▸ w⟩
  cases g with
  | single t m => exact ⟨_,le_rfl,.pair t m _ i _ (pair_output_stores _ _ ctx.odd _ _ _ _ ok)⟩
  | exactGate g => exact ⟨_,le_rfl,row ..⟩
  | phase a =>
    obtain ⟨K,h,fit⟩ := ok i.1
    exact ⟨_,le_rfl,global_store _ _ ctx.odd a x i K h fit⟩
  | axes sites => exact ⟨_,le_rfl,(pauli_stores _ _ ctx.zero x ok sites i).1⟩
  | rotate r =>
    obtain ⟨K,l,h,fit⟩ := ok.2 i
    exact ⟨_,le_rfl,r.stored _ _ x ctx.zero ok.1 i K l h fit⟩
  | control t cs m => exact controlled_store _ _ ctx.odd t cs _ x ok i
  | dense g _ => exact ⟨_,le_rfl,g.data.stored _ x ok i⟩
  | measurement => exact False.elim ok

def effect (plan : Bool) (x : State n) (g : Operand n) : core.result.Result Unit E × State n :=
  match prepare ctx g with
  | .error e => (.Err e,x)
  | .ok () => (.Ok (),result ctx plan x g)

def safe (plan : Bool) : List (Operand n) → State n → Prop
  | [], _ => True
  | g :: gs, x => prepare ctx g = .ok () →
      domain ctx x g ∧ safe plan gs (result ctx plan x g)

theorem direct (gs : List (Operand n)) (x : State n) (ok : safe ctx false gs x) :
    LocalStores (effect ctx false) (fun v => readPlane (n := n) (planes v))
      (fun v => (planes v).1.length = 2^n ∧ (planes v).2.length = 2^n)
      (fun u v g => ∀ i, ∃ e ≤ cost ctx g,
        RowStore ctx.fmt u (fun w => GateRoundoff.act (reference ctx g) w i) (v i) e) gs x := by
  induction gs generalizing x with
  | nil => trivial
  | cons g gs ih =>
    intro y done
    unfold effect at done
    cases h : prepare ctx g with
    | error e => simp [h] at done
    | ok z =>
      cases z; rw [h] at done; cases done
      obtain ⟨input,tail⟩ := ok h
      refine ⟨by simp [planes],?_,ih _ tail⟩
      simp only [observe]
      exact wrote ctx false x g input

-- The mutable arguments determine both the input lanes and the writeback.
def kernel (plan : Bool) (x : State n) (g : Operand n) (swap : Bool) : State n :=
  if swap then
    let y := result ctx plan (readPlane (planes x).swap) g
    readPlane (planes y).swap
  else readPlane (planes (result ctx plan x g))

-- A unit-returning kernel commits its writes before the common Ok. Only
-- apply_unitary can forward a fallible numerical call. Measurement exits early.
def gate (plan : Bool) (x : State n) (g : Operand n) :
    core.result.Result Unit E × State n :=
  match Closure.finish ctx.precision g with
  | .unit swap => (.Ok (),kernel ctx plan x g swap)
  | .unsupported => (.Err ctx.unsupported,x)
  | .forward swap => match prepare ctx g with
    | .error e => (.Err e,x)
    | .ok () => (.Ok (),kernel ctx plan x g swap)

theorem gate_eq (plan : Bool) (x : State n) (g : Operand n) :
    gate ctx plan x g = Operand.effect ctx plan x g := by
  rcases ctx with ⟨p,rest⟩
  cases g with
  | dense d k => cases d <;> cases p <;> simp [gate,Closure.finish,kernel,observe,effect,prepare,DensePath.prepare]
  | exactGate g => cases g <;> cases p <;> simp [gate,Closure.finish,kernel,observe,effect,prepare]
  | _ => cases p <;> simp [gate,Closure.finish,kernel,observe,effect,prepare]

def callback :
    core.ops.function.FnMut (State n) (Operand n) (core.result.Result Unit E) :=
  ⟨⟨fun x g => .ok (gate ctx false x g).1⟩,fun x g => .ok (gate ctx false x g)⟩

theorem published {F : Type}
    (gs : Slice (Operand n)) (x : State n) (host : Nat → Except E Unit)
    (width : Nat) (translate : E → F) :
    let run := executeChecked (fun v g => CpuGateBoundary.outcome (effect ctx false v g)) gs.val x
    let mat := fun g : Operand n => reference ctx g
    let entries := gs.val.map (fun g => (Block.mk .otherBarrier [g],g))
    try_gates (callback ctx) gs x ⦃ raw =>
      let result := CpuGateBoundary.executePlanTail raw
      let pub := publicResult planes host width translate result
      result = run ∧ (∀ e, run = .error e → pub = .error (translate e)) ∧
      ∀ rows, pub = .ok rows → safe ctx false gs.val x → ∀ i : Cell n,
        ∃ amp, rows[i.1.val]? = some amp ∧
          |(if i.2 then amp.2 else amp.1) -
            gs.val.foldl (fun v g => GateRoundoff.act (mat g) v) x i| ≤
            (entries.foldl (charge mat (fun _ => mat) (effect ctx false) id
              (fun _ g => cost ctx g)) (x,fun _ => 0)).2 i ⦄ := by
  intro run mat entries
  apply WP.spec_mono (direct_public_outcome ctx.precision gs x (fun _ => callback ctx) (fun _ => effect ctx false)
    (fun x g => by simp only [callback,gate_eq]) planes host width translate).2
  rintro raw ⟨same,_,pub,good⟩
  refine ⟨same,fun e h => ?_,fun rows h ok i => ?_⟩
  · unfold run at h; rw [pub,h]
  · have result := good rows h n mat ctx.fmt (fun _ g => cost ctx g)
      (by simp [planes]) (direct ctx gs.val x ok) i
    have obs : (fun v => readPlane (n := n) (planes v)) = id := funext observe
    rw [obs] at result
    exact result

abbrev Op (n : Nat) := CpuCommand (Operand n) Usize Coefficients

def target : Operand n → Usize | .single t _ => t | _ => 0#usize
def get : Operand n → Coefficients | .single _ m => m | _ => (fun _ => 0,fun _ => 0)

def parity (ts : List Nat) (i : Basis n) : Rat :=
  if ts.foldl (fun v t => v ^^^ ((i.val >>> t) &&& 1)) 0 = 0 then 1 else -1

def factor (g : Operand n) (i : Basis n) : Phase :=
  let diag := fun (m : Coefficients) t =>
    let k := slot (wide ctx.precision) i.val t
    (m.1 k,m.2 k)
  match g with
  | .single t m => diag m t.val
  | .phase a => a
  | .exactGate (.cz c t) => (NativeScalarCpu.czSign c.val t.val i.val,0)
  | .axes sites => (parity (sites.map fun a => a.2.val.val) i,0)
  | .rotate r => (r.c,-r.s * parity (r.sites.map Prod.snd) i)
  | .control t cs m =>
    if BasisPermutation.enabled cs i.val then diag (castMatrix ctx.precision ctx.narrow m) t.val
    else (1,0)
  | .dense d _ => d.data.entry i (NativeDensityCell.extractBits i.val d.data.targets)
  | _ => (1,0)

def factors (gs : List (Operand n)) (i : Basis n) (k : Nat) :=
  (gs[k]?.map fun g => factor ctx g i).getD (1,0)

-- Invalid lowering branches are excluded by the owner and shape premises.
-- In particular no CoreError is synthesized for Rust unreachable! arms.
def leaf (which : CpuRaw.Leaf) (x : State n) (op : Op n) :
    core.result.Result Unit E × State n :=
  match which,op with
  | .pair,.packed t m => (.Ok (), pairOutput ctx.precision ctx.fmt t m x)
  | .gate,.original g => effect ctx true x g
  | .gate,.barrier b => match b.payload with
    | [g] => effect ctx true x g
    | _ => (.Ok (),x)
  | .diagonal,.diagonal gs => (.Ok (), (diagonalLoop (wide ctx.precision) ctx.fmt
      (factors ctx gs) gs.length x (List.finRange (2^n))).getD x)
  | _,_ => (.Ok (),x)

def planned (x : State n) (op : Op n) :=
  leaf ctx (CpuRaw.sourceLeaf ctx.precision (CpuLoweringExecution.tag op)) x op

def valid : Op n → Prop
  | .packed .. => ctx.precision = .f32
  | .original g => ctx.precision = .f64 ∧ ∃ t m, g = .single t m
  | .barrier b => ∃ g, b.payload = [g]
  | .diagonal gs => ∀ g ∈ gs, match g with
    | .measurement | .exactGate (.cnot ..) | .exactGate (.toffoli ..) | .exactGate (.swap ..)
    | .dense (.unitary _ false) _ => False
    | .axes sites => ∀ a ∈ sites, a.1 = PauliBasis.Axis.Z
    | .rotate r => ∀ s ∈ r.sites, s.1 = PauliBasis.Axis.Z
    | _ => True

def localInput (x : State n) (budget : Rat) : Op n → Prop
  | .packed t m => PairInput ctx.fmt t m x budget
  | .original g => PairInput ctx.fmt g.target g.get x budget
  | .diagonal gs => DiagonalInput (wide ctx.precision) ctx.fmt (factors ctx gs) gs.length x budget
  | .barrier b => ∀ g, b.payload = [g] → domain ctx x g ∧ cost ctx g ≤ budget

def inputs (budget : State n → Op n → Rat) : List (Op n) → State n → Prop
  | [], _ => True
  | op :: ops,x => (planned ctx x op).1 = .Ok () →
      localInput ctx x (budget x op) op ∧ inputs budget ops (planned ctx x op).2

theorem selected (p : CpuRaw.Precision) (tag : CpuRaw.Lowered) :
    Closure.select p tag = CpuRaw.sourceLeaf p tag := by cases p <;> cases tag <;> rfl

-- Dispatch on the extracted FnMut arm. Only the matching gate or
-- singleton barrier invokes apply_gate; other leaves keep their own kernels.
def invoke (x : State n) (op : Op n) :=
  let route := Closure.select ctx.precision (CpuLoweringExecution.tag op)
  match route,op with
  | .gate,.barrier b => match b.payload with
    | [g] => gate ctx true x g
    | _ => (.Ok (),x)
  | .gate,.original g => gate ctx true x g
  | which,cmd => leaf ctx which x cmd

theorem invoke_eq (x : State n) (op : Op n) :
    invoke ctx x op = planned ctx x op := by
  unfold invoke planned
  rw [selected]
  generalize CpuRaw.sourceLeaf _ _ = route
  cases route <;> cases op <;> try rfl
  · exact gate_eq ctx true x _
  · rename_i b
    simp only [leaf,gate_eq]

theorem invocation : invoke (n := n) ctx = planned ctx :=
  funext fun x => funext (invoke_eq ctx x)

theorem mixed_stores (budget : State n → Op n → Rat) (ops : List (Op n)) (x : State n)
    (validOwner : ∀ op ∈ ops, valid ctx op) (ok : inputs ctx budget ops x) :
    LocalStores (invoke ctx) (fun s => readPlane (n := n) (planes s))
      (fun s => (planes s).1.length = 2^n ∧ (planes s).2.length = 2^n)
      (fun u v op => Writes (wide ctx.precision) ctx.fmt (reference ctx) target get
        (factor ctx) u v (budget u op) op) ops x := by
  rw [invocation]
  induction ops generalizing x with
  | nil => trivial
  | cons op ops ih =>
    intro y done
    have shape := validOwner op (by simp)
    obtain ⟨head,tail⟩ := ok (congrArg Prod.fst done)
    rw [done] at tail
    refine ⟨by simp [planes],?_,ih _ (fun a ha => validOwner a (List.mem_cons_of_mem _ ha)) tail⟩
    simp only [observe]
    cases op with
    | packed t m =>
      have p : ctx.precision = .f32 := shape
      simp only [planned,CpuLoweringExecution.tag,p,CpuRaw.sourceLeaf,leaf,Prod.mk.injEq,
        true_and] at done
      subst y
      exact pair_output_stores .f32 _ ctx.odd t m x _ head
    | original g =>
      obtain ⟨p,t,m,rfl⟩ := shape
      simp only [planned,CpuLoweringExecution.tag,p,CpuRaw.sourceLeaf,leaf,effect,prepare,
        result,Prod.mk.injEq,true_and] at done
      subst y
      exact pair_output_stores _ _ ctx.odd t m x _ head
    | diagonal gs =>
      have sel : CpuRaw.sourceLeaf ctx.precision .diagonal = .diagonal := by
        cases ctx.precision <;> rfl
      simp only [planned,CpuLoweringExecution.tag,sel,leaf,Prod.mk.injEq,true_and] at done
      subst y
      exact diagonal_output _ _ ctx.odd _ _ _ _ head
    | barrier b =>
      obtain ⟨g,one⟩ := shape
      have sel : CpuRaw.sourceLeaf ctx.precision .barrier = .gate := by
        cases ctx.precision <;> rfl
      simp only [planned,CpuLoweringExecution.tag,sel,leaf,one,effect] at done
      cases h : prepare ctx g with
      | error e => simp [h] at done
      | ok u =>
        cases u
        rw [h] at done; cases done
        intro i
        obtain ⟨dom,bound⟩ := head g one
        obtain ⟨e,small,w⟩ := wrote ctx true x g dom i
        refine ⟨e,small.trans bound,?_⟩
        simp only [one,CpuLoweringExecution.sequence_action,List.foldl_cons,List.foldl_nil]
        exact w

-- The public basis initializer has real components in {0,1} and zero
-- imaginary components. Later states need their own bound.
theorem basis_pair_domain (t : Usize) (m : Coefficients) (basis : Basis n)
    (valid : t.val < n) (M : Rat)
    (coeff : ∀ i j, |FusionAssembly.matrix m.1 m.2 i j| ≤ M)
    (fits : 4*M + 6*ctx.fmt.quantum ≤ ctx.fmt.radius) :
    domain ctx (basisVector (basis,false)) (.single t m) := by
  apply pair_input_of_bounds ctx.fmt t m _ valid M 1 coeff
  · intro i
    unfold basisVector
    split <;> norm_num
  · simpa only [mul_one] using fits

-- The direct caller and the f32 packed caller have the same lane
-- obligation on the current state, even when their shape is valid.
theorem bounded_pair (x : State n) (t : Usize) (m : Coefficients) (h : t.val < n)
    (M X : Rat) (coeff : ∀ i j, |FusionAssembly.matrix m.1 m.2 i j| ≤ M)
    (bounded : ∀ c, |x c| ≤ X) (fits : 4*(M*X) + 6*ctx.fmt.quantum ≤ ctx.fmt.radius) :
    domain ctx x (.single t m) ∧ localInput ctx x (7*ctx.fmt.quantum) (.packed t m) ∧
    ∀ b o i, scalar ctx.fmt.round m (fun j => x (readPairCell h b o j))
      (layout ctx.precision i) =
        some ((effect ctx false x (.single t m)).2 (readPairCell h b o i)) := by
  have ok := pair_input_of_bounds ctx.fmt t m x h M X coeff bounded fits
  exact ⟨ok,ok,pair_no_fallback _ _ ctx.odd t m x _ ok h⟩

#print axioms basis_pair_domain
#print axioms bounded_pair

theorem named_pair (t stride : Usize) (mask : stride.val = 2 ^ t.val)
    (g : CpuNamed.Named) (s : Buff) (hr : s.1.val.length = 2^n) (hi : s.2.val.length = 2^n)
    (ok : domain ctx (view (n := n) s) (named ctx t g)) :
    runPair ctx.precision ctx.fmt (namedMatrix ctx g) stride s ⦃ y =>
      y.1.val.length = 2^n ∧ y.2.val.length = 2^n ∧
      view (n := n) y = (effect ctx false (view s) (named ctx t g)).2 ⦄ :=
  returned_pair _ _ ctx.odd t stride mask s hr hi _ (7*ctx.fmt.quantum) ok

def planCallback : core.ops.function.FnMut (State n) (Op n) (core.result.Result Unit E) :=
  ⟨⟨fun x op => .ok (invoke ctx x op).1⟩,fun x op => .ok (invoke ctx x op)⟩

def coeff (g : Operand n) := storedMatrix g.get.1 g.get.2

theorem single_reference (t : Usize) (m : Coefficients) :
    reference ctx (single (n := n) t m) = exactPairMatrix t (storedMatrix m.1 m.2) := by
  funext i j
  simp [reference,ideal,GateRoundoff.act,basisVector,mul_ite]

-- Specialize the existing cache theorem to the selected leaf and the same owner.
-- Even on a typed error the driver and publication do not require numeric bounds.
theorem plan_public {K F : Type} [DecidableEq K]
    (policy : Operand n → Family) (original : List (Operand n))
    (max slots : Nat) (overflow nonMatrix missing : E) (outer inner : Nat → Except E Unit)
    (round : Rat → Rat) (storage : List (Op n) → Except E Unit)
    (owner : alloc.vec.Vec (Op n)) (built : Except E (alloc.vec.Vec (Op n)))
    (key : K) (old : HostSnapshot.Slot K (alloc.vec.Vec (Op n)))
    (miss : ∀ cached, old ≠ some (key,cached))
    (admit : State n → HostSnapshot.Stage → Except E Unit) (prior now : State n)
    (cold : HostSnapshot.admission HostSnapshot.sourceAdmission (admit prior) = .ok ())
    (warm : HostSnapshot.admission HostSnapshot.sourceAdmission (admit now) = .ok ())
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (budget : State n → Op n → Rat) :
    let blocks := Refinement.collect policy original
    let targets := fun b : Block (Operand n) =>
      (b.payload.map target).foldl CpuPlannerRefinement.insertFirst []
    let emit := cpuBlock (wide ctx.precision) targets inner
      (assembled target get (CpuPlannedOutcome.multiply round)) nonMatrix missing
    let count := CpuLoweringCount.checkedSlots max 0
      (blocks.map (CpuLoweringCount.slotsFor (wide ctx.precision) target))
    let run := executeChecked (fun s op => CpuGateBoundary.outcome (planned ctx s op)) owner.val now
    count = some slots →
    built.map (fun plan => plan.val) = build policy original count overflow outer emit storage →
    built = .ok owner → (∀ op ∈ owner.val, valid ctx op) →
    ∃ chunks, blocks.mapM emit = .ok chunks ∧ chunks.flatten = owner.val ∧
      try_gates (planCallback ctx) (alloc.vec.Vec.deref owner) now ⦃ raw =>
        let pub := publicResult planes host width translate (CpuGateBoundary.executePlanTail raw)
        CpuGateBoundary.executePlanTail raw = run ∧
        sourceDiscard (CpuGateBoundary.executePlanTail raw) = run.map (fun _ => ()) ∧
        (∀ e, run = .error e → pub = .error (translate e)) ∧
        ∀ rows, pub = .ok rows → n < 2^UScalarTy.Usize.numBits →
        (∀ g ∈ original, policy g = .notDiagonal true → wide ctx.precision = false →
          ∃ t m, g = .single t m ∧ t.val < n) →
        inputs ctx budget owner.val now → ∀ i : Cell n,
          ∃ amp, rows[i.1.val]? = some amp ∧
            |(if i.2 then amp.2 else amp.1) -
              original.foldl (fun v g => GateRoundoff.act (reference ctx g) v) now i| ≤
              ((origins blocks chunks).foldl
                (charge (storedCommand (reference ctx) target get (factor ctx))
                  (CpuLoweringExecution.idealCommand (reference ctx) target coeff)
                  (planned ctx) id budget) (now,fun _ => 0)).2 i ⦄ := by
  intro blocks targets emit count run sized rep ready validOwner
  have base := generated_plan_public_outcome policy original target ctx.precision max slots
    overflow nonMatrix missing outer inner get round storage owner built key old miss admit
    (fun _ => planCallback ctx) (fun _ => leaf ctx) prior now cold warm planes host width translate
    (fun x op => congrArg Aeneas.Std.Result.ok (invoke_eq ctx x op))
  simp only at base
  obtain ⟨_,cached,_,_,chunks,each,eq,_,driver⟩ := base sized rep ready
  refine ⟨chunks,each,eq,?_⟩
  apply WP.spec_mono driver
  rintro raw ⟨same,discard,_,_,numbers⟩
  rw [cached] at same discard
  refine ⟨same,discard,fun e h => ?_,fun rows good bits members ok i => ?_⟩
  · rw [observe_public_result,show CpuGateBoundary.executePlanTail raw = run from same,h]
  · cases outcome : raw.1 with
    | Err e => simp [outcome,good] at numbers
    | Ok u =>
      cases u
      rw [outcome] at numbers
      have member : ∀ g ∈ original, policy g = .notDiagonal true → wide ctx.precision = false →
          (target g).val < n ∧ reference ctx g = exactPairMatrix (target g) (coeff g) := by
        intro g hg pol prec
        obtain ⟨t,m,rfl,ht⟩ := members g hg pol prec
        exact ⟨ht,single_reference ctx t m⟩
      have stores := mixed_stores ctx budget owner.val now validOwner ok
      rw [invocation] at stores
      have result := numbers rows good n (reference ctx) coeff (factor ctx) ctx.fmt budget
        bits (by simp [planes]) member stores i
      have obs : (fun v => readPlane (n := n) (planes v)) = id := funext observe
      rw [obs,observe] at result
      exact result

#print axioms gate_eq
#print axioms invoke_eq
#print axioms Payload.requests
#print axioms Payload.entry
#print axioms named_pair
#print axioms published
#print axioms mixed_stores
#print axioms plan_public
end Operand
end CpuWrites
