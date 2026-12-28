import FiniteSource
import EmbeddedGram
import TrajectoryCells

namespace DistributionRows
open TrajectoryBatch DistributionBranch DistributionLaw DistributionFinite
open DistributionEmbedding (Coeff)
open QuriTrajectoryBridge (Application)
open GpuTrajectorySeeded (specifiedDraw ticks)
variable {n w : Nat} {E : Type}

theorem operands (qs : List Nat) (unique : qs.Nodup) (valid : ∀ q ∈ qs, q < w)
    (k : Coeff) (v : V (2^w) ℚ) (i : Fin (2^w)) (b : Fin (2^qs.length)) :
    let j := NativeTrajectory.input b qs (NativeTrajectory.clear i qs)
    let d := 2^qs.length
    let off := NativeTrajectory.row i qs * d + b.val
    j < 2^w ∧ off < d*d ∧
    extend v j = v (DistributionEmbedding.put valid i b) ∧
    coefficient d k off = DistributionEmbedding.lift qs k i (DistributionEmbedding.put valid i b) := by
  intro j d off
  obtain ⟨hj,ho⟩ := GpuTrajectory.addresses_fit w i b qs unique valid i.isLt b.isLt
  refine ⟨hj,ho,?_,?_⟩
  · simp [extend,j,GpuTrajectory.target_register _ _ _ unique,DistributionEmbedding.put,
      GpuDensityLayout.source_replace_in_register _ _ _ _ valid i.isLt]
  · have sel := congrArg Fin.val (DistributionEmbedding.read_put unique valid i b)
    have same : DistributionEmbedding.Same qs i (DistributionEmbedding.put valid i b) := by
      intro q hq
      exact (GpuDensityLayout.source_replace_other i b q qs hq).symm
    have hd : 0 < d := by unfold d; positivity
    have hb : b.val < d := b.isLt
    unfold DistributionEmbedding.lift
    rw [ite_eq_left same,show CpuDensityEstimateRun.slot qs (DistributionEmbedding.put valid i b) = b.val from sel,
      DensityJoin.cpu_slot]
    unfold coefficient off
    rw [Nat.mul_comm, Nat.mul_add_div hd, Nat.div_eq_of_lt hb, Nat.add_zero,
      Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
    rfl

-- Preserve the kernel's column order and both signs under local arithmetic.
theorem written (p : Scalar E) (qs : List Nat) (unique : qs.Nodup)
    (valid : ∀ q ∈ qs, q < w) (k : Coeff) (v : V (2^w) ℚ) (i : Fin (2^w)) :
    scratch p qs k v i = (List.finRange (2^qs.length)).foldl (fun acc b =>
      let j := DistributionEmbedding.put valid i b
      NativeTrajectory.update p.add p.sub p.mul acc (DistributionEmbedding.lift qs k i j) (v j))
      (0,0) := by
  have order : List.range (2^qs.length) = (List.finRange (2^qs.length)).map Fin.val := by
    apply List.ext_getElem <;> simp
  simp only [scratch,NativeTrajectory.effect,i.isLt,↓reduceIte,Option.getD_some,order,List.foldl_map]
  congr 1
  funext acc b
  obtain ⟨_,_,state,entry⟩ := operands qs unique valid k v i b
  rw [state,entry]

def scaled (p : Scalar E) (u : V n ℚ) (scale : ℚ) : V n ℚ := fun i =>
  ((NativeTrajectory.normalize n i p.mul scale (extend u)).getD (0,(0,0))).2

variable (a : Arithmetic) (p : Scalar E) (norm : Site → Option Nat → V n ℚ → Except E ℚ)
  (apps : Nat → Application ℚ) (calls : Actions n ℚ E) (zero bad : E)

def weight (site : Site) (u : V n ℚ) (ws : List ℚ) (j : Nat) : Except E ℚ :=
  match a.backend with
  | .metal => norm site none u
  | .cuda => match ws[j]? with | some z => .ok z | none => .error bad

def issued : Actions n ℚ E := {calls with
  preview := fun site _ v => preview p norm apps site v
  collapse := fun site _ v ws j => do
    let app := apps site.op
    let some k := app.operators[j]? | throw bad
    let u := scratch p app.targets k v
    let prob ← weight a norm bad site u ws j
    return scaled p u (← p.inverse prob) }

private theorem last_step (guide : Guide n) (front : List (Op n ℚ))
    (ks : List (TrajectorySpec.Matrix n ℚ)) (x y : Frame n ℚ) (v : V n ℚ) (rs : List Record)
    (tr : Trace a calls zero bad guide (front ++ [.inr ks]) x v y rs) :
    ∃ site state seed ws, ∃ j : Fin ks.length,
      site = Site.mk x.1.1.shot (x.1.1.op + front.length) ∧
      schedule (DistributionBranch.bind a calls zero bad) (device a) front x =
        (.ok (),((site,state),seed)) ∧
      (DistributionBranch.bind a calls zero bad).preview site ks state = .ok ws ∧
      (DistributionBranch.bind a calls zero bad).select site ks ws (specifiedDraw seed).1 = .ok j ∧
      calls.collapse site ks[j] state ws j.val = .ok y.1.2 ∧
      y = ((⟨site.shot,site.op+1⟩,y.1.2),(specifiedDraw seed).2) := by
  induction front generalizing x v rs with
  | nil =>
    cases tr with
    | channel prev pick done tail =>
      cases tail
      exact ⟨_,_,_,_,_,rfl,rfl,prev,pick,done,rfl⟩
  | cons op front ih =>
    cases tr with
    | gate sent tail =>
      obtain ⟨s,u,w,ws,j,h,run,rest⟩ := ih _ _ _ tail
      refine ⟨s,u,w,ws,j,?_,?_,rest⟩
      · rcases x with ⟨⟨site,state⟩,word⟩
        simp only [execute] at sent
        split at sent <;> cases sent
        simp [h,Nat.add_assoc,Nat.add_comm]
      · simp [schedule,CpuShotContract.chain,sent,run]
    | channel prev pick done tail =>
      obtain ⟨s,u,w,ws,j,h,run,rest⟩ := ih _ _ _ tail
      refine ⟨s,u,w,ws,j,?_,?_,rest⟩
      · simp [h,Nat.add_assoc,Nat.add_comm]
      · simp only [schedule,CpuShotContract.chain,execute,prev,GpuTrajectorySeeded.source_draw_eq,
          pick,show (DistributionBranch.bind a calls zero bad).collapse = calls.collapse from rfl,done,paired]
        exact run

def code (cmd : Command n) : Op n ℚ := cmd.map id DistributionInput.embed

open GpuDensityExecution (visit)

theorem ordered (r : Request n ℚ) (xs : List (Application ℚ)) :
    (commands r xs).map code = orderedPlan DistributionInput.embed r (fun i => xs[i]?) := by
  have group (ys : List (Application ℚ)) (s : List (Command n)) :
      (ys.foldl appendApp s).map code =
        ys.foldl (appendChannel DistributionInput.embed) (s.map code) := by
    induction ys generalizing s with
    | nil => rfl
    | cons y ys ih =>
      rw [List.foldl_cons,List.foldl_cons,ih]
      simp [appendApp,appendChannel,code]
  have scan (rows : List (List (Application ℚ))) (i : Nat)
      (q : List (Nat × Application ℚ)) (s : List (Command n)) :
      (visit (appendGate r) appendApp rows i q s).map code =
        visit (gateAt r) (appendChannel DistributionInput.embed) rows i q (s.map code) := by
    induction rows generalizing i q s with
    | nil => rfl
    | cons row rest ih =>
      simp only [visit]
      split
      · exact group _ _
      · rw [ih]
        simp only [appendGate,gateAt,List.map_append,group]
        cases r.gates[i]? <;> rfl
  exact scan _ _ _ []

def lookup (cmds : List (Command n)) (idx : Nat) : Application ℚ :=
  match cmds[idx]? with
  | some (.inr app) => app
  | _ => ⟨0,[],[]⟩

-- Retain preparation failures and dirty buffers. A successful preparation
-- cannot provide a replacement channel, terminal read, or selection.
def ports (gate : GatePort n E) (f : Kernel E) (d : Nat) (r : Request n ℚ) (xs : List (Application ℚ))
    (prepare : Prepare n ℚ E) : Prepare n ℚ E := fun b shots v ops =>
  (prepare b shots v ops).map fun (raw,dirty) =>
    (attach gate {issued a p norm (lookup (commands r xs)) raw bad with
      read := DistributionTrajectory.gpu (terminalTree f d)},dirty)

-- The selector wrapper cannot replace the occurrence-indexed gate port.
theorem attached_call (gate : GatePort n E) (raw : Actions n ℚ E) :
    DistributionBranch.bind a (attach gate raw) zero bad =
      attach gate (DistributionBranch.bind a raw zero bad) := rfl

theorem submitted {G : Type} (gates : List G) (matrix : G → TrajectorySpec.Matrix n ℚ)
    (initial : Option (V n ℚ)) (xs : List (Application ℚ))
    (launch : Bool → Site → G → V n ℚ → Except E (V n ℚ)) (fault : Site → E)
    (f : Kernel E) (d : Nat) (guide : Guide n) (prepare : Prepare n ℚ E)
    (stream : Nat → UInt64) (cursor shots : Nat) (env : TrajectoryController.Entropy E) :
    let r := snapshot gates matrix initial xs
    let gate := dispatchAt gates matrix initial xs (launch (scan a).metal) fault
    let stages := ports a p norm bad gate f d r xs prepare
    let out := publicCall a zero bad DistributionInput.embed stages (.ok (r,xs)) stream cursor shots env
    Origin a zero bad guide DistributionInput.embed stages r xs stream cursor shots out :=
  DistributionLaw.submitted _ _ _ _ _ _ _ _ _ _ _ _

#print axioms submitted

-- A successful shot with a final channel. The controller supplies the prefix,
-- not an independently chosen state or random word.
theorem terminal (f : Kernel E) (d : Nat) (dim : n = 2^d) (guide : Guide n)
    (front : List (Command n)) (app : Application ℚ)
    (v : V n ℚ) (x y : Frame n ℚ) (pre : List Nat) (key : Nat) (tail : List Nat) :
    let ks := DistributionInput.embed (n := n) app
    let ops := front.map code ++ [Sum.inr ks]
    let actions := issued a p norm (lookup (front ++ [.inr app])) calls bad
    let run := { actions with read := DistributionTrajectory.gpu (terminalTree f d) }
    Each a run zero bad guide ops v x (pre ++ key::tail) y →
    let word := (ticks specifiedDraw (pre.length * (channels ops + 1)) x.2).2
    let tick := (specifiedDraw (ticks specifiedDraw (channels ops) word).2).1
    let shot := x.1.1.shot + pre.length
    ∃ state seed ws, ∃ j : Fin ks.length, ∃ k prob scale,
      let site := Site.mk shot front.length
      let u := scratch p app.targets k state
      let s := scaled p u scale
      schedule (DistributionBranch.bind a run zero bad) (device a) (front.map code)
        ((⟨shot,0⟩,v),word) = (.ok (),((site,state),seed)) ∧
      app.operators[j.val]? = some k ∧
      (app.operators.zipIdx.mapM fun (op,idx) => norm site (some idx) (scratch p app.targets op state)) = .ok ws ∧
      (DistributionBranch.bind a run zero bad).select site ks ws (specifiedDraw seed).1 = .ok j ∧
      weight a norm bad site u ws j.val = .ok prob ∧ p.inverse prob = .ok scale ∧
      (∀ i : Fin n, heap f s (n+i.val) =
        f.squareSum (p.mul (u i).1 scale) (p.mul (u i).2 scale)) ∧
      (∃ rs, Trace a run zero bad guide ops ((⟨shot,0⟩,v),word) v
          ((⟨shot,front.length+1⟩,s),(specifiedDraw seed).2) rs ∧
        ((∀ r ∈ rs, LocalBound a r) →
          |(rs.map (actual a)).prod - (rs.map Record.reference).prod| ≤ loss a rs)) ∧
      key = (FiniteTree.walk (heap f s) f.sub
        (fun q => f.mul (f.cast q) (heap f s 1)) tick d).1 - n := by
  intro ks ops actions run log word tick shot
  obtain ⟨_,mid,rs,tr,leaves,_,_,_,result⟩ :=
    current_key a zero bad actions f d dim guide ops v x y pre key tail log
  obtain ⟨site,state,seed,ws,j,atSite,prior,prev,pick,done,frame⟩ :=
    last_step a run zero bad guide (front.map code) ks _ mid v rs tr
  simp only [List.length_map,Nat.zero_add] at atSite
  subst site
  have point : lookup (front ++ [.inr app]) front.length = app := by simp [lookup]
  simp only [DistributionBranch.bind,run,actions,issued,preview,point,Except.bind] at prev
  simp only [run,actions,issued,point,Bind.bind,Except.bind,pure,Except.pure] at done
  split at done
  case h_2 => contradiction
  rename_i k hk
  split at done
  · contradiction
  rename_i prob hp
  split at done
  · contradiction
  rename_i scale hs
  have eq := (Except.ok.inj done).symm
  refine ⟨state,seed,ws,j,k,prob,scale,prior,hk,?_,pick,hp,hs,?_,?_,?_⟩
  · split at prev
    · contradiction
    split at prev
    · contradiction
    cases prev
    assumption
  · intro i
    specialize leaves i
    rw [eq] at leaves
    simpa [terminalTree,NativeTrajectory.terminalLeafSlot,scaled,NativeTrajectory.normalize,
      extend,i.isLt] using leaves.2
  · rw [eq] at frame
    rw [frame] at tr
    exact ⟨rs,tr,(trace_bound _ _ _ _ _ tr).2⟩
  · rw [eq] at result
    exact result

#print axioms ordered
#print axioms operands
#print axioms written
#print axioms terminal
end DistributionRows
