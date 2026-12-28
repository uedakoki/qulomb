import NoiseCall
import CpuKrausStoreJoin
import CpuClosure

namespace DistributionRows.NoiseCall.Cpu
open CpuNoisyPublic CpuKrausOrderedCommit CpuKrausComposition
open DistributionQuri.Dispatch (Payload)
open QuriTrajectoryBridge (Application)
open CpuWrites (Operand Context)
open CpuDensityEstimateRun (replaceBits)
variable {E : Type} {n : Nat}

-- Decoded scalar rounding and the integer grid of the compensated accumulator.
structure Arithmetic where
  wide : ℚ → ℚ
  narrow : ℚ → ℚ
  sqrt : ℚ → ℚ
  recip : ℚ → ℚ
  unit : ℚ
  encode : ℚ → Int
  round : Int → Int

def single : Precision → Bool
  | .f32 => true
  | .f64 => false

def rows (a : Arithmetic) (prec : Precision) (live : Lanes ℚ) (qs : List Nat)
    (k : Nat → Nat → ℚ × ℚ) :=
  let d := 2^qs.length
  let cast := if single prec then a.narrow else id
  let rnd := if single prec then a.narrow else a.wide
  let mul := fun x y => rnd (x*y)
  let add := fun x y => rnd (x+y)
  let product := fun (x y : ℚ × ℚ) =>
    (rnd (mul x.1 y.1 - mul x.2 y.2),add (mul x.1 y.2) (mul x.2 y.1))
  let coeff := fun j => Prod.map cast cast (k (j/d) (j%d))
  liveRow (replaceBits qs) d 0 id add product coeff (fun i : Fin live.length => live[i.val])

def leaf (a : Arithmetic) (prec : Precision) (z : Cell ℚ) :=
  a.encode (CpuKrausStoreJoin.leafValue (single prec) (fun x => a.wide (x*x))
    (fun x y => a.wide (x+y)) z.1 z.2)

def stage (a : Arithmetic) (prec : Precision) (live : Lanes ℚ) (qs : List Nat)
    (k : Nat → Nat → ℚ × ℚ) :=
  staged a.round (leaf a prec) (fun _ => ⟨0,0,0,0,0,0⟩)
    (values (coordinates live.length (2^qs.length) qs) (replaceBits qs) (rows a prec live qs k))
    (fun _ => (0,0))

def applyRow (a : Arithmetic) (finite : ℚ → Bool) (bad : E) (prec : Precision)
    (live : Lanes ℚ) (qs : List Nat) (k : Nat → Nat → ℚ × ℚ) :=
  let run := stage a prec live qs k
  let mass := a.unit * (run.2 : ℚ)
  if !finite mass || decide (mass < 0) then Except.error bad
  else .ok ((List.range live.length).map run.1,mass)

def normalize (a : Arithmetic) (finite : ℚ → Bool) (bad : E) (prec : Precision)
    (scratch : Lanes ℚ) (mass : ℚ) :=
  if !finite mass || !decide (0 < mass) then Except.error bad
  else .ok (scratch.map (CpuKrausStoreJoin.published (single prec) a.wide a.narrow
    (a.recip (a.sqrt mass))))

-- The norm guard controls both planes. The selected scratch is indexed
-- before publication, with exactly one binary64 product and optional cast.
theorem normalized (a : Arithmetic) (finite : ℚ → Bool) (bad : E) (prec : Precision)
    (scratch : Lanes ℚ) (mass : ℚ) :
    normalize a finite bad prec scratch mass =
      (normGuard finite bad a.sqrt a.recip
        (fun x s => if single prec then a.narrow (a.wide (x*s)) else a.wide (x*s))
        (fun i : Fin scratch.length => scratch[i.val]) mass).map List.ofFn := by
  unfold normalize normGuard
  split
  · rfl
  · simp only [Except.map]
    congr 1
    apply List.ext_getElem
    · simp
    · intro i hi hj
      rw [List.getElem_map,List.getElem_ofFn]
      rfl

#print axioms normalized

def liveState (live : Lanes ℚ) : CpuMixedSchedule.State n :=
  CpuPlannedOutcome.readPlane (live.map Prod.fst,live.map Prod.snd)

def gate (ctx : Context E) (live : Lanes ℚ) (g : Operand n) :=
  (CpuGateBoundary.outcome (Operand.gate ctx false (liveState live) g)).map fun y =>
    (CpuWrites.planes y).1.zip (CpuWrites.planes y).2

theorem direct (ctx : Context E) (live : Lanes ℚ) (g : Operand n) :
    gate ctx live g =
      (CpuGateBoundary.outcome (Operand.effect ctx false (liveState live) g)).map fun y =>
        (CpuWrites.planes y).1.zip (CpuWrites.planes y).2 := by
  rw [gate,Operand.gate_eq]

def install (p : Primitives Payload ℚ ℚ E) (a : Arithmetic) (ctx : Context E)
    (decoded : Payload → Operand n) : Primitives Payload ℚ ℚ E :=
  {p with gate := fun _ live g => gate ctx live (decoded g)
          apply := applyRow a p.finite p.invalidBranch
          normalize := normalize a p.finite p.invalidBranch}

set_option linter.defProp false in
def writes := fun (a : Arithmetic) (prec : Precision) (live : Lanes ℚ) (qs : List Nat)
    (k : Nat → Nat → ℚ × ℚ)
    (cover : (NativeCpuKrausWeight.addresses live.length (2^qs.length) qs
      (replaceBits qs)).Perm (List.range live.length)) =>
  let budget := fun _ : Nat => Accumulation.Contribution.mk 0 0 0 0 0 0
  let eval := rows a prec live qs k
  let empty := fun _ : Nat => ((0,0) : Cell ℚ)
  let placed := staged_same_lanes_weight a.round (leaf a prec) budget _ _ _ _ eval empty cover
  let overwritten := fun old => previous_scratch_irrelevant a.round (leaf a prec) budget
    _ _ _ _ eval empty old cover
  And.intro placed overwritten

#print axioms writes
#print axioms direct

-- Check every selector outcome, including the residual fallback. A preview
-- failure consumes no word; a failure after the draw keeps the original live row.
theorem channel (p : Primitives Payload ℚ ℚ E) (a : Arithmetic) (ctx : Context E)
    (decoded : Payload → Operand n) (prec : Precision) (live : Lanes ℚ)
    (app : Application ℚ) (word : CpuShotContract.Word) :
    let actual := install p a ctx decoded
    let result := CpuTrajectorySeeded.callback (actions actual prec) (live,word) (.Channel app)
    let fail := fun e w => result = (.Err e,live,w)
    let next := MeasurementSeed.advance word
    match prepare actual prec live app with
    | .error e => fail e word
    | .ok ws =>
      match pick actual actual.invalidBranch ws (NativeCpuSeed.sourceTick word) with
      | .error e => fail e next
      | .ok i => match app.operators[i]? with
        | none => fail p.invalidBranch next
        | some k =>
          match applyRow a p.finite p.invalidBranch prec live app.targets k with
          | .error e => fail e next
          | .ok (scratch,mass) =>
            match normalize a p.finite p.invalidBranch prec scratch mass with
            | .error e => fail e next
            | .ok planes =>
              result = (.Ok (),planes,next) ∧
              ∀ old, OwnedKrausCallback.visit
                (ownApply (fun v _ j => match app.operators[j]? with
                  | none => .error p.invalidBranch
                  | some op => applyRow a p.finite p.invalidBranch prec v app.targets op))
                (ownNormalize (normalize a p.finite p.invalidBranch prec)) true
                ⟨live,old⟩ i = (.Ok mass,⟨planes,planes⟩) := by
  intro actual result fail next
  simp only [fail,result,CpuTrajectorySeeded.callback,actions,CpuTrajectorySeeded.onDraw,
    CpuTrajectorySeeded.advance_bits,next,commit,NativeCpuTrajectory.collapse,bind,Except.bind]
  cases prep : prepare actual prec live app with
  | error => rfl
  | ok ws =>
    cases sel : pick actual actual.invalidBranch ws (NativeCpuSeed.sourceTick word) with
    | error => simp only [sel]; rfl
    | ok i =>
      cases idx : app.operators[i]? with
      | none => simp only [sel,idx]; rfl
      | some k =>
        cases made : applyRow a p.finite p.invalidBranch prec live app.targets k with
        | error => simp only [actual,install] at *; simp only [sel,idx,made]; rfl
        | ok pair =>
          obtain ⟨scratch,mass⟩ := pair
          cases norm : normalize a p.finite p.invalidBranch prec scratch mass <;>
            simp only [actual,install] at * <;> simp only [sel,idx,made,norm]
          · rfl
          refine ⟨rfl,fun old => ?_⟩
          apply OwnedKrausCallback.selected_returns_both _ _ _ _ _ scratch
          · simp only [ownApply,idx,made]
          · simp only [ownNormalize,norm]

#print axioms channel

-- Read the ideal complex column on the same real basis vector as the direct gate.
noncomputable def matrix (ctx : Context E) (decoded : Payload → Operand n)
    (g : Payload) : TrajectorySpec.Matrix (2^n) ℚ :=
  let ref := Operand.reference ctx (decoded g)
  fun i j => (ref (i,false) (j,false),ref (i,true) (j,false))

set_option linter.defProp false in
def submitted := fun (events : List Event) (tail : List Hit) (admission : Admission E)
    (p : Primitives Payload ℚ ℚ E) (a : Arithmetic) (ctx : Context E)
    (decoded : Payload → Operand n) (setup : Setup Payload ℚ E) (input : Factory ℚ)
    (cursor shots : Nat) (src : DistributionFinite.Source) (k : Fin (2^n)) (δ : ℚ)
    (nonempty : 0 < src.length) (issued : 0 < shots) (pos : 0 < δ) =>
  let prec : Precision := match ctx.precision with | .f32 => .f32 | .f64 => .f64
  let actual := install p a ctx decoded
  let c := circuit events tail (fun i => (admission.owners i).arity)
    (fun i => (admission.owners i).table)
  let initial := owner actual prec (2^n) input
  let shot := fun old word => perShot actual prec initial old word (trace c)
  let stop := failedShot actual prec c initial
  let issuedChannel := channel p a ctx decoded prec
  let issuedGate := fun live g => direct ctx live (decoded g)
  let storage := fun live (app : Application ℚ) (j : Fin app.operators.length) =>
    writes a prec live app.targets app.operators[j]
  let stores := And.intro storage (normalized a p.finite p.invalidBranch prec)
  let call := cpu events tail admission actual prec setup input (matrix ctx decoded)
    cursor shots src k δ nonempty issued pos
  And.intro call (And.intro shot (And.intro stop (And.intro issuedGate (And.intro stores issuedChannel))))

#print axioms submitted
end DistributionRows.NoiseCall.Cpu
