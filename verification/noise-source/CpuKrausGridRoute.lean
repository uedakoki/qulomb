import CpuShotControllerCheck
import CpuKrausExactGrid
import CpuKrausSelectedEndpoint
import Lean.Util.CollectAxioms

open Aeneas Aeneas.Std SelectedNative CollapseRoute
open SelectedNative.simulator.trajectory
open QulombScan.simulator.cpu.measurement

namespace CpuKrausGridRoute

-- A nonnegative binary64 value in significand/exponent form. The primitive
-- premises below say what the real machine operations must do on these
-- representable inputs, including subnormals; they are not Rust/IEEE proofs.
def Fits (x : ℚ) : Prop :=
  ∃ (m : Nat) (e : Int), m < 2^53 ∧ -1074 ≤ e ∧ e ≤ 971 ∧ x = (m : ℚ) * 2^e

def onGrid (decode : F64 → Option ℚ) (e : Int) (x : F64) (n : Nat) : Prop :=
  decode x = some ((n : ℚ) * 2^e)

def sourceThreshold (castWord : Nat → F64) (div mul : F64 → F64 → F64)
    (word : U64) (total : F64) : F64 :=
  let (n,d) := NativeCpuShotController.drawOperands word.bv
  mul (div (castWord n) (castWord d)) total

theorem tick_fits (word : U64) : (NativeCpuShotController.drawOperands word.bv).1 < 2^53 := by
  rw [(CpuShotControllerCheck.actual_integer_draw_operands word.bv).2]
  have h := (MeasurementSeed.advance word.bv).isLt
  omega

theorem represented_threshold
    (decode : F64 → Option ℚ) (castWord : Nat → F64) (div mul : F64 → F64 → F64)
    (castExact : ∀ n ≤ 2^53, decode (castWord n) = some (n : ℚ))
    (divExact : ∀ x y a b, decode x = some a → decode y = some b → b ≠ 0 →
      Fits (a/b) → decode (div x y) = some (a/b))
    (mulExact : ∀ x y a b, decode x = some a → decode y = some b →
      Fits (a*b) → decode (mul x y) = some (a*b))
    (round : Int → Int) (exactRound : ∀ i : Int, i.natAbs ≤ 2^53 → round i = i)
    (word : U64) (counts : List Nat) (grid : counts.sum = 2^53) (e : Int)
    (exponent : -1074 ≤ e ∧ e ≤ 970) (total : F64)
    (actualTotal : decode total = some
      ((Accumulation.sourceFinish round
        ((counts.map CpuExactGrid.integralContribution).foldl (Accumulation.sourceStep round) ⟨0,0⟩) : ℚ) * 2^e)) :
    let operands := NativeCpuShotController.drawOperands word.bv
    onGrid decode e (sourceThreshold castWord div mul word total) operands.1 := by
  let q := (NativeCpuShotController.drawOperands word.bv).1
  have hq : q < 2^53 := tick_fits word
  have hd : (NativeCpuShotController.drawOperands word.bv).2 = 2^53 := by
    rw [(CpuShotControllerCheck.actual_integer_draw_operands word.bv).2]
  have totalExact := CpuExactGrid.generated_total_exact round exactRound counts grid.le
  have ht : onGrid decode e total (2^53) := by
    rw [totalExact, grid] at actualTotal
    exact actualTotal
  have hdraw : (q : ℚ)/(2^53 : ℚ) = (q : ℚ)*2^(-53 : Int) := by
    norm_num [div_eq_mul_inv, zpow_neg]
  have draw := divExact _ _ (q : ℚ) (2^53 : ℚ) (castExact q hq.le)
    (by exact_mod_cast castExact (2^53) (by rfl)) (by norm_num)
    ⟨q,-53,hq,by omega,by omega,hdraw⟩
  have threshold := CpuExactGrid.dyadic_threshold_grid (2^e) q
  have result := mulExact _ total _ _ draw
    (show decode total = some ((2^53 : ℚ)*2^e) by exact_mod_cast ht)
    ⟨q,e,hq,exponent.1,by omega,threshold⟩
  dsimp [onGrid, sourceThreshold]
  rw [hd]
  simpa [threshold] using result

-- This is the source-checked advance_distribution control. All assumptions
-- on comparisons/subtraction are local, not assumptions about a chosen slot.
def step (lt : F64 → F64 → Bool) (sub : F64 → F64 → F64) (r w : F64) : Option Bool × F64 :=
  let positive := lt 0#64 w
  if positive && lt r w then (some true,r)
  else ((if positive then some false else none),sub r w)

private theorem grid_event
    (decode : F64 → Option ℚ) (e : Int) (lt : F64 → F64 → Bool) (sub : F64 → F64 → F64)
    (positive : ∀ w m, onGrid decode e w m → lt 0#64 w = decide (0 < m))
    (before : ∀ r w n m, onGrid decode e r n → onGrid decode e w m → lt r w = decide (n < m))
    (subtract : ∀ r w n m, onGrid decode e r n → onGrid decode e w m →
      m ≤ n → n < 2^53 → onGrid decode e (sub r w) (n-m))
    (r w : F64) (n m : Nat) (hr : onGrid decode e r n) (hw : onGrid decode e w m) (bound : n < 2^53) :
    (step lt sub r w).1 = (CpuExactGrid.event n m).1 ∧
    onGrid decode e (step lt sub r w).2 (CpuExactGrid.event n m).2 := by
  unfold step CpuExactGrid.event
  rw [positive w m hw, before r w n m hr hw]
  by_cases hit : n < m
  · have hp : 0 < m := by omega
    simpa [hp,hit] using hr
  · have h := subtract r w n m hr hw (by omega) bound
    by_cases hp : 0 < m <;> simpa [hp,hit] using h

private theorem visit_represented
    (decode : F64 → Option ℚ) (e : Int) (action : F64 → F64 → Option Bool × F64)
    (event : ∀ r w n m, onGrid decode e r n → onGrid decode e w m → n < 2^53 →
      (action r w).1 = (CpuExactGrid.event n m).1 ∧
      onGrid decode e (action r w).2 (CpuExactGrid.event n m).2)
    {weights : List F64} {counts : List Nat}
    (bins : List.Forall₂ (onGrid decode e) weights counts)
    (residual : F64) (n index : Nat) (last : Option Nat)
    (atGrid : onGrid decode e residual n) (inside : n < counts.sum) (bound : n < 2^53) :
    (SourceScan.visit action residual index last weights).1 = some (index + CDF.select counts n) := by
  induction bins generalizing residual n index last with
  | nil => simp at inside
  | @cons w m rest counts hw paired ih =>
    have stepEq := event residual w n m atGrid hw bound
    rcases eqn : action residual w with ⟨flag,next⟩
    rw [eqn] at stepEq
    by_cases hit : n < m
    · have hm : 0 < m := by omega
      have flagEq : flag = some true := by simpa [CpuExactGrid.event, hm, hit] using stepEq.1
      simp [SourceScan.visit, eqn, flagEq, CDF.select, hit]
    · have further : n-m < counts.sum := by simp only [List.sum_cons] at inside; omega
      have nextGrid : onGrid decode e next (n-m) := by simpa [CpuExactGrid.event, hit] using stepEq.2
      by_cases hp : 0 < m
      · have flagEq : flag = some false := by simpa [CpuExactGrid.event, hit, hp] using stepEq.1
        simp [SourceScan.visit, eqn, flagEq, CDF.select, hit,
          ih next (n-m) (index+1) (some index) nextGrid further (by omega)]; omega
      · have flagEq : flag = none := by simpa [CpuExactGrid.event, hit, hp] using stepEq.1
        simp [SourceScan.visit, eqn, flagEq, CDF.select, hit,
          ih next (n-m) (index+1) last nextGrid further (by omega)]; omega

/-- The Option→result observation passes exactly the same Some slot. Its
    error argument is immaterial on the certified positive grid. -/
def scanPicker (invalid : error.CoreError) (found : Option Usize) :
    core.ops.function.FnOnce U64 (Slice F64) PickedTail.Selection :=
  ⟨fun _ _ => .ok (found.elim (.Err invalid) .Ok)⟩

/-- Connect the actual emitted scanner and final tail on the same buffers,
    starting from the represented operand of the guarded source multiplication.
    The observation adapts the picker, not the outer Rust registration ABI. -/
theorem represented_scan_feeds_tail
    (decode : F64 → Option ℚ) (e : Int) (lt : F64 → F64 → Bool) (sub : F64 → F64 → F64)
    (positive : ∀ w m, onGrid decode e w m → lt 0#64 w = decide (0 < m))
    (before : ∀ r w n m, onGrid decode e r n → onGrid decode e w m → lt r w = decide (n < m))
    (subtract : ∀ r w n m, onGrid decode e r n → onGrid decode e w m →
      m ≤ n → n < 2^53 → onGrid decode e (sub r w) (n-m))
    (inst : core.ops.function.FnMut F64 F64 (Option Bool))
    (actualEvent : ∀ r w, inst.call_mut r w = .ok (step lt sub r w))
    (word : U64) (weights : Slice F64) (counts : List Nat)
    (grid : counts.sum = 2^53) (bins : List.Forall₂ (onGrid decode e) weights.val counts)
    (castWord : Nat → F64) (div mul : F64 → F64 → F64)
    (castExact : ∀ n ≤ 2^53, decode (castWord n) = some (n : ℚ))
    (divExact : ∀ x y a b, decode x = some a → decode y = some b → b ≠ 0 →
      Fits (a/b) → decode (div x y) = some (a/b))
    (mulExact : ∀ x y a b, decode x = some a → decode y = some b →
      Fits (a*b) → decode (mul x y) = some (a*b))
    (round : Int → Int) (exactRound : ∀ i : Int, i.natAbs ≤ 2^53 → round i = i)
    (exponent : -1074 ≤ e ∧ e ≤ 970) (total : F64)
    (actualTotal : decode total = some
      ((Accumulation.sourceFinish round
        ((counts.map CpuExactGrid.integralContribution).foldl (Accumulation.sourceStep round) ⟨0,0⟩) : ℚ) * 2^e))
    (invalid : error.CoreError) (initial32 : Frame F32) (initial64 : Frame F64) :
    scan_distribution inst weights (sourceThreshold castWord div mul word total) ⦃ out =>
      ∃ slot : Usize, out.1 = some slot ∧
        slot.val = CDF.select counts (NativeCpuShotController.drawOperands word.bv).1 ∧
        (scanPicker invalid out.1).call_once word weights = .ok (.Ok slot) ∧
        select_and_collapse_loop.body (scanPicker invalid out.1) PickedTail.controlView32 word weights initial32
          (Slice.len weights) = (do
            let (result,frame) ← PickedTail.controlView32.call_mut initial32 (.Collapse slot)
            match result with
            | .Err err => .ok (.done (.Err err,weights,frame))
            | .Ok _ => .ok (.done (.Ok (),weights,frame))) ∧
        select_and_collapse_loop.body (scanPicker invalid out.1) PickedTail.controlView64 word weights initial64
          (Slice.len weights) = (do
            let (result,frame) ← PickedTail.controlView64.call_mut initial64 (.Collapse slot)
            match result with
            | .Err err => .ok (.done (.Err err,weights,frame))
            | .Ok _ => .ok (.done (.Ok (),weights,frame))) ⦄ := by
  let start := sourceThreshold castWord div mul word total
  have startGrid := represented_threshold decode castWord div mul castExact divExact mulExact
    round exactRound word counts grid e exponent total actualTotal
  apply WP.spec_mono (SourceScan.generated_scan inst (step lt sub) actualEvent weights start)
  intro out h
  have tick := tick_fits word
  have choice := congrArg Prod.fst h
  rw [visit_represented decode e (step lt sub) (grid_event decode e lt sub positive before subtract)
    bins start _ 0 none startGrid (grid ▸ tick) tick, Nat.zero_add] at choice
  cases found : out.1 with
  | none => simp [found] at choice
  | some slot =>
    -- Check the Option adapter independently of the worker/result equation.
    have exactPick : (scanPicker invalid (some slot)).call_once word weights = .ok (.Ok slot) := rfl
    have feeds {W : Type} (worker : core.ops.function.FnMut (Frame W) BranchVisit Outcome) (initial : Frame W) :
        select_and_collapse_loop.body (scanPicker invalid (some slot)) worker word weights initial
          (Slice.len weights) = (do
            let (result,frame) ← worker.call_mut initial (.Collapse slot)
            match result with
            | .Err err => .ok (.done (.Err err,weights,frame))
            | .Ok _ => .ok (.done (.Ok (),weights,frame))) := by
      rw [PickedTail.tail_uses_picker, exactPick]
      simp; rfl
    exact ⟨slot,rfl,by simpa [found] using choice,exactPick,feeds _ _,feeds _ _⟩

#print axioms represented_threshold
#print axioms represented_scan_feeds_tail

-- The ordinary gate consumes the full endpoint independently of the proof above:
-- one scanner result, the same picker index, and both emitted return frames.
theorem ordinary_requires_both_selected_frames
    (decode : F64 → Option ℚ) (e : Int) (lt : F64 → F64 → Bool) (sub : F64 → F64 → F64)
    (positive : ∀ w m, onGrid decode e w m → lt 0#64 w = decide (0 < m))
    (before : ∀ r w n m, onGrid decode e r n → onGrid decode e w m → lt r w = decide (n < m))
    (subtract : ∀ r w n m, onGrid decode e r n → onGrid decode e w m →
      m ≤ n → n < 2^53 → onGrid decode e (sub r w) (n-m))
    (inst : core.ops.function.FnMut F64 F64 (Option Bool))
    (actualEvent : ∀ r w, inst.call_mut r w = .ok (step lt sub r w))
    (word : U64) (weights : Slice F64) (counts : List Nat)
    (grid : counts.sum = 2^53) (bins : List.Forall₂ (onGrid decode e) weights.val counts)
    (castWord : Nat → F64) (div mul : F64 → F64 → F64)
    (castExact : ∀ n ≤ 2^53, decode (castWord n) = some (n : ℚ))
    (divExact : ∀ x y a b, decode x = some a → decode y = some b → b ≠ 0 →
      Fits (a/b) → decode (div x y) = some (a/b))
    (mulExact : ∀ x y a b, decode x = some a → decode y = some b →
      Fits (a*b) → decode (mul x y) = some (a*b))
    (round : Int → Int) (exactRound : ∀ i : Int, i.natAbs ≤ 2^53 → round i = i)
    (exponent : -1074 ≤ e ∧ e ≤ 970) (total : F64)
    (actualTotal : decode total = some
      ((Accumulation.sourceFinish round
        ((counts.map CpuExactGrid.integralContribution).foldl (Accumulation.sourceStep round) ⟨0,0⟩) : ℚ) * 2^e))
    (invalid : error.CoreError) (initial32 : Frame F32) (initial64 : Frame F64) :
    scan_distribution inst weights (sourceThreshold castWord div mul word total) ⦃ out =>
      ∃ slot : Usize, out.1 = some slot ∧
        slot.val = CDF.select counts (NativeCpuShotController.drawOperands word.bv).1 ∧
        (scanPicker invalid out.1).call_once word weights = .ok (.Ok slot) ∧
        select_and_collapse_loop.body (scanPicker invalid out.1) PickedTail.controlView32 word weights initial32
          (Slice.len weights) = (do
            let (result,frame) ← PickedTail.controlView32.call_mut initial32 (.Collapse slot)
            match result with
            | .Err err => .ok (.done (.Err err,weights,frame))
            | .Ok _ => .ok (.done (.Ok (),weights,frame))) ∧
        select_and_collapse_loop.body (scanPicker invalid out.1) PickedTail.controlView64 word weights initial64
          (Slice.len weights) = (do
            let (result,frame) ← PickedTail.controlView64.call_mut initial64 (.Collapse slot)
            match result with
            | .Err err => .ok (.done (.Err err,weights,frame))
            | .Ok _ => .ok (.done (.Ok (),weights,frame))) ⦄ :=
  represented_scan_feeds_tail decode e lt sub positive before subtract inst actualEvent
    word weights counts grid bins castWord div mul castExact divExact mulExact
    round exactRound exponent total actualTotal invalid initial32 initial64

-- The permitted opaque leaves are only the two registered worker bodies'
-- numeric operations/copy payloads, not an oracle for picking or its proof.
run_cmd do
  let names ← Lean.collectAxioms ``ordinary_requires_both_selected_frames
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound,
    ``simulator.trajectory.apply_kraus_f32, ``simulator.trajectory.apply_kraus_f64,
    ``simulator.trajectory.normalize_f32, ``simulator.trajectory.normalize_f64,
    ``F32.Insts.CoreCloneClone.clone, ``F64.Insts.CoreCloneClone.clone]
  let extra := names.filter (fun ax => !allowed.contains ax)
  if !extra.isEmpty then
    Lean.throwError m!"unexpected axiom in CPU Kraus checked endpoint: {extra.toList}"
  Lean.logInfo "CPU Kraus checked endpoint: axiom allowlist checked"
end CpuKrausGridRoute
