import Control
import NativeCpuSeed
import MeasurementSeed

/-! Deterministic native CPU cursor custody for an explicit seed. A certificate
pins the validated source operations around each reached draw. No IID, no
particular branch frequencies and no all-input IEEE refinement are claimed. -/
namespace CpuTrajectorySeeded

open Aeneas Aeneas.Std Noise.simulator.density

abbrev Word := BitVec 64

theorem advance_bits (seed : Word) :
    NativeCpuSeed.sourceAdvance seed = MeasurementSeed.advance seed := by
  simp [NativeCpuSeed.sourceAdvance,MeasurementSeed.advance]
  exact BitVec.mul_comm _ _

theorem actual_advance (seed : Word) : ∃ next : U64,
    Noise.simulator.cpu.sampling.advance_rng ⟨seed⟩ = .ok next ∧
    next.bv = NativeCpuSeed.sourceAdvance seed := by
  refine ⟨core.num.U64.wrapping_add (core.num.U64.wrapping_mul ⟨seed⟩ 6364136223846793005#u64) 1#u64,
    ?_,rfl⟩
  simp [Noise.simulator.cpu.sampling.advance_rng,lift]

-- The post-update compiled word, not the supplied seed itself, feeds
-- the shift/division's numerator. Cast and division are the binary64 seam.
theorem actual_tick (seed : Word) (word : U64)
    (rolled : Noise.simulator.cpu.sampling.advance_rng ⟨seed⟩ = .ok word) :
    NativeCpuSeed.sourceTick seed = word.bv.toNat / 2^11 := by
  obtain ⟨actual, step, bits⟩ := actual_advance seed
  have same := Aeneas.Std.Result.ok_injective (step.symm.trans rolled)
  subst word
  unfold NativeCpuSeed.sourceTick
  rw [bits]

theorem tick_below_grid (seed : Word) : NativeCpuSeed.sourceTick seed < 2^53 := by
  have h := (NativeCpuSeed.sourceAdvance seed).isLt
  unfold NativeCpuSeed.sourceTick
  omega

-- Two integers and a power of two describe the exact native draw after
-- the shift. A primitive IEEE connection can decode that as tick/2^53;
-- neither this grid nor its deterministic iteration is a probability law.
abbrev Tick := Nat

def cursorAfter (count : Nat) (seed : Word) : Word :=
  NativeCpuSeed.sourceAdvance^[count] seed

private theorem cursorAfter_more (n : Nat) (s : Word) :
    cursorAfter (n+1) s = cursorAfter n (NativeCpuSeed.sourceAdvance s) :=
  Function.iterate_succ_apply ..

def onDraw {S B R E : Type} (checked : core.result.Result B E × S)
    (finish : S → B → Tick → core.result.Result R E × S) (seed : Word) :
    (core.result.Result R E) × (S × Word) :=
  match checked with
  | (.Err e, state) => (.Err e,(state,seed))
  | (.Ok payload, state) =>
    let (result, changed) := finish state payload (NativeCpuSeed.sourceTick seed)
    (result,(changed,NativeCpuSeed.sourceAdvance seed))

-- Native handled events: raw CPU gate does not receive the cursor.
-- A channel first visits/checks its weights and total, then consumes
-- exactly one draw; the residual walk and reapply may still error.
structure Callback (G A S B E : Type) where
  gate : S → G → core.result.Result Unit E × S
  prepare : S → A → core.result.Result B E × S
  collapse : S → A → B → Tick → core.result.Result Unit E × S

def callback {G A S B E : Type} (action : Callback G A S B E)
    (frame : S × Word) : Scheduled G A → (core.result.Result Unit E) × (S × Word)
  | .Gate g =>
    let (out,state) := action.gate frame.1 g
    (out,(state,frame.2))
  | .Channel a =>
    onDraw (action.prepare frame.1 a) (fun s p tick => action.collapse s a p tick) frame.2

def channelCount {G A : Type} : List (G ⊕ A) → Nat
  | [] => 0
  | .inl _ :: tail => channelCount tail
  | .inr _ :: tail => channelCount tail+1

theorem successful_prefix {G A S B E : Type} (act : Callback G A S B E)
    (trace : List (G ⊕ A)) (initial final : S × Word)
    (ok : Schedule.visit (callback act) initial trace = (.Ok (),final)) :
    final.2 = cursorAfter (channelCount trace) initial.2 := by
  induction trace generalizing initial with
  | nil =>
    have eq := congrArg Prod.snd ok
    simpa [Schedule.visit,channelCount,cursorAfter] using congrArg Prod.snd eq.symm
  | cons e rest ih =>
    cases e with
    | inl g =>
      rcases h : act.gate initial.1 g with ⟨result,state⟩
      cases result with
      | Err err => simp [Schedule.visit,Schedule.event,callback,h] at ok
      | Ok u =>
        cases u
        have tail : Schedule.visit (callback act) (state,initial.2) rest = (.Ok (),final) := by
          simpa [Schedule.visit,Schedule.event,callback,h] using ok
        exact ih (state,initial.2) tail
    | inr a =>
      rcases h : act.prepare initial.1 a with ⟨readiness,state⟩
      cases readiness with
      | Err err => simp [Schedule.visit,Schedule.event,callback,onDraw,h] at ok
      | Ok payload =>
        rcases c : act.collapse state a payload (NativeCpuSeed.sourceTick initial.2) with ⟨result,next⟩
        cases result with
        | Err e => simp [Schedule.visit,Schedule.event,callback,onDraw,h,c] at ok
        | Ok u =>
          cases u
          have tail : Schedule.visit (callback act) (next,NativeCpuSeed.sourceAdvance initial.2) rest =
              (.Ok (),final) := by
            simpa [Schedule.visit,Schedule.event,callback,onDraw,h,c] using ok
          exact (ih (next,NativeCpuSeed.sourceAdvance initial.2) tail).trans (cursorAfter_more ..).symm

def beforeDraw {G A S B E : Type} (act : Callback G A S B E) (state : S × Word)
    (event : G ⊕ A) : Nat :=
  match event with
  | .inl _ => 0
  | .inr a => match (act.prepare state.1 a).1 with
    | .Err _ => 0
    | .Ok _ => 1

theorem reached_failure {G A S B E : Type} (act : Callback G A S B E)
    (trace : List (G ⊕ A)) (initial after : S × Word) (error : E)
    (failed : Schedule.visit (callback act) initial trace = (.Err error,after)) :
    ∃ front event pending before, trace = front ++ event :: pending ∧
      Schedule.visit (callback act) initial front = (.Ok (),before) ∧
      callback act before (Schedule.event event) = (.Err error,after) ∧
      before.2 = cursorAfter (channelCount front) initial.2 ∧
      after.2 = cursorAfter (beforeDraw act before event) before.2 := by
  obtain ⟨front,event,pending,before,traceEq,ok,last⟩ :=
    CpuTrajectorySchedule.visit_error (callback act) trace initial after error failed
  refine ⟨front,event,pending,before,traceEq,ok,last,successful_prefix act front initial before ok,?_⟩
  have seedEq := congrArg (fun o : core.result.Result Unit E × (S × Word) => o.2.2) last
  cases event with
  | inl g =>
    rcases h : act.gate before.1 g with ⟨out,state⟩
    simpa [Schedule.event,callback,h,beforeDraw,cursorAfter] using seedEq.symm
  | inr a =>
    rcases h : act.prepare before.1 a with ⟨ready,state⟩
    cases ready with
    | Err e => simpa [Schedule.event,callback,onDraw,h,beforeDraw,cursorAfter] using seedEq.symm
    | Ok p =>
      rcases c : act.collapse state a p (NativeCpuSeed.sourceTick before.2) with ⟨out,changed⟩
      simpa [Schedule.event,callback,onDraw,h,c,beforeDraw,cursorAfter] using seedEq.symm

-- Terminal uses the same one-draw boundary after its own finite checks.
-- Rejection at those checks performs no draw; later failure preserves the
-- increment in the internal state, but no published partial rows.
theorem terminal_draw {S B R E : Type} (ready : core.result.Result B E × S)
    (finish : S → B → Tick → core.result.Result R E × S) (s : Word) :
    (onDraw ready finish s).2.2 =
      match ready.1 with
      | .Err _ => s
      | .Ok _ => NativeCpuSeed.sourceAdvance s := by
  rcases ready with ⟨r, state⟩
  cases r <;> rfl

-- This is the real generated scheduler at an explicit initial cursor.
-- The caller still certifies each native callback invocation and the
-- evaluated guards; the cursor count is a result, not a callback premise.
theorem actual_seeded_schedule {G A S B E Boundary : Type}
    (read : core.ops.function.Fn Boundary A Usize)
    (call : core.ops.function.FnMut (S × Word) (Scheduled G A) (core.result.Result Unit E))
    (k : A → Usize) (b : Boundary) (bound : ∀ a, read.call b a = .ok (k a))
    (actions : Callback G A S B E)
    (leaf : ∀ s x, call.call_mut s x = .ok (callback actions s x))
    (gates : Slice G) (apps : Slice A) (state : S) (seed : Word)
    (trailing : List A) (placement : List (Schedule.GateStep G A))
    (hg : gates.val = Schedule.native placement)
    (ha : apps.val.map (fun a => ((k a).val,a)) = Schedule.plan 0 trailing placement) :
    let trace := Schedule.source trailing placement
    try_schedule read call gates apps b (state,NativeCpuSeed.explicit seed) ⦃ out =>
      match out.1 with
      | .Ok () => out.2.2 = cursorAfter (channelCount trace) seed
      | .Err e =>
        ∃ front event pending before, trace = front ++ event :: pending ∧
          Schedule.visit (callback actions) (state,seed) front = (.Ok (),before) ∧
          callback actions before (Schedule.event event) = (.Err e,out.2) ∧
          before.2 = cursorAfter (channelCount front) seed ∧
          out.2.2 = cursorAfter (beforeDraw actions before event) before.2 ⦄ := by
  let trace := Schedule.source trailing placement
  have replay := Schedule.replay read call k b bound (callback actions) leaf
    gates apps (state,seed) trailing placement hg ha
  apply WP.spec_mono replay
  intro out eq
  rw [eq]
  rcases ran : Schedule.visit (callback actions) (state,seed) trace with ⟨res,after⟩
  cases res with
  | Ok done =>
    cases done
    exact successful_prefix actions trace (state,seed) after ran
  | Err e => exact reached_failure actions trace (state,seed) after e ran

-- Given the actual valid terminal phase after a successful schedule,
-- one more cursor step is taken even when the terminal's later work fails.
theorem next_terminal_cursor {G A S B E I R : Type}
    (actions : Callback G A S B E) (trace : List (G ⊕ A)) (initial final : S × Word)
    (ran : Schedule.visit (callback actions) initial trace = (.Ok (),final))
    (checked : I) (terminal : S → I → Tick → core.result.Result R E × S) :
    (onDraw (.Ok checked,final.1) terminal final.2).2.2 =
      cursorAfter (channelCount trace+1) initial.2 := by
  rw [terminal_draw, successful_prefix actions trace initial final ran]
  change NativeCpuSeed.sourceAdvance (cursorAfter (channelCount trace) initial.2) =
    cursorAfter (channelCount trace+1) initial.2
  exact (Function.iterate_succ_apply' ..).symm

#print axioms actual_seeded_schedule
#print axioms next_terminal_cursor

#print axioms actual_advance
#print axioms actual_tick
#print axioms tick_below_grid
#print axioms successful_prefix
#print axioms reached_failure
#print axioms terminal_draw

end CpuTrajectorySeeded
