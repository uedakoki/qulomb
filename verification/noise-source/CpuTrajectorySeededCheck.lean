import CpuTrajectorySeeded

open Aeneas Aeneas.Std Noise.simulator.density CpuTrajectorySeeded

example {G A S B E Boundary : Type}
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
    try_schedule read call gates apps b (state,seed) ⦃ out =>
      match out.1 with
      | .Ok () => out.2.2 = cursorAfter (channelCount trace) seed
      | .Err e =>
        ∃ front event pending before, trace = front ++ event :: pending ∧
          Schedule.visit (callback actions) (state,seed) front = (.Ok (),before) ∧
          callback actions before (Schedule.event event) = (.Err e,out.2) ∧
          before.2 = cursorAfter (channelCount front) seed ∧
          out.2.2 = cursorAfter (beforeDraw actions before event) before.2 ⦄ :=
  actual_seeded_schedule read call k b bound actions leaf gates apps state seed trailing placement hg ha

example {S B R E : Type} (ready : core.result.Result B E × S)
    (finish : S → B → Tick → core.result.Result R E × S) (s : Word) :
    (onDraw ready finish s).2.2 =
      match ready.1 with
      | .Err _ => s
      | .Ok _ => NativeCpuSeed.sourceAdvance s :=
  terminal_draw ready finish s


example (seed : Word) (word : U64)
    (rolled : Noise.simulator.cpu.sampling.advance_rng ⟨seed⟩ = .ok word) :
    NativeCpuSeed.sourceTick seed = word.bv.toNat / 2^11 :=
  actual_tick seed word rolled

example {G A S B E I R : Type} (actions : Callback G A S B E)
    (trace : List (G ⊕ A)) (initial final : S × Word)
    (ran : Schedule.visit (callback actions) initial trace = (.Ok (),final))
    (checked : I) (terminal : S → I → Tick → core.result.Result R E × S) :
    (onDraw (.Ok checked,final.1) terminal final.2).2.2 =
      cursorAfter (channelCount trace+1) initial.2 :=
  next_terminal_cursor actions trace initial final ran checked terminal
