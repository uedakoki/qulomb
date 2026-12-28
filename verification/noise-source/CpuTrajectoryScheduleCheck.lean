import CpuTrajectorySchedule

open Aeneas Aeneas.Std Noise.simulator.density
open TrajectorySpec CpuTrajectorySchedule

example {F G A E S B : Type} [Field F] [LinearOrder F] {n : Nat}
    (boundaryRead : core.ops.function.Fn B A Usize)
    (callback : core.ops.function.FnMut S (Scheduled G A) (core.result.Result Unit E))
    (k : A → Usize) (b : B) (bound : ∀ a, boundaryRead.call b a = .ok (k a))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (leaf : ∀ s x, callback.call_mut s x = .ok (op s x))
    (gates : Slice G) (apps : Slice A) (start : S)
    (tail : List A) (source : List (Schedule.GateStep G A))
    (hg : gates.val = Schedule.native source)
    (ha : apps.val.map (fun a => ((k a).val,a)) = Schedule.plan 0 tail source)
    (decode : G ⊕ A → Operation n F)
    (read : S → State n F) (tape : S → List F) (budget : Radius F G A)
    (startReference : List F × State n F) (δ : F)
    (init : coupled read tape δ start startReference)
    (stages : ∀ event ∈ Schedule.source tail source, LocalStep decode op read tape budget event) :
    let trace := Schedule.source tail source
    try_schedule boundaryRead callback gates apps b start ⦃ result =>
      match result.1 with
      | .Ok () => ∃ finishReference,
          Run (trace.map decode) startReference finishReference ∧
          (tape result.2 = finishReference.1 ∧
            ∀ i, TrajectoryNormalizationBound.close (accumulated budget δ trace)
              (read result.2 i) (finishReference.2 i)) ∧
          tape result.2 = startReference.1.drop (drawsUsed (trace.map decode))
      | .Err err => ∃ front item pending before, trace = front ++ item :: pending ∧
          Schedule.visit op start front = (.Ok (),before) ∧
          op before (Schedule.event item) = (.Err err,result.2) ⦄ :=
  actual_schedule boundaryRead callback k b bound op leaf gates apps start tail source hg ha
    decode read tape budget startReference δ init stages

example {S E G A : Type}
    (op : S → Scheduled G A → core.result.Result Unit E × S) (trace : List (G ⊕ A))
    (start after : S) (err : E) (stopped : StopsAt op start after err trace)
    (terminal : S → Except E Nat) :
    NativeCpuTrajectory.shot (fun s => scheduledResult (Schedule.visit op s trace))
      terminal (.ok start) = .error err :=
  no_terminal_after_error op trace start after err stopped terminal

-- Require a native key from the accumulated callback postcondition, not True.
example {S E G A F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F] {n : Nat}
    (decode : G ⊕ A → Operation n F) (read : S → State n F) (tape : S → List F)
    (advance : Radius F G A) (trace : List (G ⊕ A))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (start actual : S) (initial ideal : State n F) (draws : List F) (δ : F)
    (draw : F) (j : Fin n)
    (post : ResultPost decode read tape advance trace op start (draws,initial) δ (.Ok (),actual))
    (reference : Run (trace.map decode) (draws,initial) ([draw],ideal))
    (picked : TrajectorySpec.terminal ideal draw j)
    (delivered : S → F) (next : ∀ d rest, tape actual = d::rest → delivered actual = d)
    (prob : Fin n → F) (mag leafError subError sumRound mulRound : F)
    (fits : ∀ i, |(ideal i).1| ≤ mag ∧ |(ideal i).2| ≤ mag)
    (roundLeaf : ∀ i, |prob i-born (read actual) i| ≤ leafError)
    (leafNonneg : 0 ≤ CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError)
    (subNonneg : 0 ≤ subError)
    (finite : F → Bool) (sum : List F → F) (mul sub : F → F → F)
    (invalidLeaf invalidRoot noPositive overflow : E)
    (allValid : ∀ i, finite (prob i) = true ∧ 0 ≤ prob i)
    (totalValid : let total := sum (List.ofFn prob); finite total = true ∧ 0 < total)
    (sumLocal : let a := List.ofFn prob; |sum a-a.sum| ≤ sumRound)
    (startLocal : let total := sum (List.ofFn prob); |mul draw total-draw*total| ≤ mulRound)
    (width : n ≤ 2^64)
    (checks : ∀ i ≤ j.val, let a := List.ofFn prob
      TrajectoryChoiceRefinement.checkedUpdates .cuda sub subError (mul draw (sum a)) (a.take i))
    (leftMargin : let ws := List.ofFn (born ideal)
      let w := CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError
      (ws.take j.val).sum + (CpuTrajectory.thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) ≤ draw*ws.sum)
    (rightMargin : let ws := List.ofFn (born ideal)
      let w := CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError
      draw*ws.sum + (CpuTrajectory.thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) <
        (ws.take (j.val+1)).sum)
    (positiveMass : CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError < born ideal j) :
    NativeCpuTrajectory.terminal finite (fun p => decide (0 ≤ p)) (fun p => decide (0 < p))
      mul sub (fun a b => decide (a < b)) (fun a b => decide (a ≤ b)) sum
      invalidLeaf invalidRoot noPositive overflow (delivered actual) (List.ofFn prob) = .ok j.val :=
  terminal_from_schedule decode read tape advance trace op start actual initial ideal draws δ draw j
    post reference picked delivered next prob mag leafError subError sumRound mulRound
    fits roundLeaf leafNonneg subNonneg finite sum mul sub invalidLeaf invalidRoot noPositive
    overflow allValid totalValid sumLocal startLocal width checks leftMargin rightMargin positiveMass
