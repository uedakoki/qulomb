import GpuDensitySampler

namespace DistributionGpu
open DensityFactory GpuDensitySampler ActualGpuSampler
variable {G P M F E N S : Type}

-- Preparation can change the represented initial planes and limit.
-- Keep both returned values, even for rejection after preparation.
def entered (r : Req G P) (a : Hooks G P M F E N) : Except E (Q G F) := do
  a.quota r
  let lookup ← a.materialize r
  let rows := materialized r.placements lookup
  let (state,limit) ← a.prepare r (initial r.input) rows
  let owners ← rows.mapM fun row => (a.copy row.2.2).map (row.2.1, ·)
  let q := native r state ((borrow rows owners).filterMap id) limit
  a.validate q
  return q

def reduced (l : Lane) (m : Machine G F N) (q : Q G F) (result : Except N (State F)) :=
  (result.mapError (Fault.native l)).bind fun ρ =>
    finish l m ρ (born (2^q.circuit.n) ρ)

theorem frame (l : Lane) (machines : Lane → Machine G F N) (h : Host E)
    (r : Req G P) (a : Hooks G P M F E N) (dev : r.device = device l) :
    prepareFrame r (attach l machines h a) = (entered r a).bind fun q =>
      (reduced l (machines l) q (execute l (machines l) q)).mapError a.publicError := by
  have chosen (q : Q G F) :
      nativeFrame r.device q (attach l machines h a).cpu (attach l machines h a).metal
        (attach l machines h a).cuda (attach l machines h a).finish =
      reduced l (machines l) q (execute l (machines l) q) := by
    simp only [nativeFrame,attach,dev,basis_order]
    cases l <;> rfl
  unfold prepareFrame entered
  simp only [chosen,same_borrowed_planes]
  simp [attach,Bind.bind,Except.bind,Pure.pure,Except.pure]
  split <;> try rfl
  split <;> try rfl
  split <;> try rfl
  split <;> try rfl
  split <;> rename_i hlast <;> rw [hlast]

def stages : List (Stage G F) := [.outputs,.diagonal,.reduction,.sync,.scalarRead]

private theorem first (m : Machine G F N) (xs : List (Stage G F)) (e : N)
    (stop : GpuDensityExecution.run (fun _ stage => m.status stage) () xs = .error e) :
    ∃ prior bad rest, xs = prior ++ bad :: rest ∧
      GpuDensityExecution.run (fun _ stage => m.status stage) () prior = .ok () ∧
      m.status bad = .error e := by
  induction xs with
  | nil => cases stop
  | cons x xs ih =>
    cases h : m.status x with
    | error err =>
      simp only [GpuDensityExecution.run,h,Except.error.injEq] at stop
      exact ⟨[],x,xs,rfl,rfl,by rw [h,stop]⟩
    | ok u =>
      obtain ⟨prior,bad,rest,eq,ok,no⟩ := ih (by simpa only [GpuDensityExecution.run,h] using stop)
      exact ⟨x::prior,bad,rest,by rw [eq]; rfl,by simpa only [GpuDensityExecution.run,h] using ok,no⟩

def Readback (l : Lane) (m : Machine G F N) (q : Q G F) (err : Fault N → E)
    (out : Except E Public) : Prop :=
  match execute l m q with
  | .error e => out = .error (err (.native l e))
  | .ok ρ =>
    match GpuDensityExecution.run (fun _ stage => m.status stage) () stages with
    | .error e => out = .error (err (.native l e)) ∧
      ∃ prior bad rest, stages = prior ++ bad :: rest ∧
        GpuDensityExecution.run (fun _ stage => m.status stage) () prior = .ok () ∧
        m.status bad = .error e
    | .ok () =>
      if traceGuard l && (m.trace ρ).isNone then out = .error (err .cudaTrace)
      else match m.status .diagonalRead with
        | .error e => out = .error (err (.native l e))
        | .ok () => ((born (2^q.circuit.n) ρ).mapM m.widen = none →
            out = .error (err (match l with | .metal => .metalContract | .cuda => .cudaProbability)))

theorem readback (l : Lane) (m : Machine G F N) (q : Q G F) (h : Host E)
    (r : Req G P) (a : Hooks G P M F E N) (shots : Nat) :
    Readback l m q a.publicError (publish r shots h a (reduced l m q (execute l m q))) := by
  unfold Readback reduced
  cases execute l m q with
  | error => rfl
  | ok ρ =>
    dsimp only [Except.mapError,Except.bind]
    cases pre : GpuDensityExecution.run (fun _ stage => m.status stage) () stages with
    | error e =>
      obtain ⟨prior,bad,rest,eq,ok,no⟩ := first m _ _ pre
      rw [first_stage l m ρ _ prior rest bad e eq ok no]
      exact ⟨rfl,prior,bad,rest,eq,ok,no⟩
    | ok =>
      unfold stages at pre
      simp only [finish,pre,Except.mapError,Bind.bind,Except.bind]
      split
      · rfl
      · cases m.status .diagonalRead with
        | error => rfl
        | ok =>
          intro bad
          rw [bad]
          rfl

-- The same selected machine, normalized diagonal and generator reach the
-- public adapter. A failed validation cannot produce a group schedule.
theorem call (l : Lane) (machines : Lane → Machine G F N) (host : Host E)
    (r : Req G P) (a : Hooks G P M F E N) (shots : Nat) (seed : S)
    (draw : S → List Rat → Nat → S × Except E (List Nat))
    (dev : r.device = device l) (prec : r.precision = .f32)
    (mode : r.mode = .standard ∨ r.mode = .ideal) :
    let h := {host with draw := fun ps n => (draw seed ps n).2}
    let out := run r shots (attach l machines h a)
    if shots = 0 then zero r.mode = some (Public.standard []) ∧ out = .ok (.standard []) ∨
      zero r.mode = some (Public.ideal []) ∧ out = .ok (.ideal [])
    else match entered r a with
    | .error e => out = .error e
    | .ok q =>
      let m := machines l
      let send := fun result => publish r shots h a (reduced l m q result)
      out = send (execute l m q) ∧ Readback l m q a.publicError out ∧
      (q.applications.Pairwise (fun x y => x.1 ≤ y.1) →
       (∀ x ∈ q.applications, x.1 ≤ q.circuit.gates.length) →
       ∃ groups, groups.length = q.circuit.gates.length+1 ∧
         GpuDensityExecution.place 0 groups = q.applications ∧ out = send (evolution m q groups)) := by
  intro h out
  split
  next z => rcases mode with hm|hm <;> simp [out,run,z,hm,zero,Pure.pure,Except.pure]
  next pos =>
    unfold out run
    rw [frame l machines h r a dev]
    simp only [pos,↓reduceIte,Bind.bind,Except.bind]
    cases entered r a with
    | error => rfl
    | ok q =>
      dsimp only
      have tail (result : Except (Fault N) Frame) :
          ((result.mapError a.publicError).bind fun f =>
            deliver r shots f a.missing (normalize h) a.weighted h.draw) =
            publish r shots h a result := by
        cases result with
        | error => rfl
        | ok f =>
          rcases mode with hm | hm <;> cases hp : f.probabilities <;>
            simp [deliver,publish,hm,hp,prec,normalize,Except.mapError,Except.map,
              Bind.bind,Except.bind,pure,Except.pure] <;> rename_i xs <;>
            cases total h r.circuit .f32 xs <;> rfl
      have same := tail (reduced l (machines l) q (execute l (machines l) q))
      refine ⟨same,(congrArg (Readback l (machines l) q a.publicError) same).mpr (readback l (machines l) q h r a shots),?_⟩
      intro sorted within
      obtain ⟨groups,size,queue⟩ := GpuDensityExecution.place_complete
        (q.circuit.gates.length+1) 0 q.applications sorted
        (fun x hx => ⟨Nat.zero_le _, by have := within x hx; omega⟩)
      refine ⟨groups,size,queue,?_⟩
      rw [← scheduled l (machines l) q groups size queue.symm]
      exact tail (reduced l (machines l) q (execute l (machines l) q))

#print axioms frame
#print axioms call
end DistributionGpu
