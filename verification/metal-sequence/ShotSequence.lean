import ShotGate

namespace ShotGate
open FusedMetal.Wide MetalNumeric MetalEntry MetalAction GateRoundoff GpuAdjacentConditional
open GpuMeasurementReplay GpuShotTrajectory GpuCall
open MixedSeed (Planes position layout choose cut MeasurementOp)
open MeasurementHistory (history Hit)

variable {a : Arithmetic} {op : Ops} {issue : Issue} {r : MixedSeed.Request}
  {b : Backend} {s i : Nat} {p q : Planes} {hits : List Hit}
  {rest : List (Instruction Source)}

-- Cut the path supplied by GpuCall.published at any instruction boundary.
theorem prefix_path (pre : List (Instruction Source))
    (path : Path (launch a op issue) r b s i p (pre ++ rest) q hits) :
    ∃ mid prior later, hits = prior ++ later ∧
      history (position (layout r b s)) p
        (MixedSeed.schedule r b s i (pre.map (GpuCall.lower arity (launch a op issue) b))) =
          .ok (mid,prior) ∧
      Path (launch a op issue) r b s (i+prior.length) mid rest q later := by
  induction pre generalizing i p hits with
  | nil => exact ⟨p,[],hits,rfl,rfl,path⟩
  | cons cmd pre ih =>
    cases path with
    | gate sent tail =>
      obtain ⟨mid,prior,later,eq,h,t⟩ := ih tail
      exact ⟨mid,prior,later,eq,by simpa only [List.map_cons,GpuCall.lower,MixedSeed.schedule,
        history,bind,same_planes,sent,Except.bind] using h,t⟩
    | measure m key scale pick tail =>
      obtain ⟨mid,prior,later,eq,h,t⟩ := ih tail
      refine ⟨mid,(key,m.d)::prior,later,by rw [eq]; rfl,?_,?_⟩
      · simp only [List.map_cons,GpuCall.lower,MixedSeed.schedule,history,bind,
          MixedSeed.counter_source,pick,Except.bind,h,pure,Except.pure]
      · rw [List.length_cons, ← Nat.add_assoc, Nat.add_right_comm]
        exact t

def batch (a : Arithmetic) (b : Backend) (gs : List Source) :=
  gs.flatMap fun g => requests (gateView a b g)

def latest (a : Arithmetic) (op : Ops) (b : Backend) (l : Layout) (gs : List Source)
    (p : Planes) := (batch a b gs).foldl (store op l) p

theorem segment (gs : List Source)
    (path : Path (launch a op issue) r b s i p (gs.map Sum.inl ++ rest) q hits) :
    Path (launch a op issue) r b s i (latest a op b (layout r b s) gs p) rest q hits := by
  induction gs generalizing p with
  | nil => exact path
  | cons g gs ih =>
    cases path with
    | gate call tail =>
      rw [(handoff call).2.1] at tail
      simpa only [latest,batch,List.flatMap_cons,List.foldl_append,output] using ih tail

-- The bound is accumulated across the whole uninterrupted gate interval.
theorem segment_bound (a : Arithmetic) (b : Backend) (l : Layout) (gs : List Source)
    {f : Format} (laws : Laws op f) (rate : Rate f) (src : FiniteRow l p)
    (domain : ready op f l (MetalNumeric.lift ∘ state l p) (batch a b gs)) :
    let out := latest a op b l gs p
    let expr := (batch a b gs).foldl next (MetalNumeric.lift ∘ state l p)
    FiniteRow l out ∧ Close (2^l.n) (state l out) expr ∧
      exactPlane expr = gs.foldl (fun x g => exactGate (gateView a b g) x) (state l p) := by
  have start : Close (2^l.n) (state l p) (MetalNumeric.lift ∘ state l p) := by
    intro j _ im
    cases im <;> simp [component,selectPlane,lift,lit,Scalar.ref,cost]
  obtain ⟨fin,near⟩ := advance laws rate _ _ _ src start domain
  refine ⟨fin,near,?_⟩
  have spec (v : MetalNumeric.Vector) (xs : List Source) :
      exactPlane ((batch a b xs).foldl next v) =
        xs.foldl (fun x g => exactGate (gateView a b g) x) (exactPlane v) := by
    induction xs generalizing v with
    | nil => rfl
    | cons g xs ih =>
      simp only [batch,List.flatMap_cons,List.foldl_append,List.foldl_cons] at *
      rw [ih,exact_gate]
  exact spec _ gs

def projected (l : Layout) (p : Planes) (m : MeasurementOp) (basis : Nat)
    (scale : Word → Word) : Planes :=
  let project := fun plane => collapsePlane scale plane m.d.1 (Measurement.pack basis m.d.1)
    (position l).base (position l).stateLen
  (project p.1,project p.2)

-- After the actual pick, both lanes of the next interval start at the
-- collapsed state. No choice of a new input plane or shot is available.
theorem resume (m : MeasurementOp) (gs : List Source)
    (path : Path (launch a op issue) r b s i p
      (.inr m :: (gs.map Sum.inl ++ rest)) q hits) :
    let l := layout r b s
    ∃ basis scale later, hits = (basis,m.d)::later ∧
      choose true r l (cut r b s i) m p m.d.1 = .ok (basis,scale) ∧
      Path (launch a op issue) r b s (i+1)
        (latest a op b l gs (projected l p m basis scale)) rest q later := by
  cases path with
  | measure m basis scale pick tail => exact ⟨basis,scale,_,rfl,pick,segment gs tail⟩

-- Only surviving input words require a finite local scaling result.
theorem projected_finite (l : Layout) (p : Planes) (m : MeasurementOp) (basis : Nat)
    (scale : Word → Word) (allowed : Word → Prop)
    (localScale : ∀ w, allowed w → finite (scale w))
    (safe : ∀ j, j < 2^l.n → ∀ im,
      MidMeasurement.sourceDead
        (MidMeasurement.foldPack (MidMeasurement.sourceCollapseBit j) m.d.1 0 0)
        (Measurement.pack basis m.d.1) = false →
      allowed (selectPlane im (words l p j))) :
    FiniteRow l (projected l p m basis scale) := by
  intro j hj im
  have zero : finite 0 := rfl
  have lane (plane : Plane) (ok : ∀ (_ : MidMeasurement.sourceDead
      (MidMeasurement.foldPack (MidMeasurement.sourceCollapseBit j) m.d.1 0 0)
      (Measurement.pack basis m.d.1) = false), allowed (plane (index l j))) :
      finite (collapsePlane scale plane m.d.1 (Measurement.pack basis m.d.1)
        (position l).base (position l).stateLen (index l j)) := by
    simp only [collapsePlane,index,position,Nat.le_add_right,Nat.add_lt_add_iff_left,hj,
      and_self,ite_true,Nat.add_sub_cancel_left]
    split
    · exact zero
    · apply localScale; apply ok; simp_all
  cases im
  · exact lane p.1 (safe j hj false)
  · exact lane p.2 (safe j hj true)

#print axioms prefix_path
#print axioms segment
#print axioms segment_bound
#print axioms resume
#print axioms projected_finite
end ShotGate
