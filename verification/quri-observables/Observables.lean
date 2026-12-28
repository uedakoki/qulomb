namespace Observables
open RetainedCpuPauli Marginal

def moment (bins : List Rat) (f : Nat → Rat) : Rat :=
  (bins.zipIdx.map fun p => p.1 * f p.2).sum

-- Weight the partition before summing it. This works for arbitrary functions
-- of the packed index, including signs that distinguish equal-total marginals.
theorem moment_bins (qs : List Nat) (weights : Weights) (f : Nat → Rat) :
    let dst := fun i => Measurement.pack i qs
    moment ((List.range (2^qs.length)).map (reference dst weights)) f =
      (weights.map fun w => w.2 * f (dst w.1)).sum := by
  intro dst
  let scaleRow := fun w : Nat × Rat => (w.1, w.2 * f (dst w.1))
  have bin (i : Nat) (ws : Weights) :
      reference dst ws i * f i = reference dst (ws.map scaleRow) i := by
    induction ws with
    | nil => simp [reference, Rat.zero_mul]
    | cons w ws ih =>
      by_cases h : dst w.1 = i
      · simp [reference, scaleRow, h, Rat.add_mul] at ih ⊢
        rw [ih]
      · simpa [reference, scaleRow, h] using ih
  have rows (n : Nat) :
      ((List.range n).map (reference dst weights)).zipIdx =
        (List.range n).map (fun i => (reference dst weights i, i)) := by
    apply List.ext_getElem
    · simp
    · intro i h _
      simp
  rw [moment, rows, List.map_map]
  simp only [Function.comp_def, bin]
  have bound : ∀ w ∈ weights.map scaleRow, dst w.1 < 2 ^ qs.length :=
    fun w _ => pack_lt w.1 qs
  simpa only [List.map_map, Function.comp_def, scaleRow] using
    partition_total dst (weights.map scaleRow) _ bound

def parity (n i : Nat) : Rat :=
  retainedZSign (((List.range n).map i.testBit).foldl (· ^^ ·) false)

def masses (p : Planes) (width : Nat) : Weights :=
  (List.range (2^width)).map fun i => (i, ScalarAngle.normSquared (p.amplitude i))

-- Only the very same CPU planes supply both observables. No normalization.
theorem marginal_z (planes : Planes) (width : Nat)
    (re : planes.re.length = 2^width) (im : planes.im.length = 2^width) (qs : List Nat) :
    let p := planes
    let owner : PreparedMarginal := ⟨width, .cpu, masses p width⟩
    moment (fromOwner owner qs) (parity qs.length) =
      PauliReduction.term p.amplitude (List.range (2^width))
        (qs.map (PauliReduction.Factor.z, ·)) := by
  intro p owner
  rw [prepared_marginal_bins owner qs, moment_bins]
  have score := exact_score p _ re im (.z qs)
  simp only [Reduction.word] at score
  rw [← score]
  rw [exactJobs, retains_complete_basis _ _ re im]
  simp only [owner, masses, List.map_map, Function.comp_def]
  congr 1
  apply List.map_congr_left
  intro i _
  have bits : (List.range qs.length).map (Measurement.pack i qs).testBit = qs.map i.testBit := by
    apply List.ext_getElem
    · simp
    · intro k hk _
      simp only [List.length_map, List.length_range] at hk
      simp [outcome_bit i qs k hk]
  simp only [parity, bits, List.foldl_map, observedContribution, observedZ,
    ScalarAngle.normSquared, PauliReduction.sourceCpu, ScalarAngle.phaseMul]
  unfold parityStep
  grind

-- A returned nonempty marginal carries both the signed Z expectation and
-- the raw mass. Squaring that same mass gives the self-overlap model.
theorem prepared_observables (planes : Planes) (width : Nat)
    (re : planes.re.length = 2^width) (im : planes.im.length = 2^width) (limit : Nat)
    (old : PreparedAccounting.Counters) (head : Int) (tail : List Int) (qs : List Nat)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit)
    (valid : orderedSubset width [] (head :: tail) = .ok qs)
    (size : planes.precision.bytes * 2 ^ qs.length ≤ limit)
    (estimate : old.estimate + planes.precision.bytes * 2 ^ qs.length ≤ limit)
    (actual : old.actual + planes.precision.bytes * 2 ^ qs.length ≤ limit)
    (completed : produce ⟨width,.cpu,masses planes width⟩ qs = .ok ()) :
    let p := planes
    let owner : PreparedMarginal := ⟨width,.cpu,masses p width⟩
    let basis := List.range (2^width)
    ∃ bins, preparedMarginal limit old (some owner) head tail produce planes.precision =
        (⟨old.estimate + planes.precision.bytes * 2 ^ qs.length, old.actual + planes.precision.bytes * 2 ^ qs.length⟩, .ok bins) ∧
      moment bins (parity qs.length) =
        PauliReduction.term p.amplitude basis (qs.map (PauliReduction.Factor.z, ·)) ∧
      bins.sum = PauliReduction.term p.amplitude basis [] ∧
      Overlap.pyValue ((basis.map p.amplitude).map fun x => (x,x)) = bins.sum * bins.sum := by
  intro p owner basis
  have returned := prepared_success_same_owner planes.precision limit old owner head tail qs produce
    valid size estimate actual completed
  rw [← prepared_marginal_bins owner qs] at returned
  have mass : (fromOwner owner qs).sum =
      ((basis.map p.amplitude).map ScalarAngle.normSquared).sum := by
    rw [prepared_marginal_bins owner qs, partition_total _ _ _ (fun w _ => pack_lt w.1 qs)]
    simp only [owner, masses, basis, List.map_map, Function.comp_def]
  refine ⟨_, returned, marginal_z planes width re im qs, ?_, ?_⟩
  · rw [mass, PauliReduction.raw_identity, List.map_map]
    rfl
  · rw [Overlap.self, mass]

-- The two weighted public models share a complex linear reduction after
-- computing their own real scores. No vdot or Pauli call is substituted.
theorem weighted_overlap (rows : List (Overlap.Pair × WeightedReduction.C)) :
    WeightedReduction.run WeightedReduction.sourceOperation
      (rows.map fun r => (Overlap.reference r.1,0)) (rows.map Prod.snd) =
      some (Overlap.pySum rows (0,0)) := by
  rw [WeightedReduction.source_matches _ _ (by simp), Overlap.weighted]
  have zip : (rows.map Prod.snd).zip (rows.map fun r => (Overlap.reference r.1,(0 : Rat))) =
      rows.map (fun r => (r.2,Overlap.reference r.1,(0 : Rat))) := by
    induction rows <;> simp_all
  simp [WeightedReduction.reference, zip, Function.comp_def, Rat.zero_add,
    Rat.mul_zero, Rat.sub_eq_add_neg, Rat.add_zero]

open ConcurrentSampler

-- Recover the success or the first failing prefix from execution, without
-- requiring the caller to supply a successful batch or the failure index.
def Outcome (base : Base S A E D) (s : S) (batch : List (Pull A E)) (out : Result S A E D) : Prop :=
  (∃ jobs vs, batch = jobs.map Pull.item ∧ Seen base s jobs out.cursor vs ∧
    out.output = .ok vs ∧ out.events = pulls jobs ++ [.pull]) ∨
  ∃ before bad after reached prior e, batch = before.map Pull.item ++ bad :: after ∧
    Seen base s before reached prior ∧ out.output = .error e ∧
    match bad with
    | .item j => base reached j = (out.cursor, .error e) ∧
        out.events = pulls before ++ [.pull, .sample j]
    | .iterErr err | .unpackErr err =>
        err = e ∧ out.cursor = reached ∧ out.events = pulls before ++ [.pull]

theorem outcome (base : Base S A E D) (s : S) (batch : List (Pull A E)) :
    Outcome base s batch (run base s batch) := by
  induction batch generalizing s with
  | nil => exact .inl ⟨[], [], rfl, .nil _, rfl, rfl⟩
  | cons pull rest ih =>
    cases pull with
    | iterErr e => exact .inr ⟨[], .iterErr e, rest, s, [], e, rfl, .nil _, rfl, rfl, rfl, rfl⟩
    | unpackErr e => exact .inr ⟨[], .unpackErr e, rest, s, [], e, rfl, .nil _, rfl, rfl, rfl, rfl⟩
    | item j =>
      rw [run]
      cases step : base s j with
      | mk next reply =>
        cases reply with
        | error e => exact .inr ⟨[], .item j, rest, s, [], e, rfl, .nil _, rfl, step, rfl⟩
        | ok v =>
          rcases ih next with ⟨js,vs,ord,seen,ok,ev⟩ | ⟨bs,b,tail,r,vs,e,ord,seen,err,bad⟩
          · exact .inl ⟨j :: js, v :: vs, by simp [ord], .cons _ _ _ _ _ _ _ step seen,
              by simp [ok, Except.map], by simp [ev, pulls]⟩
          · refine .inr ⟨j :: bs,b,tail,r,v :: vs,e,by simp [ord],
              .cons _ _ _ _ _ _ _ step seen,by simp [err, Except.map],?_⟩
            cases b <;> simp_all only [pulls, List.flatMap_cons, List.cons_append,
              List.nil_append, and_self]

-- Each successful output is tied to its actual callback at the same index,
-- including when the same request occurs more than once.
theorem result_at {base : Base S A E D} {s t : S} {jobs : List A} {vs : List D}
    (seen : Seen base s jobs t vs) (i : Nat) (a : A) (atJob : jobs[i]? = some a) :
    ∃ reached next v, Seen base s (jobs.take i) reached (vs.take i) ∧
      base reached a = (next, .ok v) ∧ vs[i]? = some v := by
  induction seen generalizing i with
  | nil => simp at atJob
  | cons s next finish j v js vs step _ ih =>
    cases i with
    | zero =>
      simp at atJob
      subst j
      exact ⟨s,next,v,.nil _,step,rfl⟩
    | succ i =>
      obtain ⟨r,n,x,prior,call,hx⟩ := ih i (by simpa using atJob)
      exact ⟨r,n,x,by simpa using Seen.cons s next r j v _ _ step prior,call,by simpa using hx⟩

theorem public_order (factory : Bool) (circuit state : Base S A E D) (s : S) (batch : List (Pull A E)) :
    Outcome (if factory then state else circuit) s batch
      (observe factory circuit state s batch) := by
  cases factory <;> exact outcome _ _ _

end Observables
