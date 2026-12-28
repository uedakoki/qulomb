namespace ObservableRoutes
open RetainedCpuPauli (Planes Batch)
open PreparedGpuPauli (Backend)
open PauliReduction PreparedCallTrace PreparedOwnership
inductive Route where
  | cpu (p : RetainedCpuPauli.Precision)
  | metal | cuda

-- Normalized converted words omit I factors, but retain identity rows.
def chooseBatch (words : List Word) : Batch :=
  if words.all (fun w => w.all (fun f => f.1 == .z)) then
    match words.map (List.map Prod.snd) with
    | [q] => .singleZ q
    | qs => .multiZ qs
  else .general words

theorem words_preserved (words : List Word) :
    (chooseBatch words).requestedWords = words := by
  unfold chooseBatch
  split
  next allZ =>
    have restore : (words.map (List.map Prod.snd)).map (List.map (Factor.z, ·)) = words := by
      rw [List.map_map]
      refine List.map_congr_left (g := id) ?_ |>.trans (List.map_id _)
      intro w mem
      change (w.map Prod.snd).map (Factor.z, ·) = w
      rw [List.map_map]
      refine List.map_congr_left (g := id) ?_ |>.trans (List.map_id _)
      intro f hf
      have hz := List.all_eq_true.mp (List.all_eq_true.mp allZ w mem) f hf
      exact Prod.ext (eq_of_beq hz).symm rfl
    split
    · rename_i eq; rw [eq] at restore; exact restore
    · exact restore
  · rfl

structure Operator where
  route : Batch
  weights : List C
  shape : route.requestedWords.length = weights.length

def converted (rows : List (Word × C)) : Operator :=
  ⟨chooseBatch (rows.map Prod.fst), rows.map Prod.snd, by simp [words_preserved]⟩

-- The Z launch packs one parity mask. Compare it with the general kernel
-- action before summing, including the identity and the high lane.
open PreparedGpuZ PreparedGpuAction in
theorem z_word (back : Backend) (n : Nat) (p : Planes) (qs : List Nat)
    (legal : PreparedGpuAction.admitted (qs.map (Factor.z, ·))) :
    PreparedGpuZ.score id (fun _ _ => 0) back n p qs =
      term p.amplitude (List.range (2^n)) (qs.map (Factor.z, ·)) := by
    have fold (xs : List Nat) (m : Nat) :
        (xs.map (Factor.z, ·)).foldl (step back) (0,m,0) =
          (0,xs.foldl (fun a q => a ||| (1 <<< mappedBit back q)) m,0) := by
      induction xs generalizing m with
      | nil => rfl
      | cons x xs ih =>
        cases back <;> exact ih (m ||| (1 <<< x))
    rw [PreparedGpuZ.exact_score, referenceScore, term]
    congr 1
    apply List.map_congr_left
    intro i _
    rw [← same_action back _ i legal]
    have same : action back (qs.map (Factor.z, ·)) i = (i,(sign (odd back qs i),0)) := by
      unfold action lower
      rw [fold]
      cases back <;> simp only [gpuPauliTarget, show wire 0 = 0 by rfl, Nat.xor_zero] <;> rfl
    simp only [same, referenceLeaf, requested_parity, contribution, ScalarAngle.phaseMul,
      ScalarAngle.normSquared]
    grind

def gpu (back : Backend) (n : Nat) (p : Planes) (b : Batch) : Native E :=
  let zs := fun qs : List (List Nat) =>
    PreparedGpuZ.native (E := E) back n p id (fun _ _ _ => 0) (.ok ()) (.ok ()) (qs.map Except.ok)
  match b with
  | .singleZ q => zs [q]
  | .multiZ qs => zs qs
  | .general ws => PreparedGpuAction.native back n (ws.map Except.ok) p

def completed (r : Route) (n : Nat) (b : Batch) (p : Planes) : Native E :=
  match r with
  | .cpu _ => RetainedCpuPauli.nativeReply (.ok ()) (.ok ()) b p
  | .metal => gpu .metal n p b
  | .cuda => gpu .cuda n p b

private theorem gpu_scores (back : Backend) (n : Nat) (p : Planes) (b : Batch)
    (legal : ∀ w ∈ b.requestedWords, PreparedGpuAction.admitted w) :
    gpu (E := E) back n p b =
      .committed (.ok (b.requestedWords.map (term p.amplitude (List.range (2^n))))) := by
  cases b with
  | general ws => exact PreparedGpuAction.scores_in_order back n p ws legal
  | singleZ qs =>
    apply (PreparedGpuZ.produced_in_order (E := E) back n p id (fun _ _ _ => 0) [qs]).trans
    simp only [Batch.requestedWords, List.map_cons, List.map_nil,
      z_word back n p qs (legal _ (by simp [Batch.requestedWords]))]
  | multiZ xs =>
    apply (PreparedGpuZ.produced_in_order (E := E) back n p id (fun _ _ _ => 0) xs).trans
    rw [Batch.requestedWords, List.map_map]
    congr 2
    exact List.map_congr_left fun qs mem => z_word back n p qs
      (legal _ (List.mem_map.mpr ⟨qs,mem,rfl⟩))

def storage : Route → RetainedCpuPauli.Precision
  | .cpu p => p
  | .metal | .cuda => .f32

-- Reduce only the selected storage. Failed acquisition never needs a plane
-- invariant. A successful native handoff still permits a failing wrapper.
theorem selected_call (r : Route) (n limit key : Nat) (rows : List (Word × C))
    (slot : Slot) (release : Except E Unit) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (bad : E) (cleanup wrap : Except E Unit)
    (legal : ∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w)
    (chosen : Except E Nat)
    (selection : (match slot.handle with
      | none => prepare
      | some prior => if sourceHit slot.key true key then .ok prior
        else release.bind fun _ => prepare) = chosen)
    (shape : ∀ h, chosen = .ok h → (stored h).precision = storage r ∧
      (stored h).re.length = 2^n ∧ (stored h).im.length = 2^n) :
    let acquired := acquire slot key release.isOk prepare.toOption
    invoke limit false bad (.ok ()) slot key release prepare account stored
      (completed r n (converted rows).route) (converted rows).weights bad cleanup wrap =
      ⟨acquired.1, acquired.2, chosen.bind fun h => wrap.map fun _ =>
        WeightedReduction.reference ((rows.map Prod.fst).map fun w =>
          (term (stored h).amplitude (List.range (2^n)) w,0)) (rows.map Prod.snd)⟩ ∧
    (∀ h, chosen = .ok h → (stored h).precision = storage r) := by
  intro acq
  rw [show rows.map Prod.fst = (converted rows).route.requestedWords from
    (words_preserved _).symm]
  refine ⟨?_, fun h e => (shape h e).1⟩
  simp only [acq, invoke, Bool.false_eq_true, ↓reduceIte]
  generalize acquire slot key release.isOk prepare.toOption = saved
  cases hh : slot.handle <;> simp only [hh] at selection <;> simp only [selection] <;> clear selection
  all_goals
    cases chosen with
    | error => rfl
    | ok h =>
      obtain ⟨_,re,im⟩ := shape h rfl
      let scores := (converted rows).route.requestedWords.map (term (stored h).amplitude (List.range (2^n)))
      have reply : completed (E := E) r n (converted rows).route (stored h) = .committed (.ok scores) := by
        cases r with
        | cpu =>
          unfold completed RetainedCpuPauli.nativeReply
          simp only [RetainedCpuPauli.scores_for_requested_words _ _ re im]
          rfl
        | metal => exact gpu_scores .metal n _ _ legal
        | cuda => exact gpu_scores .cuda n _ _ legal
      obtain ⟨same,actions,value⟩ := valid_handoff limit saved.1 (account h) scores (converted rows).weights bad
        cleanup wrap (by simp [scores, (converted rows).shape])
      dsimp only
      rw [reply, same, actions, value, List.append_nil]
      simp only [scores, converted, words_preserved, List.map_map, Function.comp_def, Except.bind]


-- Same selected owner on either side of the native commit. The value keeps
-- the first error even if closing that owner or wrapping would also fail.
theorem selected_failure (limit key h : Nat) (op : Operator)
    (slot : Slot) (release : Except E Unit) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → Planes)
    (native : Planes → Native E) (e bad : E) (cleanup wrap : Except E Unit)
    (selection : (match slot.handle with
      | none => prepare
      | some prior => if sourceHit slot.key true key then .ok prior
        else release.bind fun _ => prepare) = .ok h)
    (failed : values (native (stored h)) = .error e ∨
      ∃ scores, values (native (stored h)) = .ok scores ∧
        scores.length ≠ op.weights.length ∧ e = bad) :
    let acquired := acquire slot key release.isOk prepare.toOption
    invoke limit false bad (.ok ()) slot key release prepare account stored native
      op.weights bad cleanup wrap =
      ⟨{}, acquired.2 ++ closeActions acquired.1.handle, .error e⟩ := by
  have failure : weighted (native (stored h)) op.weights bad = .error e := by
    rcases failed with err | ⟨scores, reply, mismatch, rfl⟩
    · simp [weighted, PreparedEgress.publicResult, err]
    · simp [weighted, PreparedEgress.publicResult, reply, WeightedReduction.run, mismatch]
  simp only [invoke, Bool.false_eq_true, ↓reduceIte]
  generalize acquire slot key release.isOk prepare.toOption = saved
  cases hh : slot.handle <;> simp only [hh] at selection <;>
    simp only [selection] <;> simp only [borrow, failure,
      failed_borrow_keeps_primary, Except.bind] <;> rfl
open Marginal

-- Nonempty CPU subset only. Preserve the source zip/enumerate order rather
-- than assuming that an unrelated list of probabilities has the right total.
def cpuRows (p : Planes) : Weights :=
  (p.re.zip p.im).zipIdx.map fun (z,i) => (i,ScalarAngle.normSquared z)

theorem retained_bins (p : Planes) (n limit : Nat) (old : PreparedAccounting.Counters)
    (head : Int) (tail : List Int) (produce : PreparedMarginal → List Nat → Except Refusal Unit)
    (re : p.re.length = 2^n) (im : p.im.length = 2^n) (qs : List Nat)
    (valid : orderedSubset n [] (head :: tail) = .ok qs)
    (size : p.precision.bytes * 2 ^ qs.length ≤ limit) (est : old.estimate + p.precision.bytes * 2 ^ qs.length ≤ limit)
    (act : old.actual + p.precision.bytes * 2 ^ qs.length ≤ limit) :
    let state : PreparedMarginal := ⟨n,.cpu,cpuRows p⟩
    let answer := preparedMarginal limit old (some state) head tail produce p.precision
    match produce state qs with
    | .error e => answer = (old,.error e)
    | .ok _ => ∃ bins, answer = (⟨old.estimate + p.precision.bytes * 2^qs.length,old.actual + p.precision.bytes * 2^qs.length⟩,.ok bins) ∧
        ∀ f, Observables.moment bins f =
          ((List.range (2^n)).map fun i =>
            ScalarAngle.normSquared (p.amplitude i) * f (Measurement.pack i qs)).sum := by
  intro state answer
  have rows : cpuRows p = Observables.masses p n := by
    apply List.ext_getElem
    · simp [cpuRows, Observables.masses, re, im]
    · intro i _ hi
      simp only [Observables.masses, List.length_map, List.length_range] at hi
      simp [cpuRows, Observables.masses, RetainedCpuPauli.Planes.amplitude,
        List.getElem?_eq_getElem (show i < p.re.length by omega),
        List.getElem?_eq_getElem (show i < p.im.length by omega)]
  cases step : produce state qs with
  | ok u =>
    exact ⟨_, prepared_success_same_owner p.precision limit old state head tail qs produce valid size est act
      step, fun f => by
        simpa only [state, rows, Observables.masses, List.map_map, Function.comp_def] using
          Observables.moment_bins qs (Observables.masses p n) f⟩
  | error e =>
    have scan := ordered_subset_from_source n 0 [] (head :: tail)
    simp [answer, preparedMarginal, state, Nat.not_lt.mpr size, Nat.not_lt.mpr est,
      Nat.not_lt.mpr act, show sourceOrderedSubset n 0 (head :: tail) = .ok qs by
        exact (scan (by simp)).trans valid, show produce ⟨n,.cpu,cpuRows p⟩ qs = .error e from step]

end ObservableRoutes

#print axioms Observables.prepared_observables
#print axioms Observables.weighted_overlap
#print axioms Observables.public_order
#print axioms Observables.result_at
#print axioms ObservableRoutes.selected_call
#print axioms ObservableRoutes.selected_failure
#print axioms ObservableRoutes.retained_bins
