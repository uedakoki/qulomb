namespace GpuContinuation
open BasisPermutation GpuReturnReentry

-- sourceGate is the dispatch projection, including the zero-offset argument order.
theorem role_law (d : Backend) (g : Gate) : sourceGate d g = g := by
  cases d <;> cases g <;> rfl

def valid (n : Nat) : Gate → Prop
  | .cnot c t | .swap c t => c < n ∧ t < n ∧ c ≠ t
  | .toffoli a b t => a < n ∧ b < n ∧ t < n ∧ a ≠ b ∧ t ∉ [a,b]

def dest : Gate → Nat → Nat
  | .cnot c t => controlled [c] t
  | .swap a b => swap a b
  | .toffoli a b t => controlled [a,b] t

def owns : Gate → Nat → Bool
  | .cnot c t => owner [c] t
  | .swap a b => swapOwner a b
  | .toffoli a b t => owner [a,b] t

private theorem pair_law {g : Gate} {n i : Nat} (ok : valid n g) (hi : i < 2^n) :
    dest g i < 2^n ∧ dest g (dest g i) = i ∧
    (∀ x, dest g x ≠ x → owns g x = true ∨ owns g (dest g x) = true) := by
  cases g with
  | cnot c t =>
    obtain ⟨_, ht, ne⟩ := ok
    have h : t ∉ [c] := by simp [Ne.symm ne]
    exact ⟨controlled_in_range ht hi, controlled_involutive h i, fun _ => controlled_cover h⟩
  | swap a b =>
    obtain ⟨ha,hb,ne⟩ := ok
    exact ⟨swap_in_range ha hb hi, swap_involutive ne i, fun _ => swap_cover ne⟩
  | toffoli a b t =>
    obtain ⟨_,_,ht,_,h⟩ := ok
    exact ⟨controlled_in_range ht hi, controlled_involutive h i, fun _ => controlled_cover h⟩

-- One scheduled owner per moving pair, independently on each retained plane.
def move [Inhabited A] (v : List A) (g : Gate) : List A :=
  (List.range v.length).map (scheduledValue (dest g) (owns g) (v.getD · default))

theorem forward [Inhabited A] {n i : Nat} (gs : List Gate) (v : List A)
    (ok : ∀ g ∈ gs, valid n g) (len : v.length = 2^n) (hi : i < 2^n) :
    let j := gs.foldl (fun x g => dest g x) i
    j < 2^n ∧ (gs.foldl move v).length = 2^n ∧ (gs.foldl move v)[j]? = v[i]? := by
  induction gs generalizing i v with
  | nil => exact ⟨hi,len,rfl⟩
  | cons g gs ih =>
    obtain ⟨bound, inv, cover⟩ := pair_law (ok g (by simp)) hi
    have size : (move v g).length = 2^n := by simp [move,len]
    obtain ⟨hj,hl,eq⟩ := ih (move v g) (fun a h => ok a (by simp [h])) size bound
    refine ⟨hj,hl,eq.trans ?_⟩
    rw [List.getElem?_eq_getElem (size ▸ bound), List.getElem?_eq_getElem (len ▸ hi)]
    simp [move, schedule_observable _ _ _ cover, inv, List.getD, List.getElem?_eq_getElem
      (show i < v.length by omega)]

-- Only admitted direct concrete payloads reach the barrier planner.
def convert (E : Type) (gs : List Gate) :=
  ConcreteCircuit.sourceLoop (E := E) (fun p => .ok (some p.2)) gs

theorem conversion (E : Type) (gs : List Gate) : convert E gs = .ok gs := by
  unfold convert
  rw [ConcreteCircuit.ordered _ gs (fun p => some p.2) (by intros; rfl)]
  simp [List.filterMap_map, Function.comp_def]

-- H is a retained allocation identity. The second field tracks its logical contents.
abbrev Port (A C H Bytes E P : Type) := ReplayPort A C (H × List A) Bytes E P
abbrev Launch (C H E : Type) := C → H → H → Nat × Gate → Except E Unit

def run [Inhabited A] (r : Port A C H Bytes E P) (d : Backend) (launch : Launch C H E)
    (gs : List Gate) (v : Amplitudes A) : Except E (List A × List A) := do
  let ctx ← r.context
  let (a, re) ← r.upload ctx (v.map Prod.fst)
  let (b, im) ← r.upload ctx (v.map Prod.snd)
  let plan := gs.map (sourceGate d)
  let _ ← (plan.zipIdx.map Prod.swap).mapM (launch ctx a b)
  let left := (a, plan.foldl move re)
  let right := (b, plan.foldl move im)
  r.fence ctx (left,right)
  let x ← r.read ctx (if sourceImagFirst d then right else left)
  let y ← r.read ctx (if sourceImagFirst d then left else right)
  let u ← r.decode v.length x
  let w ← r.decode v.length y
  r.backendCheck (u,w)
  return (u,w)

-- The single rescale attempt supplies the actual cast values and outward sum.
-- A failed mass check, allocation or nonfinite step stays a typed failure.
structure Check (A P : Type) where
  accepted : Amplitudes A → Bool
  rescale : Amplitudes A → Except P (Amplitudes A × Rat)
  cudaOK : List A → Bool
  reuseError : P

open Reusable in
private def extra (c : Check A P) (y : Amplitudes A) : Backend → Bool
  | .metal => true
  | .cuda => c.cudaOK (sourcePlanes y)

open Reusable in
def returnOnly (c : Check A P) (d : Backend) (v : Amplitudes A) : Except P (Amplitudes A) :=
  if c.accepted v then .ok v else
  (c.rescale v).bind fun (y, cost) =>
    if cost ≤ sourceLimit32 && c.accepted y && extra c y d
    then .ok y else .error c.reuseError

open Reusable in
theorem returned (c : Check A P) (d : Backend) (v y : Amplitudes A)
    (value : A → Rat) (decode : Nat → Rat) (round : Rat → Nat)
    (order : orderedFinite decode)
    (nearest : ∀ q, round q < sourceInfinity64 → nearestCode decode q (round q))
    (success : returnOnly c d v = .ok y) :
    let changes := (v.zip y).flatMap fun (x,z) => [(value x.1,value z.1),(value x.2,value z.2)]
    (∀ cost, c.rescale v = .ok (y,cost) → y.length = v.length ∧
      changes.foldlM (roundedStep decode round) 0 = some cost) →
    c.accepted y = true ∧ (c.accepted v = true ∧ y = v ∨
      c.accepted v = false ∧ y.length = v.length ∧
      (changes.map exactChange).sum ≤ (Rat.divInt 1 100000)^2 ∧
      (d = .cuda → c.cudaOK (y.map Prod.fst ++ y.map Prod.snd) = true)) := by
  intro changes arithmetic
  unfold returnOnly at success
  split at success
  · rename_i h
    cases success
    exact ⟨h, .inl ⟨h,rfl⟩⟩
  · rename_i h
    cases e : c.rescale v with
    | error err => simp [e, Except.bind] at success
    | ok pair =>
      obtain ⟨z,cost⟩ := pair
      simp only [e, Except.bind] at success
      split at success
      · rename_i guard
        cases success
        simp only [Bool.and_eq_true, decide_eq_true_eq] at guard
        obtain ⟨len,calcOk⟩ := arithmetic cost e
        refine ⟨guard.1.2, .inr ⟨by simpa using h, len, ?_, ?_⟩⟩
        · have limit := source_threshold_f32
          rw [Rat.pow_succ, Rat.pow_one] at limit ⊢
          exact source_budget_sound decode round order nearest changes cost sourceLimit32 _
            calcOk guard.1.1 limit
        · intro cuda
          subst d
          simpa only [extra, source_cuda_order] using guard.2
      · contradiction

def continueQsv [Inhabited A] (r : Port A C H Bytes E P) (d : Backend)
    (launch : Launch C H E) (up : A → B) (down : B → A)
    (c : Check A P) (previous : Amplitudes B) (gs : List Gate) : Except P (Amplitudes B) :=
  let v := previous.map (castPair down)
  (convert P gs).bind fun gates =>
    (RawPublication.sourcePublish ((r.inputCheck v).map fun _ => v)
      (run r d launch gates) r.reserve 8 r.tag).bind fun host =>
    (returnOnly c d host).map fun y => y.map (castPair up)

variable [Inhabited A] (r : Port A C H Bytes E P) (d : Backend) (launch : Launch C H E)
    (up : A → B) (down : B → A) (c : Check A P) (old : Amplitudes A) (gs : List Gate)

-- Start with the actual output of the previous return check, including a repair.
-- The attached circuit borrows this value. Only the run's cast copy is uploaded.
theorem handoff (raw : Amplitudes A) (prior : returnOnly c d raw = .ok old)
    (owner fresh : Nat) (newer : owner < fresh) :
    let previous := old.map (castPair up)
    let result := (returnOnly c d raw).bind fun v =>
      continueQsv r d launch up down c (v.map (castPair up)) gs
    result = continueQsv r d launch up down c previous gs ∧
    let publications := RawPublication.publishedAfter [(owner,previous)] fresh [result]
    publications[0]? = some (owner,previous) ∧
    (∀ y, result = .ok y → publications = [(owner,previous),(fresh,y)] ∧ owner ≠ fresh) ∧
    (∀ e, result = .error e → publications = [(owner,previous)]) := by
  intro previous result
  refine ⟨by simp [result, prior, Except.bind, previous], ?_⟩
  intro publications
  refine ⟨RawPublication.view_retains_result _ _ _ 0 (by simp), ?_, ?_⟩
  · intro y success
    exact ⟨by unfold publications; rw [success]; rfl, Nat.ne_of_lt newer⟩
  · intro e failure
    unfold publications
    rw [failure]
    rfl

omit [Inhabited A] in
private theorem entered (same : ∀ x, down (up x) = x) :
    (old.map (castPair up)).map (castPair down) = old := by
  simpa only [List.map_map, Function.comp_def, castPair] using
    Reusable.empty_roundtrip_bits old up down same

private theorem planned : gs.map (sourceGate d) = gs := by
  simp [show sourceGate d = id from funext (role_law d)]

-- A primitive read contract applies only to contents on its own fenced handle.
theorem continued {n : Nat} (width : n ≤ 31) (size : old.length = 2^n)
    (nonempty : gs ≠ []) (ok : ∀ g ∈ gs, valid n g)
    (same : ∀ x, down (up x) = x) (ctx : C) (a b : H)
    (accepted : r.inputCheck old = .ok ()) (opened : r.context = .ok ctx)
    (sentRe : r.upload ctx (old.map Prod.fst) = .ok (a,old.map Prod.fst))
    (sentIm : r.upload ctx (old.map Prod.snd) = .ok (b,old.map Prod.snd))
    (launched : ∃ done, (gs.zipIdx.map Prod.swap).mapM (launch ctx a b) = .ok done)
    (buffer : r.reserve (old.length * 8) = .ok ()) :
    let re := gs.foldl move (old.map Prod.fst)
    let im := gs.foldl move (old.map Prod.snd)
    let host := HostStateNumbers.sourceAmp re im
    let result := continueQsv r d launch up down c (old.map (castPair up)) gs
    r.fence ctx ((a,re),(b,im)) = .ok () →
    ∀ x y, r.read ctx (a,re) = .ok x → r.read ctx (b,im) = .ok y →
    r.decode old.length x = .ok re → r.decode old.length y = .ok im →
    r.backendCheck (re,im) = .ok () →
    result = (returnOnly c d host).map (fun y => y.map (castPair up)) ∧
    gs.length > 0 ∧ host.length = 2^n ∧ ∀ i < 2^n,
      let j := gs.foldl (fun x g => dest g x) i
      j < 2^32 ∧ host[j]? = old[i]? ∧ (host.map (castPair up))[j]? = (old.map (castPair up))[i]? := by
  intro re im host result fence x y rx ry dx dy checked
  have real {i : Nat} := forward (i := i) gs (old.map Prod.fst) ok (by simp [size])
  have imag {i : Nat} := forward (i := i) gs (old.map Prod.snd) ok (by simp [size])
  have hr : re.length = 2^n := (real (Nat.two_pow_pos n)).2.1
  have hi : im.length = 2^n := (imag (Nat.two_pow_pos n)).2.1
  obtain ⟨done,issued⟩ := launched
  have roles : sourceImagFirst d = false := by cases d <;> rfl
  have observed : run r d launch gs old = .ok (re,im) := by
    unfold re im at *
    simp only [run, bind, Except.bind, opened, sentRe, sentIm, planned, issued, fence,
      roles, Bool.false_eq_true, ↓reduceIte, rx, ry, dx, dy, checked]
    rfl
  have reserved : r.reserve (re.length * 8) = .ok () := by rwa [hr, ← size]
  refine ⟨?_, List.length_pos_iff.mpr nonempty,
    HostStateNumbers.amplitude_shape _ _ n hr hi, ?_⟩
  · simp [result, continueQsv, conversion, entered up down old same, accepted, observed,
      RawPublication.sourcePublish, reserved, Except.bind, Except.map, host]
  intro i bound j
  obtain ⟨hj,_,xj⟩ := real bound
  obtain ⟨_,_,yj⟩ := imag bound
  refine ⟨Nat.lt_trans hj (Nat.pow_lt_pow_right (by decide) (by omega)), ?_⟩
  change re[j]? = _ at xj
  change im[j]? = _ at yj
  simp [host, HostStateNumbers.sourceAmp, List.getElem?_zipWith, xj, yj,
    List.getElem?_eq_getElem (show i < old.length by omega), castPair]

-- An observed backend error does not require failure of any later operation.
theorem stopped (same : ∀ x, down (up x) = x) (e : E) (owner fresh : Nat)
    (failure : r.inputCheck old = .error e ∨
      (r.inputCheck old = .ok () ∧ (run r d launch gs old = .error e ∨
        ∃ re im, run r d launch gs old = .ok (re,im) ∧ r.reserve (re.length * 8) = .error e))) :
    let prior := old.map (castPair up)
    let result := continueQsv r d launch up down c prior gs
    result = .error (r.tag e) ∧
      RawPublication.publishedAfter [(owner,prior)] fresh [result] = [(owner,prior)] := by
  intro prior result
  have err : result = .error (r.tag e) := by
    rcases failure with h | ⟨h,bad | ⟨re,im,ran,bad⟩⟩ <;>
      simp [result, prior, continueQsv, conversion, entered up down old same,
        RawPublication.sourcePublish, *, Except.bind, Except.map]
  exact ⟨err, by rw [err]; rfl⟩

theorem launch_refusal (ctx : C) (a b : H) (before after : List Gate) (bad : Gate) (e : E)
    (opened : r.context = .ok ctx)
    (sentRe : r.upload ctx (old.map Prod.fst) = .ok (a,old.map Prod.fst))
    (sentIm : r.upload ctx (old.map Prod.snd) = .ok (b,old.map Prod.snd))
    (earlier : ∃ done, (before.zipIdx.map Prod.swap).mapM (launch ctx a b) = .ok done)
    (failed : launch ctx a b (before.length,bad) = .error e) :
    run r d launch (before ++ bad :: after) old = .error e := by
  obtain ⟨done,issued⟩ := earlier
  simp only [run, bind, Except.bind, opened, sentRe, sentIm, planned, List.zipIdx_append,
    List.map_append, List.mapM_append, issued, List.zipIdx_cons, List.map_cons, List.mapM_cons,
    role_law, Prod.swap, Nat.zero_add, failed]

-- A successful launch prefix imposes no assumptions on later failing reads.
theorem read_refusal (ctx : C) (a b : H) (e : E)
    (opened : r.context = .ok ctx)
    (sentRe : r.upload ctx (old.map Prod.fst) = .ok (a,old.map Prod.fst))
    (sentIm : r.upload ctx (old.map Prod.snd) = .ok (b,old.map Prod.snd))
    (issued : ∃ done, (gs.zipIdx.map Prod.swap).mapM (launch ctx a b) = .ok done) :
    let left := (a,gs.foldl move (old.map Prod.fst))
    let right := (b,gs.foldl move (old.map Prod.snd))
    r.fence ctx (left,right) = .error e ∨
      (r.fence ctx (left,right) = .ok () ∧ (r.read ctx left = .error e ∨
        ∃ x, r.read ctx left = .ok x ∧ r.read ctx right = .error e)) →
    run r d launch gs old = .error e := by
  intro left right refused
  obtain ⟨done,ok⟩ := issued
  have roles : sourceImagFirst d = false := by cases d <;> rfl
  unfold left right at refused
  rcases refused with h | ⟨h,h₁ | ⟨x,h₁,h₂⟩⟩ <;>
    simp only [run, bind, Except.bind, planned,
      Bool.false_eq_true, ↓reduceIte, *]

-- Tokens are integer multiples of 1/2. The witness uses the same dispatch and reader.
private def fixture : Port Int Unit Bool (List Int) Nat Nat where
  inputCheck := fun _ => .ok ()
  context := .ok ()
  upload := fun _ xs => .ok (xs.head? == some 1, xs)
  fence := fun _ _ => .ok ()
  read := fun _ h => .ok h.2
  decode := fun _ bytes => .ok bytes
  backendCheck := fun _ => .ok ()
  reserve := fun _ => .ok ()
  tag := id
  ready := fun _ => .ok ()

private def first := emptyReplay fixture .cuda id id sample

example : first = .ok sample :=
  admitted_empty_replay fixture .cuda id id sample (fun _ => rfl) ()
    (true,sample.map Prod.fst) (false,sample.map Prod.snd)
    (sample.map Prod.fst) (sample.map Prod.snd) rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl

private def replayWith (issue : Launch Unit Bool Nat) := first.bind fun v =>
  continueQsv fixture .cuda issue id id
    ⟨fun xs => (xs.map (fun z => z.1*z.1 + z.2*z.2)).sum == 4,
     fun _ => .error 1, fun _ => true, 1⟩ v attached

private def witness := replayWith (fun _ _ _ _ => .ok ())
private def rejected := replayWith (fun _ _ _ p => if p.1 = 1 then .error 7 else .ok ())

#eval ("witness", witness.toOption)
#eval ("refused", rejected)
example : rejected = .error 7 := by rfl
example : RawPublication.publishedAfter [(0,sample)] 1 [rejected] = [(0,sample)] := by rfl
example : witness.toOption.map (fun xs => xs.map fun z => z.1*z.1 + z.2*z.2) =
    some [1,1,1,1] := by decide
example : witness.toOption = some [(1,0),(-1,0),(0,-1),(0,1)] := by decide

open Lean Elab Command in
run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for target in #[``handoff, ``continued, ``returned, ``stopped, ``launch_refusal,
      ``read_refusal] do
    let unexpected := (← Lean.collectAxioms target).filter fun a => !allowed.contains a
    unless unexpected.isEmpty do throwError "unexpected continuation axiom at {target}"

end GpuContinuation
