import MetalHost
import MetalFormat
import MetalBound

namespace MetalNumeric
open FusedMetal FusedMetal.Wide MetalAction MetalEntry MetalInterval GateRoundoff

-- The same finite-radius rate used by the numerical lane. The driver
-- chooses the rounding primitive. Do not assume its behavior unconditionally.
def f32Mode (nearest : Format) (ftz : Bool) :=
  if ftz then SimulationError.outputFTZ nearest (1 / 2^126) (by positivity) else nearest

theorem f32_allowance (nearest : Format) (ftz : Bool)
    (rate : nearest.quantum ≤ 4 / 2^24 + 1 / 2^(126+24)) :
    (f32Mode nearest ftz).quantum ≤ SimulationError.allowance 24 126 := by
  cases ftz
  · exact rate.trans (le_add_of_nonneg_right (by positivity))
  · exact add_le_add_left rate _

-- Open expressions are one launch. Substitution composes their budgets
-- without substituting a measured value into the reference or its cost.
inductive Scalar where
  | lit (v : ℚ)
  | arg (index : Nat) (imag : Bool)
  | plus (x y : Scalar)
  | minus (x y : Scalar)
  | times (x y : Scalar)
  | neg (x : Scalar)

abbrev lit := Scalar.lit
instance : Add Scalar := ⟨Scalar.plus⟩
instance : Sub Scalar := ⟨Scalar.minus⟩
instance : Mul Scalar := ⟨Scalar.times⟩
instance : Neg Scalar := ⟨Scalar.neg⟩

def Scalar.ref : Scalar → ℚ
  | .lit v => v
  | .arg .. => 0 -- Only closed expressions are projected after substitution.
  | .plus x y => x.ref + y.ref
  | .minus x y => x.ref - y.ref
  | .times x y => x.ref * y.ref
  | .neg x => -x.ref

def cost (ε : ℚ) : Scalar → ℚ
  | .lit _ | .arg .. => 0
  | .plus x y | .minus x y => cost ε x + cost ε y + ε
  | .times x y => cost ε x * |y.ref| + (|x.ref| + cost ε x) * cost ε y + ε
  | .neg x => cost ε x

abbrev Pair := Scalar × Scalar
abbrev Vector := Nat → Pair
def lift (v : C) : Pair := (lit v.1, lit v.2)
def project (v : Pair) : C := (v.1.ref,v.2.ref)
def exactPlane (v : Vector) : State := project ∘ v

def times : Pair → Pair → Pair := NativeDiagonal.multiply (·+·) (·-·) (·*·)
def plus (a b : Pair) : Pair := (a.1+b.1,a.2+b.2)

theorem project_times (a b : Pair) : project (times a b) = mul (project a) (project b) := by
  rfl

theorem project_plus (a b : Pair) : project (plus a b) = add (project a) (project b) := rfl

def pairRows (m : ControlledMatrix.Matrix) (a b : Pair) :=
  ControlledMatrix.stored (fun r c => lift (m r c)) a b

theorem project_rows (m : ControlledMatrix.Matrix) (a b : Pair) :
    let p := pairRows m a b
    (project p.1, project p.2) = ControlledMatrix.stored m (project a) (project b) := by
  rfl

def single (g : Stage) (x : Vector) (i : Nat) :=
  let p := pairRows (fun r c => g.2 (r == 1) (c == 1))
    (x (FusedMetal.set i g.1 false)) (x (FusedMetal.set i g.1 true))
  if i.testBit g.1 then p.2 else p.1

def foldProduct : List Stage → Nat → Nat → Pair → Pair
  | [], _, _, acc => acc
  | (q,m)::gs, j, c, acc =>
    foldProduct gs j (c >>> 1) (times acc (lift (m (j.testBit q) (j.testBit q ^^ c.testBit 0))))

theorem product_ref (gs : List Stage) (j c : Nat) (acc : Pair) :
    project (foldProduct gs j c acc) = productFrom gs j c (project acc) := by
  induction gs generalizing c acc with
  | nil => rfl
  | cons g gs ih => rw [foldProduct, productFrom, ih, project_times]; rfl

def fusion (gs : List Stage) (x : Vector) (i : Nat) :=
  (List.range (2^gs.length)).foldl (fun acc k =>
    plus acc (times (foldProduct gs i k (lift one)) (x (neighbor (gs.map Prod.fst) i k)))) (lift zero)

def phases (ds : List Slot) (x : Vector) (i : Nat) :=
  times (ds.foldl (fun acc s => times acc (lift (factor s i))) (lift one)) (x i)

def unitary (qs : List Nat) (m : State) (x : Vector) (i : Nat) :=
  (List.range (2^qs.length)).foldl (fun acc col =>
    let (entry, src) := NativeUnitary.locations i (2^qs.length) col (qs.map (1 <<< ·))
    NativeUnitary.update (·+·) (·-·) (·*·) acc (lift (m entry)) (x src)) (lift zero)

def rotate (sites : Sites) (c s : ℚ) (x : Vector) (i : Nat) :=
  let peer := i ^^^ flip sites
  let z := power (MetalPauliRotation.sourcePower (MetalPauliRotation.sourceCounts (bits sites peer)))
  let r := lit s * lit z.2
  let t := lit (-s) * lit z.1
  if flip sites = 0 then times (lit c + r,t) (x i)
  else (lit c * (x i).1 + r * (x peer).1 - t * (x peer).2,
        lit c * (x i).2 + r * (x peer).2 + t * (x peer).1)

open BasisPermutation in
def localRow (x : Vector) : Atom → Vector
  | .pair g => single g x
  | .phase d => phases [lower d] x
  | .control cs q _ m => fun i =>
    if ControlledMatrix.owner cs q i then (pairRows m (x i) (x (i ||| 2^q))).1
    else if ControlledMatrix.owner cs q (i ^^^ 2^q) then (pairRows m (x (i ^^^ 2^q)) (x i)).2
    else x i
  | .toggle cs q _ _ => scheduledValue (controlled cs q) (owner cs q) x
  | .cz a b => fun i => if i.testBit a then
      (if i.testBit b then (-(x i).1,-(x i).2) else x i) else x i
  | .swap a b _ => scheduledValue (swap a b) (swapOwner a b) x
  | .rotation sites c s => rotate sites c s x
  | .two a b _ m => fun i => ControlledMatrix.quartet (lift ∘ m)
      (fun k => x (quartetIndex i k a b)) (NativeDensityCell.extractBits i [a,b])
  | .unitary qs m => unitary qs m x

def applyRow (x : Vector) : Req → Vector
  | .single a | .unitary a => localRow x a
  | .diagonal ds => phases ds x
  | .matrix g => single g x
  | .fused gs => fusion (bound gs) x

private theorem folded {T B : Type} {project : Pair → B} (xs : List T) (step : Pair → T → Pair) (ref : B → T → B)
    (start : Pair) (h : ∀ v t, project (step v t) = ref (project v) t) :
    project (xs.foldl step start) = xs.foldl ref (project start) := by
  induction xs generalizing start with
  | nil => rfl
  | cons t xs ih => rw [List.foldl_cons, List.foldl_cons, ih,h]

theorem phase_ref (ds : List Slot) (x : Vector) (i : Nat) :
    project (phases ds x i) = diagonal ds (exactPlane x) i := by
  unfold phases diagonal
  rw [project_times, folded (project := project) ds _ (fun p s => mul p (factor s i)) _ (by intros; rfl)]
  rfl

theorem single_ref (g : Stage) (x : Vector) (i : Nat) :
    project (single g x i) = scalar g (exactPlane x) i := by
  unfold single scalar
  split <;> rfl

theorem local_ref (x : Vector) (a : Atom) (i : Nat) :
    project (localRow x a i) = kernel (exactPlane x) a i := by
  cases a with
  | pair g => exact single_ref _ _ _
  | phase d => exact phase_ref _ _ _
  | two a b h m =>
    simp only [localRow, kernel, four]
    generalize NativeDensityCell.extractBits i [a,b] = j
    rcases j with _ | _ | _ | j <;> rfl
  | unitary qs m =>
    unfold localRow kernel unitary dense
    apply folded
    intros; rfl
  | rotation sites c s =>
    simp only [localRow, kernel, rotate, rotation]
    split <;> rfl
  | control cs q h m =>
    simp only [localRow,kernel,ControlledMatrix.fromOwner]
    split <;> first | rfl | (split <;> rfl)
  | toggle | swap | cz =>
    simp only [localRow,kernel,BasisPermutation.scheduledValue]
    split <;> first | rfl | (split <;> rfl)

theorem apply_ref (x : Vector) (r : Req) : exactPlane (applyRow x r) = action (exactPlane x) r := by
  funext i
  cases r with
  | single a | unitary a => exact local_ref _ _ _
  | diagonal ds => exact phase_ref _ _ _
  | matrix g => exact single_ref _ _ _
  | fused gs =>
    simp only [exactPlane, Function.comp_apply, applyRow, fusion, action, modeledLoop]
    apply folded
    intro v k
    rw [project_plus, project_times, product_ref]
    rfl

def evaluate (a : Arithmetic) (c : Circuit) :=
  (schedule (build a c)).foldl (fun x j => applyRow x (encode slot (packed a.cast) j))
    (lift ∘ input c)

def reference (a : Arithmetic) (c : Circuit) :=
  c.gates.foldl (fun x g => gate MetalAction.act view x (classify a c.fused g)) (input c)

theorem same_call (rt : Runtime) (a : Arithmetic) (c : Circuit) (out : MetalOrigin.Live Frame Handle)
    (success : raw rt a c = .ok out) : exactPlane (evaluate a c) = out.value.exact := by
  unfold raw DeviceResources.dispatch at success
  dsimp only at success
  split at success
  · contradiction
  rw [MetalEntry.issued] at success
  rw [(completed _ _ _ _ _ _ success).1]
  suffices aux : ∀ (js : List Work) (x : Vector) (v : Frame), exactPlane x = v.exact →
      exactPlane (js.foldl (fun y j => applyRow y (encode slot (packed a.cast) j)) x) =
        (js.foldl (fun w j => update w (encode slot (packed a.cast) j)) v).exact from
    aux _ _ _ rfl
  intro js
  induction js with
  | nil => exact fun _ _ h => h
  | cons j js ih =>
    intro x v h
    rw [List.foldl_cons, List.foldl_cons]
    apply ih
    rw [apply_ref,h]
    rfl

-- Host arithmetic is accounted for separately from the bounded shader
-- operations. All three references are computable before any device read.
def base (a : Arithmetic) : Arithmetic := ⟨id,id,a.sinCos⟩

-- With rounding disabled the very same evaluator, including its
-- classification and planning, reduces to chronological gate action.
theorem original_order (a : Arithmetic) (c : Circuit) :
    exactPlane (evaluate (base a) c) = reference (base a) c := by
  let p := build (base a) c
  have fold (js : List Work) (x : Vector) (sub : ∀ j ∈ js, j ∈ schedule p) :
      exactPlane (js.foldl (fun v j => applyRow v (encode slot (packed id) j)) x) =
        js.foldl (meaning MetalAction.act view) (exactPlane x) := by
    induction js generalizing x with
    | nil => rfl
    | cons j js ih =>
      rw [List.foldl_cons, List.foldl_cons, ih _ (fun t h => sub t (by simp [h])),
        apply_ref, packed_id, job_value _ _ _ (sub j (by simp))]
  have indep : ∀ b ∈ blocks p.gates p.fused, Independent MetalAction.act view target b := by
    unfold blocks
    split
    · exact independent _
    · simp [Independent]
  have cover : (blocks p.gates p.fused).flatMap PlanModel.Block.payload = p.gates := by
    unfold blocks
    split
    · simp [Refinement.collected, PlanModel.source_order]
    · simp [List.flatMap_map]
  change exactPlane ((schedule p).foldl
    (fun v j => applyRow v (encode slot (packed id) j)) (lift ∘ input c)) = _
  rw [fold _ _ (fun _ h => h), schedule, original _ _ _ _ indep, cover]
  simp only [p, build, reference, List.foldl_map]
  rfl

def selectPlane {α : Type} (im : Bool) (v : α × α) := if im then v.2 else v.1
abbrev component := @selectPlane ℚ
def lane (a : Arithmetic) (c : Circuit) (i : Nat) (im : Bool) :=
  selectPlane im (evaluate a c i)

def hostCost (a : Arithmetic) (c : Circuit) (i : Nat) (im : Bool) :=
  let packedRef := component im (exactPlane (evaluate a c) i)
  let stored := component im (reference a c i)
  let original := component im (reference (base a) c i)
  |packedRef - stored| + |stored - original|

def plug (v : Vector) : Scalar → Scalar
  | .lit t => lit t
  | .arg i im => selectPlane im (v i)
  | .plus x y => plug v x + plug v y
  | .minus x y => plug v x - plug v y
  | .times x y => plug v x * plug v y
  | .neg x => -plug v x

def replacePair (v : Vector) (p : Pair) := (plug v p.1, plug v p.2)
def args : Vector := fun i => (.arg i false, .arg i true)

theorem substitute (v : Vector) (r : Req) (i : Nat) :
    replacePair v (applyRow args r i) = applyRow v r i := by
  have singleRow (g : Stage) : replacePair v (single g args i) = single g v i := by
    unfold single
    split <;> rfl
  have phaseRow (ds : List Slot) : replacePair v (phases ds args i) = phases ds v i := by
    let step := fun acc s => times acc (lift (factor s i))
    have h := folded (project := replacePair v) ds step step (lift one) (by intros; rfl)
    change times (replacePair v (ds.foldl step (lift one))) (v i) = _
    rw [h]; rfl
  have atomRow (a : Atom) : replacePair v (localRow args a i) = localRow v a i := by
    cases a with
    | pair g => exact singleRow g
    | phase d => exact phaseRow _
    | two a b h m =>
      simp only [localRow]
      generalize NativeDensityCell.extractBits i [a,b] = j
      rcases j with _ | _ | _ | j <;> rfl
    | unitary qs m =>
      unfold localRow unitary
      apply folded (project := replacePair v)
      intros; rfl
    | rotation sites c s =>
      simp only [localRow, rotate]
      split <;> rfl
    | control | toggle | swap | cz =>
      simp only [localRow,BasisPermutation.scheduledValue]
      split <;> first | rfl | (split <;> rfl)
  cases r with
  | single a | unitary a => exact atomRow a
  | diagonal ds => exact phaseRow ds
  | matrix g => exact singleRow g
  | fused gs =>
    have prod (ls : List Stage) (k : Nat) (p : Pair) :
        replacePair v (foldProduct ls i k p) = foldProduct ls i k (replacePair v p) := by
      induction ls generalizing k p with
      | nil => rfl
      | cons g gs ih => rw [foldProduct,foldProduct,ih]; rfl
    simp only [applyRow, fusion]
    apply folded (project := replacePair v)
    intro p k
    change plus (replacePair v p) (times (replacePair v (foldProduct _ _ _ _)) (v _)) = _
    rw [prod]; rfl

abbrev ε := SimulationError.allowance 24 126

-- Only a checked rounding site needs headroom. A contracted product
-- contributes no rounding before the enclosing add/subtract.
def Round (f : Format) (x y : ℚ) : Prop :=
  ∃ ftz, |x| ≤ (f32Mode f ftz).radius ∧ (f32Mode f ftz).round x = some y

def Rate (f : Format) := f.quantum ≤ 4 / 2^24 + 1 / 2^(126+24)

theorem Round.bound {f : Format} {x y : ℚ} (h : Round f x y) (rate : Rate f) :
    |y-x| ≤ ε := by
  obtain ⟨ftz,fit,eq⟩ := h
  obtain ⟨v,hv,b⟩ := (f32Mode f ftz).round_checked x fit
  rw [eq] at hv
  cases hv
  exact b.trans (f32_allowance f ftz rate)

inductive Eval (valid : Nat → Prop) (round : ℚ → ℚ → Prop) (src : State) : Scalar → ℚ → Prop where
  | literal (x) : Eval valid round src (.lit x) x
  | read (i im) (inside : valid i) : Eval valid round src (.arg i im) (component im (src i))
  | neg {x a} : Eval valid round src x a → Eval valid round src (-x) (-a)
  | add {x y a b z} : Eval valid round src x a → Eval valid round src y b →
      round (a+b) z → Eval valid round src (x+y) z
  | sub {x y a b z} : Eval valid round src x a → Eval valid round src y b →
      round (a-b) z → Eval valid round src (x-y) z
  | mul {x y a b z} : Eval valid round src x a → Eval valid round src y b →
      (round (a*b) z ∨ z = a*b) → Eval valid round src (x*y) z

abbrev Runs (f : Format) (n : Nat) := Eval (· < n) (Round f)

def Close (n : Nat) (src : State) (v : Vector) :=
  ∀ i, i < n → ∀ im, |component im (src i) - (selectPlane im (v i)).ref| ≤
    cost ε (selectPlane im (v i))

theorem Runs.bound {f : Format} {n : Nat} {src : State} {e : Scalar} {z : ℚ}
    (run : Runs f n src e z) (rate : Rate f) (v : Vector) (h : Close n src v) :
    |z - (plug v e).ref| ≤ cost ε (plug v e) := by
  induction run with
  | literal x => change |x-x| ≤ (0 : ℚ); simp
  | read i im hi => exact h i hi im
  | neg _ ih =>
    change |-_ - -_| ≤ _
    rw [neg_sub_neg, abs_sub_comm]; exact ih
  | @add x y a b z _ _ rd ha hb =>
    apply (abs_sub_le z (a+b) _).trans
    change _ ≤ cost ε (plug v x) + cost ε (plug v y) + ε
    rw [add_comm _ ε]
    apply add_le_add (rd.bound rate)
    change |a+b - ((plug v x).ref + (plug v y).ref)| ≤ _
    rw [add_sub_add_comm]
    exact (abs_add_le _ _).trans (add_le_add ha hb)
  | @sub x y a b z _ _ rd ha hb =>
    apply (abs_sub_le z (a-b) _).trans
    change _ ≤ cost ε (plug v x) + cost ε (plug v y) + ε
    rw [add_comm _ ε]
    apply add_le_add (rd.bound rate)
    change |a-b - ((plug v x).ref - (plug v y).ref)| ≤ _
    rw [show a-b - ((plug v x).ref - (plug v y).ref) =
      (a-(plug v x).ref) - (b-(plug v y).ref) by ring]
    exact (abs_sub _ _).trans (add_le_add ha hb)
  | @mul x y a b z _ _ rd ha hb =>
    have r : |z-a*b| ≤ ε := by
      rcases rd with rd | rfl
      · exact rd.bound rate
      · rw [sub_self,abs_zero]; exact (f.error_nonnegative.trans (f32_allowance f false rate))
    have mag : |a| ≤ |(plug v x).ref| + cost ε (plug v x) := by
      rw [add_comm]
      simpa using (abs_sub_le a (plug v x).ref 0).trans (add_le_add ha le_rfl)
    apply (abs_sub_le z (a*b) _).trans
    change _ ≤ cost ε (plug v x) * |(plug v y).ref| + (|(plug v x).ref| + cost ε (plug v x)) *
      cost ε (plug v y) + ε
    rw [add_comm _ ε]
    apply add_le_add r
    change |a*b - (plug v x).ref * (plug v y).ref| ≤ _
    rw [show a*b - (plug v x).ref * (plug v y).ref =
      (a-(plug v x).ref)*(plug v y).ref + a*(b-(plug v y).ref) by ring]
    apply (abs_add_le _ _).trans
    rw [abs_mul,abs_mul]
    exact add_le_add (mul_le_mul_of_nonneg_right ha (abs_nonneg _))
      (mul_le_mul mag hb (abs_nonneg _) ((abs_nonneg _).trans mag))

open MetalOrigin

abbrev Memory := Handle → Nat → ℚ
def snapshot (m : Memory) (p : Handle × Handle) : State := fun i => (m p.1 i, m p.2 i)

-- Each launch reads the pre-launch state, including for in-place pairs.
-- No condition is needed on inactive scratch storage.
def Steps (f : Format) (a : Arithmetic) (n : Nat) (mem : Nat → Memory) :
    Nat → Owners Handle → List Work → Prop
  | _, _, [] => True
  | k, p, j::js =>
    (∀ i, i < n → ∀ im, Runs f n (snapshot (mem k) (active p))
      (selectPlane im (applyRow args (encode slot (packed a.cast) j) i))
      (mem (k+1) (selectPlane im (destination p j.stage)) i)) ∧
    Steps f a n mem (k+1) (MetalSchedule.advance p j.stage) js

theorem propagate (f : Format) (rate : Rate f) (a : Arithmetic) (n : Nat)
    (mem : Nat → Memory) (k : Nat) (p : Owners Handle) (js : List Work)
    (steps : Steps f a n mem k p js) (v : Vector)
    (start : Close n (snapshot (mem k) (active p)) v) :
    Close n (snapshot (mem (k+js.length))
      (active (submittedOwners p (sourceSubmissions p (js.map Job.stage)))))
      (js.foldl (fun x j => applyRow x (encode slot (packed a.cast) j)) v) := by
  induction js generalizing k p v with
  | nil => exact start
  | cons j js ih =>
    rw [Steps] at steps
    rw [List.length_cons, show k + (js.length+1) = k+1 + js.length by omega]
    apply ih (k+1) (MetalSchedule.advance p j.stage) steps.2
      (applyRow v (encode slot (packed a.cast) j))
    rw [destination_live]
    intro i hi im
    have b := (steps.1 i hi im).bound rate v start
    rw [← substitute]
    cases im <;> exact b

-- Transfer contracts refer only to the element at the requested handle.
def Uploaded (p : Plan) (x : State) (m : Memory) :=
  ∀ im vs, upload p x (.plane (.state,im)) = .scalars vs →
    ∀ i, i < p.len → vs[i]? = some (m (.state,im) i)

theorem uploaded_close (p : Plan) (x : State) (m : Memory) (copy : Uploaded p x m) :
    Close p.len (snapshot m (active owners)) (lift ∘ x) := by
  intro i hi im
  have h := copy im _ rfl i hi
  simp [hi] at h
  cases im <;> simp [snapshot,active,owners,component,selectPlane,lift,lit,Scalar.ref,cost,← h]

def Readback (rt : Runtime) (n : Nat) (m : Memory) (pair : Handle × Handle) :=
  rt.sync pair = true → ∀ im t vs, rt.readOne (selectPlane im pair) = some t →
    t.decoded = some vs → ∀ i, i < n → vs[i]? = some (m (selectPlane im pair) i)

theorem decoded (n : Nat) (im : Bool) (t : Transfer) (xs : List Rat)
    (ok : checked n im t = .ok xs) : t.decoded = some xs := by
  cases im <;> unfold checked at ok <;> dsimp only at ok <;> grind

theorem read_element (rt : Runtime) (n : Nat) (m : Memory) (pair : Handle × Handle)
    (copy : Readback rt n m pair) (xs : List C) (ok : finish rt n true pair = .ok (some xs)) :
    xs.length = n ∧ ∀ i (hi : i < xs.length), xs[i] = snapshot m pair i := by
  obtain ⟨sync,r,t,re,im,rr,ri,cr,ci,hr,hi,rfl⟩ := (published _ _ _ _).mp ok
  refine ⟨by simp [hr,hi], ?_⟩
  intro i inside
  have hn : i < n := by simpa [hr,hi] using inside
  have real := copy sync false r re rr (decoded _ _ _ _ cr) i hn
  have imag := copy sync true t im ri (decoded _ _ _ _ ci) i hn
  rw [List.getElem?_eq_getElem (by omega), Option.some.injEq] at real imag
  rw [List.getElem_zip,real,imag]
  rfl

def budget (a : Arithmetic) (c : Circuit) (i : Nat) (im : Bool) :=
  cost ε (lane a c i im) + hostCost a c i im

theorem public_error (rt : Runtime) (a : Arithmetic) (c : Circuit) (f : Format)
    (xs : List C) (ok : result rt a c true = .ok (some xs)) (rate : Rate f)
    (mem : Nat → Memory) (copy : Uploaded (build a c) (input c) (mem 0))
    (ops : Steps f a (build a c).len mem 0 owners (schedule (build a c)))
    (read : Readback rt (build a c).len (mem (schedule (build a c)).length)
      (active (submittedOwners owners
        (sourceSubmissions owners ((schedule (build a c)).map Job.stage))))) :
    xs.length = 2^c.n ∧ ∀ i (inside : i < xs.length) im,
      |component im xs[i] - component im (reference (base a) c i)| ≤ budget a c i im := by
  unfold result at ok
  cases h : raw rt a c with
  | error err => simp [h, Except.bind] at ok
  | ok out =>
    rw [h,Except.bind] at ok
    unfold raw DeviceResources.dispatch at h
    dsimp only at h
    split at h
    · contradiction
    rw [MetalEntry.issued] at h
    rw [(completed _ _ _ _ _ _ h).2] at ok
    obtain ⟨len,elem⟩ := read_element _ _ _ _ read xs ok
    have close := propagate f rate a _ mem _ _ _ ops _ (uploaded_close _ _ _ copy)
    rw [Nat.zero_add] at close
    refine ⟨len, ?_⟩
    intro i inside im
    rw [elem i inside]
    unfold budget hostCost
    apply (abs_sub_le _ (lane a c i im).ref _).trans
    apply add_le_add (close i (len ▸ inside) im)
    have eq : (lane a c i im).ref = component im (exactPlane (evaluate a c) i) := by
      cases im <;> rfl
    rw [eq]
    exact abs_sub_le _ _ _

#print axioms f32_allowance
#print axioms original_order
#print axioms apply_ref
#print axioms same_call
#print axioms substitute
#print axioms Runs.bound
#print axioms propagate
#print axioms read_element
#print axioms public_error
end MetalNumeric
