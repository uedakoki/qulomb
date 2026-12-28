import FiniteSource
import EmbeddedGram
import WideProbability
import TrajectoryCells
import GpuShotPublication

-- Public projection

namespace DistributionRows
open TrajectoryBatch DistributionBranch
open QuriTrajectoryBridge (Application)
open DistributionCuda.Entry (Native expose)
open GpuTrajectorySeeded (specifiedDraw ticks sourceDraw)
open DistributionEmbedding (Coeff)
variable {n w : Nat} {E : Type}

-- Shared controller

namespace Channel
inductive Stage where
  | kraus | probabilities | pair (stride : Nat) | copy | normalize

-- None denotes a nonfinite scalar, not a device failure.
structure IO (n : Nat) where
  cast : ℚ → ShotGate.Word
  reserve : Site → Nat → Bool
  address : Site → Option Nat → Stage → Nat → Bool
  kraus : Site → Option Nat → List Nat → Nat → ((Nat → ShotGate.Word) × (Nat → ShotGate.Word)) →
    V n ℚ → Bool
  launch : Site → Option Nat → Stage → Bool
  sync : Site → Option Nat → Bool
  read : Site → Option Nat → V n ℚ → Option (Nat × Bool × Option ℚ)
  inverse : ℚ → ℚ

abbrev bad := Native.BackendExecutionFailed
variable (a : Arithmetic) (p : Scalar Native) (io : IO n)

def permit (s : Site) (j : Option Nat) (stage : Stage) (size : Nat) (sent : Bool) : Except Native Unit :=
  if !io.address s j stage size then
    .error (match a.backend with | .metal => .UnsupportedCapability | .cuda => bad)
  else if sent then .ok () else .error bad

def send (s : Site) (j : Option Nat) (stage : Stage) (size : Nat) :=
  permit a io s j stage size (io.launch s j stage)

def strides (len : Nat) : List Nat :=
  if h : 0 < len / 2 then len / 2 :: strides (len / 2) else []
termination_by len
decreasing_by omega

def measure (s : Site) (j : Option Nat) (u : V n ℚ) : Except Native (Option ℚ) := do
  send a io s j .probabilities n
  for stride in strides n do send a io s j (.pair stride) n
  send a io s j .copy n
  if !io.sync s j then throw bad
  let some (bytes,aligned,q) := io.read s j u | throw bad
  if bytes != 4 then throw bad
  match a.backend with
  | .metal => if !aligned then throw bad
  | .cuda => pure ()
  return q

-- The two uploaded planes use the same row-major offset. Transfer preserves
-- the supplied words. Only the finite portion is interpreted numerically.
def planes (cast : ℚ → ShotGate.Word) (d : Nat) (k : Coeff) :=
  (fun off => cast (coefficient d k off).1, fun off => cast (coefficient d k off).2)

def uploaded (cast : ℚ → ShotGate.Word) (d : Nat) (k : Coeff) : Coeff := fun r c =>
  let pair := planes cast d k
  (ShotGate.value (pair.1 (r*d+c)), ShotGate.value (pair.2 (r*d+c)))

def checked (cast : ℚ → ShotGate.Word) (k : Coeff) : Coeff := fun r c =>
  (ShotGate.value (cast (k r c).1), ShotGate.value (cast (k r c).2))

-- The bridge has already checked the array dimensions and finite f64 cells.
-- Scan targets left to right, so an earlier duplicate wins over a later bad index.
def targetCheck (width : Nat) (seen : List Nat) : List Nat → Except Native Unit
  | [] => .ok ()
  | q :: qs => if width ≤ q then .error .QubitOutOfRange
    else if q ∈ seen then .error .InvalidInput else targetCheck width (q :: seen) qs

theorem targets {width : Nat} {seen qs : List Nat} (h : targetCheck width seen qs = .ok ()) :
    qs.Nodup ∧ ∀ q ∈ qs, q < width ∧ q ∉ seen := by
  induction qs generalizing seen with
  | nil => simp
  | cons q qs ih =>
    simp only [targetCheck] at h
    split at h
    · cases h
    next hi =>
      split at h
      · cases h
      next fresh =>
        obtain ⟨unique,valid⟩ := ih h
        refine ⟨List.nodup_cons.mpr ⟨fun mem => (valid q mem).2 (by simp),unique⟩,?_⟩
        intro i mem
        rcases List.mem_cons.mp mem with rfl | tail
        · exact ⟨Nat.lt_of_not_ge hi,fresh⟩
        · exact ⟨(valid i tail).1,fun old => (valid i tail).2 (List.mem_cons_of_mem _ old)⟩

-- Local compensated sums and diagonal subtraction, evaluated on the cast
-- matrices. None denotes a nonfinite sum. No exact Gram law is presumed.
structure Sums where
  accumulate : Nat → List Coeff → Nat → Nat → Option (ℚ × ℚ)
  sub : ℚ → ℚ → ℚ

def entry (cast : ℚ → ShotGate.Word) (sums : Sums) (app : Application ℚ) (i j : Nat) :=
  (sums.accumulate (2^app.targets.length) (app.operators.map (checked cast)) i j).map
    fun (re,im) => (re,sums.sub re (if i = j then 1 else 0),im)

def matrixCheck (cast : ℚ → ShotGate.Word) (sums : Sums) (app : Application ℚ) : Bool :=
  let ix := List.finRange (2^app.targets.length)
  (app.operators.all fun k => ix.all fun i => ix.all fun j =>
    (ShotGate.decode (cast (k i j).1)).isSome && (ShotGate.decode (cast (k i j).2)).isSome) &&
  (ix.all fun i => ix.all fun j =>
    match entry cast sums app i j with
    | none => false
    | some (_,sub,im) => decide (|sub| ≤ DistributionMass.publicTolerance true ∧
        |im| ≤ DistributionMass.publicTolerance true))

def validate (width gates : Nat) (cast : ℚ → ShotGate.Word) (sums : Sums)
    (prev : Nat) : List (Application ℚ) → Except Native Unit
  | [] => .ok ()
  | app :: rest =>
    if gates < app.boundary ∨ app.boundary < prev ∨ app.targets.isEmpty then .error .InvalidInput
    else match targetCheck width [] app.targets with
      | .error e => .error e
      | .ok () => if app.operators.isEmpty || !matrixCheck cast sums app then .error .InvalidInput
        else validate width gates cast sums app.boundary rest

def Accepted (width gates : Nat) (cast : ℚ → ShotGate.Word) (sums : Sums)
    (app : Application ℚ) : Prop :=
  app.boundary ≤ gates ∧ app.targets.Nodup ∧ (∀ q ∈ app.targets, q < width) ∧
  (∀ k ∈ app.operators, ∀ i j : Fin (2^app.targets.length),
    ShotGate.finite (cast (k i j).1) ∧ ShotGate.finite (cast (k i j).2)) ∧
  ∀ i j : Fin (2^app.targets.length), ∃ re sub im,
    entry cast sums app i j = some (re,sub,im) ∧
    |sub| ≤ DistributionMass.publicTolerance true ∧ |im| ≤ DistributionMass.publicTolerance true

theorem accepted {width gates prev : Nat} {cast : ℚ → ShotGate.Word} {sums : Sums}
    {xs : List (Application ℚ)} (ok : validate width gates cast sums prev xs = .ok ()) :
    ∀ app ∈ xs, Accepted width gates cast sums app := by
  induction xs generalizing prev with
  | nil => simp
  | cons app rest ih =>
    simp only [validate] at ok
    split at ok
    · cases ok
    next bounds =>
      cases t : targetCheck width [] app.targets with
      | error => simp [t] at ok
      | ok u =>
        cases u
        simp only [t] at ok
        split at ok
        · cases ok
        next pass =>
          intro x mem
          rcases List.mem_cons.mp mem with rfl | tail
          · have test : matrixCheck cast sums x = true := by
              simpa using (show (!matrixCheck cast sums x) ≠ true from
                fun bad => pass (by simp [bad]))
            simp only [matrixCheck,Bool.and_eq_true,List.all_eq_true,List.mem_finRange,
              forall_const] at test
            have fin (w : ShotGate.Word) (h : (ShotGate.decode w).isSome = true) : ShotGate.finite w := by
              unfold ShotGate.finite ShotGate.value
              cases e : ShotGate.decode w <;> simp_all only [Option.isSome_none, Bool.false_eq_true,
                Option.getD_some]
            refine ⟨Nat.le_of_not_gt (fun h => bounds (.inl h)),(targets t).1,
              fun q h => ((targets t).2 q h).1,fun k h i j =>
                ⟨fin _ (test.1 k h i j).1,fin _ (test.1 k h i j).2⟩,?_⟩
            intro i j
            have entry := test.2 i j
            split at entry
            · cases entry
            next re sub im eq => exact ⟨re,sub,im,eq,of_decide_eq_true entry⟩
          · exact ih ok x tail

#print axioms accepted

theorem same_words (cast : ℚ → ShotGate.Word) (d : Nat) (k : Coeff) (r c : Fin d) :
    let pair := planes cast d k
    let off := r.val*d+c.val
    off < d*d ∧ (pair.1 off,pair.2 off) = (cast (k r c).1,cast (k r c).2) := by
  intro pair off
  have hd : 0 < d := Nat.zero_lt_of_lt c.isLt
  constructor
  · calc
      _ < (r.val+1)*d := by simp [off,Nat.add_mul,c.isLt]
      _ ≤ d*d := Nat.mul_le_mul_right d r.isLt
  · simp only [pair,planes,coefficient,off,Nat.mul_comm r.val d,Nat.mul_add_div hd,
      Nat.div_eq_of_lt c.isLt,Nat.add_zero,Nat.mul_add_mod,Nat.mod_eq_of_lt c.isLt]

-- Common interface of the mixed execution and the conditional Gram bound.
-- The two environments share this definition, including the actual row stride.
def Staged (width gates : Nat) (cast : ℚ → ShotGate.Word) (sums : Sums)
    (app : Application ℚ) : Prop :=
  Accepted width gates cast sums app ∧
  ∀ k ∈ app.operators, ∀ i j : Fin (2^app.targets.length),
    let d := 2^app.targets.length
    let pair := planes cast d k
    let offset := i.val*d+j.val
    ShotGate.decode (pair.1 offset) = some (checked cast k i j).1 ∧
    ShotGate.decode (pair.2 offset) = some (checked cast k i j).2 ∧
    uploaded cast d k i j = checked cast k i j

theorem staged {width gates : Nat} {cast : ℚ → ShotGate.Word} {sums : Sums}
    {app : Application ℚ} (ok : Accepted width gates cast sums app) :
    Staged width gates cast sums app := by
  refine ⟨ok,?_⟩
  intro k hk i j d pair offset
  obtain ⟨re,im⟩ := Prod.mk.inj (same_words cast d k i j).2
  obtain ⟨fr,fi⟩ := ok.2.2.2.1 k hk i j
  simp only [uploaded,pair,offset,re,im,checked]
  exact ⟨fr,fi,trivial⟩

open DistributionMass in
theorem admitted (cast : ℚ → ShotGate.Word) (app : Application ℚ)
    (sums : Sums) {gates : Nat} (pass : Accepted w gates cast sums app)
    (e : ℚ) (pos : 0 ≤ e)
    (err : ∀ i j : Fin (2^app.targets.length),
                  let result := (entry cast sums app i j).getD (0,0,0)
                  let g := gram (.inr (app.operators.map fun k =>
                    DistributionEmbedding.restrict app.targets (checked cast k))) i j
                  let d : ℚ := if i = j then 1 else 0
                  |g.re - result.1| + |result.1 - d - result.2.1| ≤ e ∧
                  |g.im - result.2.2| ≤ e) :
    let dim := 2^app.targets.length
    let actual := {app with operators := app.operators.map (uploaded cast dim)}
    (∀ k ∈ app.operators, ∀ i j : Fin dim,
      let pair := planes cast dim k
      ShotGate.decode (pair.1 (i.val*dim+j.val)) = some (checked cast k i j).1 ∧
      ShotGate.decode (pair.2 (i.val*dim+j.val)) = some (checked cast k i j).2) ∧
    peak (.inr (DistributionInput.embed (n := 2^w) actual)) ≤ publicTolerance true + e := by
  intro dim actual
  obtain ⟨⟨_,unique,valid,_,residual⟩,words⟩ := staged pass
  constructor
  · intro k hk i j pair
    exact ⟨(words k hk i j).1,(words k hk i j).2.1⟩
  · refine (DistributionEmbedding.peak_local actual unique valid).trans ?_
    have eq : actual.operators.map (DistributionEmbedding.restrict actual.targets) =
        app.operators.map (fun k => DistributionEmbedding.restrict app.targets (checked cast k)) := by
      simp only [actual,List.map_map]
      apply List.map_congr_left
      intro k hk
      funext i j
      exact (words k hk i j).2.2
    rw [eq]
    let result := fun i j : Fin dim => (entry cast sums app i j).getD (0,0,0)
    refine checked_channel _ (fun i j => ⟨(result i j).1,(result i j).2.2⟩)
      (fun i j => (result i j).2.1) e pos ?_ err
    intro i j
    obtain ⟨re,sub,im,eq,ok⟩ := residual i j
    simpa only [result,eq,Option.getD_some] using ok

#print axioms same_words
#print axioms admitted

def applyAt (s : Site) (j : Option Nat) (app : Application ℚ)
    (k : Nat → Nat → ℚ × ℚ) (v : V n ℚ) : Except Native (V n ℚ) := do
  let dim := 2^app.targets.length
  if dim * dim ≥ 2^64 then
    throw (match a.backend with | .metal => .ResourceSizeOverflow | .cuda => bad)
  permit a io s j .kraus (max n (dim * dim))
    (io.kraus s j app.targets dim (planes io.cast dim k) v)
  return scratch p app.targets (uploaded io.cast dim k) v

theorem issued_words (io : IO (2^w)) (s : Site) (j : Option Nat) (app : Application ℚ)
    (k : Coeff) (v out : V (2^w) ℚ) (unique : app.targets.Nodup)
    (valid : ∀ q ∈ app.targets, q < w)
    (done : applyAt a p io s j app k v = .ok out) :
    let d := 2^app.targets.length
    let pair := planes io.cast d k
    io.kraus s j app.targets d pair v = true ∧
    ∀ i : Fin (2^w), out i = (List.finRange d).foldl (fun acc b =>
      let off := NativeTrajectory.row i app.targets * d + b.val
      NativeTrajectory.update p.add p.sub p.mul acc
        (ShotGate.value (pair.1 off),ShotGate.value (pair.2 off))
        (v (DistributionEmbedding.put valid i b))) (0,0) := by
  intro d pair
  unfold applyAt at done
  dsimp only at done
  split at done
  · cases done
  unfold permit at done
  split at done
  · cases done
  split at done
  next sent =>
    refine ⟨sent,?_⟩
    have eq : scratch p app.targets (uploaded io.cast d k) v = out := by cases done; rfl
    intro i
    rw [← eq,written p _ unique valid]
    congr 1
    funext acc b
    obtain ⟨_,_,_,cell⟩ := operands _ unique valid (uploaded io.cast d k) v i b
    dsimp only
    rw [← cell]
    simp only [coefficient,uploaded,Nat.div_add_mod',pair,d]
  · cases done

#print axioms issued_words

-- A successful preview or selected reapplication uses the same checked
-- coefficient at every contributing column, on the current incoming row.
theorem issued_checked (io : IO (2^w)) (s : Site) (j : Option Nat) (app : Application ℚ)
    {gates : Nat} {sums : Sums} (ready : Staged w gates io.cast sums app)
    (k : Coeff) (member : k ∈ app.operators) (v out : V (2^w) ℚ)
    (done : applyAt a p io s j app k v = .ok out) :
    ∀ i : Fin (2^w), out i = (List.finRange (2^app.targets.length)).foldl (fun acc b =>
      NativeTrajectory.update p.add p.sub p.mul acc (checked io.cast k (NativeTrajectory.row i app.targets) b.val)
        (v (DistributionEmbedding.put ready.1.2.2.1 i b))) (0,0) := by
  have unique := ready.1.2.1
  have valid := ready.1.2.2.1
  obtain ⟨_,step⟩ := issued_words a p io s j app k v out unique valid done
  intro i
  rw [step i]
  congr 1
  funext acc b
  let d := 2^app.targets.length
  have small : NativeTrajectory.row i app.targets < d := by
    obtain ⟨_,bound,_⟩ := operands _ unique valid k v i b
    by_contra! h
    exact Nat.not_lt_of_ge (Nat.le_trans (Nat.mul_le_mul_right d h) (Nat.le_add_right _ b.val)) bound
  rw [← (ready.2 k member ⟨_,small⟩ b).2.2]
  rfl

#print axioms issued_checked

def valid : Option ℚ → Except Native ℚ
  | some q => if q < 0 then .error bad else .ok q
  | none => .error bad

def room (xs : List (Application ℚ)) (s : Site) (app : Application ℚ) : Except Native Unit := do
  let count := app.operators.length
  match a.backend with
  | .metal =>
    if count * 8 ≥ 2^64 then throw .ResourceSizeOverflow
    if !io.reserve s (count * 8) then throw (.ResourceAllocationFailed (count * 8))
  | .cuda =>
    let capacity := xs.foldl (fun m x => max m x.operators.length) 0
    if count > capacity then throw bad
def sample (s : Site) (app : Application ℚ) (v : V n ℚ)
    (entry : (Nat → Nat → ℚ × ℚ) × Nat) : Except Native (Option ℚ) := do
  let (k,j) := entry
  let u ← applyAt a p io s (some j) app k v
  let q ← measure a io s (some j) u
  match a.backend with
  | .metal => return some (← valid q)
  | .cuda => return q

def weights (xs : List (Application ℚ)) (s : Site) (app : Application ℚ) (v : V n ℚ) :
    Except Native (List ℚ) := do
  room a io xs s app
  let qs ← app.operators.zipIdx.mapM (sample a p io s app v)
  qs.mapM valid

theorem preview_stop (xs : List (Application ℚ)) (s : Site) (app : Application ℚ) (v : V n ℚ)
    (front rest : List ((Nat → Nat → ℚ × ℚ) × Nat)) (k : Nat → Nat → ℚ × ℚ)
    (j : Nat) (seen : List (Option ℚ)) (e : Native)
    (order : app.operators.zipIdx = front ++ (k,j) :: rest)
    (ready : room a io xs s app = .ok ())
    (prior : front.mapM (sample a p io s app v) = .ok seen)
    (failed : applyAt a p io s (some j) app k v = .error e ∨
      ∃ u, applyAt a p io s (some j) app k v = .ok u ∧ measure a io s (some j) u = .error e) :
    weights a p io xs s app v = .error e := by
  have cut : sample a p io s app v (k,j) = .error e := by
    rcases failed with h | ⟨u,h,err⟩
    · simp only [sample,h]; rfl
    · simp only [sample,h]
      simp [Bind.bind,Except.bind,err]
  rw [weights,ready,order,List.mapM_append,List.mapM_cons,prior,cut]
  rfl

#print axioms preview_stop

def selected (s : Site) (app : Application ℚ) (v : V n ℚ) (ws : List ℚ) (j : Nat) :
    Except Native (V n ℚ × ℚ) := do
  let some k := app.operators[j]? | throw bad
  let u ← applyAt a p io s none app k v
  let q ← match a.backend with
    | .metal => do
      let prob ← valid (← measure a io s none u)
      if prob ≤ 0 then throw bad
      pure prob
    | .cuda => match ws[j]? with | some z => .ok z | none => .error bad
  return (u,io.inverse q)

-- The selector cannot substitute a different occurrence or a different
-- state between the preview and the selected reapplication.
theorem selected_at (s : Site) (app : Application ℚ) (v : V n ℚ) (ws : List ℚ)
    (j : Nat) (u : V n ℚ) (scale : ℚ)
    (done : selected a p io s app v ws j = .ok (u,scale)) :
    ∃ k, app.operators[j]? = some k ∧ applyAt a p io s none app k v = .ok u ∧
      ∀ prior, applyAt a p io s (some j) app k v = .ok prior → prior = u := by
  unfold selected at done
  cases hk : app.operators[j]? with
  | none => rw [hk] at done; contradiction
  | some k =>
    rw [hk] at done
    cases sent : applyAt a p io s none app k v with
    | error => simp [sent,Bind.bind,Except.bind] at done
    | ok actual =>
      simp only [sent,Bind.bind,Except.bind,pure,Except.pure] at done
      have same : actual = u := by
        repeat' first | contradiction | split at done
        all_goals cases done; rfl
      subst actual
      refine ⟨k,rfl,sent,?_⟩
      intro prior previewed
      have row (slot : Option Nat) (out : V n ℚ)
          (ok : applyAt a p io s slot app k v = .ok out) :
          out = scratch p app.targets (uploaded io.cast (2^app.targets.length) k) v := by
        unfold applyAt at ok
        simp only [Bind.bind,Except.bind,pure,Except.pure] at ok
        repeat' first | contradiction | split at ok
        cases ok; rfl
      exact (row _ _ previewed).trans (row _ _ sent).symm

#print axioms selected_at

def collapse (s : Site) (app : Application ℚ) (v : V n ℚ) (ws : List ℚ) (j : Nat) :
    Except Native (V n ℚ) := do
  let (u,scale) ← selected a p io s app v ws j
  send a io s none .normalize n
  return scaled p u scale

def actions (xs : List (Application ℚ)) (tape : List (Command n)) (raw : Actions n ℚ Native) :=
  DistributionBranch.bind a {raw with
    preview := fun site _ v => weights a p io xs site (lookup tape site.op) v
    collapse := fun site _ v ws j => collapse a p io site (lookup tape site.op) v ws j} bad bad

theorem first (r : Request n ℚ) (xs : List (Application ℚ)) (raw : Actions n ℚ Native)
    (pre rest : List (Command n)) (app : Application ℚ)
    (pos : commands r xs = pre ++ .inr app :: rest)
    (shot : Nat) (atSite : Site) (seed w : GpuTrajectorySeeded.Word) (v : V n ℚ) :
    let act := actions a p io xs (commands r xs) raw
    let site := atSite
    let x := ((⟨shot,0⟩,start r),seed)
    let front := pre.map code
    let ks := DistributionInput.embed (n := n) app
    schedule act (device a) front x = (.ok (),((site,v),w)) →
    let result := schedule act (device a) ((commands r xs).map code) x
    let fail := fun e t => (result.1.mapError expose,result.2) =
      (.error (expose e),((site,v),t))
    site = ⟨shot,pre.length⟩ ∧ w = (ticks specifiedDraw (channels front) seed).2 ∧
    match weights a p io xs site app v with
    | .error e => fail e w
    | .ok ws =>
      if total a (ws.map a.code) = 0 then fail bad w else
      let next := (specifiedDraw w).2
      match index a (ws.map a.code) (sourceDraw w).1 with
      | none => fail bad next
      | some j => if j < ks.length then
          match selected a p io site app v ws j with
          | .error e => fail e next
          | .ok _ => match send a io site none .normalize n with
            | .error e => fail e next
            | .ok _ => True
        else fail bad next := by
  intro act site x front ks prior result fail
  have here : site = ⟨shot,pre.length⟩ := by
    simpa [front,x] using cursor _ _ _ _ _ prior
  have atOp : lookup (commands r xs) site.op = app := by
    simp [lookup,pos,here]
  have tape : (commands r xs).map code = front ++ .inr ks :: rest.map code := by
    rw [pos,List.map_append,List.map_cons]; rfl
  have halt := fun e => channel_stop act (device a) front (rest.map code) ks x site v w e prior
  refine ⟨here,DistributionTrajectory.scheduled_cursor _ _ _ _ _ prior,?_⟩
  unfold fail result
  rw [tape]
  cases h : weights a p io xs site app v with
  | error e => exact (halt e).1 (by simp [act,actions,DistributionBranch.bind,atOp,h,Except.bind])
  | ok ws =>
    by_cases empty : total a (ws.map a.code) = 0
    · simp only [ite_eq_left empty]
      exact (halt bad).1 (by simp [act,actions,DistributionBranch.bind,atOp,h,Except.bind,empty])
    have ok : act.preview site ks v = .ok ws := by
      simp [act,actions,DistributionBranch.bind,atOp,h,Except.bind,empty]
    simp only [ite_eq_right empty]
    cases pick : index a (ws.map a.code) (sourceDraw w).1 with
    | none => exact (halt bad).2 ws ok (.inl (by simp [act,actions,DistributionBranch.bind,pick]))
    | some j =>
      by_cases hj : j < ks.length
      · simp only [ite_eq_left hj]
        have rejected (e : Native) (last : collapse a p io site app v ws j = .error e) :=
          (halt e).2 ws ok (.inr ⟨⟨j,hj⟩,by simp [act,actions,DistributionBranch.bind,pick,hj],
            by simp [act,actions,DistributionBranch.bind,atOp,last]⟩)
        cases last : selected a p io site app v ws j with
        | error e => exact rejected e (by rw [collapse,last]; rfl)
        | ok pair =>
          rcases pair with ⟨u,scale⟩
          cases norm : send a io site none .normalize n with
          | ok => trivial
          | error e => exact rejected e (by rw [collapse,last,norm]; rfl)
      · simp only [ite_eq_right hj]
        exact (halt bad).2 ws ok (.inl (by simp [act,actions,DistributionBranch.bind,pick,hj]))

#print axioms first
end Channel
end DistributionRows
