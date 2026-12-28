import MetalDomain
import GpuCall

namespace ShotGate
open FusedMetal.Wide MetalNumeric MetalEntry MetalAction GateRoundoff GpuAdjacentConditional
open GpuMeasurementReplay GpuShotTrajectory
open MixedSeed (Planes position layout)

abbrev Word := BitVec 32

-- Reuse the unsigned finite decoder on the magnitude. Preserve the original
-- bits for the measurement, including the sign bit of a zero.
def decode (w : Word) : Option ℚ :=
  (WideProbability.dyadic (w &&& 0x7fffffff)).map fun (m : Nat) =>
    let x : ℚ := (m : ℚ) / 2^149
    if w.getLsbD 31 then -x else x

-- Only finite lanes are used by the arithmetic theorem.
def value (w : Word) := (decode w).getD 0
def finite (w : Word) := decode w = some (value w)

def index (l : Layout) (i : Nat) := (position l).base + i
def words (l : Layout) (p : Planes) (i : Nat) := (p.1 (index l i),p.2 (index l i))
def state (l : Layout) (p : Planes) : State := fun i =>
  (value (words l p i).1,value (words l p i).2)

theorem same_units (w : Word) (valid : finite w) :
    ∃ m, WideProbability.dyadic (w &&& 0x7fffffff) = some m ∧
      |value w| = (m : ℚ) / 2^149 := by
  unfold finite decode at valid
  obtain ⟨m,hm,eq⟩ := Option.map_eq_some_iff.mp valid
  refine ⟨m,hm,?_⟩
  rw [← eq]
  dsimp only
  have hn : (0 : ℚ) ≤ (m : ℚ) / 2^149 := div_nonneg (Nat.cast_nonneg _) (by positivity)
  split <;> simp only [abs_neg, abs_of_nonneg hn]

def FiniteRow (l : Layout) (p : Planes) :=
  ∀ i, i < 2^l.n → ∀ im, finite (selectPlane im (words l p i))

-- External conversion of already stored coefficients, sign change and
-- one finite binary32 rounding. No final state or gate oracle.
structure Ops where
  literal : ℚ → Word
  neg : Word → Word
  round : ℚ → Word
  fuse : Scalar → Scalar → Option Bool

structure Laws (op : Ops) (f : Format) : Prop where
  neg : ∀ w, finite w → finite (op.neg w) ∧ value (op.neg w) = -value w
  round : ∀ x, |x| ≤ f.radius → finite (op.round x) ∧ Round f x (value (op.round x))

def constants (op : Ops) : Scalar → Bool
  | .lit x => decide (decode (op.literal x) = some x)
  | .arg .. => true
  | .neg x => constants op x
  | .plus x y | .minus x y | .times x y => constants op x && constants op y

-- A directly nested product may feed the next add/subtract without an
-- intervening round. Only the first field is ever stored or read back.
abbrev Term := Word × Option ℚ

def operand (contract : Bool) (t : Term) : ℚ :=
  if contract then t.2.getD (value t.1) else value t.1

def term (op : Ops) (l : Layout) (p : Planes) : Scalar → Term
  | .lit x => (op.literal x,none)
  | .arg i im => (selectPlane im (words l p i),none)
  | .neg x => (op.neg (term op l p x).1,none)
  | .plus x y =>
    (op.round (operand (op.fuse x y == some false) (term op l p x) +
      operand (op.fuse x y == some true) (term op l p y)),none)
  | .minus x y =>
    (op.round (operand (op.fuse x y == some false) (term op l p x) -
      operand (op.fuse x y == some true) (term op l p y)),none)
  | .times x y =>
    let z := value (term op l p x).1 * value (term op l p y).1
    (op.round z,some z)

def eval (op : Ops) (l : Layout) (p : Planes) (e : Scalar) := (term op l p e).1

theorem scalar {op : Ops} {f : Format} {l : Layout} {p : Planes} {e : Scalar}
    (laws : Laws op f) (src : FiniteRow l p) (coeff : constants op e)
    (safe : Safe f (2^l.n) (state l p) e) :
    finite (eval op l p e) ∧ ∀ contracted,
      Runs f (2^l.n) (state l p) e (operand contracted (term op l p e)) := by
  induction e with
  | lit x =>
    have eq : decode (op.literal x) = some x := of_decide_eq_true coeff
    simp only [eval,term,finite,operand,Option.getD_none,ite_self,value,eq,Option.getD_some,true_and]
    exact fun _ => .literal _
  | arg i im =>
    refine ⟨src i safe im,fun c => ?_⟩
    have h : Runs f (2^l.n) (state l p) (.arg i im) (component im (state l p i)) := .read i im safe
    cases c <;> cases im <;> exact h
  | neg x ih =>
    obtain ⟨hx,r⟩ := ih coeff safe
    obtain ⟨fin,eq⟩ := laws.neg _ hx
    refine ⟨fin,fun c => ?_⟩
    have h := Eval.neg (r false)
    rw [show operand c (term op l p (.neg x)) = value (op.neg (eval op l p x)) by cases c <;> rfl,eq]
    exact h
  | plus x y hx hy | minus x y hx hy =>
    obtain ⟨sx,sy,room⟩ := safe
    obtain ⟨cx,cy⟩ := Bool.and_eq_true_iff.mp coeff
    have a := (hx cx sx).2 (op.fuse x y == some false)
    have b := (hy cy sy).2 (op.fuse x y == some true)
    obtain ⟨fin,rd⟩ := laws.round _ (room _ _ a b)
    refine ⟨fin,fun c => ?_⟩
    cases c <;> first | exact .add a b rd | exact .sub a b rd
  | times x y hx hy =>
    obtain ⟨sx,sy,room⟩ := safe
    obtain ⟨cx,cy⟩ := Bool.and_eq_true_iff.mp coeff
    have a := (hx cx sx).2 false
    have b := (hy cy sy).2 false
    obtain ⟨fin,rd⟩ := laws.round _ (room _ _ a b)
    refine ⟨fin,fun c => ?_⟩
    cases c
    · exact .mul a b (.inl rd)
    · exact .mul a b (.inr rfl)

-- Shot launches use direct gates. Metal forces *every* explicit matrix
-- through scratch. CUDA uses its in-place pair only for arity one.
def arity : Source → Option Nat
  | .unitary qs .. => some qs.length
  | _ => none

def gateView (a : Arithmetic) (b : Backend) (g : Source) : MetalInterval.View Atom :=
  match g with
  | .unitary qs _ _ m =>
    if (match b with | .metal => false | .cuda => qs.length == 1) then
      view (classify a false g)
    else .unitary (.unitary qs (m.stored a))
  | _ => view (classify a false g)

def requests : MetalInterval.View Atom → List Req
  | .single t => [.single t]
  | .unitary t => [.unitary t]
  | .pauli ts => ts.map MetalInterval.Request.single

def exactGate (v : MetalInterval.View Atom) (x : State) :=
  match v with
  | .single t | .unitary t => act x t
  | .pauli ts => ts.foldl act x

def next (v : MetalNumeric.Vector) (req : Req) := applyRow v req

theorem exact_gate (v : MetalNumeric.Vector) (g : MetalInterval.View Atom) :
    exactPlane ((requests g).foldl next v) = exactGate g (exactPlane v) := by
  cases g with
  | single t | unitary t => simp only [requests,List.foldl_cons,List.foldl_nil,next,apply_ref,
      action,leaf,exactGate]
  | pauli ts =>
    simp only [requests,exactGate]
    induction ts generalizing v with
    | nil => rfl
    | cons t ts ih =>
      rw [List.map_cons,List.foldl_cons,List.foldl_cons,ih,next,apply_ref,action,leaf]

def store (op : Ops) (l : Layout) (p : Planes) (r : Req) : Planes :=
  let plane := fun im addr =>
    if (position l).base ≤ addr ∧ addr < (position l).base + 2^l.n then
      eval op l p (selectPlane im (applyRow args r (addr - (position l).base)))
    else selectPlane im p addr
  (plane false,plane true)

theorem written (op : Ops) (l : Layout) (p : Planes) (r : Req) (i : Nat) (hi : i < 2^l.n)
    (im : Bool) :
    selectPlane im (words l (store op l p r) i) =
      eval op l p (selectPlane im (applyRow args r i)) := by
  cases im <;> simp [words,index,store,selectPlane,hi]

def ready (op : Ops) (f : Format) (l : Layout) : MetalNumeric.Vector → List Req → Prop
  | _, [] => True
  | v, r::rs =>
    (∀ i, i < 2^l.n → ∀ im,
      let e := selectPlane im (applyRow args r i)
      constants op e = true ∧ fits f.radius (2^l.n) v e = true) ∧
    ready op f l (next v r) rs

theorem advance {op : Ops} {f : Format} {l : Layout} (laws : Laws op f) (rate : Rate f)
    (rs : List Req) (v : MetalNumeric.Vector) (p : Planes) (src : FiniteRow l p)
    (near : Close (2^l.n) (state l p) v) (ok : ready op f l v rs) :
    let out := rs.foldl (store op l) p
    FiniteRow l out ∧ Close (2^l.n) (state l out) (rs.foldl next v) := by
  induction rs generalizing v p with
  | nil => exact ⟨src,near⟩
  | cons r rs ih =>
    rw [ready] at ok
    have row (i) (hi : i < 2^l.n) (im) :=
      scalar laws src (ok.1 i hi im).1 (safe_row rate near (ok.1 i hi im).2)
    apply ih (next v r) (store op l p r) _ _ ok.2
    · intro i hi im
      rw [written _ _ _ _ _ hi]
      exact (row i hi im).1
    · intro i hi im
      have h := Runs.bound ((row i hi im).2 false) rate v near
      change |value (eval op l p (selectPlane im (applyRow args r i))) - _| ≤ _ at h
      rw [← written op l p r i hi im] at h
      unfold next
      rw [← substitute]
      cases im <;> exact h

-- Only the per-request admission/issue result is external. Its response
-- cannot supply a replacement pair of planes.
abbrev Issue := Backend → Source → Layout → Req → Except Unit Unit

def launch (a : Arithmetic) (op : Ops) (issue : Issue) : GpuCall.Launch Source :=
  fun b g l p => (requests (gateView a b g)).foldlM
    (fun prev r => (issue b g l r).map fun _ => store op l prev r) p

private theorem sent (send : Req → Except Unit Unit) (op : Ops) (l : Layout)
    (rs : List Req) (p q : Planes)
    (ok : rs.foldlM (fun prev r => (send r).map fun _ => store op l prev r) p = .ok q) :
    (∀ r ∈ rs, send r = .ok ()) ∧ q = rs.foldl (store op l) p := by
  induction rs generalizing p with
  | nil => cases ok; exact ⟨by simp,rfl⟩
  | cons r rs ih =>
    rw [List.foldlM_cons] at ok
    cases h : send r with
    | error => simp [h,Except.map,bind,Except.bind] at ok
    | ok u =>
      simp only [h,Except.map,bind,Except.bind] at ok
      obtain ⟨issued,eq⟩ := ih _ ok
      exact ⟨List.forall_mem_cons.mpr ⟨h,issued⟩,eq⟩

def output (a : Arithmetic) (op : Ops) (b : Backend) (g : Source) (l : Layout) (p : Planes) :=
  (requests (gateView a b g)).foldl (store op l) p

theorem handoff {a : Arithmetic} {op : Ops} {issue : Issue} {b : Backend}
    {g : Source} {l : Layout} {p q : Planes} (sentGate : launch a op issue b g l p = .ok q) :
    let model := gateView a b g
    let rs := requests model
    let v := MetalNumeric.lift ∘ state l p
    let expr := rs.foldl next v
    (∀ r ∈ rs, issue b g l r = .ok ()) ∧
    q = output a op b g l p ∧
    (∀ f, Laws op f → Rate f → FiniteRow l p → ready op f l v rs →
      FiniteRow l q ∧ ∀ i, i < 2^l.n → ∀ im,
        |value (selectPlane im (words l q i)) -
          component im (exactGate model (state l p) i)| ≤ cost ε (selectPlane im (expr i))) := by
  intro model rs v expr
  obtain ⟨issued,eq⟩ := sent (issue b g l) op l rs p q sentGate
  refine ⟨issued,eq,?_⟩
  intro f laws rate src domain
  have start : Close (2^l.n) (state l p) v := by
    intro i _ im
    cases im <;> simp [v,component,selectPlane,lift,lit,Scalar.ref,cost]
  rw [eq]
  obtain ⟨valid,bound⟩ := advance laws rate rs v p src start domain
  refine ⟨valid,?_⟩
  intro i hi im
  have h := bound i hi im
  have exact : exactPlane expr = exactGate model (state l p) := exact_gate v model
  rw [← exact]
  cases im <;> exact h

-- Use the same route and owner swap as the measurement event processor.
theorem explicit_route (a : Arithmetic) (qs : List Nat) (unique : qs.Nodup)
    (live : qs ≠ []) (m : Payload) :
    let g := Source.unitary qs unique live m
    let route := fun b => nativeRoute b ((arity g).elim .inPlace .unitary)
    (gateView a .metal g = .unitary (.unitary qs (m.stored a)) ∧ (route .metal).reWrite = true) ∧
    (if qs.length = 1 then gateView a .cuda g = view (classify a false g) ∧
        (route .cuda).reWrite = false
      else gateView a .cuda g = .unitary (.unitary qs (m.stored a)) ∧ (route .cuda).reWrite = true) := by
  have h := (native_explicit_unitary_routes qs.length).2
  dsimp only [arity,Option.elim]
  rw [h]
  by_cases one : qs.length = 1 <;> simp [gateView,one] <;> rfl

theorem committed {a : Arithmetic} {op : Ops} {issue : Issue} {b : Backend}
    {g : Source} {l : Layout} {q : Planes} (s : Shot Plane C)
    (paired : s.reOwner = s.imOwner)
    (ok : launch a op issue b g l s.read.1 = .ok q) :
    let route := nativeRoute b ((arity g).elim .inPlace .unitary)
    let after := commit s route (q,s.classical)
    after.reOwner = after.imOwner ∧ after.classical = s.classical ∧
    ∀ i, words l after.read.1 i = words l (output a op b g l s.read.1) i := by
  obtain ⟨read,owners⟩ := commit_feeds_next_measurement b
    ((arity g).elim .inPlace .unitary) s (q,s.classical) paired
  refine ⟨owners,rfl,?_⟩
  intro i
  rw [read]
  exact congrArg (fun z => words l z i) (handoff ok).2.1

-- Specialize the actual measurement command, including its error branch.
theorem issued_stage (a : Arithmetic) (op : Ops) (issue : Issue) (b : Backend)
    (g : Source) (l : Layout) (s : Shot Plane GpuMixedReplay.Register)
    (ds : List GpuShotDescriptor.Descriptor) (ordinal : Nat) :
    let cmd := GpuMixedReplay.command b (position l) () ds ordinal
      (.gate (arity g) (fun p => launch a op issue b g l (GpuCall.arguments b (arity g) p)))
    stage b s cmd = (launch a op issue b g l s.read.1).map fun q =>
      commit s (nativeRoute b ((arity g).elim .inPlace .unitary)) (q,s.classical) := by
  simp only [GpuCall.same_planes,stage,GpuMixedReplay.command]
  change ((launch a op issue b g l s.read.1).map (fun q => (q,s.classical))).bind _ = _
  cases launch a op issue b g l s.read.1 <;> rfl

open GpuCall
open MeasurementHistory (history Hit)
open MixedSeed (choose cut MeasurementOp)

-- Peel the last gate from the successful prefix supplied by the measurement
-- cut. Earlier measurements (including their collapse) remain in that prefix.
theorem previous {a : Arithmetic} {op : Ops} {issue : Issue} {r : MixedSeed.Request}
    {b : Backend} {s i : Nat} {p q : Planes} {g : Source} {prior : List Hit}
    (pre : List (Instruction Source))
    (path : Path (launch a op issue) r b s i p (pre ++ [(Sum.inl g : Instruction Source)]) q prior) :
    ∃ before, history (position (layout r b s)) p
        (MixedSeed.schedule r b s i (pre.map (GpuCall.lower arity (launch a op issue) b))) = .ok (before,prior) ∧
      launch a op issue b g (layout r b s) before = .ok q := by
  induction pre generalizing i p prior with
  | nil =>
    cases path with
    | gate sent tail => cases tail; exact ⟨_,rfl,sent⟩
  | cons cmd pre ih =>
    cases path with
    | gate sent tail =>
      obtain ⟨before,h,done⟩ := ih tail
      exact ⟨before,by simpa only [List.map_cons,GpuCall.lower,MixedSeed.schedule,history,bind,same_planes,
        sent,Except.bind] using h,done⟩
    | measure m key scale pick tail =>
      obtain ⟨before,h,done⟩ := ih tail
      refine ⟨before,?_,done⟩
      simp only [List.map_cons,GpuCall.lower,MixedSeed.schedule,history,bind,MixedSeed.counter_source,pick,
        Except.bind,h,pure,Except.pure]

theorem before_choice {a : Arithmetic} {op : Ops} {issue : Issue} {r : MixedSeed.Request}
    {b : Backend} {s i : Nat} {p q : Planes} {g : Source} {prior : List Hit}
    (pre : List (Instruction Source)) (m : MeasurementOp) (basis : Nat) (scale : Word → Word)
    (prefixOK : history (position (layout r b s)) p (MixedSeed.schedule r b s i
      ((pre ++ [(Sum.inl g : Instruction Source)]).map (GpuCall.lower arity (launch a op issue) b))) = .ok (q,prior))
    (pick : choose true r (layout r b s) (cut r b s (i+prior.length))
      m q m.d.1 = .ok (basis,scale)) :
    let l := layout r b s
    ∃ before, history (position l) p
        (MixedSeed.schedule r b s i (pre.map (GpuCall.lower arity (launch a op issue) b))) = .ok (before,prior) ∧
      launch a op issue b g l before = .ok q ∧
      choose true r l (cut r b s (i+prior.length)) m (output a op b g l before) m.d.1 =
        .ok (basis,scale) := by
  obtain ⟨before,h,done⟩ := previous pre (GpuCall.reached _ _ _ _ _ _ _ _ _ _ prefixOK)
  exact ⟨before,h,done,by rw [← (handoff done).2.1]; exact pick⟩

-- These are the two consumers of the same stored bits, before mass
-- arithmetic. Neither lane is reconstructed from the rational reference.
theorem narrow_words (l : Layout) (p : Planes) (mag : Word → Nat) (ts : List Nat) (k : Nat) :
    narrowComponents mag p.1 p.2 ts l.n l.stride l.shot k =
      ((List.range (2^l.n)).filter (fun i =>
        MidMeasurement.foldPack (MidMeasurement.sourcePartition i) ts 0 0 == k)).map
        (fun i => (mag (words l p i).1,mag (words l p i).2)) := rfl

theorem wide_words (l : Layout) (p : Planes) (fma : WideProbability.Fma)
    (ts : List Nat) (k : Nat) (valid : l.Admitted ts) (bin : k < 2^ts.length) :
    WideRank.writeBornBin fma p.1 p.2 l.addressBits l.n ts l.shots l.stride
      (l.shot * 2^ts.length + k) = some (WideProbability.foldPairValues fma
        ((WideProbability.conditioned l.n ts k).map (words l p))) :=
  (WideRank.born_store_in_exact_slot fma p.1 p.2 _ _ _ _ _ _ ts valid.1 valid.2.2.2.1
    valid.2.2.2.2 valid.2.1 bin valid.2.2.1).1

#print axioms same_units
#print axioms written
#print axioms exact_gate
#print axioms explicit_route
#print axioms issued_stage
#print axioms handoff
#print axioms committed
#print axioms before_choice
#print axioms narrow_words
#print axioms wide_words
end ShotGate
