import ActualEstimate
import CpuDensityObservable
import Control
import GpuDensityExecution

/-! Conditional CPU refinement on decoded finite coordinates. Input conversion,
ABI, allocations, gate descriptors and each vector kernel's local accuracy are
external contracts. Channel scratch and additions must realize the checked
finite format. Native guard outcomes and the public error translator are
parameters. No claim about unsupported requests, IEEE completeness or devices. -/
namespace CpuDensityEstimateRun

open CpuDensityObservable PythonWeighted
open DensityChannelBound (near gain exactPair conj)
open DensityFactory (Precision InitialPlanes Placement)
open GpuDensityExecution (cmul cstar)
open PreparedCpuRoundoff (components products productsRadius sumRadius laneResult mode)

abbrev Mat := Nat → Nat → Pair

-- Rational complex coordinates, with complex rather than componentwise multiplication.
@[ext] structure Z where
  re : ℚ
  im : ℚ

def pack (x : Pair) : Z := ⟨x.1,x.2⟩
def unpack (x : Z) : Pair := (x.re,x.im)
def star (x : Z) : Z := ⟨x.re,-x.im⟩

instance : Zero Z := ⟨⟨0,0⟩⟩
instance : One Z := ⟨⟨1,0⟩⟩
instance : Add Z := ⟨fun x y => ⟨x.re+y.re,x.im+y.im⟩⟩
instance : Mul Z := ⟨fun x y => pack (cmul (unpack x) (unpack y))⟩

@[simp] theorem zadd (x y : Z) : x + y = Z.mk (x.re+y.re) (x.im+y.im) := rfl
@[simp] theorem zmul (x y : Z) : x * y =
    Z.mk (x.re*y.re-x.im*y.im) (x.re*y.im+x.im*y.re) := rfl
@[simp] theorem zzero : (0 : Z) = Z.mk 0 0 := rfl
@[simp] theorem zone : (1 : Z) = Z.mk 1 0 := rfl

instance : CommSemiring Z where
  nsmul := nsmulRec
  add_assoc := by intros; ext <;> simp <;> ring
  add_comm := by intros; ext <;> simp <;> ring
  add_zero := by intros; ext <;> simp
  zero_add := by intros; ext <;> simp
  mul_assoc := by intros; ext <;> simp <;> ring
  mul_comm := by intros; ext <;> simp <;> ring
  one_mul := by intros; ext <;> simp
  mul_one := by intros; ext <;> simp
  zero_mul := by intros; ext <;> simp
  mul_zero := by intros; ext <;> simp
  left_distrib := by intros; ext <;> simp <;> ring
  right_distrib := by intros; ext <;> simp <;> ring

def liftM (x : Mat) (i j : Nat) := pack (x i j)

theorem dot (xs : List Nat) (k v : Nat → Pair) :
    exactPair xs k v = unpack (Kraus.total xs fun i => pack (k i) * pack (v i)) := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    change ((k i).1*(v i).1 + -((k i).2*(v i).2) + (exactPair xs k v).1,
      (k i).1*(v i).2 + (k i).2*(v i).1 + (exactPair xs k v).2) = _
    rw [ih, ← sub_eq_add_neg]
    rfl

def gateIdeal (d : Nat) (u x : Mat) : Mat :=
  fun i j => unpack (Kraus.branch (List.range d) star (liftM u) (liftM x) i j)

theorem sides (d : Nat) (u x : Mat) (i j : Nat) :
    gateIdeal d u x i j = conj (exactPair (List.range d) (u j) fun c =>
      conj (exactPair (List.range d) (u i) fun r => x r c)) := by
  have add : ∀ a b, star (a+b) = star a + star b := by
    intro a b
    exact Z.ext rfl (neg_add _ _)
  have mul : ∀ a b, star (a*b) = star a * star b := by
    intro a b
    change Z.mk (a.re*b.re-a.im*b.im) (-(a.re*b.im+a.im*b.re)) =
      Z.mk (a.re*b.re- -a.im * -b.im) (a.re * -b.im + -a.im*b.re)
    congr 1 <;> ring
  unfold gateIdeal
  rw [← GpuDensityExecution.gate_conjugations _ _ _ star (by exact Z.ext rfl neg_zero)
    add mul (fun a => Z.ext rfl (neg_neg _))]
  simp only [dot]
  rfl

theorem adjoint (p : Precision) (z : Pair) :
    ActualEstimate.load p z = conj z ∧ ActualEstimate.store p z = conj z := by
  cases p <;> exact ⟨rfl,rfl⟩

theorem first_error (p : Precision) (e replacement : E) :
    ActualEstimate.error p e replacement = e := by cases p <;> rfl

private theorem star_near {a : ℚ} {x y : Pair} (h : near a x y) :
    near a (conj x) (conj y) :=
  ⟨h.1, by change |-x.2 - -y.2| ≤ a; rw [neg_sub_neg, abs_sub_comm]; exact h.2⟩

private theorem pass (d : Nat) (u x y : Nat → Pair) (z : Pair) (ε δ g : ℚ)
    (roundoff : near ε z (exactPair (List.range d) u x))
    (prev : ∀ i < d, near δ (x i) (y i)) (bound : gain (List.range d) u ≤ g) :
    near (ε + g * |δ|) z (exactPair (List.range d) u y) := by
  have diff (b : Bool) := DensityChannelBound.dot_gain (List.range d) b u x y δ
    (fun i hi => prev i (List.mem_range.mp hi))
  have le : gain (List.range d) u * δ ≤ g * |δ| :=
    (mul_le_mul_of_nonneg_left (le_abs_self δ) (DensityChannelBound.gain_nonnegative _ _)).trans
      (mul_le_mul_of_nonneg_right bound (abs_nonneg δ))
  exact ⟨(abs_sub_le _ _ _).trans (add_le_add roundoff.1 ((diff false).trans le)),
    (abs_sub_le _ _ _).trans (add_le_add roundoff.2 ((diff true).trans le))⟩

-- A local index uses the listed order, not sorted physical bit positions.
def slot (qs : List Nat) (x : Nat) :=
  qs.zipIdx.foldl (fun s (q,b) => if x.testBit q then s ||| (1 <<< b) else s) 0

def replaceBits (qs : List Nat) (x a : Nat) :=
  qs.zipIdx.foldl (fun s (q,b) =>
    if s.testBit q = a.testBit b then s else s ^^^ (1 <<< q)) x

-- The admitted gate descriptor supplies its local matrix (including controls)
-- in the listed basis. Non-target bits cannot change in either pass.
structure Gate where
  targets : List Nat
  matrix : Mat
  gainBound : ℚ
  leftError : ℚ
  rightError : ℚ

def Gate.u (g : Gate) : Mat := fun i j =>
  if replaceBits g.targets i (slot g.targets j) = j then
    g.matrix (slot g.targets i) (slot g.targets j)
  else (0,0)

def Gate.radius (g : Gate) (δ : ℚ) :=
  g.rightError + g.gainBound * abs (g.leftError + g.gainBound * |δ|)

-- Each vector call is compared only with U applied to its actual input.
-- The intermediate and the second, pre-store vector are finite decoded planes.
def Gate.Local (g : Gate) (p : Precision) (d : Nat) (src dst : Matrix) : Prop :=
  (∀ i < d, gain (List.range d) (g.u i) ≤ g.gainBound) ∧
  ∃ mid work : Mat, ∀ i < d, ∀ j < d,
    near g.leftError (mid i j)
      (exactPair (List.range d) (g.u i) fun r => src.cell d r j) ∧
    near g.rightError (work i j)
      (exactPair (List.range d) (g.u j) fun c => ActualEstimate.load p (mid i c)) ∧
    dst.cell d i j = ActualEstimate.store p (work i j)

theorem Gate.step (g : Gate) (p : Precision) (d : Nat) (src dst : Matrix) (x : Mat) (δ : ℚ)
    (h : g.Local p d src dst) (old : CellBound src x d δ) :
    CellBound dst (gateIdeal d g.u x) d (g.radius δ) := by
  obtain ⟨bound, mid, work, planes⟩ := h
  intro i hi j hj
  obtain ⟨_, right, store⟩ := planes i hi j hj
  rw [store, (adjoint p _).2, sides]
  apply star_near
  refine pass d (g.u j) (fun c => ActualEstimate.load p (mid i c))
    (fun c => conj (exactPair (List.range d) (g.u i) fun r => x r c))
    (work i j) g.rightError (g.leftError + g.gainBound * |δ|) g.gainBound right ?_ (bound j hj)
  intro c hc
  rw [(adjoint p _).1]
  exact star_near (pass d (g.u i) (fun r => src.cell d r c) (fun r => x r c) (mid i c)
    g.leftError δ g.gainBound (planes i hi c hc).1
    (fun r hr => old r hr c hc) (bound i hi))

abbrev Planes := InitialPlanes ℚ ℚ

def psi : Planes → Nat → Pair
  | .zero, i => if i = 0 then (1,0) else (0,0)
  | .basis k, i => if i = k then (1,0) else (0,0)
  | .f32 re im, i | .f64 re im, i => (re[i]?.getD 0, im[i]?.getD 0)

def outer (s : Planes) : Mat := fun i j => cmul (psi s i) (cstar (psi s j))

def initialized (p : Precision) (s : Planes) (i j : Nat) : Pair :=
  match s with
  | .zero => if i = 0 ∧ j = 0 then (1,0) else (0,0)
  | .basis k => if i = k ∧ j = k then (1,0) else (0,0)
  | .f32 .. | .f64 .. =>
    ActualEstimate.outer p (psi s i).1 (psi s i).2 (psi s j).1 (psi s j).2

theorem initial_outer (p : Precision) (s : Planes) (i j : Nat) :
    outer s i j = initialized p s i j := by
  cases s with
  | zero => by_cases a : i = 0 <;> by_cases b : j = 0 <;>
      simp [outer, initialized, psi, a, b, cmul, cstar]
  | basis k => by_cases a : i = k <;> by_cases b : j = k <;>
      simp [outer, initialized, psi, a, b, cmul, cstar]
  | f32 re im | f64 re im =>
    cases p <;> exact GpuDensityExecution.outer_planes _ _ _ _

theorem initial_cells (p : Precision) (s : Planes) (d : Nat) (src : Matrix) (ε : ℚ)
    (init : ∀ i < d, ∀ j < d, near ε (src.cell d i j) (initialized p s i j)) :
    CellBound src (outer s) d ε := by
  intro i hi j hj
  rw [initial_outer p s i j]
  exact init i hi j hj

structure Channel where
  ops : List Mat
  fmt : GateRoundoff.Format
  K : ℚ
  A : ℚ

abbrev App := Placement Channel
abbrev Event := Gate ⊕ App

namespace Channel
open DensityChannelBound (branchExact dotBudget dotMagnitude addBranches runPair headroom productsBound)

def indices (qs : List Nat) := List.range (2 ^ qs.length)
def left (qs : List Nat) (i : Nat) (k : Mat) := k (slot qs i)
def right (qs : List Nat) (j : Nat) (k : Mat) (c : Nat) := conj (k (slot qs j) c)
def block (qs : List Nat) (i j : Nat) (x : Mat) : Mat :=
  fun a b => x (replaceBits qs i a) (replaceBits qs j b)

-- Entrywise sum of K rho K† with the two spectator strings held independently.
def ideal (ch : Channel) (qs : List Nat) (x : Mat) : Mat := fun i j =>
  branchExact ch.ops fun k => exactPair (indices qs) (right qs j k) fun c =>
    exactPair (indices qs) (left qs i k) fun r => block qs i j x r c

def cost (ch : Channel) (qs : List Nat) (δ : ℚ) (i j : Nat) : ℚ :=
  let is := indices qs
  let u := dotBudget ch.fmt is
  ch.ops.length * ch.fmt.quantum + (ch.ops.map fun k => u + gain is (right qs j k) * u).sum +
    (ch.ops.map fun k => gain is (right qs j k) * gain is (left qs i k)).sum * δ

def maximum (d : Nat) (f : Nat → ℚ) := ((List.range d).map f).foldr max 0

theorem le_maximum (d : Nat) (f : Nat → ℚ) (i : Nat) (hi : i < d) : f i ≤ maximum d f := by
  have h : f i ∈ (List.range d).map f := List.mem_map_of_mem (List.mem_range.mpr hi)
  unfold maximum
  generalize (List.range d).map f = xs at *
  induction xs with
  | nil => contradiction
  | cons x xs ih =>
    rcases List.mem_cons.mp h with h | h
    · rw [h]; exact le_max_left _ _
    · exact (ih h).trans (le_max_right _ _)

def radius (ch : Channel) (qs : List Nat) (d : Nat) (δ : ℚ) :=
  maximum d fun i => maximum d (ch.cost qs δ i)

-- This conditional two-pass bound requires the displayed intermediate
-- roundings. The shared cell kernel sums products directly and its launch
-- or destination commit alone does not establish this numerical premise.
def Local (ch : Channel) (qs : List Nat) (d : Nat) (src dst : Matrix) : Prop :=
  let is := indices qs
  let f := ch.fmt
  let K := ch.K
  let A := ch.A
  0 ≤ K ∧ 0 ≤ A ∧ headroom f is K ∧
  headroom f is (A * dotMagnitude f is K) ∧
  ch.ops.length * dotMagnitude f is (A * dotMagnitude f is K) +
    ch.ops.length * f.quantum ≤ f.radius ∧
  (∀ i < d, ∀ a ∈ is, replaceBits qs i a < d) ∧
  ∀ i < d, ∀ j < d,
    let stored := block qs i j (src.cell d)
    ∃ (scratch : Mat → Nat → Pair) (branches : Mat → Pair),
      (∀ k ∈ ch.ops, ∀ c ∈ is, productsBound is (left qs i k) (fun r => stored r c) K) ∧
      (∀ k ∈ ch.ops, ∀ c ∈ is, |(right qs j k c).1| ≤ A ∧ |(right qs j k c).2| ≤ A) ∧
      (∀ k ∈ ch.ops, ∀ c ∈ is,
        runPair f is (left qs i k) (fun r => stored r c) = some (scratch k c)) ∧
      (∀ k ∈ ch.ops, runPair f is (right qs j k) (scratch k) = some (branches k)) ∧
      addBranches f ch.ops branches = some (dst.cell d i j)

theorem step (ch : Channel) (qs : List Nat) (d : Nat) (src dst : Matrix) (x : Mat) (δ : ℚ)
    (h : ch.Local qs d src dst) (old : CellBound src x d δ) :
    CellBound dst (ch.ideal qs x) d (ch.radius qs d δ) := by
  obtain ⟨hk, ha, roomL, roomR, roomC, inside, cell⟩ := h
  intro i hi j hj
  obtain ⟨scratch, branches, l, r, readL, readR, write⟩ := cell i hi j hj
  obtain ⟨out, done, close⟩ := DensityChannelBound.certified_channel_cell ch.fmt
    (indices qs) ch.ops (left qs i) (right qs j) scratch (block qs i j x)
    (block qs i j (src.cell d)) branches ch.K ch.A δ hk ha
    (fun c hc a ha => old _ (inside i hi a ha) _ (inside j hj c hc))
    l r readL readR roomL roomR roomC
  have eq := Option.some.inj (done.symm.trans write)
  subst out
  have le : ch.cost qs δ i j ≤ ch.radius qs d δ :=
    (le_maximum d (ch.cost qs δ i) j hj).trans
      (le_maximum d (fun a => maximum d (ch.cost qs δ a)) i hi)
  exact ⟨close.1.trans le, close.2.trans le⟩

end Channel

abbrev Word := PauliReduction.Word
abbrev Circuit := Nat × List Gate
abbrev Native := DensityFactory.NativeRequest Circuit Planes Channel Word
abbrev ResultOf (N : Type) := Except N Matrix

structure Cpu (N : Type) where
  start : Native → ResultOf N
  dim : Nat
  vector : Precision → Gate → (Nat → Pair) → Except N (Nat → Pair)
  channel : Precision → App → Matrix → ResultOf N
  replacement : N
  round : ℚ → ℚ
  version : Fin 3
  traceOK : ℚ → Except N Unit
  reserve : Except N Unit
  validate : List ℚ → Except N Unit

variable {N : Type}

-- Increasing column/row order, with the same fallible vector kernel on
-- both passes. A failed call prevents every subsequent invocation.
abbrev Vec := Nat → Pair

def sweep (kernel : Nat → Except N Vec) : Nat → Except N Mat
  | 0 => .ok (fun _ _ => (0,0))
  | d+1 => do
    let prev ← sweep kernel d
    let current ← kernel d
    return fun i => if i = d then current else prev i

theorem swept (kernel : Nat → Except N Vec) (d : Nat) (out : Mat)
    (done : sweep kernel d = .ok out) (i : Nat) (hi : i < d) :
    kernel i = .ok (out i) := by
  induction d generalizing out with
  | zero => omega
  | succ d ih =>
    cases earlier : sweep kernel d with
    | error => simp [sweep, earlier, Bind.bind, Except.bind] at done
    | ok prev =>
      cases now : kernel d <;>
        simp [sweep, earlier, now, Bind.bind, Except.bind, Pure.pure, Except.pure] at done
      subst out
      by_cases h : i = d
      · simp [h,now]
      · simp [h,ih prev earlier (by omega)]

def encode (p : RetainedCpuPauli.Precision) (d : Nat) (x : Mat) : Matrix :=
  let xs := (List.range (d*d)).map fun k => x (k/d) (k%d)
  ⟨p,xs.map Prod.fst,xs.map Prod.snd⟩

theorem encode_cell (p : RetainedCpuPauli.Precision) (d : Nat) (x : Mat)
    (i j : Nat) (hi : i < d) (hj : j < d) : (encode p d x).cell d i j = x i j := by
  have small : i*d+j < d*d := by
    calc
      _ < (i+1)*d := by rw [Nat.succ_mul]; omega
      _ ≤ _ := Nat.mul_le_mul_right _ hi
  obtain ⟨a,b⟩ := GpuDensityExecution.row_major i j d hj
  simp [encode, Matrix.cell, Matrix.atOffset, small, a, b]

def Cpu.gate (cpu : Cpu N) (p : Precision) (g : Gate) (m : Matrix) : Except N Matrix := do
  let d := cpu.dim
  let cols ← sweep (fun j => cpu.vector p g fun i => m.atOffset (ActualEstimate.offset d i j)) d
  let rows ← sweep (fun i => cpu.vector p g fun j => ActualEstimate.load p (cols j i)) d
  return encode m.precision d fun i j => ActualEstimate.store p (rows i j)

def VectorBound (cpu : Cpu N) (p : Precision) (g : Gate) (d : Nat) (ε : ℚ) (v : Vec) :=
  ∀ w, cpu.vector p g v = .ok w → ∀ i < d,
    near ε (w i) (exactPair (List.range d) (g.u i) v)

def Calls (cpu : Cpu N) (p : Precision) (g : Gate) (d : Nat) (m : Matrix) :=
  cpu.dim = d ∧ (∀ i < d, gain (List.range d) (g.u i) ≤ g.gainBound) ∧
  (∀ j < d, VectorBound cpu p g d g.leftError (fun i => m.cell d i j)) ∧
  ∀ cols, sweep (fun j => cpu.vector p g fun i => m.cell d i j) d = .ok cols →
    ∀ i < d, VectorBound cpu p g d g.rightError (fun j => ActualEstimate.load p (cols j i))

theorem gate_calls (cpu : Cpu N) (p : Precision) (g : Gate) (d : Nat) (m next : Matrix)
    (calls : Calls cpu p g d m) (ok : cpu.gate p g m = .ok next) : g.Local p d m next := by
  obtain ⟨size,bound,l,r⟩ := calls
  unfold Cpu.gate at ok
  simp only [show ∀ d i j, m.atOffset (ActualEstimate.offset d i j) = m.cell d i j from
    fun _ _ _ => rfl] at ok
  rw [size] at ok
  cases a : sweep (fun j => cpu.vector p g fun i => m.cell d i j) d with
  | error => simp [a, Bind.bind, Except.bind] at ok
  | ok cols =>
    cases b : sweep (fun i => cpu.vector p g fun j => ActualEstimate.load p (cols j i)) d with
    | error => simp [a,b,Bind.bind,Except.bind] at ok
    | ok rows =>
      simp only [a,b,Bind.bind,Except.bind,Pure.pure,Except.pure,Except.ok.injEq] at ok
      subst next
      refine ⟨bound, fun i j => cols j i, rows, ?_⟩
      intro i hi j hj
      exact ⟨l j hj _ (swept _ _ _ a j hj) i hi,
        r cols a i hi _ (swept _ _ _ b i hi) j hj, encode_cell _ _ _ _ _ hi hj⟩

def applyEvent (cpu : Cpu N) (p : Precision) (m : Matrix) : Event → ResultOf N
  | .inl g => cpu.gate p g m
  | .inr a => cpu.channel p a m

def execute (cpu : Cpu N) (p : Precision) : ResultOf N → List Event → ResultOf N
  | s, [] => s
  | .error e, _ :: _ => .error e
  | .ok m, x :: xs => execute cpu p (applyEvent cpu p m x) xs

def model (d : Nat) (s : Mat × ℚ) : Event → Mat × ℚ
  | .inl g => (gateIdeal d g.u s.1, g.radius s.2)
  | .inr (_,qs,ch) => (ch.ideal qs s.1, ch.radius qs d s.2)

def Shape (p : Precision) (d : Nat) (m : Matrix) :=
  m.re.length = d*d ∧ m.im.length = d*d ∧
  m.precision = match p with | .f32 => .f32 | .f64 => .f64

def Local (cpu : Cpu N) (p : Precision) (d : Nat) (m next : Matrix) : Event → Prop
  | .inl g => Calls cpu p g d m
  | .inr (_,qs,ch) => ch.Local qs d m next

-- Only successful, reached calls require numerical certificates. In particular
-- failure never requires a hypothetical destination or a bound for the suffix.
def Reached (cpu : Cpu N) (p : Precision) (d : Nat) : ResultOf N → List Event → Prop
  | .error _, _ => True
  | .ok m, [] => Shape p d m
  | .ok m, x :: xs => Shape p d m ∧
    (∀ next, applyEvent cpu p m x = .ok next → Local cpu p d m next x) ∧
    Reached cpu p d (applyEvent cpu p m x) xs

theorem propagate (cpu : Cpu N) (p : Precision) (d : Nat) (start : ResultOf N)
    (xs : List Event) (s : Mat × ℚ) (dst : Matrix)
    (init : ∀ m, start = .ok m → CellBound m s.1 d s.2)
    (path : Reached cpu p d start xs) (done : execute cpu p start xs = .ok dst) :
    Shape p d dst ∧ CellBound dst (xs.foldl (model d) s).1 d (xs.foldl (model d) s).2 := by
  induction xs generalizing start s with
  | nil =>
    change start = .ok dst at done
    subst start
    exact ⟨path, init dst rfl⟩
  | cons x xs ih =>
    cases start with
    | error => contradiction
    | ok m =>
      obtain ⟨_, leaf, rest⟩ := path
      refine ih _ (model d s x) ?_ rest done
      intro next h
      have ok := leaf next h
      cases x with
      | inl g => exact g.step p d m next s.1 s.2 (gate_calls cpu p g d m next ok h) (init m rfl)
      | inr a => exact a.2.2.step a.2.1 d m next s.1 s.2 ok (init m rfl)

section Replay
open Aeneas Aeneas.Std Noise.simulator.density

def decode : core.result.Result Unit N × Matrix → ResultOf N
  | (.Err e, _) => .error e
  | (.Ok _, m) => .ok m

-- An error may leave partially written private state. Its contents are never read.
def callback (cpu : Cpu N) (p : Precision) (dead : Matrix → N → Matrix)
    (m : Matrix) (x : Scheduled Gate App) : core.result.Result Unit N × Matrix :=
  let ret := match x with
    | .Gate g => (cpu.gate p g m).mapError (fun e => ActualEstimate.error p e cpu.replacement)
    | .Channel a => (cpu.channel p a m).map fun next => match p with
      | .f32 => NativeCpuKraus.committed32 next
      | .f64 => NativeCpuKraus.committed64 next
  match ret with
  | .ok next => (.Ok (), next)
  | .error e => (.Err e, dead m e)

theorem visited (cpu : Cpu N) (p : Precision) (dead : Matrix → N → Matrix)
    (m : Matrix) (xs : List Event) :
    decode (Schedule.visit (callback cpu p dead) m xs) = execute cpu p (.ok m) xs := by
  induction xs generalizing m with
  | nil => rfl
  | cons x xs ih =>
    have step : callback cpu p dead m (Schedule.event x) =
        match applyEvent cpu p m x with
        | .ok next => (.Ok (), next)
        | .error e => (.Err e, dead m e) := by
      cases x with
      | inl g => cases h : cpu.gate p g m <;>
          simp [callback, Schedule.event, applyEvent, h, Except.mapError, first_error]
      | inr a =>
        cases h : cpu.channel p a m <;> simp [callback, Schedule.event, applyEvent, h, Except.map]
        cases p <;> rfl
    rw [Schedule.visit, step, execute]
    cases applyEvent cpu p m x with
    | error e => cases xs <;> rfl
    | ok next => exact ih next

structure Plan where
  tail : List App
  steps : List (Schedule.GateStep Gate App)

def Plan.events (plan : Plan) := Schedule.source plan.tail plan.steps

def Plan.Matches (plan : Plan) (req : Native) :=
  req.circuit.2 = Schedule.native plan.steps ∧
  req.applications.map (fun a => (a.1,a)) = Schedule.plan 0 plan.tail plan.steps

def Replays (cpu : Cpu N) (req : Native) (plan : Plan)
    (dead : Matrix → N → Matrix) : Prop :=
  ∀ {B : Type} (m : Matrix), cpu.start req = .ok m →
    ∀ (read : core.ops.function.Fn B App Usize)
      (call : core.ops.function.FnMut Matrix (Scheduled Gate App) (core.result.Result Unit N))
      (k : App → Usize) (b : B), (∀ a, read.call b a = .ok (k a)) →
      (∀ s x, call.call_mut s x = .ok (callback cpu req.precision dead s x)) →
      ∀ (gates : Slice Gate) (apps : Slice App), gates.val = req.circuit.2 →
      apps.val = req.applications → (∀ a ∈ apps.val, (k a).val = a.1) →
      try_schedule read call gates apps b m ⦃ out =>
        decode out = execute cpu req.precision (cpu.start req) plan.events ⦄

theorem replay (cpu : Cpu N) (req : Native) (plan : Plan) (matchesPlan : plan.Matches req)
    (dead : Matrix → N → Matrix) : Replays cpu req plan dead := by
  intro B m start read call k b bound leaf gates apps hg ha indices
  rw [start]
  have aligned : apps.val.map (fun a => ((k a).val, a)) = Schedule.plan 0 plan.tail plan.steps := by
    rw [← matchesPlan.2, ← ha]
    exact List.map_congr_left fun a h => by rw [indices a h]
  have h := Schedule.replay read call k b bound (callback cpu req.precision dead) leaf
    gates apps m plan.tail plan.steps (hg.trans matchesPlan.1) aligned
  apply WP.spec_mono h
  intro out eq
  rw [eq]
  exact visited _ _ _ _ _

end Replay

def frame (cpu : Cpu N) (req : Native) (m : Matrix) : Except N DensityFactory.Frame :=
  let d := 2 ^ req.circuit.1
  let t := nativeTrace cpu.round m d
  let ps := req.terms.map (nativePauli cpu.round m d)
  (DensityChannelResult.finish ((cpu.traceOK t).map fun _ => t) false (.ok ())
    (cpu.reserve.bind fun _ => (cpu.validate ps).map fun _ => ps)).map fun v =>
      ⟨none,v.2.2,v.1⟩

def weight (cpu : Cpu N) (missing : E) (ts : Terms) (t : ℚ) (ps : List ℚ) : Except E Pair :=
  match readSlots t ts ps with
  | none => .error missing
  | some vs =>
    let w := ts.map Prod.snd
    .ok (laneResult (mode cpu.version) cpu.round (products cpu.round false w vs),
         laneResult (mode cpu.version) cpu.round (products cpu.round true w vs))

abbrev Hooks X P M E N := DensityFactory.Leaves Circuit X P M Planes Channel Word E N Matrix
abbrev Request X P := DensityFactory.Request Circuit X P Word

-- A plan is the admitted adapter witness for this one native call. Replay
-- above ties both actual slices to it. On failure no private matrix escapes.
def attach (h : Hooks X P M E N) (cpu : Cpu N) (plan : Plan) (dead : Matrix → N → Matrix) :
    Hooks X P M E N :=
  { h with
    cpu := fun req => (cpu.start req).bind fun m =>
      decode (Schedule.visit (callback cpu req.precision dead) m plan.events)
    finish := frame cpu
    weighted := weight cpu h.missing }

def delivered (publicError : N → E) (missing : E) : Except N (Option Pair) →
    Except E DensityFactory.Public
  | .error e => .error (publicError e)
  | .ok none => .error missing
  | .ok (some value) => .ok (.estimate value 0)

def prepared (r : Request X P) (s : Planes) (apps : List App) (limit : Option Nat) : Native :=
  ⟨r.circuit, r.precision, s, apps, false, requestWords r.terms, limit⟩

def Admitted (r : Request X P) (h : Hooks X P M E N) (s : Planes)
    (apps : List App) (limit : Option Nat) : Prop :=
  r.device = .cpu ∧ r.mode = .estimate ∧
  h.quota r = .ok () ∧
  ∃ (lookup : P → M) (owners : List (List Nat × Channel)),
    let rows := DensityFactory.materialized r.placements lookup
    h.materialize r = .ok lookup ∧
    h.prepare r (DensityFactory.initial r.input) rows = .ok (s,limit) ∧
    rows.mapM (fun row => (h.copy row.2.2).map (row.2.1, ·)) = .ok owners ∧
    rows.mapM (fun (b,qs,k) => (h.copy k).map (b,qs, ·)) = .ok apps ∧
    h.validate (DensityFactory.native r s apps limit) = .ok ()

theorem routed (r : Request X P) (h : Hooks X P M E N) (cpu : Cpu N) (plan : Plan)
    (dead : Matrix → N → Matrix) (s : Planes) (apps : List App) (limit : Option Nat)
    (admit : Admitted r h s apps limit) :
    DensityFactory.run r 0 (attach h cpu plan dead) =
      delivered h.publicError h.missing
        (publish cpu.round cpu.version (2^r.circuit.1) r.terms
          (execute cpu r.precision (cpu.start (prepared r s apps limit)) plan.events)
          cpu.traceOK cpu.reserve cpu.validate) := by
  obtain ⟨device, est, quota, lookup, owners, material, prep, copies, ordered, valid⟩ := admit
  rw [DensityFactory.same_call r 0 (attach h cpu plan dead) s lookup owners apps limit
    (.inr est) quota material prep copies ordered valid]
  simp only [device, est, attach, DensityFactory.deliver, visited]
  cases a : cpu.start (⟨r.circuit,r.precision,s,apps,false,
      GpuDensityObservable.askTerms r.terms,limit⟩ : Native) with
  | error e =>
    change cpu.start (prepared r s apps limit) = _ at a
    rw [a]
    cases plan.events <;> rfl
  | ok m =>
    change cpu.start (prepared r s apps limit) = _ at a
    simp only [a, Except.bind]
    cases b : execute cpu r.precision (.ok m) plan.events with
    | error e => rfl
    | ok dst =>
      simp only [frame, publish, requestWords, GpuDensityObservable.askTerms,
        Bind.bind, Pure.pure, Except.bind, Except.pure]
      generalize DensityChannelResult.finish _ _ _ _ = endFrame
      cases endFrame with
      | error => rfl
      | ok v =>
        simp only [Except.map, weight]
        cases readSlots v.1 r.terms v.2.2 <;> rfl

-- Real native slots suffice even for complex coefficients: prove that the
-- imaginary part of each Hermitian word's full complex trace vanishes.
def Hermitian (x : Mat) := ∀ i j, x j i = conj (x i j)

theorem flipSum (is : List Nat) (l r : Nat → Pair) (x y : Mat)
    (dual : ∀ i j, y j i = conj (x i j)) :
    exactPair is (fun a => conj (l a)) (fun b => exactPair is r fun a => y a b) =
    conj (exactPair is (fun a => conj (r a)) (fun b => exactPair is l fun a => x a b)) := by
  have distribute (k v : Nat → Pair) :
      pack (exactPair is k v) = Kraus.total is (fun a => pack (k a) * pack (v a)) := by
    rw [dot]; rfl
  have flip (v : Nat → Z) : star (Kraus.total is v) = Kraus.total is (fun a => star (v a)) :=
    GpuDensityExecution.total_star _ _ star (Z.ext rfl neg_zero)
      (fun _ _ => Z.ext rfl (neg_add _ _))
  have expand (l r : Nat → Pair) (x : Mat) :
      pack (exactPair is (fun a => conj (r a)) (fun b => exactPair is l fun a => x a b)) =
        Kraus.total is (fun b => Kraus.total is fun a =>
          pack (l a) * pack (x a b) * star (pack (r b))) := by
    simp only [distribute]
    apply congrArg (Kraus.total is)
    funext b
    rw [mul_comm, Kraus.total_mul]
    rfl
  have cast (a b : Pair) (e : pack a = star (pack b)) : a = conj b := congrArg unpack e
  apply cast
  rw [expand, expand, flip, Kraus.exchange]
  apply congrArg (Kraus.total is)
  funext a
  rw [flip]
  apply congrArg (Kraus.total is)
  funext b
  rw [dual]
  ext <;> simp [star, pack, conj] <;> ring

theorem gateHermitian (d : Nat) (u x : Mat) (hx : Hermitian x) :
    Hermitian (gateIdeal d u x) := by
  have expand (i j : Nat) : gateIdeal d u x i j =
      exactPair (List.range d) (fun a => conj (u j a))
        (fun c => exactPair (List.range d) (u i) fun r => x r c) := by
    simp only [gateIdeal, Kraus.branch, dot, liftM]
    apply congrArg unpack
    apply congrArg (Kraus.total _)
    funext c
    rw [mul_comm]
    rfl
  intro i j
  rw [expand,expand]
  exact flipSum _ _ _ _ _ hx

theorem channelHermitian (ch : Channel) (qs : List Nat) (x : Mat) (hx : Hermitian x) :
    Hermitian (ch.ideal qs x) := by
  intro i j
  have flip (k : Mat) := flipSum (Channel.indices qs) (Channel.left qs i k)
    (Channel.left qs j k) (Channel.block qs i j x) (Channel.block qs j i x)
    (fun _ _ => hx _ _)
  unfold Channel.ideal Channel.right
  generalize ch.ops = ops
  induction ops with
  | nil => simp [DensityChannelBound.branchExact, conj]
  | cons k ks ih =>
    simp only [DensityChannelBound.branchExact, List.map_cons, List.sum_cons, Channel.left,
      conj, Prod.mk.injEq] at ih ⊢
    have eq := flip k
    simp only [Channel.left, conj] at eq
    rw [eq, ih.1, ih.2, neg_add]
    exact ⟨rfl,rfl⟩

theorem modelHermitian (d : Nat) (s : Planes) (δ : ℚ) (xs : List Event) :
    Hermitian (xs.foldl (model d) (outer s,δ)).1 := by
  have init : Hermitian (outer s) := by
    intro i j
    simp only [outer, cmul, cstar, conj, Prod.mk.injEq]
    constructor <;> ring
  have all (v : Mat × ℚ) (h : Hermitian v.1) : Hermitian (xs.foldl (model d) v).1 := by
    induction xs generalizing v with
    | nil => exact h
    | cons e es ih =>
      apply ih
      cases e with
      | inl g => exact gateHermitian _ _ _ h
      | inr a => exact channelHermitian _ _ _ h
  exact all (outer s,δ) init

def pauli (w : Word) : Mat :=
  GpuDensityObservable.pauliEntry (fun i => (action i w).1) (fun i => (action i w).2)

def traceProduct (d : Nat) (o x : Mat) : Pair :=
  (∑ i ∈ Finset.range d, ∑ j ∈ Finset.range d, (cmul (o i j) (x j i)).1,
   ∑ i ∈ Finset.range d, ∑ j ∈ Finset.range d, (cmul (o i j) (x j i)).2)

theorem real_slot (d : Nat) (w : Word) (x : Mat) (word : Hermitian (pauli w))
    (hx : Hermitian x) : traceProduct d (pauli w) x = (idealPauli x d w,0) := by
  refine Prod.ext rfl ?_
  let f := fun i j => (cmul (pauli w i j) (x j i)).2
  have anti (i j : Nat) : f j i = -f i j := by
    unfold f
    rw [word i j, hx j i]
    simp only [cmul, conj]
    ring
  have neg : (∑ i ∈ Finset.range d, ∑ j ∈ Finset.range d, f i j) =
      -(∑ i ∈ Finset.range d, ∑ j ∈ Finset.range d, f i j) := by
    conv => lhs; rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun j _ => anti i j
  change (∑ i ∈ Finset.range d, ∑ j ∈ Finset.range d, f i j) = 0
  linarith

-- Tr((sum c_w P_w) rho) by complex linearity. Identity uses the raw trace.
def expectation (d : Nat) (ts : Terms) (x : Mat) : Pair :=
  WeightedReduction.reference
    (ts.map fun t => traceProduct d (pauli (t.1.getD [])) x) (ts.map Prod.snd)

def Estimate (cpu : Cpu N) (n : Nat) (ts : Terms) (m : Matrix) (s : Mat × ℚ)
    (out : Except E DensityFactory.Public) : Prop :=
  let weights := ts.map Prod.snd
  let scores := observedScores cpu.round m (2^n) ts
  ∃ value, out = .ok (.estimate value 0) ∧ ∀ part,
    some (components part value) =
      versionedLane cpu.version.val cpu.round (products cpu.round part weights scores) ∧
    |components part value - components part (expectation (2^n) ts s.1)| ≤
      productsRadius cpu.round part weights scores (scoreRadii cpu.round m (2^n) s.2 ts) +
      sumRadius (mode cpu.version) cpu.round (products cpu.round part weights scores)

def guards (cpu : Cpu N) (n : Nat) (ts : Terms) (m : Matrix) : Except N Unit := do
  cpu.traceOK (nativeTrace cpu.round m (2^n))
  cpu.reserve
  cpu.validate ((requestWords ts).map (nativePauli cpu.round m (2^n)))

theorem observed (cpu : Cpu N) (n : Nat) (ts : Terms) (m : Matrix) (s : Mat × ℚ)
    (publicError : N → E) (missing : E)
    (cells : CellBound m s.1 (2^n) s.2) (hx : Hermitian s.1)
    (legal : ∀ w ∈ requestWords ts, ∀ f ∈ w, f.2 < n)
    (words : ∀ t ∈ ts, Hermitian (pauli (t.1.getD [])))
    (zero : cpu.round 0 = 0) (idem : ∀ x, cpu.round (cpu.round x) = cpu.round x) :
    let out := delivered publicError missing
      (publish cpu.round cpu.version (2^n) ts (.ok m) cpu.traceOK cpu.reserve cpu.validate)
    match guards cpu n ts m with
    | .error e => out = .error (publicError e)
    | .ok _ => Estimate cpu n ts m s out := by
  intro out
  unfold guards
  cases ht : cpu.traceOK (nativeTrace cpu.round m (2^n)) with
  | error e => simp [out, publish, DensityChannelResult.finish, ht, Except.map, Bind.bind,
      Except.bind, delivered]
  | ok u =>
    cases u
    cases hr : cpu.reserve with
    | error e => simp [out, publish, DensityChannelResult.finish, ht, hr, Except.map, Bind.bind,
        Except.bind, delivered]
    | ok u =>
      cases u
      cases hv : cpu.validate ((requestWords ts).map (nativePauli cpu.round m (2^n))) with
      | error e => simp [out, publish, DensityChannelResult.finish, ht, hr, hv, Except.map,
          Bind.bind, Except.bind, delivered]
      | ok u =>
        cases u
        obtain ⟨value, eq, acc⟩ := same_matrix_public_value (E := N) cpu.round cpu.version n ts m
          s.1 s.2 cells legal cpu.traceOK cpu.validate ht hv zero idem
        have ref : expectation (2^n) ts s.1 =
            WeightedReduction.reference ((referenceScores s.1 (2^n) ts).map (·,0))
              (ts.map Prod.snd) := by
          unfold expectation referenceScores
          rw [List.map_map]
          exact congrArg (fun a => WeightedReduction.reference a (ts.map Prod.snd))
            (List.map_congr_left fun t h => real_slot _ _ _ (words t h) hx)
        change Estimate cpu n ts m s out
        unfold Estimate
        rw [ref]
        exact ⟨value, by unfold out; rw [hr,eq]; rfl, acc⟩

-- X is the already converted, finite QSV, before native plane borrowing.
def fromInput (x : DensityFactory.Input Planes) : Planes :=
  (DensityFactory.initial x).getD .zero

def InputOK (r : Request Planes P) (s : Planes) : Prop :=
  fromInput r.input = s ∧
  match r.input, s, r.precision with
  | .circuitState, .zero, _ => True
  | .vector _, .f32 re im, .f32 | .vector _, .f64 re im, .f64 =>
    re.length = 2^r.circuit.1 ∧ im.length = 2^r.circuit.1
  | _, _, _ => False

-- A product pair and its final signed addition have three absolute local
-- errors. Negation is exact on finite decoded components.
def ThreeOps (q a b z : ℚ) : Prop :=
  ∃ u v, |u-a| ≤ q ∧ |v-b| ≤ q ∧ |z-(u+v)| ≤ q

theorem three (q a b z : ℚ) (h : ThreeOps q a b z) : |z-(a+b)| ≤ 3*q := by
  obtain ⟨u,v,h₁,h₂,h₃⟩ := h
  rw [abs_le] at *
  constructor <;> linarith

def Init (p : Precision) (s : Planes) (q : ℚ) (d : Nat) (m : Matrix) :=
  ∀ i < d, ∀ j < d,
    let x := psi s i
    let y := psi s j
    let z := m.atOffset (ActualEstimate.offset d i j)
    match s with
    | .zero | .basis _ => z = initialized p s i j
    | .f32 .. | .f64 .. =>
      ThreeOps q (x.1*y.1) (x.2*y.2) z.1 ∧ ThreeOps q (x.2*y.1) (-(x.1*y.2)) z.2

theorem start_bound (p : Precision) (s : Planes) (q : ℚ) (d : Nat) (m : Matrix)
    (nonneg : 0 ≤ q) (h : Init p s q d m) : CellBound m (outer s) d (3*q) := by
  apply initial_cells p
  intro i hi j hj
  have e := h i hi j hj
  cases s with
  | zero | basis =>
    rw [show m.cell d i j = _ from e]
    simp [near]; positivity
  | f32 re im | f64 re im =>
    obtain ⟨a,b⟩ := e
    have sub (u v z : ℚ) (t : ThreeOps q u (-v) z) : |z-(u-v)| ≤ 3*q := by
      rw [sub_eq_add_neg u v]; exact three _ _ _ _ t
    cases p <;> exact ⟨three _ _ _ _ a, sub _ _ _ b⟩

def Outcome (cpu : Cpu N) (publicError : N → E) (n : Nat) (ts : Terms)
    (p : Precision) (s : Mat × ℚ) (out : Except E DensityFactory.Public) : ResultOf N → Prop
  | .error e => out = .error (publicError e)
  | .ok m => Shape p (2^n) m ∧ CellBound m s.1 (2^n) s.2 ∧
    match guards cpu n ts m with
    | .error e => out = .error (publicError e)
    | .ok _ => Estimate cpu n ts m s out

-- The explicit input contracts are local. No successful prefix, final
-- matrix, equality to an ideal execution, or terminal radius is supplied.
theorem public_estimate (r : Request Planes P) (h : Hooks Planes P M E N) (cpu : Cpu N)
    (plan : Plan) (dead : Matrix → N → Matrix) (s : Planes) (apps : List App)
    (limit : Option Nat) (q : ℚ) (nonneg : 0 ≤ q)
    (admit : Admitted r h s apps limit) (input : InputOK r s)
    (aligned : plan.Matches (prepared r s apps limit))
    (initial : ∀ m, cpu.start (prepared r s apps limit) = .ok m →
      Init r.precision s q (2^r.circuit.1) m)
    (path : Reached cpu r.precision (2^r.circuit.1)
      (cpu.start (prepared r s apps limit)) plan.events)
    (legal : ∀ w ∈ requestWords r.terms, ∀ f ∈ w, f.2 < r.circuit.1)
    (words : ∀ t ∈ r.terms, Hermitian (pauli (t.1.getD [])))
    (zero : cpu.round 0 = 0) (idem : ∀ x, cpu.round (cpu.round x) = cpu.round x) :
    let req := prepared r s apps limit
    let ideal := plan.events.foldl (model (2^r.circuit.1)) (outer (fromInput r.input),3*q)
    Replays cpu req plan dead ∧
      Outcome cpu h.publicError r.circuit.1 r.terms r.precision ideal
        (DensityFactory.run r 0 (attach h cpu plan dead))
        (execute cpu req.precision (cpu.start req) plan.events) := by
  refine ⟨replay _ _ _ aligned _, ?_⟩
  rw [input.1]
  rw [routed _ _ _ _ _ _ _ _ admit]
  change Outcome _ _ _ _ _ _ _ (execute cpu r.precision (cpu.start (prepared r s apps limit)) plan.events)
  cases done : execute cpu r.precision (cpu.start (prepared r s apps limit)) plan.events with
  | error e => rfl
  | ok m =>
    obtain ⟨shape,cells⟩ := propagate cpu r.precision (2^r.circuit.1) _ plan.events (outer s,3*q) m
      (fun z h => start_bound _ _ _ _ z nonneg (initial z h)) path done
    exact ⟨shape,cells, observed _ _ _ _ _ _ _ cells (modelHermitian _ _ _ _) legal words zero idem⟩

-- A failed prefix needs no floating-point assumptions, including on earlier
-- successful events. The original error survives arbitrary later events.
theorem public_first_failure (r : Request Planes P) (h : Hooks Planes P M E N) (cpu : Cpu N)
    (plan : Plan) (dead : Matrix → N → Matrix) (s : Planes) (apps : List App)
    (limit : Option Nat) (admit : Admitted r h s apps limit)
    (aligned : plan.Matches (prepared r s apps limit))
    (pre rest : List Event) (split : plan.events = pre ++ rest) (err : N)
    (bad : execute cpu r.precision (cpu.start (prepared r s apps limit)) pre = .error err) :
    Replays cpu (prepared r s apps limit) plan dead ∧
    DensityFactory.run r 0 (attach h cpu plan dead) = .error (h.publicError err) := by
  have stop (xs : List Event) (start : ResultOf N)
      (fail : execute cpu r.precision start xs = .error err) :
      execute cpu r.precision start (xs ++ rest) = .error err := by
    induction xs generalizing start with
    | nil =>
      change start = .error err at fail
      subst start
      cases rest <;> rfl
    | cons x xs ih =>
      cases start with
      | error => exact fail
      | ok m => exact ih (applyEvent cpu r.precision m x) fail
  refine ⟨replay _ _ _ aligned _, ?_⟩
  rw [routed _ _ _ _ _ _ _ _ admit, split, stop _ _ bad]
  rfl

-- Independently consume the public type. A proof only of routing, a
-- caller-provided terminal bound, or a discarded imaginary lane cannot fit.
example (r : Request Planes P) (h : Hooks Planes P M E N) (cpu : Cpu N)
    (plan : Plan) (dead : Matrix → N → Matrix) (s : Planes) (apps : List App)
    (limit : Option Nat) (q : ℚ) (nonneg : 0 ≤ q)
    (admit : Admitted r h s apps limit) (input : InputOK r s)
    (aligned : plan.Matches (prepared r s apps limit))
    (initial : ∀ m, cpu.start (prepared r s apps limit) = .ok m →
      Init r.precision s q (2^r.circuit.1) m)
    (path : Reached cpu r.precision (2^r.circuit.1)
      (cpu.start (prepared r s apps limit)) plan.events)
    (legal : ∀ w ∈ requestWords r.terms, ∀ f ∈ w, f.2 < r.circuit.1)
    (words : ∀ t ∈ r.terms, Hermitian (pauli (t.1.getD [])))
    (zero : cpu.round 0 = 0) (idem : ∀ x, cpu.round (cpu.round x) = cpu.round x) :
    let n := r.circuit.1
    let d := 2^n
    let req := prepared r s apps limit
    let actual := DensityFactory.run r 0 (attach h cpu plan dead)
    let ideal := (Schedule.source plan.tail plan.steps).foldl (model d)
      (outer ((DensityFactory.initial r.input).getD .zero), 3*q)
    Replays cpu req plan dead ∧
    match execute cpu r.precision (cpu.start req) plan.events with
    | .error e => actual = .error (h.publicError e)
    | .ok m =>
      Shape r.precision d m ∧ CellBound m ideal.1 d ideal.2 ∧
      match guards cpu n r.terms m with
      | .error e => actual = .error (h.publicError e)
      | .ok _ =>
        let weights := r.terms.map Prod.snd
        let machine := observedScores cpu.round m d r.terms
        let ref := WeightedReduction.reference
          (r.terms.map fun t => traceProduct d (pauli (t.1.getD [])) ideal.1) weights
        ∃ v, actual = .ok (.estimate v 0) ∧ ∀ part,
          some (components part v) =
            versionedLane cpu.version.val cpu.round (products cpu.round part weights machine) ∧
          |components part v - components part ref| ≤
            productsRadius cpu.round part weights machine (scoreRadii cpu.round m d ideal.2 r.terms) +
            sumRadius (mode cpu.version) cpu.round (products cpu.round part weights machine) := by
  have result := public_estimate r h cpu plan dead s apps limit q nonneg admit input aligned
    initial path legal words zero idem
  refine ⟨result.1, ?_⟩
  have conclusion := result.2
  change Outcome _ _ _ _ _ _ _
    (execute cpu r.precision (cpu.start (prepared r s apps limit)) plan.events) at conclusion
  cases done : execute cpu r.precision (cpu.start (prepared r s apps limit)) plan.events <;>
    rw [done] at conclusion <;> exact conclusion

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for thm in [``public_estimate, ``public_first_failure] do
    let forbidden := (← Lean.collectAxioms thm).filter (fun ax => !allowed.contains ax)
    unless forbidden.isEmpty do
      Lean.throwError m!"{thm}: unexpected axioms {forbidden.toList}"
  Lean.logInfo "CPU density estimate: public endpoints checked"

end CpuDensityEstimateRun
