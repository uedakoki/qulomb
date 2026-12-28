import NumericJoin
import TrajectoryRows

namespace DistributionRows
open DistributionBranch DistributionNoise TrajectoryBatch
open GpuTrajectorySeeded (Word specifiedDraw)
open TrajectoryNormalizationBound (close)
open QuriTrajectoryBridge (Application)

-- A single issued channel. The reference uses the embedded matrix and the
-- same input. The finite write need not satisfy TrajectoryBatch.Local.
theorem issued_bound {n : Nat} {E : Type} (a : Arithmetic) (p : Scalar E)
    (norm : Site → Option Nat → V n ℚ → Except E ℚ) (app : Application ℚ)
    (calls : Actions n ℚ E) (zero bad : E) (site : Site) (v : V n ℚ) (seed : Word)
    (dim : 0 < n) (ws : List ℚ) (j : Fin (DistributionInput.embed (n := n) app).length)
    (k : Nat → Nat → ℚ × ℚ) (m lo hi : ℚ) (root inv cast : ℚ → ℚ)
    (prev : preview p norm (fun _ => app) site v = .ok ws)
    (nonzero : total a (ws.map a.code) ≠ 0)
    (pick : (NativeHost.select (scan a).metal a.round a.mul (ws.map a.code) seed).1 = some j.val)
    (op : app.operators[j.val]? = some k)
    (read : a.backend = .metal → norm site none (scratch p app.targets k v) = .ok m)
    (saved : a.backend = .cuda → ws[j.val]? = some m)
    (scale : p.inverse m = .ok (cast (inv (root m))))
    (bounds : Bracket (TrajectorySpec.mass
      (TrajectorySpec.act (DistributionInput.embed app)[j] v)) lo hi) :
    let ks := DistributionInput.embed (n := n) app
    let ideal := TrajectorySpec.act ks[j] v
    let actions := issued a p norm (fun _ => app) calls bad
    let run := execute (DistributionBranch.bind a actions zero bad) (device a) (.inr ks) ((site,v),seed)
    run.1 = .ok () ∧ run.2.2 = (specifiedDraw seed).2 ∧
      ∀ i : Fin n, let out := run.2.1.2 i
        NativeTrajectory.normalize n i p.mul (cast (inv (root m)))
          (extend (scratch p app.targets k v)) = some (i.val,out) ∧
        ∀ (K : Type) [Field K] [LinearOrder K] [IsStrictOrderedRing K] (t : K),
          0 < t → ((TrajectorySpec.mass ideal : ℚ) : K)*t^2 = 1 →
          close (↑(error out (ideal i) lo hi) : K) (↑out.1,↑out.2)
            (↑(ideal i).1*t,↑(ideal i).2*t) := by
  intro ks ideal actions run
  let u := scratch p app.targets k v
  let s := cast (inv (root m))
  have measured : weight a norm bad site u ws j.val = .ok m := by
    unfold weight
    cases hb : a.backend with
    | metal => exact read hb
    | cuda => simp [saved hb]
  have den : NativeHost.denominator a.backend (fun i => ws[i]?.getD 0) j.val m = m := by
    cases hb : a.backend with
    | metal => rfl
    | cuda => simp [NativeHost.denominator,saved hb]
  have collapse : actions.collapse site (ks[j.val]'j.isLt) v ws j.val = .ok (scaled p u s) := by
    unfold u at measured ⊢
    simp only [actions,issued,op,Bind.bind,Except.bind]
    rw [measured]
    simp [scale,s,pure,Except.pure]
  have h := branch a actions zero bad site ks v seed
  have hp : actions.preview site ks v = .ok ws := prev
  have valid : j.val < ks.length := j.isLt
  simp only [hp,nonzero,↓reduceIte,pick,valid,collapse] at h
  have metal : (match a.backend with | .metal => true | .cuda => false) = (scan a).metal := by
    unfold scan
    cases a.backend <;> rfl
  rw [← metal] at pick h
  have cert (i : Fin n) := (channel a.backend seed ws a.code a.round a.mul root inv cast
    p.mul (fun _ => m) n i i.isLt (fun _ => extend u) (fun _ => ideal i)
    (fun _ => TrajectorySpec.mass ideal)).2 j.val pick
  refine ⟨h.2.1,h.1.trans (cert ⟨0,dim⟩).1,?_⟩
  intro i out
  obtain ⟨cell,store,estimate⟩ := (cert i).2.1 lo hi bounds
  simp only [NativeHost.normalize,den] at store
  have same : out = cell := by
    unfold out run
    rw [h.2.2]
    simp only [scaled,s,store,Option.getD_some]
  rw [same]
  exact ⟨store,estimate⟩

#print axioms issued_bound
end DistributionRows

namespace DistributionRows.Regression
open DistributionBranch DistributionNoise TrajectoryBatch
open GpuTrajectorySeeded (Word specifiedDraw)
open QuriTrajectoryBridge (Application)

def projector (j r c : Nat) : ℚ × ℚ := if r = j ∧ c = j then (1,0) else (0,0)
def app : Application ℚ := ⟨0,[0],[projector 0,projector 1]⟩
def ks := DistributionInput.embed (n := 2) app
def input : V 2 ℚ := fun _ => (1/2,1/2)
def ideal (j : Fin 2) := TrajectorySpec.act (ks[j.val]'(by exact j.isLt)) input
def norm (_ : Site) (_ : Option Nat) (v : V 2 ℚ) : Except Unit ℚ := .ok (TrajectorySpec.mass v)
def arithmetic (b : GpuTrajectorySeeded.Backend) : Arithmetic :=
  ⟨b,id,(fun tick total => tick * total / 2^53),fun x => (4*x).num.toNat⟩

-- Local binary64 sqrt and reciprocal, then a binary32 scale. The ports
-- describe just the operands reached here, not a general rounding theorem.
def root (x : ℚ) : ℚ := if x = 1/2 then 6369051672525773/9007199254740992 else 0
def reciprocal (x : ℚ) : ℚ :=
  if x = 6369051672525773/9007199254740992 then 1592262918131443/1125899906842624 else 0
def narrow (x : ℚ) : ℚ :=
  if x = 1592262918131443/1125899906842624 then 11863283/8388608 else 0
def inverse (x : ℚ) : ℚ := narrow (reciprocal (root x))
def scalar : Scalar Unit := ⟨(· + ·),(· - ·),(· * ·),fun x => .ok (inverse x)⟩

theorem half_mass (j : Fin 2) : TrajectorySpec.mass (ideal j) = 1/2 := by
  have cases : j = 0 ∨ j = 1 := by omega
  rcases cases with rfl|rfl <;> decide +kernel

theorem half_not_rat_square (q : Rat) : (1:Rat)/2 ≠ q^2 := by
  intro eq
  have h := congrArg Rat.den eq
  rw [Rat.den_pow] at h
  have hd : ((1:Rat)/2).den = 2 := by decide +kernel
  rw [hd] at h
  have lo : q.den ≥ 2 := by
    by_cases enough : q.den ≥ 2
    · exact enough
    have few : q.den = 0 ∨ q.den = 1 := by omega
    rcases few with a | a <;> simp [a] at h
  have hi := Nat.mul_le_mul lo lo
  rw [Nat.pow_two] at h
  omega

def seed (j : Fin 2) : Word := if j = 0 then 0 else 2

def run (calls : Actions 2 ℚ Unit) (b : GpuTrajectorySeeded.Backend) (j : Fin 2) :=
  let a := arithmetic b
  let actions := issued a scalar norm (fun _ => app) calls ()
  execute (DistributionBranch.bind a actions () ()) (device a) (.inr ks) ((⟨0,0⟩,input),seed j)

-- Both seeds select their respective projectors on both backends. The
-- rational error bound holds unconditionally, even before interpreting
-- the ideal scale in an extension field.
theorem half (calls : Actions 2 ℚ Unit) (b : GpuTrajectorySeeded.Backend) (j : Fin 2) :
    let result := run calls b j
    result.1 = .ok () ∧ result.2.2 = (specifiedDraw (seed j)).2 ∧
      ∀ i : Fin 2, let out := result.2.1.2 i
        out = (if i = j then (11863283/16777216,11863283/16777216) else (0,0)) ∧
        error out (ideal j i) (14142135/10000000) (14142136/10000000) ≤ 1/10000000 ∧
        ∀ (K : Type) [Field K] [LinearOrder K] [IsStrictOrderedRing K] (t : K),
          0 < t → (1/2 : K)*t^2 = 1 →
          TrajectoryNormalizationBound.close (1/10000000 : K) (↑out.1,↑out.2)
            (↑(ideal j i).1*t,↑(ideal j i).2*t) := by
  intro result
  have cases : j = 0 ∨ j = 1 := by omega
  have bounds : Bracket (TrajectorySpec.mass (ideal j)) (14142135/10000000) (14142136/10000000) := by
    rw [half_mass]
    constructor <;> decide +kernel
  have proof := issued_bound (arithmetic b) scalar norm app calls () () ⟨0,0⟩ input
    (seed j) (by decide) [1/2,1/2] ⟨j.val,j.isLt⟩ (projector j.val)
    (1/2) _ _ root reciprocal narrow (by decide +kernel)
    (by cases b <;> decide +kernel)
    (by cases b <;> rcases cases with rfl|rfl <;> decide +kernel)
    (by rcases cases with rfl|rfl <;> rfl)
    (by intro _; rcases cases with rfl|rfl <;> decide +kernel)
    (by intro _; rcases cases with rfl|rfl <;> decide +kernel) rfl bounds
  refine ⟨proof.1,proof.2.1,?_⟩
  intro i out
  obtain ⟨store,estimate⟩ := proof.2.2 i
  have cell : out = (if i = j then (11863283/16777216,11863283/16777216) else (0,0)) := by
    have eq : NativeTrajectory.normalize 2 i scalar.mul (inverse (1/2))
        (extend (scratch scalar app.targets (projector j.val) input)) =
        some (i.val,if i = j then (11863283/16777216,11863283/16777216) else (0,0)) := by
      have rows : i = 0 ∨ i = 1 := by omega
      rcases cases with rfl|rfl <;> rcases rows with rfl|rfl <;> decide +kernel
    exact (Prod.mk.inj (Option.some.inj (store.symm.trans eq))).2
  have small : error out (ideal j i) (14142135/10000000) (14142136/10000000) ≤ 1/10000000 := by
    rw [cell]
    have rows : i = 0 ∨ i = 1 := by omega
    rcases cases with rfl|rfl <;> rcases rows with rfl|rfl <;> decide +kernel
  refine ⟨cell,small,?_⟩
  intro K _ _ _ t pos unit
  have mass : ((TrajectorySpec.mass (ideal j) : ℚ) : K) * t^2 = 1 := by
    rw [half_mass]
    simpa using unit
  have h := estimate K t pos mass
  have e : (↑(error out (ideal j i) (14142135/10000000) (14142136/10000000)) : K) ≤ 1/10000000 := by
    simpa using (Rat.cast_le (K := K)).mpr small
  exact ⟨h.1.trans e,h.2.trans e⟩

-- The original residual estimate is still exact at mass 1/4.
theorem quarter :
    ∃ out, NativeHost.normalize (fun _ => 1/2) (fun x => 1/x) id (· * ·) .cuda
      (fun _ => (1/4 : ℚ)) 0 0 1 0 (fun _ => (1/2,0)) = some (0,out) ∧
      TrajectoryNormalizationBound.close 0 out (1,0) := by
  have law := channel .cuda 0 [1/4] (arithmetic .cuda).code id (arithmetic .cuda).mul
    (fun _ => 1/2) (fun x => 1/x) id (· * ·) (fun _ => 0) 1 0 (by decide)
    (fun _ _ => (1/2,0)) (fun _ => (1/2,0)) (fun _ => 1/4)
  obtain ⟨out,write,estimate⟩ := (law.2 0 (by decide +kernel)).2.2
    (1/2) (1/2) (1/2) 0 0 (1/2) (by decide +kernel) le_rfl le_rfl
    (by decide +kernel) (by decide +kernel) (by constructor <;> decide +kernel)
    (by constructor <;> decide +kernel)
  refine ⟨out,write,?_⟩
  norm_num [HostNorm.charge,HostNorm.residual,HostNorm.raw] at estimate
  exact estimate

theorem empty (metal : Bool) (w : Word) :
    NativeHost.select metal id (arithmetic .cuda).mul [0,0] w = (none,w) := by
  cases metal <;> rfl

-- The second preview differs from both the first and the remeasurement.
theorem asymmetric :
    let ws : List ℚ := [1/4,3/4]
    let site := Site.mk 0 0
    let u : V 2 ℚ := fun _ => (1/2,1/2)
    (NativeHost.select false id (arithmetic .cuda).mul (ws.map (arithmetic .cuda).code) 2).1 =
      some 1 ∧
    weight (arithmetic .cuda) norm () site u ws 1 = .ok (3/4) ∧
    weight (arithmetic .metal) norm () site u ws 1 = .ok 1 := by
  decide +kernel

#print axioms half_not_rat_square
#print axioms half
#print axioms quarter
#print axioms empty
#print axioms asymmetric
end DistributionRows.Regression
