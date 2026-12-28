import NativeHost
import CpuRoundoff
import FloatSourceLink
import NativeCpuKrausWeight
import NativeCpuTrajectory
import Cpu
import MidSamplingLaw

namespace HostTotal
open Accumulation MeasurementRoundoff MidFloat

-- Convert an absolute leaf or dot-product bound to the integer units
-- used by the extracted accumulator. A Z parity sign preserves the bound.
theorem contribution {u x y err : ℚ} {a b e : Int} (pos : 0 < u)
    (stored : x = a*u) (ideal : y = b*u) (close : |x-y| ≤ err)
    (room : err ≤ e*u) (negate : Bool) :
    within (if negate then -a else a) (if negate then -b else b) e := by
  have bound := close.trans room
  rw [stored,ideal,← sub_mul,abs_mul,abs_of_pos pos] at bound
  have scaled := abs_le.mp (le_of_mul_le_mul_right bound pos)
  have low : -e ≤ a-b := by exact_mod_cast scaled.1
  have high : a-b ≤ e := by exact_mod_cast scaled.2
  unfold within
  split <;> omega

-- Integer units may be as fine as needed. Each reached operand uses its
-- own spacing, including subnormals. Exact inputs pay zero.
def radius (spacing : Int → Int) (x : Int) := (spacing x).toNat / 2

def Nearest (r spacing : Int → Int) (x : Int) : Prop :=
  (spacing x = 0 ∧ r x = x) ∨
  (0 < spacing x ∧ ∀ j, x - spacing x ≤ j * spacing x → j * spacing x ≤ x + spacing x →
    (r x - x).natAbs ≤ (j * spacing x - x).natAbs)

theorem local_error {r spacing x} (near : Nearest r spacing x) :
    within (r x) x (radius spacing x) := by
  unfold within radius
  rcases near with ⟨_,eq⟩ | ⟨pos,h⟩
  · omega
  · have := DyadicEnvelope.halfSpacing pos h
    omega

-- The first add's error cancels in Neumaier's correction. Only its
-- finiteness and the actual residual operands are needed here.
def checked (r spacing : Int → Int) : List Contribution → Sum → Prop
  | [], s => Nearest r spacing (s.main+s.correction)
  | p :: ps, s =>
    let (_,a,b,c) := operands r s p
    within p.stored p.exact p.weightRadius ∧
    (Nearest r spacing a ∧ (radius spacing a : Int) ≤ p.residualRadius) ∧
    (Nearest r spacing b ∧ (radius spacing b : Int) ≤ p.correctionRadius) ∧
    (Nearest r spacing c ∧ (radius spacing c : Int) ≤ p.additionRadius) ∧
    checked r spacing ps (sourceStep r s p)

private theorem trace {r spacing} (ps : List Contribution) (s : Sum)
    (ok : checked r spacing ps s) :
    traceBound r ps s ∧
    let out := ps.foldl (sourceStep r) s
    Nearest r spacing (out.main+out.correction) := by
  induction ps generalizing s with
  | nil => exact ⟨trivial,ok⟩
  | cons p ps ih =>
    obtain ⟨weight,⟨a,ea⟩,⟨b,eb⟩,⟨c,ec⟩,tail⟩ := ok
    obtain ⟨rest,finish⟩ := ih _ tail
    rw [sourceStep_eq] at rest
    refine ⟨⟨⟨weight,?_,?_,?_⟩,rest⟩,finish⟩
    all_goals
      have ha := local_error a
      have hb := local_error b
      have hc := local_error c
      unfold within at *
      omega

def cost (r spacing : Int → Int) (ps : List Contribution) :=
  let out := ps.foldl (sourceStep r) ⟨0,0⟩
  errorTotal ps + radius spacing (out.main + out.correction)

theorem compensated {r spacing} (ps : List Contribution)
    (ok : checked r spacing ps ⟨0,0⟩) :
    within (NativeCpuKrausWeight.reduce r ps) (exactTotal ps) (cost r spacing ps) := by
  obtain ⟨bounds,finish⟩ := trace ps _ ok
  exact generated_finish_error r ps bounds _ (local_error finish)

-- Metal channel totals and CPU marginal bins use plain addition.
-- Keep the order of the entries contributing to the same destination.
def plainCost (r spacing : Int → Int) : List Contribution → Int → Nat
  | [], _ => 0
  | p :: ps, s => (p.stored-p.exact).natAbs + radius spacing (s+p.stored) +
      plainCost r spacing ps (r (s+p.stored))

def plainChecks (r spacing : Int → Int) : List Contribution → Int → Prop
  | [], _ => True
  | p :: ps, s => Nearest r spacing (s+p.stored) ∧ plainChecks r spacing ps (r (s+p.stored))

theorem plain {r spacing} (ps : List Contribution) (s : Int) (ok : plainChecks r spacing ps s) :
    within (ps.foldl (fun a p => r (a+p.stored)) s)
      (s + exactTotal ps) (plainCost r spacing ps s) := by
  induction ps generalizing s with
  | nil => simp [within,plainCost,exactTotal]
  | cons p ps ih =>
    have a := local_error ok.1
    have tail := ih _ ok.2
    simp only [plainCost,List.foldl_cons,exactTotal,List.map_cons,List.sum_cons,within] at *
    omega

-- Both accumulation orders feed the same rounded q/d times total.
theorem threshold {q d s e : Nat} {a err : Int} (bound : within a ↑(d*s) err)
    (room : err < ↑(d*s)) (range : q < d) (mul : Nat → Nat → Nat)
    (product : distance (d * mul q a.toNat) (q*a.toNat) ≤ d*e) :
    0 < a ∧ distance (mul q a.toNat) (q*s) ≤ e + err.toNat := by
  unfold within at bound
  have close : distance a.toNat (d*s) ≤ err.toNat := by
    unfold distance
    omega
  refine ⟨by omega, ?_⟩
  have h := MidSamplingLaw.threshold_error (q := q) (eDraw := 0) (Nat.le_of_lt range)
      (by simp [distance]) close product
  apply (Nat.le_of_mul_le_mul_left _ (show 0 < d by omega))
  simp only [distance,Nat.mul_add,Nat.mul_sub]
  rw [Nat.mul_left_comm q d s, Nat.zero_mul, Nat.add_zero] at h
  unfold distance at h
  exact h

theorem metalStart {r spacing} (ps : List Contribution) (ok : plainChecks r spacing ps 0)
    {q d s e : Nat} (sum : exactTotal ps = ↑(d*s)) (room : (plainCost r spacing ps 0 : Int) < exactTotal ps)
    (range : q < d) (mul : Nat → Nat → Nat)
    (product : let a := (ps.foldl (fun a p => r (a+p.stored)) 0).toNat
      distance (d * mul q a) (q*a) ≤ d*e) :
    let a := ps.foldl (fun a p => r (a+p.stored)) 0
    0 < a ∧ distance (mul q a.toNat) (q*s) ≤ e + plainCost r spacing ps 0 := by
  have h := plain ps 0 ok
  rw [zero_add,sum] at h
  rw [sum] at room
  simpa only [Int.toNat_natCast] using threshold h room range mul product

-- Use the same rounded total in the product and in the admission test.
theorem start {r spacing} (ps : List Contribution) (ok : checked r spacing ps ⟨0,0⟩)
    {q d s e : Nat} (sum : exactTotal ps = ↑(d*s)) (room : cost r spacing ps < exactTotal ps)
    (range : q < d) (mul : Nat → Nat → Nat)
    (product : let a := (NativeCpuKrausWeight.reduce r ps).toNat
      distance (d * mul q a) (q*a) ≤ d*e) :
    let a := NativeCpuKrausWeight.reduce r ps
    0 < a ∧ distance (NativeCpuTrajectory.branchThreshold
      (fun _ => a.toNat) mul q (ps.map (fun p => p.stored.toNat))) (q*s) ≤
      e + (cost r spacing ps).toNat := by
  have bound := compensated ps ok
  rw [sum] at bound room
  exact threshold bound room range mul product

#print axioms metalStart
#print axioms contribution
#print axioms compensated
#print axioms plain
#print axioms start
-- Each pair contains the exact two products in a common dyadic unit.
-- For probability and Z these are the widened squares. For Pauli they
-- are target.re * transformed.re and target.im * transformed.im.
def dotRow (r : Int → Int) (products : Int × Int) (negative : Bool) : Contribution :=
  let (x,y) := products
  let z := r x + r y
  ⟨if negative then -(x+y) else x+y, if negative then -r z else r z,
   (r x-x).natAbs + (r y-y).natAbs + ((r z-z).natAbs : Int),0,0,0⟩

private theorem leafResidual (r : Int → Int) (p : Int × Int) (neg : Bool) :
    let row := dotRow r p neg
    within row.stored row.exact row.weightRadius := by
  cases neg <;> simp only [dotRow,within,Bool.false_eq_true,↓reduceIte] <;> omega

theorem marginal (r spacing : Int → Int) (dst : Nat → Nat)
    (state : Nat → Int × Int) (len key : Nat) :
    let squares := fun i => NativeHost.products (state i) (state i)
    let row := fun i => dotRow r (squares i) false
    let ps := ((List.range len).filter (fun i => dst i == key)).map row
    plainChecks r spacing ps 0 →
    within (NativeHost.gather r dst (fun i => NativeHost.value r (squares i) false) len key)
      (exactTotal ps) (plainCost r spacing ps 0) := by
  intro squares row ps ok
  change within (NativeHost.gather r dst (fun i => (row i).stored) len key) _ _
  simpa only [NativeHost.gather, ps, List.foldl_map, zero_add] using plain ps 0 ok

-- Attach the three actual correction residuals without changing the
-- stored value fed to sourceStep. The main sum cancels in step_error.
private def charge (r : Int → Int) (s : Sum) (p : Contribution) :=
  let (_,a,b,c) := operands r s p
  { p with residualRadius := (r a-a).natAbs, correctionRadius := (r b-b).natAbs,
           additionRadius := (r c-c).natAbs }

def traceCost (r : Int → Int) (row : Nat → Contribution) : List Nat → Sum → Int
  | [], s => (sourceFinish r s - (s.main+s.correction)).natAbs
  | i::is, s => (charge r s (row i)).radius + traceCost r row is (sourceStep r s (row i))

private theorem residualBound (x y : Int) : within x y (x-y).natAbs := by
  unfold within
  omega

-- For Z both arguments are the same state. For general Pauli use the
-- target and the phase-transformed source at each source index.
theorem expectation (kind : NativeHost.Kind) (r : Int → Int)
    (target transformed : Nat → Int × Int) (odd : Nat → Bool) (len : Nat) :
    let negative := match kind with | .pauli => fun _ => false | _ => odd
    let rhs := match kind with | .pauli => transformed | _ => target
    let products := fun i => NativeHost.products (target i) (rhs i)
    let row := fun i => dotRow r (products i) (negative i)
    within (NativeHost.expectation kind r (fun i => NativeHost.value r (products i) (negative i)) len)
      (exactTotal ((List.range len).map row)) (traceCost r row (List.range len) ⟨0,0⟩) := by
  intro negative rhs products row
  change within (NativeHost.expectation kind r (fun i => (row i).stored) len) _ _
  have order : NativeHost.basis kind len = List.range len := by cases kind <;> rfl
  unfold NativeHost.expectation
  rw [order]
  suffices aux : ∀ (is : List Nat) (s : Sum),
      within (sourceFinish r (is.foldl (fun a i =>
        sourceStep r a ⟨0,(row i).stored,0,0,0,0⟩) s))
        (s.main+s.correction+exactTotal (is.map row)) (traceCost r row is s) by
    simpa using aux (List.range len) ⟨0,0⟩
  intro is s
  induction is generalizing s with
  | nil => simp only [traceCost,List.foldl_nil,exactTotal,List.map_nil,List.sum_nil,add_zero]
           exact residualBound _ _
  | cons i is ih =>
    have weight : within (row i).stored (row i).exact (row i).weightRadius :=
      leafResidual r (products i) (negative i)
    have one := step_error r s (charge r s (row i)) (by
      exact ⟨weight,residualBound _ _,residualBound _ _,residualBound _ _⟩)
    rw [← sourceStep_eq] at one
    have same : sourceStep r s (charge r s (row i)) = sourceStep r s (row i) := rfl
    rw [same] at one
    have tail := ih (sourceStep r s (row i))
    have erase : sourceStep r s ⟨0,(row i).stored,0,0,0,0⟩ = sourceStep r s (row i) := rfl
    have ideal : (charge r s (row i)).exact = (row i).exact := rfl
    rw [ideal] at one
    rw [List.foldl_cons,erase]
    simp only [within,exactTotal,List.map_cons,List.sum_cons,traceCost] at one tail ⊢
    omega

#print axioms marginal
#print axioms expectation
end HostTotal
