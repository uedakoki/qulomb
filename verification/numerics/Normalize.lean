import NativeHost
import TrajectoryNormalizationBound
import NativeCpuTrajectory

namespace HostNorm
open TrajectoryNormalizationBound
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

-- rootFirst holds for trajectory and for tiny measurement norms at either precision.
-- cast is identity on CPU, f64 -> f32 for a GPU host scale.
def raw (root inv : F → F) (rootFirst : Bool) (m : F) :=
  if rootFirst then inv (root m) else root (inv m)

def residual (root inv : F → F) (rootFirst : Bool) (m q : F) :=
  let s := raw root inv rootFirst m
  if rootFirst then |s| * |q-root m| + |s*root m-1|
  else |q^2| * |s^2-inv m| + |inv m*m-1|

theorem scale (root inv cast : F → F) (rootFirst : Bool) {m q : F}
    (mass : m = q^2) (pos : 0 < q)
    (nonneg : rootFirst = false → 0 ≤ root (inv m)) :
    let s := raw root inv rootFirst m
    |cast s-1/q| ≤ |cast s-s| + residual root inv rootFirst m q / q := by
  intro s
  have bound : |s*q-1| ≤ residual root inv rootFirst m q := by
    unfold residual
    change _ ≤ if rootFirst then |s| * |q-root m| + |s*root m-1|
      else |q^2| * |s^2-inv m| + |inv m*m-1|
    split
    · rw [show s*q-1 = s*(q-root m)+(s*root m-1) by ring, ← abs_mul]
      exact abs_add_le ..
    · rename_i h
      have hn : 0 ≤ s := by simp [s,raw,h,nonneg (by simp [h])]
      have one : 1 ≤ |s*q+1| :=
        le_trans (le_add_of_nonneg_left (mul_nonneg hn pos.le)) (le_abs_self _)
      apply (le_mul_of_one_le_right (abs_nonneg (s*q-1)) one).trans
      rw [← abs_mul, ← abs_mul, show (s*q-1)*(s*q+1) =
        q^2*(s^2-inv m)+(inv m*m-1) by rw [mass]; ring]
      exact abs_add_le ..
  rw [show cast s-1/q = (cast s-s)+(s-1/q) by ring]
  apply (abs_add_le ..).trans
  apply add_le_add le_rfl
  rw [le_div_iff₀ pos, show |s-1/q| * q = |(s-1/q)*q| by rw [abs_mul,abs_of_pos pos]]
  rw [sub_mul, one_div, inv_mul_cancel₀ pos.ne']
  exact bound

-- mul rounds at the execution precision. store rounds again only for
-- CPU single precision, where the product itself was evaluated in f64.
def charge (mul : F → F → F) (store : F → F) (s x : F) :=
  |store (mul x s)-mul x s| + |mul x s-x*s|

theorem lanes (mul : F → F → F) (store : F → F) (actual ideal : Cell F)
    {p q floor s δ h a mag : F} (positive : 0 < floor) (pf : floor ≤ p) (qf : floor ≤ q)
    (mass : |p^2-q^2| ≤ δ) (host : |s-1/q| ≤ h)
    (action : close a actual ideal) (fits : |ideal.1| ≤ mag ∧ |ideal.2| ≤ mag) :
    close (max (charge mul store s actual.1) (charge mul store s actual.2) +
      (h+1/floor)*a + mag*(h+δ/(2*floor^3)))
      (NativeCpuTrajectory.lanes (fun x y => store (mul x y)) s actual)
      (ideal.1*(1/p),ideal.2*(1/p)) := by
  have localBound (x : F) : |store (mul x s)-x*s| ≤ charge mul store s x :=
    abs_sub_le _ (mul x s) _
  obtain ⟨out,eq,bound⟩ := native_lane_error 1 0 (by decide)
    (fun x y => store (mul x y)) (fun _ => actual) ideal positive pf qf mass host action fits
    ((localBound actual.1).trans (le_max_left _ (charge mul store s actual.2)))
    ((localBound actual.2).trans (le_max_right _ _))
  simp [NativeTrajectory.normalize] at eq
  subst out
  exact bound

#print axioms scale
#print axioms lanes
-- Eliminate the free scale premise for both CPU orders. The represented
-- mass is the argument of the operations, not the ideal denominator.
theorem applied (root inv cast : F → F) (first : Bool) (m : F)
    (mul : F → F → F) (store : F → F) (actual ideal : Cell F)
    {p q floor δ a mag : F} (positive : 0 < floor) (pf : floor ≤ p) (qf : floor ≤ q)
    (represented : m = q^2) (mass : |p^2-m| ≤ δ)
    (nonneg : first = false → 0 ≤ root (inv m))
    (action : close a actual ideal) (fits : |ideal.1| ≤ mag ∧ |ideal.2| ≤ mag) :
    let t := raw root inv first m
    let s := cast t
    let h := |s-t| + residual root inv first m q / q
    close (max (charge mul store s actual.1) (charge mul store s actual.2) +
      (h+1/floor)*a + mag*(h+δ/(2*floor^3)))
      (NativeCpuTrajectory.lanes (fun x y => store (mul x y)) s actual)
      (ideal.1*(1/p),ideal.2*(1/p)) := by
  rw [represented] at mass
  exact lanes mul store actual ideal positive pf qf mass
    (scale root inv cast first represented (positive.trans_le qf) nonneg) action fits

-- CUDA selects the preview at the chosen index. Metal remeasures scratch.
-- Both planes receive the same f32 scale in the extracted kernel.
theorem device (root inv cast : F → F) (mul : F → F → F)
    (backend : GpuTrajectorySeeded.Backend) (preview : Nat → F) (selected : Nat)
    (remeasured : F) (len i : Nat) (active : i < len) (scratch : Nat → Cell F) (ideal : Cell F)
    {p q floor δ a mag : F} (positive : 0 < floor) (pf : floor ≤ p) (qf : floor ≤ q)
    (represented : (match backend with
      | .metal => remeasured | .cuda => preview selected) = q^2)
    (mass : |p^2-q^2| ≤ δ) (action : close a (scratch i) ideal)
    (fits : |ideal.1| ≤ mag ∧ |ideal.2| ≤ mag) :
    let t := inv (root (q^2))
    let s := cast t
    let h := |s-t| + residual root inv true (q^2) q / q
    ∃ out, NativeHost.normalize root inv cast mul backend preview selected remeasured
      len i scratch = some (i,out) ∧
      close (max (charge mul id s (scratch i).1) (charge mul id s (scratch i).2) +
        (h+1/floor)*a + mag*(h+δ/(2*floor^3))) out (ideal.1*(1/p),ideal.2*(1/p)) := by
  have den : NativeHost.denominator backend preview selected remeasured = q^2 := by
    cases backend <;> exact represented
  unfold NativeHost.normalize
  rw [den]
  refine ⟨NativeCpuTrajectory.lanes mul (cast (inv (root (q^2)))) (scratch i),
    by simp [NativeTrajectory.normalize,NativeCpuTrajectory.lanes,active], ?_⟩
  exact applied root inv cast true (q^2) mul id (scratch i) ideal positive pf qf rfl mass
    (by simp) action fits

#print axioms applied
#print axioms device
-- Only retained measurement lanes enter this call. The CPU scale is
-- never narrowed, even when its two products are stored back as f32.
theorem cpu (root inv narrow : F → F) (mul : F → F → F)
    (trajectory single : Bool) (m : F) (actual ideal : Cell F)
    {p q floor δ a mag : F} (positive : 0 < floor) (pf : floor ≤ p) (qf : floor ≤ q)
    (represented : m = q^2) (mass : |p^2-m| ≤ δ)
    (nonneg : (trajectory || decide (m ≤ 1/2^1024)) = false → 0 ≤ root (inv m))
    (action : close a actual ideal)
    (fits : |ideal.1| ≤ mag ∧ |ideal.2| ≤ mag) :
    let tiny := decide (m ≤ 1/2^1024)
    let first := trajectory || tiny
    let s := raw root inv first m
    let h := residual root inv first m q / q
    let store := if single then narrow else id
    close (max (charge mul store s actual.1) (charge mul store s actual.2) +
      (h+1/floor)*a + mag*(h+δ/(2*floor^3)))
      (NativeHost.cpuLane root inv narrow mul trajectory single tiny m actual)
      (ideal.1*(1/p),ideal.2*(1/p)) := by
  intro tiny first s h store
  have bound := applied root inv id first m mul store actual ideal positive pf qf
    represented mass nonneg action fits
  cases single <;> simpa only [NativeHost.cpuLane,first,s,h,raw,store,id,sub_self,abs_zero,
    zero_add,Bool.false_eq_true,↓reduceIte] using bound

#print axioms cpu
end HostNorm
