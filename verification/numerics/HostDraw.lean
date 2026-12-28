import NativeHost
import Cursor
import Accumulate
import HostScan

namespace CursorLaw
open CpuGrid NativeCpuTrajectory GpuTrajectorySeeded
open CpuShotContract (guardedDraw)

-- No exact normalization premise. A rejected total does not consume a
-- word; any reached fallback or key error retains exactly the same update.
def lastPositive (ws : List Nat) :=
  ((ws.zipIdx).reverse.find? (fun row => decide (0 < row.1))).map Prod.snd

theorem nonGrid (r : Int → Int) (mul : Nat → Nat → Nat) (ws : List Nat) (s : Word) :
    let a := (NativeCpuKrausWeight.reduce r (ws.map term)).toNat
    let next := sourceDraw s
    let crossing := HostScan.first ⟨false, subtract r⟩ (mul next.1 a) 0 ws
    observe r mul ws s =
      if a = 0 then (.error 1,((),s))
      else (resolve 3 2 crossing (lastPositive ws),((),next.2)) := by
  intro a next crossing
  have eq := (HostScan.residual_source (subtract r) ws (mul next.1 a)).2
  unfold crossing
  rw [eq]
  unfold next
  rw [source_draw_eq]
  by_cases zero : a = 0
  · unfold a at zero
    simp only [observe,guardedDraw,a,zero,↓reduceIte]
  · have positive : 0 < a := by omega
    unfold a at positive zero
    have finite : ws.any (fun _ => false) = false := by simp
    simp only [observe,guardedDraw,a,zero,↓reduceIte,terminal,specifiedDraw,lastPositive,
      Bool.not_true,Bool.false_or,finite,Bool.false_eq_true,decide_eq_true positive]

open Accumulation NativeCpuKrausWeight HostTotal HostScan

-- The compensation code reads only stored contributions. In particular
-- the error annotation cannot change the total used by the cursor.
theorem erase (r : Int → Int) (ps : List Contribution)
    (valid : ∀ p ∈ ps, 0 ≤ p.stored) :
    reduce r ((ps.map (fun p => p.stored.toNat)).map term) = reduce r ps := by
  unfold reduce
  congr 1
  generalize Sum.mk 0 0 = initial
  induction ps generalizing initial with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons,List.foldl_cons]
    rw [ih (fun a h => valid a (by simp [h]))]
    simp only [sourceStep,term,Int.toNat_of_nonneg (valid p (by simp))]

-- For each accepted host draw use the very same weights in the sum,
-- residual updates, last-positive fallback and published index.
theorem accepted {r spacing} (ps : List Contribution) (ok : checked r spacing ps ⟨0,0⟩)
    (valid : ∀ p ∈ ps, 0 ≤ p.stored) (room : cost r spacing ps < exactTotal ps)
    (s : Word) (mul : Nat → Nat → Nat) :
    let ws := ps.map (fun p => p.stored.toNat)
    let t := branchThreshold (fun _ => (reduce r ps).toNat) mul (sourceDraw s).1 ws
    observe r mul ws s =
      (resolve 3 2 (HostScan.first ⟨false,subtract r⟩ t 0 ws) (lastPositive ws),
        ((),(sourceDraw s).2)) := by
  have h := compensated ps ok
  unfold MeasurementRoundoff.within at h
  have pos : (reduce r ps).toNat ≠ 0 := by omega
  simp only [nonGrid,erase r ps valid,pos,↓reduceIte,branchThreshold]

#print axioms nonGrid
-- Count the resolved indices on the actual 53-bit draw grid. Use common
-- units fine enough to express the ideal total divided by the grid size.
theorem returned {r spacing} (ps : List Contribution) (ok : checked r spacing ps ⟨0,0⟩)
    (valid : ∀ p ∈ ps, 0 ≤ p.stored) (room : HostTotal.cost r spacing ps < exactTotal ps)
    (pre post : List Bin) (b : Bin) {total e : Nat} (positive : 0 < total)
    (weights : (pre ++ b::post).map Bin.stored = ps.map (fun p => p.stored.toNat))
    (ideal : exactTotal ps = ↑(mass (pre ++ b::post)))
    (whole : mass (pre ++ b::post) = 2^53 * total) (mul : Nat → Nat → Nat)
    (product : ∀ q < 2^53, let a := (reduce r ps).toNat
      MidFloat.distance (2^53 * mul q a) (q*a) ≤ 2^53*e)
    (ops : ∀ q < 2^53, Local ⟨false,subtract r⟩ (mul q (reduce r ps).toNat) 0
      (pre ++ b::post)) :
    let ws := ps.map (fun p => p.stored.toNat)
    let pick := fun q => HostScan.first ⟨false,subtract r⟩
      (branchThreshold (fun _ => (reduce r (ws.map term)).toNat) mul q ws) 0 ws
    let count := MidSamplingLaw.gridCount (2^53)
      (fun q => decide ((pick q <|> lastPositive ws) = some pre.length))
    let initial := e + (HostTotal.cost r spacing ps).toNat
    let u := initial + budget pre + HostScan.cost b
    let v := initial + budget (pre ++ b::post)
    count * total < b.ideal + 2*u + v + 2*total ∧
    b.ideal < count * total + 2*u + total := by
  rw [whole] at ideal
  have bound := frequency ⟨false,subtract r⟩ pre post b
    (lastPositive (ps.map (fun p => p.stored.toNat))) positive whole
    (fun q => mul q (reduce r ps).toNat)
    (fun q h => (HostTotal.start ps ok ideal room h mul (product q h)).2) ops
  simp only [weights] at bound
  simpa only [branchThreshold,erase r ps valid] using bound

#print axioms returned
#print axioms accepted
-- Finite nonnegative probabilities. The measurement call returns usize,
-- before terminal u64 conversion. Its scan shares the CUDA residual helper.
theorem measurement_call (metal : Bool) (r : Int → Int) (mul : Nat → Nat → Nat)
    (ws : List Nat) (seed : Word) :
    let add := fun x y : Nat => (r (↑x + ↑y)).toNat
    let total := if metal then ws.foldl add 0 else (reduce r (ws.map term)).toNat
    let next := specifiedDraw seed
    let t := mul next.1 total
    NativeHost.select metal r mul ws seed =
      if total = 0 then (none,seed) else
      (HostScan.first ⟨metal,if metal then add else subtract r⟩ t 0 ws <|> lastPositive ws,
        next.2) := by
  cases metal <;> simp only [NativeHost.select,source_draw_eq,lastPositive,
    Bool.false_eq_true,↓reduceIte,HostScan.prefix_source,
    (HostScan.residual_source (subtract r) ws _).1]

-- The input to the kernel is the cast of this updated word. In particular
-- a zero root fails after consumption. The leaf key is checked at readback.
theorem gpu_call (cast read : Nat → Nat) (mul sub : Nat → Nat → Nat)
    (k : Nat) (seed : Word) :
    let next := specifiedDraw seed
    let start := fun q => mul (cast q) (read 1)
    let node := (FiniteTree.walk read sub start next.1 k).1
    NativeHost.gpu cast read mul sub k seed =
      (if read 1 = 0 then none else some (node-2^k), next.2) := by
  have h := FiniteTree.depth read (fun q => mul (cast q) (read 1)) sub k (specifiedDraw seed).1
  rw [Nat.pow_succ] at h
  simp only [NativeHost.gpu,source_draw_eq,NativeTrajectory.terminalStart,
    NativeTrajectory.terminalKey]
  split <;> simp_all; omega

#print axioms measurement_call
#print axioms gpu_call
end CursorLaw
