import Coordinates
import ChannelLaw

namespace DistributionBranches
open CpuDensityEstimateRun (Z pack)
open TrajectoryBatch
open QuriTrajectoryBridge (Application)
local notation "adj" => CpuDensityEstimateRun.star
variable {n : Nat}

def vector (v : V n ℚ) := fun i => pack (v i)
def matrix (k : TrajectorySpec.Matrix n ℚ) := fun i j => pack (k i j)
def operators : Op n ℚ → List (TrajectorySpec.Matrix n ℚ)
  | .inl gate => [gate]
  | .inr ks => ks

-- Keep multiplicity, including identical Kraus operators and zero branches.
def advance (vs : List (V n ℚ)) (op : Op n ℚ) :=
  (operators op).flatMap fun k => vs.map (TrajectorySpec.act k)

def density (ops : List (Op n ℚ)) (v : V n ℚ) :=
  (ops.map fun op => (operators op).map matrix).foldl
    (fun rho ks => Kraus.channel (List.finRange n) adj ks rho)
    (Kraus.outer adj (vector v))

private theorem component {A : Type} (xs : List A) (f : A → Z) :
    Kraus.total xs f =
      Z.mk (xs.map fun i => (f i).re).sum (xs.map fun i => (f i).im).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change f x + Kraus.total xs f = _
    rw [ih]
    simp

theorem same_action (k : TrajectorySpec.Matrix n ℚ) (v : V n ℚ) :
    Kraus.act (List.finRange n) (matrix k) (vector v) = vector (TrajectorySpec.act k v) := by
  funext i
  rw [Kraus.act,component,← List.sum_toFinset _ (List.nodup_finRange n),
    ← List.sum_toFinset _ (List.nodup_finRange n),List.toFinset_finRange]
  rfl

private theorem evolve (ops : List (Op n ℚ)) (vs : List (V n ℚ)) :
    (ops.map fun op => (operators op).map matrix).foldl
      (fun xs ks => Kraus.paths (List.finRange n) ks xs) (vs.map vector) =
    (ops.foldl advance vs).map vector := by
  induction ops generalizing vs with
  | nil => rfl
  | cons op ops ih =>
    simp only [List.map_cons,List.foldl_cons]
    rw [← ih]
    congr 1
    simp only [Kraus.paths,advance,List.map_flatMap,List.flatMap_map,
      List.map_map,Function.comp_def,same_action]

theorem diagonal (ops : List (Op n ℚ)) (v : V n ℚ) (i : Fin n) :
    density ops v i i =
      Z.mk ((ops.foldl advance [v]).map fun x => TrajectorySpec.born x i).sum 0 := by
  have add : ∀ a b, adj (a+b) = adj a + adj b := fun a b => Z.ext rfl (neg_add _ _)
  have mul : ∀ a b, adj (a*b) = adj a * adj b := by
    intro a b
    ext <;> simp [CpuDensityEstimateRun.star]; ring
  have initial : Kraus.outer adj (vector v) = Kraus.mix adj ([v].map vector) := by
    funext r c
    change _ = Kraus.outer adj (vector v) r c + 0
    rw [add_zero]
  unfold density
  rw [initial,Kraus.sequence_mix _ _ (Z.ext rfl neg_zero) add mul, evolve]
  generalize ops.foldl advance [v] = vs
  induction vs with
  | nil => rfl
  | cons x xs ih =>
    change Kraus.outer adj (vector x) i i + Kraus.mix adj (xs.map vector) i i = _
    rw [ih]
    ext <;> simp [Kraus.outer,vector,pack,CpuDensityEstimateRun.star,TrajectorySpec.born] <;> ring

def complete (op : Op n ℚ) : Prop :=
  ∀ r c : Fin n, (Kraus.total ((operators op).map matrix) fun k =>
    Kraus.total (List.finRange n) fun j => k j r * adj (k j c)) =
      if r = c then 1 else 0

private theorem conserved (ops : List (Op n ℚ)) (rho : Kraus.Mat (Fin n) Z)
    (tp : ∀ op ∈ ops, complete op) :
    Kraus.trace (List.finRange n)
      ((ops.map fun op => (operators op).map matrix).foldl
        (fun x ks => Kraus.channel (List.finRange n) adj ks x) rho) =
    Kraus.trace (List.finRange n) rho := by
  induction ops generalizing rho with
  | nil => rfl
  | cons op ops ih =>
    rw [List.map_cons,List.foldl_cons,ih _ (fun k hk => tp k (List.mem_cons_of_mem _ hk))]
    exact Kraus.trace_preserved _ _ _ _ (List.nodup_finRange n)
      (fun r _ c _ => tp op List.mem_cons_self r c)

-- No completeness assumption is needed for the diagonal or its total.
-- Only exact completeness permits replacing that total by the input norm.
theorem submitted (embed : Embed n ℚ) (r : Request n ℚ) (apps : List (Application ℚ)) :
    let ops := orderedPlan embed r (fun i => apps[i]?)
    let vs := ops.foldl advance [start r]
    let rho := density ops (start r)
    let bins := fun i => (vs.map fun x => TrajectorySpec.born x i).sum
    (∀ i, rho i i = Z.mk (bins i) 0) ∧
      (List.ofFn bins).sum = (Kraus.trace (List.finRange n) rho).re ∧
      ((∀ op ∈ ops, complete op) → (List.ofFn bins).sum = TrajectorySpec.mass (start r)) := by
  intro ops vs rho bins
  have diag : ∀ i, rho i i = Z.mk (bins i) 0 := diagonal ops (start r)
  have total : (List.ofFn bins).sum = (Kraus.trace (List.finRange n) rho).re := by
    simp only [List.ofFn_eq_map,Kraus.trace,component,diag]
  refine ⟨diag,total,fun tp => ?_⟩
  rw [total]
  unfold rho density
  rw [conserved _ _ tp]
  change (Kraus.trace (List.finRange n) (density [] (start r))).re = _
  simp [Kraus.trace,component,diagonal,TrajectorySpec.mass,List.ofFn_eq_map]

private theorem mass_step (op : Op n ℚ) (v : V n ℚ) (tp : complete op) :
    (TrajectorySpec.weights (operators op) v).sum = TrajectorySpec.mass v := by
  let one := fun x : V n ℚ => Kraus.outer adj (vector x)
  have trace (x : V n ℚ) :
      (Kraus.trace (List.finRange n) (one x)).re = TrajectorySpec.mass x := by
    change (Kraus.trace (List.finRange n) (density [] x)).re = _
    simp [Kraus.trace,component,diagonal,TrajectorySpec.mass,List.ofFn_eq_map]
  let term := fun k => Kraus.branch (List.finRange n) adj (matrix k) (one v)
  have branch (k : TrajectorySpec.Matrix n ℚ) :
      (Kraus.trace (List.finRange n) (term k)).re =
        TrajectorySpec.mass (TrajectorySpec.act k v) := by
    have eq : term k = density [.inl k] v := by
      funext i j
      change term k i j = term k i j + 0
      rw [add_zero]
    rw [eq]
    simp [Kraus.trace,component,diagonal,advance,operators,TrajectorySpec.mass,List.ofFn_eq_map]
  have h := Kraus.trace_preserved (List.finRange n) adj ((operators op).map matrix)
    (one v) (List.nodup_finRange n) (fun r _ c _ => tp r c)
  rw [← trace,← h]
  unfold Kraus.trace Kraus.channel
  rw [Kraus.exchange]
  simp only [component,List.map_map,Function.comp_def,TrajectorySpec.weights]
  apply congrArg List.sum
  apply List.map_congr_left
  intro k _
  simpa only [Kraus.trace,component,term] using (branch k).symm

open DistributionLaw

open scoped Classical
open DistributionBranch (Arithmetic)

-- Replay only the selected Kraus indices, keeping gates in their original positions.
def follow : List (Op n ℚ) → V n ℚ → List Record → V n ℚ
  | [], v, _ => v
  | .inl g :: ops, v, rs => follow ops (TrajectorySpec.act g v) rs
  | .inr ks :: ops, v, r :: rs =>
    if h : r.j < ks.length then follow ops (TrajectorySpec.act ks[r.j] v) rs else v
  | .inr _ :: _, v, [] => v

-- The selected path is present in the full expansion. Even if its
-- reference weight is zero, telescoping needs no division by zero premise.
theorem selected {E : Type} {a : DistributionBranch.Arithmetic} {calls : Actions n ℚ E}
    {zero bad : E} {guide : Guide n} {ops : List (Op n ℚ)} {x y : Frame n ℚ}
    {v : V n ℚ} {rs : List Record}
    (log : Trace a calls zero bad guide ops x v y rs)
    (tp : ∀ op ∈ ops, complete op) (vs : List (V n ℚ)) (mem : v ∈ vs) :
    ∃ leaf ∈ ops.foldl advance vs, leaf = follow ops v rs ∧
      TrajectorySpec.mass leaf = TrajectorySpec.mass v * (rs.map Record.reference).prod := by
  induction log generalizing vs with
  | nil => exact ⟨_,mem,rfl,by simp⟩
  | @gate x v g y z rest rs sent tail ih =>
    have mass := mass_step (.inl g) v (tp _ List.mem_cons_self)
    simp [operators,TrajectorySpec.weights] at mass
    obtain ⟨leaf,inside,path,eq⟩ := ih (fun k h => tp k (List.mem_cons_of_mem _ h))
      (advance vs (.inl g)) (by simp [advance,operators]; exact ⟨v,mem,rfl⟩)
    exact ⟨leaf,inside,path,by rw [eq,mass]⟩
  | @channel site state w v ks ws y z rest rs j preview picked collapsed tail ih =>
    have mass : (TrajectorySpec.weights ks v).sum = TrajectorySpec.mass v :=
      mass_step (.inr ks) v (tp _ List.mem_cons_self)
    have weight : TrajectorySpec.mass v * ratio ks v j =
        TrajectorySpec.mass (TrajectorySpec.act ks[j] v) := by
      unfold ratio
      rw [mass]
      by_cases h : TrajectorySpec.mass v = 0
      · have bound := List.single_le_sum (TrajectorySpec.weights_nonnegative ks v) _
          (List.mem_map.mpr ⟨ks[j],List.getElem_mem _,rfl⟩)
        rw [mass,h] at bound
        rw [h,zero_mul]
        exact le_antisymm (TrajectorySpec.mass_nonnegative _) bound
      · exact mul_div_cancel₀ _ h
    obtain ⟨leaf,inside,path,eq⟩ := ih (fun k h => tp k (List.mem_cons_of_mem _ h))
      (advance vs (.inr ks)) (List.mem_flatMap.mpr
        ⟨ks[j],List.getElem_mem _,List.mem_map.mpr ⟨v,mem,rfl⟩⟩)
    exact ⟨leaf,inside,by simpa [follow,j.isLt] using path,by simp only [List.map_cons,List.prod_cons,← mul_assoc,weight,eq]⟩

open TrajectoryTerminal
variable {E : Type} {a : Arithmetic} {calls : Actions n ℚ E} {zero bad : E}
  {guide : Guide n} {ops : List (Op n ℚ)} {v : V n ℚ} {x y : Frame n ℚ}

-- Keep the frame chain: the records cannot be supplied independently of the keys.
inductive Scan (a : Arithmetic) (calls : Actions n ℚ E) (zero bad : E) (guide : Guide n)
    (ops : List (Op n ℚ)) (v : V n ℚ) :
    Frame n ℚ → List Nat → Frame n ℚ → List (List Record) → Prop
  | nil (x : Frame n ℚ) : Scan a calls zero bad guide ops v x [] x []
  | cons {x mid next y : Frame n ℚ} {k ks rs logs}
      (trace : Trace a calls zero bad guide ops ((⟨x.1.1.shot,0⟩,v),x.2) v mid rs)
      (schedule : (steps (DistributionBranch.bind a calls zero bad) (DistributionBranch.device a) v ops).schedule
        ((⟨x.1.1.shot,0⟩,v),x.2) = (.ok (),mid))
      (terminal : (steps (DistributionBranch.bind a calls zero bad) (DistributionBranch.device a) v ops).terminal
        mid = (.ok k,next))
      (tail : Scan a calls zero bad guide ops v next ks y logs) :
      Scan a calls zero bad guide ops v x (k::ks) y (rs::logs)

noncomputable section

-- Compare empirical counts to a grid product anchor, never assume a product law.
def budget (a : Arithmetic) (ops : List (Op n ℚ)) (v l : V n ℚ)
    (logs : List (List Record)) (w : ℚ) : ℚ :=
  let hits := logs.filter fun rs => decide (follow ops v rs = l)
  match hits with
  | [] => w * TrajectorySpec.mass l
  | rs :: _ => TrajectorySpec.mass v *
      (|(hits.length : ℚ) - w * (rs.map (actual a)).prod| + w * loss a rs)

theorem finite_mass {keys : List Nat}
    (run : Each a calls zero bad guide ops v x keys y)
    (tp : ∀ op ∈ ops, complete op) :
    ∃ logs, Scan a calls zero bad guide ops v x keys y logs ∧ logs.length = keys.length ∧
      (∀ rs ∈ logs, follow ops v rs ∈ ops.foldl advance [v]) ∧
      ((∀ rs ∈ logs, ∀ r ∈ rs, LocalBound a r) →
        let vs := ops.foldl advance [v]
        (∑ l ∈ vs.toFinset, |TrajectorySpec.mass v *
          ((logs.filter fun rs => decide (follow ops v rs = l)).length : ℚ) -
          keys.length * (vs.count l : ℚ) * TrajectorySpec.mass l|) ≤
        ∑ l ∈ vs.toFinset, budget a ops v l logs (keys.length * (vs.count l : ℚ))) := by
  have build : ∃ logs, Scan a calls zero bad guide ops v x keys y logs ∧
      logs.length = keys.length ∧ ∀ rs ∈ logs, ∃ start finish,
        Trace a calls zero bad guide ops start v finish rs := by
    induction keys generalizing x with
    | nil =>
      change x = y at run
      exact ⟨[],run ▸ Scan.nil x,rfl,by simp⟩
    | cons k ks ih =>
      obtain ⟨next,⟨mid,rs,tr,sched,term,_⟩,rest⟩ := run
      obtain ⟨logs,scan,len,all⟩ := ih rest
      exact ⟨rs::logs,.cons tr sched term scan,by simp [len],
        List.forall_mem_cons.mpr ⟨⟨_,_,tr⟩,all⟩⟩
  obtain ⟨logs,scan,len,all⟩ := build
  have point (rs) (mem : rs ∈ logs) := selected (all rs mem).choose_spec.choose_spec
    tp [v] List.mem_cons_self
  refine ⟨logs,scan,len,?_,?_⟩
  · intro rs mem
    obtain ⟨_,inside,rfl,_⟩ := point rs mem
    exact inside
  intro valid vs
  apply Finset.sum_le_sum
  intro l _
  let w : ℚ := keys.length * (vs.count l : ℚ)
  have hw : 0 ≤ w := by unfold w; positivity
  have hm := TrajectorySpec.mass_nonnegative v
  unfold budget
  dsimp only
  cases hits : logs.filter (fun rs => decide (follow ops v rs = l)) with
  | nil =>
    simp only [List.length_nil,Nat.cast_zero,mul_zero,zero_sub,abs_neg]
    exact abs_of_nonneg (mul_nonneg hw (TrajectorySpec.mass_nonnegative l)) |>.le
  | cons rs tail =>
    have mem := List.mem_filter.mp (hits.symm ▸ List.mem_cons_self :
      rs ∈ logs.filter (fun t => decide (follow ops v t = l)))
    obtain ⟨leaf,_,path,mass⟩ := point rs mem.1
    rw [path,of_decide_eq_true mem.2] at mass
    have err := (trace_bound a calls zero bad guide
      (all rs mem.1).choose_spec.choose_spec).2 (valid rs mem.1)
    rw [mass]
    let c : ℚ := (rs::tail).length
    let p := (rs.map (actual a)).prod
    let q := (rs.map Record.reference).prod
    let m := TrajectorySpec.mass v
    change |m*c - w*(m*q)| ≤ m*(|c-w*p| + w*loss a rs)
    rw [show m*c - w*(m*q) = m*((c-w*p) + w*(p-q)) by ring, abs_mul,abs_of_nonneg hm]
    apply mul_le_mul_of_nonneg_left _ hm
    apply (abs_add_le _ _).trans
    rw [abs_mul,abs_of_nonneg hw]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left err hw)

end
#print axioms finite_mass
#print axioms selected
#print axioms submitted
end DistributionBranches
