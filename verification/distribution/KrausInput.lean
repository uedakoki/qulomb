import AllBranches

namespace DistributionInput
open CpuDensityEstimateRun (slot replaceBits Z)
open DistributionBranches DistributionLaw DistributionBranch TrajectoryBatch
open QuriTrajectoryBridge (Application)
variable {n : Nat} {E : Type}

-- Coordinates of the already cast, probability-scaled native payload.
def embed : Embed n ℚ := fun app => app.operators.map fun k i j =>
  if replaceBits app.targets i.val (slot app.targets j.val) = j.val then
    k (slot app.targets i.val) (slot app.targets j.val)
  else (0,0)

theorem entry (app : Application ℚ) (i j : Fin n) (h : replaceBits app.targets i.val
    (slot app.targets j.val) = j.val) :
    ((embed (n := n) app).map fun k => k i j) =
      app.operators.map fun k => k (slot app.targets i.val) (slot app.targets j.val) := by
  simp [embed, Function.comp_def, h]

local instance : DecidableEq Z := fun x y =>
  if h : x.re = y.re ∧ x.im = y.im then isTrue (Z.ext h.1 h.2)
  else isFalse (fun e => h (e ▸ ⟨rfl,rfl⟩))

def exactGram (op : Op n ℚ) : Bool := by
  exact @decide (complete op) (by unfold complete; infer_instance)

-- Fixed-point units can be refined by 53 bits without changing any ratio.
structure ErrorScale where
  rounding : Nat → Nat
  product : Nat → Nat

def bins (s : ErrorScale) (ws : List Nat) : List HostScan.Bin :=
  ws.map fun w => ⟨w,w,s.rounding w⟩

def cells (a : Arithmetic) (s : ErrorScale) : Guide n := fun _ _ _ weights j =>
  let ws := weights.map a.code
  let bs := bins s ws
  ⟨bs.take j,bs[j]?.getD ⟨0,0,0⟩,bs.drop (j+1),ws.sum / 2^53,s.product (total a ws)⟩

-- Only the scalar operations of a successful, nonzero preview are required.
def Scalars (a : Arithmetic) (s : ErrorScale) (r : Record) : Prop :=
    let ws := r.weights.map a.code
    2^53 ∣ ws.sum ∧
    ∀ q < 2^53, MidFloat.distance (a.mul q (total a ws)) (q*(ws.sum / 2^53)) ≤
      s.product (total a ws) ∧ HostScan.Local (scan a) (a.mul q (total a ws)) 0 (bins s ws)

variable {a : Arithmetic} {calls : Actions n ℚ E} {s : ErrorScale} {zero bad : E}
  {ops : List (Op n ℚ)} {x y : Frame n ℚ} {v : V n ℚ}

private theorem picked_weight (a : Arithmetic) (ws : List Nat) (q j : Nat)
    (h : index a ws q = some j) : j < ws.length ∧ 0 < ws.sum := by
  have first (t c : Nat) (xs : List Nat) (i : Nat)
      (hit : HostScan.first (scan a) t c xs = some i) : i < xs.length ∧ 0 < xs.sum := by
    induction xs generalizing t c i with
    | nil => simp [HostScan.first] at hit
    | cons w xs ih =>
      rw [HostScan.first] at hit
      split at hit
      · rename_i yes
        cases hit
        simp only [List.length_cons,List.sum_cons]
        omega
      · obtain ⟨k,hk,rfl⟩ := Option.map_eq_some_iff.mp hit
        have := ih _ _ _ hk
        simp only [List.length_cons,List.sum_cons]
        omega
  unfold index at h
  cases hit : HostScan.first (scan a) (a.mul q (total a ws)) 0 ws with
  | some i =>
    simp [hit] at h
    subst i
    exact first _ _ _ _ hit
  | none =>
    simp only [hit,CursorLaw.lastPositive] at h
    obtain ⟨⟨w,i⟩,found,rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨_,lt,eq⟩ := List.mem_zipIdx (List.mem_reverse.mp (List.mem_of_find?_eq_some found))
    have mem : w ∈ ws := eq.symm ▸ List.getElem_mem _
    have pos : 0 < w := by simpa using List.find?_some found
    exact ⟨by simpa using lt,lt_of_lt_of_le pos
      (List.le_sum_of_mem mem)⟩

theorem local_bounds {rs}
    (tr : Trace a calls zero bad (cells a s) ops x v y rs) :
    (∀ r ∈ rs, Scalars a s r) → ∀ r ∈ rs, LocalBound a r := by
  induction tr with
  | nil => simp
  | gate _ _ ih => exact ih
  | @channel site state w v ks weights z frame rest rs j preview picked _ _ ih =>
    simp only [List.forall_mem_cons]
    rintro ⟨head,tail⟩
    refine ⟨?_,ih tail⟩
    cases p : calls.preview site ks state with
    | error => simp [DistributionBranch.bind,p,Except.bind] at preview
    | ok raw =>
      simp [DistributionBranch.bind,p,Except.bind] at preview
      split at preview
      · contradiction
      rename_i nz
      cases preview
      obtain ⟨dvd,step⟩ := head
      simp only [DistributionBranch.bind] at picked
      split at picked
      · contradiction
      rename_i i hit
      have sameIndex : i = j.val := by
        split at picked
        · cases picked; rfl
        · contradiction
      rw [sameIndex] at hit
      obtain ⟨len,pos⟩ := picked_weight _ _ _ _ hit
      let ws := weights.map a.code
      let bs := bins s ws
      have idx : j.val < bs.length := by
        rw [show bs = bins s ws from rfl,bins,List.length_map]; exact len
      have same : bs.take j.val ++ (bs[j.val]?.getD ⟨0,0,0⟩) :: bs.drop (j.val+1) = bs := by
        rw [List.getElem?_eq_getElem idx,Option.getD_some,← List.drop_eq_getElem_cons idx,
          List.take_append_drop]
      have whole : 2^53 * (ws.sum / 2^53) = ws.sum := Nat.mul_div_cancel' dvd
      change 0 < ws.sum at pos
      have unit : 0 < ws.sum / 2^53 := Nat.pos_of_ne_zero (by
        intro e; rw [e,mul_zero] at whole; omega)
      have stored : bs.map HostScan.Bin.stored = ws := by simp [bs,bins,Function.comp_def]
      have ideal : HostScan.mass bs = ws.sum := by simp [HostScan.mass,bs,bins,Function.comp_def]
      simp only [LocalBound,cells,Cell.bins,Cell.den]
      rw [same,stored,ideal,whole]
      exact ⟨by rw [List.length_take]; exact (Nat.min_eq_left idx.le).symm,rfl,unit,rfl,nz,
        fun q h => (step q h).1,fun q h => (step q h).2⟩

-- Apply to either the completed run or the successful prefix of submitted.
noncomputable section
theorem terminal (r : Request n ℚ) (apps : List (Application ℚ)) {keys : List Nat} :
    let plan := orderedPlan embed r (fun i => apps[i]?)
    let initial := start r
    let vs := plan.foldl advance [initial]
    (∀ i, density plan initial i i = Z.mk ((vs.map fun x => TrajectorySpec.born x i).sum) 0) ∧
    (plan.all exactGram = true →
      Each a calls zero bad (cells a s) plan initial x keys y →
      ∃ logs, Scan a calls zero bad (cells a s) plan initial x keys y logs ∧
        logs.length = keys.length ∧
        ((∀ rs ∈ logs, ∀ row ∈ rs, Scalars a s row) →
        (∑ l ∈ vs.toFinset, |TrajectorySpec.mass initial *
          ((logs.filter fun rs => decide (follow plan initial rs = l)).length : ℚ) -
          keys.length * (vs.count l : ℚ) * TrajectorySpec.mass l|) ≤
        ∑ l ∈ vs.toFinset, budget a plan initial l logs (keys.length * (vs.count l : ℚ)))) := by
  intro plan initial vs
  refine ⟨(DistributionBranches.submitted embed r apps).1,?_⟩
  intro gram run
  have tp : ∀ op ∈ plan, complete op := by
    simpa [List.all_eq_true,exactGram] using gram
  obtain ⟨logs,scan,len,inside,bound⟩ := finite_mass run tp
  refine ⟨logs,scan,len,fun scalar => bound ?_⟩
  clear bound len run inside
  induction scan with
  | nil => simp
  | cons tr _ _ _ ih =>
    obtain ⟨head,tail⟩ := List.forall_mem_cons.mp scalar
    exact List.forall_mem_cons.mpr ⟨local_bounds tr head,ih tail⟩

end
#print axioms entry
#print axioms local_bounds
#print axioms terminal
end DistributionInput
