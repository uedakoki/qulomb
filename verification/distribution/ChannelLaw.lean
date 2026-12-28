import TrajectoryJoin

namespace DistributionLaw
open DistributionBranch TrajectoryBatch HostScan CpuShotContract
open GpuTrajectorySeeded (specifiedDraw source_draw_eq)
variable {n : Nat} {E : Type}

-- A local comparison names the independent ideal bin at the actual
-- occurrence, together with the integer scale and rounding allowances.
structure Cell where
  pre : List Bin
  selected : Bin
  post : List Bin
  unit : Nat
  extra : Nat

def Cell.bins (c : Cell) := c.pre ++ c.selected :: c.post
def Cell.den (c : Cell) := 2^53 * c.unit
def Cell.loss (c : Cell) :=
  2 * (c.extra + budget c.pre + cost c.selected) + (c.extra + budget c.bins) + 2*c.unit

structure Record where
  weights : List Rat
  j : Nat
  cell : Cell
  reference : Rat

def count (a : Arithmetic) (r : Record) :=
  let ws := r.weights.map a.code
  MidSamplingLaw.gridCount (2^53) fun q =>
    decide ((if total a ws = 0 then none else index a ws q) = some r.j)

def actual (a : Arithmetic) (r : Record) : Rat :=
  (count a r : Rat) / 2^53
def encoded (r : Record) : Rat := (r.cell.selected.ideal : Rat) / r.cell.den
def radius (r : Record) : Rat := (r.cell.loss : Rat) / r.cell.den

def LocalBound (a : Arithmetic) (r : Record) : Prop :=
  let c := r.cell
  let ws := r.weights.map a.code
  r.j = c.pre.length ∧ ws = c.bins.map Bin.stored ∧
  0 < c.unit ∧ mass c.bins = c.den ∧ total a ws ≠ 0 ∧
  (∀ q < 2^53, MidFloat.distance (a.mul q (total a ws)) (q*c.unit) ≤ c.extra) ∧
  ∀ q < 2^53, HostScan.Local (scan a) (a.mul q (total a ws)) 0 c.bins

theorem one (a : Arithmetic) (r : Record) (h : LocalBound a r) :
    |actual a r| ≤ 1 ∧ |encoded r| ≤ 1 ∧ |actual a r - encoded r| ≤ radius r := by
  obtain ⟨atBin,aligned,pos,whole,issued,product,ops⟩ := h
  have bounds := frequency a r.weights r.cell.pre r.cell.post r.cell.selected
    aligned pos whole issued product ops
  have grid : count a r ≤ 2^53 := by
    unfold count MidSamplingLaw.gridCount
    exact List.countP_le_length.trans (by rw [List.length_range])
  have l : count a r * r.cell.unit ≤ r.cell.den := Nat.mul_le_mul_right _ grid
  have u : r.cell.selected.ideal ≤ r.cell.den := by
    rw [← whole]
    simp only [mass,Cell.bins,List.map_append,List.sum_append,List.map_cons,List.sum_cons]
    omega
  have den : 0 < (r.cell.den : Rat) := by
    unfold Cell.den
    positivity
  have err : count a r * r.cell.unit ≤ r.cell.selected.ideal + r.cell.loss ∧
      r.cell.selected.ideal ≤ count a r * r.cell.unit + r.cell.loss := by
    unfold count Cell.loss Cell.bins
    rw [atBin]
    dsimp only at bounds ⊢
    omega
  have scale : actual a r = ((count a r * r.cell.unit : Nat) : Rat) / r.cell.den := by
    unfold actual Cell.den
    push_cast
    rw [mul_div_mul_right _ _ (by exact_mod_cast pos.ne' : (r.cell.unit : Rat) ≠ 0)]
    norm_num
  rw [scale]
  unfold encoded radius
  refine ⟨?_,?_,?_⟩
  · rw [abs_of_nonneg (div_nonneg (Nat.cast_nonneg _) den.le),div_le_iff₀ den,one_mul]; exact_mod_cast l
  · rw [abs_of_nonneg (div_nonneg (Nat.cast_nonneg _) den.le),div_le_iff₀ den,one_mul]; exact_mod_cast u
  · rw [← sub_div,abs_le,← neg_div,div_le_div_iff_of_pos_right den,div_le_div_iff_of_pos_right den]
    constructor
    · rw [neg_le_sub_iff_le_add]
      exact_mod_cast err.2
    · rw [sub_le_iff_le_add,add_comm]
      exact_mod_cast err.1

-- Conditional path weights, not a claim that seeded draws are independent.
-- In particular the error on a late choice is weighted by the mass that
-- actually reached its prefix.
def loss (a : Arithmetic) : List Record → Rat
  | [] => 0
  | r::rs => radius r + |encoded r - r.reference| + actual a r * loss a rs

theorem compose (a : Arithmetic) (rs : List Record) (valid : ∀ r ∈ rs, LocalBound a r)
    (bounded : ∀ r ∈ rs, |r.reference| ≤ 1) :
    |(rs.map Record.reference).prod| ≤ 1 ∧
    |(rs.map (actual a)).prod - (rs.map Record.reference).prod| ≤ loss a rs := by
  induction rs with
  | nil => simp [loss]
  | cons r rs ih =>
    obtain ⟨_,_,err⟩ := one a r (valid r (by simp))
    have weight := bounded r (by simp)
    have delta := (abs_sub_le (actual a r) (encoded r) r.reference).trans
      (add_le_add err le_rfl)
    obtain ⟨tail,bound⟩ := ih (fun x hx => valid x (by simp [hx]))
      (fun x hx => bounded x (by simp [hx]))
    simp only [List.map_cons,List.prod_cons,loss]
    constructor
    · rw [abs_mul]
      exact (mul_le_of_le_one_right (abs_nonneg _) tail).trans weight
    · apply (abs_sub_le _ (actual a r * (rs.map Record.reference).prod) _).trans
      rw [← mul_sub,← sub_mul,abs_mul,abs_mul,add_comm]
      have nonneg : 0 ≤ actual a r := div_nonneg (Nat.cast_nonneg _) (by positivity)
      rw [abs_of_nonneg nonneg]
      exact add_le_add ((mul_le_of_le_one_right (abs_nonneg _) tail).trans delta)
        (mul_le_mul_of_nonneg_left bound nonneg)

abbrev Guide (n : Nat) := Site → V n Rat → List (TrajectorySpec.Matrix n Rat) → List Rat → Nat → Cell

-- Propagate the unnormalized ideal vector along the same branch. Its
-- common scale cancels in the conditional ratio. A zero ideal mass gives
-- zero reference weight. Finite acceptance is checked separately.
def ratio (ks : List (TrajectorySpec.Matrix n Rat)) (v : V n Rat) (j : Fin ks.length) :=
  TrajectorySpec.mass (TrajectorySpec.act ks[j] v) / (TrajectorySpec.weights ks v).sum

theorem ratio_le (ks : List (TrajectorySpec.Matrix n Rat)) (v : V n Rat) (j : Fin ks.length) :
    |ratio ks v j| ≤ 1 := by
  have nonneg : ∀ x ∈ TrajectorySpec.weights ks v, 0 ≤ x := by
    intro x hx
    obtain ⟨k,_,rfl⟩ := List.mem_map.mp hx
    exact TrajectorySpec.mass_nonnegative _
  have totalNonneg := List.sum_nonneg nonneg
  unfold ratio
  rw [abs_of_nonneg (div_nonneg (TrajectorySpec.mass_nonnegative _) totalNonneg)]
  rcases totalNonneg.eq_or_lt with zero|pos
  · rw [← zero,div_zero]; exact zero_le_one
  rw [div_le_iff₀ pos,one_mul]
  exact List.single_le_sum nonneg _ (List.mem_map.mpr ⟨ks[j],List.getElem_mem _,rfl⟩)

variable (a : Arithmetic) (calls : Actions n Rat E) (zero bad : E) (guide : Guide n)

-- No resampling: record the reached preview, the same draw and the
-- exact matrix passed to collapse. Gates advance only the operation site.
inductive Trace : List (Op n Rat) → Frame n Rat → V n Rat → Frame n Rat → List Record → Prop
  | nil (x v) : Trace [] x v x []
  | gate {x v g y z rest rs}
      (sent : execute (DistributionBranch.bind a calls zero bad) (device a) (.inl g) x = (.ok (),y))
      (tail : Trace rest y (TrajectorySpec.act g v) z rs) :
      Trace (.inl g::rest) x v z rs
  | channel {site state w v ks ws y z rest rs} {j : Fin ks.length}
      (preview : (DistributionBranch.bind a calls zero bad).preview site ks state = .ok ws)
      (picked : (DistributionBranch.bind a calls zero bad).select site ks ws
        (specifiedDraw w).1 = .ok j)
      (collapsed : calls.collapse site ks[j] state ws j.val = .ok y)
      (tail : Trace rest ((⟨site.shot,site.op+1⟩,y),(specifiedDraw w).2)
        (TrajectorySpec.act ks[j] v) z rs) :
      Trace (.inr ks::rest) ((site,state),w) v z
        (⟨ws,j.val,guide site v ks ws j.val,ratio ks v j⟩::rs)

theorem recover (ops : List (Op n Rat)) (x z : Frame n Rat) (v : V n Rat)
    (ok : schedule (DistributionBranch.bind a calls zero bad) (device a) ops x = (.ok (),z)) :
    ∃ rs, Trace a calls zero bad guide ops x v z rs := by
  induction ops generalizing x v with
  | nil => cases ok; exact ⟨[],.nil _ _⟩
  | cons op rest ih =>
    rcases x with ⟨⟨site,state⟩,w⟩
    rcases h : execute (DistributionBranch.bind a calls zero bad) (device a) op
      ((site,state),w) with ⟨r,y⟩
    cases r with
    | error => simp [schedule,chain,h] at ok
    | ok =>
      have more := fun u => ih y u (by simpa only [schedule,chain,h] using ok)
      cases op with
      | inl g =>
        obtain ⟨rs,t⟩ := more (TrajectorySpec.act g v)
        exact ⟨rs,.gate h t⟩
      | inr ks =>
        simp only [execute,source_draw_eq] at h
        split at h
        · cases h
        rename_i ws preview
        split at h
        · cases h
        rename_i j picked
        split at h
        · cases h
        rename_i out collapsed
        cases h
        obtain ⟨rs,t⟩ := more (TrajectorySpec.act ks[j] v)
        simp only [paired] at t
        exact ⟨_,.channel preview picked collapsed t⟩

theorem trace_bound {ops : List (Op n Rat)} {x z : Frame n Rat} {v : V n Rat} {rs}
    (log : Trace a calls zero bad guide ops x v z rs) :
    rs.length = channels ops ∧ ((∀ r ∈ rs, LocalBound a r) →
      |(rs.map (actual a)).prod - (rs.map Record.reference).prod| ≤ loss a rs) := by
  have facts : rs.length = channels ops ∧ ∀ r ∈ rs, |r.reference| ≤ 1 := by
    induction log with
    | nil => simp [channels]
    | gate _ _ ih => exact ih
    | channel _ _ _ _ ih =>
      exact ⟨congrArg Nat.succ ih.1,List.forall_mem_cons.mpr ⟨ratio_le _ _ _,ih.2⟩⟩
  exact ⟨facts.1,fun valid => (compose a rs valid facts.2).2⟩

open TrajectoryTerminal
open QuriTrajectoryBridge (invoke counts Application)

def Logged (ops : List (Op n Rat)) (v : V n Rat) (startFrame : Frame n Rat)
    (key : Nat) (endFrame : Frame n Rat) : Prop :=
  let p := steps (DistributionBranch.bind a calls zero bad) (device a) v ops
  let reset : Frame n Rat := ((⟨startFrame.1.1.shot,0⟩,v),startFrame.2)
  ∃ mid rs, Trace a calls zero bad guide ops reset v mid rs ∧
    p.schedule reset = (.ok (),mid) ∧
    p.terminal mid = (.ok key,endFrame) ∧ rs.length = channels ops ∧
    ((∀ r ∈ rs, LocalBound a r) →
      |(rs.map (actual a)).prod - (rs.map Record.reference).prod| ≤ loss a rs)

def Each (ops : List (Op n Rat)) (v : V n Rat) (x : Frame n Rat) :
    List Nat → Frame n Rat → Prop
  | [],y => x = y
  | k::ks,y => ∃ next, Logged a calls zero bad guide ops v x k next ∧
      Each ops v next ks y

theorem logged (ops : List (Op n Rat)) (v : V n Rat) (x y : Frame n Rat) (k : Nat)
    (step : shot (steps (DistributionBranch.bind a calls zero bad) (device a) v ops) x =
      (.ok k,y)) : Logged a calls zero bad guide ops v x k y := by
  let act := DistributionBranch.bind a calls zero bad
  let p := steps act (device a) v ops
  change shot p x = _ at step
  cases init : act.launch x with
  | error => simp [shot,chain,p,steps,init] at step
  | ok =>
    let z : Frame n Rat := ((⟨x.1.1.shot,0⟩,v),x.2)
    have reset : p.reset x = (.ok (),z) := by
      simp [p,steps,init,z,TrajectoryController.reset_exact]
    rcases h : p.schedule z with ⟨res,mid⟩
    cases res with
    | error => simp [shot,chain,reset,h] at step
    | ok =>
      rw [terminal_reads_committed_frame _ _ _ _ reset h] at step
      obtain ⟨rs,log⟩ := recover a calls zero bad guide ops z mid v h
      exact ⟨mid,rs,log,h,step,trace_bound _ _ _ _ _ log⟩

theorem every (ops : List (Op n Rat)) (v : V n Rat) (x y : Frame n Rat)
    (keys : List Nat) (rows result : Rows)
    (done : successful (steps (DistributionBranch.bind a calls zero bad) (device a) v ops)
      x rows keys y result) : Each a calls zero bad guide ops v x keys y := by
  induction keys generalizing x rows with
  | nil => exact done.1
  | cons k ks ih =>
    obtain ⟨next,updated,⟨step,_⟩,tail⟩ := done
    refine ⟨next,?_,ih next updated tail⟩
    exact logged _ _ _ _ guide _ _ _ _ _ step

-- A failed shot has its own prefix. A refused operator is not counted
-- as a completed choice, even when it already consumed a random word.
def Stopped (ops : List (Op n Rat)) (v : V n Rat) (x : Frame n Rat)
    (rows : Rows) (e : E) (reached : Frame n Rat) : Prop :=
  let act := DistributionBranch.bind a calls zero bad
  let b := device a
  let z : Frame n Rat := ((⟨x.1.1.shot,0⟩,v),x.2)
  (act.launch x = .error e ∧ reached = x) ∨
  (∃ front mid rs, act.launch x = .ok () ∧
    Trace a calls zero bad guide front z v mid rs ∧ rs.length = channels front ∧
    ((∀ r ∈ rs, LocalBound a r) →
      |(rs.map (actual a)).prod - (rs.map Record.reference).prod| ≤ loss a rs) ∧
    ((∃ op tail, ops = front ++ op :: tail ∧ execute act b op mid = (.error e,reached)) ∨
      (ops = front ∧ (steps act b v ops).terminal mid = (.error e,reached)))) ∨
  ∃ key, Logged a calls zero bad guide ops v x key reached ∧
    TrajectoryController.insert b act.overflow act.reserve rows key = .error e

theorem stopped (ops : List (Op n Rat)) (v : V n Rat) (x : Frame n Rat)
    (rows : Rows) (e : E) (reached : Frame n Rat)
    (failure : Failure (DistributionBranch.bind a calls zero bad) (device a) v x rows e ops reached) :
    Stopped a calls zero bad guide ops v x rows e reached := by
  cases failure with
  | reset err => exact .inl ⟨err,rfl⟩
  | operator launch prior err =>
    obtain ⟨rs,log⟩ := recover a calls zero bad guide _ _ _ v prior
    obtain ⟨len,bound⟩ := trace_bound _ _ _ _ _ log
    exact .inr (.inl ⟨_,_,rs,launch,log,len,bound,.inl ⟨_,_,rfl,err⟩⟩)
  | terminal launch prior err =>
    obtain ⟨rs,log⟩ := recover a calls zero bad guide _ _ _ v prior
    obtain ⟨len,bound⟩ := trace_bound _ _ _ _ _ log
    exact .inr (.inl ⟨_,_,rs,launch,log,len,bound,.inr ⟨rfl,err⟩⟩)
  | insert done err =>
    exact .inr (.inr ⟨_,logged a calls zero bad guide _ _ _ _ _ done,err⟩)

-- A missing public key contributes zero. A duplicate row would invalidate
-- this equality, so recover strict order from the actual insertion chain.
private theorem lookup (rows : Rows) (sorted : rows.Pairwise (fun x y => x.1 < y.1))
    (k : Nat) : (counts rows k).getD 0 = countAt k rows := by
  induction rows with
  | nil => rfl
  | cons row tail ih =>
    obtain ⟨j,m⟩ := row
    obtain ⟨lt,ord⟩ := List.pairwise_cons.mp sorted
    by_cases same : j = k
    · subst j
      have missing : tail.find? (fun r => r.1 == k) = none := by
        apply List.find?_eq_none.mpr
        intro r hr
        simpa using (Nat.ne_of_gt (lt r hr))
      have zero := (ih ord).symm
      simp [counts,missing] at zero
      simp [counts,countAt,zero]
    · simpa [counts,countAt,same] using ih ord

-- Specialize the actual preparation result, without supplying a separate
-- plan, starting state, seed, successful history or list of selected bins.
def prepareWith (prepare : Prepare n Rat E) : Prepare n Rat E := fun b shots v ops =>
  (prepare b shots v ops).map fun (leaves,dirty) =>
    (DistributionBranch.bind a leaves zero bad,dirty)

def publicCall (embed : Embed n Rat) (prepare : Prepare n Rat E)
    (input : Except E (Request n Rat × List (Application Rat)))
    (stream : Nat → UInt64) (cursor shots : Nat) (env : TrajectoryController.Entropy E) :=
  invoke shots cursor stream input
    (dispatch embed (prepareWith a zero bad prepare) (device a) env)

-- Evidence for one observed public result, including the first failed shot.
def Origin (embed : Embed n Rat) (prepare : Prepare n Rat E) (r : Request n Rat)
    (apps : List (Application Rat)) (stream : Nat → UInt64) (cursor shots : Nat)
    (out : Nat × Except E QuriTrajectoryBridge.Counts) : Prop :=
    let b := device a
    let ops := orderedPlan embed r (fun i => apps[i]?)
    if shots = 0 then out = (cursor,.ok (counts []))
    else match prepare b shots (start r) ops with
    | .error e => out = (cursor+1,.error e)
    | .ok (leaves,dirty) => match leaves.afterSeed with
      | .error e => out = (cursor+1,.error e)
      | .ok () =>
        let x : Frame n Rat := ((⟨0,0⟩,dirty),(stream cursor).toBitVec)
        let act := DistributionBranch.bind a leaves zero bad
        let result := run (steps act b (start r) ops) x [] (List.range shots)
        match result.1 with
        | .error e => out = (cursor+1,.error e) ∧
          ∃ prior i tail keys before collected, List.range shots = prior ++ i::tail ∧
            keys.length = prior.length ∧
            successful (steps act b (start r) ops) x [] keys before collected ∧
            Each a leaves zero bad guide ops (start r) x keys before ∧
            before.2 = (GpuTrajectorySeeded.ticks specifiedDraw
              (prior.length * (channels ops+1)) x.2).2 ∧
            Failure act b (start r) before collected e ops result.2 ∧
            Stopped a leaves zero bad guide ops (start r) before collected e result.2
        | .ok rows => out = (cursor+1,.ok (counts rows)) ∧
          result.2.2 = (GpuTrajectorySeeded.ticks specifiedDraw (shots * (channels ops+1)) x.2).2 ∧
          ∃ keys, keys.length = shots ∧ (∀ k, countAt k rows = keys.count k) ∧
            (∀ k, (counts rows k).getD 0 = keys.count k) ∧
            Each a leaves zero bad guide ops (start r) x keys result.2

theorem submitted (embed : Embed n Rat) (prepare : Prepare n Rat E) (r : Request n Rat)
    (apps : List (Application Rat)) (stream : Nat → UInt64) (cursor shots : Nat)
    (env : TrajectoryController.Entropy E) :
    Origin a zero bad guide embed prepare r apps stream cursor shots
      (publicCall a zero bad embed prepare (.ok (r,apps)) stream cursor shots env) := by
  unfold Origin
  intro b ops
  have law := DistributionTrajectory.public_run b embed (prepareWith a zero bad prepare)
    r apps stream cursor shots env
  dsimp only [DistributionTrajectory.Trace] at law
  split
  next z => rw [ite_eq_left z] at law; exact law
  next pos =>
    rw [ite_eq_right pos] at law
    unfold prepareWith at law
    cases ready : prepare b shots (start r) ops with
    | error => rw [ready] at law; exact law
    | ok response =>
      obtain ⟨leaves,dirty⟩ := response
      rw [ready] at law
      let act := DistributionBranch.bind a leaves zero bad
      let x : Frame n Rat := ((⟨0,0⟩,dirty),(stream cursor).toBitVec)
      let res := run (steps act b (start r) ops) x [] (List.range shots)
      dsimp only [Except.map] at law ⊢
      cases after : leaves.afterSeed with
      | error => simp only [DistributionBranch.bind,after] at law; exact law
      | ok =>
        have same : act.afterSeed = .ok () := after
        rw [same] at law
        dsimp only at law ⊢
        cases answer : res.1 with
        | error e =>
          rw [answer] at law
          obtain ⟨eq,front,i,tail,keys,before,collected,order,len,prior,word,failed⟩ := law
          exact ⟨eq,front,i,tail,keys,before,collected,order,len,prior,
            every _ _ _ _ guide _ _ _ _ _ _ _ prior,word,failed,stopped _ _ _ _ guide _ _ _ _ _ _ failed⟩
        | ok rows =>
          rw [answer] at law
          obtain ⟨eq,word,keys,len,prior,_,freq,_⟩ := law
          have ord := (successful_count_and_order (steps act b (start r) ops)
            (TrajectoryController.insert_exact b act.overflow act.reserve) _ _ _ _ _ prior
            (by simp)).1
          exact ⟨eq,word,keys,len,freq,fun k => (lookup rows ord k).trans (freq k),every _ _ _ _ guide _ _ _ _ _ _ _ prior⟩

open DistributionTrajectory (Tree gpu gpu_terminal)
open GpuTrajectorySeeded (ticks)

-- Specializing the read operation leaves no independent terminal key or
-- random word. The committed state and the branch count determine both.
theorem tree_key (tree : Tree n Rat E) (ops : List (Op n Rat)) (v : V n Rat)
    (x y : Frame n Rat) (key : Nat)
    (h : Logged a {calls with read := gpu tree} zero bad guide ops v x key y) :
    let reset : Frame n Rat := ((⟨x.1.1.shot,0⟩,v),x.2)
    let next := specifiedDraw (ticks specifiedDraw (channels ops) x.2).2
    ∃ mid rs, Trace a {calls with read := gpu tree} zero bad guide ops reset v mid rs ∧
      (let read := tree.read mid.1.1 mid.1.2
       read 1 ≠ 0 ∧ y.2 = next.2 ∧
       key = (FiniteTree.walk read tree.sub (fun q => tree.mul (tree.cast q) (read 1))
         next.1 tree.depth).1 - 2^tree.depth) ∧
      ((∀ r ∈ rs, LocalBound a r) →
        |(rs.map (actual a)).prod - (rs.map Record.reference).prod| ≤ loss a rs) := by
  intro reset next
  obtain ⟨mid,rs,log,ran,terminal,_,bound⟩ := h
  refine ⟨mid,rs,log,?_,bound⟩
  let act := DistributionBranch.bind a calls zero bad
  let p := steps {act with read := gpu tree} (device a) v ops
  have done : p.schedule reset = (.ok (),mid) := ran
  have output : p.terminal mid = (.ok key,y) := terminal
  have law := gpu_terminal act (device a) v tree ops reset
  dsimp only at law
  rw [done] at law
  specialize law rfl
  dsimp only at law
  split at law
  · rw [output] at law; cases law
  · rw [output] at law
    obtain ⟨cursor,reply⟩ := law
    split at reply
    · contradiction
    · rename_i pos
      exact ⟨pos,cursor,Except.ok.inj reply⟩

#print axioms tree_key
#print axioms submitted
#print axioms recover
#print axioms trace_bound
#print axioms one
#print axioms compose
end DistributionLaw
