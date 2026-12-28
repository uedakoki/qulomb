import EmbeddedGram
import DensityPorts

namespace DistributionDensity
open scoped Classical
open DensityFactory GpuDensitySampler DistributionEmbedding DistributionMass
variable {G P M E N T H : Type}

-- Read the copied table, without accepting a separate trajectory payload.
def application (x : Placement (Table Rat)) : QuriTrajectoryBridge.Application ℚ :=
  let d := 2^x.2.1.length
  ⟨x.1, x.2.1, (List.range x.2.2.ops).map fun k i j =>
    x.2.2.data (k * (d*d) + i*d + j)⟩

-- Project the local coefficient at the left operand of the actual kernel.
theorem coefficient {w : Nat} (x : Placement (Table Rat))
    (valid : ∀ q ∈ x.2.1, q < w) (cell : Fin (2^w * 2^w))
    (k : Fin x.2.2.ops) (r c : Fin (2^x.2.1.length)) :
    let d := 2^x.2.1.length
    let offsets := NativeDensityCell.addresses (2^w) d cell k r c x.2.1
    ∃ op, (application x).operators[k.val]? = some op ∧
      op (CpuDensityEstimateRun.slot x.2.1 (cell.val / 2^w)) r = x.2.2.data offsets.1 ∧
      op (CpuDensityEstimateRun.slot x.2.1 (cell.val % 2^w)) c = x.2.2.data offsets.2.2 := by
  let a := application x
  let op : Fin a.operators.length := ⟨k.val, by simp [a,application]⟩
  obtain ⟨left,right,_⟩ := addresses a cell op r c valid
  intro d offsets
  refine ⟨fun i j => x.2.2.data (k.val * (d*d) + i*d + j), ?_, congrArg x.2.2.data left.symm,
    congrArg x.2.2.data right.symm⟩
  simp [application, d]

#print axioms coefficient

def Layout (w : Nat) (xs : List (Placement (Table Rat))) : Prop :=
  ∀ x ∈ xs, x.2.1.Nodup ∧ ∀ q ∈ x.2.1, q < w

theorem local_columns {w : Nat} {xs : List (Placement (Table Rat))}
    (valid : Layout w xs) (x : Placement (Table Rat)) (mem : x ∈ xs)
    (i j : Fin (2^w)) :
    let a := application x
    gram (.inr (DistributionInput.embed a)) i j =
      if Same x.2.1 i j then
        gram (.inr (a.operators.map (restrict x.2.1)))
          (atSlot x.2.1 i) (atSlot x.2.1 j)
      else 0 :=
  embedded (application x) (valid x mem).1 (valid x mem).2 i j

-- One ordered copy traversal supplies both premises of DensityFactory.same_call.
def copyPlan (copy : M → Except E (Table Rat)) (rows : List (Placement M)) :=
  rows.mapM fun (b,qs,k) => (copy k).map (b,qs, ·)

theorem lineage (copy : M → Except E (Table Rat)) (rows : List (Placement M))
    (xs : List (Placement (Table Rat))) (copied : copyPlan copy rows = .ok xs) :
    rows.mapM (fun row => (copy row.2.2).map (row.2.1, ·)) = .ok (xs.map Prod.snd) ∧
    xs.map (fun x => (x.1,x.2.1)) = rows.map (fun x => (x.1,x.2.1)) := by
  unfold copyPlan at copied
  induction rows generalizing xs with
  | nil => cases copied; exact ⟨rfl,rfl⟩
  | cons row rows ih =>
    obtain ⟨b,qs,k⟩ := row
    rw [List.mapM_cons] at copied ⊢
    cases h : copy k <;> simp only [h, Except.map, Bind.bind, Except.bind] at copied ⊢
    · contradiction
    split at copied <;> try contradiction
    rename_i rest ok
    cases copied
    obtain ⟨owners,order⟩ := ih rest ok
    simp only [Except.map] at owners
    simp [owners,order]; rfl

-- If a copy fails, the PyO3 owner traversal stops at the very same error.
theorem copy_refusal {R : Type} (r : Request (Circuit G) Input32 P T) (shots : Nat)
    (a : Leaves (Circuit G) Input32 P M Input32 (Table Rat) T E N R)
    (reached : 0 < shots ∨ r.mode = .estimate)
    (lookup : P → M) (state : Input32 × Option Nat) (err : E)
    (quota : a.quota r = .ok ()) (material : a.materialize r = .ok lookup)
    (prep : a.prepare r (initial r.input) (materialized r.placements lookup) = .ok state)
    (failed : copyPlan a.copy (materialized r.placements lookup) = .error err) :
    run r shots a = .error err := by
  apply (first_preparation_failure r shots err a reached).2.2.2 lookup state quota material prep
  generalize materialized r.placements lookup = rows at failed ⊢
  unfold copyPlan at failed
  induction rows with
  | nil => contradiction
  | cons row rows ih =>
    obtain ⟨b,qs,k⟩ := row
    rw [List.mapM_cons] at failed ⊢
    cases h : a.copy k
    · simp only [h, Except.map, Bind.bind, Except.bind] at failed ⊢
      cases failed; rfl
    simp only [h, Except.map, Bind.bind, Except.bind] at failed
    split at failed <;> try contradiction
    rename_i rest ok
    cases failed
    simp only [Except.map] at ih ⊢
    rw [ih ok]
    rfl

#print axioms copy_refusal

theorem sampler (l : ActualGpuSampler.Lane) (m : ActualGpuSampler.Lane → Machine G Rat N)
    (h : Host E) (r : Req G P) (shots : Nat) (a : Hooks G P M Rat E N)
    (limit : Option Nat) (lookup : P → M) (xs : List (Placement (Table Rat)))
    (positive : 0 < shots) (dev : r.device = device l)
    (mode : r.mode = .standard ∨ r.mode = .ideal) (prec : r.precision = .f32)
    (quota : a.quota r = .ok ()) (material : a.materialize r = .ok lookup)
    (prep : a.prepare r (initial r.input) (materialized r.placements lookup) =
      .ok ((initial r.input).getD .zero,limit))
    (copied : copyPlan a.copy (materialized r.placements lookup) = .ok xs)
    (valid : a.validate (native r ((initial r.input).getD .zero) xs limit) = .ok ())
    (sorted : xs.Pairwise (fun x y => x.1 ≤ y.1))
    (within : ∀ x ∈ xs, x.1 ≤ r.circuit.gates.length) :
    let q := native r ((initial r.input).getD .zero) xs limit
    xs.map (fun x => (x.1,x.2.1)) = r.placements.map (fun x => (x.1,x.2.1)) ∧
    ∃ groups, groups.length = r.circuit.gates.length+1 ∧ GpuDensityExecution.place 0 groups = xs ∧
      run r shots (attach l m h a) =
        publish r shots h a (((evolution (m l) q groups).mapError (Fault.native l)).bind
          (fun ρ => finish l (m l) ρ ((List.range (2^q.circuit.n)).map
            fun i => (ρ (i * 2^q.circuit.n + i)).1))) := by
  obtain ⟨owners,order⟩ := lineage _ _ _ copied
  refine ⟨by simpa [materialized, Function.comp_def] using order, ?_⟩
  have result := public_sampler l m h r shots a limit xs lookup _ positive dev mode prec
    quota material prep owners copied valid sorted within
  rcases mode with hm | hm <;>
    simpa only [native, hm, wantsDiagonal, ActualDensityFactory.sampleDiagonal,
      ↓reduceIte, prec, born] using result

#print axioms local_columns
#print axioms lineage
#print axioms sampler

-- Use the same execution as sampling. The scalar reducer indexes that
-- execution's row-major matrix, with the terms chosen by the public request.
open GpuDensityEstimate (Basis Effects Matrix)
abbrev Est G P M T E N :=
  Leaves (Circuit G) Input32 P M Input32 (Table Rat) T E (GpuDensityEstimate.Fault N) Matrix

def reduce (l : ActualGpuEstimate.Lane) (m : ActualGpuEstimate.Lane → Machine G Rat N T)
    (e : Effects T H N) (a : Est G P M T E N) : Est G P M T E N :=
  let bad := a.publicError .malformed
  {a with
    cpu := fun _ => .error .malformed
    metal := fun q => (DensityJoin.executor .metal (m .metal) q).mapError GpuDensityEstimate.Fault.native
    cuda := fun q => (DensityJoin.executor .cuda (m .cuda) q).mapError GpuDensityEstimate.Fault.native
    finish := fun q ρ => GpuDensityEstimate.finish l e ρ q.terms
    missing := bad, normalize := fun _ _ _ => .error bad
    weighted := GpuDensityEstimate.weight bad, draw := fun _ _ => .error bad}

theorem estimate (l : ActualGpuEstimate.Lane) (m : ActualGpuEstimate.Lane → Machine G Rat N T)
    (b : Basis T) (e : Effects T H N) (r : Request (Circuit G) Input32 P T)
    (a : Est G P M T E N) (limit : Option Nat) (lookup : P → M)
    (xs : List (Placement (Table Rat)))
    (dev : r.device = ActualGpuEstimate.device l)
    (mode : r.mode = .estimate) (prec : r.precision = .f32)
    (width : b.n = r.circuit.n)
    (quota : a.quota r = .ok ()) (material : a.materialize r = .ok lookup)
    (prep : a.prepare r (initial r.input) (materialized r.placements lookup) =
      .ok ((initial r.input).getD .zero,limit))
    (copied : copyPlan a.copy (materialized r.placements lookup) = .ok xs)
    (valid : a.validate (native r ((initial r.input).getD .zero) xs limit) = .ok ())
    (localRead : DensityJoin.Visible b e)
    (leaf : ∀ ρ t i, i < 2^r.circuit.n →
      e.leaf ρ t i = GpuDensityObservable.realProduct (t.elim (fun _ => (1,0)) b.phase i)
        (ρ i (t.elim id b.target i))) :
    let q := native r ((initial r.input).getD .zero) xs limit
    xs.map (fun x => (x.1,x.2.1)) = r.placements.map (fun x => (x.1,x.2.1)) ∧
    run r 0 (reduce l m e a) = GpuDensityEstimate.contract l b e r.terms a.publicError
      ((execute (DensityJoin.lane l) (m l) q).map (fun ρ i j => ρ (i * 2^r.circuit.n + j))) := by
  obtain ⟨owners,order⟩ := lineage _ _ _ copied
  refine ⟨by simpa [materialized, Function.comp_def] using order, ?_⟩
  have start := same_call r 0 (reduce l m e a) _ lookup (xs.map Prod.snd) xs limit
    (.inr mode) quota material prep owners copied valid
  have endAt := GpuDensityEstimate.public_estimate l b e r ((initial r.input).getD .zero)
    xs limit (DensityJoin.executor .metal (m .metal)) (DensityJoin.executor .cuda (m .cuda)) a.publicError dev mode prec
    (DensityJoin.scalar_transfer b e localRead) (by rw [width]; exact leaf)
  rw [start]
  cases l <;> simp only [dev, ActualGpuEstimate.device, mode, prec, native, wantsDiagonal,
    ActualDensityFactory.estimateDiagonal, Bool.false_eq_true, ↓reduceIte] at endAt ⊢
  all_goals
    refine Eq.trans ?_ endAt
    simp only [GpuDensityEstimate.publicRun, nativeFrame, choose, ActualDensityFactory.chosen,
      dev, ActualGpuEstimate.device, native, wantsDiagonal, mode, prec,
      ActualDensityFactory.estimateDiagonal, Bool.false_eq_true, ↓reduceIte, reduce,
      Except.mapError, Bind.bind, Except.bind]
    split <;> rename_i result <;> rw [result]

#print axioms estimate
end DistributionDensity
