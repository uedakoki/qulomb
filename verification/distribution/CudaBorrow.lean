import MetalBorrow
import Mixed
import CudaPlanes

namespace DistributionCuda
open CudaSchedule DistributionMetalBorrow MetalEntry MetalNumeric
open PreparedHandoff PreparedHandoffSource PublicPairs DistributionOwner PreparedOwnership

-- Only original and optional unitary banks are addressable. CUDA fused singles update in place.
def pair (o : Owner) : Handle × Handle :=
  ((if o.1 then .unitary else .state,false),(if o.2 then .unitary else .state,true))

theorem separate (s : Storage) (o : Owner) :
    s.id (pair o).1 ≠ s.id (pair o).2 ∧
    ∀ im im', s.id (selectPlane im (pair o)) ≠
      s.id (selectPlane im' (pair (!o.1,!o.2))) := by
  constructor
  · intro eq
    exact Bool.false_ne_true (congrArg Prod.snd (s.id.injective eq))
  intro im im' eq
  have same := s.id.injective eq
  rcases o with ⟨x,y⟩
  cases im <;> cases im' <;> cases x <;> cases y <;> contradiction

abbrev Row (n : Nat) := Components n Rat

def read (s : Storage) (g time n : Nat) (o : Owner) : Row n :=
  fun i => snapshot (s.execution g time) (pair o) i.val

-- Local IO for one successful launch. Its destination is specified independently
-- of the two Rust handle swaps. No constraint on unused scratch or padding.
def Writes (s : Storage) (g n : Nat) (kernel : Row n → G → Row n) :
    Nat → Owner → List (Dispatch G) → Prop
  | _, _, [] => True
  | t, o, d::ds =>
    let dst := if swaps d then (!o.1,!o.2) else o
    (∀ i, read s g (t+1) n dst i = kernel (read s g t n o) (gateOf d) i) ∧
    Writes s g n kernel (t+1) (next o d) ds

theorem written (s : Storage) (g n : Nat) (kernel : Row n → G → Row n)
    (t : Nat) (o : Owner) (ds : List (Dispatch G)) (aligned : o.1 = o.2)
    (localIO : Writes s g n kernel t o ds) :
    let last := ds.foldl next o
    last.1 = last.2 ∧ read s g (t+ds.length) n last =
      (ds.map gateOf).foldl kernel (read s g t n o) := by
  induction ds generalizing t o with
  | nil => exact ⟨aligned,rfl⟩
  | cons d ds ih =>
    have moved : next o d = if swaps d then (!o.1,!o.2) else o := by
      rw [next,source_owners]
      rcases o with ⟨x,y⟩; cases d <;> cases x <;> cases y <;> rfl
    have same : (next o d).1 = (next o d).2 := by rw [moved]; split <;> simp [aligned]
    have step : read s g (t+1) n (next o d) = kernel (read s g t n o) (gateOf d) := by
      rw [moved]; exact funext localIO.1
    obtain ⟨h,eq⟩ := ih (t+1) _ same localIO.2
    rw [step,show t+1+ds.length = t+(d::ds).length by simp; omega] at eq
    exact ⟨h,eq⟩

-- The same final pair supplies read_one(real), read_one(imag) or prepare_f32.
theorem returned (s : Storage) (n : Nat) (kernel : Row n → CudaMixed.Command → Row n)
    (commands : List CudaMixed.Command) (fused : Bool) (input : Row n)
    (k : Bridge) (key host t terms : Nat) (attempt : DistributionOwner.Banks → Attempt) (counts : PreparedAccounting.Counters)
    (before : Registry) (release : Barrier) (runtime : Nat)
    (upload : read s k.generation 0 n (false,false) = input)
    (io : Writes s k.generation n kernel 0 (false,false) (CudaMixed.sourceCommands fused commands)) :
    let ds := CudaMixed.sourceCommands fused commands
    let last := ds.foldl next (false,false)
    let dest := pair last
    let stop := ds.length
    let x := prepare s (2^n) host counts dest
    let b := x.buffers
    let current := install .cuda k key before (.ok x)
    let call := attempt (s.client,s.id dest.1,s.id dest.2,2^n)
    let trace := runGuard call (phases (.terms terms))
    let hit := acquire current.1.slot key false none
    let use := fun addr => (runGuard (attempt addr) (phases (.terms terms))).2
    let mem := s.view (stop+trace.1.length) (2^n)
    let expected := commands.foldl kernel input
    last.1 = last.2 ∧
    s.id dest.1 ≠ s.id dest.2 ∧
    (∀ i : Fin (2^n), (s.cell stop k.generation s.client (s.id dest.1) i,
      s.cell stop k.generation s.client (s.id dest.2) i) = expected i) ∧
    (k.sync .cuda (b.client,b.real,b.imag) = .ok →
      k.box (issue k.generation .cuda host (store .cuda b) counts) = .ok t →
      k.wrap t = .ok () →
      (current.2 t).bind (general .cuda) = some (s.client,s.id dest.1,s.id dest.2,2^n) ∧
      disposeAt current.2 release runtime t =
        some (required .cuda32 t k.generation host b counts release runtime) ∧
      ((hit.1.handle.bind current.2).bind (general .cuda)).map use = some trace.2 ∧
      First call (phases (.terms terms)) trace.1 trace.2 ∧
      (Local s k.generation stop (2^n) trace.1 →
        ∀ i : Fin (2^n), (readAt .cuda current.2 mem t).amplitude i = expected i)) := by
  intro ds last dest stop x b current call trace hit use mem expected
  obtain ⟨aligned,final⟩ := written s _ n kernel 0 _ ds rfl io
  have order : ds.map gateOf = commands := by
    rw [show ds = _ from CudaMixed.source_order fused commands,List.map_map]
    have idgate : gateOf ∘ CudaMixed.independent = id := by funext c; cases c <;> rfl
    rw [idgate,List.map_id]
  rw [Nat.zero_add,order,upload] at final
  refine ⟨aligned,(separate s last).1,fun i => congrFun final i,?_⟩
  intro sync boxed wrapped
  have owner := ((retained .cuda k key before x release runtime sync).2.2 t boxed).2 wrapped
  have sent := (cached_borrow .cuda k key before x release runtime t use sync boxed wrapped).2.1
  refine ⟨owner.2.2.2.2.1,owner.2.2.2.2.2,sent,first _ _,?_⟩
  intro step i
  have quiet := untouched s k.generation stop (2^n) trace.1 dest step
  have data := (borrowed .cuda k key before x t mem sync boxed wrapped).2.2.2.2
  change readAt .cuda current.2 mem t = DistributionOwner.planes (mem k.generation)
    (b.client,b.real,b.imag,b.extent) at data
  rw [data]
  refine Eq.trans ?_ (congrFun final i)
  change _ = snapshot (s.execution k.generation stop) dest i.val
  rw [← stable s k.generation stop trace.1.length (2^n) dest quiet i.val i.isLt]
  simp [RetainedCpuPauli.Planes.amplitude,DistributionOwner.planes,mem,Storage.view,i.isLt,b,x,
    DistributionMetalBorrow.prepare,snapshot,Storage.execution]

def zeroRow (n : Nat) : Row n := fun i => (if i.val = 0 then 1 else 0,0)

theorem shot (s : Storage) (g n j : Nat) (kernel : Nat → Row n → (G ⊕ M) → Row n)
    (code : List (Dispatch G ⊕ M)) :
    let ds := code.map shotDispatch
    let start := j*(ds.length+1)
    let o := shotOwner ds j
    let after := shotOwner ds (j+1)
    o.1 = o.2 ∧ after.1 = after.2 ∧
    (read s g (start+1) n o = zeroRow n →
      Writes s g n (kernel j) (start+1) o ds →
      read s g ((j+1)*(ds.length+1)) n after =
        (ds.map gateOf).foldl (kernel j) (zeroRow n)) := by
  intro ds start o after
  refine ⟨shot_aligned ds j,shot_aligned ds (j+1),?_⟩
  intro init io
  have result := (written s g n (kernel j) (start+1) o ds (shot_aligned ds j) io).2
  rw [init,show start+1+ds.length = (j+1)*(ds.length+1) by
    rw [Nat.succ_mul]; unfold start; omega] at result
  exact result

#print axioms shot
#print axioms returned
end DistributionCuda
