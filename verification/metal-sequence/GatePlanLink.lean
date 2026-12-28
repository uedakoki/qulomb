import GatePlan

namespace GatePlan
open MetalAction MetalEntry MetalInterval MetalOrigin PlanModel

-- Keep complete ordered target lists, not just the largest matrix.
abbrev Targets := List (List Nat)
def dense (k : Key) : Source → Targets
  | .unitary qs .. => if qs.length ≥ (if k.cudaPath then 2 else 3) then [qs] else []
  | _ => []

def metalTargets : Work → Targets
  | .unitary (.unitary qs _) => [qs]
  | _ => []

def cudaTargets : StateAdmission.Op → Targets
  | .inl g => dense (.cuda true) g
  | .inr _ => []

private theorem partition (f : G → Family) (keep : G → Targets)
    (emit : Block G → Targets)
    (one : ∀ b, (∀ g ∈ b.payload, contract (f g) = b.kind) →
      emit b = b.payload.flatMap keep) (gs : List G) :
    (Refinement.collect f gs).flatMap emit = gs.flatMap keep := by
  rw [Refinement.collected]
  induction gs using plan.induct f with
  | case1 => simp [plan]
  | case2 g gs ih =>
    rw [plan,List.flatMap_cons,ih,one,← List.flatMap_append,next_partition]
    intro t ht
    cases h : contract (f g) <;> simp only [PlanModel.next,h] at ht ⊢
    all_goals
      rcases List.mem_cons.mp ht with rfl | tail
      · exact h
      · first | simpa [membership] using covers_run tail | contradiction

private def directTargets (g : Gate) := (direct (G := Gate) (view g)).flatMap metalTargets

private theorem metal_blocks (gs : List Gate) (f : Bool) :
    (jobs view target (MetalAction.blocks gs f)).flatMap metalTargets = gs.flatMap directTargets := by
  rw [jobs,selected_origin,List.flatMap_map,List.flatMap_assoc]
  cases f with
  | false => simp [MetalAction.blocks,List.flatMap_map,command,MetalInterval.dispatch]; rfl
  | true =>
    apply partition policy
    intro b typed
    have skip (kind : b.kind = .diagonal ∨ b.kind = .fused) :
        b.payload.flatMap directTargets = [] := by
      apply List.flatMap_eq_nil_iff.mpr
      intro g hg
      have h := typed g hg
      rcases kind with k | k <;> rw [k] at h <;> cases g <;> first | contradiction | rfl
    unfold command
    split
    · rename_i diag; rw [skip (.inl diag)]; rfl
    · rw [MetalInterval.dispatch]
      split
      · rename_i fused
        rw [skip (.inr fused),List.flatMap_map]
        exact List.flatMap_eq_nil_iff.mpr (fun _ _ => rfl)
      · rw [List.flatMap_assoc]; rfl

theorem metal_order (a : Arithmetic) (c : Circuit) (want : Bool) :
    (schedule (build a c)).flatMap metalTargets = c.gates.flatMap (dense (.metal c.fused want)) := by
  rw [schedule,metal_blocks]
  simp only [build,List.flatMap_map]
  apply congrArg (fun f => c.gates.flatMap f)
  funext g
  cases g with
  | unitary qs nd live m =>
    rcases qs with _ | ⟨q,_ | ⟨r,_ | ⟨t,ts⟩⟩⟩
    · contradiction
    · simp [classify,dense,Key.cudaPath]; split <;> rfl
    · simp [classify,dense,Key.cudaPath]; split <;> rfl
    · simp [classify,dense,Key.cudaPath]; rfl
  | pauli xs =>
    simp only [classify,dense]
    split
    · rfl
    · simp [directTargets,view,direct,List.flatMap_map,metalTargets]
  | _ => simp only [classify,dense]; first | rfl | split <;> rfl

theorem cuda_order (a : Arithmetic) (gs : List Source) :
    (StateAdmission.Fusion.lower a a.cast gs).flatMap cudaTargets =
      gs.flatMap (dense (.cuda true)) := by
  rw [StateAdmission.Fusion.lower,List.flatMap_assoc]
  apply partition (StateAdmission.Fusion.family a)
  intro b typed
  unfold StateAdmission.Fusion.block
  split
  · rename_i fused
    simp only [List.flatMap_map,cudaTargets]
    rw [List.flatMap_eq_nil_iff.mpr (fun _ _ => rfl)]
    symm
    apply List.flatMap_eq_nil_iff.mpr
    intro g hg
    have h := (typed g hg).trans fused
    cases g with
    | unitary qs nd live m =>
      rcases qs with _ | ⟨q,_ | ⟨r,_ | ⟨t,ts⟩⟩⟩
      · contradiction
      · rfl
      · by_cases diag : strict 4 m.atCell = true <;>
          simp [StateAdmission.Fusion.family,classify,diag,contract] at h
      · contradiction
    | _ => rfl
  · rw [List.flatMap_map]; rfl

def Program.targets : Program → Targets
  | .metal p => (schedule p).flatMap metalTargets
  | .cuda gs lowered => (lowered.getD (gs.map Sum.inl)).flatMap cudaTargets

def maximum (xs : Targets) (start : Nat := 0) :=
  xs.foldl (fun z qs => max z qs.length) start

private theorem scored (k : Key) (gs : List Source) (z : Nat) :
    ((gs.map (score k)).foldl max z)/2 = maximum (gs.flatMap (dense k)) (z/2) := by
  induction gs generalizing z with
  | nil => rfl
  | cons g gs ih =>
    rw [List.map_cons,List.foldl_cons,ih,List.flatMap_cons,maximum,maximum,List.foldl_append]
    apply congrArg (fun n => maximum (gs.flatMap (dense k)) n)
    cases g with
    | unitary qs nd live m =>
      by_cases h : qs.length ≥ (if k.cudaPath then 2 else 3)
      · cases e : m.double <;> simp [score,dense,h,e] <;> omega
      · simp [score,dense,h]
    | _ => simp [score,dense]

private theorem scheduled (js : List Work) (z : Nat) :
    (js.map arity).foldl max z = maximum (js.flatMap metalTargets) z := by
  induction js generalizing z with
  | nil => rfl
  | cons j js ih =>
    rw [List.map_cons,List.foldl_cons,ih,List.flatMap_cons,maximum,maximum,List.foldl_append]
    apply congrArg (fun n => maximum (js.flatMap metalTargets) n)
    cases j with
    | unitary t => cases t <;> simp [arity,metalTargets]
    | _ => simp [arity,metalTargets]

theorem resources (a : Arithmetic) (abi : ABI) (s : Body) (k : Key) (saved : Extra) :
    let p := image a abi s k saved
    p.code.targets = s.gates.flatMap (dense k) ∧
    p.peak / 2 = maximum p.code.targets ∧
    match p.code with
    | .metal plan =>
      p.peak / 2 = largest plan ∧ p.state = 8 * plan.len ∧
      p.diagonal = diagonalSize plan ∧ p.fusedScratch = hasFused plan
    | .cuda gs _ =>
      (p.peak ≠ 0 ↔ gs.any (fun g => (ShotGate.arity g).any (· ≥ 2)) = true) := by
  intro p
  have same : p.code.targets = s.gates.flatMap (dense k) := by
    cases k with
    | metal f want => exact metal_order a ⟨s.n,s.gates,f,.zero⟩ want
    | cuda f =>
      cases f with
      | false => simp only [p,image,program,Program.targets,Bool.false_eq_true,↓reduceIte,
          Option.getD,List.flatMap_map]; rfl
      | true => exact cuda_order a s.gates
  have size : p.peak / 2 = maximum p.code.targets := by
    rw [same]; exact scored k s.gates 0
  refine ⟨same,size,?_⟩
  cases k with
  | metal f want =>
    exact ⟨size.trans (scheduled _ 0).symm,rfl,rfl,rfl⟩
  | cuda f =>
    change (s.gates.map (score (.cuda f))).foldl max 0 ≠ 0 ↔
      s.gates.any (fun g => (ShotGate.arity g).any (· ≥ 2)) = true
    suffices aux : ∀ (gs : List Source) (z : Nat),
        (gs.map (score (.cuda f))).foldl max z ≠ 0 ↔
        z ≠ 0 ∨ gs.any (fun g => (ShotGate.arity g).any (· ≥ 2)) = true by
      simpa using aux s.gates 0
    intro gs
    induction gs with
    | nil => simp
    | cons g gs ih =>
      intro z
      rw [List.map_cons,List.foldl_cons,ih,List.any_cons]
      cases g with
      | unitary qs nd live m =>
        simp only [score,Key.cudaPath,↓reduceIte,ShotGate.arity,Option.any,
          Bool.or_eq_true,decide_eq_true_eq]
        by_cases h : 2 ≤ qs.length <;> simp [h,live]
      | _ => simp [score,ShotGate.arity]

-- Only the device result is returned here. Native state wrapping belongs to
-- the public caller. Materialization is reached after the CUDA plan checks.
abbrev Values := Option (List FusedMetal.C) ⊕ StateAdmission.Planes
abbrev Native (E : Type) := StateAdmission.Error E
abbrev Port (E Context : Type) := StateAdmission.Input E Context (Native E)

variable {s : Body} {E Context : Type} (a : Arithmetic) (abi : ABI) (q : Request s (Native E))
    (rt : Runtime) (port : Port E Context)
    (materialize : Start (2^s.n) → Except (Failure (Native E)) Unit)

def current (x : Start (2^s.n)) : Circuit := ⟨s.n,s.gates,q.key.fused,x⟩
def devicePort : Port E Context := { port with castWord := q.cast, expose := id }

def resume (code : Program) (x : Start (2^s.n)) : Except (Failure (Native E)) Values :=
  match code with
  | .metal p =>
    let run := DeviceResources.dispatch (steps p) (MetalEntry.visit rt) (MetalEntry.dispatch rt a)
      p (initial (current q x))
    ((run.bind fun live => MetalEntry.finish rt p.len q.key.readback (active live.owners)).mapError
      fun e => Failure.native (.reached (.inr e))).map Sum.inl
  | .cuda gs ops =>
    let dev := { devicePort q port with lower := fun _ => ops.getD [] }
    let c : Circuit := ⟨s.n,gs,ops.isSome,x⟩
    (materialize x).bind fun _ => ((StateAdmission.cuda dev a c).mapError Failure.native).map Sum.inr

def directCall : Except (Failure (Native E)) Values :=
  let c := current q q.current
  if q.key.cudaPath then
    (materialize q.current).bind fun _ =>
      ((StateAdmission.cuda (StateAdmission.Fusion.planned (devicePort q port) a) a c).mapError
        Failure.native).map Sum.inr
  else
    ((result rt a c q.key.readback).mapError fun e =>
      Failure.native (.reached (.inr e))).map Sum.inl

private theorem resumed :
    resume a q rt port materialize (program a s q.key) q.current =
      directCall a q rt port materialize := by
  unfold directCall resume current
  cases h : q.key with
  | metal f want => rfl
  | cuda f =>
    cases f <;>
      simp only [program,Key.cudaPath,Key.fused,Option.isSome,Option.getD,
        Bool.false_eq_true,↓reduceIte,StateAdmission.handoff] <;> rfl

-- Reuse lifecycle for all earlier failures. Here the cache choice has
-- succeeded, but the per-call resource table can still be the first error.
theorem same_request (last : Option (Key × Extra)) (saved : Extra)
    (admit : GateCache.HostSnapshot.admission GateCache.HostSnapshot.sourceAdmission (pre q) = .ok ())
    (built : (match last.bind fun v => if v.1 = q.key then some v.2 else none with
      | some e => Except.ok e
      | none => (construction a abi q).map fun _ => q.extra) = .ok saved) :
    let p := image a abi s q.key saved
    let run := call a abi q (resume a q rt port materialize) (installed a abi s last)
    p.code.targets = s.gates.flatMap (dense q.key) ∧ p.peak / 2 = maximum p.code.targets ∧
    run = (some (q.key,p),match HostSnapshot.copies (visit abi q p q.current) checks with
      | .error e => .error e
      | .ok _ => directCall a q rt port materialize) := by
  have h := lifecycle a abi q (resume a q rt port materialize) last
  dsimp only at h
  rw [admit] at h
  dsimp only at h
  have link := resources a abi s q.key saved
  refine ⟨link.1,link.2.1,?_⟩
  generalize last.bind (fun v => if v.1 = q.key then some v.2 else none) = hit at h built
  cases hit <;> simp only [resumed] at h built
  · rw [built] at h
    cases hr : HostSnapshot.copies (visit abi q (image a abi s q.key saved) q.current) checks <;>
      simpa only [hr] using h
  · cases built
    split <;> split at h <;> grind

-- A Metal host run owns one target array. The device can split it into
-- several jobs, with the final singleton dispatched in place.
private def mapped (f : Source → Gate) (b : Block Source) : Block Gate :=
  ⟨b.kind,b.payload.map f⟩

private theorem collected (f : Source → Gate) (gs : List Source) :
    Refinement.collect policy (gs.map f) =
      (Refinement.collect (policy ∘ f) gs).map (mapped f) := by
  rw [Refinement.collected,Refinement.collected]
  induction gs using plan.induct (policy ∘ f) with
  | case1 => simp [plan]
  | case2 g gs ih =>
    rw [List.map_cons,plan,plan,List.map_cons,← ih]
    cases h : contract (policy (f g)) <;>
      simp only [PlanModel.next,Function.comp_apply,h,List.takeWhile_map,List.dropWhile_map,
        mapped,List.map_cons] <;> rfl

private def scratch (js : List Work) := js.any fun j => j.stage == .fused
private def descriptors (js : List Work) := (js.map count).sum
def wide (a : Arithmetic) (b : Block Source) :=
  decide (b.kind = .fused) && decide (2 ≤ (StateAdmission.Fusion.targets a b.payload).length)
def phases (b : Block Source) := if b.kind = .diagonal then b.payload.length else 0

private theorem direct_flags (gs : List Gate) :
    let js := gs.flatMap fun g => direct (G := Gate) (view g)
    scratch js = false ∧ descriptors js = 0 := by
  induction gs with
  | nil => exact ⟨rfl,rfl⟩
  | cons g gs ih =>
    have one : ∀ v : View Atom,
        scratch (direct (G := Gate) v) = false ∧ descriptors (direct (G := Gate) v) = 0 := by
      intro v
      cases v with
      | pauli ts => induction ts <;> simp_all [direct,scratch,descriptors,Job.stage,count]
      | _ => exact ⟨rfl,rfl⟩
    have h := one (view g)
    simp only [scratch,descriptors,List.flatMap_cons,List.any_append,List.map_append,List.sum_append] at *
    simp [ih,h]

private theorem chunk_flags (ds : List (List Gate)) :
    let js := (MetalFusedOrder.borrowedChunks ds).map (Job.chunk (A := Atom))
    scratch js = decide (2 ≤ ds.length) ∧ descriptors js = 0 := by
  have zero (xs : List (List (List Gate))) :
      descriptors (xs.map (Job.chunk (A := Atom))) = 0 := by
    induction xs <;> simp_all [descriptors,count]
  refine ⟨?_,zero _⟩
  rw [MetalFusedOrder.actual_four_schedule]
  rcases ds with _ | ⟨x,_ | ⟨y,_ | ⟨z,_ | ⟨w,ws⟩⟩⟩⟩ <;> rfl

theorem metal_tables (s : Body) (abi : ABI) (saved : Extra) (want : Bool) :
    let p := image a abi s (.metal true want) saved
    let bs := GatePlan.blocks a s (.metal true want)
    p.fusedScratch = bs.any (wide a) ∧ p.diagonal = (bs.map phases).sum := by
  change scratch (jobs view target (Refinement.collect policy (s.gates.map (classify a true)))) =
    (Refinement.collect (policy ∘ classify a true) s.gates).any (wide a) ∧
    descriptors (jobs view target (Refinement.collect policy (s.gates.map (classify a true)))) =
    ((Refinement.collect (policy ∘ classify a true) s.gates).map phases).sum
  rw [collected]
  generalize Refinement.collect (policy ∘ classify a true) s.gates = bs
  induction bs with
  | nil => exact ⟨rfl,rfl⟩
  | cons b bs ih =>
    let js := MetalInterval.dispatch view target (command id (mapped (classify a true) b))
    have one : scratch js = wide a b ∧ descriptors js = phases b := by
      unfold js command mapped wide phases
      dsimp only
      split
      · rename_i diag
        simp [diag,MetalInterval.dispatch,scratch,descriptors,count,Job.stage]
      · rename_i nd
        rw [MetalInterval.dispatch]
        dsimp only
        split
        · rename_i fused
          have h := chunk_flags (groupsOf target (b.payload.map (classify a true))
            (((b.payload.map (classify a true)).map target).foldl remember []))
          simpa only [groupsOf,List.length_map,List.map_map,StateAdmission.Fusion.targets,
            fused,decide_true,Bool.true_and] using! h
        · rename_i other
          simpa [other] using direct_flags (b.payload.map (classify a true))
    simp only [jobs,selected_origin,List.map_cons,List.flatMap_cons,scratch,descriptors,
      List.any_append,List.map_append,List.sum_append,List.any_cons,List.sum_cons] at *
    unfold js at one
    rw [one.1,one.2,ih.1,ih.2]
    exact ⟨rfl,rfl⟩

#print axioms metal_order
#print axioms cuda_order
#print axioms resources
#print axioms metal_tables
#print axioms same_request
end GatePlan
