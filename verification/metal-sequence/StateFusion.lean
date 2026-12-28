import StateRows

namespace StateAdmission.Fusion
open MetalEntry MetalAction MetalInterval MetalOrigin MetalFusedOrder PlanModel
open FusedMetal FusedMetal.Wide MetalNumeric

-- CUDA has no diagonal runs. Keep the original Source at every barrier,
-- including the two-target matrices that use a different Metal launcher.
def family (a : Arithmetic) (g : Source) : Family :=
  match classify a true g with
  | .pair _ => .notDiagonal true
  | .phase _ => .eligible false
  | _ => .notDiagonal false

def single (a : Arithmetic) (g : Source) := entry (classify a true g)
def pin (a : Arithmetic) (g : Source) := (single a g).1
def targets (a : Arithmetic) (gs : List Source) := (gs.map (pin a)).foldl remember []
def groupsFor (a : Arithmetic) (gs : List Source) := groupsOf (pin a) gs (targets a gs)
def matrices (a : Arithmetic) (gs : List Source) := gs.map (classify a true)

def block (a : Arithmetic) (rnd : Rat → Rat) (b : Block Source) : List Op :=
  if b.kind = .fused then
    (groupsFor a b.payload).map fun gs => .inr (packed rnd (matrices a gs))
  else b.payload.map Sum.inl

def lower (a : Arithmetic) (rnd : Rat → Rat) (gs : List Source) :=
  (Refinement.collect (family a) gs).flatMap (block a rnd)

def step (a : Arithmetic) (x : State) (g : Source) := ShotGate.exactGate (ShotGate.gateView a .cuda g) x
def issued (a : Arithmetic) (x : State) (op : Op) := ShotGate.exactGate (model a op) x

theorem local_matrix (a : Arithmetic) (g : Source) (ok : contract (family a g) = .fused)
    (x : State) : step a x g = applyAt (single a g).2 (pin a g) x := by
  cases g with
  | unitary qs nd live m =>
    rcases qs with _ | ⟨q,_ | ⟨t,_ | ⟨u,us⟩⟩⟩
    · contradiction
    · by_cases diag : strict 2 m.atCell = true
      · simp [family,classify,diag,contract] at ok
      · simp [step,ShotGate.gateView,classify,single,pin,diag,entry,view,ShotGate.exactGate,act]
    · by_cases diag : strict 4 m.atCell = true <;> simp [family,classify,diag,contract] at ok
    · contradiction
  | named q k =>
    by_cases diag : eligible k = true
    · simp [family,classify,diag,contract] at ok
    · simp [step,ShotGate.gateView,classify,single,pin,diag,entry,view,ShotGate.exactGate,act]
  | pauli xs | rotation xs _ =>
    by_cases diag : allZ xs = true <;> simp [family,classify,diag,contract] at ok
  | controlled _ _ _ m =>
    by_cases diag : strict 2 m = true <;> simp [family,classify,diag,contract] at ok
  | _ => contradiction

theorem stable (a : Arithmetic) (gs : List Source)
    (valid : ∀ g ∈ gs, contract (family a g) = .fused) (x : State) :
    (groupsFor a gs).flatten.foldl (step a) x = gs.foldl (step a) x := by
  let v := fun g : Source => View.single g
  have h : Independent (step a) v (pin a) ⟨.fused,gs⟩ := by
    intro _ g hg k hk diff s
    change step a (step a s g) k = step a (step a s k) g
    simp only [local_matrix a g (valid g hg),local_matrix a k (valid k hk)]
    exact commute_at _ _ diff _ _ _
  have eq := interval _ _ _ _ h x
  simp only [command,reduceCtorEq,↓reduceIte,MetalInterval.dispatch,List.foldl_map,meaning,
    List.foldl_flatten,v] at eq
  unfold groupsFor targets
  rw [← groups_flatten (ActualMetalFusedOrder.width - 1) (groupsOf ..)]
  simp only [List.foldl_flatten,List.foldl_map]
  exact eq

private theorem nonempty (a : Arithmetic) (gs ds : List Source)
    (mem : ds ∈ groupsFor a gs) : ds ≠ [] := by
  obtain ⟨q,hq,rfl⟩ := List.mem_map.mp mem
  have hit : q ∈ gs.map (pin a) := by
    simpa using ((inventory [] (gs.map (pin a)) (by simp)).2 q).mp hq
  obtain ⟨g,h,rfl⟩ := List.mem_map.mp hit
  exact List.ne_nil_of_mem (show g ∈ gs.filter (fun k => pin a k == pin a g) by simp [h])

theorem group (a : Arithmetic) (gs : List Source)
    (valid : ∀ g ∈ gs, contract (family a g) = .fused)
    (ds : List Source) (mem : ds ∈ groupsFor a gs) (x : State) :
    issued a x (.inr (packed id (matrices a ds))) = ds.foldl (step a) x := by
  have live := nonempty a gs ds mem
  obtain ⟨q,_,rfl⟩ := List.mem_map.mp mem
  let ys := gs.filter fun g => pin a g == q
  have same : ∀ m ∈ (matrices a ys).map entry, m.1 = q := by
    intro m hm
    obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hm
    obtain ⟨g,hg,rfl⟩ := List.mem_map.mp ht
    exact beq_iff_eq.mp (List.mem_filter.mp hg).2
  have eq := assembled _ q same (by simpa [matrices,ys] using live) x
  rw [packed_id]
  change applyAt (assemble ((matrices a ys).map entry)).2
    (assemble ((matrices a ys).map entry)).1 x = ys.foldl (step a) x
  rw [eq.1,eq.2]
  have aux (zs : List Source) (sub : ∀ g ∈ zs, g ∈ gs) (v : State) :
      forward ((matrices a zs).map entry) v = zs.foldl (step a) v := by
    induction zs generalizing v with
    | nil => rfl
    | cons g zs ih =>
      rw [List.foldl_cons,local_matrix a g (valid g (sub g (by simp)))]
      exact ih (fun t ht => sub t (by simp [ht])) _
  exact aux ys (fun g h => (List.mem_filter.mp h).1) x

theorem original (a : Arithmetic) (gs : List Source) (x : State) :
    (lower a id gs).foldl (issued a) x = gs.foldl (step a) x := by
  unfold lower
  rw [Refinement.collected]
  induction gs using plan.induct (family a) generalizing x with
  | case1 => simp [plan]
  | case2 g gs ih =>
    let b := (PlanModel.next (family a) g gs).1
    rw [plan,List.flatMap_cons,List.foldl_append,ih]
    have one : (block a id b).foldl (issued a) x = b.payload.foldl (step a) x := by
      unfold block
      split
      · rename_i fused
        have valid : ∀ k ∈ b.payload, contract (family a k) = .fused := by
          cases h : contract (family a g) <;> simp [b,PlanModel.next,h] at fused ⊢
          intro k hk
          simpa [membership] using covers_run hk
        rw [← stable a b.payload valid x,List.foldl_map,List.foldl_flatten]
        generalize he : groupsFor a b.payload = ds
        have sub : ∀ d ∈ ds, d ∈ groupsFor a b.payload := by rw [he]; simp
        clear he
        induction ds generalizing x with
        | nil => rfl
        | cons d ds ih =>
          rw [List.foldl_cons,List.foldl_cons,group a _ valid d (sub d (by simp)) x]
          exact ih _ (fun t ht => sub t (by simp [ht]))
      · rw [List.foldl_map]; rfl
    rw [one,← List.foldl_append]
    exact congrArg (fun l => List.foldl (step a) x l) (next_partition (family a) g gs)

-- Specialize the existing normal route, including its error and owner paths.
def planned (q : Input E Context P) (a : Arithmetic) := { q with lower := lower a a.cast }

def runs (a : Arithmetic) (gs : List Source) :=
  (Refinement.collect (family a) gs).flatMap fun b =>
    if b.kind = .fused then groupsFor a b.payload else []

def hostOK (a : Arithmetic) (gs : List Source) :=
  (runs a gs).all fun ds => hostFold a.cast ((matrices a ds).map entry)

theorem coefficients (a : Arithmetic) (gs : List Source) (ok : hostOK a gs = true)
    (ds : List Source) (mem : ds ∈ runs a gs) :
    Assembly a.cast ((matrices a ds).map entry) (packed a.cast (matrices a ds)) := by
  apply assembly _ _ _ (List.all_eq_true.mp ok ds mem)
  obtain ⟨b,_,h⟩ := List.mem_flatMap.mp mem
  split at h
  · simpa [matrices] using nonempty a _ _ h
  · contradiction

def reference (a : Arithmetic) (c : Circuit) := c.gates.foldl (step a) (input c)
def trace (a : Arithmetic) (c : Circuit) :=
  (StateAdmission.rows a (lower a a.cast c.gates)).foldl ShotGate.next (MetalNumeric.lift ∘ input c)

-- Both host differences depend on the source alone. The first isolates
-- storage of fused products, the second is the original coefficient cast.
def budget (a : Arithmetic) (c : Circuit) (i : Nat) (im : Bool) :=
  let fused := component im ((lower a a.cast c.gates).foldl (issued a) (input c) i)
  let serial := component im ((lower a id c.gates).foldl (issued a) (input c) i)
  cost ε (selectPlane im (trace a c i)) +
    (|fused - serial| + |serial - component im (reference (base a) c i)|)

theorem same_call (q : Input E Context P) (a : Arithmetic) (c : Circuit) (ctx : Context) (b out : Banks)
    (op : ShotGate.Ops) (f : GateRoundoff.Format) (laws : ShotGate.Laws op f) (rate : Rate f)
    (mem : StateAdmission.Memory) (enabled : c.fused = true)
    (started : start (planned q a) c = .ok (ctx,b))
    (sent : execute a (q.launch ctx) c.n (lower a a.cast c.gates) 0 b = .ok out)
    (src : ShotGate.FiniteRow (row c.n) (load mem b))
    (uploaded : ∀ j, j < 2^c.n → ShotGate.state (row c.n) (load mem b) j = input c j)
    (host : hostOK a c.gates = true)
    (domain : ShotGate.rowCheck op f (row c.n) (MetalNumeric.lift ∘ input c)
      (StateAdmission.rows a (lower a a.cast c.gates)) = true) :
    cuda (planned q a) a c =
      ((q.fence ctx out.1).bind fun _ => q.read ctx (2^c.n) out.1).mapError q.expose ∧
    (∀ ds ∈ runs a c.gates, Assembly a.cast ((matrices a ds).map entry)
      (packed a.cast (matrices a ds))) ∧
    ∃ last, stored a op (q.launch ctx) c.n (lower a a.cast c.gates) 0 b mem = .ok last ∧
      ShotGate.FiniteRow (row c.n) (load last out) ∧
      ∀ i, i < 2^c.n → ∀ im,
        |component im (ShotGate.state (row c.n) (load last out) i) -
          component im (reference (base a) c i)| ≤ budget a c i im := by
  have route : ops (planned q a) c.gates c.fused = lower a a.cast c.gates := by
    rw [enabled]; rfl
  have h := returned (planned q a) a c ctx b out op f laws rate mem started
    (by rw [route]; exact sent) src uploaded (by rw [route]; exact domain)
  dsimp only at h
  rw [route] at h
  obtain ⟨finish,last,done,fin,near,action⟩ := h
  refine ⟨finish,coefficients a c.gates host,last,done,fin,?_⟩
  intro i hi im
  change exactPlane (trace a c) = (lower a a.cast c.gates).foldl (issued a) (input c) at action
  unfold budget
  rw [← action,original]
  apply (abs_sub_le _ (component im (exactPlane (trace a c) i)) _).trans
  apply add_le_add _ (abs_sub_le _ (component im (reference a c i)) _)
  cases im <;> exact near i hi _

-- Both gates are fusible on CUDA. Reversing their order changes lane one.
theorem order_sensitive :
    let a : Arithmetic := ⟨id,id,fun _ => (0,1)⟩
    let x : State := fun i => if i = 0 then (1,0) else (0,0)
    let run := fun gs => (lower a id gs).foldl (issued a) x 1
    run [.named 0 .X,.named 0 .H] ≠ run [.named 0 .H,.named 0 .X] := by
  intro a x run
  unfold run
  rw [original,original]
  decide +kernel +revert

#print axioms order_sensitive
#print axioms original
#print axioms coefficients
#print axioms same_call
end StateAdmission.Fusion
