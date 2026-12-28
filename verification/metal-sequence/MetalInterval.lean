import MixedOrigin
import MetalChunks

namespace MetalInterval
open PlanModel MetalSchedule MetalOrigin MetalFusedOrder

variable {G A V T H E : Type}

-- Target descriptors carry their ordered source subsequences, not a claim
-- that the rounded matrix is the exact product.
def remember (ts : List Nat) (t : Nat) := if t ∈ ts then ts else ts ++ [t]

theorem inventory (ts xs : List Nat) (h : ts.Nodup) :
    (xs.foldl remember ts).Nodup ∧ ∀ t, t ∈ xs.foldl remember ts ↔ t ∈ ts ∨ t ∈ xs := by
  induction xs generalizing ts with
  | nil => simp [h]
  | cons x xs ih =>
    by_cases hx : x ∈ ts
    · rw [List.foldl_cons, remember, ite_eq_left hx]
      obtain ⟨nodup, mem⟩ := ih ts h
      refine ⟨nodup, fun t => ?_⟩
      rw [mem, List.mem_cons]
      by_cases eq : t = x <;> simp_all
    · rw [List.foldl_cons, remember, ite_eq_right hx]
      obtain ⟨nodup, mem⟩ := ih (ts ++ [x]) (by simp [List.nodup_append, h]; rintro a mem rfl; contradiction)
      exact ⟨nodup, fun t => by simp [mem, or_assoc]⟩

def groupsOf (target : G → Nat) (gs : List G) (ts : List Nat) :=
  ts.map fun t => gs.filter fun g => target g == t

-- Move a gate across earlier, different targets only. In particular the
-- proof never commutes two operations at the same target.
private theorem reorder (act : T → G → T) (target : G → Nat) (gs : List G)
    (ts : List Nat) (unique : ts.Nodup) (covers : ∀ g ∈ gs, target g ∈ ts)
    (comm : ∀ a ∈ gs, ∀ b ∈ gs, target a ≠ target b →
      ∀ x, act (act x a) b = act (act x b) a) (x : T) :
    (groupsOf target gs ts).flatten.foldl act x = gs.foldl act x := by
  induction gs generalizing x with
  | nil =>
    have empty : (groupsOf target [] ts).flatten = [] := by
      clear unique covers comm
      induction ts <;> simp_all [groupsOf]
    rw [empty]
  | cons a gs ih =>
    have move (us : List Nat) (hu : us.Nodup) (ha : target a ∈ us) (v : T) :
        (groupsOf target (a :: gs) us).flatten.foldl act v =
          (groupsOf target gs us).flatten.foldl act (act v a) := by
      induction us generalizing v with
      | nil => contradiction
      | cons t us next =>
        obtain ⟨fresh, rest⟩ := List.nodup_cons.mp hu
        by_cases same : target a = t
        · have skip : groupsOf target (a :: gs) us = groupsOf target gs us := by
            apply List.map_congr_left
            intro u member
            have ne : t ≠ u := by rintro rfl; contradiction
            simp [same, ne]
          simp only [groupsOf, List.map_cons, List.flatten_cons] at skip ⊢
          simp [same, skip]
        · let front := gs.filter fun g => target g == t
          have through (ys : List G) (subset : ∀ b ∈ ys, b ∈ gs ∧ target b = t) (z : T) :
              ys.foldl act (act z a) = act (ys.foldl act z) a := by
            induction ys generalizing z with
            | nil => rfl
            | cons b bs tail =>
              obtain ⟨mem, eq⟩ := subset b (by simp)
              simp only [List.foldl_cons]
              rw [comm a (by simp) b (by simp [mem]) (by rwa [eq])]
              exact tail (fun c hc => subset c (by simp [hc])) _
          have cross := through front (by simp [front]) v
          have later := next rest ((List.mem_cons.mp ha).resolve_left same) (front.foldl act v)
          simpa [groupsOf, front, same, List.foldl_append, cross] using later
    rw [move ts unique (covers a (by simp)), List.foldl_cons]
    exact ih (fun g h => covers g (by simp [h]))
      (fun b hb c hc => comm b (by simp [hb]) c (by simp [hc])) _

-- The view is taken after the one- and two-target fast paths. A Pauli
-- product has one in-place attempt per factor, including the empty case.
inductive View (A : Type) where
  | single (a : A)
  | pauli (factors : List A)
  | unitary (a : A)

inductive Job (G A : Type) where
  | single (a : A)
  | unitary (a : A)
  | diagonal (gates : List G)
  | chunk (targets : List (List G))

def Job.stage : Job G A → Stage
  | .unitary _ => .unitary
  | .chunk (_ :: _ :: _) => .fused
  | _ => .inPlace

def direct : View A → List (Job G A)
  | .single a => [.single a]
  | .unitary a => [.unitary a]
  | .pauli as => as.map Job.single

def dispatch (view : G → View A) (target : G → Nat) : Command G G → List (Job G A)
  | .run gs => [.diagonal gs]
  | .barrier b =>
    if b.kind = .fused then
      let gs := b.payload
      (borrowedChunks (groupsOf target gs ((gs.map target).foldl remember []))).map Job.chunk
    else b.payload.flatMap fun g => direct (view g)

def gate (act : T → A → T) (view : G → View A) (x : T) (g : G) : T :=
  match view g with
  | .single a | .unitary a => act x a
  | .pauli as => as.foldl act x

def meaning (act : T → A → T) (view : G → View A) (x : T) : Job G A → T
  | .single a | .unitary a => act x a
  | .diagonal gs => gs.foldl (gate act view) x
  | .chunk ds => ds.flatten.foldl (gate act view) x

private theorem plain (act : T → A → T) (view : G → View A) (gs : List G) (x : T) :
    (gs.flatMap fun g => direct (G := G) (view g)).foldl (meaning act view) x =
      gs.foldl (gate act view) x := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih =>
    rw [List.flatMap_cons, List.foldl_append, ih, List.foldl_cons]
    unfold gate
    cases view g with
    | single | unitary => rfl
    | pauli as => simp [direct, List.foldl_map, meaning]

private theorem chunks (act : T → A → T) (view : G → View A)
    (ds : List (List (List G))) (x : T) :
    (ds.map Job.chunk).foldl (meaning act view) x =
      ds.flatten.flatten.foldl (gate act view) x := by
  induction ds generalizing x with
  | nil => rfl
  | cons d ds ih => simp [meaning, ih, List.foldl_append]

def Independent (act : T → A → T) (view : G → View A) (target : G → Nat) (b : Block G) :=
  b.kind = .fused → ∀ a ∈ b.payload, ∀ c ∈ b.payload, target a ≠ target c →
    ∀ x, gate act view (gate act view x a) c = gate act view (gate act view x c) a

theorem interval (act : T → A → T) (view : G → View A) (target : G → Nat)
    (b : Block G) (indep : Independent act view target b) (x : T) :
    (dispatch view target (command id b)).foldl (meaning act view) x =
      b.payload.foldl (gate act view) x := by
  unfold command
  split
  · simp [dispatch, meaning]
  · rw [dispatch]
    split
    · rename_i fused
      rw [chunks, borrowedChunks, groups_flatten]
      obtain ⟨uniq, mem⟩ := inventory [] (b.payload.map target) (by simp)
      exact reorder _ _ _ _ uniq (fun g hg => (mem _).mpr (.inr (List.mem_map_of_mem hg)))
        (indep fused) x
    · exact plain _ _ _ _

def jobs (view : G → View A) (target : G → Nat) (blocks : List (Block G)) :=
  (selected id blocks).flatMap (dispatch view target)

theorem original (act : T → A → T) (view : G → View A) (target : G → Nat)
    (blocks : List (Block G)) (indep : ∀ b ∈ blocks, Independent act view target b) (x : T) :
    (jobs view target blocks).foldl (meaning act view) x =
      (blocks.flatMap Block.payload).foldl (gate act view) x := by
  unfold jobs
  rw [selected_origin]
  induction blocks generalizing x with
  | nil => rfl
  | cons b bs ih =>
    rw [List.map_cons, List.flatMap_cons, List.foldl_append, interval _ _ _ _ (indep b (by simp)),
      ih (fun c hc => indep c (by simp [hc])), List.flatMap_cons, List.foldl_append]

-- The host assembles target matrices *before* taking chunks, whereas
-- provenance keeps the source gates until after splitting. Both give the
-- same launch arguments for any representation of the coefficients.
inductive Request (A D M : Type) where
  | single (a : A)
  | unitary (a : A)
  | diagonal (slots : List D)
  | matrix (m : M)
  | fused (matrices : List M)

variable {D M : Type}

def requestChunk : List M → Request A D M
  | [m] => .matrix m
  | ms => .fused ms

def encode (slot : G → D) (pack : List G → M) : Job G A → Request A D M
  | .single a => .single a
  | .unitary a => .unitary a
  | .diagonal gs => .diagonal (gs.map slot)
  | .chunk ds => requestChunk (ds.map pack)

private theorem map_chunks (f : G → M) (xs : List G) :
    borrowedChunks (xs.map f) = (borrowedChunks xs).map (List.map f) := by
  rw [actual_four_schedule, actual_four_schedule]
  rcases xs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, rest⟩⟩⟩⟩
  · rfl
  · rfl
  · rfl
  · rfl
  · have tail := map_chunks f rest
    rw [actual_four_schedule, actual_four_schedule] at tail
    simp only [List.map_cons, List.map_nil, fourSchedule, tail]
termination_by xs.length
decreasing_by simp; omega

def emitted (view : G → View A) (target : G → Nat) (pack : List G → M) :
    Command G D → List (Request A D M)
  | .run slots => [.diagonal slots]
  | .barrier b =>
    if b.kind = .fused then
      let gs := b.payload
      let matrices := (groupsOf target gs ((gs.map target).foldl remember [])).map pack
      (borrowedChunks matrices).map requestChunk
    else b.payload.flatMap fun g => match view g with
      | .single a => [.single a]
      | .unitary a => [.unitary a]
      | .pauli as => as.map Request.single

theorem arguments (view : G → View A) (target : G → Nat) (slot : G → D)
    (pack : List G → M) (bs : List (Block G)) :
    (selected slot bs).flatMap (emitted view target pack) =
      (jobs view target bs).map (encode slot pack) := by
  unfold jobs
  rw [selected_origin, selected_origin, List.map_flatMap, List.flatMap_map, List.flatMap_map]
  congr 1
  funext b
  unfold command
  split
  · simp [emitted, dispatch, encode]
  · simp only [emitted, dispatch]
    split
    · simp [map_chunks, List.map_map, Function.comp_def, encode]
    · rw [List.map_flatMap]
      congr 1
      funext g
      cases view g <;> simp [direct, encode, List.map_map, Function.comp_def]

-- Source payloads name the operation. The port returns the result of this
-- attempt, including any refusal at the host boundary. No retry is modeled.
abbrev Send (G A V H E : Type) := Job G A → H × H → H × H → V → Except E V

def active (p : Owners H) := (p.1.active, p.2.active)

-- Kernel output arguments are selected before the post-success swaps.
def destination (p : Owners H) : Stage → H × H
  | .inPlace => active p
  | .fused => (p.1.fused, p.2.fused)
  | .unitary => (p.1.unitary, p.2.unitary)

theorem destination_live (p : Owners H) (k : Stage) :
    active (advance p k) = destination p k := by cases k <;> rfl

def attempt (send : Send G A V H E) (j : Job G A) (s : Live V H) : Except E (Live V H) :=
  let next := advance s.owners j.stage
  (send j (active s.owners) (destination s.owners j.stage) s.value).map fun v => ⟨v, next⟩

def run (send : Send G A V H E) (s : Live V H) (js : List (Job G A)) :=
  tryStages s (js.map (attempt send))

private theorem append (send : Send G A V H E) (s : Live V H) (xs ys : List (Job G A)) :
    run send s (xs ++ ys) = (run send s xs).bind fun u => run send u ys := by
  induction xs generalizing s with
  | nil => rfl
  | cons j js ih =>
    simp only [run, List.cons_append, List.map_cons, tryStages] at ih ⊢
    cases attempt send j s with
    | error => rfl
    | ok u => exact ih u

-- Build the receipt one accepted launch at a time. A failed attempt never
-- issues a success receipt, even after earlier chunks have changed owners.
def issue (send : Send G A V H E) (s : Live V H) :
    List (Job G A) → Except E (Completed V H)
  | [] => .ok ⟨s.value, []⟩
  | j :: js => (attempt send j s).bind fun next =>
      (issue send next js).map fun r =>
        ⟨r.value, ⟨j.stage, s.owners, next.owners⟩ :: r.submissions⟩

private theorem receipt (send : Send G A V H E) (s : Live V H) (js : List (Job G A)) :
    ((issue send s js).map fun r => Live.mk r.value (submittedOwners s.owners r.submissions)) =
      run send s js := by
  induction js generalizing s with
  | nil => rfl
  | cons j js ih =>
    rw [issue, run, List.map_cons, tryStages]
    cases attempt send j s with
    | error => rfl
    | ok u =>
      change ((issue send u js).map _).map _ = run send u js
      rw [← ih]
      cases issue send u js <;> rfl

def call (view : G → View A) (target : G → Nat) (send : Send G A V H E) : Call G G V H E :=
  fun _ cmd s => issue send s (dispatch view target cmd)

theorem actual (view : G → View A) (target : G → Nat) (send : Send G A V H E)
    (s : Live V H) (bs : List (Block G)) :
    tryStages s (routed id (call view target send) bs) = run send s (jobs view target bs) := by
  rw [routed_origin, jobs, selected_origin]
  induction bs generalizing s with
  | nil => rfl
  | cons b bs ih =>
    rw [List.map_cons, tryStages, List.map_cons, List.flatMap_cons, append]
    unfold launch call
    rw [receipt]
    cases run send s (dispatch view target (command id b)) with
    | error => rfl
    | ok u => exact ih u

def Request.stage : Request A D M → Stage
  | .unitary _ => .unitary
  | .fused (_ :: _ :: _) => .fused
  | _ => .inPlace

-- Bind the very same attempted port, with its errors and both handle pairs,
-- to the independently encoded upload/assembly order.
theorem transmitted (view : G → View A) (target : G → Nat) (slot : G → D)
    (pack : List G → M) (bs : List (Block G)) (s : Live V H)
    (port : Request A D M → H × H → H × H → V → Except E V) :
    let requests := (selected slot bs).flatMap (emitted view target pack)
    tryStages s (routed id (call view target (port ∘ encode slot pack)) bs) =
      tryStages s (requests.map fun r u =>
        (port r (active u.owners) (destination u.owners r.stage) u.value).map fun v =>
          ⟨v, advance u.owners r.stage⟩) := by
  intro requests
  unfold requests
  rw [actual, arguments, run, List.map_map]
  have stage (j : Job G A) : (encode slot pack j).stage = j.stage := by
    cases j with
    | chunk ds => rcases ds with _ | ⟨a, _ | ⟨b, rest⟩⟩ <;> rfl
    | _ => rfl
  simp only [Function.comp_def, stage]
  rfl

theorem first_error (send : Send G A V H E) (s : Live V H) (js : List (Job G A)) (e : E) :
    run send s js = .error e ↔
      ∃ before j after u, js = before ++ j :: after ∧ run send s before = .ok u ∧
        send j (active u.owners) (destination u.owners j.stage) u.value = .error e := by
  constructor
  · induction js generalizing s with
    | nil => intro h; cases h
    | cons j js ih =>
      rw [run, List.map_cons, tryStages]
      cases step : attempt send j s with
      | error err =>
        intro bad
        cases bad
        refine ⟨[], j, js, s, rfl, rfl, ?_⟩
        unfold attempt at step
        cases h : send j (active s.owners) (destination s.owners j.stage) s.value <;>
          simp_all [Except.map]
      | ok u =>
        intro bad
        obtain ⟨pre, k, post, v, eq, reached, failed⟩ := ih u bad
        refine ⟨j :: pre, k, post, v, by simp [eq], ?_, failed⟩
        rw [run, List.map_cons, tryStages, step]
        exact reached
  · rintro ⟨pre, j, post, u, rfl, reached, failed⟩
    rw [append, reached]
    change run send u (j :: post) = _
    rw [run, List.map_cons, tryStages, attempt]
    simp [failed, Except.map, Except.bind]

-- The final read uses the destination of the last successful attempt,
-- including a singleton after a multi-target chunk.
theorem returned (view : G → View A) (target : G → Nat) (send : Send G A V H E)
    (bs : List (Block G)) (s out : Live V H) (issued : List (H × H))
    (owned : Owns issued s.owners)
    (read : H → H → V → Except E (List C × List C))
    (done : tryStages s (routed id (call view target send) bs) = .ok out) :
    let trace := sourceSubmissions s.owners ((jobs view target bs).map Job.stage)
    out.owners = submittedOwners s.owners trace ∧
      issuedPair issued out.owners.1.active out.owners.2.active ∧
      publish read out = (read out.owners.1.active out.owners.2.active out.value).map
        (fun (re, im) => re.zip im) := by
  intro trace
  rw [actual] at done
  have banks (js : List (Job G A)) (u : Live V H) (ran : run send u js = .ok out) :
      out.owners = submittedOwners u.owners (sourceSubmissions u.owners (js.map Job.stage)) := by
    induction js generalizing u with
    | nil => cases ran; rfl
    | cons j js ih =>
      rw [run, List.map_cons, tryStages, attempt] at ran
      cases h : send j (active u.owners) (destination u.owners j.stage) u.value with
      | error => simp [h, Except.map, Except.bind] at ran
      | ok v =>
        exact ih ⟨v, advance u.owners j.stage⟩ (by
          simpa [run, h, Except.map, Except.bind] using ran)
  have owner := banks _ _ done
  refine ⟨owner, ?_, rfl⟩
  rw [owner]
  exact (submitted_public read out.value owned (trace_source _ _)).1

-- Only actual successful primitive calls need an arithmetic interpretation.
-- No correspondence between a failed chunk and a fictitious failed gate.
theorem circuit (view : G → View A) (target : G → Nat) (send : Send G A V H E)
    (policy : G → Family) (gs : List G) (fused : Bool) (s : Live V H)
    (act : T → A → T) (x : T) (rel : V → T → Prop) (start : rel s.value x)
    (indep : fused = true → ∀ b ∈ Refinement.collect policy gs, Independent act view target b) :
    let bs := if fused then Refinement.collect policy gs
      else gs.map fun g => Block.mk .otherBarrier [g]
    let js := jobs view target bs
    let raw := tryStages s (routed id (call view target send) bs)
    (∀ pre j post u v t, js = pre ++ j :: post → run send s pre = .ok u → rel u.value t →
      send j (active u.owners) (destination u.owners j.stage) u.value = .ok v →
      rel v (meaning act view t j)) →
    (∀ e, raw = .error e ↔ ∃ pre j post u, js = pre ++ j :: post ∧ run send s pre = .ok u ∧
      send j (active u.owners) (destination u.owners j.stage) u.value = .error e) ∧
    ∀ out, raw = .ok out → rel out.value (gs.foldl (gate act view) x) := by
  intro bs js raw leaf
  have connection : raw = run send s js := actual _ _ _ _ _
  rw [connection]
  refine ⟨first_error send s js, ?_⟩
  have cover : bs.flatMap Block.payload = gs := by
    cases fused
    · simp [bs, List.flatMap_map]
    · simp [bs, Refinement.collected, source_order]
  have ok : ∀ b ∈ bs, Independent act view target b := by
    cases fused
    · simp [bs, Independent]
    · exact indep rfl
  have ordered : js.foldl (meaning act view) x = gs.foldl (gate act view) x := by
    rw [show js = jobs view target bs from rfl, original _ _ _ _ ok, cover]
  rw [← ordered]
  suffices extend : ∀ pre rest, js = pre ++ rest → ∀ u, run send s pre = .ok u →
      rel u.value (pre.foldl (meaning act view) x) →
      ∀ out, run send u rest = .ok out → rel out.value (js.foldl (meaning act view) x) from
    extend [] js rfl s rfl start
  intro pre rest
  induction rest generalizing pre with
  | nil =>
    intro eq u _ hu out done
    change Except.ok u = Except.ok out at done
    cases done
    simpa [eq] using hu
  | cons j rest ih =>
    intro eq u reached hu out done
    rw [run, List.map_cons, tryStages, attempt] at done
    cases h : send j (active u.owners) (destination u.owners j.stage) u.value with
    | error => simp [h, Except.map, Except.bind] at done
    | ok v =>
      let next : Live V H := ⟨v, advance u.owners j.stage⟩
      have step : attempt send j u = .ok next := by simp [attempt, next, h, Except.map]
      apply ih (pre ++ [j]) (by simp [eq]) next
      · rw [append, reached]
        change run send u [j] = _
        rw [run, List.map_cons, tryStages, step]
        rfl
      · simpa [next, List.foldl_append] using leaf pre j rest u v _ eq reached hu h
      · simpa [run, next, h, Except.map, Except.bind] using done

#print axioms transmitted
#print axioms arguments
#print axioms destination_live
#print axioms returned
#print axioms circuit
#print axioms first_error
end MetalInterval
