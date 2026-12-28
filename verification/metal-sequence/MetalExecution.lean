import MetalAction
import MetalDevice
import Geometry

namespace MetalAction
open MetalInterval MetalOrigin MetalSchedule FusedMetal.Wide NativeRawGrid

-- The task is selected by the host launcher, including the scalar tail
-- of a fused run and each individual factor of a Pauli word.
def task : Req → Task
  | .matrix _ | .single (.pair _) => .pair
  | _ => .full

def launcher : Req → String
  | .matrix _ | .single (.pair _) => "metal/launch_single_qubit/apply_single_qubit_kernel"
  | .fused _ => "metal/launch_fused_single_qubit_chunk/apply_fused_single_qubit_run_kernel"
  | .diagonal _ | .single (.phase _) => "metal/launch_diagonal_run/apply_diagonal_run_kernel"
  | .single (.toggle [_] _ _ _) => "metal/launch_cnot/apply_cnot_kernel"
  | .single (.toggle _ _ _ _) => "metal/launch_toffoli/apply_toffoli_kernel"
  | .single (.cz ..) => "metal/launch_cz/apply_cz_kernel"
  | .single (.swap ..) => "metal/launch_swap/apply_swap_kernel"
  | .single (.control ..) => "metal/launch_multi_controlled/apply_multi_controlled_kernel"
  | .single (.rotation ..) => "metal/launch_pauli_rotation/apply_pauli_rotation_kernel"
  | .single (.two ..) => "metal/launch_two_qubit/apply_two_qubit_kernel"
  | .single (.unitary ..) | .unitary _ => "metal/launch_unitary_with_offset/apply_unitary_kernel"

theorem source_task (r : Req) : (launcher r, task r) ∈ families := by
  cases r with
  | single a =>
    cases a with
    | toggle cs q h _ => rcases cs with _ | ⟨_, _ | _⟩ <;> simp [launcher, task, families]
    | _ => simp [launcher, task, families]
  | _ => simp [launcher, task, families]

structure Grid where
  units : Nat
  mx : Nat
  my : Nat
  mz : Nat
  wide : Bool
  supports : Bool → Bool

abbrev Shape := Nat × Nat × Nat × Bool

def shape (g : Grid) (len : Nat) (r : Req) :=
  launch RawGrid.needed (work (task r) len) g.units g.mx g.my g.mz g.wide g.supports

-- Supplied device limits are inputs. Derive coverage of the same work
-- count that the Qulomb guard consumes, including padded grids.
theorem covered (g : Grid) (len : Nat) (r : Req) (x y z : Nat) (wide : Bool)
    (w : 0 < work (task r) len) (u : 0 < g.units)
    (mx : 0 < g.mx) (my : 0 < g.my) (mz : 0 < g.mz)
    (small : 2 * work (task r) len ≤ 2^64) (fits : g.units ≤ 2^64)
    (x32 : g.mx < 2^32) (y32 : g.my < 2^32) (z32 : g.mz < 2^32)
    (ok : shape g len r = .ok (x,y,z,wide)) (i : Nat) (active : i < work (task r) len) :
    ∃ a < x, ∃ b < y, ∃ c < z, ∃ lane < g.units,
      linear x y a b c g.units lane = i ∧
      ∀ a' < x, ∀ b' < y, ∀ c' < z, ∀ l' < g.units,
        linear x y a' b' c' g.units l' = i → a' = a ∧ b' = b ∧ c' = c ∧ l' = lane := by
  generalize sel : NativeRawGrid.selected RawGrid.needed (work (task r) len) g.units g.mx g.my = p
  obtain ⟨a,b,c⟩ := p
  unfold shape at ok
  rw [RawGrid.gate_result w u mx my mz small fits x32 y32 z32 sel] at ok
  split at ok
  case isFalse => contradiction
  rename_i capacity
  dsimp only at ok
  generalize (if a*b*c*g.units ≤ 2^32 then g.wide else true) = chosen at ok
  split at ok
  case isFalse => contradiction
  cases ok
  have h := (RawGrid.gate_grid_iff w u mx my mz small fits).1.mpr capacity
  simp only [NativeRawGrid.selected, Prod.mk.injEq] at sel
  obtain ⟨rfl,rfl,rfl⟩ := sel
  exact RawGrid.active_once _ _ _ _ _ _ _ h.1.2.1 h.1.2.2.1 u
    (RawGrid.checked_grid_has_enough h) active

structure Plan where
  gates : List Gate
  fused : Bool
  len : Nat

structure Attempt (H : Type) where
  op : Req
  input : H × H
  output : H × H
  len : Nat

structure Boundary (H E : Type) where
  prepare : Attempt H → Except E Grid
  backend : Failure → E
  enqueue : Attempt H → Shape → Except E Unit

variable {H E : Type}

def admit (dev : Boundary H E) (a : Attempt H) : Except E Unit := do
  let props ← dev.prepare a
  let dims ← (shape props a.len a.op).mapError dev.backend
  dev.enqueue a dims

theorem admitted (dev : Boundary H E) (a : Attempt H) :
    admit dev a = .ok () ↔ ∃ g,
      dev.prepare a = .ok g ∧ ∃ dims, shape g a.len a.op = .ok dims ∧ dev.enqueue a dims = .ok () := by
  unfold admit
  cases prep : dev.prepare a with
  | error => simp [bind, Except.bind]
  | ok g =>
    simp only [bind, Except.bind, Except.ok.injEq, exists_eq_left']
    cases sh : shape g a.len a.op <;>
      simp only [Except.mapError, Except.ok.injEq, exists_eq_left', reduceCtorEq, false_and, exists_const]

-- Exact action companion of the host trace. No shader result is postulated
-- to coincide with a rational value in machine precision.
def port (dev : Boundary H E) (len : Nat) (r : Req) (src dst : H × H) (v : State) :=
  (admit dev ⟨r,src,dst,len⟩).map fun _ => action v r

-- The accepted shape, both handle pairs, and the returned value belong
-- to one call, including the in-place single-target tail of a chunk.
theorem chunk_call (rnd : Rat → Rat) (dev : Boundary H E) (p : Plan)
    (ds : List (List Gate)) (member : Job.chunk ds ∈ jobs view target (blocks p.gates p.fused))
    (s : Live State H) (v : State) :
    let r := encode slot (packed rnd) (.chunk ds)
    let src := active s.owners
    let dst := destination s.owners r.stage
    let a := Attempt.mk r src dst p.len
    port dev p.len r src dst s.value = .ok v ↔
      (∃ g, dev.prepare a = .ok g ∧ ∃ dims, shape g a.len a.op = .ok dims ∧
        dev.enqueue a dims = .ok ()) ∧ v = forward (ds.map (packed rnd)) s.value := by
  intro r src dst a
  rw [← admitted, ← (stored_targets _ _ _ member rnd s.value).2]
  change (admit dev a).map (fun _ => action s.value r) = .ok v ↔
    admit dev a = .ok () ∧ v = action s.value r
  cases admit dev a <;> simp [Except.map, eq_comm]

def executeWith (rnd : Rat → Rat) (dev : Boundary H E) (p : Plan) (s : Live State H) :=
  let requests := (MetalOrigin.selected slot (blocks p.gates p.fused)).flatMap (emitted view target (packed rnd))
  tryStages s (requests.map fun r u =>
    (port dev p.len r (active u.owners) (destination u.owners r.stage) u.value).map fun v =>
      Live.mk v (advance u.owners r.stage))

def execute := @executeWith H E id

theorem issued (rnd : Rat → Rat) (dev : Boundary H E) (p : Plan) (s : Live State H) :
    executeWith rnd dev p s =
      run (port dev p.len ∘ encode slot (packed rnd)) s (jobs view target (blocks p.gates p.fused)) :=
  (transmitted view target slot (packed rnd) _ s (port dev p.len)).symm.trans
    (actual view target _ s _)

theorem sequence (dev : Boundary H E) (p : Plan) (s : Live State H) :
    let js := jobs view target (blocks p.gates p.fused)
    let send := port dev p.len ∘ encode slot pack
    (∀ e, execute dev p s = .error e ↔ ∃ pre j post u,
      js = pre ++ j :: post ∧ run send s pre = .ok u ∧
      admit dev ⟨encode slot pack j, active u.owners, destination u.owners j.stage, p.len⟩ =
        .error e) ∧
    ∀ out, execute dev p s = .ok out → out.value = p.gates.foldl (gate act view) s.value := by
  intro js send
  have step (pre : List (Job Gate Atom)) j post (u : Live State H) v t
      (eq : js = pre ++ j :: post) (_ : run send s pre = .ok u) (same : u.value = t)
      (ok : send j (active u.owners) (destination u.owners j.stage) u.value = .ok v) :
      v = meaning act view t j := by
    subst t
    have h := job_value p.gates p.fused j (by change j ∈ js; simp [eq]) u.value
    simp only [send, Function.comp_apply, port, h] at ok
    cases ha : admit dev ⟨encode slot pack j, active u.owners, destination u.owners j.stage, p.len⟩
      <;> simp [ha, Except.map] at ok
    exact ok.symm
  have result := circuit view target send policy p.gates p.fused s act s.value Eq rfl
    (fun _ => independent _) step
  have connection : execute dev p s =
      tryStages s (routed id (call view target send) (blocks p.gates p.fused)) :=
    by rw [execute, issued, packed_id, actual]
  rw [connection]
  refine ⟨fun e => ?_, result.2⟩
  unfold blocks
  rw [result.1 e]
  have fails (a : Attempt H) (v : State) (r : Req) :
      (admit dev a).map (fun _ => action v r) = .error e ↔ admit dev a = .error e := by
    cases admit dev a <;> simp [Except.map]
  simp only [send, Function.comp_apply, port, fails, js, blocks]

theorem stored_sequence (rnd : Rat → Rat) (dev : Boundary H E) (len : Nat)
    (js : List (Job Gate Atom)) (s out : Live State H)
    (ok : run (port dev len ∘ encode slot (packed rnd)) s js = .ok out) :
    out.value = js.foldl (fun v j => action v (encode slot (packed rnd) j)) s.value := by
  induction js generalizing s with
  | nil => cases ok; rfl
  | cons j rest ih =>
    rw [run, List.map_cons, tryStages] at ok
    cases h : admit dev ⟨encode slot (packed rnd) j, active s.owners,
        destination s.owners j.stage, len⟩ with
    | error e => simp [attempt, port, h, Except.map, Except.bind] at ok
    | ok done =>
      simp only [attempt, Function.comp_apply, port, h, Except.map] at ok
      exact ih _ ok

-- Connect the resource checks and the exact companion on the same request.
-- No successful launch is required after an earlier typed refusal.
theorem device (rnd : Rat → Rat) (dev : Boundary H E) (p : Plan) (s : Live State H)
    (steps : List D) (visit : Plan → Live State H → D → Except E Unit)
    (pool : List (H × H)) (owns : Owns pool s.owners)
    (read : H → H → State → Except E (List Rat × List Rat)) :
    let raw := DeviceResources.dispatch steps visit (executeWith rnd dev) p s
    let js := jobs view target (blocks p.gates p.fused)
    let send := port dev p.len ∘ encode slot (packed rnd)
    let final := submittedOwners s.owners (sourceSubmissions s.owners (js.map Job.stage))
    let expected := js.foldl (fun v j => action v (encode slot (packed rnd) j)) s.value
    match HostSnapshot.copies (visit p s) steps with
    | .error e => raw = .error e ∧ raw.bind (publish read) = .error e
    | .ok _ =>
      (∀ e, raw = .error e ↔ ∃ pre j post u, js = pre ++ j :: post ∧ run send s pre = .ok u ∧
        admit dev ⟨encode slot (packed rnd) j, active u.owners, destination u.owners j.stage, p.len⟩ =
          .error e) ∧
      match raw with
      | .error e => raw.bind (publish read) = .error e
      | .ok out => out.value = expected ∧ out.owners = final ∧
        issuedPair pool final.1.active final.2.active ∧
        raw.bind (publish read) =
          (read final.1.active final.2.active expected).map fun z => z.1.zip z.2 := by
  intro raw js send final expected
  unfold raw DeviceResources.dispatch
  cases h : HostSnapshot.copies (visit p s) steps with
  | error e => exact ⟨rfl,rfl⟩
  | ok done =>
    rw [issued]
    refine ⟨fun e => ?_, ?_⟩
    · rw [first_error]
      have fails (a : Attempt H) (v : State) (r : Req) :
          (admit dev a).map (fun _ => action v r) = .error e ↔ admit dev a = .error e := by
        cases admit dev a <;> simp [Except.map]
      simp only [send, Function.comp_apply, port, fails, js]
    simp only
    generalize result : run (port dev p.len ∘ encode slot (packed rnd)) s (jobs view target (blocks p.gates p.fused)) = response
    cases response with
    | error e => rfl
    | ok out =>
      have value : out.value = expected := stored_sequence rnd dev p.len js s out result
      have finish := returned view target send (blocks p.gates p.fused) s out pool owns read
        ((actual view target send s _).trans result)
      have owner : out.owners = final := finish.1
      refine ⟨value, owner, owner ▸ finish.2.1, ?_⟩
      simp only [Except.bind, publish, owner, value]

#print axioms chunk_call
#print axioms admitted
#print axioms sequence
#print axioms covered
#print axioms source_task
#print axioms device
end MetalAction
