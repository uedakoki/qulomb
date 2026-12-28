import MetalNumeric

namespace MetalNumeric
open FusedMetal FusedMetal.Wide MetalAction MetalEntry MetalInterval MetalOrigin GateRoundoff

-- The interface constrains a primitive only within its advertised range.
-- In particular this relation does not assert that a load or a round fits.
def LocalRound (f : Format) (x y : ℚ) := |x| ≤ f.radius → Round f x y
abbrev DeviceRow (f : Format) := Eval (fun _ => True) (LocalRound f)

def mag (v : Vector) (x : Scalar) := |(plug v x).ref| + cost ε (plug v x)

-- Computed on open row syntax and a closed, device-independent prefix.
def fits (radius : ℚ) (n : Nat) (v : Vector) : Scalar → Bool
  | .lit _ => true
  | .arg i _ => decide (i < n)
  | .neg x => fits radius n v x
  | .plus x y | .minus x y =>
    fits radius n v x && fits radius n v y && decide (mag v x + mag v y ≤ radius)
  | .times x y =>
    fits radius n v x && fits radius n v y && decide (mag v x * mag v y ≤ radius)

-- Quantify over every permitted pair of child results. No result of the
-- parent (or completed launch) is needed to establish its headroom.
def Safe (f : Format) (n : Nat) (src : State) : Scalar → Prop
  | .lit _ => True
  | .arg i _ => i < n
  | .neg x => Safe f n src x
  | .plus x y => Safe f n src x ∧ Safe f n src y ∧
    ∀ a b, Runs f n src x a → Runs f n src y b → |a+b| ≤ f.radius
  | .minus x y => Safe f n src x ∧ Safe f n src y ∧
    ∀ a b, Runs f n src x a → Runs f n src y b → |a-b| ≤ f.radius
  | .times x y => Safe f n src x ∧ Safe f n src y ∧
    ∀ a b, Runs f n src x a → Runs f n src y b → |a*b| ≤ f.radius

theorem safe_row {f : Format} {n : Nat} {src : State} {v : Vector} {e : Scalar}
    (rate : Rate f) (close : Close n src v) (room : fits f.radius n v e = true) :
    Safe f n src e := by
  have size {x : Scalar} {y : ℚ} (h : Runs f n src x y) : |y| ≤ mag v x := by
    unfold mag
    rw [add_comm]
    simpa using (abs_sub_le y (plug v x).ref 0).trans (add_le_add (Runs.bound h rate v close) le_rfl)
  induction e with
  | lit => trivial
  | arg => simpa [Safe,fits] using room
  | neg _ ih => exact ih room
  | plus x y hx hy =>
    simp only [fits,Bool.and_eq_true,decide_eq_true_eq] at room
    refine ⟨hx room.1.1,hy room.1.2,?_⟩
    intro a b ha hb
    exact (abs_add_le _ _).trans ((add_le_add (size ha) (size hb)).trans room.2)
  | minus x y hx hy =>
    simp only [fits,Bool.and_eq_true,decide_eq_true_eq] at room
    refine ⟨hx room.1.1,hy room.1.2,?_⟩
    intro a b ha hb
    exact (abs_sub _ _).trans ((add_le_add (size ha) (size hb)).trans room.2)
  | times x y hx hy =>
    simp only [fits,Bool.and_eq_true,decide_eq_true_eq] at room
    refine ⟨hx room.1.1,hy room.1.2,?_⟩
    intro a b ha hb
    rw [abs_mul]
    exact (mul_le_mul (size ha) (size hb) (abs_nonneg _) ((abs_nonneg _).trans (size ha))).trans room.2

theorem checked_row {f : Format} {n : Nat} {src : State} {e : Scalar} {z : ℚ}
    (safe : Safe f n src e) (run : DeviceRow f src e z) : Runs f n src e z := by
  induction run with
  | literal x => exact .literal x
  | read i im _ => exact .read i im safe
  | neg _ ih => exact .neg (ih safe)
  | add _ _ rd hx hy | sub _ _ rd hx hy | mul _ _ rd hx hy =>
    obtain ⟨left,right,room⟩ := safe
    have a := hx left
    have b := hy right
    have fit := room _ _ a b
    first
    | exact .add a b (rd fit)
    | exact .sub a b (rd fit)
    | exact .mul a b (rd.imp_left (· fit))

-- Bounds of the non-state operands of this request, in elements.
def pairFits (len q : Nat) :=
  ∀ j < len / 2, GpuPairReceipt.offset q j 0 < len ∧ GpuPairReceipt.offset q j 1 < len

theorem pair_fits (n q : Nat) (valid : q < n) : pairFits (2^n) q := by
  intro j hj
  cases n with
  | zero => omega
  | succ n =>
    rw [Nat.pow_succ] at hj
    obtain ⟨a,b,_⟩ := GpuPairReceipt.guarded_pair (n+1) q j valid (by simp; omega)
    exact ⟨a,b⟩

def operands (p : Plan) (start : Nat) : Req → Prop
  | .matrix g | .single (.pair g) => pairFits p.len g.1
  | .unitary (.unitary qs _) =>
    (∀ i < p.len, ∀ col < 2^qs.length,
      let loc := NativeUnitary.locations i (2^qs.length) col (qs.map (1 <<< ·))
      loc.1 < (2^qs.length)*(2^qs.length) ∧ loc.2 < p.len) ∧
    ∀ k < qs.length, k < (qs.map fun q => low (1 <<< q)).length ∧
      k < (qs.map fun q => high (1 <<< q)).length
  | .diagonal ds =>
    ∀ k < ds.length, ∀ w < 7, ∀ lo hi a b c d kind,
      NativeDiagonal.descriptorIndex (start+k) + w < diagonalSize p * 7 ∧
      NativeDiagonal.phaseIndex (start+k) (NativeDiagonal.slot kind lo hi a b c d) <
        diagonalSize p * 4
  | .fused gs =>
    2 ≤ gs.length ∧ gs.length ≤ 4 ∧ ∀ k < gs.length, ∀ r c,
      let pos := atlasSlot (abiAtlas gs.length) k r c
      pos.1 < (gs.flatMap fun g => entries g.2).length ∧
      pos.2 < (gs.flatMap fun g => entries g.2).length
  | _ => True

def targetsFit (n : Nat) : Req → Bool
  | .matrix g | .single (.pair g) => decide (g.1 < n)
  | .fused gs => decide (2 ≤ gs.length ∧ gs.length ≤ 4) && gs.all (·.1 < n)
  | .unitary (.unitary qs _) => qs.all (· < n)
  | _ => true

def span : Req → Nat
  | .diagonal ds => ds.length
  | _ => 0

theorem operands_fit (n : Nat) (p : Plan) (len : p.len = 2^n) (start : Nat) (r : Req)
    (targets : targetsFit n r) (slice : start + span r ≤ diagonalSize p) :
    operands p start r := by
  cases r with
  | matrix g => rw [operands,len]; exact pair_fits n _ (of_decide_eq_true targets)
  | single a =>
    cases a <;> try trivial
    rw [operands,len]; exact pair_fits n _ (of_decide_eq_true targets)
  | unitary a =>
    cases a <;> try trivial
    rename_i qs m
    simp only [targetsFit,List.all_eq_true,decide_eq_true_eq] at targets
    constructor
    · rw [len]
      exact fun i hi col hc => UnitaryProof.row_column_offsets n i col qs targets hi hc
    · simp
  | diagonal ds =>
    intro k hk w hw lo hi a b c d kind
    apply DiagonalProof.plane_indices start ds.length _ k _ w hk slice _ hw
    have small (x : Bool) : x.toNat ≤ 1 := by cases x <;> decide
    unfold NativeDiagonal.slot
    have := small (NativeDiagonal.foldParity lo hi a b)
    have := small (NativeDiagonal.selected lo hi a b)
    have := small (NativeDiagonal.selected lo hi c d)
    split <;> omega
  | fused gs =>
    simp only [targetsFit,Bool.and_eq_true,decide_eq_true_eq] at targets
    refine ⟨targets.1.1,targets.1.2,?_⟩
    intro k hk r c
    have size (xs : List Stage) : (xs.flatMap fun g => entries g.2).length = 8 * xs.length := by
      induction xs with
      | nil => rfl
      | cons g xs ih => rw [List.flatMap_cons,List.length_append,ih]; simp [entries]; omega
    dsimp only
    rw [abi_atlas_lookup hk, size]
    cases r <;> cases c <;> simp [abiSlot] <;> omega

def planesFit (p : Plan) (pair : Handle × Handle) :=
  decide (Member.plane pair.1 ∈ members p ∧ Member.plane pair.2 ∈ members p)

-- The host performs the same-target fold before launching. Replay just
-- its projected arithmetic with a conservative binary32 overflow guard.
def narrowChecked (cast : ℚ → ℚ) (x : ℚ) : Option ℚ :=
  if |x| ≤ (2^24-1)*2^104 then some (cast x) else none

def guardedEntry (cast : ℚ → ℚ) (l r : Matrix) (row col im : Bool) :=
  NativeFusionAssembly.entry (narrowChecked cast) (fun k => (cell l k).1)
    (fun k => (cell l k).2) (fun k => (cell r k).1) (fun k => (cell r k).2)
    row.toNat col.toNat im

theorem guarded_store (cast : ℚ → ℚ) (l r : Matrix) (row col im : Bool) (z : ℚ)
    (ok : guardedEntry cast l r row col im = some z) :
    z = component im (storedProduct cast l r row col) := by
  have unique {x y : ℚ} (h : narrowChecked cast x = some y) : y = cast x := by
    unfold narrowChecked at h
    split at h <;> simp_all
  cases im <;>
    simp only [guardedEntry,NativeFusionAssembly.entry,NativeFusionAssembly.entryStep,
      Bool.not_false,Bool.not_true,Bool.false_eq_true,↓reduceIte,bind,Option.bind_eq_some_iff] at ok <;>
    obtain ⟨w,⟨a,ha,b,hb,t,ht,hw⟩,d,hd,e,he,u,hu,hz⟩ := ok <;>
    rw [unique hz,unique hu,unique hd,unique he,unique hw,unique ht,unique ha,unique hb] <;> rfl

def hostFold (cast : ℚ → ℚ) : List Stage → Bool
  | [] | [_] => true
  | (q,prev)::(_,m)::rest =>
    [false,true].all (fun row => [false,true].all fun col =>
      [false,true].all fun im => (guardedEntry cast m prev row col im).isSome) &&
    hostFold cast ((q,storedProduct cast m prev)::rest)

def hostFits (a : Arithmetic) : Work → Bool
  | .chunk ds => ds.all fun gs => hostFold a.cast (gs.map entry)
  | _ => true

inductive Assembly (cast : ℚ → ℚ) : List Stage → Stage → Prop where
  | last (g) : Assembly cast [g] g
  | step {q t prev m rest next out} :
      (∀ row col im, guardedEntry cast m prev row col im = some (component im (next row col))) →
      Assembly cast ((q,next)::rest) out → Assembly cast ((q,prev)::(t,m)::rest) out

theorem assembly (cast : ℚ → ℚ) (gs : List Gate) (live : gs ≠ [])
    (fit : hostFold cast (gs.map entry)) : Assembly cast (gs.map entry) (packed cast gs) := by
  unfold packed
  have nonempty : gs.map entry ≠ [] := by simpa
  generalize gs.map entry = ms at fit nonempty ⊢
  cases ms with
  | nil => contradiction
  | cons g rest =>
    induction rest generalizing g with
    | nil => exact .last g
    | cons h rest ih =>
      rw [hostFold,Bool.and_eq_true] at fit
      apply Assembly.step (next := storedProduct cast h.2 g.2)
      · intro row col im
        have cells := fit.1
        simp only [List.all_eq_true,Option.isSome_iff_exists] at cells
        have both (b : Bool) : b ∈ [false,true] := by cases b <;> simp
        obtain ⟨z,hz⟩ := cells row (both row) col (both col) im (both im)
        rw [hz,guarded_store _ _ _ _ _ _ _ hz]
      · exact ih _ fit.2 (by simp)

def assembledSafely (a : Arithmetic) : Work → Prop
  | .chunk ds => ∀ gs ∈ ds, gs ≠ [] → Assembly a.cast (gs.map entry) (packed a.cast gs)
  | _ => True

theorem host_safe (a : Arithmetic) (j : Work) (ok : hostFits a j) : assembledSafely a j := by
  cases j <;> try trivial
  simp only [hostFits,List.all_eq_true] at ok
  exact fun gs h ne => assembly _ gs ne (ok gs h)

def checkJobs (radius : ℚ) (n : Nat) (p : Plan) (a : Arithmetic) :
    Owners Handle → Vector → List Work → Bool
  | _, _, [] => true
  | u, v, j::js =>
    let r := encode slot (packed a.cast) j
    hostFits a j && planesFit p (active u) && planesFit p (destination u j.stage) && targetsFit n r &&
      (List.range p.len).all (fun i =>
        let row := applyRow args r i
        fits radius p.len v row.1 && fits radius p.len v row.2) &&
      checkJobs radius n p a (MetalSchedule.advance u j.stage) (applyRow v r) js

def domain (radius : ℚ) (a : Arithmetic) (c : Circuit) :=
  checkJobs radius c.n (build a c) a owners (lift ∘ input c) (schedule (build a c))

-- Only constrain the successful launch at its actual ordinal and cursor.
def nextFrame (a : Arithmetic) (s : Live Frame Handle) (j : Work) : Live Frame Handle :=
  ⟨update s.value (encode slot (packed a.cast) j), MetalSchedule.advance s.owners j.stage⟩

def LocalDevice (rt : Runtime) (f : Format) (mem : Nat → Memory) (p : Plan) (a : Arithmetic) :
    Live Frame Handle → List Work → Prop
  | _, [] => True
  | s, j::js =>
    let req : Attempt Handle := ⟨encode slot (packed a.cast) j,active s.owners,
      destination s.owners j.stage,p.len⟩
    let b := atFrame rt p s.value
    (∀ g dims, b.prepare req = .ok g → shape g p.len req.op = .ok dims →
      b.enqueue req dims = .ok () → ∀ i, i < p.len → ∀ im,
      DeviceRow f (snapshot (mem s.value.ordinal) req.input)
        (selectPlane im (applyRow args req.op i))
        (mem (s.value.ordinal+1) (selectPlane im req.output) i)) ∧
    LocalDevice rt f mem p a (nextFrame a s j) js

def Created (rt : Runtime) (p : Plan) (x : State) (h : Handle) :=
  page rt.limits (p.len*4) = .ok () ∧
  create rt 0 (.plane h) (p.len*4) (upload p x (.plane h)) = .ok ()

theorem created (rt : Runtime) (p : Plan) (s : Live Frame Handle) (done : List Unit)
    (ok : HostSnapshot.copies (visit rt p s) (steps p) = .ok done) (h : Handle)
    (member : Member.plane h ∈ members p) : Created rt p s.value.exact h := by
  have visited (step : Step) (hs : step ∈ steps p) : visit rt p s step = .ok () := by
    generalize steps p = xs at hs ok
    induction xs generalizing done with
    | nil => simp at hs
    | cons x xs ih =>
      rw [HostSnapshot.copies] at ok
      cases hx : visit rt p s x with
      | error => simp [hx] at ok
      | ok u =>
        cases hr : HostSnapshot.copies (visit rt p s) xs with
        | error => simp [hx,hr] at ok
        | ok us =>
          rcases List.mem_cons.mp hs with rfl | ht
          · exact hx
          · exact ih _ ht hr
  exact ⟨visited (.check (.plane h)) (by simp [steps,member]),
         visited (.allocate (.plane h)) (by simp [steps,member])⟩

def Protected (rt : Runtime) (p : Plan) (x : State) (pair : Handle × Handle) :=
  ∀ im, Created rt p x (selectPlane im pair)

def Access (rt : Runtime) (p : Plan) (x : State) (a : Arithmetic) (f : Format) :
    Nat → Owners Handle → Vector → List Work → Prop
  | _, _, _, [] => True
  | start, u, v, j::js =>
    let r := encode slot (packed a.cast) j
    assembledSafely a j ∧ Protected rt p x (active u) ∧ Protected rt p x (destination u j.stage) ∧
    operands p start r ∧
    (∀ src, Close p.len src v → ∀ i, i < p.len → ∀ im,
      Safe f p.len src (selectPlane im (applyRow args r i))) ∧
    Access rt p x a f (start + span r) (MetalSchedule.advance u j.stage) (applyRow v r) js

theorem encoded_span (a : Arithmetic) (j : Work) :
    span (encode slot (packed a.cast) j) = count j := by
  cases j <;> simp [span,count,encode]
  rename_i ds
  generalize ds.map (packed a.cast) = ms
  rcases ms with _ | ⟨_, _ | _⟩ <;> rfl

-- This part does not need a device trace, successful launch, or readback.
theorem checked_access (rt : Runtime) (f : Format) (rate : Rate f)
    (n : Nat) (p : Plan) (len : p.len = 2^n) (a : Arithmetic) (x : State)
    (alloc : ∀ h, Member.plane h ∈ members p → Created rt p x h)
    (u : Owners Handle) (js : List Work) (v : Vector) (pos : Nat)
    (inputs : checkJobs f.radius n p a u v js)
    (cursor : pos + (js.map count).sum = diagonalSize p) :
    Access rt p x a f pos u v js := by
  induction js generalizing u v pos with
  | nil => trivial
  | cons j js ih =>
    let r := encode slot (packed a.cast) j
    simp only [checkJobs,Bool.and_eq_true,List.all_eq_true,List.mem_range] at inputs
    obtain ⟨⟨⟨⟨⟨host,src⟩,dst⟩,valid⟩,room⟩,tail⟩ := inputs
    have safe : ∀ src, Close p.len src v → ∀ i, i < p.len → ∀ im,
        Safe f p.len src (selectPlane im (applyRow args r i)) := by
      intro src near i hi im
      apply safe_row rate near
      cases im
      · exact (room i hi).1
      · exact (room i hi).2
    simp only [List.map_cons,List.sum_cons] at cursor
    have sync : pos + span r + (js.map count).sum = diagonalSize p := by
      rw [show span r = count j from encoded_span a j]; omega
    have protect (pair : Handle × Handle) (fit : planesFit p pair) :
        Protected rt p x pair := by
      obtain ⟨l,h⟩ := of_decide_eq_true fit
      intro im
      cases im
      · exact alloc _ l
      · exact alloc _ h
    exact ⟨host_safe a j host,protect _ src,protect _ dst,operands_fit n p len pos r valid (by omega),
      safe,ih _ _ _ tail sync⟩

theorem admitted_steps (rt : Runtime) (f : Format) (rate : Rate f) (mem : Nat → Memory)
    (p : Plan) (a : Arithmetic) (x : State) (s out : Live Frame Handle) (js : List Work) (v : Vector)
    (ok : run (send rt a p) s js = .ok out)
    (dev : LocalDevice rt f mem p a s js)
    (access : Access rt p x a f s.value.cursor s.owners v js)
    (start : Close p.len (snapshot (mem s.value.ordinal) (active s.owners)) v) :
    Steps f a p.len mem s.value.ordinal s.owners js := by
  induction js generalizing s v with
  | nil => trivial
  | cons j js ih =>
    let r := encode slot (packed a.cast) j
    let req : Attempt Handle := ⟨r,active s.owners,destination s.owners j.stage,p.len⟩
    rw [run,List.map_cons,MetalSchedule.tryStages] at ok
    cases accepted : admit (atFrame rt p s.value) req with
    | error e =>
      unfold req r at accepted
      simp [attempt,send,submit,accepted,Except.map,Except.bind] at ok
    | ok u =>
      have rest : run (send rt a p) (nextFrame a s j) js = .ok out := by
        unfold req r at accepted
        simp only [attempt,send,Function.comp_apply,submit,accepted,Except.map] at ok
        exact ok
      obtain ⟨g,prep,dims,sh,enq⟩ := (admitted _ _).mp accepted
      rw [LocalDevice] at dev
      rw [Access] at access
      obtain ⟨_,_,_,_,safe,tail⟩ := access
      have rows : ∀ i, i < p.len → ∀ im, Runs f p.len (snapshot (mem s.value.ordinal) req.input)
          (selectPlane im (applyRow args r i))
          (mem (s.value.ordinal+1) (selectPlane im req.output) i) := by
        intro i hi im
        exact checked_row (safe _ start i hi im) (dev.1 g dims prep sh enq i hi im)
      have close : Close p.len (snapshot (mem (s.value.ordinal+1))
          (active (MetalSchedule.advance s.owners j.stage))) (applyRow v r) := by
        rw [destination_live]
        intro i hi im
        have b := Runs.bound (rows i hi im) rate v start
        rw [← substitute]
        cases im <;> exact b
      exact ⟨rows,ih _ _ rest dev.2 tail close⟩

-- Shared by the readback and no-readback paths, before synchronization.
theorem raw_domain (rt : Runtime) (a : Arithmetic) (c : Circuit) (f : Format)
    (out : Live Frame Handle) (ok : raw rt a c = .ok out) (rate : Rate f)
    (inputs : domain f.radius a c) (mem : Nat → Memory)
    (copy : Uploaded (build a c) (input c) (mem 0))
    (dev : LocalDevice rt f mem (build a c) a (initial c) (schedule (build a c))) :
    Access rt (build a c) (input c) a f 0 owners (lift ∘ input c) (schedule (build a c)) ∧
    Steps f a (build a c).len mem 0 owners (schedule (build a c)) := by
  unfold raw DeviceResources.dispatch at ok
  dsimp only at ok
  split at ok
  · contradiction
  rename_i done visitOk
  rw [MetalEntry.issued] at ok
  have access := checked_access rt f rate c.n (build a c) rfl a (input c)
    (created _ _ _ _ visitOk) owners (schedule (build a c)) (lift ∘ input c) 0 inputs
    (Nat.zero_add _)
  have ops := admitted_steps rt f rate mem _ a (input c) _ _ _ _ ok dev access
    (uploaded_close _ _ _ copy)
  exact ⟨access,ops⟩

theorem public_domain (rt : Runtime) (a : Arithmetic) (c : Circuit) (f : Format)
    (xs : List C) (ok : result rt a c true = .ok (some xs)) (rate : Rate f)
    (inputs : domain f.radius a c) (mem : Nat → Memory)
    (copy : Uploaded (build a c) (input c) (mem 0))
    (dev : LocalDevice rt f mem (build a c) a (initial c) (schedule (build a c)))
    (read : Readback rt (build a c).len (mem (schedule (build a c)).length)
      (active (submittedOwners owners
        (sourceSubmissions owners ((schedule (build a c)).map Job.stage))))) :
    Access rt (build a c) (input c) a f 0 owners (lift ∘ input c) (schedule (build a c)) ∧
    Steps f a (build a c).len mem 0 owners (schedule (build a c)) ∧
    xs.length = 2^c.n ∧ ∀ i (inside : i < xs.length) im,
      |component im xs[i] - component im (reference (base a) c i)| ≤ budget a c i im := by
  cases h : raw rt a c with
  | error => simp [result,h,Except.bind] at ok
  | ok out =>
    obtain ⟨access,ops⟩ := raw_domain rt a c f out h rate inputs mem copy dev
    exact ⟨access,ops,public_error rt a c f xs ok rate mem copy ops read⟩

-- Rejection is a limit of the numeric theorem, not a fabricated API error.
theorem rejecting_load (r : ℚ) (n i : Nat) (v : Vector) (im : Bool) (bad : n ≤ i) :
    fits r n v (.arg i im) = false := by simp [fits, Nat.not_lt.mpr bad]

theorem rejecting_product (r x y : ℚ) (n : Nat) (v : Vector) (bad : r < |x| * |y|) :
    fits r n v (.times (.lit x) (.lit y)) = false := by
  simp [fits, mag, plug, lit, Scalar.ref, cost, not_le.mpr bad]

-- No witness from an emulator or completed store is required. Every safe
-- expression has a finite evaluation. Use the unflushed mode as a witness.
theorem Safe.total {f : Format} {n : Nat} {src : State} {e : Scalar}
    (safe : Safe f n src e) : ∃ z, Runs f n src e z := by
  have rounded {x : ℚ} (fit : |x| ≤ f.radius) : ∃ z, Round f x z := by
    obtain ⟨z,eq,_⟩ := f.round_checked x fit
    exact ⟨z,false,fit,eq⟩
  induction e with
  | lit x => exact ⟨x,.literal x⟩
  | arg i im => exact ⟨_,.read i im safe⟩
  | neg x ih =>
    obtain ⟨v,h⟩ := ih safe
    exact ⟨_,.neg h⟩
  | plus x y hx hy | minus x y hx hy | times x y hx hy =>
    obtain ⟨left,right,room⟩ := safe
    obtain ⟨a,ha⟩ := hx left
    obtain ⟨b,hb⟩ := hy right
    obtain ⟨z,rd⟩ := rounded (room a b ha hb)
    first
    | exact ⟨z,.add ha hb rd⟩
    | exact ⟨z,.sub ha hb rd⟩
    | exact ⟨z,.mul ha hb (.inl rd)⟩

-- Finite regression only: same call, stricter headroom or a displaced target.
private def probe (q : Nat) : Circuit := ⟨1,[.named q .X],false,.zero⟩
private def exactX : Arithmetic := ⟨id,id,fun _ => (0,1)⟩
#guard domain 4 exactX (probe 0)
#guard !domain (1/2) exactX (probe 0)
#guard !domain 4 exactX (probe 1)

theorem table_storage (p : Plan) (x : State) (im : Bool) :
    (∃ ws, upload p x .descriptors = .words ws ∧ ws.length = diagonalSize p * 7) ∧
    (∃ vs, upload p x (.phase im) = .scalars vs ∧ vs.length = diagonalSize p * 4) := by
  have sizes (ss : List Slot) :
      (ss.flatMap fields).length = ss.length * 7 ∧
      (ss.flatMap fun d => (List.range 4).map fun k => component im (d.phase k)).length =
        ss.length * 4 := by
    induction ss with
    | nil => simp
    | cons d ds ih =>
      rw [List.flatMap_cons,List.length_append,ih.1,List.flatMap_cons,List.length_append,ih.2]
      simp [fields]; omega
  have h := sizes ((schedule p).flatMap slots)
  rw [table_length] at h
  exact ⟨⟨_,rfl,h.1⟩,⟨_,rfl,h.2⟩⟩

#print axioms safe_row
#print axioms checked_row
#print axioms operands_fit
#print axioms guarded_store
#print axioms assembly
#print axioms checked_access
#print axioms admitted_steps
#print axioms raw_domain
#print axioms public_domain
#print axioms Safe.total
#print axioms table_storage
end MetalNumeric
