import QuriDispatch
import ArrayJoin
import StateOwner

namespace DistributionStateOwner
open MetalEntry DistributionPublic DistributionQuri DistributionArray
open CpuReturnReentry CpuContinuation AcceptedBranches PublicPairs
open DistributionCuda.Entry (Native Surface)
open DistributionState (bridge reject planFault)
open GateCache.HostSnapshot
noncomputable section

-- The slot belongs to one immutable f32 circuit. The second field distinguishes
-- state-vector readback from preparation, including on CUDA.
abbrev Previous := Slot (GatePlan.Key × Bool) GatePlan.Extra
variable (a : Arithmetic) (abi : GatePlan.ABI) (b : GatePlan.Body)
  (ports : GatePlan.Request b Native) (d : Backend) (fusion : Bool)
  (old : Previous) (args : Args) (cast : Cast) (rn : Rat → Rat) (xs : Rows)

def preparedKey : Backend → Bool → GatePlan.Key
  | .metal, f => .metal f false
  | .cuda, f => .cuda f

def launchPrepared (s : DistributionMetalBorrow.Storage) (rt : Runtime)
    (names : Names) (port : DistributionState.CudaPorts T) (host : Nat)
    (c : Circuit) (_peak : Nat) : Except Surface Pending :=
  match d with
  | .metal => metalOutput s host rt a c
  | .cuda => do
    let _ ← HostSnapshot.reservePlanes false (fun _ => 2^c.n)
      (fun im len => DistributionState.hostReserve (port.materialize im) (len*4))
    cudaOutput names host a c port

variable (s : DistributionMetalBorrow.Storage) (rt : Runtime)
  (names : Names) (port : DistributionState.CudaPorts T) (host : Nat)

-- The native f32 validator sees the same copied components. Runtime norm
-- checks on device materialization remain separate from this admission.
def requestFor (x : Start (2^b.n)) : GatePlan.Request b Native :=
  let rows := xs.map (castPair (cast.component .f32))
  {ports with key := preparedKey d fusion, current := x
              cast := match d with | .cuda => port.cast | .metal => ports.cast
              validateInput := fun _ => if validate rn .f32 b.n rows = .accepted
                then .ok () else .error .InvalidInput}

variable (identity : GatePlan.Image → Nat)

def afterInput (q : GatePlan.Request b Native) :
    Previous × Except DistributionState.Failure Pending :=
  match admission sourceAdmission (GatePlan.pre q) with
  | .error e => (old,.error (.inr (planFault e)))
  | .ok _ =>
    let (next,plan) := cached old (q.key,false) fun _ =>
      (GatePlan.construction a abi q).map fun _ => q.extra
    (next,match plan with
      | .error e => .error (.inr (planFault e))
      | .ok saved => (checkedOutput a abi q saved (launchPrepared a d s rt names port
            (identity (GatePlan.image a abi b q.key saved)))).mapError Sum.inr)

def prepareCall : Previous × Except DistributionState.Failure Pending :=
  let arg := stateArgs args (payload cast) .f32 (some xs)
  match bridge ⟨b.n,b.gates⟩ rn arg with
  | .error e => (old,.error e)
  | .ok init =>
    match start b.n init with
    | .error e => (old,.error (reject e))
    | .ok startValue =>
      let q := requestFor b ports d fusion cast rn xs port startValue
      afterInput a abi b d old s rt names port identity q

-- The same program and input are used on a cache hit and after construction.
-- Publication includes every registration failure and the complete borrow.
def SameCall (x : Start (2^b.n)) : Prop :=
  let c : Circuit := ⟨b.n,b.gates,fusion,x⟩
  let code := GatePlan.program a b (preparedKey d fusion)
  ∀ (k : Bridge) (key : Nat) (before : PreparedHandoff.Registry) (peak : Nat),
    let actual := launchPrepared a d s rt names port host c peak
    match d with
    | .metal =>
      code = .metal (build a c) ∧ actual = metalOutput s host rt a c ∧
      MetalPublication s k key host before rt a c
    | .cuda =>
      (∃ lowered, code = .cuda c.gates lowered ∧ lowered.getD (c.gates.map Sum.inl) =
        StateAdmission.ops (DistributionState.cudaInput a port) c.gates c.fused) ∧
      actual.mapError (Sum.inr : Surface → DistributionState.Failure) =
        ((DistributionState.both port.materialize (2^c.n)).bind fun _ =>
          (cudaOutput names host a c port).mapError Sum.inr) ∧
      ∀ op mem, CudaPublication names k key host before a c port op mem

private theorem same_call (x : Start (2^b.n)) :
    SameCall a b d fusion s rt names port host x := by
  unfold SameCall
  intro c code k key before peak actual
  have planned := GatePlan.program_call a b (preparedKey d fusion) x
    (DistributionState.cudaInput a port)
  cases d with
  | metal => exact ⟨planned,rfl,metal_published s k key host before rt a c⟩
  | cuda =>
    refine ⟨planned,?_,fun op mem => cuda_published names k key host before a c port op mem⟩
    simp only [actual,launchPrepared,DistributionState.both,HostSnapshot.reservePlanes,
      HostSnapshot.sourceCopyOrder, Bool.false_eq_true, ↓reduceIte, HostSnapshot.copies,Except.mapError,bind,Except.bind]
    cases DistributionState.hostReserve (port.materialize false) (2^c.n*4) <;>
      cases DistributionState.hostReserve (port.materialize true) (2^c.n*4) <;> rfl

-- Local ABI contract for a single finite word and a copy of each input
-- cell. No claim about subsequent row arithmetic or the final state.
def Upload (rows : Rows) (n : Nat) (re im : Fin (2^n) → Rat) : Prop :=
  ∀ (encode : Fields → ShotGate.Word) (planes : MixedSeed.Planes),
    (∀ w, supported .f32 w → ShotGate.decode (encode w) = some (number .f32 w)) →
    (∀ i (z : Amp), i < 2^n → rows[i]? = some z →
      planes.1 i = encode z.1 ∧ planes.2 i = encode z.2) →
    ShotGate.FiniteRow (StateAdmission.row n) planes ∧
    ∀ gates fused,
      let c : Circuit := ⟨n,gates,fused,.vector re im⟩
      let row := ShotGate.state (StateAdmission.row n) planes
      (∀ j, j < 2^n → row j = input c j) ∧
      ∀ (arithmetic : Arithmetic) (mem : MetalNumeric.Memory),
        (∀ i < 2^n, ∀ side, mem (.state,side) i = MetalNumeric.component side (row i)) →
        MetalNumeric.Uploaded (build arithmetic c) (input c) mem

private theorem upload_rows (rows : Rows) (n : Nat) (re im : Fin (2^n) → Rat)
    (values : ∀ i : Fin (2^n), (rows.map (decodeRow .f32))[i.val]? = some (some (re i,im i))) :
    Upload rows n re im := by
  intro encode planes abiWord copied
  have point (i : Fin (2^n)) :
      ShotGate.decode (planes.1 i) = some (re i) ∧ ShotGate.decode (planes.2 i) = some (im i) := by
    have v := values i
    rw [List.getElem?_map] at v
    cases h : rows[i.val]? with
    | none => simp [h] at v
    | some z =>
      obtain ⟨r,j⟩ := copied i z i.isLt h
      simp [h,decodeRow] at v
      obtain ⟨⟨hr,hj⟩,er,ej⟩ := v
      rw [r,j,abiWord _ hr,abiWord _ hj,er,ej]
      exact ⟨rfl,rfl⟩
  constructor
  · intro i hi imaginary
    have h := point ⟨i,hi⟩
    cases imaginary <;> simp [ShotGate.finite,ShotGate.value,ShotGate.words,ShotGate.index,
      MetalNumeric.selectPlane,StateAdmission.row,MixedSeed.position,h.1,h.2]
  · intro gates fused c row
    have same (j : Nat) (hj : j < 2^n) : row j = input c j := by
      have word := point ⟨j,hj⟩
      simp [row,c,input,hj,ShotGate.state,ShotGate.value,ShotGate.words,ShotGate.index,
        StateAdmission.row,MixedSeed.position,word.1,word.2]
    refine ⟨same,?_⟩
    intro arithmetic mem copy side vs sent i hi
    simp only [MetalEntry.upload,Data.scalars.injEq] at sent
    subst vs
    rw [List.getElem?_map,List.getElem?_range hi,copy i hi side,same i hi]
    rfl

def CacheResult (q : GatePlan.Request b Native)
    (out : Previous × Except DistributionState.Failure Pending) : Prop :=
  match admission sourceAdmission (GatePlan.pre q) with
  | .error e => out = (old,.error (.inr (planFault e)))
  | .ok _ =>
    let hit := old.bind fun (key,saved) => if key = (q.key,false) then some saved else none
    match (match hit with
      | some saved => Except.ok saved
      | none => (GatePlan.construction a abi q).map fun _ => q.extra) with
    | .error e => out = (old,.error (.inr (planFault e)))
    | .ok saved => out = (some ((q.key,false),saved),
        (checkedOutput a abi q saved (launchPrepared a d s rt names port
          (identity (GatePlan.image a abi b q.key saved)))).mapError Sum.inr)

private theorem cache_result (q : GatePlan.Request b Native) :
    CacheResult a abi b d old s rt names port identity q (afterInput a abi b d old s rt names port identity q) := by
  unfold CacheResult afterInput
  cases pre : admission sourceAdmission (GatePlan.pre q) with
  | error => rfl
  | ok =>
    cases old with
    | none => cases GatePlan.construction a abi q <;> simp [cached,Except.map]
    | some prev =>
      obtain ⟨key,saved⟩ := prev
      by_cases hit : key = (q.key,false)
      · subst key; simp [cached]
      · cases GatePlan.construction a abi q <;>
          simp [cached,hit,Except.map,sourceClearsBeforeBuild]

-- Width-dependent basis refusal belongs at the native input check. Earlier
-- circuit errors still win on Metal. The fallback can never reach the cache.
def simpleRequest (init : Initial) : GatePlan.Request b Native :=
  let checked := start b.n init
  {ports with key := preparedKey d fusion, current := checked.toOption.getD .zero
              cast := match d with | .cuda => port.cast | .metal => ports.cast
              validateInput := fun _ => match checked with
                | .error _ => .error .BasisIndexOutOfRange
                | .ok _ => .ok ()}

def simpleCall (index : Option Int) : Previous × Except DistributionState.Failure Pending :=
  let arg := {args with initial := .ok (index.elim Initial.zero Initial.basis)}
  match bridge ⟨b.n,b.gates⟩ rn arg with
  | .error e => (old,.error e)
  | .ok init => afterInput a abi b d old s rt names port identity
      (simpleRequest b ports d fusion port init)

private theorem basis_cells (index : Option Int) (x : Start (2^b.n))
    (initial : start b.n (index.elim Initial.zero Initial.basis) = .ok x) :
    ∀ i < 2^b.n, input ⟨b.n,b.gates,fusion,x⟩ i =
      if i = (index.map Int.toNat).getD 0 then (1,0) else (0,0) := by
      intro i hi
      cases index with
      | none => simp [start] at initial; subst x; rfl
      | some j =>
        simp only [Option.elim,start] at initial
        split at initial <;> try contradiction
        cases initial
        rfl

-- Normal readback has a separate slot. Only the readback bit changes.
theorem ordinary_start (index : Option Int) (last : Option (GatePlan.Key × GatePlan.Extra))
    (passed : bridge ⟨b.n,b.gates⟩ rn {args with mode := .run, initial := .ok (index.elim Initial.zero Initial.basis)} = .ok (index.elim Initial.zero Initial.basis)) :
    let init := index.elim Initial.zero Initial.basis
    let base := simpleRequest b ports d fusion port init
    let q := {base with key := match d with | .metal => .metal fusion true | .cuda => .cuda fusion}
    let prev := GatePlan.installed a abi b last
    let out := GatePlan.call a abi q (fun code x => .ok (code,x)) prev
    DistributionPublic.split rn {args with mode := .run, initial := .ok init} b.n init = .ok () ∧
    match admission sourceAdmission (GatePlan.pre q) with
    | .error e => out = (prev,.error e)
    | .ok _ =>
      start b.n init = .ok q.current ∧ q.current = base.current ∧
      (∀ i < 2^b.n, input ⟨b.n,b.gates,fusion,q.current⟩ i =
        if i = (index.map Int.toNat).getD 0 then (1,0) else (0,0)) ∧
      ∀ code x, out.2 = .ok (code,x) → (code,x) = (GatePlan.program a b q.key,q.current) := by
  intro init base q prev out
  constructor
  · simp only [bridge,Except.mapError,bind,Except.bind,pure,Except.pure] at passed
    repeat' first | contradiction | split at passed
    rename_i _ _ h
    split at h <;> first | contradiction | assumption
  have law := GatePlan.lifecycle a abi q (fun code x => .ok (code,x)) last
  dsimp only at law
  cases pre : admission sourceAdmission (GatePlan.pre q) with
  | error => rw [pre] at law; exact law
  | ok =>
    have made : start b.n init = .ok q.current := by
      cases h : start b.n init with
      | ok => simp [q,base,simpleRequest,h,Except.toOption]
      | error =>
        have bad : GatePlan.pre q .input = .error (.native .BasisIndexOutOfRange) := by
          simp [q,base,simpleRequest,GatePlan.pre,GatePlan.inputCheck,h,Except.mapError]
        simp only [sourceAdmission,admission,bad] at pre
        cases hc : GatePlan.pre q .circuit <;> cases hw : GatePlan.pre q .width <;>
          simp [hc,hw] at pre
    refine ⟨made,rfl,basis_cells b fusion index _ made,?_⟩
    intro code x done
    rw [pre] at law
    unfold out prev at done
    dsimp only at law
    split at law <;> rw [law] at done
    · contradiction
    · simp only at done
      split at done <;> first | contradiction | exact Except.ok.inj done.symm

#print axioms ordinary_start

theorem zero_or_basis (index : Option Int) :
    let init := index.elim Initial.zero Initial.basis
    let arg := {args with initial := .ok init}
    let out := simpleCall a abi b ports d fusion old args rn s rt names port identity index
    match bridge ⟨b.n,b.gates⟩ rn arg with
    | .error e => out = (old,.error e)
    | .ok value =>
      let q := simpleRequest b ports d fusion port value
      value = init ∧ CacheResult a abi b d old s rt names port identity q out ∧
      match start b.n init with
      | .error _ =>
        ∃ e, admission sourceAdmission (GatePlan.pre q) = .error e ∧
          out = (old,.error (.inr (planFault e)))
      | .ok x =>
        q.current = x ∧ q.validateInput x = .ok () ∧ q.key = preparedKey d fusion ∧
        (∀ i < 2^b.n, input ⟨b.n,b.gates,fusion,x⟩ i =
          if i = (index.map Int.toNat).getD 0 then (1,0) else (0,0)) ∧
        ∀ saved, SameCall a b d fusion s rt names port
          (identity (GatePlan.image a abi b q.key saved)) x := by
  intro init arg out
  unfold out simpleCall
  dsimp only
  cases h : bridge ⟨b.n,b.gates⟩ rn arg with
  | error => rfl
  | ok value =>
    have same : value = init := by
      simp only [bridge,arg,Except.mapError,bind,Except.bind,pure,Except.pure] at h
      repeat' first | contradiction | split at h
      cases h; rfl
    subst value
    dsimp only
    let q := simpleRequest b ports d fusion port init
    refine ⟨rfl,cache_result ..,?_⟩
    cases initial : start b.n init with
    | error e =>
      have failed : GatePlan.pre q .input = .error (.native .BasisIndexOutOfRange) := by
        simp [q,simpleRequest,GatePlan.pre,GatePlan.inputCheck,initial,Except.mapError]
      have refused : ∃ e, admission sourceAdmission (GatePlan.pre q) = .error e := by
        simp only [sourceAdmission,admission,failed]
        cases GatePlan.pre q .circuit <;> cases GatePlan.pre q .width <;> exact ⟨_,rfl⟩
      obtain ⟨err,stop⟩ := refused
      refine ⟨err,stop,?_⟩
      change afterInput a abi b d old s rt names port identity q = _
      unfold afterInput
      rw [stop]
    | ok x =>
      refine ⟨by simp [simpleRequest,initial,Except.toOption],by simp [simpleRequest,initial],rfl,?_,
        fun _ => same_call a b d fusion s rt names port _ x⟩
      exact basis_cells b fusion index x initial

#print axioms zero_or_basis

def PreparedInput : Prop :=
    let rows := xs.map (castPair (cast.component .f32))
    let arg := stateArgs args (payload cast) .f32 (some xs)
    let out := prepareCall a abi b ports d fusion old args cast rn xs s rt names port identity
    match bridge ⟨b.n,b.gates⟩ rn arg with
    | .error e => out = (old,.error e)
    | .ok init =>
      validate rn .f32 b.n rows = .accepted ∧
      (∃ v : AcceptedBranches.Vector .f32, erase v = rows) ∧
      ∃ re im, start b.n init = .ok (.vector re im) ∧ rows.length = 2^b.n ∧
        (∀ i : Fin (2^b.n), (rows.map (decodeRow .f32))[i.val]? = some (some (re i,im i))) ∧
        Upload rows b.n re im ∧
        (∀ saved, SameCall a b d fusion s rt names port
          (identity (GatePlan.image a abi b (preparedKey d fusion) saved)) (.vector re im)) ∧
        let q := (requestFor b ports d fusion cast rn xs port (.vector re im))
        q.key = preparedKey d fusion ∧ q.key.fused = fusion ∧
        q.current = .vector re im ∧ q.validateInput q.current = .ok () ∧
        CacheResult a abi b d old s rt names port identity q out

theorem prepared_input :
    PreparedInput a abi b ports d fusion old args cast rn xs s rt names port identity := by
  unfold PreparedInput
  intro rows arg out
  unfold out prepareCall
  dsimp only
  unfold arg
  cases passed : bridge ⟨b.n,b.gates⟩ rn (stateArgs args (payload cast) .f32 (some xs)) with
  | error => rfl
  | ok init =>
    obtain ⟨hi,hs⟩ := split_input ⟨b.n,b.gates⟩ args rn (payload cast) (some xs) init passed
    change Except.ok (Initial.vector .f32 (rows.map (decodeRow .f32))) = Except.ok init at hi
    cases hi
    have valid : validate rn .f32 b.n rows = .accepted := by
      unfold DistributionPublic.split at hs
      simp only [bind,Except.bind] at hs
      unfold validate
      change InitialStateHandoff.validateInput rn .f32 (2^b.n) (rows.map (decodeRow .f32)) = .accepted
      split at hs
      · contradiction
      split at hs
      · contradiction
      · exact of_not_not (by assumption)
    have scan : InitialStateHandoff.scan rn (prec .f32) (some (0,0))
        (rows.map (decodeRow .f32)) ≠ none := by
      intro bad
      simp [validate,InitialStateHandoff.validateInput,bad] at valid
      split at valid <;> contradiction
    obtain ⟨re,im,h,len,values⟩ := vector_input rn b.n _ valid
    refine ⟨valid,finite rn .f32 rows _ scan,re,im,h,by simpa using len,values,upload_rows rows b.n re im values,
      fun _ => same_call a b d fusion s rt names port _ _,?_⟩
    dsimp only
    rw [h]
    dsimp only
    refine ⟨rfl,by cases d <;> rfl,rfl,?_,?_⟩
    · change (if validate rn .f32 b.n rows = .accepted then Except.ok () else
        Except.error (Native.InvalidInput)) = .ok ()
      simp [valid]
    set q := requestFor b ports d fusion cast rn xs port (.vector re im)
    exact cache_result ..

-- Specialize to the methods produced by Qulomb's generated dispatch. Upstream
-- circuit construction and scalar primitives remain local input contracts.
open DistributionQuri.Dispatch GateCache.BuilderLifecycle
def deviceOf : Backend → DeviceAdmission.Device
  | .metal => .metal
  | .cuda => .cuda

theorem from_dispatch (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (bits : Nat) (raw : List DistributionQuri.Dispatch.Payload) (ys : List NativeCall.Method)
    (scanned : scan (NativeCall.effects h) (fun x => NativeCall.convert m h.n x.2 x.1) []
      ((raw.map (fields bits)).map (stateStep ∘ dispatch math false h.n)) = .ok ys)
    (built : circuit h m ys = .ok b)
    (features : DeviceAdmission.Build) (fm fc : Bool)
    (dev : DeviceAdmission.Device) (prec : DeviceAdmission.Precision)
    (selected : DeviceAdmission.admitted features fm fc
      (deviceOf d) .f32 = .ok (dev,prec)) :
    (dev = (deviceOf d) ∧ prec = .f32) ∧
    b.n = h.n ∧
    (((raw.map (fields bits)).map (stateStep ∘ dispatch math false h.n)).filterMap
      (fun x => x.toOption.join)).zipIdx.map (fun x => NativeCall.convert m h.n x.2 x.1) =
        b.gates.map Except.ok ∧
    PreparedInput a abi b ports d fusion old args cast rn xs s rt names port identity := by
  obtain ⟨width,eq,_⟩ := NativeCall.accepted h 0 [] _ b built a abi ports
  rw [NativeCall.concrete_order] at eq
  refine ⟨DeviceAdmission.admitted_identity _ _ _ _ _ _ _ selected,width,?_,prepared_input ..⟩
  rw [(ordered _ _ _ _ _ scanned).1]
  exact eq

#print axioms from_dispatch
#print axioms prepared_input
end
end DistributionStateOwner
