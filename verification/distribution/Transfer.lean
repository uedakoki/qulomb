import OwnerJoin

namespace DistributionTransfer
open PublicPairs PreparedHandoff PreparedHandoffSource PreparedOwnership PreparedCallTrace
open DistributionOwner ObservableRoutes PreparedAccounting
open RetainedCpuPauli (Batch Planes)
open Marginal (Refusal)

-- Only local responses, not a supplied output vector or total byte charge.
structure IO (E : Type) where
  setup : Except E Unit
  reduce : Nat → PauliReduction.Word → Except E Unit
  copy : Nat → Except E Unit
  sync : Except E Unit
  read : Except E Nat
  decode : Except E Unit
  malformed : E

def visit (io : IO E) (i : Nat) : List PauliReduction.Word → Except E Unit
  | [] => .ok ()
  | w :: ws => do
    io.reduce i w
    io.copy i
    visit io (i+1) ws

theorem first (io : IO E) (pre post : List PauliReduction.Word) (w : PauliReduction.Word)
    (e : E) (ready : visit io 0 pre = .ok ())
    (bad : (io.reduce pre.length w >>= fun _ => io.copy pre.length) = .error e) :
    visit io 0 (pre ++ w :: post) = .error e := by
  have append (xs ys : List PauliReduction.Word) (i : Nat) :
      visit io i (xs ++ ys) = (visit io i xs).bind fun _ => visit io (i+xs.length) ys := by
    induction xs generalizing i with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.cons_append,visit,ih,List.length_cons,bind,Except.bind]
      rw [show i+1+xs.length = i+(xs.length+1) by omega]
      cases io.reduce i x <;> cases io.copy i <;> rfl
  rw [append,ready]
  simp only [Except.bind,Nat.zero_add,visit,bind] at *
  cases h : io.reduce pre.length w <;> simp [h] at bad ⊢
  · exact bad
  · rw [bad]

def checked (io : IO E) (n : Nat) : Except E Nat := do
  io.sync
  let bytes ← io.read
  if bytes ≠ n*4 then throw io.malformed
  io.decode
  return bytes

theorem checked_size (io : IO E) (n bytes : Nat) (ok : checked io n = .ok bytes) :
    bytes = n*4 ∧ io.read = .ok bytes := by
  simp only [checked,bind,Except.bind,pure,Except.pure] at ok
  repeat' first | contradiction | split at ok
  cases ok
  simp_all

-- The route is selected from converted operator rows. An identity row is one
-- scalar even though its factor list is empty.
theorem produced (d : Backend) (n : Nat) (p : Planes) (rows : Terms)
    (legal : ∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w) :
    ∃ xs, completed (E := Failure) (device d) n (converted rows).route p = .committed (.ok xs) ∧
      xs.length = rows.length := by
  have len : (converted rows).route.requestedWords.length = rows.length := by
    simp [converted,words_preserved]
  generalize (converted rows).route = b at *
  let back : PreparedGpuPauli.Backend := match d with | .metal => .metal | .cuda => .cuda
  have eq : completed (E := Failure) (device d) n b p = gpu back n p b := by cases d <;> rfl
  rw [eq]
  cases b with
  | singleZ qs =>
    exact ⟨_,PreparedGpuZ.produced_in_order back n p id (fun _ _ _ => 0) [qs],len⟩
  | multiZ qs =>
    refine ⟨_,PreparedGpuZ.produced_in_order back n p id (fun _ _ _ => 0) qs,?_⟩
    simpa [Batch.requestedWords] using len
  | general ws =>
    refine ⟨_,PreparedGpuAction.scores_in_order back n p ws legal,?_⟩
    simpa [Batch.requestedWords] using len

-- Rust checks payload size, then estimated, then actual, before the first allocation.
def preflight (limit : Nat) (old : Counters) (n : Nat) : Except Refusal Unit :=
  if limit < 4*n then .error .size
  else if limit < old.estimate + 4*n then .error .estimatedBytes
  else if limit < old.actual + 4*n then .error .actualBytes
  else .ok ()

-- Projected from the three Rust preflight arguments and the Python f32 metrics.
def sourceCount : Batch → Nat
  | .singleZ _ => 1
  | .multiZ zs => zs.length
  | .general terms => terms.length

def sourceBytes (bytes : Nat) : Batch → Nat
  | .singleZ _ => max bytes 4
  | .multiZ zs => max bytes (zs.length * 4)
  | .general terms => max bytes (terms.length * 4)

theorem counts (b : Batch) : sourceCount b = b.requestedWords.length := by
  cases b <;> simp [sourceCount,Batch.requestedWords]

theorem reported (b : Batch) (bytes : Nat) :
    sourceBytes bytes b = max bytes (b.requestedWords.length * 4) := by
  cases b <;> simp [sourceBytes,Batch.requestedWords]

def transfer (io : IO Failure) (limit : Nat) (old : Counters) (rows : Terms)
    (invalid : Except Failure Unit) (translate : Refusal → Failure) : Except Failure Nat := do
  invalid
  if rows.isEmpty then return 0
  let ws := (converted rows).route.requestedWords
  (preflight limit old (sourceCount (converted rows).route)).mapError translate
  io.setup
  visit io 0 ws
  checked io ws.length

theorem zero (io : IO Failure) (limit : Nat) (old : Counters) (translate : Refusal → Failure) :
    transfer io limit old [] (.ok ()) translate = .ok 0 := rfl

theorem delivered (io : IO Failure) (limit : Nat) (old : Counters) (rows : Terms)
    (valid : Except Failure Unit) (translate : Refusal → Failure) (bytes : Nat)
    (live : rows ≠ []) (ok : transfer io limit old rows valid translate = .ok bytes) :
    bytes = rows.length*4 ∧ io.read = .ok bytes ∧
    (PreparedAccounting.step limit old ⟨rows.length,true⟩) =
      (⟨old.estimate+bytes,old.actual+bytes⟩,rows.length) := by
  have len : (converted rows).route.requestedWords.length = rows.length := by
    simp [converted,words_preserved]
  cases pf : preflight limit old rows.length <;>
    simp only [transfer,counts,pf,len,List.isEmpty_iff,live,↓reduceIte,bind,Except.bind,
    Except.mapError] at ok
  all_goals repeat' first | contradiction | split at ok
  all_goals
    obtain ⟨rfl,read⟩ := checked_size _ _ _ ok
    refine ⟨rfl,read,?_⟩
    simp only [PreparedAccounting.step, PreparedAccounting.bytes_f32]
    unfold preflight at pf
    repeat' first | contradiction | split at pf
    split
    · simp [Nat.mul_comm]
    · simp_all only [true_and]; omega

-- Normalized Pauli words keep identity rows. Validate in caller order.
open Classical in
noncomputable def validate (width : Nat) (bad : PauliReduction.Word → Failure) :
    List PauliReduction.Word → Except Failure Unit
  | [] => .ok ()
  | w :: ws =>
    if w.Pairwise (fun a b => a.2 ≠ b.2) ∧ ∀ f ∈ w, f.2 < width then
      validate width bad ws
    else .error (bad w)

theorem admitted (width : Nat) (bad : PauliReduction.Word → Failure) (ws : List PauliReduction.Word)
    (fits : width ≤ 64) (ok : validate width bad ws = .ok ()) :
    ∀ w ∈ ws, PreparedGpuAction.admitted w := by
  induction ws with
  | nil => simp
  | cons w ws ih =>
    rw [validate] at ok
    split at ok
    · rename_i valid
      intro y hy
      rcases List.mem_cons.mp hy with rfl | h
      · exact ⟨valid.1,fun f hf => Nat.lt_of_lt_of_le (valid.2 f hf) fits⟩
      · exact ih ok y h
    · contradiction

theorem priority (io : IO Failure) (limit : Nat) (old : Counters) (rows : Terms)
    (valid : Except Failure Unit) (translate : Refusal → Failure) (nonempty : rows ≠ []) :
    transfer io limit old rows valid translate =
      match valid with
      | .error e => .error e
      | .ok _ => match preflight limit old rows.length with
        | .error e => .error (translate e)
        | .ok _ => io.setup.bind fun _ =>
          (visit io 0 (rows.map Prod.fst)).bind fun _ => checked io rows.length := by
  simp only [transfer,counts,converted,words_preserved,List.length_map,List.isEmpty_iff,nonempty,↓reduceIte]
  cases valid <;> cases preflight limit old rows.length <;> rfl

-- Keep explicit I factors for the full public range check. Native dispatch
-- drops only those factors, never the enclosing row or its coefficient.
open SparseOperator (Tag Term sourceEstimate sourceInRange sourceGeneralTerm sourceZTerm)
abbrev InputRows := List (Term × WeightedReduction.C)

def factor : Tag × Nat → Option (PauliReduction.Factor × Nat)
  | (.i,_) => none
  | (.x,i) => some (.x,i)
  | (.y,i) => some (.y,i)
  | (.z,i) => some (.z,i)

def lowerRows (rows : InputRows) : Terms :=
  rows.map fun r => (r.1.filterMap factor,r.2)

theorem projected (term : Term) :
    (sourceGeneralTerm term).map (List.filterMap factor) = some (term.filterMap factor) ∧
    ((term.filterMap factor).filter fun f => f.1 == .z).map Prod.snd = sourceZTerm term ∧
    (term.filterMap factor).all (fun f => f.1 == .z) =
      term.all (fun f => f.1 == .i || f.1 == .z) := by
  have parse := SparseOperator.general_slot [term] 0
  simp only [List.map_cons,List.getElem?_cons_zero,Option.map_some,Function.comp_apply,
    Option.some.injEq] at parse
  rw [parse]
  clear parse
  simp only [Option.map_some,Option.some.injEq,sourceZTerm]
  induction term with
  | nil => simp
  | cons h t ih =>
    rcases h with ⟨tag,i⟩
    cases tag <;> simp [List.filterMap_cons,factor,ih.1,ih.2.1,ih.2.2,beq_iff_eq] <;> rfl

-- The Z-only route is decided before lowering. In particular [I] and []
-- have different arity even though neither contains a non-identity factor.
theorem dispatch (rows : InputRows) :
    let terms := rows.map Prod.fst
    let ws := (lowerRows rows).map Prod.fst
    (converted (lowerRows rows)).route =
      if terms.all (fun t => t.all (fun f => f.1 == .i || f.1 == .z)) then
        match terms.map sourceZTerm with
        | [qs] => .singleZ qs
        | zs => .multiZ zs
      else .general ws := by
  intro terms ws
  have flags : ws.all (fun w => w.all (fun f => f.1 == .z)) =
      terms.all (fun t => t.all (fun f => f.1 == .i || f.1 == .z)) := by
    simp [ws,terms,lowerRows,List.all_map,Function.comp_def,(projected _).2.2]
  change chooseBatch ws = _
  unfold chooseBatch
  rw [flags]
  split
  · rename_i hz
    have payload : ws.map (List.map Prod.snd) = terms.map sourceZTerm := by
      have mapped : ws = terms.map (List.filterMap factor) := by
        simp [ws,terms,lowerRows,Function.comp_def]
      rw [mapped]
      rw [List.map_map]
      refine List.map_congr_left fun t ht => ?_
      have all := (projected t).2.2.trans (List.all_eq_true.mp hz t ht)
      have same := List.filter_eq_self.mpr (List.all_eq_true.mp all)
      simpa only [same,Function.comp_apply] using (projected t).2.1
    rw [payload]
    cases terms.map sourceZTerm with
    | nil => rfl
    | cons _ tail => cases tail <;> rfl
  · rfl

#print axioms dispatch

-- The callback is not evaluated for malformed operators. Empty operators
-- take the release path instead of requesting a zero-sized device buffer.
def entry (n : Nat) (rows : InputRows) (release : Except Failure Unit)
    (prepare : Terms → Except Failure Nat) :=
  sourceEstimate n (rows.map Prod.fst) fun _ =>
    .ok (if rows.isEmpty then release.map (fun _ => 0) else prepare (lowerRows rows))

theorem outside (n : Nat) (rows : InputRows) (release : Except Failure Unit)
    (prepare : Terms → Except Failure Nat) (r : Term × WeightedReduction.C) (hr : r ∈ rows)
    (f : Tag × Nat) (hf : f ∈ r.1) (bad : n ≤ f.2) :
    entry n rows release prepare = .error .index :=
  SparseOperator.malformed_skips_prepare n (rows.map Prod.fst) _ r.1
    (List.mem_map.mpr ⟨r,hr,rfl⟩) f hf bad

theorem source_route (n : Nat) (rows : InputRows) (release : Except Failure Unit)
    (prepare : Terms → Except Failure Nat)
    (inside : ∀ r ∈ rows, ∀ f ∈ r.1, f.2 < n) :
    let native := lowerRows rows
    let batch := (converted native).route
    entry n rows release prepare =
      .ok (if rows.isEmpty then release.map (fun _ => 0) else prepare native) ∧
    sourceCount batch = rows.length ∧ (converted native).weights = rows.map Prod.snd ∧
    batch.requestedWords = rows.map (fun r => r.1.filterMap factor) ∧
    (∀ bytes, sourceBytes bytes batch = max bytes (rows.length*4)) := by
  have range : sourceInRange n (rows.map Prod.fst) = true := by
    rw [SparseOperator.range_check_iff]
    intro term ht
    obtain ⟨r,hr,rfl⟩ := List.mem_map.mp ht
    exact inside r hr
  simp [entry,sourceEstimate,range,counts,reported,converted,words_preserved,
    lowerRows,Function.comp_def]

#print axioms projected
#print axioms outside
#print axioms source_route

-- Once acquired, every failed local step is a native rejection. A later
-- Python wrapper failure is outside this commit point.
def reply (d : Backend) (n : Nat) (rows : Terms) (p : Planes) :
    Except Failure Nat → Native Failure
  | .error e => .rejected e
  | .ok _ => completed (device d) n (converted rows).route p

def EstimateResult (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (t : Nat) (read : Memory)
    (n limit : Nat) (input : InputRows) (invalid : PauliReduction.Word → Failure)
    (ports : Nat → Banks → Planes → Terms → IO Failure) (translate : Refusal → Failure)
    (bad : Failure) (cleanup wrap : Except Failure Unit) : Prop :=
    let rows := lowerRows input
    let current := install d k key before (.ok x)
    let hit := acquire current.1.slot key false none
    let payload := hit.1.handle.bind current.2
    let p := readAt d current.2 read t
    let io := ports k.generation ((payload.bind (general d)).getD (0,0,0,0)) p rows
    let old := ((current.2 t).map (·.accounting)).getD ⟨0,0⟩
    let valid := validate n invalid (converted rows).route.requestedWords
    let tx := transfer io limit old rows valid translate
    let native := reply d n rows p tx
    let r := PreparedCallTrace.borrow limit current.1.slot ⟨true,true,old⟩ native
      (converted rows).weights bad cleanup wrap
    let call := fun closed guard =>
      invoke limit closed bad guard current.1.slot key (.error bad) (.error bad)
        (fun h => ⟨true,true,((current.2 h).map (·.accounting)).getD ⟨0,0⟩⟩)
        (readAt d current.2 read) (fun v => reply d n rows v tx)
        (converted rows).weights bad cleanup wrap
    let b := x.buffers
    entry n input cleanup (fun rs =>
      transfer (ports k.generation ((payload.bind (general d)).getD (0,0,0,0)) p rs)
        limit old rs (validate n invalid (converted rs).route.requestedWords) translate) = .ok tx ∧
    hit.1.handle = some t ∧ hit.2 = [] ∧
    io = ports k.generation (b.client,b.real,b.imag,b.extent) p rows ∧
    p = planes (read k.generation) (b.client,b.real,b.imag,b.extent) ∧
    (∀ guard, call true guard = ⟨current.1.slot,[],.error bad⟩) ∧
    (∀ e, call false (.error e) = ⟨current.1.slot,[],.error e⟩) ∧
    call false (.ok ()) = ⟨r.slot,r.actions,r.value⟩ ∧
    match tx with
    | .error e => r.value = .error e ∧ r.charged = 0 ∧ r.owner.counters = x.counts
    | .ok bytes => ∃ scores, native = .committed (.ok scores) ∧
        scores.length = input.length ∧ bytes = scores.length*4 ∧
        io.read = .ok bytes ∧ sourceBytes bytes (converted rows).route = bytes ∧
        r.charged = scores.length ∧
        r.owner.counters = ⟨x.counts.estimate+bytes,x.counts.actual+bytes⟩ ∧
        r.value = wrap.map fun _ => WeightedReduction.reference
          (scores.map (·, (0 : Rat))) (converted rows).weights

theorem estimated (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (t : Nat) (read : Memory)
    (sync : k.sync (selected (route d))
      (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok)
    (boxed : k.box (issue k.generation (selected (route d)) x.host (store d x.buffers)
      x.counts) = .ok t) (wrapped : k.wrap t = .ok ())
    (n limit : Nat) (input : InputRows) (nonempty : input ≠ [])
    (inside : ∀ r ∈ input, ∀ f ∈ r.1, f.2 < n)
    (width : n ≤ 64) (invalid : PauliReduction.Word → Failure)
    (ports : Nat → Banks → Planes → Terms → IO Failure) (translate : Refusal → Failure)
    (bad : Failure) (cleanup wrap : Except Failure Unit) :
    EstimateResult d k key before x t read n limit input invalid ports translate bad cleanup wrap := by
  unfold EstimateResult
  intro rows current hit payload p io old valid tx native r call b
  have live : rows ≠ [] := by simp [rows,lowerRows,nonempty]
  constructor
  · rw [(source_route n input cleanup _ inside).1]
    simp only [List.isEmpty_iff,nonempty,↓reduceIte]
    rfl
  obtain ⟨handle,idle,banks,account,data⟩ := borrowed d k key before x t read sync boxed wrapped
  change old = x.counts at account
  refine ⟨handle,idle,?_,data,?_⟩
  · change payload.bind (general d) = _ at banks
    unfold io
    rw [banks]; rfl
  refine ⟨fun _ => rfl,fun e => preflight_rejection ..,?_,?_⟩
  · have commit := (((retained d k key before x k.sync k.runtime sync).2.2 t boxed).2 wrapped).1
    have slot : current.1.slot = ⟨some key,some t⟩ := by rw [show current.1 = _ from commit]
    unfold call r
    rw [slot]
    simp only [invoke,Bool.false_eq_true,↓reduceIte,same_identity_reuses]
    simp [sourceHit]
    <;> exact ⟨rfl,rfl,rfl⟩
  unfold r native
  cases ht : tx with
  | error e =>
    have h := native_rejection limit current.1.slot ⟨true,true,old⟩ e
      (converted rows).weights bad cleanup wrap
    exact ⟨h.2.2.2.2.2,h.2.2.2.2.1,h.2.2.2.1.trans account⟩
  | ok bytes =>
    obtain ⟨size,actual,charge⟩ := delivered io limit old rows valid translate bytes live ht
    have passed : valid = .ok () := by
      cases hv : valid with
      | error =>
        unfold tx at ht
        rw [priority _ _ _ _ _ _ live,hv] at ht
        contradiction
      | ok u => cases u; rfl
    obtain ⟨scores,eq,len⟩ := produced d n p rows (admitted n invalid _ width passed)
    rw [account] at charge
    have shape : scores.length = (converted rows).weights.length := by simp [converted,len]
    have hand := valid_handoff limit current.1.slot ⟨true,true,old⟩ scores
      (converted rows).weights bad cleanup wrap shape
    simp only [reply,eq]
    refine ⟨scores,rfl,by simp [len,rows,lowerRows],by rw [len,size],actual,by simp [reported,converted,words_preserved,size],?_,?_,hand.2.2⟩
    all_goals
      have value := (PreparedEgress.public_preserves_complex_weights (ε := Failure) scores
        (converted rows).weights shape).1
      simp only [PreparedEgress.source_readback] at value
      change PreparedEgress.publicResult (.ok scores) _ = _ at value
      simp only [PreparedCallTrace.borrow,weighted,values,value,PreparedAccounting.reduce,
        Owner.live,committed,Bool.true_and,↓reduceIte,← shape,len,charge,account]

theorem failed_row (io : IO Failure) (limit : Nat) (old : Counters) (rows : Terms)
    (translate : Refusal → Failure) (pre post : List PauliReduction.Word)
    (w : PauliReduction.Word) (e : Failure)
    (order : (converted rows).route.requestedWords = pre ++ w :: post)
    (fits : preflight limit old rows.length = .ok ()) (setup : io.setup = .ok ())
    (ready : visit io 0 pre = .ok ())
    (bad : (io.reduce pre.length w >>= fun _ => io.copy pre.length) = .error e) :
    transfer io limit old rows (.ok ()) translate = .error e := by
  have len : (pre ++ w :: post).length = rows.length := by
    rw [← order]; simp [converted,words_preserved]
  have live : rows ≠ [] := by intro h; simp [h] at len
  simp [transfer,counts,live,order,← len] at *
  <;> simp [fits,setup,first io pre post w e ready bad,Except.mapError,bind,Except.bind] at *

open Marginal

-- A Metal marginal issues one bin-vector request, not a reduction per qubit.
def bins (io : IO Refusal) (_ : PreparedMarginal) (qs : List Nat) : Except Refusal Unit :=
  io.setup.bind fun _ => (checked io (2^qs.length)).map fun _ => ()

theorem marginal_transfer (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (t : Nat) (read : Memory)
    (sync : k.sync (selected (route .metal))
      (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok)
    (boxed : k.box (issue k.generation (selected (route .metal)) x.host (store .metal x.buffers)
      x.counts) = .ok t) (wrapped : k.wrap t = .ok ())
    (n limit : Nat) (head : Int) (tail : List Int)
    (ports : Nat → Banks → Planes → List Int → IO Refusal) :
    let reg := (install .metal k key before (.ok x)).2
    let p := readAt .metal reg read t
    let state : PreparedMarginal := ⟨n,.metal,Observables.masses p n⟩
    let io := ports k.generation (((reg t).bind (general .metal)).getD (0,0,0,0)) p (head::tail)
    let old := ((reg t).map (·.accounting)).getD ⟨0,0⟩
    let out := preparedMarginal limit old (some state) head tail (bins io)
    let b := x.buffers
    io = ports k.generation (b.client,b.real,b.imag,b.extent)
      (planes (read k.generation) (b.client,b.real,b.imag,b.extent)) (head::tail) ∧
    (∀ e, out.2 = .error e → out.1 = x.counts) ∧
    ∀ values, out.2 = .ok values →
      values.length = 2^(head::tail).length ∧ io.read = .ok (values.length*4) ∧
      out.1 = ⟨x.counts.estimate+values.length*4,x.counts.actual+values.length*4⟩ := by
  intro reg p state io old out b
  obtain ⟨handle,_,addr,account,data⟩ := borrowed .metal k key before x t read sync boxed wrapped
  rw [handle] at addr
  change (reg t).bind (general .metal) = _ at addr
  change p = _ at data
  change old = x.counts at account
  constructor
  · unfold io; rw [addr,data]; rfl
  have h := DistributionOwner.marginal .metal k key before x t read sync boxed wrapped
    n limit head tail (bins io)
  refine ⟨h.1,?_⟩
  intro vals ok
  have scan := ordered_subset_from_source n 0 [] (head::tail) (by simp)
  have proof := ok
  unfold out at proof
  simp only [preparedMarginal,PreparedAccounting.bytes_f32,account,show state.width = n from rfl,
    scan] at proof
  cases valid : orderedSubset n [] (head::tail) with
  | error e => rw [valid] at proof; contradiction
  | ok qs =>
    simp only [valid] at proof
    split at proof
    · contradiction
    split at proof
    · contradiction
    split at proof
    · contradiction
    cases recv : bins io state qs with
    | error e => rw [recv] at proof; contradiction
    | ok u =>
      have result := prepared_success_same_owner .f32 limit old state head tail qs (bins io)
        valid (by rw [bytes_f32]; omega) (by rw [bytes_f32, account]; omega)
        (by rw [bytes_f32, account]; omega) recv
      unfold out at ok ⊢
      rw [result] at ok ⊢
      cases ok
      have size := accepted_subset_keeps_positions n [] _ _ valid
      have len : qs.length = (head::tail).length := by rw [size,List.length_map]
      unfold bins at recv
      cases setup : io.setup <;> rw [setup] at recv
      · contradiction
      cases hx : checked io (2^qs.length) with
      | error => rw [hx] at recv; contradiction
      | ok bytes =>
        obtain ⟨rfl,readback⟩ := checked_size _ _ _ hx
        simp only [List.length_map,List.length_range,account,bytes_f32]
        exact ⟨by rw [len],readback,by rw [Nat.mul_comm 4]⟩

#print axioms counts
#print axioms reported
#print axioms priority
-- This projection only counts the returned bins. It does not choose a
-- normalization policy for the empty subset.
theorem empty_subset (state : PreparedMarginal) (_metal : state.device = .metal)
    (old : Counters) (limit : Nat) (io : IO Refusal) :
    let count := 2 ^ ([] : List Nat).length
    let result := (preflight limit old count).bind fun _ => bins io state []
    let after := (PreparedAccounting.step limit old ⟨count,result.isOk⟩).1
    match result with
    | .error _ => after = old
    | .ok _ => (fromOwner state []).length = 1 ∧ io.read = .ok 4 ∧
        after = ⟨old.estimate+4,old.actual+4⟩ := by
  intro count result after
  unfold after
  cases h : result with
  | error => exact (congrArg Prod.fst (failed_backend_does_not_charge .f32 limit old count))
  | ok =>
    have size := prepared_marginal_bins state []
    have gate : preflight limit old count = .ok () := by
      cases g : preflight limit old count with
      | error => unfold result at h; rw [g] at h; contradiction
      | ok u => cases u; rfl
    unfold result at h
    rw [gate] at h
    change bins io state [] = _ at h
    unfold bins at h
    cases setup : io.setup <;> rw [setup] at h
    · contradiction
    cases read : checked io (2^([] : List Nat).length) with
    | error => rw [read] at h; contradiction
    | ok bytes =>
      obtain ⟨rfl,actual⟩ := checked_size _ _ _ read
      refine ⟨by simp [size],actual,?_⟩
      unfold preflight at gate
      repeat' first | contradiction | split at gate
      change (PreparedAccounting.step limit old ⟨count,true⟩).1 = _
      have fits : 4*count ≤ limit ∧ old.estimate + 4*count ≤ limit ∧ old.actual + 4*count ≤ limit := by omega
      rw [PreparedAccounting.step,ite_eq_left ⟨rfl,fits⟩]
      rfl

theorem marginal_priority (limit : Nat) (old : Counters) (state : PreparedMarginal)
    (head : Int) (tail : List Int) (io : IO Refusal) (e : Refusal)
    (failed : ((orderedSubset state.width [] (head::tail)).bind fun qs =>
      preflight limit old (2^qs.length)) = .error e) :
    preparedMarginal limit old (some state) head tail (bins io) = (old,.error e) := by
  cases valid : orderedSubset state.width [] (head::tail) with
  | error bad =>
    rw [valid] at failed
    cases failed
    exact prepared_invalid_subset .f32 _ _ _ _ _ _ _ valid
  | ok qs =>
    have scan := ordered_subset_from_source state.width 0 [] (head::tail) (by simp)
    simp only [valid,Except.bind,preflight] at failed
    simp only [preparedMarginal,PreparedAccounting.bytes_f32,scan,valid]
    repeat' first | contradiction | split at failed
    all_goals cases failed; simp_all only [↓reduceIte]

#print axioms empty_subset
#print axioms marginal_priority
#print axioms admitted
#print axioms zero
#print axioms estimated
#print axioms failed_row
#print axioms marginal_transfer
#print axioms first
#print axioms checked_size
#print axioms produced
#print axioms delivered
end DistributionTransfer
