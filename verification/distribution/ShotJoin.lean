import MetalShots
import ShotSequence

namespace DistributionShots
open DistributionCuda.Entry DistributionMeasurement GpuCall MixedSeed MeasurementHistory
open GpuAdjacentConditional GpuMeasurementReplay SeedOrigin ShotHistogram GpuMixedReplay
open GpuShotPublication
open GpuShotTrajectory (Backend)
open MetalEntry (Source)
noncomputable section

structure Model where
  a : MetalEntry.Arithmetic
  op : ShotGate.Ops
  issue : ShotGate.Issue

variable (z : Model) (q : Input Source) (p : Ports Source)

def ports : Ports Source :=
  {p with arity := ShotGate.arity, launch := ShotGate.launch z.a z.op z.issue}

abbrev Cmd := Instruction Source

def mass (c : Cut) (l : Layout) (v : Planes) (ts : List Nat) (k : Nat) : Option Nat :=
  if ts.length ≤ 32 then
    some (MidFloat.mass c.round (MidFloat.squares
      (((List.range (2^l.n)).filter (fun i =>
        MidMeasurement.foldPack (MidMeasurement.sourcePartition i) ts 0 0 == k)).map
          fun i => (c.magnitude (ShotGate.words l v i).1,c.magnitude (ShotGate.words l v i).2))))
  else WideRank.sourceBinMass (WideProbability.foldPairValues c.fma
    ((WideProbability.conditioned l.n ts k).map (ShotGate.words l v)))

theorem values (c : Cut) (l : Layout) (v : Planes) (ts : List Nat) (k : Nat)
    (valid : l.Admitted ts) (inside : k < 2^ts.length) :
    MixedSeed.observed c l v ts k = mass c l v ts k := by
  unfold MixedSeed.observed reachedBin mass
  split
  · rw [ShotGate.narrow_words]
  · unfold WideRank.evaluatedMass
    rw [ShotGate.wide_words l v c.fma ts k valid inside]
    rfl

theorem packed (basis : Nat) (ts : List Nat) : Measurement.pack basis ts < 2^ts.length := by
  induction ts with
  | nil => simp [Measurement.pack]
  | cons t ts ih =>
    cases bit : basis.testBit t <;> simp [Measurement.pack,bit,pow_succ] <;> omega

def Segment (b : Backend) (l : Layout) (gs : List Source) (mid : Planes) : Prop :=
  ∀ f, ShotGate.Laws z.op f → MetalNumeric.Rate f → ShotGate.FiniteRow l mid →
    ShotGate.ready z.op f l (MetalNumeric.lift ∘ ShotGate.state l mid) (ShotGate.batch z.a b gs) →
    let out := ShotGate.latest z.a z.op b l gs mid
    let expr := (ShotGate.batch z.a b gs).foldl ShotGate.next (MetalNumeric.lift ∘ ShotGate.state l mid)
    ShotGate.FiniteRow l out ∧ MetalNumeric.Close (2^l.n) (ShotGate.state l out) expr ∧
      MetalNumeric.exactPlane expr =
        gs.foldl (fun x g => ShotGate.exactGate (ShotGate.gateView z.a b g) x) (ShotGate.state l mid)

theorem segment (b : Backend) (l : Layout) (gs : List Source) (mid : Planes) :
    Segment z b l gs mid :=
  fun _ laws rate src domain => ShotGate.segment_bound _ _ _ _ laws rate src domain

def Linked (r : Request) (b : Backend) (s : Nat) (code : List Cmd)
    (final : Planes) (hits : List Hit) : Prop :=
  ∀ (pre : List Cmd) (gs : List Source) (m : MeasurementOp) (after : List Source)
    (rest : List Cmd), code = pre ++ (gs.map Sum.inl ++ .inr m :: (after.map Sum.inl ++ rest)) →
    let l := layout r b s
    let initial := (start r l).read.1
    ∃ mid, ∃ prior : List Hit, ∃ basis scale later w,
      let v := ShotGate.latest z.a z.op b l gs mid
      let c := logical r s prior.length
      let k := Measurement.pack basis m.d.1
      hits = prior ++ (basis,m.d)::later ∧
      history (position l) initial (MixedSeed.schedule r b s 0
        (pre.map (lower ShotGate.arity (ShotGate.launch z.a z.op z.issue) b))) = .ok (mid,prior) ∧
      Segment z b l gs mid ∧
      Segment z b l after (ShotGate.projected l v m basis scale) ∧
      selectBin false c m (MixedSeed.observed c l v m.d.1) = some k ∧
      (∀ j < 2^m.d.1.length, MixedSeed.observed c l v m.d.1 j = mass c l v m.d.1 j) ∧
      mass c l v m.d.1 k = some (w+1) ∧
      scale = r.fp.scale (decide (32 < m.d.1.length)) (w+1) ∧
      Path (ShotGate.launch z.a z.op z.issue) r b s (prior.length+1)
        (ShotGate.latest z.a z.op b l after (ShotGate.projected l v m basis scale)) rest final later ∧
      (32 < m.d.1.length → ∃ counts largest,
        Workspace.levels 6 (2^m.d.1.length) = some counts ∧
        Workspace.levels 6 (2^peakWidth q.gates) = some largest ∧
        Workspace.bytes l.shots counts ≤ Workspace.bytes l.shots largest ∧
        Workspace.bytes l.shots largest ≤ l.shots * 2^peakWidth q.gates * 4)

theorem linked {r : Request} {b : Backend} {s : Nat} {code : List Cmd}
    {final : Planes} {hits : List Hit} (same : code.map erase = q.gates)
    (valid : ∀ m, Sum.inr m ∈ code → (layout r b s).Admitted m.d.1)
    (path : Path (ShotGate.launch z.a z.op z.issue) r b s 0
      (start r (layout r b s)).read.1 code final hits) :
    Linked z q r b s code final hits := by
  intro pre gs m after rest eq l initial
  have mem : Sum.inr m ∈ code := by rw [eq]; simp
  rw [eq] at path
  obtain ⟨mid,prior,more,hitsEq,hist,tail⟩ := ShotGate.prefix_path pre path
  rw [Nat.zero_add] at tail
  obtain ⟨basis,scale,later,moreEq,pick,resumed⟩ :=
    ShotGate.resume m after (ShotGate.segment gs tail)
  obtain ⟨sel,w,pos,sc⟩ := MixedSeed.actual_choice _ _ _ _ _ _ _ _ pick
  refine ⟨mid,prior,basis,scale,later,w,by rw [hitsEq,moreEq],hist,segment z _ _ _ _,segment z _ _ _ _,sel,
    fun j hj => values _ _ _ _ j (valid m mem) hj,?_,sc,resumed,
    workspace_for q code same m mem l.shots⟩
  rw [← values _ _ _ _ _ (valid m mem) (packed basis m.d.1)]
  exact pos

theorem destinations {launch : Launch Source} {r : Request} {b : Backend} {s i : Nat}
    {code : List Cmd} {initial final : Planes} {hits : List Hit}
    (path : Path launch r b s i initial code final hits) (valid : InRange q code) :
    ∀ w ∈ writes hits, w.1 < q.bits := by
  induction path with
  | done => simp [writes]
  | gate _ _ ih => exact ih (fun m h => valid m (List.mem_cons_of_mem _ h))
  | measure m basis scale _ _ ih =>
    intro w hw
    rw [writes,List.flatMap_cons] at hw
    rcases List.mem_append.mp hw with head | tail
    · obtain ⟨⟨c,t⟩,mem,rfl⟩ := List.mem_map.mp head
      exact (valid m (by simp)).2.2 c (List.of_mem_zip mem).1
    · exact ih (fun x h => valid x (List.mem_cons_of_mem _ h)) w tail

abbrev Result := Except ClockError (Option (Except ErrorView (List (Nat × Nat))))

def First (h : Host) (e : ErrorView) : Prop :=
  match h with
  | .cuda checks => DistributionCuda.FirstFault checks q.seed p.clock p.pid p.nonce e
  | .metal effect codes =>
    let check := checkStatus effect (firstStatus codes)
    ∃ before phase after fault, ActualGpuShotPublication.metalStages = before ++ phase::after ∧
      (∀ x ∈ before, check x = .ok ()) ∧ check phase = .error fault ∧ e = publicError fault

theorem first (h : Host) (r : Request) (code : List Cmd) (e : ErrorView)
    (bad : submitted h r (code.map (lower (ports z p).arity (ports z p).launch h.backend))
      q.seed p.clock p.pid p.nonce = .ok (some (.error e))) : First q p h e := by
  cases h with
  | cuda checks => exact DistributionCuda.rejected _ _ _ _ code _ _ _ _ _ bad
  | metal effect codes =>
    simp only [submitted,Host.backend] at bad
    cases seed : (metal q.seed p.clock p.pid p.nonce).1 with
    | error => rw [seed] at bad; cases bad
    | ok value =>
      rw [seed] at bad
      have fail := (refused (ports z p).arity (ports z p).launch (.metal effect codes)
        {r with seed := value} code e).mp (Except.ok.inj bad)
      let check := checkStatus effect (firstStatus codes)
      change publish [] (visit check ActualGpuShotPublication.metalStages).2 = .error e at fail
      cases stop : (visit check ActualGpuShotPublication.metalStages).2 with
      | ok => rw [stop] at fail; cases fail
      | error fault =>
        rw [stop] at fail
        cases fail
        obtain ⟨before,phase,after,order,passed,failed⟩ := DistributionCuda.failed_at check
          ActualGpuShotPublication.metalStages (fun xs => (visit check xs).2) rfl
          (by intro a rest; rw [visit]; cases check a <;> rfl) fault stop
        exact ⟨before,phase,after,fault,order,passed,failed,rfl⟩

def Report (h : Host) (r : Request) (code : List Cmd) (out : Result) : Prop :=
  let ops := code.map (lower ShotGate.arity (ShotGate.launch z.a z.op z.issue) h.backend)
  let resolve := match h.backend with | .metal => metal | .cuda => cuda_shot_seed
  match (resolve q.seed p.clock p.pid p.nonce).1 with
  | .error e => out = .error e
  | .ok seed =>
    let req := {r with seed := seed}
    out = .ok (publicCounts h req ops) ∧
    (∀ e, out = .ok (some (.error e)) ↔ h.check = .error e) ∧
    (∀ e, out = .ok (some (.error e)) → First q p h e) ∧
    ∀ result, out = .ok (some (.ok result)) →
      ∃ hs : Nat → List Hit,
        (∀ s < r.shots, ∃ final,
          Linked z q req h.backend s code final (hs s) ∧
          (h.backend = .metal → InitialRow req s (start req (layout req .metal s)).read.1) ∧
          (h.backend = .cuda →
            InitialRow {req with shots := 1, stride := 2^req.n} 0
              (start req (layout req .cuda s)).read.1 ∧
            ∃ old, DistributionCuda.through req ops s = .ok old ∧
              DistributionCuda.owner old = DistributionCuda.shotOwner (ops.map DistributionCuda.tag) s ∧
              DistributionCuda.Delivered req s ops (final,store (List.replicate req.words 0) (hs s)) old) ∧
          actualRow req h.backend ops s =
            .ok (final,store (List.replicate req.words 0) (hs s)) ∧
          ∀ j < q.bits, (key r.words (hs s)).testBit j =
            (((writes (hs s)).reverse.find? (fun w => w.1 == j)).map Prod.snd).getD false) ∧
        (result.map Prod.snd).sum = r.shots ∧
        ∀ k, lookup k result =
          (((List.range r.shots).map fun s => key r.words (hs s)).filter (· = k)).length

theorem certify (h : Host) (r : Request) (code : List Cmd)
    (same : code.map erase = q.gates) (n : q.n < 64) (valid : InRange q code)
    (rn : r.n = q.n) (fit : r.shots ≤ 2^32) (stride : 2^r.n ≤ r.stride)
    (bits : ∀ j < q.bits, j/32 < r.words) (ord : q.gates.countP Sum.isRight ≤ 2^32) :
    Report z q p h r code (submitted h r
      (code.map (lower (ports z p).arity (ports z p).launch h.backend))
      q.seed p.clock p.pid p.nonce) := by
  have law := submitted_keys (ports z p).arity (ports z p).launch h r code q.seed
    p.clock p.pid p.nonce fit (by rw [occurrences,same]; exact ord)
  unfold KeyReport at law
  unfold Report
  dsimp only at law ⊢
  split at law
  · rename_i e resolved
    erw [resolved]
    exact law
  rename_i seed resolved
  erw [resolved]
  refine ⟨law.1,law.2.1,first z q p h r code,?_⟩
  intro result ok
  obtain ⟨hs,rows,total,count⟩ := law.2.2 result ok
  refine ⟨hs,?_,total,count⟩
  intro s shot
  obtain ⟨⟨final,path,metalInit,cudaInit,_,_,row⟩,last⟩ := rows s shot
  refine ⟨final,linked z q same ?_ path,?_,?_,row,fun j hj =>
    last j (fun w hw => bits _ (destinations q path valid w hw)) (bits j hj)⟩
  case refine_2 =>
    intro metal
    have init := metalInit metal stride
    rw [metal] at init
    exact init
  case refine_3 =>
    intro cuda
    have init := cudaInit cuda
    rw [cuda] at init row rows
    let req := {r with seed := seed}
    let ops := code.map (lower (ports z p).arity (ports z p).launch .cuda)
    obtain ⟨old,before,prior⟩ := DistributionCuda.retained req ops (by
      intro j hj
      obtain ⟨_,_,_,_,_,_,actual⟩ := (rows j hj).1
      exact ⟨_,actual⟩) s (Nat.le_of_lt shot)
    rw [cuda]
    exact ⟨init,old,before,prior,DistributionCuda.replay _ _ _ _ row old prior⟩
  intro m mem
  obtain ⟨distinct,targets,_⟩ := valid m mem
  rw [← rn] at targets
  cases h.backend
  · exact ⟨by change r.n ≤ 64; omega,shot,stride,targets,distinct⟩
  · exact ⟨by change r.n ≤ 64; omega,by exact Nat.zero_lt_one,le_rfl,targets,distinct⟩

open DistributionMetalShots

theorem metal_call (io : Local Source) :
    match prepare q (ports z p) io with
    | .error e => invoke q (ports z p) io = .error e ∧
        (∀ f, e = .workspace f → treeSurface q (ports z p) io = some (expose f))
    | .ok .empty => invoke q (ports z p) io = .ok (.ok (some (.ok [])))
    | .ok (.unmeasured n) => invoke q (ports z p) io = .ok (.ok (some (.ok [(0,n)])))
    | .ok (.issue a code) =>
      code.map erase = q.gates ∧ bins q = 2^peakWidth q.gates ∧ ∃ out, invoke q (ports z p) io = .ok out ∧
        Report z q p (host q (ports z p) io a code) (row q (ports z p) a) code out := by
  unfold invoke
  cases ok : prepare q (ports z p) io with
  | error =>
    refine ⟨rfl,?_⟩
    intro f eq
    unfold treeSurface invoke
    rw [ok,eq]
    rfl
  | ok route =>
    cases route with
    | empty | unmeasured => rfl
    | issue a code =>
      obtain ⟨same,fit,ord,n,valid,_⟩ := issued q (ports z p) io a code ok
      refine ⟨same,by simpa only [same] using workspace_peak q code same,_,rfl,certify z q p _ _ _ same n valid rfl fit (covers q.n a) ?_ ord⟩
      intro j hj
      change j/32 < (q.bits+63)/64*2
      omega

theorem cuda_call (read : Read) (ord : q.gates.countP Sum.isRight ≤ 2^32) :
    match preflight q (ports z p) with
    | .error e => execute q (ports z p) read = .error e ∧
        boundary q (ports z p) read = .error ((nativeReject e).map expose)
    | .ok .empty => execute q (ports z p) read = .ok (.ok (some (.ok [])))
    | .ok (.unmeasured n) => execute q (ports z p) read = .ok (.ok (some (.ok [(0,n)])))
    | .ok (.measured code) =>
      code.map erase = q.gates ∧ ∃ out, execute q (ports z p) read = .ok out ∧
        Report z q p (.cuda (observations q (ports z p) read code))
          (request q (ports z p)) code out := by
  unfold execute
  cases ok : preflight q (ports z p) with
  | error =>
    refine ⟨rfl,?_⟩
    unfold boundary execute
    rw [ok]
    rfl
  | ok route =>
    cases route with
    | empty | unmeasured => rfl
    | measured code =>
      obtain ⟨same,fit,_,n,valid⟩ := checked q (ports z p) code ok
      exact ⟨same,_,rfl,certify z q p _ _ _ same n valid rfl
        ((ShotOutcomeWidth.cuda_rng_limit _).mp fit) le_rfl
        (fun j hj => (ShotOutcomeWidth.cuda_plan_register _ j hj).1) ord⟩

#print axioms linked
#print axioms metal_call
#print axioms cuda_call
end
end DistributionShots
