import GpuCall

namespace DistributionMeasurement
open GpuCall MixedSeed SeedOrigin MeasurementHistory ShotHistogram

open GpuMeasurementReplay
open GpuShotTrajectory (Backend)

-- Per-shot restriction of initialize_shots_kernel. Other rows are not zero.
def initialized (r : Request) (address : Nat) : BitVec 32 :=
  if address < r.shots * r.stride ∧ address % r.stride = 0 then 0x3f800000 else 0

def InitialRow (r : Request) (s : Nat) (p : Planes) : Prop :=
  ∀ j < 2^r.n, p.1 (s*r.stride+j) = initialized r (s*r.stride+j) ∧
    p.2 (s*r.stride+j) = 0

theorem initial_row (r : Request) (s : Nat) (inside : s < r.shots)
    (stride : 2^r.n ≤ r.stride) :
    InitialRow r s (start r (layout r .metal s)).read.1 := by
  intro j hj
  have small := Nat.lt_of_lt_of_le hj stride
  have active : s*r.stride+j < r.shots*r.stride := by
    have bound := Nat.mul_le_mul_right r.stride (show s+1 ≤ r.shots from inside)
    rw [Nat.succ_mul] at bound
    omega
  change (if s*r.stride+j = s*r.stride then (0x3f800000 : BitVec 32) else 0) = _ ∧ 0 = (0 : BitVec 32)
  simp [initialized,active,Nat.mod_eq_of_lt small]

-- Specify collapse by membership in the selected fiber, independently of foldPack.
def project (base len : Nat) (ts : List Nat) (basis : Nat)
    (scale : BitVec 32 → BitVec 32) (plane : Plane) : Plane := fun a =>
  if base ≤ a ∧ a < base+len then
    if Measurement.pack (a-base) ts = Measurement.pack basis ts then scale (plane a) else 0
  else plane a

private theorem projection (base len : Nat) (ts : List Nat) (basis : Nat)
    (scale : BitVec 32 → BitVec 32) (p : Plane) :
    collapsePlane scale p ts (Measurement.pack basis ts) base len =
      project base len ts basis scale p := by
  funext a
  by_cases active : base ≤ a ∧ a < base+len
  · have eq := collapsed_slot_is_reindexed scale p ts ts basis base len (a-base)
      (List.Perm.refl _) (by omega)
    rw [Nat.add_sub_of_le active.1] at eq
    simpa only [project,ite_eq_left active] using eq
  · simp [collapsePlane,project,active]

-- A live history has no independent post-state, random draw or scale parameter.
inductive Live (launch : Launch G) (r : Request) (b : Backend) (s : Nat) :
    Nat → Planes → List (Instruction G) → Planes → List Hit → Prop where
  | done : Live launch r b s i p [] p []
  | gate (sent : launch b g (layout r b s) p = .ok q)
      (tail : Live launch r b s i q rest out hits) :
      Live launch r b s i p (.inl g :: rest) out hits
  | measure (m : MeasurementOp) (basis w : Nat)
      (selected : let bins := observed (logical r s i) (layout r b s) p m.d.1
                  selectBin false (logical r s i) m bins = some (Measurement.pack basis m.d.1) ∧
                  bins (Measurement.pack basis m.d.1) = some (w+1))
      (tail : let pos := position (layout r b s)
              let scale := r.fp.scale (decide (32 < m.d.1.length)) (w+1)
              let next := project pos.base pos.stateLen m.d.1 basis scale
              Live launch r b s (i+1) (next p.1,next p.2) rest out hits) :
      Live launch r b s i p (.inr m :: rest) out ((basis,m.d)::hits)

theorem live_path {launch : Launch G} {r b s i p code out hits}
    (path : Path launch r b s i p code out hits) : Live launch r b s i p code out hits := by
  induction path with
  | done => exact .done
  | gate sent _ ih => exact .gate sent ih
  | measure m basis factor pick _ ih =>
    obtain ⟨sel,w,mass,rfl⟩ := actual_choice _ _ _ _ _ _ _ _ pick
    refine .measure m basis w ⟨sel,mass⟩ ?_
    simpa only [projection] using ih

-- Replaying exactly the instructions before a measurement determines both
-- planes, the preceding register writes and the occurrence used by choose.
def Cuts (arity : G → Option Nat) (launch : Launch G) (r : Request) (b : Backend)
    (s i : Nat) (p : Planes) (code : List (Instruction G)) (hits : List Hit) : Prop :=
  ∀ pre m rest, code = pre ++ .inr m :: rest →
    ∃ planes prior basis factor later,
      history (position (layout r b s)) p
        (schedule r b s i (pre.map (lower arity launch b))) = .ok (planes,prior) ∧
      prior.length = pre.countP Sum.isRight ∧
      hits = prior ++ (basis,m.d) :: later ∧
      choose true r (layout r b s) (cut r b s (i + prior.length))
        m planes m.d.1 = .ok (basis,factor)

theorem cuts_of_path (arity : G → Option Nat) {launch : Launch G} {r b s i p code out hits}
    (path : Path launch r b s i p code out hits) : Cuts arity launch r b s i p code hits := by
  intro pre m rest eq
  subst code
  induction pre generalizing i p hits with
  | nil =>
    cases path with
    | measure _ basis factor pick tail =>
      exact ⟨_,[],basis,factor,_,rfl,rfl,rfl,by simpa using pick⟩
  | cons cmd pre ih =>
    cases path with
    | gate sent tail =>
      obtain ⟨v,prior,k,f,later,run,count,order,pick⟩ := ih tail
      refine ⟨v,prior,k,f,later,?_,?_,order,pick⟩
      · simpa only [List.map_cons,lower,schedule,history,bind,same_planes,sent,Except.bind]
          using run
      · simp [count]
    | measure d key scale selected tail =>
      obtain ⟨v,prior,k,f,later,run,count,order,pick⟩ := ih tail
      refine ⟨v,(key,d.d)::prior,k,f,later,?_,?_,by simp only [order,List.cons_append],?_⟩
      · simp only [List.map_cons,lower,schedule,history,bind,counter_source,selected,
          Except.bind,run,pure,Except.pure]
      · simp [List.countP_cons,count]
      · simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using pick

-- This path publishes Python integer keys directly, without a compact frame.
-- Neither the selected seed nor a successful list of rows is an argument.
def KeyReport (arity : G → Option Nat) (launch : Launch G) (h : Host)
    (r : Request) (code : List (Instruction G)) (input : Option U64)
    (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64) : Prop :=
    let ops := code.map (lower arity launch h.backend)
    let resolve := match h.backend with | .metal => metal | .cuda => cuda_shot_seed
    let out := submitted h r ops input clock pid nonce
    match (resolve input clock pid nonce).1 with
    | .error e => out = .error e
    | .ok seed =>
      let req := {r with seed := seed}
      out = .ok (publicCounts h req ops) ∧
      (∀ e, out = .ok (some (.error e)) ↔ h.check = .error e) ∧
      ∀ result, out = .ok (some (.ok result)) →
        ∃ hs : Nat → List Hit,
          (∀ s < r.shots, (∃ final,
            let initial := (start req (layout req h.backend s)).read.1
            Path launch req h.backend s 0 initial code final (hs s) ∧
            (h.backend = .metal → 2^req.n ≤ req.stride → InitialRow req s initial) ∧
            (h.backend = .cuda →
              InitialRow {req with shots := 1, stride := 2^req.n} 0 initial) ∧
            Live launch req h.backend s 0 initial code final (hs s) ∧
            Cuts arity launch req h.backend s 0 initial code (hs s) ∧
            actualRow req h.backend ops s =
              .ok (final,store (List.replicate req.words 0) (hs s))) ∧
            ∀ q, (∀ w ∈ writes (hs s), w.1 / 32 < r.words) → q / 32 < r.words →
              (key r.words (hs s)).testBit q =
                (((writes (hs s)).reverse.find? (fun w => w.1 == q)).map Prod.snd).getD false) ∧
          (result.map Prod.snd).sum = r.shots ∧
          ∀ k, lookup k result =
            (((List.range r.shots).map fun s => key r.words (hs s)).filter (· = k)).length

theorem submitted_keys (arity : G → Option Nat) (launch : Launch G) (h : Host)
    (r : Request) (code : List (Instruction G)) (input : Option U64)
    (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : U64)
    (shots : r.shots ≤ 2^32)
    (indices : (code.map (lower arity launch h.backend)).countP measured ≤ 2^32) :
    KeyReport arity launch h r code input clock pid nonce := by
  unfold KeyReport
  intro ops resolve out
  have run : out = ((resolve input clock pid nonce).1.map fun s =>
      publicCounts h {r with seed := s} ops) := rfl
  rw [run]
  cases (resolve input clock pid nonce).1 with
  | error => rfl
  | ok seed =>
    let req := {r with seed := seed}
    refine ⟨rfl, fun e => ?_, ?_⟩
    · simpa only [Except.map, Except.ok.injEq] using refused arity launch h req code e
    intro result ok
    obtain ⟨_,_,hs,paths,_,mass,counts⟩ := published arity launch h req code shots indices result
      (Except.ok.inj ok)
    refine ⟨hs, ?_, mass, counts⟩
    intro s hs'
    obtain ⟨final,path,row⟩ := paths s hs'
    refine ⟨⟨final,path,?_,?_,live_path path,cuts_of_path arity path,row⟩,last_bit _ _⟩
    · intro metal stride
      rw [metal]
      exact initial_row req s hs' stride
    · intro cuda
      rw [cuda]
      exact initial_row {req with shots := 1, stride := 2^req.n} 0 (Nat.zero_lt_succ 0) (Nat.le_refl _)

#print axioms submitted_keys
end DistributionMeasurement
