import CpuImage
import CpuOwner
import CpuJoin

namespace DistributionImage
open CpuPayload DistributionCpuOwner PreparedHandoff PreparedHandoffSource
variable {E C N : Type} {G : Nat → Type} {n : Nat}

def decoded (q : Request) : Fin (2^q.width) → Rat × Rat :=
  decode q.width (AcceptedBranches.decodeRow q.precision) q.planes

def retained (p : CpuReturnReentry.Precision) (x : State n) : RetainedCpuPauli.Planes :=
  ⟨match p with | .f32 => .f32 | .f64 => .f64, (banks x).1, (banks x).2⟩

-- The owner supplies the commands, not an already evaluated state.
def bindOwner (k : Runtime E C N) (commands : {q : Request} → Plan q → List (G q.width))
    (step : (q : Request) → State q.width → G q.width → Except C (State q.width)) : Runtime E C N :=
  {k with execute := fun {q} plan =>
    (execute (step q) (commands plan) (decoded q)).map (retained q.precision)}

theorem lengths (p : CpuReturnReentry.Precision) (x : State n) :
    (retained p x).re.length = 2^n ∧ (retained p x).im.length = 2^n := by
  simp [retained,banks]

-- Specialize the entire rejection chain, including accounting before
-- execution and wrap after registration. Retain the original Hit theorem.
set_option linter.defProp false in
def registered {A B : Type} (k : Runtime E C N)
    (commands : {q : Request} → Plan q → List (G q.width))
    (step : (q : Request) → State q.width → G q.width → Except C (State q.width))
    (key circuit bits : Nat) (p : CpuReturnReentry.Precision) (rn : Rat → Rat)
    (ports : AcceptedBranches.Ports E) (adapter : PublicReentry.Adapter A B E)
    (check : CpuContinuation.Check E) (gates : List A) (initial : CpuContinuation.Rows) :=
  fresh_call (bindOwner k commands step) key circuit bits p rn ports adapter n check gates initial

open DistributionCpu DistributionSampler CpuTerminalCall CompactProducer
variable {S A : Type}
abbrev StandardInput := {q : Request // q.precision = .f32}

-- Bind width and execution to the converted f32 request. Seed, encoder,
-- allocation and decoder outcomes stay those of the same call.
def terminal (cpu : Device StandardInput E) (commands : (b : StandardInput) → List (G b.val.width))
    (step : (b : StandardInput) → State (b.val.width) → G b.val.width → Except E (State (b.val.width))) :
    Device StandardInput E :=
  {cpu with width := fun b => b.val.width, execute := fun b =>
    (execute (step b) (commands b) (decoded b.val)).map grid}

theorem sampled (crc : Checksum) (cpu : Device StandardInput E) (commands : (b : StandardInput) → List (G b.val.width))
    (step : (b : StandardInput) → State (b.val.width) → G b.val.width → Except E (State (b.val.width)))
    (p : Ports S A StandardInput E) (s : S × Nat) (a : A) (shots : Nat)
    (pos : 0 < shots) (fits : shots < 2^32) (b : StandardInput) (converted : p.convert a = .ok b) :
    let out := standard crc (terminal cpu commands step) p s a shots
    let seed := (p.seed s.1).1
    out.1 = ((p.seed s.1).2,s.2+1) ∧
    match execute (step b) (commands b) (decoded b.val) with
    | .error e => out.2 = .error (.upstream e)
    | .ok x => ExactGrid x →
      let read := grid x
      let ks := keys read seed shots
      let rs := rows (b.val.width) ks
      (∀ i side, read i side * (x (i,side)).den = (x (i,side)).num.natAbs * 2^26) ∧
      (∀ e, (List.range shots).mapM (pick true (sourcePairs read) seed) = .error e →
        out.2 = .error (.upstream (cpu.selectError e)) ∧
        ∃ front i tail vs, List.range shots = front ++ i :: tail ∧
          front.mapM (pick true (sourcePairs read) seed) = .ok vs ∧
          pick true (sourcePairs read) seed i = .error e) ∧
      ((masses read).sum = 2^53 → 0 < b.val.width → b.val.width ≤ 63 →
      rs.length ≤ 2^24 → cpu.encode b ⟨1,b.val.width,shots⟩ rs.length = .ok () →
      cpu.sparse = true → cpu.dense = true →
      ∃ pub, out.2 = .ok pub ∧ pub.1.sum = shots ∧ ∀ k, pub.2 k =
        if ks.count k = 0 then none else some (ks.count k)) := by
  intro out seed
  have h := DistributionCpu.call crc (terminal cpu commands step) p s a shots pos fits
  rw [converted] at h
  refine ⟨h.1,?_⟩
  have reply := h.2
  simp only [terminal] at reply
  cases done : execute (step b) (commands b) (decoded b.val) with
  | error e => rw [done] at reply; exact reply
  | ok x =>
    rw [done] at reply
    intro exactGrid read ks rs
    refine ⟨grid_value x exactGrid,?_,?_⟩
    · intro e failed
      have first := reply.1
      change (List.range shots).mapM (pick true (sourcePairs (grid x)) (p.seed s.1).1) = _ at failed
      simp only [Except.map] at first
      rw [failed] at first
      exact first
    intro mass width bound
    exact (reply.2 mass width bound).2

#print axioms registered
#print axioms sampled
end DistributionImage
