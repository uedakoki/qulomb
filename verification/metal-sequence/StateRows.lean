import StateAdmission

namespace StateAdmission
open MetalEntry MetalNumeric MetalAction GateRoundoff GpuShotTrajectory
open ShotGate (Word Ops Laws FiniteRow state store next requests gateView exactGate)

-- The fused launcher takes the planner's target and matrix directly.
def model (a : Arithmetic) : Op → MetalInterval.View Atom
  | .inl g => gateView a .cuda g
  | .inr tm => .single (.pair tm)

def row (n : Nat) : GpuAdjacentConditional.Layout := ⟨64,n,1,2^n,0⟩

abbrev Memory := Buffer → Nat → Word

def load (mem : Memory) (b : Banks) : MixedSeed.Planes := (mem b.1.1,mem b.1.2)

-- Read the two launch arguments independently of the post-launch swaps.
def destination (b : Banks) : Op → Buffer × Buffer
  | .inr _ => b.1
  | .inl g =>
    let r := nativeRoute .cuda ((ShotGate.arity g).elim .inPlace .unitary)
    let scratch := b.2.getD b.1
    (if r.reWrite then scratch.1 else b.1.1, if r.imWrite then scratch.2 else b.1.2)

def paired (b : Banks) := b.1.1 ≠ b.1.2 ∧ ∀ s ∈ b.2, s.1 ≠ s.2

theorem selected (a : Arithmetic) (d : Launch) (n i : Nat) (b out : Banks) (x : Op)
    (valid : paired b) (ok : issue a d n i b x = .ok out) :
    destination b x = out.1 ∧ paired out := by
  cases x with
  | inr tm =>
    cases h : d.fused i b (2^n) tm.1 tm.2 <;> simp [issue,h,Except.map] at ok
    subst out
    exact ⟨rfl,valid⟩
  | inl g =>
    cases h : ShotGate.typedGate a (d.device i b) .cuda g ⟨64,n,1,2^n,0⟩ <;>
      simp only [issue,h,Except.bind] at ok
    · contradiction
    have route : destination b (.inl g) =
        if (ShotGate.arity g).any (· ≥ 2) then b.2.getD b.1 else b.1 := by
      cases g with
      | unitary qs nd live m =>
        simp only [destination,ShotGate.arity,Option.elim,Option.any,
          (native_explicit_unitary_routes qs.length).2]
        have nz : 0 < qs.length := List.length_pos_iff.mpr live
        by_cases one : qs.length = 1
        · simp [one]
        · simp [one,show 2 ≤ qs.length by omega]
      | _ => rfl
    rw [route]
    split at ok
    · rename_i dense
      cases hs : b.2 with
      | none => simp [hs] at ok
      | some s =>
        simp [hs] at ok
        subst out
        simp [dense,paired,valid.2 s hs,valid.1]
    · rename_i small
      cases ok
      exact ⟨by simp [small],valid⟩

def write (a : Arithmetic) (op : Ops) (n : Nat) (b : Banks) (x : Op) (mem : Memory) : Memory :=
  let dst := destination b x
  let y := (requests (model a x)).foldl (store op (row n)) (load mem b)
  fun h => if h = dst.1 then y.1 else if h = dst.2 then y.2 else mem h

def stored (a : Arithmetic) (op : Ops) (d : Launch) (n : Nat) :
    List Op → Nat → Banks → Memory → Except Fault Memory
  | [], _, _, mem => .ok mem
  | x :: xs, i, b, mem => (issue a d n i b x).bind fun u =>
    stored a op d n xs (i+1) u (write a op n b x mem)

def rows (a : Arithmetic) (xs : List Op) := xs.flatMap fun x => requests (model a x)

theorem retained (a : Arithmetic) (op : Ops) (d : Launch) (n : Nat) (xs : List Op)
    (i : Nat) (b out : Banks) (mem : Memory) (valid : paired b)
    (ok : execute a d n xs i b = .ok out) :
    ∃ last, stored a op d n xs i b mem = .ok last ∧
      load last out = (rows a xs).foldl (store op (row n)) (load mem b) := by
  induction xs generalizing i b mem with
  | nil => cases ok; exact ⟨mem,rfl,rfl⟩
  | cons x xs ih =>
    cases h : issue a d n i b x with
    | error => simp [execute,h,Except.bind] at ok
    | ok u =>
      obtain ⟨dst,p⟩ := selected a d n i b u x valid h
      simp only [execute,h,Except.bind] at ok
      obtain ⟨last,done,eq⟩ := ih (i+1) u (write a op n b x mem) p ok
      refine ⟨last,by simpa only [stored,h,Except.bind] using done,?_⟩
      rw [eq]
      simp [rows,List.foldl_append,load,write,dst,Ne.symm p.1]

private theorem acquired (test : Site → Nat → Bool) (len : Nat) (x : Option Planes)
    (b : Buffer × Buffer) (h : (acquire test len x : Except (Error E) _) = .ok b) :
    b = pair x.isNone := by
  cases x <;> simp only [acquire,sites,ShotAcquire.acquire,alloc] at h <;>
    split_ifs at h <;> simp_all

theorem initial_pair (q : Input E C P) (c : Circuit) (ctx : C) (b : Banks)
    (h : start q c = .ok (ctx,b)) : b.1 = pair false ∧ paired b := by
  simp only [start,bind,Except.bind,pure,Except.pure,Except.map] at h
  split_ifs at h <;> repeat' first | contradiction | split at h
  all_goals
    cases h
  · rename_i real scratch
    split at scratch
    · contradiction
    rename_i hs
    cases scratch
    rw [acquired _ _ _ _ real,acquired _ _ _ _ hs]
    simp [paired,pair]
  · rename_i real
    rw [acquired _ _ _ _ real]
    simp [paired,pair]

-- The transfer supplies the original finite f32 words. Scratch contents are
-- arbitrary. The reference is the ordered sequence of submitted matrices.
theorem returned (q : Input E C P) (a : Arithmetic) (c : Circuit) (ctx : C) (b out : Banks)
    (op : Ops) (f : Format) (laws : Laws op f) (rate : Rate f) (mem : Memory)
    (started : start q c = .ok (ctx,b))
    (sent : execute a (q.launch ctx) c.n (ops q c.gates c.fused) 0 b = .ok out)
    (src : FiniteRow (row c.n) (load mem b))
    (uploaded : ∀ j, j < 2^c.n → state (row c.n) (load mem b) j = input c j)
    (domain : ShotGate.rowCheck op f (row c.n) (MetalNumeric.lift ∘ input c)
      (rows a (ops q c.gates c.fused)) = true) :
    let xs := ops q c.gates c.fused
    let expr := (rows a xs).foldl next (MetalNumeric.lift ∘ input c)
    cuda q a c = ((q.fence ctx out.1).bind fun _ => q.read ctx (2^c.n) out.1).mapError q.expose ∧
    ∃ last, stored a op (q.launch ctx) c.n xs 0 b mem = .ok last ∧
      FiniteRow (row c.n) (load last out) ∧
      Close (2^c.n) (state (row c.n) (load last out)) expr ∧
      exactPlane expr = xs.foldl (fun v x => exactGate (model a x) v) (input c) := by
  intro xs expr
  constructor
  · rw [handoff,started]
    simp only [sent]
  obtain ⟨last,done,eq⟩ := retained a op _ _ _ _ _ _ mem (initial_pair q c ctx b started).2 sent
  refine ⟨last,done,?_⟩
  rw [eq]
  have near : Close (2^c.n) (state (row c.n) (load mem b)) (MetalNumeric.lift ∘ input c) := by
    intro j hj im
    rw [uploaded j hj]
    cases im <;> simp [component,selectPlane,lift,lit,Scalar.ref,cost]
  obtain ⟨fin,bound⟩ := ShotGate.advance laws rate _ _ _ src near
    ((ShotGate.checked_rows ..).mp domain)
  refine ⟨fin,bound,?_⟩
  have spec (v : MetalNumeric.Vector) (ys : List Op) :
      exactPlane ((rows a ys).foldl next v) =
        ys.foldl (fun s x => exactGate (model a x) s) (exactPlane v) := by
    induction ys generalizing v with
    | nil => rfl
    | cons x ys ih =>
      simp only [rows,List.flatMap_cons,List.foldl_append,List.foldl_cons] at *
      rw [ih,ShotGate.exact_gate]
  exact spec _ xs

#print axioms selected
#print axioms retained
#print axioms initial_pair
#print axioms returned
end StateAdmission
