import GateRoundoff
import GpuDensityObservable

namespace GpuDensityRoundoff

abbrev Pair := ℚ × ℚ
def within (K : ℚ) (x : Pair) : Prop := |x.1| ≤ K ∧ |x.2| ≤ K
def near (e : ℚ) (x y : Pair) : Prop := |x.1-y.1| ≤ e ∧ |x.2-y.2| ≤ e
def star (x : Pair) : Pair := (x.1, -x.2)
def product (a b : Pair) : Pair :=
  (a.1*b.1 - a.2*b.2, a.1*b.2 + a.2*b.1)

-- These are the distinct multiply and FMA seen in one signed component.
def phase (r : ℚ → Option ℚ) (p q : ℚ) : Option ℚ := do
  let first ← r p
  r (q + first)

def mul (r : ℚ → Option ℚ) (a b : Pair) : Option Pair := do
  let re ← phase r (-(a.2*b.2)) (a.1*b.1)
  let im ← phase r (a.2*b.1) (a.1*b.2)
  pure (re,im)

def triple (r : ℚ → Option ℚ) (left cell right : Pair) : Option Pair := do
  let value ← mul r left cell
  -- The emitted right imaginary lane rounds -(value.re * right.im)
  -- first and fuses the other product. Do not reverse those operations.
  mul r (star right) value

private theorem product_magnitude {a b M N : ℚ} (ha : |a| ≤ M) (hb : |b| ≤ N) :
    |a*b| ≤ M*N := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg _) ((abs_nonneg _).trans ha)

private theorem near_magnitude {x y : Pair} {B e : ℚ}
    (hx : near e x y) (hy : within B y) : within (B+e) x := by
  constructor
  · calc
      |x.1| = |(x.1-y.1) + y.1| := by ring_nf
      _ ≤ |x.1-y.1| + |y.1| := abs_add_le ..
      _ ≤ B+e := by linarith [hx.1,hy.1]
  · calc
      |x.2| = |(x.2-y.2) + y.2| := by ring_nf
      _ ≤ |x.2-y.2| + |y.2| := abs_add_le ..
      _ ≤ B+e := by linarith [hx.2,hy.2]

theorem mul_bound (f : GateRoundoff.Format) {a b : Pair} {A B : ℚ}
    (ha : within A a) (hb : within B b)
    (room : 2*(A*B) + f.quantum ≤ f.radius) :
    ∃ z, mul f.round a b = some z ∧
      near (2*f.quantum) z (product a b) ∧ within (2*(A*B)) (product a b) := by
  have negA : |(-a.2)| ≤ A := by simpa using ha.2
  obtain ⟨p,r,hp,hr,vr⟩ := GateRoundoff.phaseFused_bound f
    (product_magnitude negA hb.2) (product_magnitude ha.1 hb.1) room
  obtain ⟨q,i,hq,hi,vi⟩ := GateRoundoff.phaseFused_bound f
    (product_magnitude ha.2 hb.1) (product_magnitude ha.1 hb.2) room
  have hpn : f.round (-(a.2*b.2)) = some p := by simpa only [neg_mul] using hp
  refine ⟨(r,i), by simp [mul,phase,hpn,hr,hq,hi], ?_, ?_⟩
  · constructor
    · simpa [product, neg_mul, sub_eq_add_neg, add_comm] using vr.error
    · simpa [product, add_comm] using vi.error
  · constructor
    · simpa [product, neg_mul, sub_eq_add_neg, add_comm] using vr.magnitude
    · simpa [product, add_comm] using vi.magnitude

theorem near_trans {a b c : Pair} {d e : ℚ}
    (h₁ : near d a b) (h₂ : near e b c) : near (d+e) a c := by
  constructor
  · calc
      |a.1-c.1| = |(a.1-b.1)+(b.1-c.1)| := by ring_nf
      _ ≤ |a.1-b.1|+|b.1-c.1| := abs_add_le ..
      _ ≤ d+e := add_le_add h₁.1 h₂.1
  · calc
      |a.2-c.2| = |(a.2-b.2)+(b.2-c.2)| := by ring_nf
      _ ≤ |a.2-b.2|+|b.2-c.2| := abs_add_le ..
      _ ≤ d+e := add_le_add h₁.2 h₂.2

theorem right_gain {a b k : Pair} {d A : ℚ} (h : near d a b) (hk : within A k) :
    near (2*(d*A)) (product a k) (product b k) := by
  constructor
  · calc
      |(product a k).1 - (product b k).1| =
          |(a.1-b.1)*k.1 - (a.2-b.2)*k.2| := by simp [product]; ring_nf
      _ ≤ |(a.1-b.1)*k.1| + |(a.2-b.2)*k.2| := abs_sub ..
      _ ≤ 2*(d*A) := by linarith [product_magnitude h.1 hk.1,product_magnitude h.2 hk.2]
  · calc
      |(product a k).2 - (product b k).2| =
          |(a.1-b.1)*k.2 + (a.2-b.2)*k.1| := by simp [product]; ring_nf
      _ ≤ |(a.1-b.1)*k.2| + |(a.2-b.2)*k.1| := abs_add_le ..
      _ ≤ 2*(d*A) := by linarith [product_magnitude h.1 hk.2,product_magnitude h.2 hk.1]

private theorem product_comm (a b : Pair) : product a b = product b a := by
  ext <;> simp [product] <;> ring

-- Right input bounds are consequences of the *computed* left product's
-- finite enclosure. They are not an assumed error on the completed term.
theorem triple_bound (f : GateRoundoff.Format) {l x k : Pair} {A X : ℚ}
    (hl : within A l) (hx : within X x) (hk : within A k)
    (leftRoom : 2*(A*X)+f.quantum ≤ f.radius)
    (rightRoom : 2*((2*(A*X)+2*f.quantum)*A)+f.quantum ≤ f.radius) :
    ∃ z, triple f.round l x k = some z ∧
      near (2*f.quantum + 2*((2*f.quantum)*A)) z (product (product l x) (star k)) := by
  have hs : within A (star k) := ⟨hk.1, by simpa [star] using hk.2⟩
  obtain ⟨p,hp,ep,mp⟩ := mul_bound f hl hx leftRoom
  have fits : 2*(A*(2*(A*X)+2*f.quantum))+f.quantum ≤ f.radius := by nlinarith
  obtain ⟨v,hv,ev,_⟩ := mul_bound f hs (near_magnitude ep mp) fits
  rw [product_comm (star k) p] at ev
  exact ⟨v, by simp [triple,hp,hv], near_trans ev (right_gain ep hs)⟩

-- No RNE assumption about the ideal state: matrix coefficients and
-- channel inputs here mean the exact values of their represented bits.
theorem product_within {a b : Pair} {A B : ℚ}
    (ha : within A a) (hb : within B b) : within (2*(A*B)) (product a b) := by
  constructor
  · apply (abs_sub _ _).trans
    linarith [product_magnitude ha.1 hb.1,product_magnitude ha.2 hb.2]
  · apply (abs_add_le _ _).trans
    linarith [product_magnitude ha.1 hb.2,product_magnitude ha.2 hb.1]

def add (a b : Pair) : Pair := (a.1+b.1,a.2+b.2)
def addRounded (r : ℚ → Option ℚ) (a b : Pair) : Option Pair := do
  let re ← r (a.1+b.1)
  let im ← r (a.2+b.2)
  pure (re,im)

private theorem add_leaf (f : GateRoundoff.Format) {x y a b K L e d : ℚ}
    (ha : |a| ≤ K) (hb : |b| ≤ L) (hx : |x-a| ≤ e) (hy : |y-b| ≤ d)
    (room : K+L+e+d ≤ f.radius) :
    ∃ z, f.round (x+y) = some z ∧ |z-(a+b)| ≤ e+d+f.quantum ∧ |a+b| ≤ K+L := by
  have ideal := (abs_add_le a b).trans (add_le_add ha hb)
  have difference : |x+y-(a+b)| ≤ e+d := by
    rw [show x+y-(a+b) = (x-a)+(y-b) by ring]
    exact (abs_add_le ..).trans (add_le_add hx hy)
  have eligible : |x+y| ≤ f.radius := by
    calc
      |x+y| = |(x+y-(a+b))+(a+b)| := by ring_nf
      _ ≤ |x+y-(a+b)|+|a+b| := abs_add_le ..
      _ ≤ f.radius := by linarith
  obtain ⟨z,hz,rz⟩ := f.round_checked (x+y) eligible
  refine ⟨z,hz,?_,ideal⟩
  rw [show z-(a+b) = (z-(x+y))+(x+y-(a+b)) by ring]
  exact (abs_add_le ..).trans ((add_le_add rz difference).trans_eq (add_comm _ _))

private theorem add_pair (f : GateRoundoff.Format) {a b x y : Pair} {K L e d : ℚ}
    (ha : within K a) (hb : within L b) (hx : near e x a) (hy : near d y b)
    (room : K+L+e+d ≤ f.radius) :
    ∃ z, addRounded f.round x y = some z ∧ near (e+d+f.quantum) z (add a b) ∧
      within (K+L) (add a b) := by
  obtain ⟨re,hre,er,mr⟩ := add_leaf f ha.1 hb.1 hx.1 hy.1 room
  obtain ⟨im,him,ei,mi⟩ := add_leaf f ha.2 hb.2 hx.2 hy.2 room
  exact ⟨(re,im), by simp [addRounded,hre,him], ⟨er,ei⟩, ⟨mr,mi⟩⟩

structure Term where
  left : Pair
  cell : Pair
  right : Pair

def exactTerm (t : Term) : Pair := product (product t.left t.cell) (star t.right)
def exactFold (start : Pair) (ts : List Term) : Pair :=
  ts.foldl (fun acc t => add acc (exactTerm t)) start

-- A single GPU lane carries both accumulators over all branches, rows and
-- columns. There is no CPU-style channel-wide left scratch between products.
def fold (r : ℚ → Option ℚ) (start : Pair) : List Term → Option Pair
  | [] => some start
  | t::ts => do
    let v ← triple r t.left t.cell t.right
    let next ← addRounded r start v
    fold r next ts

def termMagnitude (A X : ℚ) : ℚ := 2*((2*(A*X))*A)
def termResidual (A eta : ℚ) : ℚ := 2*eta+2*((2*eta)*A)

theorem fold_bound (f : GateRoundoff.Format) (ts : List Term) {A X K e : ℚ}
    {a x : Pair} (A₀ : 0 ≤ A) (X₀ : 0 ≤ X)
    (h : ∀ t ∈ ts, within A t.left ∧ within X t.cell ∧ within A t.right)
    (ha : within K a) (hx : near e x a)
    (leftRoom : 2*(A*X)+f.quantum ≤ f.radius)
    (rightRoom : 2*((2*(A*X)+2*f.quantum)*A)+f.quantum ≤ f.radius)
    (fits : K + e + ts.length * (termMagnitude A X + termResidual A f.quantum + f.quantum)
      ≤ f.radius) :
    ∃ y, fold f.round x ts = some y ∧
      near (e + ts.length*(termResidual A f.quantum + f.quantum)) y (exactFold a ts) ∧
      within (K + ts.length*termMagnitude A X) (exactFold a ts) := by
  induction ts generalizing a x K e with
  | nil => exact ⟨x,rfl, by simpa [exactFold] using hx, by simpa [exactFold] using ha⟩
  | cons t rest ih =>
    obtain ⟨hl,hs,hk⟩ := h t (by simp)
    have hstar : within A (star t.right) := ⟨hk.1, by simpa [star] using hk.2⟩
    have mq := product_within (product_within hl hs) hstar
    obtain ⟨q,hq,eq⟩ := triple_bound f hl hs hk leftRoom rightRoom
    let L := termMagnitude A X
    let d := termResidual A f.quantum
    have eta₀ := f.error_nonnegative
    have d₀ : 0 ≤ d := by unfold d termResidual; positivity
    have L₀ : 0 ≤ L := by unfold L termMagnitude; positivity
    have hfit : K+e+(↑rest.length+1)*(L+d+f.quantum) ≤ f.radius := by simpa using fits
    have nonneg : (0 : ℚ) ≤ ↑rest.length * (L+d+f.quantum) := by positivity
    obtain ⟨v,hv,ev,mv⟩ := add_pair f ha (show within L (exactTerm t) from mq) hx
      (show near d q (exactTerm t) from eq) (by nlinarith)
    obtain ⟨y,hy,ey,my⟩ := ih (fun t ht => h t (by simp [ht])) mv ev (by nlinarith)
    refine ⟨y,by simp [fold,hq,hv,hy],?_,?_⟩
    · convert ey using 1
      all_goals simp [exactFold,d]
      ring
    · convert my using 1
      all_goals simp [exactFold,L]
      ring

theorem input_gain {l k a b : Pair} {A delta : ℚ}
    (hl : within A l) (hk : within A k) (h : near delta a b) :
    near (2*((2*(delta*A))*A)) (product (product l a) (star k))
      (product (product l b) (star k)) := by
  have hstar : within A (star k) := ⟨hk.1, by simpa [star] using hk.2⟩
  rw [product_comm l a,product_comm l b]
  exact right_gain (right_gain h hl) hstar

-- Carry the previous channel's state discrepancy through the *same*
-- represented coefficients; this is separate from the contraction's own
-- rounding and never assumes the accepted Kraus sum is exactly complete.
theorem fold_input_gain {I : Type} (ts : List I) (l s stored k : I → Pair)
    {A delta e : ℚ} {a b : Pair} (start : near e a b)
    (h : ∀ i ∈ ts, within A (l i) ∧ within A (k i) ∧ near delta (stored i) (s i)) :
    near (e + ts.length*(2*((2*(delta*A))*A)))
      (exactFold a (ts.map fun i => ⟨l i,stored i,k i⟩))
      (exactFold b (ts.map fun i => ⟨l i,s i,k i⟩)) := by
  induction ts generalizing a b e with
  | nil => simpa [exactFold] using start
  | cons t ts ih =>
    obtain ⟨hl,hk,hx⟩ := h t (by simp)
    have next := input_gain hl hk hx
    have addNear {a b x y : Pair} {e d : ℚ} (ha : near e a b) (hx : near d x y) :
        near (e+d) (add a x) (add b y) := by
      constructor
      · rw [show (add a x).1-(add b y).1 = (a.1-b.1)+(x.1-y.1) by simp [add]; ring]
        exact (abs_add_le ..).trans (add_le_add ha.1 hx.1)
      · rw [show (add a x).2-(add b y).2 = (a.2-b.2)+(x.2-y.2) by simp [add]; ring]
        exact (abs_add_le ..).trans (add_le_add ha.2 hx.2)
    have step := addNear start next
    have tail := ih step (fun i hi => h i (by simp [hi]))
    convert tail using 1
    all_goals simp [exactFold,exactTerm]
    ring

open scoped BigOperators

def pauliPhase (p : Pair) : Prop :=
  p = (1,0) ∨ p = (-1,0) ∨ p = (0,1) ∨ p = (0,-1)

-- The signed Pauli projection consumes only one real lane of each cell.
-- The finiteness/rounding of the actual leaf is checked separately from
-- the ideal trace and the subsequent tree reduction.
theorem pauli_gain {p x y : Pair} {delta : ℚ} (hp : pauliPhase p) (h : near delta x y) :
    |GpuDensityObservable.realProduct p x - GpuDensityObservable.realProduct p y| ≤ delta := by
  rcases hp with rfl | rfl | rfl | rfl
  · simpa [GpuDensityObservable.realProduct] using h.1
  · rw [show GpuDensityObservable.realProduct (-1,0) x -
      GpuDensityObservable.realProduct (-1,0) y = -(x.1-y.1) by
        simp [GpuDensityObservable.realProduct]; ring, abs_neg]
    exact h.1
  · rw [show GpuDensityObservable.realProduct (0,1) x -
      GpuDensityObservable.realProduct (0,1) y = -(x.2-y.2) by
        simp [GpuDensityObservable.realProduct]; ring, abs_neg]
    exact h.2
  · simpa [GpuDensityObservable.realProduct] using h.2

theorem observable_bound (n : Nat) (target : Nat → Nat) (phase : Nat → Pair)
    (ideal stored : Nat → Nat → Pair) (leaf : Nat → ℚ) (residual bound : Nat → Nat → ℚ)
    {delta leafError : ℚ} (targets : ∀ i < 2^n, target i < 2^n)
    (phases : ∀ i < 2^n, pauliPhase (phase i))
    (cells : ∀ i < 2^n, near delta (stored i (target i)) (ideal i (target i)))
    (leaves : ∀ i < 2^n,
      |leaf i-GpuDensityObservable.realProduct (phase i) (stored i (target i))| ≤ leafError)
    (adds : ∀ level i, i < 2^level → |residual level i| ≤ bound level i) :
    |GpuDensityObservable.withResidual residual n leaf -
      GpuDensityObservable.rawTrace (2^n) ideal target phase| ≤
      (2^n : ℚ)*(delta+leafError) + GpuDensityObservable.budget bound n := by
  let exactLeaf := fun i => GpuDensityObservable.realProduct (phase i) (ideal i (target i))
  rw [← GpuDensityObservable.linked_trace n ideal target phase exactLeaf targets (by simp [exactLeaf])]
  have diffs : ∀ i < 2^n, |leaf i-exactLeaf i| ≤ delta+leafError := by
    intro i hi
    have split : leaf i-exactLeaf i =
      (leaf i-GpuDensityObservable.realProduct (phase i) (stored i (target i))) +
      (GpuDensityObservable.realProduct (phase i) (stored i (target i))-exactLeaf i) := by ring
    rw [split]
    exact (abs_add_le ..).trans
      ((add_le_add (leaves i hi) (pauli_gain (phases i hi) (cells i hi))).trans_eq (add_comm _ _))
  have sum : |GpuDensityObservable.exactReduce n leaf - GpuDensityObservable.exactReduce n exactLeaf|
      ≤ (2^n : ℚ)*(delta+leafError) := by
    simp only [GpuDensityObservable.pairwise_covers_each_leaf, ← Finset.sum_sub_distrib]
    calc
      |∑ i ∈ Finset.range (2^n), (leaf i-exactLeaf i)| ≤
          ∑ i ∈ Finset.range (2^n), |leaf i-exactLeaf i| := Finset.abs_sum_le_sum_abs ..
      _ ≤ ∑ _ ∈ Finset.range (2^n), (delta+leafError) :=
          Finset.sum_le_sum fun i hi => diffs i (Finset.mem_range.mp hi)
      _ = (2^n : ℚ)*(delta+leafError) := by simp [nsmul_eq_mul]
  have reduce := GpuDensityObservable.residual_bound residual bound adds n leaf
  rw [show GpuDensityObservable.withResidual residual n leaf - GpuDensityObservable.exactReduce n exactLeaf =
    (GpuDensityObservable.withResidual residual n leaf - GpuDensityObservable.exactReduce n leaf) +
    (GpuDensityObservable.exactReduce n leaf - GpuDensityObservable.exactReduce n exactLeaf) by ring]
  exact (abs_add_le ..).trans ((add_le_add reduce sum).trans_eq (add_comm _ _))

#print axioms triple_bound
#print axioms fold_bound
#print axioms fold_input_gain
#print axioms observable_bound

end GpuDensityRoundoff
