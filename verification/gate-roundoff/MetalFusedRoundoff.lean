import FusedWide
import GateRoundoff

namespace MetalFusedRoundoff
open FusedMetal FusedMetal.Wide GateRoundoff

def close (actual exact : C) (error : ℚ) : Prop :=
  |actual.1 - exact.1| ≤ error ∧ |actual.2 - exact.2| ≤ error

def mag (value : C) (bound : ℚ) : Prop :=
  |value.1| ≤ bound ∧ |value.2| ≤ bound

-- This order is matched (both real and imaginary) by the existing decoder's
-- split_product. Negation is exact on the decoded finite rationals.
def fmaPair (round : ℚ → Option ℚ) (a b : C) : Option C := do
  let rr ← round (a.2 * b.2)
  let ri ← round (a.2 * b.1)
  let real ← round (a.1 * b.1 - rr)
  let imag ← round (a.1 * b.2 + ri)
  pure (real, imag)

private theorem neg_value {f : Format} {x y K : ℚ} {n : Nat} (h : Value f x y K n) :
    Value f (-x) (-y) K n := by
  refine ⟨by simpa using h.magnitude, ?_⟩
  rw [show -y - -x = -(y-x) by ring, abs_neg]
  exact h.error

private theorem product_le {a b A B : ℚ} (ha : |a| ≤ A) (hb : |b| ≤ B) :
    |a*b| ≤ A*B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg _) ((abs_nonneg _).trans ha)

private theorem diff_product {a z b A B : ℚ} (d : |a-z| ≤ A) (hb : |b| ≤ B) :
    |a*b-z*b| ≤ A*B := by
  rw [show a*b-z*b = (a-z)*b by ring]
  exact product_le d hb

private theorem add_error {x y X Y e f : ℚ}
    (hx : |x-X| ≤ e) (hy : |y-Y| ≤ f) :
    |x+y-(X+Y)| ≤ e+f := by
  rw [show x+y-(X+Y) = (x-X)+(y-Y) by ring]
  exact (abs_add_le _ _).trans (add_le_add hx hy)

private theorem sub_error {x y X Y e f : ℚ}
    (hx : |x-X| ≤ e) (hy : |y-Y| ≤ f) :
    |x-y-(X-Y)| ≤ e+f := by
  rw [show x-y-(X-Y) = (x-X)-(y-Y) by ring, sub_eq_add_neg]
  exact (abs_add_le _ _).trans (add_le_add hx (by rw [abs_neg]; exact hy))

private theorem error_chain {x y z e f : ℚ}
    (h : |x-y| ≤ e) (q : |y-z| ≤ f) : |x-z| ≤ e+f := by
  rw [show x-z = (x-y)+(y-z) by ring]
  exact (abs_add_le _ _).trans (add_le_add h q)

private theorem actual_mag {a x : C} {M E : ℚ} (ha : close a x E) (hx : mag x M) :
    mag a (M+E) := by
  obtain ⟨ha₁,ha₂⟩ := ha
  obtain ⟨hx₁,hx₂⟩ := hx
  refine ⟨?_,?_⟩
  · rw [show a.1 = x.1 + (a.1-x.1) by ring]
    exact (abs_add_le _ _).trans (add_le_add hx₁ ha₁)
  · rw [show a.2 = x.2 + (a.2-x.2) by ring]
    exact (abs_add_le _ _).trans (add_le_add hx₂ ha₂)

/-- The previous rounded prefix is not treated as exact. For each complex
product, both components gain up to 2 B times that error plus two new
roundings. The input headroom uses the independent exact-prefix budget. -/
theorem step (f : Format) (actual exact right : C) (M E B : ℚ)
    (prior : close actual exact E) (exactSize : mag exact M) (rightSize : mag right B)
    (headroom : 2 * ((M+E)*B) + f.quantum ≤ f.radius) :
    ∃ next, fmaPair f.round actual right = some next ∧
      mag (mul exact right) (2*B*M) ∧
      close next (mul exact right) (2*B*E + 2*f.quantum) := by
  let K := (M+E)*B
  obtain ⟨a₁,a₂⟩ := actual_mag prior exactSize
  obtain ⟨p₁,p₂⟩ := prior
  obtain ⟨b₁,b₂⟩ := rightSize
  obtain ⟨x₁,x₂⟩ := exactSize
  have ab := product_le a₁ b₁
  have ai := product_le a₁ b₂
  have ib := product_le a₂ b₁
  have ii := product_le a₂ b₂
  change 2*K + f.quantum ≤ f.radius at headroom
  have positiveK : 0 ≤ K := (abs_nonneg _).trans ab
  have qpos := f.error_nonnegative
  obtain ⟨rr, rrObs, rrVal⟩ := roundedProduct f ii (by linarith : K ≤ f.radius)
  obtain ⟨ri, riObs, riVal⟩ := roundedProduct f ib (by linarith : K ≤ f.radius)
  obtain ⟨yr, yrObs, yrVal⟩ := roundedFma ab (neg_value rrVal) (by norm_num; linarith)
  obtain ⟨yi, yiObs, yiVal⟩ := roundedFma ai riVal (by norm_num; linarith)
  refine ⟨(yr,yi), ?_, ⟨?_,?_⟩, ⟨?_,?_⟩⟩
  · simp [fmaPair, rrObs, riObs, sub_eq_add_neg, yrObs, yiObs]
  · unfold mul
    dsimp
    rw [sub_eq_add_neg]
    have lim := (abs_add_le (exact.1 * right.1) (-(exact.2 * right.2))).trans
      (add_le_add (product_le x₁ b₁) (by simpa using product_le x₂ b₂))
    exact lim.trans (by ring_nf; exact le_refl _)
  · unfold mul
    dsimp
    have lim := (abs_add_le (exact.1 * right.2) (exact.2 * right.1)).trans
      (add_le_add (product_le x₁ b₂) (product_le x₂ b₁))
    exact lim.trans (by ring_nf; exact le_refl _)
  · have vr : |yr - (actual.1 * right.1 - actual.2 * right.2)| ≤ 2*f.quantum := by
      simpa [sub_eq_add_neg] using yrVal.error
    have d := sub_error (diff_product p₁ b₁) (diff_product p₂ b₂)
    have h := error_chain vr d
    exact h.trans (by ring_nf; exact le_refl _)
  · have vi : |yi - (actual.1 * right.2 + actual.2 * right.1)| ≤ 2*f.quantum := by
      simpa using yiVal.error
    have d := add_error (diff_product p₁ b₂) (diff_product p₂ b₁)
    have h := error_chain vi d
    exact h.trans (by ring_nf; exact le_refl _)

-- A uniform represented input bound, shared by the loaded amplitude and
-- the packed matrix components. The count is weighted by subsequent gains.
def magnitude (B : Nat) : Nat → ℚ
  | 0 => B
  | n+1 => (2*B : ℚ) * magnitude B n

def steps (B : Nat) : Nat → Nat
  | 0 => 1
  | n+1 => 2*B * steps B n + 2

def headroom (f : Format) (B n : Nat) : Prop :=
  (B : ℚ) ≤ f.radius ∧ ∀ k < n,
    2 * ((magnitude B k + (steps B k : ℚ) * f.quantum) * B) + f.quantum ≤ f.radius

def coefficientHead (r : ℚ → Option ℚ) (a : C) : Option C := do
  let real ← r a.1
  let imag ← r a.2
  pure (real,imag)

def orderedProduct (r : ℚ → Option ℚ) : C → List C → Option C
  | acc, [] => some acc
  | acc, m :: ms => (fmaPair r acc m).bind fun next => orderedProduct r next ms

private theorem fold_bound (f : Format) (B : Nat) (cs : List C) (actual exact : C) (k : Nat)
    (hm : mag exact (magnitude B k))
    (he : close actual exact ((steps B k : ℚ)*f.quantum))
    (each : ∀ m ∈ cs, mag m B) (fits : headroom f B (k + cs.length)) :
    ∃ y, orderedProduct f.round actual cs = some y ∧
      mag (cs.foldl mul exact) (magnitude B (k + cs.length)) ∧
      close y (cs.foldl mul exact) ((steps B (k+cs.length) : ℚ)*f.quantum) := by
  induction cs generalizing k actual exact with
  | nil => exact ⟨actual, rfl, by simpa using hm, by simpa using he⟩
  | cons m ms ih =>
    obtain ⟨a, ha, hMag, hErr⟩ := step f actual exact m _ _ B he hm
      (each m (by simp)) (fits.2 k (by simp))
    have hErr' : close a (mul exact m) ((steps B (k+1) : ℚ)*f.quantum) := by
      simp only [steps, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat]
      convert hErr using 1; ring
    have hFits : headroom f B (k+1+ms.length) := by
      simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using fits
    obtain ⟨y, hy, hMy, hEy⟩ := ih a (mul exact m) (k+1) hMag hErr'
      (fun m h => each m (by simp [h])) hFits
    refine ⟨y, by simp [orderedProduct, ha, hy], ?_, ?_⟩
    · simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hMy
    · simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hEy

def loaded (gs : List Stage) (j c : Nat) : List C :=
  match gs with
  | [] => []
  | (q,m) :: rest =>
    m (j.testBit q) (j.testBit q ^^ c.testBit 0) :: loaded rest j (c >>> 1)

theorem loaded_length (gs : List Stage) (j c : Nat) : (loaded gs j c).length = gs.length := by
  induction gs generalizing c with
  | nil => rfl
  | cons g gs ih => obtain ⟨q,m⟩ := g; simp [loaded, ih]

private theorem loaded_bounded (gs : List Stage) (j c : Nat) (B : Nat)
    (bound : ∀ g ∈ gs, ∀ r s, mag (g.2 r s) B) : ∀ z ∈ loaded gs j c, mag z B := by
  induction gs generalizing c with
  | nil => simp [loaded]
  | cons g gs ih =>
    obtain ⟨q,m⟩ := g
    intro z hz
    simp only [loaded, List.mem_cons] at hz
    rcases hz with rfl | hz
    · exact bound (q,m) (by simp) _ _
    · exact ih (c >>> 1) (fun g hg => bound g (by simp [hg])) z hz

private theorem fold_loaded (gs : List Stage) (j c : Nat) (a : C) :
    (loaded gs j c).foldl mul a = productFrom gs j c a := by
  induction gs generalizing c a with
  | nil => rfl
  | cons g gs ih => obtain ⟨q,m⟩ := g; simp [loaded, productFrom, ih]

def term (r : ℚ → Option ℚ) (gs : List Stage) (s : State) (j c : Nat) : Option C :=
  match loaded gs j c with
  | [] => none
  | a::rest => (coefficientHead r a).bind fun y =>
    orderedProduct r y (rest ++ [s (neighbor (gs.map Prod.fst) j c)])

theorem contribution_bound (f : Format) (gs : List Stage) (s : State) (j c B : Nat)
    (positive : gs ≠ [])
    (coeff : ∀ g ∈ gs, ∀ r t, mag (g.2 r t) B)
    (state : ∀ x, mag (s x) B)
    (fits : headroom f B gs.length) :
    ∃ y, term f.round gs s j c = some y ∧
      mag (contribution gs j c s) (magnitude B gs.length) ∧
      close y (contribution gs j c s) ((steps B gs.length : ℚ)*f.quantum) := by
  have count := loaded_length gs j c
  have bounded := loaded_bounded gs j c B coeff
  have mathem := fold_loaded gs j c one
  generalize hargs : loaded gs j c = args at count bounded mathem
  cases args with
  | nil => exact (positive (List.length_eq_zero_iff.mp count.symm)).elim
  | cons a rest =>
    have ha := bounded a (by simp)
    let amp := s (neighbor (gs.map Prod.fst) j c)
    set all := rest ++ [amp] with allDef
    have count' : 0+all.length = gs.length := by simpa [allDef] using count
    have bound : ∀ z ∈ all, mag z B := by
      intro z hz
      rw [allDef, List.mem_append] at hz
      rcases hz with h | h
      · exact bounded z (by simp [h])
      · obtain rfl : z = amp := by simpa using h
        exact state _
    have fstBound := f.round_checked a.1 (ha.1.trans fits.1)
    have sndBound := f.round_checked a.2 (ha.2.trans fits.1)
    obtain ⟨real, realObs, realError⟩ := fstBound
    obtain ⟨imag, imagObs, imagError⟩ := sndBound
    have start : close (real,imag) a ((steps B 0 : ℚ)*f.quantum) := by
      simpa [close, steps] using And.intro realError imagError
    obtain ⟨y, hy, hMag, hErr⟩ := fold_bound f B all (real,imag) a 0 ha start bound
      (by rw [count']; exact fits)
    have exactTerm : all.foldl mul a = contribution gs j c s := by
      have one_mul : mul one a = a := by
        apply Prod.ext <;> simp [FusedMetal.mul, one]
      simp only [List.foldl_cons, one_mul, product_association] at mathem
      rw [allDef, List.foldl_append, mathem]
      simp [List.foldl_cons, FusedMetal.mul, one, contribution, amp]
    rw [exactTerm, count'] at hMag hErr
    refine ⟨y, ?_, hMag, hErr⟩
    simp [term, hargs, coefficientHead, realObs, imagObs]
    exact hy

def termTable (r : ℚ → Option ℚ) (gs : List Stage) (s : State) (j : Nat)
    (columns : List Nat) : Option (List (C × C)) :=
  columns.mapM fun c => (term r gs s j c).map fun y => (contribution gs j c s,y)

private theorem table_bound (f : Format) (gs : List Stage) (s : State) (j B : Nat)
    (columns : List Nat) (live : gs ≠ [])
    (coeff : ∀ g ∈ gs, ∀ r t, mag (g.2 r t) B)
    (state : ∀ x, mag (s x) B) (fits : headroom f B gs.length) :
    ∃ ts, termTable f.round gs s j columns = some ts ∧
      ts.map Prod.fst = columns.map (fun c => contribution gs j c s) ∧
      ∀ t ∈ ts, mag t.1 (magnitude B gs.length) ∧
        close t.2 t.1 ((steps B gs.length : ℚ)*f.quantum) := by
  induction columns with
  | nil => exact ⟨[],rfl,rfl,by simp⟩
  | cons c cs ih =>
    obtain ⟨y, hy, hm, he⟩ := contribution_bound f gs s j c B live coeff state fits
    obtain ⟨ts, ht, exacts, each⟩ := ih
    refine ⟨(contribution gs j c s,y)::ts, ?_, by simp [exacts], ?_⟩
    · simp only [termTable, List.mapM_cons, hy, Option.map_some, Bind.bind, Option.bind] at ht ⊢
      rw [ht]
      rfl
    · intro t ht
      rcases List.mem_cons.mp ht with rfl | later
      · exact ⟨hm,he⟩
      · exact each t later

-- The first contribution is returned unchanged when it is the entire row.
-- In a longer row, both components add subsequent terms in ascending order.
def sumTail (r : ℚ → Option ℚ) (first : C) (tail : List (C × C)) : Option C := do
  let re ← serialSum r first.1 (tail.map fun p => (p.1.1,p.2.1))
  let im ← serialSum r first.2 (tail.map fun p => (p.1.2,p.2.2))
  pure (re,im)

private theorem sum_components (xs : List C) :
    (sum xs).1 = (xs.map Prod.fst).sum ∧ (sum xs).2 = (xs.map Prod.snd).sum := by
  induction xs with
  | nil => exact ⟨rfl,rfl⟩
  | cons p ps ih => simp [sum, add, ih.1, ih.2]

private theorem sumTail_bound (f : Format) (first : C × C) (tail : List (C × C))
    (L : ℚ) (J : Nat) (positive : 0 ≤ L)
    (each : ∀ t ∈ first::tail, mag t.1 L ∧ close t.2 t.1 ((J : ℚ)*f.quantum))
    (fits : L + tail.length*L + (↑(J + tail.length*(J+1)) : ℚ)*f.quantum ≤ f.radius) :
    ∃ y, sumTail f.round first.2 tail = some y ∧
      close y (add first.1 (sum (tail.map Prod.fst)))
        ((↑(J + tail.length*(J+1)) : ℚ)*f.quantum) := by
  obtain ⟨hm, he⟩ := each first (by simp)
  let re := tail.map (fun p => (p.1.1,p.2.1))
  let im := tail.map (fun p => (p.1.2,p.2.2))
  have every₁ : ∀ p ∈ re, Value f p.1 p.2 L J := by
    intro p hp
    obtain ⟨src, mem, rfl⟩ := List.mem_map.mp hp
    obtain ⟨m,e⟩ := each src (by simp [mem])
    exact ⟨m.1,e.1⟩
  have every₂ : ∀ p ∈ im, Value f p.1 p.2 L J := by
    intro p hp
    obtain ⟨src, mem, rfl⟩ := List.mem_map.mp hp
    obtain ⟨m,e⟩ := each src (by simp [mem])
    exact ⟨m.2,e.2⟩
  obtain ⟨x, hx, vx⟩ := serial_sum_bound f re ⟨hm.1,he.1⟩ positive every₁
    (by simpa [re] using fits)
  obtain ⟨y, hy, vy⟩ := serial_sum_bound f im ⟨hm.2,he.2⟩ positive every₂
    (by simpa [im] using fits)
  refine ⟨(x,y), ?_, ?_⟩
  · change (do let a ← serialSum f.round first.2.1 re
               let b ← serialSum f.round first.2.2 im
               pure (a,b)) = some (x,y)
    simp [hx,hy]
  · have parts : (sum (tail.map Prod.fst)).1 = (re.map Prod.fst).sum ∧
        (sum (tail.map Prod.fst)).2 = (im.map Prod.fst).sum := by
      simpa [re, im, List.map_map, Function.comp_def] using sum_components (tail.map Prod.fst)
    constructor
    · simpa [add, parts.1, re] using vx.error
    · simpa [add, parts.2, im] using vy.error

def row (r : ℚ → Option ℚ) (gs : List Stage) (s : State) (j : Nat) : Option C := do
  let ts ← termTable r gs s j (List.range (2^gs.length))
  match ts with
  | [] => none
  | first::tail => sumTail r first.2 tail

/-- Uniform complex store error for both planes. For the captured left
fold the first term has no add, hence exactly 2^n−1 rounded adds. -/
def rowSteps (B n : Nat) : Nat :=
  steps B n + (2^n-1)*(steps B n+1)

def rowFits (f : Format) (B n : Nat) : Prop :=
  magnitude B n + (↑(2^n-1 : Nat) : ℚ)*magnitude B n +
    (rowSteps B n : ℚ)*f.quantum ≤ f.radius

theorem row_bound (f : Format) (gs : List Stage) (s : State) (j B : Nat)
    (live : gs ≠ []) (distinct : (gs.map Prod.fst).Nodup)
    (coeff : ∀ g ∈ gs, ∀ r t, mag (g.2 r t) B) (state : ∀ x, mag (s x) B)
    (productFits : headroom f B gs.length) (sumFits : rowFits f B gs.length) :
    ∃ y, row f.round gs s j = some y ∧
      close y (forward gs s j) ((rowSteps B gs.length : ℚ)*f.quantum) := by
  let cols := List.range (2^gs.length)
  obtain ⟨ts, computed, exacts, each⟩ := table_bound f gs s j B cols live coeff state productFits
  have len : ts.length = 2^gs.length := by
    have h := congrArg List.length exacts
    simpa [cols] using h
  cases ts with
  | nil =>
    have hn : 0 < (2:Nat)^gs.length := by positivity
    change 0 = 2^gs.length at len
    omega
  | cons first tail =>
    have count : tail.length = 2^gs.length-1 := by simp at len; omega
    have nonnegative := (abs_nonneg first.1.1).trans (each first (by simp)).1.1
    obtain ⟨y, hy, bound⟩ := sumTail_bound f first tail _ _ nonnegative each
      (by simpa [count, rowFits, rowSteps] using sumFits)
    have exactSum : add first.1 (sum (tail.map Prod.fst)) = forward gs s j := by
      change sum ((first::tail).map Prod.fst) = _
      rw [exacts, ← tensor_is_sequence _ distinct]
      rfl
    rw [exactSum, count] at bound
    exact ⟨y, by simp [row, cols, computed, hy], by simpa [rowSteps] using bound⟩

end MetalFusedRoundoff
