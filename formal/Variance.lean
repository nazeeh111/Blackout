import Std

/-!
Scalar core of the qubit variance bound. See docs/memory.md §3.
All square roots are given by equations and orientations, so the proof
only needs a linearly ordered commutative ring. This is independent of
the Hilbert-space and conditional-independence reductions in that note.
-/
open Lean.Grind
namespace Blackout.Variance
variable {R : Type} [CommRing R] [LE R] [LT R] [Std.IsLinearOrder R]
  [Std.LawfulOrderLT R] [OrderedRing R]

private theorem prod {a b : R} (x : 0 ≤ a) (y : 0 ≤ b) : 0 ≤ a*b :=
  OrderedRing.mul_nonneg x y

private theorem sq (a : R) : 0 ≤ a^2 := by
  by_cases h : 0 ≤ a
  · have h1 := prod h h
    grind
  · have h1 : 0 ≤ -a := by grind
    have h2 := prod h1 h1
    grind

private theorem root_le {a b : R} (h : 0 ≤ b) (k : a^2 ≤ b^2) : a ≤ b := by
  apply Classical.byContradiction
  intro ht
  have x : 0 < a-b := by grind
  have y : 0 < a+b := by grind
  have z := OrderedRing.mul_pos x y
  grind

private theorem mul_le {a b c : R} (ha : 0 ≤ a) (k : b ≤ c) : a*b ≤ a*c := by
  have z := prod ha (show 0 ≤ c-b by grind)
  grind

private theorem scale_le {a b c : R} (ha : 0 < a) (k : a*b ≤ a*c) : b ≤ c := by
  apply Classical.byContradiction
  intro ht
  have z := OrderedRing.mul_pos ha (show 0 < b-c by grind)
  grind

private theorem lower_root {r : R} (hr : 1 ≤ r) (hr2 : r^2 = 2) : 11 ≤ 8*r := by
  apply root_le (show 0 ≤ 8*r by grind)
  have h : (8*r)^2 = 128 := by grind
  grind

/-- The factorization replaces the concavity argument in Case A. -/
private theorem product_bound {u r : R} (hu : 1 ≤ u) (hle : u ≤ r) (hr : r^2 = 2) :
    2*(1+r)^2 ≤ (4-u*u)*(1+u)^2 := by
  let p := u^3+(r+2)*u^2+(2*r-1)*u-(4+r)
  have fact : (4-u*u)*(1+u)^2 - 2*(1+r)^2 = (r-u)*p := by
    unfold p
    grind
  have d : 0 ≤ u-1 := by grind
  have hh := prod (show 0 ≤ r-1 by grind) d
  have hh' := prod (show 0 ≤ r-1 by grind) (sq (u-1))
  have d3 := prod d (sq (u-1))
  have hsq := sq (u-1)
  have hp : 0 ≤ p := by
    unfold p
    grind
  have hz := prod (show 0 ≤ r-u by grind) hp
  grind


private theorem large {t p d q u r : R}
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hp : 0 ≤ p) (hd : 0 ≤ d) (hq : 0 ≤ q)
    (hu : 1 ≤ u) (hr : 1 ≤ r) (hr2 : r^2=2) (hu2 : u^2=1+t)
    (hprod : q^2=(t+(1-t)*p)*(t+(1-t)*d)) (h : t ≤ 2*(p+d)) :
    u-1 ≤ (r-1)*q := by
  have h0 := prod (prod ht (show 0 ≤ 1-t by grind)) (show 0 ≤ 2*(p+d)-t by grind)
  have h1 := prod (prod hp hd) (sq (1-t))
  have lower : t^2*(3-t) ≤ 2*q^2 := by grind
  have ule := root_le (show 0 ≤ r by grind) (show u^2 ≤ r^2 by grind)
  have bb := product_bound hu ule hr2
  have pc := mul_le (sq t) bb
  have pq := mul_le (sq (1+u)) lower
  have poly : (1+u)^2 * ((1+r)*(u-1))^2 = t^2*(1+r)^2 := by grind
  have lift : (1+u)^2 * ((1+r)*(u-1))^2 ≤ (1+u)^2 * q^2 := by
    have shift : 4-u*u=3-t := by grind
    rw [shift] at pc
    grind
  have up : 0 < (1+u)^2 := by
    have pos : 0 < 1+u := by grind
    have z := OrderedRing.mul_pos pos pos
    grind
  have key := root_le hq (scale_le up lift)
  have factor := mul_le (show 0 ≤ r-1 by grind) key
  have identity : (r-1)*((1+r)*(u-1)) = u-1 := by grind
  grind

private theorem small {a b A B c t q r : R}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hunit : a^2+b^2=1)
    (hA : A ≤ 1) (hB : c ≤ B) (hAB : A^2+B^2 ≤ 1+t)
    (hc : 0 ≤ c) (hc2 : c^2=t) (ht : 0 ≤ t) (ht' : t ≤ 1)
    (hr : 1 ≤ r) (hr2 : r^2=2) (hq : t ≤ q) (h : 4*b^2 ≤ t) :
    a*A+b*B-1 ≤ (r-1)*q := by
  have h1 : 1 ≤ 2*a := by
    have z : (2*a)^2=4*a^2 := by grind
    exact root_le (by grind) (by grind)
  have h2 : 2*b ≤ c := by
    have z : (2*b)^2=4*b^2 := by grind
    exact root_le hc (by grind)
  have ha' := prod (show 0 ≤ 2*a-1 by grind) (show 0 ≤ 1-A by grind)
  have hb' := prod (show 0 ≤ c-2*b by grind) (show 0 ≤ B-c by grind)
  have s1 := sq (1-A)
  have s2 := sq (B-c)
  have angle : a*A+b*B ≤ a+b*c := by grind
  have va := sq (1-a)
  have vb := prod (show 0 ≤ c-2*b by grind) (show 0 ≤ 3*c-2*b by grind)
  have output : 8*(a+b*c-1) ≤ 3*t := by grind
  have hr' := lower_root hr hr2
  have sharpen := prod (show 0 ≤ 8*r-11 by grind) ht
  have finish := mul_le (show 0 ≤ r-1 by grind) hq
  grind


/-- Scalar inequality for two spin reflections. Here t is the squared
    concurrence, p and d the squared transverse components, q the geometric
    mean of the variances, r = sqrt 2, u = sqrt (1+t), c = sqrt t.
    a and b are half-angle cosine and sine, A and B the two correlation
    lengths. The small-angle implication follows by flipping the input
    directions to a common hemisphere as in the geometric proof. -/
theorem reflections {t p d q u r a b A B c : R}
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hp : 0 ≤ p) (hd : 0 ≤ d) (hq : 0 ≤ q)
    (hu : 1 ≤ u) (hr : 1 ≤ r) (hr2 : r^2=2) (hu2 : u^2=1+t)
    (hprod : q^2=(t+(1-t)*p)*(t+(1-t)*d))
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hunit : a^2+b^2=1)
    (hA : A ≤ 1) (hB : c ≤ B) (hAB : A^2+B^2 ≤ 1+t)
    (hc : 0 ≤ c) (hc2 : c^2=t)
    (angle : 2*(p+d)<t → 2*b^2≤p+d) :
    a*A+b*B-1 ≤ (r-1)*q := by
  by_cases h : t ≤ 2*(p+d)
  · have cap := large ht ht' hp hd hq hu hr hr2 hu2 hprod h
    have perpendicular := sq (a*B-b*A)
    have chsh : (a*A+b*B)^2+(a*B-b*A)^2 = A^2+B^2 := by grind
    have bound : a*A+b*B ≤ u := root_le (by grind) (by grind)
    grind
  · have x := angle (by grind)
    have pa := prod hp (show 0 ≤ 1-t by grind)
    have pb := prod hd (show 0 ≤ 1-t by grind)
    have first := prod ht pa
    have second := prod ht pb
    have both := prod pa pb
    have lo : t ≤ q := root_le hq (by grind)
    exact small ha hb hunit hA hB hAB hc hc2 ht ht' hr hr2 lo (by grind)

/-- Include arbitrary probabilities for the traceless parts of the two
    contracted observables. Constants have no positive CHSH excess. -/
theorem contraction {v w q r α β excess adjusted : R}
    (hv : 0 ≤ v) (hw : 0 ≤ w) (hq : q^2=v*w)
    (hr : 1 ≤ r) (hα : 0 ≤ α) (hβ : 0 ≤ β)
    (bound : excess ≤ (r-1)*q)
    (mix : adjusted ≤ α*β*excess) :
    2*adjusted ≤ (r-1)*(α^2*v+β^2*w) := by
  have h1 := mul_le (prod hα hβ) bound
  have am : 2*α*β*q ≤ α^2*v+β^2*w := by
    have diff := sq (α^2*v-β^2*w)
    have rhs : 0 ≤ α^2*v+β^2*w := by
      have av := prod (sq α) hv
      have bw := prod (sq β) hw
      grind
    have identity : (α^2*v+β^2*w)^2-(2*α*β*q)^2=(α^2*v-β^2*w)^2 := by grind
    exact root_le rhs (by grind)
  have h2 := mul_le (show 0 ≤ r-1 by grind) am
  grind

/-- Opposing transverse directions give the worst inner product. Here
    g is the product of transverse lengths, z the product of nonnegative
    axial coordinates. The last inequality follows from Cauchy–Schwarz. -/
theorem half_angle {t p d z g b : R}
    (ht : t ≤ 1) (hp : 0 ≤ p) (hd : 0 ≤ d)
    (hz : 0 ≤ z) (hzz : z^2=(1-p)*(1-d)) (hgg : g^2=p*d)
    (dot : z-g ≤ 1-2*b^2)
    (little : 2*(p+d)<t) : 2*b^2 ≤ p+d := by
  have am : 2*g ≤ p+d := by
    have hz := sq (p-d)
    have h : (p+d)^2-(2*g)^2=(p-d)^2 := by grind
    exact root_le (by grind) (by grind)
  have compare := prod (show 0 ≤ 1-p-d by grind) (show 0 ≤ p+d-2*g by grind)
  have identity : z^2-(1-p-d+g)^2=(1-p-d)*(p+d-2*g) := by grind
  have e : 1-p-d+g ≤ z := root_le hz (by grind)
  grind

/-- Average the excess at each deadline using the orthogonal variance
    budgets. Each entry is (probability, slot excess, variance budget).
    Score excess here is in units of S/2 − 1, four times win excess. -/
def gains (xs : List (R × R × R)) : R :=
  xs.foldr (fun z a => z.1*z.2.1+a) 0

def used (xs : List (R × R × R)) : R :=
  xs.foldr (fun z a => z.2.2+a) 0

def admissible (z : R × R × R) (peak bonus : R) : Prop :=
  0 ≤ z.1 ∧ z.1 ≤ peak ∧ 0 ≤ z.2.2 ∧ z.2.1 ≤ bonus*z.2.2

theorem allocate (xs : List (R × R × R)) {peak bonus : R}
    (hp : 0 ≤ peak) (hb : 0 ≤ bonus)
    (valid : ∀ z ∈ xs, admissible z peak bonus)
    (budget : used xs ≤ 1) : gains xs ≤ peak*bonus := by
  suffices linear : gains xs ≤ (peak*bonus)*used xs by
    have endBound := mul_le (prod hp hb) budget
    grind
  clear budget
  induction xs with
  | nil => simp [gains,used]; grind
  | cons z tl ih =>
    have hz := valid z (by simp)
    have hi := ih (fun u hu => valid u (by simp [hu]))
    have hu := mul_le hz.1 hz.2.2.2
    have hv := mul_le (prod hb hz.2.2.1) hz.2.1
    have first : z.1*z.2.1 ≤ peak*bonus*z.2.2 := by grind
    change z.1*z.2.1 + gains tl ≤ peak*bonus*(z.2.2 + used tl)
    grind

end Blackout.Variance
