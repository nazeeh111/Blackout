import Wiring
import Variance
open Blackout

/-- Direct consumer of the public identity at arbitrary indices. -/
example (E r s : Nat → Nat → Bool) (I J : Nat) (x y : Bool)
    (closed : ∀ a b, E a b = false → E a (b + 1) = false ∧ E (a + 1) b = false)
    (boxes : ∀ a b, a ≤ I → b ≤ J →
      if E a b then
        (r a b ^^ s a b) =
          (((if b = J then false else r a (b+1)) ^^
            (if a = I then false else s (a+1) b)) ^^
           (if a = I ∧ b = J then x && y else false))
      else r a b = false ∧ s a b = false) :
    (total I (fun i => r i 0) ^^ total J (fun j => s 0 j)) =
       (E I J && (x && y)) :=
  wiring E r s I J x y closed boxes

/-- Every choice of left coins extends to a legal winning wiring
    on a covered call. -/
theorem covered (E coins : Grid) (I J : Nat) (x y : Bool)
    (h : Downward E) (link : E I J = true) :
    ∃ s, CellLaw E (first E coins) s I J x y ∧
      (total I (fun i => first E coins i 0) ^^ total J (s 0)) = (x && y) := by
  have hs := realization E coins I J x y
  exact ⟨_, hs, by simpa [link] using wiring _ _ _ _ _ _ _ h hs⟩

/-- The same conclusion without downward closure would be false.
    A cell in the second row with no cell above it can hide its output
    from the column boundary. -/
private def hole : Grid := fun i j => decide (i = 1 ∧ j = 0)
private def blank : Grid := fun _ _ => false
private def one : Grid := fun i _ => decide (i = 1)

theorem missing_hypothesis :
    ¬ Downward hole ∧ CellLaw hole blank one 1 0 true true ∧
      (total 1 (fun i => blank i 0) ^^ total 0 (one 0)) ≠
        (hole 1 0 && (true && true)) := by
  refine ⟨?_, ?_, by decide⟩
  · intro h
    have impossible := (h 0 0 (by decide)).2
    exact Bool.noConfusion impossible
  · intro i j hi hj
    have ident : j = 0 := by omega
    subst j
    have h : i = 0 ∨ i = 1 := by omega
    rcases h with h | h <;> subst i <;> decide

#print axioms Blackout.wiring
#print axioms Blackout.realization
#print axioms Blackout.local_failure
#print axioms Blackout.cutoff
#print axioms covered
#print axioms missing_hypothesis

/- Applying the scalar inequalities as one consumer. No CHSH upper bound
   is an input. The norm and transverse hypotheses are listed explicitly. -/
open Lean.Grind
open Blackout.Variance

theorem spin_bound {R : Type} [CommRing R] [LE R] [LT R] [Std.IsLinearOrder R]
    [Std.LawfulOrderLT R] [OrderedRing R]
    (t p d z g q u r a b A B c : R)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hp : 0 ≤ p) (hd : 0 ≤ d)
    (hz : 0 ≤ z) (hzz : z^2=(1-p)*(1-d)) (hgg : g^2=p*d)
    (dot : z-g ≤ 1-2*b^2) (hq : 0 ≤ q)
    (hu : 1 ≤ u) (hr : 1 ≤ r) (hr2 : r^2=2) (hu2 : u^2=1+t)
    (hprod : q^2=(t+(1-t)*p)*(t+(1-t)*d))
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hunit : a^2+b^2=1)
    (hA : A ≤ 1) (hB : c ≤ B) (hAB : A^2+B^2 ≤ 1+t)
    (hc : 0 ≤ c) (hc2 : c^2=t) :
    a*A+b*B-1 ≤ (r-1)*q :=
  reflections ht ht' hp hd hq hu hr hr2 hu2 hprod ha hb hunit hA hB hAB hc hc2
    (half_angle ht' hp hd hz hzz hgg dot)

theorem scaled_bound {R : Type} [CommRing R] [LE R] [LT R] [Std.IsLinearOrder R]
    [Std.LawfulOrderLT R] [OrderedRing R]
    (v w q r k m e f : R) (hv : 0 ≤ v) (hw : 0 ≤ w) (hg : q^2=v*w)
    (hr : 1 ≤ r) (hk : 0 ≤ k) (hm : 0 ≤ m)
    (he : e ≤ (r-1)*q) (hf : f ≤ k*m*e) :
    2*f ≤ (r-1)*(k^2*v+m^2*w) :=
  contraction hv hw hg hr hk hm he hf

theorem timing_average {R : Type} [CommRing R] [LE R] [LT R] [Std.IsLinearOrder R]
    [Std.LawfulOrderLT R] [OrderedRing R]
    (xs : List (R × R × R)) (p d : R) (hp : 0 ≤ p) (hd : 0 ≤ d)
    (weights : ∀ z ∈ xs, 0 ≤ z.1 ∧ z.1 ≤ p ∧ 0 ≤ z.2.2 ∧ z.2.1 ≤ d*z.2.2)
    (hsum : used xs ≤ 1) : gains xs ≤ p*d :=
  allocate xs hp hd weights hsum

#print axioms spin_bound
#print axioms scaled_bound
#print axioms timing_average
