import Std

/-!
  The construction in docs/wiring.md uses one hypothetical box at each
  occupied cell. Indices start at zero. Nothing below assumes that the
  outputs are sampled in a particular order, or even that they are random.
  The proof concerns every assignment satisfying the local cell law.
-/

namespace Blackout

abbrev Grid := Nat → Nat → Bool

/-- Inclusive prefix, with a final index rather than a length. -/
def total : Nat → (Nat → Bool) → Bool
  | 0, f => f 0
  | n+1, f => f 0 ^^ total n (fun j => f (j+1))

private theorem exchange (a b c d : Bool) :
    ((a ^^ b) ^^ (c ^^ d)) = ((a ^^ c) ^^ (b ^^ d)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> rfl

private theorem add_total (n : Nat) (f g : Nat → Bool) :
    total n (fun j => f j ^^ g j) = (total n f ^^ total n g) := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    simp only [total]
    rw [ih (fun j => f (j+1)) (fun j => g (j+1))]
    apply exchange

private theorem swap (m n : Nat) (f : Grid) :
    total m (fun i => total n (f i)) = total n (fun j => total m (fun i => f i j)) := by
  induction m generalizing f with
  | zero => rfl
  | succ m ih =>
    simp only [total]
    rw [ih (fun i j => f (i+1) j)]
    exact (add_total n (f 0) (fun j => total m (fun i => f (i+1) j))).symm

private theorem local_eq (n : Nat) {f g : Nat → Bool}
    (h : ∀ i, i ≤ n → f i = g i) : total n f = total n g := by
  induction n generalizing f g with
  | zero => exact h 0 (Nat.le_refl 0)
  | succ n ih =>
    simp only [total]
    rw [h 0 (Nat.zero_le _)]
    exact congrArg _ (ih (fun i hi => h (i+1) (Nat.succ_le_succ hi)))

private theorem end_only (n : Nat) (t : Bool) :
    total n (fun i => if i = n then t else false) = t := by
  induction n with
  | zero => rfl
  | succ n ih => simpa [total] using ih

private def step (n : Nat) (f : Nat → Bool) (i : Nat) :=
  f i ^^ (if i = n then false else f (i+1))

private theorem telescope (n : Nat) (f : Nat → Bool) :
    total n (step n f) = f 0 := by
  induction n generalizing f with
  | zero => simp [total, step]
  | succ n ih =>
    have h : (fun i => step (n+1) f (i+1)) = step n (fun i => f (i+1)) := by
      funext i
      simp [step]
    rw [total,h,ih]
    simp [step]

/-- No cell can be present to the right or below a missing one. -/
def Downward (shape : Grid) : Prop :=
  ∀ i j, shape i j = false → shape i (j+1) = false ∧ shape (i+1) j = false

/-- The right and bottom edges of the prefix are the two active calls.
    The setting bits affect a box only if both wings are called there. -/
def CellLaw (shape r s : Grid) (m n : Nat) (x y : Bool) : Prop :=
  ∀ i j, i ≤ m → j ≤ n →
    if shape i j then
      (r i j ^^ s i j) =
        (((if j = n then false else r i (j+1)) ^^
          (if i = m then false else s (i+1) j)) ^^
        (if i = m ∧ j = n then x && y else false))
    else r i j = false ∧ s i j = false


/-- Assign a freely chosen coin to every occupied cell on Nova's side. -/
def first (shape coins : Grid) : Grid := fun i j => shape i j && coins i j

private def solveColumn (shape r : Grid) (m n : Nat) (x y : Bool) : Nat → Grid
  | 0 => fun _ _ => false
  | remaining + 1 => fun i j =>
      if shape i j then
        r i j ^^
        (((if j = n then false else r i (j+1)) ^^
          (if i = m then false else solveColumn shape r m n x y remaining (i+1) j)) ^^
          (if i = m ∧ j = n then x && y else false))
      else false

/-- A mathematical coupling for the proof of existence. A remote pilot
    cannot compute this from its own input. Actual endpoints get their
    local answer from the specified non-signalling box. -/
def second (shape r : Grid) (m n : Nat) (x y : Bool) : Grid :=
  fun i j => solveColumn shape r m n x y (m+1-i) i j

theorem realization (shape coins : Grid) (m n : Nat) (x y : Bool) :
    CellLaw shape (first shape coins)
      (second shape (first shape coins) m n x y) m n x y := by
  intro i j hi hj
  have count : m + 1 - i = (m-i)+1 := by omega
  have next : m + 1 - (i+1) = m-i := by omega
  by_cases present : shape i j = true
  · simp only [present, ite_true, second, count, next, solveColumn]
    simp
  · have empty : shape i j = false := by simpa using present
    simp [empty, first, second, count, solveColumn]

private theorem reduce_cell (a b c d z : Bool)
    (h : (a ^^ b) = ((c ^^ d) ^^ z)) :
    ((a ^^ c) ^^ (b ^^ d)) = z := by
  rw [exchange,h, Bool.xor_comm _ (c ^^ d), ← Bool.xor_assoc]
  simp

private theorem cell (shape r s : Grid) (m n : Nat) (x y : Bool)
    (down : Downward shape) (law : CellLaw shape r s m n x y)
    (i j : Nat) (hi : i ≤ m) (hj : j ≤ n) :
    (step n (r i) j ^^ step m (fun z => s z j) i) =
      (if j = n then (if i = m then shape m n && (x && y) else false) else false) := by
  have atCell := law i j hi hj
  by_cases present : shape i j = true
  · simp only [present, ite_true] at atCell
    unfold step
    rw [reduce_cell _ _ _ _ _ atCell]
    by_cases u : i = m <;> by_cases v : j = n <;> simp_all
  · have empty : shape i j = false := by simpa using present
    simp only [empty, Bool.false_eq_true, ite_false] at atCell
    have side : (if j = n then false else r i (j+1)) = false := by
      split
      · rfl
      · have next := law i (j+1) hi (by omega)
        simp [(down i j empty).1] at next
        exact next.1
    have below : (if i = m then false else s (i+1) j) = false := by
      split
      · rfl
      · have next := law (i+1) j (by omega) hj
        simp [(down i j empty).2] at next
        exact next.2
    unfold step
    simp only [side,below,atCell.1,atCell.2]
    by_cases u : i = m <;> by_cases v : j = n <;> simp_all

/-- At all grid sizes and for every allowed call prefix, the XOR of the
    two local answers equals the desired bit on a covered cell and is
    literally false on an uncovered cell. -/
theorem wiring (shape r s : Grid) (m n : Nat) (x y : Bool)
    (down : Downward shape) (law : CellLaw shape r s m n x y) :
    (total m (fun i => r i 0) ^^ total n (s 0)) = (shape m n && (x && y)) := by
  let dx : Grid := fun i j => step n (r i) j
  let dy : Grid := fun i j => step m (fun z => s z j) i
  have a : total m (fun i => total n (dx i)) = total m (fun i => r i 0) := by
    apply local_eq
    exact fun i _ => telescope n (r i)
  have b : total m (fun i => total n (dy i)) = total n (s 0) := by
    rw [swap]
    apply local_eq
    exact fun j _ => telescope m (fun z => s z j)
  rw [← a, ← b, ← add_total]
  rw [← end_only m (shape m n && (x && y))]
  apply local_eq
  intro i hi
  rw [← add_total]
  exact (local_eq n (fun j hj => cell shape r s m n x y down law i j hi hj)).trans
    (end_only n (if i = m then shape m n && (x && y) else false))

/-- The ordinary four-input control cannot satisfy all four settings. -/
theorem local_failure (a0 a1 b0 b1 : Bool) :
    ¬ ((a0 ^^ b0) = false ∧ (a0 ^^ b1) = false ∧
        (a1 ^^ b0) = false ∧ (a1 ^^ b1) = true) := by
  cases a0 <;> cases a1 <;> cases b0 <;> cases b1 <;> decide

/-- Cross multiplication puts 1 + 99/240 below sqrt(2)
    and 1 + 100/240 above it. -/
theorem cutoff : (240+99)^2 < 2*240^2 ∧ 2*240^2 < (240+100)^2 := by decide

end Blackout
