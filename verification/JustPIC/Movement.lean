module

public import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Data.Multiset.AddSub
public import Mathlib.Tactic.Abel

@[expose] public section

/-!
Particle accounting for `move_particles!` in `src/Particles/move_safe.jl` (colored sweep) and
`src/Particles/move_pull.jl` (pull rounds). A cell has `cap` slots; a particle `P` is the whole
record stored in one slot, coordinates and companion fields together.
-/
namespace JustPIC.Movement

set_option linter.unusedSectionVars false

variable {C V M : Type*} [Fintype C] [DecidableEq C] {cap : Nat}

/-- Replace the value of slot `i` of cell `c`. -/
def write (s : C → Fin cap → V) (c : C) (i : Fin cap) (v : V) : C → Fin cap → V :=
  Function.update s c (Function.update (s c) i v)

/-- Sum of a per-slot quantity over every slot. -/
def total [AddCommMonoid M] (φ : V → M) (s : C → Fin cap → V) : M :=
  ∑ c, ∑ i, φ (s c i)

theorem sum_update_add {α : Type*} [Fintype α] [DecidableEq α] [AddCommMonoid M]
    (f : α → M) (a : α) (b : M) :
    (∑ x, Function.update f a b x) + f a = (∑ x, f x) + b := by
  rw [Finset.sum_update_of_mem (Finset.mem_univ a) f b, ← Finset.add_sum_erase _ f (Finset.mem_univ a),
    Finset.sdiff_singleton_eq_erase]
  abel

theorem total_write [AddCancelCommMonoid M] (φ : V → M) (s : C → Fin cap → V) (c : C)
    (i : Fin cap) (v : V) :
    total φ (write s c i v) + φ (s c i) = total φ s + φ v := by
  have e1 : (fun i' => φ (Function.update (s c) i v i')) =
      Function.update (fun i' => φ (s c i')) i (φ v) := by
    funext i'; by_cases h : i' = i <;> simp [h]
  have e2 : (fun c' => ∑ i', φ (write s c i v c' i')) =
      Function.update (fun c' => ∑ i', φ (s c' i')) c (∑ i', φ (Function.update (s c) i v i')) := by
    funext c'; by_cases h : c' = c <;> simp [write, h]
  have h1 := sum_update_add (fun i' => φ (s c i')) i (φ v)
  rw [← e1] at h1
  have h2 := sum_update_add (fun c' => ∑ i', φ (s c' i')) c (∑ i', φ (Function.update (s c) i v i'))
  unfold total
  rw [e2]
  apply add_right_cancel (b := ∑ i', φ (s c i'))
  calc _ = ((∑ x, Function.update (fun c' => ∑ i', φ (s c' i')) c
              (∑ i', φ (Function.update (s c) i v i')) x) + ∑ i', φ (s c i')) + φ (s c i) := by
          abel
    _ = (∑ c', ∑ i', φ (s c' i')) + ((∑ i', φ (Function.update (s c) i v i')) + φ (s c i)) := by
          rw [h2]; abel
    _ = _ := by rw [h1]; abel

/-- The particles held by an optional slot value. -/
def held {P : Type*} : Option P → Multiset P
  | none => 0
  | some p => {p}

theorem held_none {P : Type*} : held (none : Option P) = 0 := rfl

/-! ## Colored sweep (`move_kernel!`) -/

/-- Where a particle in a swept cell goes: it stays, leaves the domain, waits for a later sweep
(jump larger than `max_jump`), or moves to cell `d`. -/
inductive Route (C : Type*)
  | stay
  | out
  | wait
  | to (d : C)

/-- First free slot of a cell (`find_free_memory`). -/
def firstFree {P : Type*} (s : C → Fin cap → Option P) (d : C) : Option (Fin cap) :=
  (List.finRange cap).find? (fun j => (s d j).isNone)

theorem firstFree_free {P : Type*} {s : C → Fin cap → Option P} {d : C} {j : Fin cap}
    (h : firstFree s d = some j) : s d j = none := by
  have := List.find?_some h
  simpa using this

/-- Slots and the particles removed so far, split into domain exits and capacity losses. -/
structure Sweep (C P : Type*) (cap : Nat) where
  slots : C → Fin cap → Option P
  out : Multiset P
  full : Multiset P

/-- Process one source slot. `keep x d` holds when a particle bound for the full cell `d` is left
in place for a later sweep (`!drop && !settled(d)`); otherwise it is dropped. -/
def moveSlot {P : Type*} (route : C → P → Route C) (keep : (C → Fin cap → Option P) → C → Bool)
    (x : Sweep C P cap) (src : C × Fin cap) : Sweep C P cap :=
  match x.slots src.1 src.2 with
  | none => x
  | some p =>
    match route src.1 p with
    | .stay | .wait => x
    | .out => { x with slots := write x.slots src.1 src.2 none, out := p ::ₘ x.out }
    | .to d =>
      match firstFree x.slots d with
      | some j => { x with slots := write (write x.slots src.1 src.2 none) d j (some p) }
      | none =>
        if keep x.slots d then x
        else { x with slots := write x.slots src.1 src.2 none, full := p ::ₘ x.full }

/-- Every particle, whether still stored or removed. -/
def Sweep.all {P : Type*} (x : Sweep C P cap) : Multiset P :=
  total held x.slots + x.out + x.full

theorem write_free {P : Type*} (s : C → Fin cap → Option P) (c d : C) (i j : Fin cap)
    (h : s d j = none) : write s c i none d j = none := by
  by_cases hc : d = c
  · subst hc; by_cases hi : j = i
    · subst hi; simp [write]
    · simp [write, hi, h]
  · simp [write, hc, h]

theorem moveSlot_all {P : Type*} (route : C → P → Route C)
    (keep : (C → Fin cap → Option P) → C → Bool) (x : Sweep C P cap) (src : C × Fin cap) :
    (moveSlot route keep x src).all = x.all := by
  obtain ⟨c, i⟩ := src
  rcases hp : x.slots c i with _ | p
  · simp only [moveSlot, hp]
  · have rm := total_write held x.slots c i none
    rw [hp] at rm
    simp only [held, add_zero] at rm
    rcases hr : route c p with _ | _ | _ | d
    · simp only [moveSlot, hp, hr]
    · simp only [moveSlot, hp, hr, Sweep.all, Multiset.cons_add, Multiset.add_cons]
      rw [← rm]; simp [add_comm, add_left_comm]
    · simp only [moveSlot, hp, hr]
    · rcases hf : firstFree x.slots d with _ | j
      · by_cases hk : keep x.slots d = true
        · simp only [moveSlot, hp, hr, hf, hk, ite_true]
        · simp only [moveSlot, hp, hr, hf, hk, Sweep.all]
          rw [← rm]; simp [add_comm, add_left_comm]
      · simp only [moveSlot, hp, hr, hf, Sweep.all]
        have ad := total_write held (write x.slots c i none) d j (some p)
        rw [write_free x.slots c d i j (firstFree_free hf)] at ad
        simp only [held, add_zero] at ad
        rw [ad, ← rm]

/-- A sweep processes the source slots in some order. On the device, the cells of one color run
concurrently; the scheduling proofs show their write sets are disjoint. -/
def sweep {P : Type*} (route : C → P → Route C) (keep : (C → Fin cap → Option P) → C → Bool)
    (x : Sweep C P cap) (order : List (C × Fin cap)) : Sweep C P cap :=
  order.foldl (moveSlot route keep) x

theorem sweep_all {P : Type*} (route : C → P → Route C)
    (keep : (C → Fin cap → Option P) → C → Bool) (order : List (C × Fin cap)) :
    ∀ x : Sweep C P cap, (sweep route keep x order).all = x.all := by
  induction order with
  | nil => intro x; rfl
  | cons src order ih =>
    intro x
    simp only [sweep, List.foldl_cons] at ih ⊢
    rw [ih, moveSlot_all]

/-- Stored particles plus domain exits plus capacity losses are the particles before the sweep. -/
theorem sweep_accounting {P : Type*} (route : C → P → Route C)
    (keep : (C → Fin cap → Option P) → C → Bool) (s : C → Fin cap → Option P)
    (order : List (C × Fin cap)) :
    let y := sweep route keep ⟨s, 0, 0⟩ order
    total held y.slots + y.out + y.full = total held s := by
  have := sweep_all route keep order ⟨s, 0, 0⟩
  simpa [Sweep.all] using this

/-- A sweep never duplicates a particle. -/
theorem sweep_nodup {P : Type*} (route : C → P → Route C)
    (keep : (C → Fin cap → Option P) → C → Bool) (s : C → Fin cap → Option P)
    (order : List (C × Fin cap)) (h : (total held s).Nodup) :
    (total held (sweep route keep ⟨s, 0, 0⟩ order).slots).Nodup := by
  have e := sweep_accounting route keep s order
  rw [← e] at h
  exact Multiset.nodup_of_le (by rw [add_assoc]; exact Multiset.le_add_right _ _) h

theorem write_apply (s : C → Fin cap → V) (c : C) (i : Fin cap) (v : V) (c' : C) (i' : Fin cap) :
    write s c i v c' i' = if c' = c ∧ i' = i then v else s c' i' := by
  by_cases hc : c' = c
  · subst hc; by_cases hi : i' = i
    · subst hi; simp [write]
    · simp [write, hi]
  · simp [write, hc]

/-! ## Pull rounds (`pull_particles!`) -/

/-- Slot codes of `move_pull.jl`: `SLOT_STAY`, `SLOT_OUT`, `SLOT_PULLED`, and a particle waiting
to move to cell `d` (an offset code). A `SLOT_FAR` particle sends every particle to the sweep
before any round, so it does not occur here. -/
inductive Code (C : Type*)
  | stay
  | out
  | pulled
  | wait (d : C)
  deriving DecidableEq

/-- Slots with their codes and the particles removed so far. -/
structure Pull (C P : Type*) (cap : Nat) where
  slots : C → Fin cap → Option P × Code C
  out : Multiset P
  full : Multiset P

/-- Particle stored in a slot. -/
def heldSlot {P : Type*} (v : Option P × Code C) : Multiset P := held v.1

/-- A pulled slot still holds the particle that its destination has already copied. -/
def ghost {P : Type*} (v : Option P × Code C) : Multiset P :=
  if v.2 = .pulled then held v.1 else 0

/-- Slots that still need clearing; `pull_particles!` stops when none is left. -/
def pendingSlot {P : Type*} (v : Option P × Code C) : Nat := if v.2 = .stay then 0 else 1

def Pull.all {P : Type*} (x : Pull C P cap) : Multiset P := total heldSlot x.slots + x.out + x.full

def Pull.ghosts {P : Type*} (x : Pull C P cap) : Multiset P := total ghost x.slots

def Pull.pending {P : Type*} (x : Pull C P cap) : Nat := total pendingSlot x.slots

/-- First slot of cell `d` that holds no particle (`next_free_slot`). -/
def firstEmpty {P : Type*} (s : C → Fin cap → Option P × Code C) (d : C) : Option (Fin cap) :=
  (List.finRange cap).find? (fun j => (s d j).1.isNone)

theorem firstEmpty_empty {P : Type*} {s : C → Fin cap → Option P × Code C} {d : C} {j : Fin cap}
    (h : firstEmpty s d = some j) : (s d j).1 = none := by
  have := List.find?_some h
  simpa using this

/-- Destination `d` copies the particle in slot `i` of cell `c` if it is waiting for `d` and `d`
has an empty slot (`pull_particles_kernel!`). An empty slot has code `SLOT_STAY`. -/
def pullSlot {P : Type*} (x : Pull C P cap) (a : C × C × Fin cap) : Pull C P cap :=
  match x.slots a.2.1 a.2.2 with
  | (some p, .wait d') =>
    if d' = a.1 then
      match firstEmpty x.slots a.1 with
      | some j =>
        { x with slots := write (write x.slots a.1 j (some p, .stay)) a.2.1 a.2.2 (some p, .pulled) }
      | none => x
    else x
  | _ => x

/-- Clear one slot (`clear_moved_kernel!`). Pulled particles and domain exits are removed; a
waiting particle is dropped at level 2, or at level 1 when `busy d` is false, i.e. its
destination `d` holds no waiting particle of its own. -/
def clearSlot {P : Type*} (level : Nat) (busy : C → Bool) (x : Pull C P cap) (src : C × Fin cap) :
    Pull C P cap :=
  let v := x.slots src.1 src.2
  match v.2 with
  | .stay => x
  | .pulled => { x with slots := write x.slots src.1 src.2 (none, .stay) }
  | .out => { x with slots := write x.slots src.1 src.2 (none, .stay), out := held v.1 + x.out }
  | .wait d =>
    if 2 ≤ level ∨ (level = 1 ∧ busy d = false) then
      { x with slots := write x.slots src.1 src.2 (none, .stay), full := held v.1 + x.full }
    else x

noncomputable def allSlots : List (C × Fin cap) := (Finset.univ : Finset (C × Fin cap)).toList

/-- One round: at level 0 the destinations pull in `order`, then every slot is cleared. `busy`
is read from the state before clearing. -/
noncomputable def round {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (level : Nat) (x : Pull C P cap) : Pull C P cap :=
  let y := if level = 0 then order.foldl pullSlot x else x
  (allSlots : List (C × Fin cap)).foldl (clearSlot level (busy y)) y

/-! ### Accounting -/

theorem pullSlot_balance {P : Type*} (x : Pull C P cap) (a : C × C × Fin cap) :
    (pullSlot x a).all + x.ghosts = x.all + (pullSlot x a).ghosts := by
  obtain ⟨d, c, i⟩ := a
  rcases hv : x.slots c i with ⟨_ | p, _ | _ | _ | d'⟩ <;> simp only [pullSlot, hv]
  by_cases hd : d' = d
  · simp only [hd, ite_true]
    rcases hf : firstEmpty x.slots d with _ | j
    · rfl
    · simp only [Pull.all, Pull.ghosts]
      have he := firstEmpty_empty hf
      have hne : ¬(c = d ∧ i = j) := by
        rintro ⟨rfl, rfl⟩; rw [hv] at he; simp at he
      have h1 := total_write heldSlot x.slots d j (some p, .stay)
      have g1 := total_write ghost x.slots d j (some p, .stay)
      have h2 := total_write heldSlot (write x.slots d j (some p, .stay)) c i (some p, .pulled)
      have g2 := total_write ghost (write x.slots d j (some p, .stay)) c i (some p, .pulled)
      simp only [write_apply, hne, ite_false, hv] at h2 g2
      simp only [heldSlot, ghost, he, held, reduceCtorEq, ite_false, ite_true, ite_self] at h1 g1 h2 g2
      simp only [add_zero] at h1 g1
      rw [g1] at g2
      have h2' := add_right_cancel (h2.trans (by rw [h1]))
      rw [add_zero] at g2
      rw [h2', g2]
      abel
  · simp only [hd, ite_false]

theorem clearSlot_balance {P : Type*} (level : Nat) (busy : C → Bool) (x : Pull C P cap)
    (src : C × Fin cap) :
    (clearSlot level busy x src).all + x.ghosts = x.all + (clearSlot level busy x src).ghosts := by
  obtain ⟨c, i⟩ := src
  have h := total_write heldSlot x.slots c i (none, .stay)
  have g := total_write ghost x.slots c i (none, .stay)
  simp only [heldSlot, ghost, held_none, reduceCtorEq, ite_false, add_zero] at h g
  rcases hv : x.slots c i with ⟨o, _ | _ | _ | d⟩ <;>
    simp only [clearSlot, hv] at h g ⊢
  · simp only [Pull.all, Pull.ghosts]
    simp only [reduceCtorEq, ite_false, add_zero] at g
    rw [← h, ← g]; abel
  · simp only [Pull.all, Pull.ghosts]
    simp only [ite_true] at g
    rw [← h, ← g]; abel
  · split
    · simp only [Pull.all, Pull.ghosts]
      simp only [reduceCtorEq, ite_false, add_zero] at g
      rw [← h, ← g]; abel
    · rfl

theorem balance_foldl {P S : Type*} (f : Pull C P cap → S → Pull C P cap)
    (hf : ∀ x a, (f x a).all + x.ghosts = x.all + (f x a).ghosts) (l : List S) :
    ∀ x, (l.foldl f x).all + x.ghosts = x.all + (l.foldl f x).ghosts := by
  induction l with
  | nil => intro x; rfl
  | cons a l ih =>
    intro x
    simp only [List.foldl_cons]
    have h1 := ih (f x a)
    have h2 := hf x a
    apply add_right_cancel (b := (f x a).ghosts)
    calc _ = ((l.foldl f (f x a)).all + (f x a).ghosts) + x.ghosts := by abel
      _ = (f x a).all + x.ghosts + (l.foldl f (f x a)).ghosts := by rw [h1]; abel
      _ = _ := by rw [h2]; abel

/-- What clearing guarantees for a slot: nothing pulled or exiting is left, and at level 2
nothing waits. -/
def Cleared {P : Type*} (level : Nat) (v : Option P × Code C) : Prop :=
  v.2 ≠ .pulled ∧ v.2 ≠ .out ∧ (2 ≤ level → v.2 = .stay)

theorem clearSlot_cleared {P : Type*} (level : Nat) (busy : C → Bool) (x : Pull C P cap)
    (src q : C × Fin cap) (hq : q = src ∨ Cleared level (x.slots q.1 q.2)) :
    Cleared level ((clearSlot level busy x src).slots q.1 q.2) := by
  obtain ⟨c, i⟩ := src
  have hwr : Cleared level (write x.slots c i (none, .stay) q.1 q.2) := by
    rw [write_apply]; split
    · simp [Cleared]
    · rename_i hne
      rcases hq with rfl | hq
      · exact absurd ⟨rfl, rfl⟩ hne
      · exact hq
  rcases hv : x.slots c i with ⟨o, _ | _ | _ | d⟩ <;> simp only [clearSlot, hv]
  · rcases hq with rfl | hq
    · simp [Cleared, hv]
    · exact hq
  · exact hwr
  · exact hwr
  · split
    · exact hwr
    · rename_i hl
      rcases hq with rfl | hq
      · exact ⟨by simp [hv], by simp [hv], fun h2 => absurd (Or.inl h2) hl⟩
      · exact hq

theorem clear_foldl_cleared {P : Type*} (level : Nat) (busy : C → Bool) (l : List (C × Fin cap)) :
    ∀ (x : Pull C P cap) q, (q ∈ l ∨ Cleared level (x.slots q.1 q.2)) →
      Cleared level ((l.foldl (clearSlot level busy) x).slots q.1 q.2) := by
  induction l with
  | nil => intro x q h; simpa using h
  | cons a l ih =>
    intro x q h
    simp only [List.foldl_cons]
    apply ih
    rcases h with h | h
    · rcases List.mem_cons.mp h with rfl | h
      · exact Or.inr (clearSlot_cleared level busy x q q (Or.inl rfl))
      · exact Or.inl h
    · exact Or.inr (clearSlot_cleared level busy x a q (Or.inr h))

theorem round_cleared {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (level : Nat) (x : Pull C P cap) (c : C) (i : Fin cap) :
    Cleared level ((round order busy level x).slots c i) :=
  clear_foldl_cleared level _ _ _ (c, i) (Or.inl (by simp [allSlots]))

theorem round_ghosts {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (level : Nat) (x : Pull C P cap) : (round order busy level x).ghosts = 0 := by
  apply Finset.sum_eq_zero; intro c _; apply Finset.sum_eq_zero; intro i _
  simp [ghost, (round_cleared order busy level x c i).1]

/-- A round started without pulled slots keeps every particle, stored or removed. -/
theorem round_all {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (level : Nat) (x : Pull C P cap) (h : x.ghosts = 0) : (round order busy level x).all = x.all := by
  have hr := round_ghosts order busy level x
  unfold round at hr ⊢
  generalize hy : (if level = 0 then order.foldl pullSlot x else x) = y at hr ⊢
  have hc := balance_foldl (clearSlot level (busy y)) (clearSlot_balance level (busy y)) allSlots y
  have hyb : y.all + x.ghosts = x.all + y.ghosts := by
    subst hy; split
    · exact balance_foldl pullSlot pullSlot_balance order x
    · rfl
  rw [hr, add_zero] at hc
  rw [h, add_zero] at hyb
  exact add_right_cancel (hc.trans hyb)

/-! ### Termination -/

theorem pullSlot_pending {P : Type*} (x : Pull C P cap) (a : C × C × Fin cap) :
    (pullSlot x a).pending ≤ x.pending := by
  obtain ⟨d, c, i⟩ := a
  rcases hv : x.slots c i with ⟨_ | p, _ | _ | _ | d'⟩ <;> simp only [pullSlot, hv, le_refl]
  by_cases hd : d' = d
  · simp only [hd, ite_true]
    rcases hf : firstEmpty x.slots d with _ | j
    · exact le_refl _
    · simp only [Pull.pending]
      have he := firstEmpty_empty hf
      have hne : ¬(c = d ∧ i = j) := by
        rintro ⟨rfl, rfl⟩; rw [hv] at he; simp at he
      have h1 := total_write pendingSlot x.slots d j (some p, .stay)
      have h2 := total_write pendingSlot (write x.slots d j (some p, .stay)) c i (some p, .pulled)
      simp only [write_apply, hne, ite_false, hv] at h2
      simp only [pendingSlot, reduceCtorEq, ite_true, ite_false, add_zero] at h1 h2
      omega
  · simp only [hd, ite_false, le_refl]

theorem clearSlot_pending {P : Type*} (level : Nat) (busy : C → Bool) (x : Pull C P cap)
    (src : C × Fin cap) : (clearSlot level busy x src).pending ≤ x.pending := by
  obtain ⟨c, i⟩ := src
  have h := total_write pendingSlot x.slots c i (none, .stay)
  simp only [pendingSlot, ite_true, add_zero] at h
  have hw : total pendingSlot (write x.slots c i (none, .stay)) ≤ total pendingSlot x.slots := by
    rw [← h]; exact Nat.le_add_right _ _
  rcases hv : x.slots c i with ⟨o, _ | _ | _ | d⟩ <;> simp only [clearSlot, hv]
  · exact le_refl _
  · exact hw
  · exact hw
  · split
    · exact hw
    · exact le_refl _

theorem pending_foldl {P S : Type*} (f : Pull C P cap → S → Pull C P cap)
    (hf : ∀ x a, (f x a).pending ≤ x.pending) (l : List S) :
    ∀ x, (l.foldl f x).pending ≤ x.pending := by
  induction l with
  | nil => intro x; exact le_refl _
  | cons a l ih => intro x; exact (ih (f x a)).trans (hf x a)

theorem round_pending {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (level : Nat) (x : Pull C P cap) : (round order busy level x).pending ≤ x.pending := by
  unfold round
  generalize hy : (if level = 0 then order.foldl pullSlot x else x) = y
  have hyx : y.pending ≤ x.pending := by
    subst hy; split
    · exact pending_foldl pullSlot pullSlot_pending order x
    · exact le_refl _
  exact (pending_foldl _ (clearSlot_pending level (busy y)) allSlots y).trans hyx

/-- A level-2 round drops every waiting particle. -/
theorem round_pending_two {P : Type*} (order : List (C × C × Fin cap))
    (busy : Pull C P cap → C → Bool) (level : Nat) (hl : 2 ≤ level) (x : Pull C P cap) :
    (round order busy level x).pending = 0 := by
  apply Finset.sum_eq_zero; intro c _; apply Finset.sum_eq_zero; intro i _
  simp [pendingSlot, (round_cleared order busy level x c i).2.2 hl]

/-- `pull_particles!`: rounds until nothing is pending. A round that clears a slot resets the
level to 0; otherwise the level rises. -/
noncomputable def run {P : Type*} (order : List (C × C × Fin cap))
    (busy : Pull C P cap → C → Bool) (x : Pull C P cap) (level : Nat) : Pull C P cap :=
  let y := round order busy level x
  if hy : y.pending = 0 then y
  else run order busy y (if y.pending < x.pending then 0 else level + 1)
termination_by (x.pending, 2 - level)
decreasing_by
  have hle := round_pending order busy level x
  split
  · exact Prod.Lex.left _ _ (by assumption)
  · rename_i hlt
    have heq : (round order busy level x).pending = x.pending := by omega
    have h2 : level < 2 := by
      by_contra hc
      exact hy (round_pending_two order busy level (by omega) x)
    rw [heq]
    exact Prod.Lex.right _ (by omega)

theorem run_pending {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (x : Pull C P cap) (level : Nat) : (run order busy x level).pending = 0 := by
  fun_induction run order busy x level with
  | case1 x level y hy => exact hy
  | case2 x level y hy ih => exact ih

/-- Stored particles plus domain exits plus capacity losses are the particles before the
pull rounds, which start with no pulled slot. -/
theorem run_all {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (x : Pull C P cap) (level : Nat) (h : x.ghosts = 0) : (run order busy x level).all = x.all := by
  fun_induction run order busy x level with
  | case1 x level y hy => exact round_all order busy level x h
  | case2 x level y hy ih =>
    simp only [dite_eq_ite] at ih
    rw [ih (round_ghosts order busy level x), round_all order busy level x h]

theorem run_nodup {P : Type*} (order : List (C × C × Fin cap)) (busy : Pull C P cap → C → Bool)
    (s : C → Fin cap → Option P × Code C) (level : Nat) (h0 : total ghost s = 0)
    (h : (total heldSlot s).Nodup) :
    (total heldSlot (run order busy ⟨s, 0, 0⟩ level).slots).Nodup := by
  have e := run_all order busy ⟨s, 0, 0⟩ level h0
  simp only [Pull.all, add_zero] at e
  rw [← e] at h
  exact Multiset.nodup_of_le (by rw [add_assoc]; exact Multiset.le_add_right _ _) h

end JustPIC.Movement
