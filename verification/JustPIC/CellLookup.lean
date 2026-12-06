module

public import Mathlib.Order.Basic
public import Mathlib.Tactic.Linarith

@[expose] public section

/-!
Model of `find_parent_cell_bisection` in `src/Utils.jl` on the nodes `x 1 < … < x n`. The
result is the cell `i ∈ [1, n - 1]` with `x i ≤ px < x (i + 1)`, clamped at the ends.
-/
namespace JustPIC.CellLookup

variable {K : Type*} [LinearOrder K]

/-- `clamp(i, 1, n - 1)`. -/
def clampCell (n i : Int) : Int := max 1 (min i (n - 1))

/-- `x[i] ≤ px < x[i + 1]`. -/
def Bracket (x : Int → K) (px : K) (i : Int) : Prop := x i ≤ px ∧ px < x (i + 1)

instance (x : Int → K) (px : K) (i : Int) : Decidable (Bracket x px i) := by
  unfold Bracket; infer_instance

/-- The bisection loop of `find_parent_cell_bisection(px, x, lo, hi, seed)`. The loop keeps
`lo ≤ seed ≤ hi`; the guard that returns otherwise is never taken from a valid start. -/
def bisect (x : Int → K) (n : Int) (px : K) (lo hi seed : Int) : Int :=
  if Bracket x px seed then seed
  else if h : lo ≤ seed ∧ seed ≤ hi then
    let lo' := if x seed < px then seed + 1 else lo
    let hi' := if x seed < px then hi else seed - 1
    if lo' > hi' then clampCell n seed
    else bisect x n px lo' hi' ((lo' + hi') / 2)
  else clampCell n seed
termination_by (hi + 1 - lo).toNat
decreasing_by
  all_goals simp_wf
  all_goals split_ifs at * <;> omega

/-- `find_parent_cell_bisection(px, x, seed)`: test the seed and its neighbors, then bisect. -/
def findCell (x : Int → K) (n : Int) (px : K) (seed : Int) : Int :=
  let s := clampCell n seed
  let hit := fun i => decide (1 ≤ i ∧ i ≤ n - 1 ∧ Bracket x px i)
  if hit s then s
  else if hit (s - 1) then s - 1
  else if hit (s + 1) then s + 1
  else bisect x n px 1 (n - 1) s

variable (x : Int → K) (n : Int) (px : K)

/-- Strictly increasing nodes `x 1 < … < x n`. -/
def StrictNodes : Prop := ∀ i j, 1 ≤ i → i < j → j ≤ n → x i < x j

theorem bracket_unique (hx : StrictNodes x n) {i j : Int} (hi : 1 ≤ i ∧ i ≤ n - 1)
    (hj : 1 ≤ j ∧ j ≤ n - 1) (bi : Bracket x px i) (bj : Bracket x px j) : i = j := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · have : x (i + 1) ≤ x j := by
      rcases eq_or_lt_of_le (show i + 1 ≤ j by omega) with e | e
      · rw [e]
      · exact le_of_lt (hx _ _ (by omega) e (by omega))
    exact absurd (lt_of_lt_of_le bi.2 this) (not_lt.mpr bj.1)
  · have : x (j + 1) ≤ x i := by
      rcases eq_or_lt_of_le (show j + 1 ≤ i by omega) with e | e
      · rw [e]
      · exact le_of_lt (hx _ _ (by omega) e (by omega))
    exact absurd (lt_of_lt_of_le bj.2 this) (not_lt.mpr bi.1)

theorem bracket_exists (hn : 2 ≤ n) (h1 : x 1 ≤ px) (h2 : px < x n) :
    ∃ j, 1 ≤ j ∧ j ≤ n - 1 ∧ Bracket x px j := by
  have key : ∀ k : Nat, (k : Int) + 1 ≤ n - 1 → px < x (k + 2) →
      ∃ j : Int, 1 ≤ j ∧ j ≤ (k : Int) + 1 ∧ Bracket x px j := by
    intro k
    induction k with
    | zero => intro _ h; exact ⟨1, le_refl _, by simp, h1, by simpa using h⟩
    | succ k ih =>
      intro hle h
      by_cases hc : x ((k : Int) + 2) ≤ px
      · refine ⟨(k : Int) + 2, by omega, by push_cast; omega, hc, ?_⟩
        have e : (k : Int) + 2 + 1 = ((k + 1 : Nat) : Int) + 2 := by push_cast; omega
        rw [e]; exact h
      · obtain ⟨j, hj1, hj2, hb⟩ := ih (by push_cast at hle; omega) (lt_of_not_ge hc)
        exact ⟨j, hj1, by push_cast; omega, hb⟩
  obtain ⟨j, hj1, hj2, hb⟩ := key (n - 2).toNat (by omega) (by
    have : ((n - 2).toNat : Int) + 2 = n := by omega
    rw [this]; exact h2)
  exact ⟨j, hj1, by omega, hb⟩

theorem nodes_le (hx : StrictNodes x n) {i j : Int} (hi : 1 ≤ i) (hij : i ≤ j) (hj : j ≤ n) :
    x i ≤ x j := by
  rcases eq_or_lt_of_le hij with e | e
  · rw [e]
  · exact le_of_lt (hx i j hi e hj)

/-- Bisection from a valid bracket `[lo, hi]` containing the cell of `px` returns that cell. -/
theorem bisect_bracket (hx : StrictNodes x n) (j : Int) (hj : 1 ≤ j ∧ j ≤ n - 1)
    (bj : Bracket x px j) :
    ∀ lo hi seed, 1 ≤ lo → hi ≤ n - 1 → lo ≤ seed → seed ≤ hi → lo ≤ j → j ≤ hi →
      bisect x n px lo hi seed = j := by
  intro lo hi seed
  induction lo, hi, seed using bisect.induct x px with
  | case1 lo hi seed hb =>
    intro _ _ hs1 hs2 _ _
    rw [bisect, if_pos hb]
    exact bracket_unique x n px hx (by omega) hj hb bj
  | case2 lo hi seed hb h lo' hi' hgt =>
    intro hlo hhi hs1 hs2 hj1 hj2
    exfalso
    simp only [lo', hi', dite_eq_ite] at hgt
    split_ifs at hgt with hlt
    · -- j > seed
      have : seed < j := by
        by_contra hle
        have hle : j ≤ seed := by omega
        have hb' : ¬ px < x (seed + 1) := fun hp => hb ⟨le_of_lt hlt, hp⟩
        have : x (j + 1) ≤ x (seed + 1) := by
          rcases eq_or_lt_of_le (show j + 1 ≤ seed + 1 by omega) with e | e
          · rw [e]
          · exact le_of_lt (hx _ _ (by omega) e (by omega))
        exact hb' (lt_of_lt_of_le bj.2 this)
      omega
    · have : j < seed := by
        by_contra hle
        have hle : seed ≤ j := by omega
        have hxs : x seed ≤ x j := by
          rcases eq_or_lt_of_le hle with e | e
          · rw [e]
          · exact le_of_lt (hx _ _ (by omega) e (by omega))
        have hxs' : x seed ≤ px := le_trans hxs bj.1
        have hne : x seed = px := le_antisymm hxs' (not_lt.mp hlt)
        have : px < x (seed + 1) := by
          rw [← hne]; exact hx _ _ (by omega) (by omega) (by omega)
        exact hb ⟨hxs', this⟩
      omega
  | case3 lo hi seed hb h lo' hi' hle ih =>
    intro hlo hhi hs1 hs2 hj1 hj2
    rw [bisect, if_neg hb, dif_pos h]
    simp only [lo', hi', dite_eq_ite] at hle ih ⊢
    rw [if_neg hle]
    split_ifs at hle ih ⊢ with hlt
    · have : seed < j := by
        by_contra hle'
        have hle' : j ≤ seed := by omega
        have hb' : ¬ px < x (seed + 1) := fun hp => hb ⟨le_of_lt hlt, hp⟩
        have : x (j + 1) ≤ x (seed + 1) := by
          rcases eq_or_lt_of_le (show j + 1 ≤ seed + 1 by omega) with e | e
          · rw [e]
          · exact le_of_lt (hx _ _ (by omega) e (by omega))
        exact hb' (lt_of_lt_of_le bj.2 this)
      exact ih (by omega) hhi (by omega) (by omega) (by omega) hj2
    · have : j < seed := by
        by_contra hle'
        have hle' : seed ≤ j := by omega
        have hxs : x seed ≤ x j := by
          rcases eq_or_lt_of_le hle' with e | e
          · rw [e]
          · exact le_of_lt (hx _ _ (by omega) e (by omega))
        have hxs' : x seed ≤ px := le_trans hxs bj.1
        have hne : x seed = px := le_antisymm hxs' (not_lt.mp hlt)
        have : px < x (seed + 1) := by
          rw [← hne]; exact hx _ _ (by omega) (by omega) (by omega)
        exact hb ⟨hxs', this⟩
      exact ih hlo (by omega) (by omega) (by omega) hj1 (by omega)
  | case4 lo hi seed hb h =>
    intro _ _ hs1 hs2 _ _
    exact absurd ⟨hs1, hs2⟩ h

/-- Inside the grid, `find_parent_cell_bisection` returns the cell containing `px`, from any
seed. -/
theorem findCell_inside (hx : StrictNodes x n) (hn : 2 ≤ n) (h1 : x 1 ≤ px) (h2 : px < x n)
    (seed : Int) :
    let r := findCell x n px seed
    1 ≤ r ∧ r ≤ n - 1 ∧ Bracket x px r := by
  obtain ⟨j, hj1, hj2, bj⟩ := bracket_exists x n px hn h1 h2
  suffices findCell x n px seed = j by rw [this]; exact ⟨hj1, hj2, bj⟩
  unfold findCell
  simp only
  split_ifs with ha hb hc
  · simp only [decide_eq_true_eq] at ha
    exact bracket_unique x n px hx ⟨ha.1, ha.2.1⟩ ⟨hj1, hj2⟩ ha.2.2 bj
  · simp only [decide_eq_true_eq] at hb
    exact bracket_unique x n px hx ⟨hb.1, hb.2.1⟩ ⟨hj1, hj2⟩ hb.2.2 bj
  · simp only [decide_eq_true_eq] at hc
    exact bracket_unique x n px hx ⟨hc.1, hc.2.1⟩ ⟨hj1, hj2⟩ hc.2.2 bj
  · exact bisect_bracket x n px hx j ⟨hj1, hj2⟩ bj 1 (n - 1) _ le_rfl le_rfl
      (by unfold clampCell; omega) (by unfold clampCell; omega) hj1 hj2

/-- Below the first node the bisection returns the first cell. -/
theorem bisect_below (hx : StrictNodes x n) (hp : px < x 1) :
    ∀ lo hi seed, lo = 1 → hi ≤ n - 1 → lo ≤ seed → seed ≤ hi →
      bisect x n px lo hi seed = 1 := by
  intro lo hi seed
  have low : ∀ s, 1 ≤ s → s ≤ n → ¬ x s < px := fun s h1 h2 hs =>
    absurd (lt_of_lt_of_le hp (nodes_le x n hx le_rfl h1 h2)) (not_lt.mpr (le_of_lt hs))
  induction lo, hi, seed using bisect.induct x px with
  | case1 lo hi seed hb =>
    intro hlo _ hs1 hs2
    exact absurd (lt_of_le_of_lt hb.1 hp) (not_lt.mpr (nodes_le x n hx le_rfl (by omega) (by omega)))
  | case2 lo hi seed hb h lo' hi' hgt =>
    intro hlo hhi hs1 hs2
    rw [bisect, if_neg hb, dif_pos h]
    have hs := low seed (by omega) (by omega)
    simp only [lo', hi', dite_eq_ite, hs, if_false] at hgt ⊢
    rw [if_pos hgt]
    unfold clampCell; omega
  | case3 lo hi seed hb h lo' hi' hle ih =>
    intro hlo hhi hs1 hs2
    rw [bisect, if_neg hb, dif_pos h]
    have hs := low seed (by omega) (by omega)
    simp only [lo', hi', dite_eq_ite, hs, if_false] at hle ih ⊢
    rw [if_neg hle]
    exact ih hlo (by omega) (by omega) (by omega)
  | case4 lo hi seed hb h =>
    intro _ _ hs1 hs2
    exact absurd ⟨hs1, hs2⟩ h

/-- At or above the last node the bisection returns the last cell. -/
theorem bisect_above (hx : StrictNodes x n) (hn : 2 ≤ n) (hp : x n ≤ px) :
    ∀ lo hi seed, 1 ≤ lo → hi = n - 1 → lo ≤ seed → seed ≤ hi →
      bisect x n px lo hi seed = n - 1 := by
  intro lo hi seed
  have high : ∀ s, 1 ≤ s → s ≤ n - 1 → x s < px := fun s h1 h2 =>
    lt_of_lt_of_le (hx s n h1 (by omega) le_rfl) hp
  induction lo, hi, seed using bisect.induct x px with
  | case1 lo hi seed hb =>
    intro hlo hhi hs1 hs2
    exact absurd (lt_of_lt_of_le hb.2 (nodes_le x n hx (by omega) (by omega) le_rfl))
      (not_lt.mpr hp)
  | case2 lo hi seed hb h lo' hi' hgt =>
    intro hlo hhi hs1 hs2
    rw [bisect, if_neg hb, dif_pos h]
    have hs := high seed (by omega) (by omega)
    simp only [lo', hi', dite_eq_ite, hs, if_true] at hgt ⊢
    rw [if_pos hgt]
    unfold clampCell; omega
  | case3 lo hi seed hb h lo' hi' hle ih =>
    intro hlo hhi hs1 hs2
    rw [bisect, if_neg hb, dif_pos h]
    have hs := high seed (by omega) (by omega)
    simp only [lo', hi', dite_eq_ite, hs, if_true] at hle ih ⊢
    rw [if_neg hle]
    exact ih (by omega) hhi (by omega) (by omega)
  | case4 lo hi seed hb h =>
    intro _ _ hs1 hs2
    exact absurd ⟨hs1, hs2⟩ h

/-- Below the first node `find_parent_cell_bisection` returns cell 1, from any seed. -/
theorem findCell_below (hx : StrictNodes x n) (hn : 2 ≤ n) (hp : px < x 1) (seed : Int) :
    findCell x n px seed = 1 := by
  have nb : ∀ i, 1 ≤ i → i ≤ n - 1 → ¬ Bracket x px i := fun i h1 h2 hb =>
    absurd (lt_of_le_of_lt hb.1 hp) (not_lt.mpr (nodes_le x n hx le_rfl h1 (by omega)))
  unfold findCell
  simp only
  split_ifs with ha hb hc
  · simp only [decide_eq_true_eq] at ha; exact absurd ha.2.2 (nb _ ha.1 ha.2.1)
  · simp only [decide_eq_true_eq] at hb; exact absurd hb.2.2 (nb _ hb.1 hb.2.1)
  · simp only [decide_eq_true_eq] at hc; exact absurd hc.2.2 (nb _ hc.1 hc.2.1)
  · exact bisect_below x n px hx hp 1 (n - 1) _ rfl le_rfl
      (by unfold clampCell; omega) (by unfold clampCell; omega)

/-- At or above the last node `find_parent_cell_bisection` returns cell `n - 1`, from any
seed. -/
theorem findCell_above (hx : StrictNodes x n) (hn : 2 ≤ n) (hp : x n ≤ px) (seed : Int) :
    findCell x n px seed = n - 1 := by
  have nb : ∀ i, 1 ≤ i → i ≤ n - 1 → ¬ Bracket x px i := fun i h1 h2 hb =>
    absurd (lt_of_lt_of_le hb.2 (nodes_le x n hx (by omega) (by omega) le_rfl)) (not_lt.mpr hp)
  unfold findCell
  simp only
  split_ifs with ha hb hc
  · simp only [decide_eq_true_eq] at ha; exact absurd ha.2.2 (nb _ ha.1 ha.2.1)
  · simp only [decide_eq_true_eq] at hb; exact absurd hb.2.2 (nb _ hb.1 hb.2.1)
  · simp only [decide_eq_true_eq] at hc; exact absurd hc.2.2 (nb _ hc.1 hc.2.1)
  · exact bisect_above x n px hx hn hp 1 (n - 1) _ le_rfl rfl
      (by unfold clampCell; omega) (by unfold clampCell; omega)

end JustPIC.CellLookup
