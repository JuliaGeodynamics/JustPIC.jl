module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Marker-chain properties in exact arithmetic: the coloring of `move_particles!(::MarkerChain)`
(`src/MarkerChain/move.jl`), `smooth_slopes!` and the per-column fit of
`compute_topography_vertex!` (`src/MarkerChain/bilinear_MC.jl`), and the rank ownership rules
of `src/MarkerChain/halo.jl`.
-/
namespace JustPIC.MarkerChain

/-! ## Coloring of `move_particles!`

A marker in column `i` moves to a column within `m = max_jump` of `i`, so column `i` writes
only to columns `d` with `|d - i| ≤ m` (its own included). Columns launched together share
`i mod (2m + 1)`. -/

/-- Two columns of the same color never write to the same column. -/
theorem same_color_disjoint (m i i' d : ℤ) (hm : 0 ≤ m) (hc : (2 * m + 1) ∣ (i - i'))
    (hne : i ≠ i') (h1 : |d - i| ≤ m) (h2 : |d - i'| ≤ m) : False := by
  obtain ⟨k, hk⟩ := hc
  rw [abs_le] at h1 h2
  rcases lt_trichotomy k 0 with hk0 | hk0 | hk0
  · have : k ≤ -1 := by omega
    nlinarith
  · subst hk0; exact hne (by linarith)
  · have : 1 ≤ k := by omega
    nlinarith

/-- The launches `offset = 1, …, min(c, n)`, each over `i0 = 1, …, cld(n, c)` with
`i = c (i0 - 1) + offset`, visit every column `1 ≤ i ≤ n`. -/
theorem launches_cover (n c i : ℕ) (hc : 0 < c) (h1 : 1 ≤ i) (hn : i ≤ n) :
    ∃ i0 offset, 1 ≤ offset ∧ offset ≤ min c n ∧ 1 ≤ i0 ∧ i0 ≤ (n + c - 1) / c ∧
      i = c * (i0 - 1) + offset := by
  refine ⟨(i - 1) / c + 1, (i - 1) % c + 1, Nat.le_add_left 1 _, ?_, Nat.le_add_left 1 _, ?_, ?_⟩
  · have := Nat.mod_lt (i - 1) hc
    have := Nat.mod_le (i - 1) c
    omega
  · have hle : (i - 1) / c ≤ (n - 1) / c := Nat.div_le_div_right (by omega)
    have : (n + c - 1) / c = (n - 1) / c + 1 := by
      rw [show n + c - 1 = n - 1 + c * 1 by omega, Nat.add_mul_div_left _ _ hc]
    omega
  · have := Nat.div_add_mod (i - 1) c
    simp only [Nat.add_sub_cancel]
    omega

/-- Each column is visited once: the launch and position are determined by the column. -/
theorem launches_unique (c i0 i0' o o' : ℕ) (ho : 1 ≤ o ∧ o ≤ c) (ho' : 1 ≤ o' ∧ o' ≤ c)
    (h : c * (i0 - 1) + o = c * (i0' - 1) + o') (h0 : 1 ≤ i0) (h0' : 1 ≤ i0') :
    i0 = i0' ∧ o = o' := by
  have hc : 0 < c := by omega
  have e1 : (c * (i0 - 1) + (o - 1)) / c = i0 - 1 := by
    rw [Nat.mul_add_div hc, Nat.div_eq_of_lt (by omega)]; rfl
  have e2 : (c * (i0' - 1) + (o' - 1)) / c = i0' - 1 := by
    rw [Nat.mul_add_div hc, Nat.div_eq_of_lt (by omega)]; rfl
  have hsame : c * (i0 - 1) + (o - 1) = c * (i0' - 1) + (o' - 1) := by omega
  rw [hsame] at e1
  have hi : i0 = i0' := by omega
  subst hi
  omega

/-! ## `smooth_slopes!` -/

variable {K : Type*} [Field K]

/-- The update of an interior vertex with neighbor spacings `dl`, `dr`. -/
def smooth (xl x xr hl h hr : K) : K :=
  h + ((x - xl) * (hr - h) - (xr - x) * (h - hl)) / (2 * ((x - xl) + (xr - x)))

/-- It is the average of the vertex and the linear interpolant of its neighbors. -/
theorem smooth_eq_average [CharZero K] (xl x xr hl h hr : K) (hd : xr - xl ≠ 0) :
    smooth xl x xr hl h hr = (h + (hl + (x - xl) / (xr - xl) * (hr - hl))) / 2 := by
  unfold smooth
  have : (x - xl) + (xr - x) = xr - xl := by ring
  rw [this]
  field_simp
  ring

/-- Straight lines are left unchanged, on any grid. -/
theorem smooth_affine (a b xl x xr : K) :
    smooth xl x xr (a + b * xl) (a + b * x) (a + b * xr) = a + b * x := by
  unfold smooth
  have : (x - xl) * (a + b * xr - (a + b * x)) - (xr - x) * (a + b * x - (a + b * xl)) = 0 := by
    ring
  rw [this, zero_div, add_zero]

/-- On a uniform grid it is the 1-2-1 average. -/
theorem smooth_uniform [CharZero K] (x dx hl h hr : K) (hdx : dx ≠ 0) :
    smooth (x - dx) x (x + dx) hl h hr = (hl + 2 * h + hr) / 4 := by
  unfold smooth
  have : (x - (x - dx)) + ((x + dx) - x) = 2 * dx := by ring
  rw [this]
  field_simp
  ring

/-! ## Column fit of `compute_topography_vertex!`

`_fit_cell_height` fits `y = α + β d` by least squares to the markers of a column, with
`d = x - xq` the offset from the vertex `xq`, and returns the value at `d = 0`: `ymean - β dmean`
with `β = (Σ d y - Σ d · ymean) / (Σ d² - Σ d · dmean)`. -/

open Finset in
/-- If the markers lie on a line and the denominator is nonzero (two distinct x), the fit
returns the line's height at the vertex. -/
theorem fit_affine {ι : Type*} (s : Finset ι) (d : ι → K) (α β : K) (hn : (s.card : K) ≠ 0)
    (hden : (∑ k ∈ s, d k * d k) - (∑ k ∈ s, d k) * ((∑ k ∈ s, d k) / s.card) ≠ 0) :
    let sd := ∑ k ∈ s, d k
    let sy := ∑ k ∈ s, (α + β * d k)
    let sdd := ∑ k ∈ s, d k * d k
    let sdy := ∑ k ∈ s, d k * (α + β * d k)
    let dmean := sd / s.card
    let ymean := sy / s.card
    let slope := (sdy - sd * ymean) / (sdd - sd * dmean)
    ymean - slope * dmean = α := by
  intro sd sy sdd sdy dmean ymean slope
  have hsy : sy = s.card * α + β * sd := by
    simp only [sy, sd, sum_add_distrib, sum_const, nsmul_eq_mul, mul_sum]
  have hsdy : sdy = α * sd + β * sdd := by
    simp only [sdy, sd, sdd, mul_add, sum_add_distrib, mul_sum]
    congr 1 <;> apply sum_congr rfl <;> intro k _ <;> ring
  have hden' : sdd - sd * (sd / s.card) ≠ 0 := hden
  clear_value sd sy sdd sdy
  have hslope : slope = β := by
    simp only [slope, ymean, dmean, hsy, hsdy]
    rw [div_eq_iff hden']
    field_simp
    ring
  simp only [hslope, ymean, dmean, hsy]
  field_simp
  ring

/-! ## Ownership under an `ImplicitGlobalGrid` decomposition

Along a decomposed direction, `R` ranks hold `n ≥ 3` local cells each, and rank `r` starts at
global cell `r (n - 2) + 1` (an overlap of two cells). -/

/-- Global cells owned by rank `r` (`_owned_cells`): all local cells except the shared one on
each side that has a neighbor. -/
def ownedLo (n r : ℕ) : ℕ := r * (n - 2) + if r = 0 then 1 else 2
def ownedHi (R n r : ℕ) : ℕ := r * (n - 2) + if r = R - 1 then n else n - 1

/-- Every global cell `1 ≤ g ≤ R (n - 2) + 2` is owned by exactly one rank. -/
theorem owned_partition (R n g : ℕ) (hR : 0 < R) (hn : 3 ≤ n) (hg1 : 1 ≤ g)
    (hg : g ≤ R * (n - 2) + 2) :
    (∃ r < R, ownedLo n r ≤ g ∧ g ≤ ownedHi R n r) ∧
      ∀ r < R, ∀ s < R, ownedLo n r ≤ g → g ≤ ownedHi R n r →
        ownedLo n s ≤ g → g ≤ ownedHi R n s → r = s := by
  unfold ownedLo ownedHi
  constructor
  · -- by induction over the ranks: the first `r + 1` ranks own cells `1 … ownedHi r`
    have key : ∀ r < R, g ≤ (r + 1) * (n - 2) + 1 + (if r = R - 1 then 1 else 0) →
        ∃ s < R, s * (n - 2) + (if s = 0 then 1 else 2) ≤ g ∧
          g ≤ s * (n - 2) + if s = R - 1 then n else n - 1 := by
      intro r
      induction r with
      | zero =>
        intro hr hgr
        refine ⟨0, hR, by simp; omega, ?_⟩
        split_ifs at hgr ⊢ <;> simp at * <;> omega
      | succ r ih =>
        intro hr hgr
        by_cases hlow : g ≤ (r + 1) * (n - 2) + 1
        · exact ih (by omega) (by split_ifs <;> omega)
        · refine ⟨r + 1, hr, ?_, ?_⟩
          · simp only [Nat.add_one_ne_zero, ite_false]
            have : (r + 1) * (n - 2) = r * (n - 2) + (n - 2) := by ring
            nlinarith
          · have : (r + 1 + 1) * (n - 2) = (r + 1) * (n - 2) + (n - 2) := by ring
            split_ifs at hgr ⊢ <;> omega
    exact key (R - 1) (by omega) (by
      have : (R - 1 + 1) * (n - 2) = R * (n - 2) := by rw [Nat.sub_add_cancel hR]
      simp only [ite_true]; omega)
  · intro r hr s hs hlr hhr hls hhs
    by_contra hne
    -- the lower-ranked owner ends before the higher-ranked one starts
    wlog hlt : r < s generalizing r s
    · exact this s hs r hr hls hhs hlr hhr (Ne.symm hne) (by omega)
    have hmul : (r + 1) * (n - 2) ≤ s * (n - 2) := Nat.mul_le_mul_right _ hlt
    have : (r + 1) * (n - 2) = r * (n - 2) + (n - 2) := by ring
    have hr' : r ≠ R - 1 := by omega
    have hs0 : s ≠ 0 := by omega
    simp only [hr', hs0, ite_false] at hhr hls
    omega

/-- The y-slabs of `_reduce_chain_positions_y!` leave no gap: with `n` local cells, rank `r`
owns the vertices from local index `2` (global `r (n - 2) + 2`) to local index `n` (global
`r (n - 2) + n`), and the top of one slab is the bottom of the next. -/
theorem slabs_meet (n r : ℕ) (hn : 2 ≤ n) : r * (n - 2) + n = (r + 1) * (n - 2) + 2 := by
  have : (r + 1) * (n - 2) = r * (n - 2) + (n - 2) := by ring
  omega

end JustPIC.MarkerChain
