module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import JustPIC.VelocityDivergence

@[expose] public section

/-!
MQS on refined grids (`MQS_walls.jl`): the fluxes through the cell faces are reconstructed on an
index grid with unit spacing, and the velocity is the flux over the local widths of the other axes.

Between two cell centers with the cell widths `h0` and `h1`, the distance `d` to the lower center
and the index coordinate `a ∈ [0, 1]` satisfy `d = h0 a + (h1 - h0) a² / 2`.
-/
namespace JustPIC.Velocity

open Real

/-- Local width at the distance `d` from the lower center. -/
noncomputable def mapWidth (h0 h1 d : ℝ) : ℝ := √(h0 ^ 2 + 2 * (h1 - h0) * d)

/-- `a` in `index_position`. -/
noncomputable def mapIndex (h0 h1 d : ℝ) : ℝ := 2 * d / (h0 + mapWidth h0 h1 d)

/-- Distance between the two centers. -/
noncomputable def centerDistance (h0 h1 : ℝ) : ℝ := (h0 + h1) / 2

/-- The argument of the square root is positive between the centers. -/
theorem mapWidth_arg_pos (h0 h1 d : ℝ) (p0 : 0 < h0) (p1 : 0 < h1) (l : 0 ≤ d)
    (u : d ≤ centerDistance h0 h1) : 0 < h0 ^ 2 + 2 * (h1 - h0) * d := by
  unfold centerDistance at u
  rcases le_total h0 h1 with h | h
  · nlinarith [mul_nonneg (sub_nonneg.mpr h) l, pow_pos p0 2]
  · nlinarith [mul_le_mul_of_nonneg_left u (sub_nonneg.mpr h), pow_pos p1 2]

/-- `index_position` solves the quadratic equation of the map. -/
theorem mapIndex_solves (h0 h1 d : ℝ) (p0 : 0 < h0) (q : 0 < h0 ^ 2 + 2 * (h1 - h0) * d) :
    h0 * mapIndex h0 h1 d + (h1 - h0) * mapIndex h0 h1 d ^ 2 / 2 = d := by
  have s := sq_sqrt q.le
  have r : 0 < √(h0 ^ 2 + 2 * (h1 - h0) * d) := sqrt_pos.mpr q
  simp only [mapIndex, mapWidth]
  set w := √(h0 ^ 2 + 2 * (h1 - h0) * d)
  have : h0 + w ≠ 0 := by positivity
  field_simp
  linear_combination (-d) * s

/-- The local width interpolates the cell widths linearly in the index coordinate. -/
theorem mapWidth_lerp (h0 h1 d : ℝ) (p0 : 0 < h0) (q : 0 < h0 ^ 2 + 2 * (h1 - h0) * d) :
    mapWidth h0 h1 d = lerp (mapIndex h0 h1 d) h0 h1 := by
  have s := sq_sqrt q.le
  have r : 0 < √(h0 ^ 2 + 2 * (h1 - h0) * d) := sqrt_pos.mpr q
  simp only [mapIndex, mapWidth, lerp]
  set w := √(h0 ^ 2 + 2 * (h1 - h0) * d)
  have : h0 + w ≠ 0 := by positivity
  field_simp
  linear_combination s

/-- The map takes cell centers to cell centers. -/
theorem mapIndex_centers (h0 h1 : ℝ) (p0 : 0 < h0) (p1 : 0 < h1) :
    mapIndex h0 h1 0 = 0 ∧ mapIndex h0 h1 (centerDistance h0 h1) = 1 := by
  constructor
  · simp [mapIndex]
  · have : h0 ^ 2 + 2 * (h1 - h0) * ((h0 + h1) / 2) = h1 ^ 2 := by ring
    simp only [mapIndex, mapWidth, centerDistance, this, sqrt_sq p1.le]
    have : h0 + h1 ≠ 0 := by positivity
    field_simp

/-- The index coordinate grows by one over the local width per unit length. -/
theorem mapIndex_deriv (h0 h1 d : ℝ) (p0 : 0 < h0) (q : 0 < h0 ^ 2 + 2 * (h1 - h0) * d) :
    HasDerivAt (mapIndex h0 h1) (1 / mapWidth h0 h1 d) d := by
  have s := sq_sqrt q.le
  have r : 0 < √(h0 ^ 2 + 2 * (h1 - h0) * d) := sqrt_pos.mpr q
  have inner : HasDerivAt (fun d => h0 ^ 2 + 2 * (h1 - h0) * d) (2 * (h1 - h0)) d := by
    simpa using ((hasDerivAt_id d).const_mul (2 * (h1 - h0))).const_add (h0 ^ 2)
  have root := inner.sqrt q.ne'
  have num : HasDerivAt (fun d : ℝ => 2 * d) 2 d := by simpa using (hasDerivAt_id d).const_mul 2
  have ne : h0 + √(h0 ^ 2 + 2 * (h1 - h0) * d) ≠ 0 := by positivity
  have := num.div (root.const_add h0) ne
  simp only [mapWidth]
  refine this.congr_deriv ?_
  set w := √(h0 ^ 2 + 2 * (h1 - h0) * d)
  have : w ≠ 0 := r.ne'
  field_simp
  linear_combination s

/-! ## The spline in index coordinates -/

/-- Between two centers, the spline of fluxes on the index grid is one quadratic on both sides of
the velocity node. -/
theorem line_index (V : Int → ℝ) (a : ℝ) (l : 0 < a) (u : a < 1) :
    line (fun k => (k : ℝ)) V a =
      (V 0 + V 1) / 2 + (V 1 - V 0) * a + (V 2 - 2 * V 1 + V 0) / 2 * a ^ 2 := by
  by_cases h : a < 1 / 2
  · have c : a * ((2 : Int) - (0 : Int) : ℝ) < (1 : Int) - (0 : Int) := by push_cast; linarith
    have c' : ¬ (1 / 2 + a * ((2 : Int) - (0 : Int) : ℝ) / (2 * ((1 : Int) - (0 : Int))) < 1 / 2) := by
      push_cast; linarith
    simp only [line, c, ite_true, edge, c', ite_false, secondDifference, lerp]
    push_cast; ring
  · have c : ¬ a * ((2 : Int) - (0 : Int) : ℝ) < (1 : Int) - (0 : Int) := by push_cast; linarith
    have c' : (a * ((2 : Int) - (0 : Int) : ℝ) - ((1 : Int) - (0 : Int))) /
        (2 * ((2 : Int) - (1 : Int))) < 1 / 2 := by push_cast; linarith
    simp only [line, c, ite_false, edge, c', ite_true, secondDifference, lerp]
    push_cast; ring

/-- Its derivative interpolates the flux differences of the two cells. -/
theorem line_deriv (V : Int → ℝ) (a : ℝ) (l : 0 < a) (u : a < 1) :
    HasDerivAt (line (fun k => (k : ℝ)) V) (lerp a (V 1 - V 0) (V 2 - V 1)) a := by
  have e : line (fun k => (k : ℝ)) V =ᶠ[nhds a] fun a =>
      (V 0 + V 1) / 2 + (V 1 - V 0) * a + (V 2 - 2 * V 1 + V 0) / 2 * a ^ 2 := by
    filter_upwards [Ioo_mem_nhds l u] with b hb
    exact line_index V b hb.1 hb.2
  have h1 := (hasDerivAt_id a).const_mul (V 1 - V 0)
  have h2 := (hasDerivAt_pow 2 a).const_mul ((V 2 - 2 * V 1 + V 0) / 2)
  have h := (h1.const_add ((V 0 + V 1) / 2)).add h2
  refine (h.congr_of_eventuallyEq e).congr_deriv ?_
  simp only [lerp]; norm_num; ring

/-! ## Divergence -/

/-- Velocity at the distances `x, y` from a cell center in 2D: flux over the local width. `U i j`
and `V i j` are the fluxes through the left and lower faces of cell `(i, j)`. -/
noncomputable def mappedU (hx0 hx1 hy0 hy1 : ℝ) (U : Int → Int → ℝ) (x y : ℝ) : ℝ :=
  lerp (mapIndex hy0 hy1 y) (line (fun k => (k : ℝ)) (U · 0) (mapIndex hx0 hx1 x))
    (line (fun k => (k : ℝ)) (U · 1) (mapIndex hx0 hx1 x)) / mapWidth hy0 hy1 y

/-- A point strictly between the centers. -/
structure Between (h0 h1 x : ℝ) : Prop where
  p0 : 0 < h0
  root : 0 < h0 ^ 2 + 2 * (h1 - h0) * x
  lower : 0 < mapIndex h0 h1 x
  upper : mapIndex h0 h1 x < 1

/-- Every point strictly between the centers qualifies, for any positive widths. -/
theorem between_centers (h0 h1 x : ℝ) (p0 : 0 < h0) (p1 : 0 < h1) (l : 0 < x)
    (u : x < centerDistance h0 h1) : Between h0 h1 x := by
  have q := mapWidth_arg_pos h0 h1 x p0 p1 l.le u.le
  have r : 0 < mapWidth h0 h1 x := sqrt_pos.mpr q
  refine ⟨p0, q, by unfold mapIndex; positivity, ?_⟩
  unfold centerDistance at u
  rw [mapIndex, div_lt_one (by positivity)]
  have : 2 * x - h0 < mapWidth h0 h1 x := by
    refine lt_sqrt_of_sq_lt ?_
    nlinarith
  linarith

theorem mappedU_deriv (hx0 hx1 hy0 hy1 : ℝ) (U : Int → Int → ℝ) (x y : ℝ)
    (bx : Between hx0 hx1 x) :
    HasDerivAt (fun x => mappedU hx0 hx1 hy0 hy1 U x y)
      (lerp (mapIndex hy0 hy1 y)
        (lerp (mapIndex hx0 hx1 x) (U 1 0 - U 0 0) (U 2 0 - U 1 0))
        (lerp (mapIndex hx0 hx1 x) (U 1 1 - U 0 1) (U 2 1 - U 1 1)) /
          (mapWidth hx0 hx1 x * mapWidth hy0 hy1 y)) x := by
  have m := mapIndex_deriv hx0 hx1 x bx.p0 bx.root
  have c0 := (line_deriv (U · 0) _ bx.lower bx.upper).comp x m
  have c1 := (line_deriv (U · 1) _ bx.lower bx.upper).comp x m
  have := (((c1.const_mul (mapIndex hy0 hy1 y)).add
    ((c0.const_mul (-mapIndex hy0 hy1 y)).add c0)).div_const (mapWidth hy0 hy1 y))
  refine this.congr_deriv ?_
  simp only [lerp]
  ring

/-- In 2D, the sum of the two normal strain rates is zero for cells of any widths if the fluxes of
every cell balance. -/
theorem mapped_divergence2 (hx0 hx1 hy0 hy1 : ℝ) (U V : Int → Int → ℝ) (x y : ℝ)
    (bx : Between hx0 hx1 x) (bY : Between hy0 hy1 y)
    (free : ∀ i j, (U (i + 1) j - U i j) + (V i (j + 1) - V i j) = 0) :
    ∃ Dx Dy, HasDerivAt (fun x => mappedU hx0 hx1 hy0 hy1 U x y) Dx x ∧
      HasDerivAt (fun y => mappedU hy0 hy1 hx0 hx1 (fun j i => V i j) y x) Dy y ∧ Dx + Dy = 0 := by
  refine ⟨_, _, mappedU_deriv hx0 hx1 hy0 hy1 U x y bx,
    mappedU_deriv hy0 hy1 hx0 hx1 (fun j i => V i j) y x bY, ?_⟩
  have f00 := free 0 0; have f10 := free 1 0; have f01 := free 0 1; have f11 := free 1 1
  norm_num at f00 f10 f01 f11
  rw [mul_comm (mapWidth hy0 hy1 y), ← add_div, div_eq_zero_iff]
  left
  simp only [lerp]
  set a := mapIndex hx0 hx1 x
  set b := mapIndex hy0 hy1 y
  linear_combination (1 - a) * (1 - b) * f00 + a * (1 - b) * f10 + (1 - a) * b * f01 + a * b * f11

/-- In 3D the flux also varies along a second transverse axis. -/
noncomputable def mappedU3 (hx0 hx1 hy0 hy1 hz0 hz1 : ℝ) (U : Int → Int → Int → ℝ) (x y z : ℝ) : ℝ :=
  lerp (mapIndex hz0 hz1 z) (mappedU hx0 hx1 hy0 hy1 (U · · 0) x y)
    (mappedU hx0 hx1 hy0 hy1 (U · · 1) x y) / mapWidth hz0 hz1 z

theorem mappedU3_deriv (hx0 hx1 hy0 hy1 hz0 hz1 : ℝ) (U : Int → Int → Int → ℝ) (x y z : ℝ)
    (bx : Between hx0 hx1 x) :
    HasDerivAt (fun x => mappedU3 hx0 hx1 hy0 hy1 hz0 hz1 U x y z)
      (lerp (mapIndex hz0 hz1 z)
        (lerp (mapIndex hy0 hy1 y)
          (lerp (mapIndex hx0 hx1 x) (U 1 0 0 - U 0 0 0) (U 2 0 0 - U 1 0 0))
          (lerp (mapIndex hx0 hx1 x) (U 1 1 0 - U 0 1 0) (U 2 1 0 - U 1 1 0)))
        (lerp (mapIndex hy0 hy1 y)
          (lerp (mapIndex hx0 hx1 x) (U 1 0 1 - U 0 0 1) (U 2 0 1 - U 1 0 1))
          (lerp (mapIndex hx0 hx1 x) (U 1 1 1 - U 0 1 1) (U 2 1 1 - U 1 1 1))) /
        (mapWidth hx0 hx1 x * mapWidth hy0 hy1 y * mapWidth hz0 hz1 z)) x := by
  have c0 := mappedU_deriv hx0 hx1 hy0 hy1 (U · · 0) x y bx
  have c1 := mappedU_deriv hx0 hx1 hy0 hy1 (U · · 1) x y bx
  have := (((c1.const_mul (mapIndex hz0 hz1 z)).add
    ((c0.const_mul (-mapIndex hz0 hz1 z)).add c0)).div_const (mapWidth hz0 hz1 z))
  refine this.congr_deriv ?_
  simp only [lerp]
  ring

theorem mapped_divergence3 (hx0 hx1 hy0 hy1 hz0 hz1 : ℝ) (U V W : Int → Int → Int → ℝ)
    (x y z : ℝ) (bx : Between hx0 hx1 x) (bY : Between hy0 hy1 y) (bz : Between hz0 hz1 z)
    (free : ∀ i j k, (U (i + 1) j k - U i j k) + (V i (j + 1) k - V i j k) +
      (W i j (k + 1) - W i j k) = 0) :
    ∃ Dx Dy Dz, HasDerivAt (fun x => mappedU3 hx0 hx1 hy0 hy1 hz0 hz1 U x y z) Dx x ∧
      HasDerivAt (fun y => mappedU3 hy0 hy1 hx0 hx1 hz0 hz1 (fun j i k => V i j k) y x z) Dy y ∧
      HasDerivAt (fun z => mappedU3 hz0 hz1 hx0 hx1 hy0 hy1 (fun k i j => W i j k) z x y) Dz z ∧
      Dx + Dy + Dz = 0 := by
  refine ⟨_, _, _, mappedU3_deriv hx0 hx1 hy0 hy1 hz0 hz1 U x y z bx,
    mappedU3_deriv hy0 hy1 hx0 hx1 hz0 hz1 (fun j i k => V i j k) y x z bY,
    mappedU3_deriv hz0 hz1 hx0 hx1 hy0 hy1 (fun k i j => W i j k) z x y bz, ?_⟩
  have f000 := free 0 0 0; have f100 := free 1 0 0; have f010 := free 0 1 0
  have f110 := free 1 1 0; have f001 := free 0 0 1; have f101 := free 1 0 1
  have f011 := free 0 1 1; have f111 := free 1 1 1
  norm_num at f000 f100 f010 f110 f001 f101 f011 f111
  set p := mapWidth hx0 hx1 x
  set q := mapWidth hy0 hy1 y
  set r := mapWidth hz0 hz1 z
  rw [show q * p * r = p * q * r by ring, show r * p * q = p * q * r by ring, ← add_div,
    ← add_div, div_eq_zero_iff]
  left
  simp only [lerp]
  set a := mapIndex hx0 hx1 x
  set b := mapIndex hy0 hy1 y
  set c := mapIndex hz0 hz1 z
  linear_combination (1 - a) * (1 - b) * (1 - c) * f000 + a * (1 - b) * (1 - c) * f100 +
    (1 - a) * b * (1 - c) * f010 + a * b * (1 - c) * f110 + (1 - a) * (1 - b) * c * f001 +
    a * (1 - b) * c * f101 + (1 - a) * b * c * f011 + a * b * c * f111

/-- A uniform velocity `v` is reproduced: its fluxes are `v` times the cell widths. -/
theorem mapped_uniform (hx0 hx1 hy0 hy1 v : ℝ) (x y : ℝ) (p0 : 0 < hy0)
    (q : 0 < hy0 ^ 2 + 2 * (hy1 - hy0) * y) :
    mappedU hx0 hx1 hy0 hy1 (fun _ j => v * if j = 0 then hy0 else hy1) x y = v := by
  have w : mapWidth hy0 hy1 y ≠ 0 := (sqrt_pos.mpr q).ne'
  have c (u : ℝ) (a : ℝ) : line (fun k => (k : ℝ)) (fun _ => u) a = u := by
    simp [line, edge, secondDifference, lerp]
    intro _; ring
  simp only [mappedU, c]
  rw [div_eq_iff w, mapWidth_lerp hy0 hy1 y p0 q]
  simp only [lerp]; norm_num; ring

end JustPIC.Velocity
