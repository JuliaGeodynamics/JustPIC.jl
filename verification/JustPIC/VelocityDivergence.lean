module

public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.NormNum
public import JustPIC.VelocityModel

@[expose] public section

/-!
Strain rates and divergence of the velocity reconstructions.

Every reconstruction is at most quadratic along each axis, piecewise. The centered difference of a
quadratic equals its derivative for every step `e ≠ 0`, so the theorems state derivatives as
centered differences whose two points lie in the same piece.
-/
namespace JustPIC.Velocity

set_option linter.unusedSectionVars false

variable {K : Type*} [Field K]

def centered (f : K → K) (a e : K) : K := (f (a + e) - f (a - e)) / (2 * e)

/-! ## LinP and MQS share one form -/

/-- Edge of LinP: `lerp` plus `|t - 1/2| / 6` times the second difference. -/
def linPEdge (up : Bool) (x : Int → K) (t vm v0 v1 v2 : K) : K :=
  lerp t v0 v1 +
    if up then (t - 1 / 2) / 6 * secondDifference (x 0) (x 1) (x 2) v0 v1 v2
    else (1 / 2 - t) / 6 * secondDifference (x (-1)) (x 0) (x 1) vm v0 v1

def linP2 (c : Nat) (up : Bool) (x : Int → K) (G : Int → Int → K) (t1 t2 : K) : K :=
  if c = 1 then
    lerp t2 (linPEdge up x t1 (G (-1) 0) (G 0 0) (G 1 0) (G 2 0))
      (linPEdge up x t1 (G (-1) 1) (G 0 1) (G 1 1) (G 2 1))
  else
    lerp t1 (linPEdge up x t2 (G 0 (-1)) (G 0 0) (G 0 1) (G 0 2))
      (linPEdge up x t2 (G 1 (-1)) (G 1 0) (G 1 1) (G 1 2))

def linP3 (c : Nat) (up : Bool) (x : Int → K) (G : Int → Int → Int → K) (t1 t2 t3 : K) : K :=
  if c = 3 then
    lerp t2 (linP2 2 up x (fun a b => G a 0 b) t1 t3) (linP2 2 up x (fun a b => G a 1 b) t1 t3)
  else
    lerp t3 (linP2 c up x (fun a b => G a b 0) t1 t2) (linP2 c up x (fun a b => G a b 1) t1 t2)

set_option maxHeartbeats 4000000 in
/-- In 2D, LinP defined from the pressure nodes is the corrected linear interpolation, on any
grid. -/
theorem linP_corrected2 [CharZero K] (c : Nat) (hc : c = 1 ∨ c = 2) (up : Bool) (X : Axes K)
    (h1 : X c 1 - X c (-1) ≠ 0) (h2 : X c 2 - X c 0 ≠ 0) (F : List Int → K) (t1 t2 : K) :
    linP 2 c up X F [t1, t2] = linP2 c up (X c) (fun a b => F [a, b]) t1 t2 := by
  rcases hc with rfl | rfl <;> cases up <;>
    simp [linP, linear, corners, pressure, pressureValues, pressureCoords, node, augment,
      tripleRows, swap, lerpJ, interpolate, vertexIndex, lerp, linP2, linPEdge,
      secondDifference] at h1 h2 ⊢ <;>
    field_simp <;> ring

set_option maxHeartbeats 16000000 in
/-- The same in 3D. -/
theorem linP_corrected3 [CharZero K] (c : Nat) (hc : c = 1 ∨ c = 2 ∨ c = 3) (up : Bool)
    (X : Axes K) (h1 : X c 1 - X c (-1) ≠ 0) (h2 : X c 2 - X c 0 ≠ 0) (F : List Int → K)
    (t1 t2 t3 : K) :
    linP 3 c up X F [t1, t2, t3] = linP3 c up (X c) (fun a b d => F [a, b, d]) t1 t2 t3 := by
  rcases hc with rfl | rfl | rfl <;> cases up <;>
    simp [linP, linear, corners, pressure, pressureValues, pressureCoords, node, augment,
      tripleRows, swap, lerpJ, interpolate, vertexIndex, lerp, linP3, linP2, linPEdge,
      secondDifference] at h1 h2 ⊢ <;>
    field_simp <;> ring

section Ordered

variable [LinearOrder K] [IsStrictOrderedRing K]

/-! ## Strain rate of MQS along a component's axis

The natural unit is the interval between two neighboring pressure nodes (cell centers), with the
velocity node `x 1` inside. `a` is the normalized position in that interval. It is also the weight
with which the other components interpolate across their own axes. -/

/-- The MQS edges on the two sides of the velocity node `x 1`, as a function of `a`. -/
def line (x : Int → K) (V : Int → K) (a : K) : K :=
  if a * (x 2 - x 0) < x 1 - x 0 then
    edge x (1 / 2 + a * (x 2 - x 0) / (2 * (x 1 - x 0))) (V (-1)) (V 0) (V 1) (V 2)
  else
    edge (fun k => x (k + 1)) ((a * (x 2 - x 0) - (x 1 - x 0)) / (2 * (x 2 - x 1)))
      (V 0) (V 1) (V 2) (V 3)

/-- Strain rate of the cell between the nodes `k` and `k + 1`. -/
def cellStrain (x V : Int → K) (k : Int) : K := (V (k + 1) - V k) / (x (k + 1) - x k)

/-- Derivative of `line` with respect to the coordinate. -/
def lineStrain (x V : Int → K) (a e : K) : K := centered (line x V) a e / ((x 2 - x 0) / 2)

/-- Between a pressure node and the velocity node, the MQS strain rate interpolates the cell
values with the weight `a` times the ratio of the two cell widths. -/
theorem lineStrain_lower (x V : Int → K) (a e : K) (h0 : x 0 < x 1) (h1 : x 1 < x 2) (he : e ≠ 0)
    (l1 : 0 ≤ a - e) (l2 : 0 ≤ a + e) (u1 : (a - e) * (x 2 - x 0) < x 1 - x 0)
    (u2 : (a + e) * (x 2 - x 0) < x 1 - x 0) :
    lineStrain x V a e =
      lerp (a * ((x 2 - x 1) / (x 1 - x 0))) (cellStrain x V 0) (cellStrain x V 1) := by
  have p0 : 0 < x 1 - x 0 := by linarith
  have p1 : 0 < x 2 - x 1 := by linarith
  have p2 : 0 < x 2 - x 0 := by linarith
  have q (b : K) (hb : 0 ≤ b) : ¬ (1 / 2 + b * (x 2 - x 0) / (2 * (x 1 - x 0)) < 1 / 2) := by
    have : 0 ≤ b * (x 2 - x 0) / (2 * (x 1 - x 0)) :=
      div_nonneg (mul_nonneg hb p2.le) (by linarith)
    linarith
  simp only [lineStrain, centered, line, u1, u2, ite_true, edge, q _ l1, q _ l2, ite_false,
    secondDifference, lerp, cellStrain]
  norm_num
  have := p0.ne'; have := p1.ne'; have := p2.ne'
  field_simp
  ring

theorem lineStrain_upper (x V : Int → K) (a e : K) (h0 : x 0 < x 1) (h1 : x 1 < x 2) (he : e ≠ 0)
    (l1 : x 1 - x 0 ≤ (a - e) * (x 2 - x 0)) (l2 : x 1 - x 0 ≤ (a + e) * (x 2 - x 0))
    (u1 : a - e < 1) (u2 : a + e < 1) :
    lineStrain x V a e =
      lerp ((1 - a) * ((x 1 - x 0) / (x 2 - x 1))) (cellStrain x V 1) (cellStrain x V 0) := by
  have p0 : 0 < x 1 - x 0 := by linarith
  have p1 : 0 < x 2 - x 1 := by linarith
  have p2 : 0 < x 2 - x 0 := by linarith
  have q (b : K) (hb : b < 1) : (b * (x 2 - x 0) - (x 1 - x 0)) / (2 * (x 2 - x 1)) < 1 / 2 := by
    rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
    nlinarith
  simp only [lineStrain, centered, line, not_lt.mpr l1, not_lt.mpr l2, ite_false, edge, q _ u1,
    q _ u2, ite_true, secondDifference, lerp, cellStrain]
  norm_num
  have := p0.ne'; have := p1.ne'; have := p2.ne'
  field_simp
  ring

/-- Where the two cells have equal widths, the MQS strain rate is the linear interpolation between
the pressure nodes. -/
theorem lineStrain_uniform (x V : Int → K) (a e : K) (h0 : x 0 < x 1) (hx : x 2 - x 1 = x 1 - x 0)
    (he : e ≠ 0) (side : (0 ≤ a - e ∧ 0 ≤ a + e ∧ a - e < 1 / 2 ∧ a + e < 1 / 2) ∨
      (1 / 2 ≤ a - e ∧ 1 / 2 ≤ a + e ∧ a - e < 1 ∧ a + e < 1)) :
    lineStrain x V a e = lerp a (cellStrain x V 0) (cellStrain x V 1) := by
  have p0 : 0 < x 1 - x 0 := by linarith
  have p2 : x 2 - x 0 = 2 * (x 1 - x 0) := by linarith
  rcases side with ⟨l1, l2, u1, u2⟩ | ⟨l1, l2, u1, u2⟩
  · rw [lineStrain_lower x V a e h0 (by linarith) he l1 l2 (by rw [p2]; nlinarith)
      (by rw [p2]; nlinarith), hx, div_self p0.ne', mul_one]
  · rw [lineStrain_upper x V a e h0 (by linarith) he (by rw [p2]; nlinarith)
      (by rw [p2]; nlinarith) u1 u2, hx, div_self p0.ne', mul_one]
    simp only [lerp]; ring

/-! ## Divergence of MQS -/

/-- `mqs2` on either side of a velocity node is `line` along the axis and `lerp` across it. -/
theorem mqs2_line (x : Int → K) (G : Int → Int → K) (a b : K) :
    lerp b (line x (fun i => G i 0) a) (line x (fun i => G i 1) a) =
      if a * (x 2 - x 0) < x 1 - x 0 then
        mqs2 1 x G (1 / 2 + a * (x 2 - x 0) / (2 * (x 1 - x 0))) b
      else mqs2 1 (fun k => x (k + 1)) (fun i j => G (i + 1) j)
        ((a * (x 2 - x 0) - (x 1 - x 0)) / (2 * (x 2 - x 1))) b := by
  simp only [line, mqs2, ite_true]
  split <;> norm_num

/-- Points `a ± e` on the same side of the velocity node of a uniform grid. -/
def SameSide (a e : K) : Prop :=
  (0 ≤ a - e ∧ 0 ≤ a + e ∧ a - e < 1 / 2 ∧ a + e < 1 / 2) ∨
    (1 / 2 ≤ a - e ∧ 1 / 2 ≤ a + e ∧ a - e < 1 ∧ a + e < 1)

/-- 2D divergence at `(a, b)` between four pressure nodes. `U i j` and `V i j` are the velocity
nodes on the left and lower faces of cell `(i, j)`. -/
def divergence2 (x y : Int → K) (U V : Int → Int → K) (a b e : K) : K :=
  centered (fun a => lerp b (line x (U · 0) a) (line x (U · 1) a)) a e / ((x 2 - x 0) / 2) +
    centered (fun b => lerp a (line y (V 0 ·) b) (line y (V 1 ·) b)) b e / ((y 2 - y 0) / 2)

/-- Discrete divergence of cell `(i, j)`. -/
def cellDivergence2 (x y : Int → K) (U V : Int → Int → K) (i j : Int) : K :=
  cellStrain x (U · j) i + cellStrain y (V i ·) j

theorem divergence2_strain (x y : Int → K) (U V : Int → Int → K) (a b e : K) :
    divergence2 x y U V a b e =
      lerp b (lineStrain x (U · 0) a e) (lineStrain x (U · 1) a e) +
        lerp a (lineStrain y (V 0 ·) b e) (lineStrain y (V 1 ·) b e) := by
  simp only [divergence2, lineStrain, centered, lerp]; ring

/-- On a uniform grid the divergence of MQS is the bilinear interpolation of the discrete
divergence of the cells. -/
theorem mqs_divergence2 (x y : Int → K) (U V : Int → Int → K) (a b e : K)
    (hx0 : x 0 < x 1) (hx : x 2 - x 1 = x 1 - x 0) (hy0 : y 0 < y 1) (hy : y 2 - y 1 = y 1 - y 0)
    (he : e ≠ 0) (ha : SameSide a e) (hb : SameSide b e) :
    divergence2 x y U V a b e =
      lerp b (lerp a (cellDivergence2 x y U V 0 0) (cellDivergence2 x y U V 1 0))
        (lerp a (cellDivergence2 x y U V 0 1) (cellDivergence2 x y U V 1 1)) := by
  rw [divergence2_strain, lineStrain_uniform x _ a e hx0 hx he ha,
    lineStrain_uniform x _ a e hx0 hx he ha, lineStrain_uniform y _ b e hy0 hy he hb,
    lineStrain_uniform y _ b e hy0 hy he hb]
  simp only [cellDivergence2, lerp]; ring

/-- 3D strain rate of a component at `(a, b, c)`, with `a` along its axis. -/
def strain3 (x : Int → K) (U : Int → Int → Int → K) (a b c e : K) : K :=
  centered (fun a => lerp c (lerp b (line x (U · 0 0) a) (line x (U · 1 0) a))
    (lerp b (line x (U · 0 1) a) (line x (U · 1 1) a))) a e / ((x 2 - x 0) / 2)

/-- The same in 3D; a discretely divergence-free field stays divergence-free. -/
theorem mqs_divergence3 (x y z : Int → K) (U V W : Int → Int → Int → K) (a b c e : K)
    (hx0 : x 0 < x 1) (hx : x 2 - x 1 = x 1 - x 0) (hy0 : y 0 < y 1) (hy : y 2 - y 1 = y 1 - y 0)
    (hz0 : z 0 < z 1) (hz : z 2 - z 1 = z 1 - z 0)
    (he : e ≠ 0) (ha : SameSide a e) (hb : SameSide b e) (hc : SameSide c e)
    (free : ∀ i j k, cellStrain x (U · j k) i + cellStrain y (V i · k) j +
      cellStrain z (W i j ·) k = 0) :
    strain3 x U a b c e + strain3 y (fun j i k => V i j k) b a c e +
      strain3 z (fun k i j => W i j k) c a b e = 0 := by
  have s (x : Int → K) (U : Int → Int → Int → K) (a b c : K) (hx0 : x 0 < x 1)
      (hx : x 2 - x 1 = x 1 - x 0) (ha : SameSide a e) : strain3 x U a b c e =
      lerp c (lerp b (lerp a (cellStrain x (U · 0 0) 0) (cellStrain x (U · 0 0) 1))
        (lerp a (cellStrain x (U · 1 0) 0) (cellStrain x (U · 1 0) 1)))
        (lerp b (lerp a (cellStrain x (U · 0 1) 0) (cellStrain x (U · 0 1) 1))
        (lerp a (cellStrain x (U · 1 1) 0) (cellStrain x (U · 1 1) 1))) := by
    rw [← lineStrain_uniform x _ a e hx0 hx he ha, ← lineStrain_uniform x _ a e hx0 hx he ha,
      ← lineStrain_uniform x _ a e hx0 hx he ha, ← lineStrain_uniform x _ a e hx0 hx he ha]
    simp only [strain3, lineStrain, centered, lerp]; ring
  rw [s x U a b c hx0 hx ha, s y _ b a c hy0 hy hb, s z _ c a b hz0 hz hc]
  simp only [lerp]
  linear_combination (1 - a) * (1 - b) * (1 - c) * free 0 0 0 + a * (1 - b) * (1 - c) * free 1 0 0 +
    (1 - a) * b * (1 - c) * free 0 1 0 + a * b * (1 - c) * free 1 1 0 +
    (1 - a) * (1 - b) * c * free 0 0 1 + a * (1 - b) * c * free 1 0 1 +
    (1 - a) * b * c * free 0 1 1 + a * b * c * free 1 1 1

/-- Where the width changes along x, a discretely divergence-free field gets a divergence
proportional to the width ratio minus one and to the jump of the strain rate. -/
theorem mqs_divergence_refined (x y : Int → K) (U V : Int → Int → K) (a b e : K)
    (h0 : x 0 < x 1) (h1 : x 1 < x 2) (hy0 : y 0 < y 1) (hy : y 2 - y 1 = y 1 - y 0)
    (he : e ≠ 0) (l1 : 0 ≤ a - e) (l2 : 0 ≤ a + e) (u1 : (a - e) * (x 2 - x 0) < x 1 - x 0)
    (u2 : (a + e) * (x 2 - x 0) < x 1 - x 0) (hb : SameSide b e)
    (free : ∀ i j, cellDivergence2 x y U V i j = 0) :
    divergence2 x y U V a b e = ((x 2 - x 1) / (x 1 - x 0) - 1) * a *
      lerp b (cellStrain x (U · 0) 1 - cellStrain x (U · 0) 0)
        (cellStrain x (U · 1) 1 - cellStrain x (U · 1) 0) := by
  have f00 := free 0 0; have f10 := free 1 0; have f01 := free 0 1; have f11 := free 1 1
  rw [divergence2_strain, lineStrain_lower x _ a e h0 h1 he l1 l2 u1 u2,
    lineStrain_lower x _ a e h0 h1 he l1 l2 u1 u2, lineStrain_uniform y _ b e hy0 hy he hb,
    lineStrain_uniform y _ b e hy0 hy he hb]
  simp only [cellDivergence2] at f00 f10 f01 f11
  simp only [lerp]
  linear_combination (1 - a) * (1 - b) * f00 + a * (1 - b) * f10 + (1 - a) * b * f01 + a * b * f11

end Ordered

/-! ## MQS next to walls (`MQS_walls.jl`), in units of the cell width -/

/-- `normal_weights` next to a wall, applied to the node values `v1, v2, v3` with `v1` on the wall
and the strain rate `D` at the wall: the two branches, in `s = 2x`. -/
def wallLine1 (v1 v2 D x : K) : K :=
  let s := 2 * x
  (1 - s) ^ 2 * v1 + s ^ 2 / 3 * v2 + (s * (1 - s) + s * (3 - s) / 3) * (v1 + D / 4)

def wallLine2 (v1 v2 v3 D x : K) : K :=
  let s := 2 * x
  (s * (3 - s) / 6 + (5 - s) * (s - 1) / 8) * v2 + (s - 1) ^ 2 / 8 * v3 +
    (3 - s) ^ 2 / 6 * (v1 + D / 4)

/-- `tangential_weights` next to a wall, applied to the wall value and the first two nodes. -/
def wallAcross1 (w f1 x : K) : K := (1 - 2 * x - 2 * x / 3) * w + 4 * (2 * x) / 3 * f1

def wallAcross2 (w f1 f2 x : K) : K :=
  let r := x - 1 / 2
  (r - 1) / 3 * w + 4 * (1 - r) / 3 * f1 + r * f2

/-- The normal component's strain rate is the tangential interpolation of the strain rates at the
wall and at the first two pressure nodes: both components share one basis up to the wall. -/
theorem wall_strain1 [CharZero K] (v1 v2 D x e : K) (he : e ≠ 0) :
    centered (wallLine1 v1 v2 D) x e = wallAcross1 D (v2 - v1) x := by
  simp only [centered, wallLine1, wallAcross1]; field_simp; ring

theorem wall_strain2 [CharZero K] (v1 v2 v3 D x e : K) (he : e ≠ 0) :
    centered (wallLine2 v1 v2 v3 D) x e = wallAcross2 D (v2 - v1) (v3 - v2) x := by
  simp only [centered, wallLine2, wallAcross2]; field_simp; ring

/-- No flow through the wall, and both pieces join with the interior spline. -/
theorem wall_joins [CharZero K] (v1 v2 v3 D w f1 f2 : K) :
    wallLine1 v1 v2 D 0 = v1 ∧ wallLine1 v1 v2 D (1 / 2) = wallLine2 v1 v2 v3 D (1 / 2) ∧
      wallLine2 v1 v2 v3 D (3 / 2) = (v2 + v3) / 2 ∧ wallAcross1 w f1 0 = w ∧
      wallAcross1 w f1 (1 / 2) = wallAcross2 w f1 f2 (1 / 2) ∧ wallAcross2 w f1 f2 (3 / 2) = f2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp only [wallLine1, wallLine2, wallAcross1, wallAcross2] <;> field_simp <;> ring

/-- `wall_strain`: where `n` walls meet, each of the `n` components normal to one gives up an equal
share of the residual, and the strain rates of all components cancel. -/
theorem wall_residual [CharZero K] (Dx Dy Dz : K) :
    (Dx - (Dx + Dy + Dz) / 1) + Dy + Dz = 0 ∧
      (Dx - (Dx + Dy + Dz) / 2) + (Dy - (Dx + Dy + Dz) / 2) + Dz = 0 ∧
      (Dx - (Dx + Dy + Dz) / 3) + (Dy - (Dx + Dy + Dz) / 3) + (Dz - (Dx + Dy + Dz) / 3) = 0 := by
  refine ⟨?_, ?_, ?_⟩ <;> field_simp <;> ring

end JustPIC.Velocity
