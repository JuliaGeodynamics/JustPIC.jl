module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Module.Basic
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Algebra.Order.Round
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Module
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Time integrators of `src/Particles/Advection/{Euler,RK2,RK4}.jl` and `src/Advection/` for
`dx/dt = v(x)` in a vector space `E`. `w` is `wrap_position`, applied where Julia applies it.
-/
namespace JustPIC.Integrators

variable {K E : Type*} [Field K] [AddCommGroup E] [Module K E]

/-- `advect_particle(::Euler, …)`. -/
def euler (w v : E → E) (dt : K) (p0 : E) : E :=
  w (p0 + dt • v p0)

/-- `advect_particle(::RungeKutta2, …)` with `first_stage` and `second_stage`. -/
def rk2 [DecidableEq K] (w v : E → E) (α dt : K) (p0 : E) : E :=
  let v0 := v p0
  let p1 := w (p0 + (α * dt) • v0)
  let v1 := v p1
  w (if α = 1 / 2 then p0 + dt • v1
    else p0 + dt • ((1 - 1 / 2 * α⁻¹) • v0 + (1 / 2 * α⁻¹) • v1))

/-- `advect_particle(::RungeKutta4, …)`. -/
def rk4 (w v : E → E) (dt : K) (p0 : E) : E :=
  let k1 := v p0
  let p1 := w (p0 + (dt / 2) • k1)
  let k2 := v p1
  let p2 := w (p0 + (dt / 2) • k2)
  let k3 := v p2
  let p3 := w (p0 + dt • k3)
  let k4 := v p3
  w (p0 + (dt / 6) • (k1 + (2 : K) • k2 + (2 : K) • k3 + k4))

/-- Explicit two-stage Runge–Kutta step with node `c₂` and weights `b₁, b₂`. -/
def explicit2 (v : E → E) (c2 b1 b2 dt : K) (p : E) : E :=
  let k1 := v p
  let k2 := v (p + (dt * c2) • k1)
  p + dt • (b1 • k1 + b2 • k2)

/-- Explicit four-stage Runge–Kutta step with strictly lower tableau `a` and weights `b`. -/
def explicit4 (v : E → E) (a : Fin 4 → Fin 4 → K) (b : Fin 4 → K) (dt : K) (p : E) : E :=
  let k1 := v p
  let k2 := v (p + (dt * a 1 0) • k1)
  let k3 := v (p + (dt * a 2 0) • k1 + (dt * a 2 1) • k2)
  let k4 := v (p + (dt * a 3 0) • k1 + (dt * a 3 1) • k2 + (dt * a 3 2) • k3)
  p + dt • (b 0 • k1 + b 1 • k2 + b 2 • k3 + b 3 • k4)

/-- Classical RK4 tableau. -/
def a4 : Fin 4 → Fin 4 → K := ![![0, 0, 0, 0], ![1 / 2, 0, 0, 0], ![0, 1 / 2, 0, 0], ![0, 0, 1, 0]]
def b4 : Fin 4 → K := ![1 / 6, 1 / 3, 1 / 3, 1 / 6]
def c4 : Fin 4 → K := fun i => ∑ j, a4 i j

/-! ## The code is the textbook method, and wrapping stages is harmless -/

/-! Euler is the explicit Euler step followed by one wrap by definition. For RK2 and RK4, if the
velocity is periodic under the wrap (`v (w x) = v x`), wrapping the intermediate stages changes
nothing: the result is the textbook step followed by one wrap. -/

theorem rk2_eq [DecidableEq K] [CharZero K] (w v : E → E) (hw : ∀ x, v (w x) = v x) (α dt : K)
    (hα : α ≠ 0) (p0 : E) :
    rk2 w v α dt p0 = w (explicit2 v α (1 - 1 / (2 * α)) (1 / (2 * α)) dt p0) := by
  unfold rk2 explicit2
  simp only [hw]
  congr 1
  split_ifs with h
  · subst h
    have : (1 : K) - 1 / (2 * (1 / 2)) = 0 := by norm_num
    rw [this]; norm_num [mul_comm dt]
  · rw [mul_comm α dt]; congr 3 <;> field_simp

theorem rk4_eq [CharZero K] (w v : E → E) (hw : ∀ x, v (w x) = v x) (dt : K) (p0 : E) :
    rk4 w v dt p0 = w (explicit4 v a4 b4 dt p0) := by
  unfold rk4 explicit4 a4 b4
  simp only [hw]
  congr 1
  simp only [Matrix.cons_val, Matrix.cons_val_zero, Matrix.cons_val_one, Fin.isValue,
    mul_zero, zero_smul, add_zero, mul_one, mul_one_div]
  module

/-! ## Order conditions -/

/-- RK2 is second-order for every `α ≠ 0`. -/
theorem rk2_order [CharZero K] (α : K) (hα : α ≠ 0) :
    (1 - 1 / (2 * α)) + 1 / (2 * α) = 1 ∧ (1 / (2 * α)) * α = 1 / 2 := by
  constructor
  · ring
  · field_simp

/-- The classical tableau satisfies all eight conditions for order four. -/
theorem rk4_order [CharZero K] :
    ∑ i, b4 (K := K) i = 1 ∧
    ∑ i, b4 (K := K) i * c4 i = 1 / 2 ∧
    ∑ i, b4 (K := K) i * c4 i ^ 2 = 1 / 3 ∧
    ∑ i, ∑ j, b4 (K := K) i * a4 i j * c4 j = 1 / 6 ∧
    ∑ i, b4 (K := K) i * c4 i ^ 3 = 1 / 4 ∧
    ∑ i, ∑ j, b4 (K := K) i * c4 i * a4 i j * c4 j = 1 / 8 ∧
    ∑ i, ∑ j, b4 (K := K) i * a4 i j * c4 j ^ 2 = 1 / 12 ∧
    ∑ i, ∑ j, ∑ k, b4 (K := K) i * a4 i j * a4 j k * c4 k = 1 / 24 := by
  simp only [c4, a4, b4, Fin.sum_univ_four, Matrix.cons_val, Matrix.cons_val_zero,
    Matrix.cons_val_one, Fin.isValue]
  norm_num

/-! ## Periodic wrap (`wrap_coordinate`) -/

variable {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F] [FloorRing F]

/-- `wrap_coordinate` on a periodic axis `[lo, hi)`, where `m` is the computed
`lo + mod(x - lo, hi - lo)`. -/
def wrapGuarded (lo hi x m : F) : F :=
  if lo ≤ x ∧ x < hi then x else if m ≥ hi then lo else m

/-- In exact arithmetic, `lo + mod(x - lo, L)` lies in `[lo, hi)` and differs from `x` by a
whole number of periods. -/
theorem exact_wrap (lo hi x : F) (h : lo < hi) :
    let L := hi - lo
    let m := lo + ((x - lo) - L * ⌊(x - lo) / L⌋)
    lo ≤ m ∧ m < hi ∧ ∃ k : ℤ, m = x - k * L := by
  intro L m
  have hL : 0 < L := by simp only [L]; linarith
  have h0 := Int.floor_le ((x - lo) / L)
  have h1 := Int.lt_floor_add_one ((x - lo) / L)
  refine ⟨?_, ?_, ⌊(x - lo) / L⌋, by simp only [m]; ring⟩
  · have : L * ⌊(x - lo) / L⌋ ≤ x - lo := by
      have := mul_le_mul_of_nonneg_left h0 (le_of_lt hL)
      rwa [mul_div_cancel₀ _ (ne_of_gt hL)] at this
    simp only [m]; linarith
  · have : x - lo < L * (⌊(x - lo) / L⌋ + 1) := by
      have := mul_lt_mul_of_pos_left h1 hL
      rwa [mul_div_cancel₀ _ (ne_of_gt hL)] at this
    simp only [m]; nlinarith

omit [Field F] [IsStrictOrderedRing F] [FloorRing F] in
/-- Whatever rounding gives for `m`, as long as it is at least `lo`, the guarded wrap lies in
`[lo, hi)`. Without the guard, `m = hi` is possible in floating point. -/
theorem guarded_wrap (lo hi x m : F) (h : lo < hi) (hm : lo ≤ m) :
    lo ≤ wrapGuarded lo hi x m ∧ wrapGuarded lo hi x m < hi := by
  unfold wrapGuarded
  split_ifs with h1 h2
  · exact h1
  · exact ⟨le_refl _, h⟩
  · exact ⟨hm, lt_of_not_ge h2⟩

end JustPIC.Integrators
