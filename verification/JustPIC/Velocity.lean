module

public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.NormNum
public import JustPIC.VelocityModel

public section

/-! Exactness and continuity of the velocity reconstructions in `VelocityModel`. -/
namespace JustPIC.Velocity

set_option linter.unusedSectionVars false

variable {K : Type*} [Field K]

/-- An affine field `a + b₁x₁ + … + b_Nx_N` sampled at the nodes. -/
def affineField (a : K) (b : List K) (X : Axes K) (o : List Int) : K :=
  affine a b (o.mapIdx fun d k => X (d + 1) k)

theorem linear_affine (N : Nat) (hN : N = 2 ∨ N = 3) (X : Axes K) (a : K) (b t : List K)
    (hb : b.length = N) (ht : t.length = N) :
    linear N (affineField a b X) t = affine a b (point X t) := by
  rcases hN with rfl | rfl
  · match b, t, hb, ht with
    | [b1, b2], [t1, t2], _, _ =>
      simp [linear, lerpJ, corners, affineField, point, affine, interpolate, vertexIndex, lerp]
      ring
  · match b, t, hb, ht with
    | [b1, b2, b3], [t1, t2, t3], _, _ =>
      simp [linear, lerpJ, corners, affineField, point, affine, interpolate, vertexIndex, lerp]
      ring

set_option maxHeartbeats 4000000 in
/-- The pressure-node interpolation of LinP is exact for affine fields on any grid, for every
component and either pressure cell. -/
theorem pressure_affine [CharZero K] (N c : Nat) (hN : N = 2 ∨ N = 3) (hc : 1 ≤ c ∧ c ≤ N)
    (up : Bool) (X : Axes K) (hX : X c 1 - X c (-1) ≠ 0 ∧ X c 2 - X c 0 ≠ 0)
    (a : K) (b t : List K) (hb : b.length = N) (ht : t.length = N) :
    pressure N c up X (affineField a b X) t = affine a b (point X t) := by
  obtain ⟨h1, h2⟩ := hX
  rcases hN with rfl | rfl
  · match b, t, hb, ht with
    | [b1, b2], [t1, t2], _, _ =>
      have : c = 1 ∨ c = 2 := by omega
      rcases this with rfl | rfl <;> cases up <;>
        simp [pressure, pressureValues, pressureCoords, node, augment, tripleRows, swap, lerpJ,
          affineField, point, affine, interpolate, vertexIndex, lerp] at h1 h2 ⊢ <;>
        field_simp <;> ring
  · match b, t, hb, ht with
    | [b1, b2, b3], [t1, t2, t3], _, _ =>
      have : c = 1 ∨ c = 2 ∨ c = 3 := by omega
      rcases this with rfl | rfl | rfl <;> cases up <;>
        simp [pressure, pressureValues, pressureCoords, node, augment, tripleRows, swap, lerpJ,
          affineField, point, affine, interpolate, vertexIndex, lerp] at h1 h2 ⊢ <;>
        field_simp <;> ring

/-- LinP reproduces affine velocity fields exactly on any grid. -/
theorem linP_affine [CharZero K] (N c : Nat) (hN : N = 2 ∨ N = 3) (hc : 1 ≤ c ∧ c ≤ N)
    (up : Bool) (X : Axes K) (hX : X c 1 - X c (-1) ≠ 0 ∧ X c 2 - X c 0 ≠ 0)
    (a : K) (b t : List K) (hb : b.length = N) (ht : t.length = N) :
    linP N c up X (affineField a b X) t = affine a b (point X t) := by
  rw [linP, linear_affine N hN X a b t hb ht, pressure_affine N c hN hc up X hX a b t hb ht]
  ring

/-- Every velocity node a LinP triple reads lies within `[-1, 2]` of the cell's corner along
the component's axis and within `[0, 1]` across it, so an interior cell (`2 ≤ i ≤ n - 2` on
every axis) reads only valid indices and the clamps in `interpolate_V_to_P` change nothing. -/
theorem node_offsets :
    ∀ N ∈ [2, 3], ∀ c ∈ (List.range N).map (· + 1), ∀ up ∈ [false, true],
      ∀ r ∈ tripleRows N, ∀ k ∈ [0, 1, 2], ∀ d ∈ List.range N,
        -1 ≤ (node N c up r k).getD d 0 ∧ (node N c up r k).getD d 0 ≤ 2 ∧
          (d + 1 ≠ c → 0 ≤ (node N c up r k).getD d 0 ∧ (node N c up r k).getD d 0 ≤ 1) := by
  decide

theorem interior_reads (n i o : Int) (hi : 2 ≤ i ∧ i ≤ n - 2) (ho : -1 ≤ o ∧ o ≤ 2) :
    1 ≤ i + o ∧ i + o ≤ n := by
  omega

section MQS

variable [LinearOrder K]

/-- Both branches of an MQS edge agree where they switch, at the cell midpoint. -/
theorem edge_midpoint (x : Int → K) (vm v0 v1 v2 : K) :
    lerp (1 / 2) v0 v1 + 1 / 2 * (1 / 2 - 1 / 2) ^ 2 * secondDifference (x (-1)) (x 0) (x 1) vm v0 v1 =
      lerp (1 / 2) v0 v1 + 1 / 2 * (1 / 2 - 1 / 2) ^ 2 * secondDifference (x 0) (x 1) (x 2) v0 v1 v2 := by
  simp

/-- MQS edges are continuous across a cell face on any grid: the end of one cell is the start of
the next. -/
theorem edge_face [IsStrictOrderedRing K] (x : Int → K) (vm v0 v1 v2 v3 : K) :
    edge x 1 vm v0 v1 v2 = edge (fun k => x (k + 1)) 0 v0 v1 v2 v3 := by
  have h1 : ¬ (1 : K) < 1 / 2 := by norm_num
  have h0 : (0 : K) < 1 / 2 := by norm_num
  simp only [edge, h1, h0, ite_false, ite_true, lerp]
  norm_num

/-- On a uniform grid and a quadratic `q(x) = α + βx + γx²`, an MQS edge has the exact slope and
is offset from `q` by the constant `γ/4`. -/
theorem edge_quadratic [CharZero K] (α β γ t : K) :
    let q : K → K := fun x => α + β * x + γ * x ^ 2
    edge (fun k => (k : K)) t (q (-1)) (q 0) (q 1) (q 2) = q t + γ / 4 := by
  intro q
  simp only [edge, secondDifference, lerp, q]
  split <;> push_cast <;> field_simp <;> ring

/-- MQS reproduces affine velocity fields exactly on any grid. -/
theorem mqs_affine [CharZero K] (N c : Nat) (hN : N = 2 ∨ N = 3) (hc : 1 ≤ c ∧ c ≤ N)
    (X : Axes K) (a : K) (b t : List K) (hb : b.length = N) (ht : t.length = N) :
    mqs N c X (affineField a b X) t = affine a b (point X t) := by
  rcases hN with rfl | rfl
  · match b, t, hb, ht with
    | [b1, b2], [t1, t2], _, _ =>
      have : c = 1 ∨ c = 2 := by omega
      rcases this with rfl | rfl <;>
        simp only [mqs, mqs2, edge, secondDifference, affineField, point, affine] <;>
        norm_num <;> split_ifs <;> simp [lerp] <;> ring
  · match b, t, hb, ht with
    | [b1, b2, b3], [t1, t2, t3], _, _ =>
      have : c = 1 ∨ c = 2 ∨ c = 3 := by omega
      rcases this with rfl | rfl | rfl <;>
        simp only [mqs, mqs3, mqs2, edge, secondDifference, affineField, point, affine] <;>
        norm_num <;> split_ifs <;> simp [lerp] <;> ring

/-- With the linear fallback outside interior cells, every scheme reproduces affine fields. -/
theorem reconstruct_affine [CharZero K] (scheme N c : Nat) (hN : N = 2 ∨ N = 3)
    (hc : 1 ≤ c ∧ c ≤ N) (up interior : Bool) (X : Axes K)
    (hX : X c 1 - X c (-1) ≠ 0 ∧ X c 2 - X c 0 ≠ 0)
    (a : K) (b t : List K) (hb : b.length = N) (ht : t.length = N) :
    reconstruct scheme N c up interior X (affineField a b X) t = affine a b (point X t) := by
  unfold reconstruct
  split_ifs
  · exact linear_affine N hN X a b t hb ht
  · exact linP_affine N c hN hc up X hX a b t hb ht
  · exact mqs_affine N c hN hc X a b t hb ht
  · exact linear_affine N hN X a b t hb ht

end MQS

end JustPIC.Velocity
