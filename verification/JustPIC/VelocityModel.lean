module

public import JustPIC.Interpolation

@[expose] public section

/-!
Exact-arithmetic model of the velocity reconstructions used by `advection!` (linear),
`advection_LinP!`, and `advection_MQS!` for one velocity component `c` (1-based, as in
`Val(c)`) in `N = 2` or `3` dimensions. Lists use Julia order. The field `F` maps the
offset of a velocity node from the lower corner of the particle's velocity cell to its
value, and `X d k` is the coordinate along axis `d` of the nodes at offset `k`; a uniform grid
has `X d k = k`. `t` holds the particle's normalized coordinates in its cell.
-/
namespace JustPIC.Velocity

variable {K : Type*} [Field K]

/-- Node coordinates: `X d k` along axis `d` (1-based) at offset `k` from the cell's corner. -/
abbrev Axes (K : Type*) := Nat → Int → K

/-- Coordinates of the particle at normalized position `t`. -/
def point (X : Axes K) (t : List K) : List K :=
  t.mapIdx fun d s => X (d + 1) 0 + s * (X (d + 1) 1 - X (d + 1) 0)

/-- Position of a vertex in Julia corner order (first coordinate fastest). -/
def vertexIndex (bits : List Bool) : Nat :=
  bits.foldl (fun i b => 2 * i + if b then 1 else 0) 0

/-- `lerp(values, t)` of `ndlerp.jl` with corner values in Julia order. -/
def lerpJ (values t : List K) : K :=
  interpolate t.reverse (fun bits => values.getD (vertexIndex bits) 0)

/-- Corner offsets in the order returned by `extract_field_corners`. -/
def corners : Nat → List (List Int)
  | 2 => [[0, 0], [1, 0], [0, 1], [1, 1]]
  | _ => [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]

/-- `interp_velocity2particle`: multilinear interpolation of the cell corners. -/
def linear (N : Nat) (F : List Int → K) (t : List K) : K :=
  lerpJ ((corners N).map F) t

/-! ## LinP (`advection_LinP.jl`) -/

/-- `augment_offset(Val(c))`: rows of three node offsets along x, y, and z. -/
def augment : Nat → List (List Int) × List (List Int) × List (List Int)
  | 1 => ([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
          [[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]],
          [[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 1]])
  | 2 => ([[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]],
          [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
          [[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 1]])
  | _ => ([[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 1]],
          [[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]],
          [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])

/-- Rows `(x, y, z)` of `augment` that `interpolate_V_to_P` reads for each node triple. -/
def tripleRows : Nat → List (Nat × Nat × Nat)
  | 2 => [(0, 0, 0), (1, 1, 1)]
  | _ => [(0, 0, 0), (1, 1, 1), (2, 0, 2), (3, 1, 3)]

/-- `swap_F`: the pressure values, reordered into Julia corner order. -/
def swap (N c : Nat) : List Nat :=
  if c = 1 then List.range (2 ^ N)
  else if N = 2 then [0, 2, 1, 3]
  else if c = 2 then [0, 2, 1, 3, 4, 6, 5, 7]
  else [0, 4, 2, 6, 1, 5, 3, 7]

/-- Offset of node `k` of a triple. `up` is the pressure-cell choice shared by
`offset_LinP` and `correct_xci_to_pressure_point`: the particle lies past the cell midpoint
along `c`. -/
def node (N c : Nat) (up : Bool) (r : Nat × Nat × Nat) (k : Nat) : List Int :=
  let tables := augment c
  let shift : Nat → Int := fun d => if d = c ∧ up then 1 else 0
  [(tables.1.getD r.1 []).getD k 0 + shift 1,
   (tables.2.1.getD r.2.1 []).getD k 0 + shift 2,
   (tables.2.2.getD r.2.2 []).getD k 0 + shift 3].take N

/-- Velocity averaged to the two pressure nodes of each triple, before `swap_F`. -/
def pressureValues (N c : Nat) (up : Bool) (F : List Int → K) : List K :=
  (tripleRows N).flatMap fun r =>
    [(F (node N c up r 0) + F (node N c up r 1)) / 2,
     (F (node N c up r 2) + F (node N c up r 1)) / 2]

/-- Normalized coordinates in the pressure cell (`pressure_cell`). Along `c` its nodes are the
midpoints of the velocity nodes `o - 1, o` and `o, o + 1`, where `o` is 1 when `up`. -/
def pressureCoords (c : Nat) (up : Bool) (X : Axes K) (t : List K) : List K :=
  let o : Int := if up then 1 else 0
  let lower := (X c (o - 1) + X c o) / 2
  let width := (X c (o + 1) - X c (o - 1)) / 2
  t.mapIdx fun d s =>
    if d + 1 = c then (X c 0 + s * (X c 1 - X c 0) - lower) / width else s

/-- `VP`: multilinear interpolation from the pressure nodes. -/
def pressure (N c : Nat) (up : Bool) (X : Axes K) (F : List Int → K) (t : List K) : K :=
  let values := pressureValues N c up F
  lerpJ ((swap N c).map fun r => values.getD r 0) (pressureCoords c up X t)

/-- `interp_velocity2particle_LinP` away from the boundary, with `A = 2/3`. -/
def linP (N c : Nat) (up : Bool) (X : Axes K) (F : List Int → K) (t : List K) : K :=
  2 / 3 * linear N F t + (1 - 2 / 3) * pressure N c up X F t

/-! ## MQS (`MQS.jl`) -/

/-- `second_difference`: `v0 - 2v1 + v2` on a uniform grid, zero for affine data. -/
def secondDifference (x0 x1 x2 v0 v1 v2 : K) : K :=
  2 * ((x1 - x0) * (v2 - v1) - (x2 - x1) * (v1 - v0)) / (x2 - x0)

/-- `mqs_edge`: `lerp` of `v0, v1` plus the correction from the three nodes nearest the
particle; `x k` is the coordinate of the node at offset `k` along the edge. -/
def edge [LinearOrder K] (x : Int → K) (t vm v0 v1 v2 : K) : K :=
  lerp t v0 v1 + 1 / 2 * (t - 1 / 2) ^ 2 *
    if t < 1 / 2 then secondDifference (x (-1)) (x 0) (x 1) vm v0 v1
    else secondDifference (x 0) (x 1) (x 2) v0 v1 v2

/-- 2D `MQS` (`Val(1)` and `Val(2)`), with `G a b` the node at offset `(a, b)`. -/
def mqs2 [LinearOrder K] (c : Nat) (x : Int → K) (G : Int → Int → K) (t1 t2 : K) : K :=
  if c = 1 then
    lerp t2 (edge x t1 (G (-1) 0) (G 0 0) (G 1 0) (G 2 0))
      (edge x t1 (G (-1) 1) (G 0 1) (G 1 1) (G 2 1))
  else
    lerp t1 (edge x t2 (G 0 (-1)) (G 0 0) (G 0 1) (G 0 2))
      (edge x t2 (G 1 (-1)) (G 1 0) (G 1 1) (G 1 2))

/-- 3D `MQS`: x and y components corrected on the planes `k` and `k + 1`; the z component on
the planes `j` and `j + 1`. -/
def mqs3 [LinearOrder K] (c : Nat) (x : Int → K) (G : Int → Int → Int → K) (t1 t2 t3 : K) : K :=
  if c = 3 then
    lerp t2 (mqs2 2 x (fun a b => G a 0 b) t1 t3) (mqs2 2 x (fun a b => G a 1 b) t1 t3)
  else
    lerp t3 (mqs2 c x (fun a b => G a b 0) t1 t2) (mqs2 c x (fun a b => G a b 1) t1 t2)

/-- `MQS(F, x, Fi, t, indices..., Val(c))` in Julia order, with `x = X c`. -/
def mqs [LinearOrder K] (N c : Nat) (X : Axes K) (F : List Int → K) (t : List K) : K :=
  if N = 2 then mqs2 c (X c) (fun a b => F [a, b]) (t.getD 0 0) (t.getD 1 0)
  else mqs3 c (X c) (fun a b d => F [a, b, d]) (t.getD 0 0) (t.getD 1 0) (t.getD 2 0)

/-- The velocity used for a particle: the full stencil in interior cells, linear interpolation
otherwise. -/
def reconstruct [LinearOrder K] (scheme : Nat) (N c : Nat) (up interior : Bool) (X : Axes K)
    (F : List Int → K) (t : List K) : K :=
  if !interior then linear N F t
  else if scheme = 1 then linP N c up X F t
  else if scheme = 2 then mqs N c X F t
  else linear N F t

end JustPIC.Velocity
