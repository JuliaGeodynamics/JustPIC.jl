# Marker chain

In geodynamic modeling it is often useful to track interfaces between different materials,
such as a topographic profile or a lithological boundary. JustPIC.jl provides the
`MarkerChain` object to define and advect **open surfaces** (not closed polygons) in
two-dimensional models. A marker chain represents a single-valued height field `y = h(x)`:
markers are distributed along a horizontal grid and can only describe surfaces that do not
fold back on themselves.

## The `MarkerChain` object

A `MarkerChain` stores its markers in the same column-wise `CellArray` layout used by
[`Particles`](particles.md): the horizontal grid `cell_vertices` (`xv`) divides the domain
into columns, and each column holds up to `max_xcell` marker slots guarded by a boolean
occupancy mask. Alongside the markers, the chain caches the topography sampled at the grid
vertices (`h_vertices`). The most useful fields are:

| Field | Meaning |
|-------|---------|
| `coords` | marker coordinates, `coords[1] = x`, `coords[2] = y` (empty slots are `NaN`) |
| `coords0` | marker coordinates from the previous time step |
| `h_vertices` | topography at the grid vertices (current step) |
| `h_vertices0` | vertex topography from the previous step (used for mass conservation) |
| `cell_vertices` | the horizontal grid `xv` defining the columns |
| `index` | per-slot occupancy mask |
| `min_xcell` / `max_xcell` | minimum / maximum markers allowed per column |

Marker precision follows the grid/elevation element type, so a `Float32` grid produces a
`Float32` chain — this is required on Metal, which has no `Float64`.

`cell_vertices` must be finite and strictly increasing; construction throws an
`ArgumentError` otherwise. The spacing is free: a refined (non-uniformly spaced) grid is
supported, and marker lookup, resampling and movement all resolve each column's width from
its own pair of vertices. `cell_length(chain, i)` returns that width. The one-argument
`cell_length(chain)` returns the single width shared by every column and therefore throws
on a refined grid.

## Creating a chain

Instantiate a chain with a constant elevation `h`:

```julia
chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, h)
```

where `backend` is the device backend, `nxcell` is the initial number of markers per column,
`min_xcell`/`max_xcell` are the minimum/maximum markers allowed per column, and `xv` is the
grid of vertices. `h` may also be a vector giving the initial elevation at each vertex.

You can overwrite the geometry of an existing chain in two ways. From an arbitrary
topographic polyline:

```julia
# create a topographic profile spanning the chain's horizontal extent
topo_x = LinRange(0, 1, 200)
topo_y = @. sin(2π * topo_x) * 0.1

fill_chain_from_chain!(chain, topo_x, topo_y)
```

or directly from heights defined at the grid vertices:

```julia
fill_chain_from_vertices!(chain, topo_y)   # length(topo_y) == length(xv)
```

Both refresh the cached vertex topography and the previous-step buffers so the chain is
ready to advect.

## Advecting a chain

JustPIC offers two schemes to evolve a chain in a velocity field `V` (a tuple of the
velocity component arrays) defined on the staggered grids `grid_vxi`.

**Lagrangian** — move the markers themselves, then reassign, resample, and rebuild the
topography:

```julia
advect_markerchain!(chain, method, V, grid_vxi, dt)
```

**Semi-Lagrangian** — solve for new vertex heights whose backward trajectories land on
the old surface, smooth steep slopes, conserve the spatial mean height, and reconstruct
the markers:

```julia
semilagrangian_advection_markerchain!(chain, method, V, grid_vxi, xvi, dt;
    max_slope_angle = 45.0, conserve_mean = true)
```

where `xvi = (xv, yv)` is the chain's vertex grid, with `xv` matching
`chain.cell_vertices`. The surface must remain single-valued. Both wrappers conserve
the mean height by default, using cell-width weights on refined grids. `method` is the
time integrator: `advect_markerchain!` accepts
`Euler`, `RungeKutta2`, or `RungeKutta4`, while the semi-Lagrangian scheme requires a
`RungeKutta2` or `RungeKutta4`.

Set `conserve_mean = false` for net uplift, subsidence, or boundary flux: restoring the
old mean would remove that physical change. Set `max_slope_angle = nothing` or `90` to
disable smoothing. Angles must be in `[0, 90]` degrees. Otherwise, one smoothing pass acts
on slopes exceeding that angle;
it does not guarantee that every slope ends below that angle. Straight lines are preserved
even on refined grids.

The semi-Lagrangian kernel forward-advects the old surface vertices, then linearly
interpolates their heights onto the fixed horizontal grid. There is no iterative
characteristic solve. The velocity is held fixed during each step. RK2/RK4 determine
the trajectory integration order; piecewise linear remapping also limits the overall
accuracy. Queries outside the advected horizontal domain use the advected endpoint
heights, while velocities are extrapolated from their edge cells. These boundary
choices are not periodic inflow conditions. Non-finite trajectories or vertices that
cross or coincide in x raise an error before changing the chain; reduce the timestep.

The lower-level `semilagrangian_advection!(chain, method, V, grid_vxi, xvi, dt)` only
updates `h_vertices`. It leaves marker coordinates and previous-step buffers unchanged,
and applies neither smoothing nor mean-height correction.

## Periodic x boundaries

Pass `periodic_1 = true` to both the semi-Lagrangian update and the rock-fraction
calculation for a surface that repeats in x:

```julia
semilagrangian_advection_markerchain!(
    chain, RungeKutta2(), V, grid_vxi, xvi, dt; periodic_1 = true,
)
compute_rock_fraction!(ratios, chain, xvi, dxi; periodic_1 = true)
```

Initialize the chain with equal heights at its two endpoints and supply a velocity
field periodic in x, including its ghost values. RK2 and RK4 wrap intermediate
trajectory positions before sampling velocity. The remap carries topography across
the seam and gives both endpoints the same height. Slope smoothing also uses the
neighbors across the seam. For vertex and x-velocity rock fractions, both seam
planes receive the same fraction from the control volume spanning the last and
first cells, weighted by their widths on refined grids.

The lower-level `semilagrangian_advection!` and `smooth_slopes!` also accept
`periodic_1 = true`. Lagrangian marker-chain advection does not support this option.
The whole x period must be on one rank; decomposition along x is rejected. Under
MPI, keep the x direction of the `HaloGrids` topology nonperiodic: the
marker-chain option handles this local wrap independently of MPI halos.

## Multi-GPU / MPI (HaloGrids)

The semi-Lagrangian update works with [HaloGrids.jl](https://github.com/albert-de-montserrat/HaloGrids.jl)
domain decomposition of a 2D grid in x, y or both. Build the chain from the **local**
(rank) vertex coordinates, pass a [`ChainHalo`](@ref) built with [`chain_halo`](@ref),
and pass the local velocity grids; the velocity must have current halos.
Neighboring ranks share two cells along each decomposed direction.

```julia
topo = HaloGrids.topology((0, 0))   # x must not be periodic
halo = chain_halo(topo)              # collective over topo.comm
chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, h0; halo)
```

For such a chain, `semilagrangian_advection_markerchain!`

- combines the advected vertices across each y-column, so every vertex moves with the
  velocity of the rank whose slab holds it,
- conserves the mean height of the whole chain, and
- exchanges the x-halo of the vertex heights.

`compute_rock_fraction!` exchanges the halos of the rock fractions as well. No user
action is required.

Limitations:

- Only the semi-Lagrangian update is supported: `advect_markerchain!` and
  `move_particles!(::MarkerChain)` raise on a decomposed grid, since chain markers
  cannot move between ranks.
- Per step, a vertex may move at most one cell along x, and must end inside its rank's
  local grid along y, i.e. at most one cell beyond the slab it starts in; the update
  raises otherwise. Only the end point is checked, not the intermediate Runge-Kutta
  stages. At the bottom and top of the global domain the update behaves as in serial.
- The chain must lie inside the global domain; the update raises otherwise.
- The x direction must not be periodic, and every decomposed direction must overlap
  by two cells.
- The y-column combination runs `Allreduce`s on the device arrays; on GPU this requires
  GPU-aware MPI. Only the CPU path is tested.

## Resampling and topography

As a chain deforms, columns can become depleted or unevenly spaced. `resample!` refills any
column that drops below `min_xcell` markers (or becomes too distorted) and restores a regular
spacing:

```julia
resample!(chain)
```

`advect_markerchain!` calls this internally, so you only need it when composing the advection
steps yourself. To synchronize the cached vertex topography with the current marker positions
use `compute_topography_vertex!(chain)`.

## Coupling to a two-phase Stokes solver

To use a marker chain as a free surface / air-rock interface, compute the fraction of each
control volume that lies below the chain with `compute_rock_fraction!`:

```julia
compute_rock_fraction!(ratios, chain, xvi, dxi)
```

`ratios` is a container with `center`, `vertex`, `Vx`, and `Vy` fields (e.g. a `PhaseRatios`
or a named tuple of arrays) sized to the respective grid locations; each is filled with a
value in `[0, 1]`. `xvi` is the vertex grid and `dxi` the matching spacing: one `Number`
per direction on a uniform grid, or one vector of per-cell widths per direction on a
refined one.

You can also interpolate the grid velocity onto the current marker positions (for diagnostics
or custom advection) with `interpolate_velocity_to_markerchain!(chain, chain_V, V, grid_vxi)`,
where `chain_V` is preallocated with the chain's cell layout.

## Example

```julia
using JustPIC
using GLMakie

const backend = JustPIC.CPU

function expand_range(x::AbstractRange)
    dx = x[2] - x[1]
    n = length(x)
    x1, x2 = extrema(x)
    xI = round(x1 - dx; sigdigits = 5)
    xF = round(x2 + dx; sigdigits = 5)
    return LinRange(xI, xF, n + 2)
end

# velocity field
vi_stream(x) = π * 1e-5 * (x - 0.5)

# Initialize domain & grids
n = 51
Lx = Ly = 1.0
# nodal vertices
xvi = xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
dxi = dx, dy = xv[2] - xv[1], yv[2] - yv[1]
# nodal centers
xc, yc = LinRange(0 + dx / 2, Lx - dx / 2, n - 1), LinRange(0 + dy / 2, Ly - dy / 2, n - 1)
# staggered grid velocity nodal locations
grid_vx = xv, expand_range(yc)
grid_vy = expand_range(xc), yv
grid_vxi = grid_vx, grid_vy

# Velocity defined on the grid
Vx = TA(backend)([-vi_stream(y) for x in grid_vx[1], y in grid_vx[2]])
Vy = TA(backend)([ vi_stream(x) for x in grid_vy[1], y in grid_vy[2]])
V = Vx, Vy

# Initialize marker chain
nxcell, min_xcell, max_xcell = 12, 6, 24
initial_elevation = Ly / 2
chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, initial_elevation)
method = RungeKutta2()

# time stepping
dt = 200.0
for _ in 1:25
    advect_markerchain!(chain, method, V, grid_vxi, dt)
end

# plot the chain
f = Figure()
ax = Axis(f[1, 1])
poly!(ax, Rect(0, 0, 1, 1), color = :lightgray)
px = chain.coords[1].data[:]
py = chain.coords[2].data[:]
scatter!(px, py, color = :black)
display(f)
```

### Refined grid

The same example runs on a graded horizontal grid — only the construction of `xv`/`yv`
changes. A non-range grid is indexed directly inside the kernels, so on a GPU backend it has
to be moved to the device with `TA(backend)`:

```julia
# cell widths growing left to right by a factor of 4
function graded(n, L)
    widths = [1 + 3 * (i - 1) / (n - 2) for i in 1:(n - 1)]
    x = cumsum(vcat(0.0, widths))
    return L .* x ./ last(x)
end

expand_vector(x) = vcat(x[1] - (x[2] - x[1]), x, x[end] + (x[end] - x[end - 1]))

xv, yv = graded(n, Lx), graded(n, Ly)
xc = (xv[1:(end - 1)] .+ xv[2:end]) ./ 2
yc = (yv[1:(end - 1)] .+ yv[2:end]) ./ 2

grid_vx = TA(backend)(xv), TA(backend)(expand_vector(yc))
grid_vy = TA(backend)(expand_vector(xc)), TA(backend)(yv)
grid_vxi = grid_vx, grid_vy

chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, TA(backend)(xv), initial_elevation)
```

The time-stepping loop is unchanged. Where a uniform grid passes a scalar `dxi` to
`compute_rock_fraction!`, a refined one passes the per-cell widths: `dxi = diff(xv), diff(yv)`.

The `scripts/rotating_marker_chain*.jl` files in the repository provide runnable Lagrangian
and semi-Lagrangian variants of this example, each with a `*_refined.jl` sibling.

## API

```@docs
MarkerChain
cell_length
init_markerchain
fill_chain_from_chain!
fill_chain_from_vertices!
advect_markerchain!
semilagrangian_advection_markerchain!
resample!
compute_topography_vertex!
compute_rock_fraction!(ratios, chain::MarkerChain, xvi, dxi)
interpolate_velocity_to_markerchain!
chain_halo
ChainHalo
```
