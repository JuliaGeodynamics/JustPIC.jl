# Field advection in 2D using MPI

This example uses periodic boundaries in both coordinate directions. The local
particle grids therefore include periodic ghost nodes, and MPI halo exchanges
must happen at the right points of the advection loop so that particles and
their fields remain consistent across rank boundaries.

As usual, we start loading JustPIC.jl modules and specifying the backend

```julia
using JustPIC
const backend = JustPIC.CPU
```

and we define the usual analytical flow solution

```julia
vx_stream(x, y) =  250 * sin(π*x) * cos(π*y)
vy_stream(x, y) = -250 * cos(π*x) * sin(π*y)
```
This time, we also need to load MPI.jl and HaloGrids.jl to handle MPI communication between ranks.

```julia
using HaloGrids: HaloGrids
using MPI: MPI
```

Then we define the model domain:

```julia
n  = 256        # number of nodes
nx = ny = n-1   # number of cells in x and y
Lx = Ly = 1.0   # domain size
```

Create the MPI topology and the grids that describe the arrays on each rank:
```julia
MPI.Initialized() || MPI.Init()
topo  = HaloGrids.topology((0, 0); periods = (true, true))
me, dims = topo.rank, topo.dims
gbase = HaloGrids.grid(topo, (nx, ny); origin_on_vertex = true)
fbase = HaloGrids.field(zeros(nx, ny))
dxi = dx, dy = Lx / (HaloGrids.nglobal(gbase, fbase, 1) - 1), Ly / (HaloGrids.nglobal(gbase, fbase, 2) - 1)
# nodal arrays are one node larger than the base grid: 3 shared lines, origin shifted by -dx/2
gnode = HaloGrids.grid(topo, (n, n); origin = (-dx / 2, -dy / 2), origin_on_vertex = true)
fnode = HaloGrids.field(zeros(n, n); overlaps = (3, 3))
# particle cell arrays: one ghost cell per side, 4 shared lines
halo = HaloGrids.grid(topo, (nx + 2, ny + 2))
```
and the arrays local to each MPI rank

```julia
# nodal vertices
xvi = xv, yv = let
    dummy = zeros(n, n)
    xv  = TA(backend)([HaloGrids.x_g(i, dx, gnode, fnode) for i in axes(dummy, 1)])
    yv  = TA(backend)([HaloGrids.y_g(i, dy, gnode, fnode) for i in axes(dummy, 2)])
    xv, yv
end
# nodal centers
xci = xc, yc = let
    dummy = zeros(nx, ny)
    xc  = TA(backend)([HaloGrids.x_g(i, dx, gbase, fbase) for i in axes(dummy, 1)])
    yc  = TA(backend)([HaloGrids.y_g(i, dy, gbase, fbase) for i in axes(dummy, 2)])
    xc, yc
end
# staggered grid for the velocity components
grid_vx = xv, add_ghost_nodes(yc, dy)
grid_vy = add_ghost_nodes(xc, dx), yv
```

And we continue with business as usual

```julia
nxcell    = 24 # initial number of particles per cell
max_xcell = 48 # maximum number of particles per cell
min_xcell = 14 # minimum number of particles per cell
particles = init_particles(
    backend, nxcell, max_xcell, min_xcell, grid_vx, grid_vy; periodic = (true, true)
)
```

and the velocity and field we want to advect (on the staggered grid)

```julia
Vx = TA(backend)([vx_stream(x, y) for x in grid_vx[1], y in grid_vx[2]]);
Vy = TA(backend)([vy_stream(x, y) for x in grid_vy[1], y in grid_vy[2]]);
xvi_particles = Array.(particles.xvi)
T = TA(backend)([
    y for x in xvi_particles[1], y in xvi_particles[2]
])
V  = Vx, Vy;
dt = min(
    dx / MPI.Allreduce(maximum(abs.(Vx)), MPI.MAX, MPI.COMM_WORLD),
    dy / MPI.Allreduce(maximum(abs.(Vy)), MPI.MAX, MPI.COMM_WORLD)
)
```

Note that now we need to reduce over all the MPI ranks to compute the time-step.

We finally initialize the field `T` on the particles

```julia
particle_args = pT, = init_cell_arrays(particles, Val(1));
```

and we use the function `grid2particle!` to interpolate the field `T` to the particles

```julia
grid2particle!(pT, T, particles);
```

Now start the simulation

```julia
niter = 250
for it in 1:niter
    # advect particles
    advection!(particles, RungeKutta2(), V, dt)
    # exchange MPI halos before shuffling particles between parent cells
    update_cell_halo!(halo, particles.coords..., particle_args..., particles.index)
    # move particles in memory
    move_particles!(particles, particle_args)
    # inject particles if needed
    inject_particles!(particles, (pT, ))
    # refresh halos again so reinjected particles are visible across ranks
    update_cell_halo!(halo, particles.coords..., particle_args..., particles.index)
    # interpolate particles to the grid
    particle2grid!(T, pT, particles)
end
```

## Periodic Boundary Conditions

For periodic MPI runs, there are two separate mechanisms working together:

- `init_particles` with `periodic = (true, true)` extends the particle vertex
  and center grids with periodic ghost nodes.
- `update_cell_halo!` exchanges the overlapping `CellArray` halos between MPI
  ranks, including across periodic rank boundaries configured by the
  `HaloGrids` topology. You can pass all coordinate, index, and per-particle
  field `CellArray`s in one call.

The usual pattern is:

1. advect particles locally
2. exchange halos with `update_cell_halo!`
3. call `move_particles!` so particles that crossed a rank boundary are
   reassigned on the neighboring rank
4. reinject particles if needed
5. exchange halos again before `particle2grid!`

In code:

```julia
advection!(particles, RungeKutta2(), V, dt)
update_cell_halo!(halo, particles.coords..., particle_args..., particles.index)
move_particles!(particles, particle_args)
inject_particles!(particles, (pT,))
update_cell_halo!(halo, particles.coords..., particle_args..., particles.index)
particle2grid!(T, pT, particles)
```

If the second halo refresh is skipped after reinjection, `particle2grid!` can
reconstruct grid nodes from incomplete cross-rank neighborhoods. If the first
halo refresh is skipped before `move_particles!`, particles that leave a rank
can fail to appear on the neighboring rank.

## Visualization
To visualize the results, we need to allocate a global array `T_v` and buffer arrays `T_nohalo` without the overlapping halo (here with `width = 1`)
```julia
nx_v     = (size(T, 1) - 2) * dims[1] # global size of `T` without halos
ny_v     = (size(T, 2) - 2) * dims[2] # global size of `T` without halos
T_v      = zeros(nx_v, ny_v)          # initialize global `T`
T_nohalo = TA(backend)(zeros(size(T) .- 2)) # local `T` without overlapping halo
```

After each update, strip the halo from the local `T` and gather the rank-local
pieces into `T_v` on rank 0:
```julia
@views T_nohalo .= T[2:(end - 1), 2:(end - 1)]
gather!(Array(T_nohalo), T_v)
```

Visualization with GLMakie.jl, on rank 0
```julia
using GLMakie
if me == 0
    x_global = range(0, Lx, length=size(T_v,1))
    y_global = range(0, Ly, length=size(T_v,2))
    heatmap(x_global, y_global, T_v)
end
```

## Going 3D
A 3D example using MPI is found in `scripts/temperature_advection3D_MPI.jl`.
