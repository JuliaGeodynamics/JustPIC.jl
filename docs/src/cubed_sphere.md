# Cubed-sphere shells

Particles in a spherical shell meshed as a cubed sphere: six panels, each the logical unit cube
`(s, a, b) ∈ [0, 1]³`. Here `s` is the radial coordinate (radius `r₀ + s (r₁ − r₀)`) and `(a, b)` are the
equiangular gnomonic coordinates of the panel. The panel point `(a, b)` lies in the direction

```math
d \propto n + \tan\alpha\, e_1 + \tan\beta\, e_2, \qquad \alpha = (2a - 1)\,\pi/4,\quad \beta = (2b - 1)\,\pi/4,
```

where `(n, e₁, e₂)` is the panel frame ([`CubedSphereFrames`](@ref)).

Each panel holds an ordinary [`Particles`](@ref) container in these logical coordinates. Advection, interpolation,
phase ratios and injection therefore work panel by panel, unchanged. The new parts are:

- velocity grids that extend `halo` cells past the panel edges ([`cubedsphere_velocity_grids`](@ref)), so a particle
  that crosses an edge keeps a finite velocity;
- [`exchange_crossers!`](@ref), which moves such particles to the panel that contains them and converts their
  coordinates. The cube corners need no special case.

## Workflow

```julia
nr, n, halo = 16, 32, 2
cs = init_cubedsphere_particles(backend, 24, 48, 12, nr, n; halo, T = Float64)
phases = ntuple(p -> init_cell_arrays(cs.panels[p], Val(1)), 6)

# per time step, with V[p] = (ṡ, ȧ, ḃ) of panel p on cubedsphere_velocity_grids(nr, n; halo)
for p in 1:6
    advection!(cs.panels[p], RungeKutta2(), V[p], dt)
    move_particles!(cs.panels[p], phases[p])
end
exchange_crossers!(cs, phases)
for p in 1:6
    inject_particles!(cs.panels[p], phases[p])
end
```

The velocity is the logical (contravariant) velocity of the panel: `ȧ = ∇a ⋅ v`, and likewise for `ṡ` and `ḃ`. The
caller provides it on the extended grids, with the halo filled from the neighbouring panels. Two conditions apply:

- **Time step.** Each step must keep every particle within one cell of its parent cell (CFL ≤ 1).
- **Particle capacity.** The equiangular cells differ in volume, so the number of particles per cell changes as
  particles move between panel centres and corners. Leave room in `max_xcell`.

The exchange is a pull, as `move_particles!` is. Every boundary cell of a panel copies the crossing particles that
land in it, taken from a precomputed list of nearby boundary cells of the neighbouring panels. Then every panel
deletes its crossing particles. A cell writes only to itself. `exchange_crossers!` returns three counts:

- `crossed`: the particles that left their panel;
- `moved`: the particles transferred to another panel;
- `dropped`: the particles whose destination cell was full.

If `crossed > moved + dropped`, the time step was too large.

## Panel geometry

The panel maps are defined in [GridGeometryUtils.jl](https://github.com/albert-de-montserrat/GridGeometryUtils.jl) and re-exported by JustPIC.

```@docs
CubedSphereFrames
cubedsphere_direction
cubedsphere_locate
```

## Particles

```@docs
CubedSphereParticles
init_cubedsphere_particles
cubedsphere_velocity_grids
exchange_crossers!
```
