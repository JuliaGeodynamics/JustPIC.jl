# Particle CellArrays carry one extra ghost cell per side around the `nx`-cell rank domain,
# so neighbouring ranks share 4 lines (2 halo + 2 ghost) instead of the default 2.
const PARTICLE_HALO_OVERLAP = 4

"""
    update_cell_halo!(grid::HaloArrays.Grid, x::CellArray...)

Synchronize the MPI halo of one or more `CellArray`s in place on the explicit
`HaloArrays.Grid` `grid`.

This is the `CellArray` companion to `HaloArrays.update_halo!` and is typically
used after particle coordinates or per-particle fields have changed on each
rank.

# Arguments
- `grid`: a `HaloArrays.Grid` whose `nlocal` equals the `CellArray` grid size.
- `x`: one or more `CellArray`s with the same logical grid layout.
- `overlaps`: lines shared with each neighbouring rank per dimension (default `4`).

# Notes
- Every provided `CellArray` is updated; this is convenient for
  `particles.coords`, `particles.index`, and particle field arrays returned by
  `init_cell_arrays`.
- For MPI particle advection, halo exchange is usually required before
  `move_particles!` so that particles that crossed a rank boundary are visible
  to the neighboring rank.
- With periodic boundary conditions, `update_cell_halo!` exchanges the overlap
  across the periodic domain boundaries as configured in the `HaloArrays`
  topology.
- If particles are reinjected with `inject_particles!`, refresh the halos again
  before reconstructing grid fields with `particle2grid!`.

# Example
```julia
topo = HaloArrays.topology((0, 0, 0); periods = (false, false, false))
halo = HaloArrays.grid(topo, size(particles.index))

advection!(particles, RungeKutta2(), V, dt)
update_cell_halo!(halo, particles.coords..., particle_args..., particles.index)
move_particles!(particles, particle_args)
inject_particles!(particles, particle_args)
particle2grid!(T, pT, particles)
```
"""
function update_cell_halo!(
        grid::HaloArrays.Grid{N}, x::Vararg{CellArray, NA};
        overlaps::NTuple{N, Int} = ntuple(_ -> PARTICLE_HALO_OVERLAP, Val(N)),
    ) where {N, NA}
    ni = size(x[1])
    backend = ka_backend(x[1])
    ni == grid.nlocal || throw(
        DimensionMismatch("CellArray grid size $ni does not match the HaloArrays grid size $(grid.nlocal)")
    )
    for xᵢ in x
        size(xᵢ) == ni || throw(DimensionMismatch("CellArrays must have the same grid size"))
        ka_backend(xᵢ) == backend || throw(ArgumentError("CellArrays must use the same backend"))
        HaloArrays.update_halo!(grid, xᵢ; overlaps)
    end
    return nothing
end
