## HaloGrids halo + z-column support for MarkerSurface
#
# The surface topography is a 2D vertex array (nx+1, ny+1) with no z dimension,
# so under a decomposed 3D topology it is replicated on every z-rank of a
# column. Two collective operations keep the replicas consistent and correct:
#
#   * `update_surface_halo!`        — exchanges the topography's x/y halos on the
#     x/y plane sub-topology (z is never touched).
#   * `reduce_surface_velocity_z!`  — under z-decomposition, combines the
#     interpolated surface velocities across the z-column so every node picks up
#     the value from the rank whose z-slab actually contains the surface.

"""
    surface_halo(topology::HaloGrids.Topology{3}, nlocal::NTuple{2, Int}; overlaps = (3, 3))

Build the [`SurfaceHalo`](@ref) of a surface whose rank-local vertex array has size
`nlocal = (nx + 1, ny + 1)` on the 3D rank `topology`. `overlaps` is the number of
vertex lines neighbouring ranks share in x and y: `3` for a rank domain of `nx`
cells that overlaps its neighbours by two lines.

Collective over `topology.comm`. Pass the result to [`init_marker_surface`](@ref)
through its `halo` keyword.
"""
function surface_halo(
        topology::HaloGrids.Topology{3}, nlocal::NTuple{2, Int}; overlaps::NTuple{2, Int} = (3, 3)
    )
    plane = HaloGrids.subtopology(topology, (true, true, false))
    # one grid for nodal and cell fields: HaloGrids sizes staggered fields by their overlaps
    grid = HaloGrids.grid(plane, nlocal .- overlaps .+ 2)
    zcomm = MPI.Cart_sub(topology.comm, (false, false, true))
    return SurfaceHalo(topology, grid, zcomm, overlaps)
end

"""
    update_surface_halo!(surf::MarkerSurface)

Exchange the x/y MPI halo of `surf.topo` between neighbouring ranks of the
`SurfaceHalo` `surf` was built with. No-op for a surface without one (serial runs).

Called automatically at the end of `advect_surface_topo!`,
`smooth_surface_max_angle!`;
only needed explicitly after modifying `surf.topo` by hand.

# Notes
- `surf` must be built from the *local* (rank) vertex coordinates.
- Under MPI, take the periodicity from the `HaloGrids` topology and leave
  `surf.periodic_1/periodic_2` as `false`; the local periodic flags wrap within
  the rank-local array.
"""
function update_surface_halo!(surf::MarkerSurface)
    _update_surface_halo!(surf.halo, surf.topo)
    return nothing
end

"""
    _update_surface_halo!(halo, fields...)

Exchange the x/y halo of nodal (vertex-sized) surface `fields`. No-op when `halo`
is `nothing`.
"""
_update_surface_halo!(::Nothing, fields...) = nothing
function _update_surface_halo!(halo::SurfaceHalo, fields...)
    _surface_exchange!(halo.grid, halo.overlaps, fields...)
    return nothing
end

"""
    _update_surface_cell_halo!(halo, fields...)

Exchange the x/y halo of cell-centered surface `fields`. No-op when `halo` is
`nothing`.
"""
_update_surface_cell_halo!(::Nothing, fields...) = nothing
function _update_surface_cell_halo!(halo::SurfaceHalo, fields...)
    _surface_exchange!(halo.grid, halo.overlaps .- 1, fields...)
    return nothing
end

function _surface_exchange!(grid, overlaps, fields::AbstractArray...)
    wrapped = map(f -> HaloGrids.field(f; halowidths = (1, 1), overlaps), fields)
    HaloGrids.update_halo!(grid, wrapped...)
    return nothing
end

"""
    _surface_collective_failure(halo, local_failure)

Reduce a local failure flag over the ranks of `halo` so every rank takes the same
branch. Without the reduction a rank-local failure would throw on one rank only
and deadlock the others in the next collective.
"""
@inline _surface_collective_failure(::Nothing, local_failure) = local_failure
@inline function _surface_collective_failure(halo::SurfaceHalo, local_failure)
    return MPI.Allreduce(local_failure, |, halo.topology.comm)
end

"""
    reduce_surface_velocity_z!(surf::MarkerSurface, zg)

Combine the interpolated surface velocities (`surf.vx/vy/vz`) across a z-column
of a decomposed global grid, and check that the surface lies within the vertical
extent of the velocity grid.

`zg` is the rank-local z vertex coordinate array/range of `Vz`. Its range is the
tightest of the three component grids, so a surface inside it also lies inside
the extended-center z grids of `Vx` and `Vy`.

Under z-decomposition each rank only interpolated the surface nodes inside its
own slab. Each rank marks a node as "owned" when `topo[i,j]` lies within its
local z-extent, contributes `(v·owned, owned)`, and an `Allreduce` over the
z-column recovers the value by weighted average. Nodes bracketed by two ranks
(shared overlap cells) hold identical velocities, so the average is exact.

Serial runs and grids with a single z-rank need no combining, since one slab
spans the whole vertical extent; the surface is still checked against it.

A node lying outside every slab has no interpolated velocity to recover and
raises — `_interp_vel_component` would otherwise clamp it to the boundary cell.
Every form of the check is reduced across the ranks so they raise together.
"""
function reduce_surface_velocity_z!(surf::MarkerSurface, zg)
    zlo, zhi = _z_extent(zg)
    local_outside = minimum(surf.topo) < zlo || maximum(surf.topo) > zhi
    halo = surf.halo
    if isnothing(halo)
        local_outside &&
            throw(ArgumentError("MarkerSurface lies outside the vertical velocity grid"))
        return nothing
    end
    comm = halo.topology.comm
    if halo.topology.dims[3] == 1
        MPI.Allreduce(local_outside, |, comm) &&
            throw(ArgumentError("MarkerSurface lies outside the vertical velocity grid on at least one rank"))
        return nothing
    end

    T = eltype(surf.topo)

    # Ownership weight, computed on-device: 1 where this rank's z-slab brackets the
    # surface node, 0 otherwise. Fused broadcast → one kernel, one array, no host copy.
    w = surf.z_ownership
    @. w = ifelse((zlo ≤ surf.topo) & (surf.topo ≤ zhi), one(T), zero(T))

    # Mask each velocity component in place (on device).
    surf.vx .*= w
    surf.vy .*= w
    surf.vz .*= w
    # MPI reads device buffers without ordering against the task's stream
    KernelAbstractions.synchronize(ka_backend(w))

    # Sum owned contributions across the z-column, straight on the device arrays
    # (GPU-aware MPI when enabled).
    zcomm = halo.zcomm
    MPI.Allreduce!(surf.vx, +, zcomm)
    MPI.Allreduce!(surf.vy, +, zcomm)
    MPI.Allreduce!(surf.vz, +, zcomm)
    MPI.Allreduce!(w, +, zcomm)

    unowned = MPI.Allreduce(any(iszero, w), |, comm)
    unowned && throw(ArgumentError("MarkerSurface lies outside every local vertical velocity slab"))

    # Weighted average → the owning rank's value (overlap ranks agree, so exact).
    surf.vx ./= w
    surf.vy ./= w
    surf.vz ./= w
    return nothing
end

# Local z-slab extent as scalars. `minimum`/`maximum` are GPU-friendly reductions
# (no scalar indexing, no host copy) and return the slab bounds for a monotonic
# z coordinate — cheap on the tiny (length nz+1) z line for ranges and arrays alike.
@inline _z_extent(zg) = (minimum(zg), maximum(zg))
