## HaloGrids support for MarkerChain
#
# Under a decomposed 2D topology every rank holds the chain over its own columns,
# built from its local vertex coordinates; the ranks of a y-column hold identical
# copies. The collective operations below keep the copies consistent:
#
#   * `_update_chain_halo!`          — exchanges the x-halo of vertex-shaped chain data.
#   * `_reduce_chain_positions_y!`   — combines advected vertex positions across a
#     y-column so every vertex takes the value of the rank whose y-slab holds it.
#   * `_global_mean_height`          — mean height of the whole chain, each cell
#     counted once.
#
# Neighboring ranks share two cells (three vertices) along each decomposed direction.

"""
    chain_halo(topology::HaloGrids.Topology{2})

Build the [`ChainHalo`](@ref) of a marker chain on the 2D rank `topology`. Neighboring
ranks must share two cells along each decomposed direction, and the x direction of
`topology` must not be periodic.

Collective over `topology.comm`. Pass the result to [`init_markerchain`](@ref)
through its `halo` keyword.
"""
function chain_halo(topology::HaloGrids.Topology{2})
    topology.periods[1] &&
        throw(ArgumentError("a MarkerChain on a HaloGrids topology does not support a periodic x direction"))
    xrow = MPI.Cart_sub(topology.comm, (true, false))
    ycol = MPI.Cart_sub(topology.comm, (false, true))
    return ChainHalo(topology, xrow, ycol)
end

@inline _distributed_chain(::Nothing) = false
@inline _distributed_chain(halo::ChainHalo) = prod(halo.topology.dims) > 1

"""
    _update_chain_halo!(halo, h)

Exchange the x-halo of the chain vertex vector `h` (one entry per local grid vertex)
between neighboring ranks. No-op when `halo` is `nothing`.
"""
_update_chain_halo!(::Nothing, h) = nothing
function _update_chain_halo!(halo::ChainHalo, h::AbstractVector)
    halo.topology.dims[1] == 1 && return nothing
    lo, hi = halo.topology.neighbors[1]
    comm = halo.topology.comm
    n = length(h)
    # one entry each way; host buffers work on every backend and need no GPU-aware MPI
    send_lo, send_hi, recv_lo, recv_hi = ntuple(_ -> Vector{eltype(h)}(undef, 1), Val(4))
    copyto!(send_lo, 1, h, 3, 1)
    copyto!(send_hi, 1, h, n - 2, 1)
    MPI.Sendrecv!(send_lo, recv_hi, comm; dest = lo, source = hi)
    MPI.Sendrecv!(send_hi, recv_lo, comm; dest = hi, source = lo)
    HaloGrids.has_neighbor(lo) && copyto!(h, 1, recv_lo, 1, 1)
    HaloGrids.has_neighbor(hi) && copyto!(h, n, recv_hi, 1, 1)
    return nothing
end

"""
    _update_rock_fraction_halo!(halo, ratios)

Exchange the halos of the rock fractions `ratios.center`, `ratios.vertex`, `ratios.Vx`
and `ratios.Vy` between neighboring ranks. No-op when `halo` is `nothing`.
"""
_update_rock_fraction_halo!(::Nothing, ratios) = nothing
function _update_rock_fraction_halo!(halo::ChainHalo, ratios)
    nc = size(ratios.center)
    # shortcut: builds a HaloGrids grid (and its buffers) per call; cache it in ChainHalo if it shows in profiles
    grid = HaloGrids.grid(halo.topology, nc)
    for A in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        # two shared cells, plus one line per extra entry of a staggered array
        _overlap_exchange!(grid, A, size(A) .- nc .+ 2)
    end
    return nothing
end

_overlap_exchange!(grid, A::CellArray, overlaps) = HaloGrids.update_halo!(grid, A; overlaps)
_overlap_exchange!(grid, A::AbstractArray, overlaps) =
    HaloGrids.update_halo!(grid, HaloGrids.field(A; overlaps))

"""
    _owned_cells(halo, nx)

Local cells, out of `nx`, that this rank counts along x: all of them except the overlap
cell on each side shared with another rank, so every global cell belongs to exactly
one rank of an x-row.
"""
_owned_cells(::Nothing, nx::Integer) = 1:nx
function _owned_cells(halo::ChainHalo, nx::Integer)
    (; coords, dims) = halo.topology
    first = coords[1] == 0 ? 1 : 2
    last = coords[1] == dims[1] - 1 ? nx : nx - 1
    return first:last
end

"""
    _global_mean_height(halo, h, xv)

Width-weighted mean of the chain heights `h` at the vertices `xv`, over the whole
distributed chain. Equals [`mean_height`](@ref) when the chain is not distributed.
"""
function _global_mean_height(halo, h, xv)
    _distributed_chain(halo) || return mean_height(h, xv)
    cells = _owned_cells(halo, length(h) - 1)
    widths = @views xv[cells .+ 1] .- xv[cells]
    local_sum = sum(@views (h[cells] .+ h[cells .+ 1]) .* widths)
    local_width = sum(widths)
    total_sum = MPI.Allreduce(local_sum, +, halo.xrow)
    total_width = MPI.Allreduce(local_width, +, halo.xrow)
    return total_sum / (2 * total_width)
end

"""
    _reduce_chain_positions_y!(halo, px, py, h, yv)

Combine the advected chain vertex positions `(px, py)` across the y-column of a
decomposed topology. `h` holds the vertex heights before advection and `yv` the
local y-coordinates of the vertices of the velocity grid.

Each rank only has the velocity of its own y-slab, so a vertex is owned by the ranks
whose slab, without the overlap cell on each side shared with another rank, holds its
starting height. An `Allreduce` over the y-column recovers the owners' positions by
weighted average; ranks sharing a vertex hold identical positions, so the average is
exact up to rounding. Raises on every rank when a vertex lies outside every slab, or
when an owned vertex is advected out of the local velocity grid across a rank
boundary. No-op when `halo` is `nothing`.
"""
_reduce_chain_positions_y!(::Nothing, px, py, h, yv) = nothing
function _reduce_chain_positions_y!(halo::ChainHalo, px, py, h, yv)
    (; coords, dims, comm) = halo.topology
    below, above = coords[2] > 0, coords[2] < dims[2] - 1
    # `yv` is increasing; reductions read its entries without scalar indexing
    ymin, ymax = minimum(yv), maximum(yv)
    lo = below ? minimum(@view yv[2:end]) : ymin
    hi = above ? maximum(@view yv[1:(end - 1)]) : ymax
    T = eltype(px)
    w = similar(px)
    @. w = ifelse((lo ≤ h) & (h ≤ hi), one(T), zero(T))
    # beyond the local velocity grid this rank has no velocity; checks the end point
    # of the trajectory only, not its intermediate stages
    too_far = mapreduce(|, w, py) do wi, yi
        (wi > 0) & ((below & (yi < ymin)) | (above & (yi > ymax)))
    end

    if dims[2] > 1
        # non-owners may hold non-finite extrapolations; zero them, not scale them
        @. px = ifelse(w > 0, px, zero(T))
        @. py = ifelse(w > 0, py, zero(T))
        # MPI reads device buffers without ordering against the task's stream
        KernelAbstractions.synchronize(ka_backend(px))
        MPI.Allreduce!(px, +, halo.ycol)
        MPI.Allreduce!(py, +, halo.ycol)
        MPI.Allreduce!(w, +, halo.ycol)
    end
    outside, too_far = MPI.Allreduce([any(iszero, w), too_far], |, comm)
    outside && throw(ArgumentError("MarkerChain lies outside every local vertical velocity slab"))
    too_far && error("a MarkerChain vertex left its rank's local grid along y in one step; reduce dt")
    if dims[2] > 1
        px ./= w
        py ./= w
    end
    return nothing
end

# One entry of a possibly device-resident vector, without scalar indexing.
_entry(a, i) = minimum(view(a, i:i))

"""
    _check_chain_remap(halo, h_new, px, xv)

Raise when the remapped chain heights `h_new` are not valid, on every rank at once
under a decomposed topology. `px` holds the advected x-positions of the local
vertices `xv`.

A distributed chain is remapped from the local vertices only, so the source of every
vertex this rank owns must lie between the advected local end vertices; it does
whenever no vertex moves more than one cell. Overlap vertices are refreshed by the
halo exchange and are not checked.
"""
function _check_chain_remap(halo, h_new, px, xv)
    if !_distributed_chain(halo)
        all(isfinite, h_new) || error(
            "Marker-chain remapping found non-finite trajectories or crossed vertices; reduce dt and check the velocity field"
        )
        return nothing
    end
    (; coords, dims, comm) = halo.topology
    cells = _owned_cells(halo, length(h_new) - 1)
    owned = first(cells):(last(cells) + 1)
    too_far = (coords[1] > 0 && _entry(xv, first(owned)) ≤ _entry(px, firstindex(px))) ||
        (coords[1] < dims[1] - 1 && _entry(xv, last(owned)) ≥ _entry(px, lastindex(px)))
    nonfinite = !all(isfinite, @view h_new[owned])
    too_far, nonfinite = MPI.Allreduce([too_far, nonfinite], |, comm)
    too_far && error("a MarkerChain vertex moved more than one cell along x in one step; reduce dt")
    nonfinite && error(
        "Marker-chain remapping found non-finite trajectories or crossed vertices; reduce dt and check the velocity field"
    )
    return nothing
end

# Lagrangian chain markers would have to move between ranks, which is not implemented,
# and each rank only has the velocity of its own y-slab.
function _check_serial_chain_path(halo, name)
    _distributed_chain(halo) && throw(
        ArgumentError("$name does not support a decomposed topology; use semilagrangian_advection_markerchain!")
    )
    return nothing
end

# A periodic chain wraps within its local arrays, which hold the whole period only when the x
# direction is not split across ranks.
function _check_periodic_chain(halo, periodic::Bool)
    periodic && !isnothing(halo) && halo.topology.dims[1] > 1 &&
        throw(ArgumentError("periodic_1 requires the x direction of the topology on a single rank"))
    return nothing
end
