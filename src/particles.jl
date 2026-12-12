"""
    AbstractParticles

Supertype of the JustPIC containers: [`Particles`](@ref), [`PassiveMarkers`](@ref),
[`MarkerChain`](@ref), [`MarkerSurface`](@ref), and [`PhaseRatios`](@ref).
"""
abstract type AbstractParticles end

"""
    Particles{Backend, N, I, T1, T2, D, V} <: AbstractParticles

Main particle container used by JustPIC for material points stored cell-by-cell
in `CellArray`s.

`coords` is an `N`-tuple of particle-coordinate arrays, `index` marks which
slots are active inside each cell, `nxcell` is the target initial occupancy per
cell, and `min_xcell`/`max_xcell` define the occupancy range used by injection
and cleanup routines.

Use `init_particles` to construct this type instead of calling the inner
constructor directly.
"""
struct Particles{Backend, N, I, T1, T2, D, V} <: AbstractParticles
    coords::NTuple{N, T1}              # particle coordinates
    index::T2                          # BitArray (true if particle in that memory space)
    nxcell::I                          # initial particles per cell
    max_xcell::I                       # max particles per cell
    min_xcell::I                       # min particles per cell
    np::I                              # initial storage capacity, not live occupancy
    di::D                              # grid spacing
    _di::D                             # inverse grid spacing
    xci::NTuple{N, V}                  # cell-centered grid
    xvi::NTuple{N, V}                  # vertex-centered grid
    xi_vel::NTuple{N, NTuple{N, V}} # velocity grid

    function Particles(
            ::Type{B},
            coords::NTuple{N, Any},
            index::T2,
            nxcell::I,
            max_xcell::I,
            min_xcell::I,
            np::I,
            di::D,
            _di::D,
            xci::NTuple{N, Any},
            xvi::NTuple{N, Any},
            xi_vel::NTuple{N, NTuple{N, Any}},
        ) where {B, N, I, T2, D}
        T1 = eltype(coords)
        V = eltype(xci)
        return new{B, N, I, T1, T2, D, V}(coords, index, nxcell, max_xcell, min_xcell, np, di, _di, xci, xvi, xi_vel)
    end
end

function Particles(coords, index::CPUCellArray, nxcell, max_xcell, min_xcell, np, di, _di, xci, xvi, xi_vel)
    return Particles(CPU, coords, index, nxcell, max_xcell, min_xcell, np, di, _di, xci, xvi, xi_vel)
end

"""
    ChainHalo

MPI exchange context of a [`MarkerChain`](@ref), built by [`chain_halo`](@ref).
It holds the 2D rank topology and the communicators of this rank's x-row and
y-column.
"""
struct ChainHalo
    topology::HaloGrids.Topology{2}
    xrow::MPI.Comm
    ycol::MPI.Comm
end

"""
    MarkerChain{Backend,N,I,T1,T2,T3,TV} <: AbstractParticles

Container for a 2D marker chain used to represent a free surface or topographic
interface as a single-valued height field `y = h(x)`.

Markers are bucketed into the columns of a 1D grid (`cell_vertices`) using the same
`CellArray` layout as `Particles`: each column holds up to `max_xcell` marker slots,
and a boolean occupancy mask marks which are live.

# Fields
- `coords::NTuple{N,T1}`: marker coordinates, one `CellArray` per dimension. In 2D
  `coords[1]` is `x` and `coords[2]` is `y`. Empty slots hold `NaN`.
- `coords0::NTuple{N,T1}`: marker coordinates from the previous time step.
- `h_vertices::T2`: topography sampled at the grid vertices (current step).
- `h_vertices0::T2`: topography at the vertices from the previous step; used by
  `advect_markerchain!`/`semilagrangian_advection_markerchain!` to conserve the mean height.
- `cell_vertices::TV`: the horizontal grid `xv` that defines the columns. It must be
  finite and strictly increasing; the spacing may be non-uniform, in which case every
  operation resolves each column's width from its own pair of vertices.
- `index::T3`: per-slot occupancy mask (`true` ⟺ the matching `coords` slot is live).
- `min_xcell`, `max_xcell::I`: the minimum and maximum number of markers allowed per
  column; `resample!` refills depleted columns back up to `min_xcell`.
- `halo::Union{Nothing, ChainHalo}`: MPI exchange context, `nothing` in serial runs.

# Invariants
- A slot is live iff its mask entry is `true`; live slots have finite coordinates and
  empty slots are `NaN`.
- Marker precision follows `eltype(cell_vertices)`/the initial elevation, so a `Float32`
  grid yields `Float32` markers (needed on Metal, which has no `Float64`).

Use [`init_markerchain`](@ref) to create a chain, [`fill_chain_from_chain!`](@ref) or
[`fill_chain_from_vertices!`](@ref) to overwrite its geometry, and
[`advect_markerchain!`](@ref) or [`semilagrangian_advection_markerchain!`](@ref) to evolve
it in time.
"""
struct MarkerChain{Backend, N, I, T1, T2, T3, TV} <: AbstractParticles
    coords::NTuple{N, T1}    # current x-coord in 2D, (x,y)
    coords0::NTuple{N, T1}   # x-coord in 2D, (x,y) from the previous time step
    h_vertices::T2          # topography at the vertices of the grid (current)
    h_vertices0::T2         # topography at the vertices of the grid (previous timestep)
    cell_vertices::TV
    index::T3
    max_xcell::I
    min_xcell::I
    halo::Union{Nothing, ChainHalo}

    function MarkerChain(
            ::Type{B},
            coords::NTuple{N, Any},
            coords0::NTuple{N, Any},
            h_vertices::T2,
            h_vertices0::T2,
            cell_vertices::TV,
            index::T3,
            max_xcell::I,
            min_xcell::I,
            halo = nothing,
        ) where {B, N, I, T2, T3, TV}
        T1 = eltype(coords)
        return new{B, N, I, T1, T2, T3, TV}(
            coords,
            coords0,
            h_vertices,
            h_vertices0,
            cell_vertices,
            index,
            max_xcell,
            min_xcell,
            halo,
        )
    end
end

function MarkerChain(coords, index::CPUCellArray, cell_vertices, min_xcell, max_xcell)
    _validate_chain_grid(cell_vertices)
    coords0 = deepcopy.(coords)
    T = eltype(eltype(coords[1]))
    h_vertices = zeros(T, length(cell_vertices))
    chain = MarkerChain(
        CPU,
        coords,
        coords0,
        h_vertices,
        copy(h_vertices),
        cell_vertices,
        index,
        max_xcell,
        min_xcell,
    )
    compute_topography_vertex!(chain)
    copyto!(chain.h_vertices0, chain.h_vertices)
    return chain
end

"""
    SurfaceHalo

MPI exchange context of a [`MarkerSurface`](@ref), built by [`surface_halo`](@ref).
It holds the 3D rank topology, the x/y plane grid shared by nodal and
cell-centered surface arrays, the z-column communicator and the number of lines
neighbouring ranks share in x and y for nodal arrays.
"""
struct SurfaceHalo
    topology::HaloGrids.Topology{3}
    grid::HaloGrids.Grid{2}
    zcomm::MPI.Comm
    overlaps::NTuple{2, Int}
end

"""
    MarkerSurface{Backend, T2, TV, TB, TW} <: AbstractParticles

A 3D free surface tracker using a structured marker grid.
The surface is represented as a 2D grid of topography values (z-heights) at corner nodes.

# Fields
- `topo::T2`       — topography (z-elevation) at grid vertices, size `(nx+1, ny+1)`
- `topo0::T2`      — topography from the previous time step
- `vx::T2`         — x-velocity interpolated to surface nodes
- `vy::T2`         — y-velocity interpolated to surface nodes
- `vz::T2`         — z-velocity interpolated to surface nodes
- `xv::TV`         — x-coordinates of surface grid vertices
- `yv::TV`         — y-coordinates of surface grid vertices
- `periodic_1::Bool` — periodic boundary in x
- `periodic_2::Bool` — periodic boundary in y
- `advection_valid::TB` — persistent validity mask for topography advection
- `smoothing_cell_topo::TW` — persistent cell-centered smoothing workspace
- `smoothing_steep::TB` — persistent steep-cell mask
- `z_ownership::TW` — persistent z-column ownership weights
- `halo::Union{Nothing, SurfaceHalo}` — MPI exchange context, `nothing` in serial runs
"""
struct MarkerSurface{Backend, T2, TV, TB, TW} <: AbstractParticles
    topo::T2             # topography at grid vertices (nx+1) x (ny+1)
    topo0::T2            # previous-timestep topography
    vx::T2               # surface velocity x-component at vertices
    vy::T2               # surface velocity y-component at vertices
    vz::T2               # surface velocity z-component at vertices
    xv::TV               # x vertex coordinates
    yv::TV               # y vertex coordinates
    periodic_1::Bool     # periodic BC in x direction
    periodic_2::Bool     # periodic BC in y direction
    advection_valid::TB
    smoothing_cell_topo::TW
    smoothing_steep::TB
    z_ownership::TW
    halo::Union{Nothing, SurfaceHalo}

    function MarkerSurface(
            ::Type{B},
            topo, topo0,
            vx, vy, vz,
            xv, yv,
            periodic_1, periodic_2,
            halo = nothing,
        ) where {B}
        nx1, ny1 = size(topo)
        advection_valid = similar(topo, Bool)
        smoothing_cell_topo = similar(topo, nx1 - 1, ny1 - 1)
        smoothing_steep = similar(topo, Bool, nx1 - 1, ny1 - 1)
        z_ownership = similar(topo)
        fill!(advection_valid, false)
        fill!(smoothing_cell_topo, zero(eltype(topo)))
        fill!(smoothing_steep, false)
        fill!(z_ownership, zero(eltype(topo)))
        return MarkerSurface(
            B,
            topo, topo0, vx, vy, vz, xv, yv,
            periodic_1, periodic_2,
            advection_valid, smoothing_cell_topo, smoothing_steep, z_ownership, halo,
        )
    end

    function MarkerSurface(
            ::Type{B},
            topo, topo0,
            vx, vy, vz,
            xv, yv,
            periodic_1, periodic_2,
            advection_valid, smoothing_cell_topo, smoothing_steep, z_ownership,
            halo,
        ) where {B}
        return new{
            B, typeof(topo), typeof(xv), typeof(advection_valid),
            typeof(smoothing_cell_topo),
        }(
            topo, topo0, vx, vy, vz, xv, yv,
            periodic_1, periodic_2,
            advection_valid, smoothing_cell_topo, smoothing_steep, z_ownership, halo,
        )
    end
end

function MarkerSurface(topo, topo0, vx, vy, vz, xv, yv, periodic_1, periodic_2)
    return MarkerSurface(
        CPU,
        topo, topo0, vx, vy, vz,
        xv, yv,
        periodic_1, periodic_2,
    )
end

"""
    PassiveMarkers{Backend,T} <: AbstractParticles

Lightweight particle container for passive tracers that only store coordinates.

Unlike `Particles`, passive markers do not keep per-cell occupancy metadata and
are intended for tracer-style advection and interpolation workflows where the
markers do not feed back into the simulation.

Use `init_passive_markers` to construct this type.
"""
struct PassiveMarkers{Backend, T} <: AbstractParticles
    coords::T
    np::Int64

    function PassiveMarkers(::Type{B}, coords::NTuple) where {B}
        # np = length(coords[1].data)
        np = length(coords[1])
        return new{B, typeof(coords)}(coords, np)
    end
    function PassiveMarkers(::Type{B}, coords::AbstractArray) where {B}
        np = length(coords)
        return new{B, typeof(coords)}(coords, np)
    end
end

function PassiveMarkers(coords::Union{AbstractArray, NTuple})
    return PassiveMarkers(CPU, coords)
end

# useful functions

unwrap_abstractarray(x::AbstractArray) = typeof(x).name.wrapper

# Markers are bucketed into columns by looking their x-coordinate up in `cell_vertices`,
# which requires the vertices to bracket every column unambiguously. The spacing between
# them is free.
function _validate_chain_grid(xv)
    ncells = length(xv) - 1
    ncells > 0 || throw(ArgumentError("cell_vertices must contain at least two vertices"))

    spacings = diff(xv)
    all(isfinite, spacings) && minimum(spacings) > zero(eltype(spacings)) ||
        throw(ArgumentError("MarkerChain cell_vertices must be finite and strictly increasing"))

    return nothing
end

@inline _is_uniform_grid(::AbstractRange) = true

function _is_uniform_grid(xv::AbstractVector)
    spacings = diff(xv)
    dx = sum(spacings) / length(spacings)
    T = typeof(dx)
    tolerance = convert(T, 32) * eps(T) *
        max(abs(dx), abs(minimum(spacings)), abs(maximum(spacings)))

    return maximum(abs.(spacings .- dx)) ≤ tolerance
end

@inline count_particles(p::AbstractParticles, icell::Vararg{Int, N}) where {N} =
    count(p.index[icell...])

"""
    cell_length(chain::MarkerChain, i::Integer)
    cell_length(chain::MarkerChain)

Return the horizontal width of column `i` of a 2D marker chain, that is
`chain.cell_vertices[i + 1] - chain.cell_vertices[i]`.

The one-argument method returns the width shared by every column, and is therefore defined
only when `chain.cell_vertices` is uniformly spaced; on a refined grid it throws an
`ArgumentError`.
"""
@inline cell_length(p::MarkerChain{B, 2}, i::Integer) where {B} = cell_width(p.cell_vertices, i)

function cell_length(p::MarkerChain{B, 2}) where {B}
    xv = p.cell_vertices
    _is_uniform_grid(xv) || throw(
        ArgumentError(
            "cell_vertices are not uniformly spaced, so the chain has no single cell " *
                "length; use cell_length(chain, i) for the width of column i"
        )
    )
    return sum(diff(xv)) / (length(xv) - 1)
end
@inline cell_length_x(p::MarkerChain{B, 3}) where {B} =
    p.cell_vertices[1][2] - p.cell_vertices[1][1]
@inline cell_length_y(p::MarkerChain{B, 3}) where {B} =
    p.cell_vertices[2][2] - p.cell_vertices[2][1]

@inline cell_x(p::AbstractParticles, icell::Vararg{Int, N}) where {N} = p.coords[1][icell...]
@inline cell_y(p::AbstractParticles, icell::Vararg{Int, N}) where {N} = p.coords[2][icell...]
@inline cell_z(p::AbstractParticles, icell::Vararg{Int, N}) where {N} = p.coords[3][icell...]

"""
    cell_index(x, dx)
    cell_index(x, xv)
    cell_index(x, xv, dx)

Return the one-based parent-cell index containing coordinate `x`.

The overloads support regular grids defined by a scalar spacing `dx`, as well as
shifted or nonzero-origin grids defined by a coordinate vector `xv`.

For tuple-valued coordinates, the tuple overload returns one cell index per
dimension.
"""
@inline cell_index(xᵢ::T, dxᵢ::T) where {T} = abs(unsafe_trunc(Int, trunc(xᵢ / dxᵢ))) + 1
# `unsafe_trunc` above avoids the throwing `Int(::AbstractFloat)` conversion: the throw
# path boxes the float argument into an `InexactError`, which GPUs without
# `Float64`/exception support (Metal) cannot compile. For in-grid particles the
# quotient is a small finite value, so the result is identical to `Int(trunc(·))`.
@inline cell_index(xᵢ::T, xvᵢ::AbstractVector{T}) where {T} =
    cell_index(xᵢ, xvᵢ, abs(xvᵢ[2] - xvᵢ[1]))

# generic one that works for any grid
@inline function cell_index(xᵢ::T, xvᵢ::AbstractVector{T}, dxᵢ::T) where {T}
    xv₀ = first(xvᵢ)
    if iszero(xv₀)
        return cell_index(xᵢ, dxᵢ)
    else
        return cell_index(xᵢ - xv₀, dxᵢ)
    end
end

@inline function cell_index(x::NTuple{N, Any}, xv::NTuple{N, AbstractVector}) where {N}
    return ntuple(Val(N)) do i
        Base.@_inline_meta
        cell_index(x[i], xv[i])
    end
end
