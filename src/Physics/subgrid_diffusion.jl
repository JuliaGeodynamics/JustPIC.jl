"""
    SubgridDiffusionCellArrays(particles; loc = :vertex)

Allocate scratch storage used by the subgrid thermal diffusion routines.

The returned object stores old particle temperatures, per-particle temperature
increments, characteristic diffusion timescales, and a grid-sized accumulation
buffer.

`loc` selects whether the accumulation buffer should match a vertex-based
(`:vertex`) or cell-centered (`:center`) grid layout. Either way the buffer is
ghosted like `particles.xvi`/`particles.xci`.
"""
struct SubgridDiffusionCellArrays{CA, T}
    pT0::CA # particle old temperature
    pΔT::CA # particle temperature increment
    dt₀::CA # characteristic timescale `dt₀` of the local cell := ρCp / (K * (2/Δx^2 + 2/Δy^2))
    ΔT_subgrid::T # subgrid temperature increment

    function SubgridDiffusionCellArrays(particles::Particles{Backend}; loc::Symbol = :vertex) where {Backend}
        pΔT, pT0, dt₀ = init_cell_arrays(particles, Val(3))
        ni = if loc === :vertex
            size(pΔT) .+ 1
        elseif loc === :center
            size(pΔT)
        end
        ΔT = TA(Backend)(zeros(eltype(eltype(pΔT)), ni...))
        CA = typeof(pΔT)
        T = typeof(ΔT)
        return new{CA, T}(pT0, pΔT, dt₀, ΔT)
    end
end

function SubgridDiffusionCellArrays(::T) where {T}
    throw(ArgumentError("SubgridDiffusionCellArrays: $T backend not supported"))
end

"""
    subgrid_diffusion!(pT, T_grid, ΔT_grid, subgrid_arrays, particles, dt; d = 1.0)

Apply the vertex-based subgrid diffusion correction to particle temperatures.

Temperatures are interpolated from the grid to particles, relaxed using the local
subgrid model, mapped back to the grid as a correction, and then reapplied to the
particle temperatures.

# Arguments
- `pT`: particle temperature field updated in place.
- `T_grid`: source temperature on the ghosted vertex grid, sized as
  `length.(particles.xvi)`.
- `ΔT_grid`: resolved-grid temperature increment, sized `size(particles.index)`
  (`ncells .+ 2`); `ΔT_grid[I...]` is the increment at the vertex
  `getindex.(particles.xvi, I)`, so it holds the ghost vertex before the domain and
  every physical vertex, but not the ghost vertex after it.
- `subgrid_arrays`: scratch storage created with
  `SubgridDiffusionCellArrays(particles)`.
- `particles`: particle container.
- `dt`: timestep.
- `d`: dimensionless subgrid diffusion coefficient.
"""
function subgrid_diffusion!(
        pT, T_grid, ΔT_grid, subgrid_arrays, particles::Particles, dt; d = 1.0
    )
    # d = dimensionless numerical diffusion coefficient (0 ≤ d ≤ 1)
    check_subgrid_inputs(pT, T_grid, ΔT_grid, particles, particles.xvi, dt, d)
    (; pT0, pΔT, dt₀) = subgrid_arrays
    ni = size(pT)
    # scalars must match the particle-field precision (Float64 breaks Metal)
    d, dt = convert.(eltype(eltype(pT)), (d, dt))

    launch!(ka_backend(pT), memcopy_cellarray_kernel!, ni, pT0, pT)
    grid2particle!(pT, T_grid, particles)

    launch!(ka_backend(pT), subgrid_diffusion_kernel!, ni, pT, pT0, pΔT, dt₀, particles.index, d, dt)
    particle2grid!(subgrid_arrays.ΔT_subgrid, pΔT, particles)

    launch!(ka_backend(subgrid_arrays.ΔT_subgrid), update_ΔT_subgrid_kernel!, size(ΔT_grid), subgrid_arrays.ΔT_subgrid, ΔT_grid)
    grid2particle!(pΔT, subgrid_arrays.ΔT_subgrid, particles)

    launch!(ka_backend(pT), update_particle_temperature_kernel!, ni, pT, pT0, pΔT)

    return nothing
end

"""
    subgrid_diffusion_centroid!(pT, T_grid, ΔT_grid, subgrid_arrays, particles, dt; d = 1.0)

Centroid-grid variant of `subgrid_diffusion!`.

Use this when the resolved temperature field lives at cell centers instead of
vertices. `T_grid` is then the ghosted centroid field sized as
`length.(particles.xci)`, and `ΔT_grid`, of the same size, holds the increment at those
centroids, ghosts included.
"""
function subgrid_diffusion_centroid!(
        pT, T_grid, ΔT_grid, subgrid_arrays, particles::Particles, dt; d = 1.0
    )
    # d = dimensionless numerical diffusion coefficient (0 ≤ d ≤ 1)
    check_subgrid_inputs(pT, T_grid, ΔT_grid, particles, particles.xci, dt, d)
    (; pT0, pΔT, dt₀) = subgrid_arrays
    ni = size(pT)
    # scalars must match the particle-field precision (Float64 breaks Metal)
    d, dt = convert.(eltype(eltype(pT)), (d, dt))

    launch!(ka_backend(pT), memcopy_cellarray_kernel!, ni, pT0, pT)
    centroid2particle!(pT, T_grid, particles)

    launch!(ka_backend(pT), subgrid_diffusion_kernel!, ni, pT, pT0, pΔT, dt₀, particles.index, d, dt)
    particle2centroid!(subgrid_arrays.ΔT_subgrid, pΔT, particles)

    launch!(ka_backend(subgrid_arrays.ΔT_subgrid), update_ΔT_subgrid_centroid_kernel!, size(ΔT_grid) .- 2, subgrid_arrays.ΔT_subgrid, ΔT_grid)
    centroid2particle!(pΔT, subgrid_arrays.ΔT_subgrid, particles)

    launch!(ka_backend(pT), update_particle_temperature_kernel!, ni, pT, pT0, pΔT)

    return nothing
end

function check_subgrid_inputs(pT, T_grid, ΔT_grid, particles, grid, dt, d)
    0 ≤ d ≤ 1 || throw(ArgumentError("the subgrid diffusion coefficient `d` must lie in [0, 1], got $d"))
    check_finite_scalar("dt", dt)
    check_particle_field("pT", pT, particles)
    check_grid_field("T_grid", T_grid, map(length, grid), particles)
    check_backend("ΔT_grid", ΔT_grid, ka_backend(particles))
    check_precision("ΔT_grid", ΔT_grid, scalar_eltype(particles.coords[1]))
    check_resolved_grid_layout(ΔT_grid, pT)
    return nothing
end

function check_resolved_grid_layout(ΔT_grid, pT)
    return size(ΔT_grid) == size(pT) || throw(
        DimensionMismatch(
            "ΔT_grid must have the size of the ghosted cell grid, $(size(pT)), got $(size(ΔT_grid))"
        )
    )
end

@kernel function memcopy_cellarray_kernel!(A, B)
    I = @index(Global, NTuple)
    for ip in cellaxes(A)
        CAI.@index A[ip, I...] = CAI.@index(B[ip, I...])
    end
end

@kernel function subgrid_diffusion_kernel!(pT, pT0, pΔT, dt₀, index, d, dt)
    I = @index(Global, NTuple)
    for ip in cellaxes(pT)
        # early escape if there is no particle in this memory locations
        doskip(index, ip, I...) && continue

        pT0ᵢ = CAI.@index pT0[ip, I...]
        pTᵢ = CAI.@index pT[ip, I...]

        # subgrid diffusion of the i-th particle
        dt_floor = convert(typeof(dt), 1.0e-9)
        pΔTᵢ = (pTᵢ - pT0ᵢ) * (1 - exp(-d * dt / max(CAI.@index(dt₀[ip, I...]), dt_floor)))
        CAI.@index pT0[ip, I...] = pT0ᵢ + pΔTᵢ
        CAI.@index pΔT[ip, I...] = pΔTᵢ
    end
end

@kernel function update_ΔT_subgrid_kernel!(ΔTsubgrid, ΔT)
    I = @index(Global, NTuple)
    ΔTsubgrid[I...] = ΔT[I...] - ΔTsubgrid[I...]
end

# Launched over the interior cells. Ghost cells hold no particles, so `particle2centroid!`
# never writes them: each ghost takes its own resolved increment minus the particle increment
# of its interior neighbor (zero gradient), never a stale value of the buffer. Every ghost has
# exactly one interior neighbor along the directions in which it is a ghost, so each is
# written once.
@kernel function update_ΔT_subgrid_centroid_kernel!(ΔTsubgrid, ΔT)
    I = @index(Global, NTuple)
    N = length(I)
    Ii = I .+ 1
    s = ΔTsubgrid[Ii...]
    ΔTsubgrid[Ii...] = ΔT[Ii...] - s
    n = size(ΔT)
    if any(ntuple(d -> Ii[d] == 2 || Ii[d] == n[d] - 1, N))
        for o in CartesianIndices(ntuple(_ -> -1:1, N))
            J = Ii .+ Tuple(o)
            all(ntuple(d -> o[d] == 0 || J[d] == 1 || J[d] == n[d], N)) && (ΔTsubgrid[J...] = ΔT[J...] - s)
        end
    end
end

@kernel function update_particle_temperature_kernel!(pT, pT0, pΔT)
    I = @index(Global, NTuple)
    for ip in cellaxes(pT)
        CAI.@index pT[ip, I...] = CAI.@index(pT0[ip, I...]) + CAI.@index(pΔT[ip, I...])
    end
end
