"""
    advection_LinP!(particles, method, V, dt; periodic_1=false, periodic_2=false, periodic_3=false)

Advect particles using the linear-plus-pressure (`LinP`) velocity interpolation
scheme.

This variant uses the same time integrators as `advection!` but evaluates
velocities with the `LinP` reconstruction near staggered pressure points.

This method is useful when you want the interpolation behavior described in the
velocity-interpolation documentation under `LinP`.

Periodic keywords have the same meaning as in `advection!` and must also be
passed to the subsequent `move_particles!` call.
"""
advection_LinP!(
    particles::Particles,
    method::AbstractAdvectionIntegrator,
    V,
    dt,
    ;
    periodic_1 = false,
    periodic_2 = false,
    periodic_3 = false,
) = advection_LinP!(
    particles,
    method,
    V,
    particles.xi_vel,
    dt,
    particles.di.velocity,
    ;
    periodic_1 = periodic_1,
    periodic_2 = periodic_2,
    periodic_3 = periodic_3,
)

function advection_LinP!(
        particles::Particles,
        method::AbstractAdvectionIntegrator,
        V,
        grid_vi::NTuple{N, NTuple{N}},
        dt,
        dxi;
        periodic_1 = false,
        periodic_2 = false,
        periodic_3 = false,
    ) where {N}
    interpolation_fn = interp_velocity2particle_LinP

    (; coords, index) = particles
    N == 2 && periodic_3 && throw(ArgumentError("periodic_3 is only valid for 3D particles"))
    check_advection_inputs(particles, method, V, grid_vi, dt)
    # compute some basic stuff
    ni = inner_size(index)
    # compute local limits (i.e. domain or MPI rank limits)
    local_limits = inner_limits(grid_vi)
    periodicity = periodic_1, periodic_2, periodic_3
    domain_limits = physical_domain_limits(particles)

    # recast integrator/timestep to the particle precision (see advection!)
    Tc = eltype(eltype(coords[1]))
    method = set_precision(method, Tc)
    dt = convert(Tc, dt)

    # launch parallel advection kernel
    launch!(
        ka_backend(particles), advection_kernel_LinP!, ni,
        coords, method, V, index, grid_vi, local_limits, dxi, dt, interpolation_fn,
        periodicity, domain_limits
    )

    return nothing
end

# DIMENSION AGNOSTIC KERNELS

@kernel function advection_kernel_LinP!(
        p,
        method::AbstractAdvectionIntegrator,
        V::NTuple{N},
        index,
        grid,
        local_limits,
        dxi,
        dt,
        interpolation_fn::F,
        periodicity,
        domain_limits,
    ) where {N, F}
    I = @index(Global, NTuple)
    I_inner = I .+ 1
    cached_grid = cache_cell_nodes(grid, I_inner)

    # iterate over particles in the I-th cell
    for ipart in cellaxes(index)
        # skip if particle does not exist in this memory location
        doskip(index, ipart, I_inner...) && continue
        # extract particle coordinates
        pᵢ = get_particle_coords(p, ipart, I_inner...)
        # advect particle
        pᵢ_new = advect_particle(
            method, pᵢ, V, cached_grid, local_limits, dxi, dt, interpolation_fn, I_inner,
            periodicity, domain_limits
        )
        # update particle coordinates
        fill_particle!(p, pᵢ_new, ipart, I_inner)
    end
end

@inline function interp_velocity2particle_LinP(
        particle_coords::NTuple{N}, grid_vi, local_limits, dxi, V::NTuple{N}, idx::NTuple{N}
    ) where {N}
    return ntuple(Val(N)) do i
        Base.@_inline_meta
        local_lims = local_limits[i]
        v = if check_local_limits(local_lims, particle_coords)
            interp_velocity2particle_LinP(particle_coords, grid_vi[i], dxi[i], V[i], Val(i), idx)
        else
            convert(eltype(V[i]), Inf)
        end
    end
end

@inline function interp_velocity2particle_LinP(
        p_i::Union{SVector, NTuple}, xi_vx::NTuple, di::NTuple, F::AbstractArray, ::Val{N}, idx
    ) where {N}
    # F and coordinates of the cell corners
    Fi, xci, indices = corner_field_nodes_LinP(F, p_i, xi_vx, idx)
    # Recompute the local spacing from the corrected parent cell. On nonuniform
    # grids the seed cell `idx` may differ from the actual interpolation cell.
    dxi = @dxi di indices...

    # normalize particle coordinates
    tL = normalize_coordinates(p_i, xci, dxi)
    # Interpolate field F onto particle
    VL = lerp(Fi, tL)

    V = if all(1 .< indices .< size(F) .- 1)
        lerp(linp_corners(F, Fi, indices, p_i, xci, dxi, tL, xi_vx[N], Val(N)), tL)
    else
        VL
    end

    return V
end

# LinP is `(2L + P) / 3` on every edge along the component's axis `D`, where `L` is linear between
# the edge's nodes and `P` linear between the two pressure nodes around the particle, the
# midpoints of the node pairs `(i - 1, i)` and `(i, i + 1)`, with `i` shifted by `offset_LinP`.
# Across the axis both are multilinear with the same weights, so LinP is the multilinear
# interpolation of the corner values `Fi`, each raised by `(P - L) / 3` of its edge. Every edge
# reads one node besides its corners.
@inline function linp_corners(F, Fi::NTuple{M}, indices::NTuple{N}, p, xci, dxi, t, x, ::Val{D}) where {M, N, D}
    i = indices[D]
    high = offset_LinP(xci[D], p[D], dxi[D]) == 1
    io = ifelse(high, i + 2, i - 1)
    xa = high ? (x[i] + x[i + 1]) / 2 : (x[i - 1] + x[i]) / 2
    xb = high ? (x[i + 1] + x[i + 2]) / 2 : (x[i] + x[i + 1]) / 2
    s = (p[D] - xa) / (xb - xa)
    bit = 1 << (D - 1)
    # edge `e` joins the corners `m0` and `m0 + bit` (zero-based, first axis fastest)
    correction = ntuple(Val(M ÷ 2)) do e1
        Base.@_inline_meta
        e = e1 - 1
        m0 = (e & (bit - 1)) | ((e & ~(bit - 1)) << 1)
        v0, v1 = Fi[m0 + 1], Fi[m0 + bit + 1]
        # in range inside the guard of the caller; bounds checks stall Metal shader compilation
        vo = @inbounds F[ntuple(d -> d == D ? io : indices[d] + ((m0 >> (d - 1)) & 1), Val(N))...]
        a, b = high ? ((v0 + v1) / 2, (v1 + vo) / 2) : ((vo + v0) / 2, (v0 + v1) / 2)
        (a + s * (b - a) - (v0 + t[D] * (v1 - v0))) / 3
    end
    return ntuple(Val(M)) do m1
        Base.@_inline_meta
        m = m1 - 1
        Fi[m1] + correction[(m & (bit - 1)) | ((m >> D) << (D - 1)) + 1]
    end
end

@generated function corner_field_nodes_LinP(
        F::AbstractArray{T, N},
        particle,
        xi_vx,
        idx::Union{SVector{N, Integer}, NTuple{N, Integer}},
    ) where {N, T}
    return quote
        Base.@_inline_meta
        begin
            Base.@nexprs $N i -> begin
                corrected_idx_i = find_parent_cell_bisection(particle[i], xi_vx[i], idx[i])
                cell_i = xi_vx[i][corrected_idx_i]
            end

            indices = Base.@ncall $N tuple corrected_idx
            cells = Base.@ncall $N tuple cell

            # # F at the four centers
            Fi = extract_field_corners(F, indices...)

            return Fi, cells, indices
        end
    end
end

@inline function offset_LinP(xi_corner, xi_particle, dxi)
    return +(xi_particle > xi_corner + dxi / 2)
end
