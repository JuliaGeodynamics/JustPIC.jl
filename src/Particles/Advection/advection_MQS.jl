"""
    advection_MQS!(particles, method, V, dt; mapped=true, periodic_1=false, periodic_2=false, periodic_3=false)

Advect particles using the modified quadratic spline (`MQS`) velocity
interpolation scheme.

Compared with `advection!`, this method reconstructs staggered velocities with
`MQS` where enough stencil support is available.

On grids with at least three cells per axis, the reconstruction of a discretely
divergence-free velocity stays divergence-free up to the walls, i.e. all
boundaries that are neither periodic nor shared with another MPI rank. The
boundary condition is read from the ghost nodes of `V`, which must be filled.
Next to a wall with a sheared tangential velocity, such as a no-slip wall, the
velocity is first-order accurate. Next to other boundaries, and next to all
boundaries of smaller grids, the interpolation is linear.

On refined grids this is achieved by interpolating the fluxes through the cell
faces in index coordinates. The velocity is second-order accurate where the cell
width varies smoothly and first-order where it jumps. With `mapped = false` the
velocities are interpolated instead, with a correction weighted by the node
spacings: second-order accurate on any refined grid, but divergence-free only
where neighboring cells are equally wide, and linear next to all boundaries. On
uniform grids `mapped` has no effect.

The public entry point reads the staggered velocity coordinates and spacing from
`particles.xi_vel` and `particles.di.velocity`.

Periodic keywords have the same meaning as in `advection!` and must also be
passed to the subsequent `move_particles!` call.
"""
advection_MQS!(
    particles::Particles,
    method::AbstractAdvectionIntegrator,
    V,
    dt,
    ;
    mapped = true,
    periodic_1 = false,
    periodic_2 = false,
    periodic_3 = false,
) = advection_MQS!(
    particles,
    method,
    V,
    particles.xi_vel,
    dt,
    particles.di.velocity;
    mapped = mapped,
    periodic_1 = periodic_1,
    periodic_2 = periodic_2,
    periodic_3 = periodic_3,
)

function advection_MQS!(
        particles::Particles,
        method::AbstractAdvectionIntegrator,
        V,
        grid_vi::NTuple{N, NTuple{N}},
        dt,
        dxi;
        mapped = true,
        periodic_1 = false,
        periodic_2 = false,
        periodic_3 = false,
    ) where {N}
    (; coords, index) = particles
    N == 2 && periodic_3 && throw(ArgumentError("periodic_3 is only valid for 3D particles"))
    check_advection_inputs(particles, method, V, grid_vi, dt)
    # compute some basic stuff
    ni = inner_size(index)
    # compute local limits (i.e. domain or MPI rank limits)
    local_limits = inner_limits(grid_vi)
    periodicity = periodic_1, periodic_2, periodic_3
    isrefined = any(d -> dxi[d][d] isa AbstractVector, 1:N)
    interpolation_fn = isrefined && !mapped ? interp_velocity2particle_MQS : MQSVelocity(wall_sides(periodicity[1:N]))
    domain_limits = physical_domain_limits(particles)

    # recast integrator/timestep to the particle precision (see advection!)
    Tc = eltype(eltype(coords[1]))
    method = set_precision(method, Tc)
    dt = convert(Tc, dt)

    # launch parallel advection kernel
    launch!(
        ka_backend(particles), advection_kernel_MQS!, ni,
        coords, method, V, index, grid_vi, local_limits, dxi, dt, interpolation_fn,
        periodicity, domain_limits
    )

    return nothing
end

# DIMENSION AGNOSTIC KERNELS

@kernel function advection_kernel_MQS!(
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

@inline function interp_velocity2particle_MQS(
        particle_coords::NTuple{N}, grid_vi, local_limits, dxi, V::NTuple{N}, idx::NTuple{N}
    ) where {N}
    return ntuple(Val(N)) do i
        Base.@_inline_meta
        local_lims = local_limits[i]
        v = if check_local_limits(local_lims, particle_coords)
            interp_velocity2particle_MQS(particle_coords, grid_vi[i], dxi[i], V[i], Val(i), idx)
        else
            convert(eltype(V[i]), Inf)
        end
    end
end

@inline function interp_velocity2particle_MQS(
        p_i::Union{SVector, NTuple}, xi_vx::NTuple, dxi::NTuple, F::AbstractArray, ::Val{N}, idx
    ) where {N}
    # F and coordinates of the cell corners
    Fi, xci, indices = corner_field_nodes_LinP(F, p_i, xi_vx, idx)
    # Recompute the local spacing from the corrected parent cell. On nonuniform
    # grids the seed cell `idx` may differ from the actual interpolation cell.
    di = @dxi(dxi, indices...)
    # normalize particle coordinates
    t = normalize_coordinates(p_i, xci, di)
    # Interpolate field F from pressure node onto particle
    V = if all(x -> 1 < x[1] < x[2] - 1, zip(indices, size(F)))
        MQS(F, xi_vx[N], Fi, t, indices..., Val(N))
    else
        lerp(Fi, t)
    end
    return V
end
