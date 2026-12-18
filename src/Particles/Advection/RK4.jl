@inline function advect_particle(
        ::RungeKutta4,
        p0::NTuple{N},
        V::NTuple{N},
        grid_vi,
        local_limits,
        dxi,
        dt,
        idx::NTuple{N},
        periodicity,
        domain_limits,
    ) where {N}

    k1 = interp_velocity2particle(p0, grid_vi, local_limits, dxi, V, idx)
    p1 = wrap_position(p0 .+ dt .* k1 ./ 2, periodicity, domain_limits)
    k2 = interp_velocity2particle(p1, grid_vi, local_limits, dxi, V, idx)
    p2 = wrap_position(p0 .+ dt .* k2 ./ 2, periodicity, domain_limits)
    k3 = interp_velocity2particle(p2, grid_vi, local_limits, dxi, V, idx)
    p3 = wrap_position(p0 .+ dt .* k3, periodicity, domain_limits)
    k4 = interp_velocity2particle(p3, grid_vi, local_limits, dxi, V, idx)

    p = @. p0 + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return wrap_position(p, periodicity, domain_limits)
end

@inline function advect_particle(
        ::RungeKutta4,
        p0::NTuple{N},
        V::NTuple{N},
        grid_vi,
        local_limits,
        dxi,
        dt,
        interpolation_fn::F,
        idx::NTuple,
        periodicity,
        domain_limits,
    ) where {N, F}
    # One call site for the four stages: an interpolation with a large rare branch (the walls of
    # `MQSVelocity`) inlined four times makes the kernels about twice as slow on the CPU. Halving
    # is exact, so the stage points are p0 + dt k / 2 and p0 + dt k to the last bit.
    k = interpolation_fn(p0, grid_vi, local_limits, dxi, V, idx)
    sum_k = k
    stage = 2
    while stage <= 4
        step = stage == 4 ? dt : dt / 2
        p = wrap_position(p0 .+ step .* k, periodicity, domain_limits)
        k = interpolation_fn(p, grid_vi, local_limits, dxi, V, idx)
        sum_k = stage == 4 ? sum_k .+ k : sum_k .+ 2 .* k
        stage += 1
    end

    p = @. p0 + dt * sum_k / 6

    return wrap_position(p, periodicity, domain_limits)
end


@inline function advect_particle_SML(
        method::RungeKutta4,
        p0::NTuple{N},
        V::NTuple{N},
        grid_vi,
        dxi,
        dt,
        idx::NTuple{N};
        backtracking::Bool = false
    ) where {N}
    return advect_particle_SML(method, p0, V, grid_vi, dxi, dt, interp_velocity2particle, idx; backtracking = backtracking)
end

# `@.` over the stage tuples lowers to a dynamic `combine_axes` call, which does not compile on GPU
@inline function advect_particle_SML(
        ::RungeKutta4,
        p0::NTuple{N},
        V::NTuple{N},
        grid_vi,
        dxi,
        dt,
        interpolation_fn::F,
        idx::NTuple;
        backtracking::Bool = false
    ) where {N, F}

    backtracking_sign = 1 - 2 * backtracking # flip sign if backtracking is true, used for backtracking particles during Semi-Lagrangian advection
    step = backtracking_sign * dt
    half_step = step / 2
    k1 = interpolation_fn(p0, grid_vi, dxi, V, idx)
    p1 = ntuple(Val(N)) do i
        p0[i] + half_step * k1[i]
    end
    k2 = interpolation_fn(p1, grid_vi, dxi, V, idx)
    p2 = ntuple(Val(N)) do i
        p0[i] + half_step * k2[i]
    end
    k3 = interpolation_fn(p2, grid_vi, dxi, V, idx)
    p3 = ntuple(Val(N)) do i
        p0[i] + step * k3[i]
    end
    k4 = interpolation_fn(p3, grid_vi, dxi, V, idx)

    return ntuple(Val(N)) do i
        p0[i] + step * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6
    end
end
