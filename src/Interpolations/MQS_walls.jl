# MQS next to walls.
#
# On a uniform grid, MQS is a B-spline whose coefficients are the grid velocities: quadratic along
# the component's axis, linear across it, with knots at the pressure nodes. Its divergence is the
# multilinear interpolation of the discrete divergence of the cells. At a wall the spline ends on
# the wall, which keeps this property up to the wall and lets no velocity through it:
#
# - Across the component's axis there is a node on the wall with the wall velocity
#   `w = (ghost + first) / 2`, and the first node carries `(4first - w) / 3`.
# - Along the component's axis the knot on the wall is repeated. This adds a coefficient `h / 4`
#   away from the wall, which follows from zero divergence at the wall (`wall_strain`).
#
# The boundary condition enters through the ghost nodes of `V`. For free slip `w == first`, and the
# tangential velocity is that of MQS. Otherwise the tangential velocity next to the wall is
# first-order accurate: the profile cannot pass through `first` and carry the flux of the wall cell.
#
# Nodes are numbered inward from the closer boundary, so that both sides of an axis share the code.
# Along an axis that a component is normal to, node `1` is the wall; across it, node `1` stands for
# the wall velocity and node `2` is the first node inside the domain.

# Not a `Function`: Adapt rebuilds those as closures, which fails for the parameter `N`.
"""
    MQSVelocity(walls)

MQS velocity reconstruction for particle advection. `walls[d]` tells whether the lower and upper
boundaries along direction `d` are walls, where the reconstruction stays divergence-free. Next to
other boundaries (periodic or shared with another MPI rank) it is linear. On refined grids it
reconstructs the fluxes through the cell faces in index coordinates.
"""
struct MQSVelocity{N}
    walls::NTuple{N, NTuple{2, Bool}}
end

# Boundaries of the local grid that are neither periodic nor shared with another MPI rank.
function wall_sides(periodicity::NTuple{N, Bool}) where {N}
    igg = ImplicitGlobalGrid.grid_is_initialized() ? ImplicitGlobalGrid.global_grid() : nothing
    return ntuple(Val(N)) do d
        ntuple(Val(2)) do side
            !periodicity[d] && (igg === nothing || igg.neighbors[side, d] == MPI.PROC_NULL)
        end
    end
end

@inline function (f::MQSVelocity{N})(
        p::NTuple{N, Any}, grid_vi, local_limits, dxi, V::NTuple{N, Any}, idx::NTuple{N, Any}
    ) where {N}
    return wall_velocity(f, p, grid_vi, local_limits, dxi, V, idx, ntuple(d -> dxi[d][d], Val(N)))
end

@inline function wall_velocity(
        f::MQSVelocity{N}, p, grid_vi, local_limits, dxi, V, idx, h::NTuple{N, Number}
    ) where {N}
    T = eltype(V[1])
    ncells = ntuple(d -> size(V[d], d) - 1, Val(N))
    # `first` and `last` of a range are stored; indexing a `LinRange` costs a division
    lower = ntuple(d -> p[d] - first(grid_vi[d][d]), Val(N))
    upper = ntuple(d -> last(grid_vi[d][d]) - p[d], Val(N))
    high = lower .> upper
    # distance to the closer boundary, in cells
    distance = ntuple(d -> convert(T, (high[d] ? upper[d] : lower[d]) * inv(h[d])), Val(N))
    iswall = ntuple(d -> f.walls[d][1 + high[d]], Val(N))
    near = distance .< T(1.5)

    if !any(near .& iswall) || any(ncells .< 3) || any(distance .< 0)
        return interp_velocity2particle_MQS(p, grid_vi, local_limits, dxi, V, idx)
    end
    return spline_velocity(p, grid_vi, dxi, V, idx, distance, iswall, high, ncells, h, h)
end

# Refined grids: MQS reconstructs the flux through the cell faces on a uniform index grid with unit
# spacing, where it is divergence-free, and the velocity is the flux over the local widths of the
# other axes. The position along an axis has the derivative `width(s)` with respect to the index
# coordinate `s`, so the divergence of the velocity is that of the flux over the local cell volume.
# `width` is linear between cell centers and constant between a wall and the first center, which
# reproduces a uniform velocity. The widths enter through the weights across the component's axis
# (`flux_weights`), so that the sums run over velocities as on a uniform grid.
@inline function wall_velocity(
        f::MQSVelocity{N}, p, grid_vi, local_limits, dxi, V, idx, h::NTuple{N, Any}
    ) where {N}
    T = eltype(V[1])
    ncells = ntuple(d -> size(V[d], d) - 1, Val(N))
    inside = ntuple(d -> first(grid_vi[d][d]) <= p[d] <= last(grid_vi[d][d]), Val(N))
    if any(ncells .< 3) || !all(inside)
        return interp_velocity2particle_MQS(p, grid_vi, local_limits, dxi, V, idx)
    end
    position = ntuple(Val(N)) do d
        Base.@_inline_meta
        index_position(convert(T, p[d]), grid_vi[d][d], h[d], idx[d], ncells[d])
    end
    high = ntuple(d -> position[d][2], Val(N))
    distance = ntuple(d -> position[d][1], Val(N))
    iswall = ntuple(d -> f.walls[d][1 + high[d]], Val(N))
    if all(ntuple(d -> distance[d] >= (iswall[d] ? T(1.5) : one(T)), Val(N)))
        return ntuple(Val(N)) do c
            Base.@_inline_meta
            interior_spline(V[c], Val(c), position)
        end
    end
    width = ntuple(d -> position[d][3], Val(N))
    return spline_velocity(p, grid_vi, dxi, V, idx, distance, iswall, high, ncells, h, width)
end

# Away from the boundaries the spline along the component's axis is one quadratic between two cell
# centers, with the weights `normal` of the three nodes from `k` on. Across the axis the nodes are
# the centers `k` and `k + 1`, which follow one ghost node.
@inline function interior_spline(F, ::Val{C}, position::NTuple{N, Any}) where {C, N}
    T = eltype(F)
    v = zero(T)
    for I in CartesianIndices(ntuple(d -> d == C ? 3 : 2, Val(N)))
        w = prod(ntuple(d -> d == C ? position[d][5][I[d]] : position[d][6][I[d]], Val(N)))
        node = ntuple(d -> position[d][4] + I[d] - (d == C), Val(N))
        # `1 <= k < ncells` one cell or more away from the boundaries
        v += w * @inbounds F[node...]
    end
    return v
end

# Distance to the closer boundary in index coordinates, whether that is the upper one, the local
# width, the center `k` below the particle, and the weights for `interior_spline`. With `d` the
# distance to that center and `h0`, `h1` the widths around the particle, the index coordinate `a`
# from the center solves `d = h0 * a + (h1 - h0) * a^2 / 2`.
@inline function index_position(p::T, x, h, seed, n) where {T}
    i = find_parent_cell_bisection(p, x, seed)
    d = p - convert(T, x[i])
    hi = convert(T, getindex_dxi(h, i))
    below = 2d < hi
    k = i - below
    h0 = below ? convert(T, getindex_dxi(h, max(k, 1))) : hi
    h1 = below ? hi : convert(T, getindex_dxi(h, min(k + 1, n)))
    d += below ? h0 / 2 : -h0 / 2
    width = sqrt(h0^2 + 2 * (h1 - h0) * d)
    a = 2d / (h0 + width)
    high = 2k - 1 + 2a > n
    # centers are at `k - 1/2`
    distance = high ? (n - k) + (T(0.5) - a) : (k - 1) + (T(0.5) + a)
    normal = ((1 - a)^2 / 2, T(0.5) + a - a^2, a^2 / 2)
    tangential = ((1 - a) * h0 / width, a * h1 / width)
    return max(distance, zero(T)), high, width, k, normal, tangential
end

@inline function spline_velocity(
        p::NTuple{N, Any}, grid_vi, dxi, V, idx, distance, iswall, high, ncells, h, width
    ) where {N}
    T = eltype(distance)
    wall = (distance .< T(1.5)) .& iswall
    return ntuple(Val(N)) do c
        Base.@_inline_meta
        # support lies outside the grid, across a boundary that is not a wall
        unsupported = ntuple(d -> !iswall[d] && distance[d] < (d == c ? one(T) : T(0.5)), Val(N))
        if any(unsupported)
            interp_velocity2particle(p, grid_vi[c], dxi[c], V[c], idx)
        else
            mqs_wall(V, Val(c), distance, wall, high, ncells, h, width)
        end
    end
end

# Nodes and weights along the component's axis. The second entry of the wall basis belongs to the
# coefficient `h / 4` away from the wall and is returned separately.
@inline function normal_weights(x::T, wall) where {T}
    s = 2x
    if !wall
        m = unsafe_trunc(Int, x + T(0.5)) + 1
        d = x - (m - 1)
        return (m - 1, m, m + 1), ((T(0.5) - d)^2 / 2, T(0.75) - d^2, (T(0.5) + d)^2 / 2), zero(T)
    elseif s < 1
        b = s * (1 - s) + s * (3 - s) / 3
        return (1, 2, 3), ((1 - s)^2, s^2 / 3, zero(T)), b
    else
        return (1, 2, 3), (zero(T), s * (3 - s) / 6 + (5 - s) * (s - 1) / 8, (s - 1)^2 / 8), (3 - s)^2 / 6
    end
end

# Nodes and weights across the component's axis
@inline function tangential_weights(x::T, wall) where {T}
    if !wall
        k = unsafe_trunc(Int, x + T(0.5)) + 1
        r = x + T(1.5) - k
        return (k, k + 1, k), (1 - r, r, zero(T))
    elseif x < T(0.5)
        first = 2x # weight of `(4first - w) / 3`
        return (1, 2, 3), (1 - first - first / 3, 4first / 3, zero(T))
    else
        r = x - T(0.5)
        return (1, 2, 3), ((r - 1) / 3, 4(1 - r) / 3, r)
    end
end

# Width of the cell that holds node `k` across its axis; the wall belongs to the first cell
@inline cell_width(h::Number, k, high, ncells) = h
@inline function cell_width(h, k, high, ncells)
    cell = max(k, 2) - 1
    return @inbounds h[high ? ncells + 1 - cell : cell]
end

# Weights that interpolate fluxes and divide by the local width
@inline flux_weights(nodes_weights, ::Number, width, high, ncells) = nodes_weights
@inline function flux_weights((k, w), h, width, high, ncells)
    return k, ntuple(j -> w[j] * convert(typeof(width), cell_width(h, k[j], high, ncells)) / width, Val(3))
end

@inline function mqs_wall(
        V::NTuple{N, Any}, ::Val{C}, distance, wall, high, ncells, h, width
    ) where {N, C}
    T = eltype(V[1])
    m, wm, wq = normal_weights(distance[C], wall[C])
    tangential = ntuple(Val(N)) do d
        flux_weights(tangential_weights(distance[d], wall[d]), h[d], width[d], high[d], ncells[d])
    end
    v = zero(T)
    for I in CartesianIndices(ntuple(d -> d == C ? 1 : 3, Val(N)))
        w = prod(ntuple(d -> d == C ? one(T) : tangential[d][2][I[d]], Val(N)))
        iszero(w) && continue
        K = ntuple(d -> d == C ? m[1] : tangential[d][1][I[d]], Val(N))
        node(i) = node_velocity(V, Val(C), Base.setindex(K, i, C), high, ncells, Val(N))
        v1 = node(m[1])
        line = wm[1] * v1 + wm[2] * node(m[2]) + wm[3] * node(m[3])
        if wall[C] && !iszero(wq)
            strain = wall_strain(V, Val(C), Base.setindex(K, 1, C), high, ncells, h)
            inward = high[C] ? -one(T) : one(T)
            line += wq * (v1 + inward * convert(T, cell_width(h[C], 1, high[C], ncells[C])) / 4 * strain)
        end
        v += w * line
    end
    return v
end

# Component `C` at inward node `K`, averaged with the ghost node across every wall `K` lies on
@inline node_velocity(V, ::Val{C}, K::NTuple{N, Int}, high, ncells, ::Val{0}) where {N, C} =
    @inbounds V[C][ntuple(d -> high[d] ? ncells[d] + (d == C ? 2 : 3) - K[d] : K[d], Val(N))...]
@inline function node_velocity(V, c::Val{C}, K::NTuple{N, Int}, high, ncells, ::Val{D}) where {N, C, D}
    v = node_velocity(V, c, K, high, ncells, Val(D - 1))
    (D == C || K[D] != 1) && return v
    return (v + node_velocity(V, c, Base.setindex(K, 2, D), high, ncells, Val(D - 1))) / 2
end

# Normal strain rate of component `D` at pressure node `K`, where `K[d] == 1` is the wall
@inline function normal_strain(V::NTuple{N, Any}, d::Val{D}, K, high, ncells, h) where {N, D}
    i = max(K[D], 2)
    dv = node_velocity(V, d, Base.setindex(K, i, D), high, ncells, Val(N)) -
        node_velocity(V, d, Base.setindex(K, i - 1, D), high, ncells, Val(N))
    return (high[D] ? -dv : dv) / convert(eltype(V[D]), cell_width(h[D], i, high[D], ncells[D]))
end

# Normal strain rate of component `C` on its own wall, at node `K` of the wall. The strain rates of
# all components cancel. Where several walls meet, each component that is normal to one of them
# takes an equal share of the residual of the adjacent cell.
@inline function wall_strain(V::NTuple{N, Any}, ::Val{C}, K, high, ncells, h) where {N, C}
    strain = map(d -> normal_strain(V, d, K, high, ncells, h), ntuple(Val, Val(N)))
    return strain[C] - sum(strain) / count(==(1), K)
end
