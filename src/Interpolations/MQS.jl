# LinP and the modified quadratic spline (MQS). Both are linear interpolation plus, on the edges
# along the interpolated direction, `correction_weight(scheme, t)` times a second difference.
# `x` holds the node coordinates along that direction.

# MQS
@inline correction_weight(::Val{:MQS}, t) = (t - oftype(t, 0.5))^2 / 2
# LinP, `A * linear + (1 - A) * pressure` with `A = 2/3`, where `pressure` interpolates the
# velocities averaged to the pressure nodes: `pressure - linear` is `|t - 1/2| / 2` times the
# second difference on any grid.
@inline correction_weight(::Val{:LinP}, t) = abs(t - oftype(t, 0.5)) / 6

@inline MQS(args::Vararg{Any, N}) where {N} = corrected_lerp(Val(:MQS), args...)
@inline LinP(args::Vararg{Any, N}) where {N} = corrected_lerp(Val(:LinP), args...)

# Second difference of `v0, v1, v2` at the nodes `i - 1, i, i + 1` of `x`, scaled so that it equals
# `v0 - 2v1 + v2` on a uniform grid and is zero for affine data on any grid. Ranges are uniform, and
# skipping their spacings saves two divisions, a large part of the cost of the whole interpolation.
@inline function second_difference(v0, v1, v2, x, i)
    isuniform(x) && return v0 - 2 * v1 + v2
    h01, h12 = x[i] - x[i - 1], x[i + 1] - x[i]
    return 2 * (h01 * (v2 - v1) - h12 * (v1 - v0)) / (h01 + h12)
end
@inline isuniform(::AbstractVector) = false
@inline isuniform(::AbstractRange) = true

# Edge from node `i` to `i + 1`, corrected with the three nodes nearest the particle. Neighboring
# cells use the same triplet at their shared node, so edges are continuous across faces.
@inline function corrected_edge(s, t, vm, v0, v1, v2, x, i)
    d2 = if t < oftype(t, 0.5)
        second_difference(vm, v0, v1, x, i)
    else
        second_difference(v0, v1, v2, x, i + 1)
    end
    return lerp((v0, v1), (t,)) + correction_weight(s, t) * d2
end

# 2D stencil, x
@inline function corrected_lerp(s, F, x, v::NTuple{4}, t::NTuple{2}, i, j, ::Val{1})
    bot = corrected_edge(s, t[1], F[i - 1, j], v[1], v[2], F[i + 2, j], x, i)
    top = corrected_edge(s, t[1], F[i - 1, j + 1], v[3], v[4], F[i + 2, j + 1], x, i)
    return lerp((bot, top), (t[2],))
end

# 2D stencil, y
@inline function corrected_lerp(s, F, x, v::NTuple{4}, t::NTuple{2}, i, j, ::Val{2})
    left = corrected_edge(s, t[2], F[i, j - 1], v[1], v[3], F[i, j + 2], x, j)
    right = corrected_edge(s, t[2], F[i + 1, j - 1], v[2], v[4], F[i + 1, j + 2], x, j)
    return lerp((left, right), (t[1],))
end

# 3D stencil, x and y: corrected on the planes `k` and `k + 1`
for c in (1, 2)
    @eval @inline function corrected_lerp(s, F, x, v::NTuple{8}, t::NTuple{3}, i, j, k, ::Val{$c})
        bot = corrected_lerp(s, F, x, v[1:4], t[1:2], i, j, k, Val($c))
        top = corrected_lerp(s, F, x, v[5:end], t[1:2], i, j, k + 1, Val($c))
        return lerp((bot, top), (t[3],))
    end
end

# 3D stencil, z: corrected on the planes `j` and `j + 1`
@inline function corrected_lerp(s, F, x, v::NTuple{8}, t::NTuple{3}, i, j, k, ::Val{3})
    front = corrected_lerp(s, F, x, (v[1], v[2], v[5], v[6]), (t[1], t[3]), i, j, k, Val(3))
    back = corrected_lerp(s, F, x, (v[3], v[4], v[7], v[8]), (t[1], t[3]), i, j + 1, k, Val(3))
    return lerp((front, back), (t[2],))
end

# 3D stencil, x on plane `k`
@inline function corrected_lerp(s, F, x, v::NTuple{4}, t::NTuple{2}, i, j, k, ::Val{1})
    bot = corrected_edge(s, t[1], F[i - 1, j, k], v[1], v[2], F[i + 2, j, k], x, i)
    top = corrected_edge(s, t[1], F[i - 1, j + 1, k], v[3], v[4], F[i + 2, j + 1, k], x, i)
    return lerp((bot, top), (t[2],))
end

# 3D stencil, y on plane `k`
@inline function corrected_lerp(s, F, x, v::NTuple{4}, t::NTuple{2}, i, j, k, ::Val{2})
    left = corrected_edge(s, t[2], F[i, j - 1, k], v[1], v[3], F[i, j + 2, k], x, j)
    right = corrected_edge(s, t[2], F[i + 1, j - 1, k], v[2], v[4], F[i + 1, j + 2, k], x, j)
    return lerp((left, right), (t[1],))
end

# 3D stencil, z on plane `j`, with `v` and `t` in (x, z) order
@inline function corrected_lerp(s, F, x, v::NTuple{4}, t::NTuple{2}, i, j, k, ::Val{3})
    left = corrected_edge(s, t[2], F[i, j, k - 1], v[1], v[3], F[i, j, k + 2], x, k)
    right = corrected_edge(s, t[2], F[i + 1, j, k - 1], v[2], v[4], F[i + 1, j, k + 2], x, k)
    return lerp((left, right), (t[1],))
end
