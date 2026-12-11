# Modified quadratic spline. `x` holds the node coordinates along the interpolated direction.

# Second difference of the nodes `x0 < x1 < x2`: `v0 - 2v1 + v2` on a uniform grid and zero
# for affine data on any grid.
@inline function second_difference(v0, v1, v2, x0, x1, x2)
    h01, h12 = x1 - x0, x2 - x1
    return 2 * (h01 * (v2 - v1) - h12 * (v1 - v0)) / (h01 + h12)
end

# Edge from node `i` to `i + 1`, corrected with the three nodes nearest the particle. Neighboring
# cells use the same triplet at their shared node, so edges are continuous across faces.
@inline function mqs_edge(t, vm, v0, v1, v2, x, i)
    half = oftype(t, 0.5)
    d2 = if t < half
        second_difference(vm, v0, v1, x[i - 1], x[i], x[i + 1])
    else
        second_difference(v0, v1, v2, x[i], x[i + 1], x[i + 2])
    end
    return lerp((v0, v1), (t,)) + half * (t - half)^2 * d2
end

# 2D MQS-x
@inline function MQS(F, x, v::NTuple{4}, t::NTuple{2}, i, j, ::Val{1})
    bot = mqs_edge(t[1], F[i - 1, j], v[1], v[2], F[i + 2, j], x, i)
    top = mqs_edge(t[1], F[i - 1, j + 1], v[3], v[4], F[i + 2, j + 1], x, i)
    return lerp((bot, top), (t[2],))
end

# 2D MQS-y
@inline function MQS(F, x, v::NTuple{4}, t::NTuple{2}, i, j, ::Val{2})
    left = mqs_edge(t[2], F[i, j - 1], v[1], v[3], F[i, j + 2], x, j)
    right = mqs_edge(t[2], F[i + 1, j - 1], v[2], v[4], F[i + 1, j + 2], x, j)
    return lerp((left, right), (t[1],))
end

# 3D MQS-x and MQS-y: corrected on the planes `k` and `k + 1`
for c in (1, 2)
    @eval @inline function MQS(F, x, v::NTuple{8}, t::NTuple{3}, i, j, k, ::Val{$c})
        bot = MQS(F, x, v[1:4], t[1:2], i, j, k, Val($c))
        top = MQS(F, x, v[5:end], t[1:2], i, j, k + 1, Val($c))
        return lerp((bot, top), (t[3],))
    end
end

# 3D MQS-z: corrected on the planes `j` and `j + 1`
@inline function MQS(F, x, v::NTuple{8}, t::NTuple{3}, i, j, k, ::Val{3})
    front = MQS(F, x, (v[1], v[2], v[5], v[6]), (t[1], t[3]), i, j, k, Val(3))
    back = MQS(F, x, (v[3], v[4], v[7], v[8]), (t[1], t[3]), i, j + 1, k, Val(3))
    return lerp((front, back), (t[2],))
end

# 3D MQS-x on plane `k`
@inline function MQS(F, x, v::NTuple{4}, t::NTuple{2}, i, j, k, ::Val{1})
    bot = mqs_edge(t[1], F[i - 1, j, k], v[1], v[2], F[i + 2, j, k], x, i)
    top = mqs_edge(t[1], F[i - 1, j + 1, k], v[3], v[4], F[i + 2, j + 1, k], x, i)
    return lerp((bot, top), (t[2],))
end

# 3D MQS-y on plane `k`
@inline function MQS(F, x, v::NTuple{4}, t::NTuple{2}, i, j, k, ::Val{2})
    left = mqs_edge(t[2], F[i, j - 1, k], v[1], v[3], F[i, j + 2, k], x, j)
    right = mqs_edge(t[2], F[i + 1, j - 1, k], v[2], v[4], F[i + 1, j + 2, k], x, j)
    return lerp((left, right), (t[1],))
end

# 3D MQS-z on plane `j`, with `v` and `t` in (x, z) order
@inline function MQS(F, x, v::NTuple{4}, t::NTuple{2}, i, j, k, ::Val{3})
    left = mqs_edge(t[2], F[i, j, k - 1], v[1], v[3], F[i, j, k + 2], x, k)
    right = mqs_edge(t[2], F[i + 1, j, k - 1], v[2], v[4], F[i + 1, j, k + 2], x, k)
    return lerp((left, right), (t[1],))
end
