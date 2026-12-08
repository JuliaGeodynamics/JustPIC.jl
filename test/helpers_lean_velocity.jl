# Compare the linear, LinP, and MQS velocity reconstructions with the exact values of the Lean
# model in `verification/JustPIC/VelocityModel.lean` (see `verification/README.md`). The
# reconstructions are evaluated on the host; the advection tests run them inside kernels.

function velocity_rational(s)
    n, d = split(s, '/')
    return parse(BigInt, n) // parse(BigInt, d)
end
velocity_rationals(s) = velocity_rational.(split(s, ','))

# Axis with the given node coordinates at indices `corner - 1:corner + 2`, scaled by `h` and
# extended outward with the end spacings. Uniform axes stay ranges with scalar spacing.
function velocity_axis(T, nodes, h, corner, n, uniform)
    x0 = h * T(nodes[2])
    uniform && return range(x0 - (corner - 1) * h, step = h, length = n), h
    x = zeros(T, n)
    x[(corner - 1):(corner + 2)] .= h .* T.(nodes)
    for i in (corner - 2):-1:1
        x[i] = x[i + 1] - (x[corner] - x[corner - 1])
    end
    for i in (corner + 3):n
        x[i] = x[i - 1] + (x[corner + 2] - x[corner + 1])
    end
    return x, diff(x)
end

@testset "Lean velocity reconstruction reference cases" begin
    lines = filter(l -> !startswith(l, '#'), readlines(joinpath(@__DIR__, "fixtures", "lean_velocity.tsv")))
    @test length(lines) == 100
    precisions = backend === CPU ? (Float32, Float64) : (FT,)
    for T in precisions, line in lines
        name, Ns, cs, ts, nodes, c0, as, bs, es, linear, linp, mqs = split(line, '\t')
        N, c = parse(Int, Ns), parse(Int, cs)
        t = velocity_rationals(ts)
        a, b, e = velocity_rationals(as), velocity_rationals(bs), velocity_rational(es)
        uniform = startswith(name, "uniform")
        # interior lower corner of the particle's cell, and per-direction scales
        corner = ntuple(_ -> 4, N)
        h = ntuple(d -> T((1 // 8, 1 // 4, 1 // 2)[d]), N)
        axes_nodes = velocity_rationals.(split(nodes, ';'))
        built = ntuple(d -> velocity_axis(T, axes_nodes[d], h[d], corner[d], 10, uniform), N)
        grid, spacing = first.(built), last.(built)
        # the field in the fixture's units, where node coordinates are `nodes` (unscaled)
        g(x) = velocity_rational(c0) + sum(a .* x) + sum(b .* x .^ 2) + e * prod(x)
        F = [T(g(ntuple(d -> rationalize(BigInt, grid[d][I[d]] / h[d]; tol = 0), N))) for I in CartesianIndices(length.(grid))]
        p = ntuple(d -> grid[d][corner[d]] + T(t[d]) * (grid[d][corner[d] + 1] - grid[d][corner[d]]), N)
        values = (
            JustPIC.interp_velocity2particle(p, grid, spacing, F, corner),
            JustPIC.interp_velocity2particle_LinP(p, grid, spacing, F, Val(c), corner),
            JustPIC.interp_velocity2particle_MQS(p, grid, spacing, F, Val(c), corner),
        )
        expected = velocity_rational.((linear, linp, mqs))
        tolerance = 256 * BigFloat(eps(T)) * (1 + maximum(abs, F))
        @testset "$T $name" begin
            @test all(v -> v isa T, values)
            @test all(abs.(BigFloat.(values) .- BigFloat.(expected)) .≤ tolerance)
        end
    end
end

# `verification/JustPIC/CellLookup.lean` proves this specification from any seed.
@testset "Cell lookup matches its specification" begin
    for T in (backend === CPU ? (Float32, Float64) : (FT,)), trial in 1:200
        n = 2 + trial % 9
        x = cumsum(T.(0.1 .+ rand(n)))
        probes = vcat(x, x[1] - 1, x[end] + 1, x[1] .+ (x[end] - x[1]) .* rand(T, 5))
        for px in probes, seed in -1:(n + 1)
            @test JustPIC.find_parent_cell_bisection(px, x, seed) == clamp(searchsortedlast(x, px), 1, n - 1)
        end
    end
end
