import KernelAbstractions: @kernel, @index
using CellArrays: field

@kernel function lean_phase_case!(result, spatial, points, labels, spacing, ::Val{NC}) where {NC}
    i = @index(Global)
    if isone(i)
        center = map(zero, spacing)
        w = ntuple(_ -> zero(eltype(result)), Val(NC))
        for ip in eachindex(points)
            weight = JustPIC.bilinear_weight(center, points[ip], spacing)
            spatial[ip] = weight
            w = JustPIC.accumulate_weight(w, weight, labels[ip], Val(NC))
        end
        w = w .* JustPIC.support_inverse(sum(w))
        for phase in 1:NC
            result[phase] = w[phase]
        end
    end
end

function phase_rational(s)
    numerator, denominator = split(s, '/')
    return parse(BigInt, numerator) // parse(BigInt, denominator)
end

@testset "Lean phase normalization reference cases" begin
    lines = filter(line -> !startswith(line, '#'), readlines(joinpath(@__DIR__, "fixtures", "lean_phases.tsv")))
    @test length(lines) == 12
    precisions = backend === CPU ? (Float32, Float64) : (FT,)
    for T in precisions, line in lines
        name, nphases, steps, positions, phases, weights, expected = split(line, '\t')
        spacing = Tuple(T.(phase_rational.(split(steps, ','))))
        N, NC = length(spacing), parse(Int, nphases)
        points = positions == "-" ? NTuple{N, T}[] : NTuple{N, T}[Tuple(T.(phase_rational.(split(p, ',')))) for p in split(positions, ';')]
        labels = phases == "-" ? T[] : T.(parse.(Int, split(phases, ',')))
        expected_weights = weights == "-" ? BigFloat[] : BigFloat.(phase_rational.(split(weights, ',')))
        device = JustPIC.TA(backend)
        result, spatial = device(zeros(T, NC)), device(zeros(T, length(points)))
        JustPIC.launch!(JustPIC.ka_backend(result), lean_phase_case!, 1, result, spatial, device(points), device(labels), spacing, Val(NC))
        actual = Array(result)
        tolerance = 32 * (N + length(points) + NC) * BigFloat(eps(T))
        @testset "$T $name" begin
            @test eltype(actual) === T
            @test all(abs.(BigFloat.(Array(spatial)) .- expected_weights) .≤ tolerance)
            if expected == "NaN"
                @test all(isnan, actual)
            else
                reference = BigFloat.(phase_rational.(split(expected, ',')))
                @test all(abs.(BigFloat.(actual) .- reference) .≤ tolerance)
                @test abs(sum(BigFloat.(actual)) - 1) ≤ tolerance
                @test all(r -> -tolerance ≤ r ≤ 1 + tolerance, actual)
            end
        end
    end
end

@testset "Supported phase fields and empty support" begin
    precisions = backend === CPU ? (Float32, Float64) : (FT,)
    for T in precisions, N in (2, 3)
        xv = range(zero(T), one(T); length = 3)
        xcg = range(-one(T) / 4, 5 * one(T) / 4; length = 4)
        grids = ntuple(d -> ntuple(k -> k == d ? xv : xcg, N), N)
        particles = init_particles(backend, 2^N, 2^(N + 1), 0, grids...)
        phases, = init_cell_arrays(particles, Val(1))
        for ip in cellaxes(phases)
            fill!(field(phases, ip), T(mod1(ip, 3)))
        end
        ratios = PhaseRatios(T, backend, 3, ntuple(_ -> 2, N))
        update_phase_ratios!(ratios, particles, phases)
        names = N == 2 ? (:center, :vertex, :Vx, :Vy) : (:center, :vertex, :Vx, :Vy, :Vz, :xy, :xz, :yz)
        for name in names
            host = JustPIC.to_cpu(getproperty(ratios, name))
            supported = [r for r in host if all(isfinite, r)]
            @test eltype(host.data) === T
            @test !isempty(supported)
            @test all(r -> all(isfinite, r) || all(isnan, r), host)
            @test all(r -> abs(sum(r) - one(T)) ≤ T(64) * eps(T), supported)
            @test all(r -> all(x -> -T(64) * eps(T) ≤ x ≤ one(T) + T(64) * eps(T), r), supported)
        end
        fill!(particles.index.data, false)
        foreach(coord -> fill!(coord.data, T(NaN)), particles.coords)
        update_phase_ratios!(ratios, particles, phases)
        for name in names
            @test all(isnan, Array(getproperty(ratios, name).data))
        end
    end
end
