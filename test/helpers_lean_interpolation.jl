import KernelAbstractions: @kernel, @index

@kernel function lean_lerp_cases!(result, corners, coordinates)
    i = @index(Global)
    result[i] = JustPIC.lerp(corners[i], coordinates[i])
end

function lean_rational(s)
    numerator, denominator = split(s, '/')
    return parse(BigInt, numerator) // parse(BigInt, denominator)
end

@testset "Lean interpolation reference cases" begin
    cases = map(filter(line -> !startswith(line, '#'), readlines(joinpath(@__DIR__, "fixtures", "lean_interpolation.tsv")))) do line
        name, coordinates, corners, expected = split(line, '\t')
        return (
            name = name,
            coordinates = lean_rational.(split(coordinates, ',')),
            corners = lean_rational.(split(corners, ',')),
            expected = lean_rational(expected),
        )
    end
    @test length(cases) == 29
    precisions = backend === CPU ? (Float32, Float64) : (FT,)
    for T in precisions, N in 1:3
        selected = filter(case -> length(case.coordinates) == N, cases)
        coordinates = [ntuple(d -> T(case.coordinates[d]), N) for case in selected]
        corners = [ntuple(d -> T(case.corners[d]), 2^N) for case in selected]
        device_coordinates = JustPIC.TA(backend)(coordinates)
        device_corners = JustPIC.TA(backend)(corners)
        result = JustPIC.TA(backend)(zeros(T, length(selected)))
        JustPIC.launch!(JustPIC.ka_backend(result), lean_lerp_cases!, length(selected), result, device_corners, device_coordinates)
        actual = Array(result)
        @test eltype(actual) === T
        for (i, case) in enumerate(selected)
            @testset "$(T) $(case.name)" begin
                host_result = JustPIC.lerp(corners[i], coordinates[i])
                @test host_result isa T
                # Absolute scale also covers cancellation and zero expected results.
                scale = max(one(BigFloat), maximum(abs, BigFloat.(case.corners)))
                tolerance = 32 * (2^N - 1) * BigFloat(eps(T)) * scale
                expected = BigFloat(case.expected)
                @test abs(BigFloat(host_result) - expected) ≤ tolerance
                @test abs(BigFloat(actual[i]) - expected) ≤ tolerance
                if all(t -> 0 ≤ t ≤ 1, case.coordinates)
                    lo, hi = extrema(BigFloat.(case.corners))
                    @test lo - tolerance ≤ BigFloat(actual[i]) ≤ hi + tolerance
                end
            end
        end
    end
end
