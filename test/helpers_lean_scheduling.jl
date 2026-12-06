# Host scheduling arithmetic; included by the registered 2D suite on every backend.
@testset "Particle movement coloring (Lean reference)" begin
    lines = filter(line -> !startswith(line, '#'), readlines(joinpath(@__DIR__, "fixtures", "lean_scheduling.tsv")))
    seen = Set{Tuple{Int, Int, Bool}}()
    for line in lines
        fields = split(line, '\t')
        ncells, max_jump, periodic_int, ncolors, nblocks = parse.(Int, fields[1:5])
        periodic = !iszero(periodic_int)
        push!(seen, (ncells, max_jump, periodic))
        expected = parse.(Int, split(fields[6], ','))
        @testset "n=$ncells jump=$max_jump periodic=$periodic" begin
            axis = JustPIC.ColorAxis(ncells, max_jump, periodic)
            @test (axis.ncolors, axis.nblocks, axis.ncells, axis.period) ==
                (ncolors, nblocks, ncells, periodic ? ncells - 2 : 0)
            raw = [JustPIC.color_cell(axis, color, block) for color in 1:axis.ncolors for block in 1:axis.nblocks]
            @test raw == expected
            cells_by_color = map(1:axis.ncolors) do color
                filter(!iszero, raw[((color - 1) * axis.nblocks + 1):(color * axis.nblocks)])
            end
            scheduled = sort(reduce(vcat, cells_by_color))
            @test scheduled == (periodic ? collect(2:(ncells - 1)) : collect(1:ncells))
            separation = 2 * max_jump + 1
            ring = ncells - 2
            for cells in cells_by_color
                gaps = diff(sort(cells))
                periodic && length(cells) > 1 && push!(gaps, minimum(cells) + ring - maximum(cells))
                @test all(≥(separation), gaps)
                regions = map(cells) do cell
                    Set(periodic ? 2 + mod(cell - 2 + offset, ring) : cell + offset for offset in (-max_jump):max_jump)
                end
                @test all(isdisjoint(regions[a], regions[b]) for a in eachindex(regions) for b in (a + 1):length(regions))
            end
        end
    end
    @test length(lines) == length(seen) == 546
    @test seen == Set((n, jump, periodic) for n in 1:40 for jump in 0:6 for periodic in (false, true) if !periodic || n ≥ 3)
end
