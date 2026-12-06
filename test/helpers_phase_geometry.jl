# Reference phase fractions at the staggered nodes of a grid with vertices `vs` (one vector
# per direction): a node is shifted by half a cell (onto a vertex) along the directions where
# `offsets` is 1 and sits at a cell center along the others; each particle of an adjacent cell
# within half of that cell's width of the node contributes its bilinear weight.
function reference_phase_ratios(particles, phases, vs, offsets, nphases)
    index, phase = JustPIC.to_cpu.((particles.index, phases))
    coords = JustPIC.to_cpu.(particles.coords)
    N = length(vs)
    n = length.(vs) .- 1
    centers = map(v -> (v[1:(end - 1)] .+ v[2:end]) ./ 2, vs)
    return map(CartesianIndices(n .+ offsets)) do M
        M = Tuple(M)
        node = ntuple(d -> isone(offsets[d]) ? vs[d][M[d]] : centers[d][M[d]], N)
        w = zeros(nphases)
        for c in Iterators.product(ntuple(d -> isone(offsets[d]) ? ((M[d] - 1):M[d]) : (M[d]:M[d]), N)...)
            all(1 .≤ c .≤ n) || continue
            dc = ntuple(d -> vs[d][c[d] + 1] - vs[d][c[d]], N)
            for ip in cellaxes(index)
                (CAI.@index index[ip, (c .+ 1)...]) || continue
                p = ntuple(d -> CAI.@index(coords[d][ip, (c .+ 1)...]), N)
                all(abs.(p .- node) .≤ dc ./ 2) || continue
                w[Int(CAI.@index phase[ip, (c .+ 1)...])] += prod(1 .- abs.(p .- node) ./ dc)
            end
        end
        w ./ sum(w)
    end
end

# Phase fractions at every staggered node match `reference_phase_ratios` on a refined grid.
function check_staggered_phase_ratios(vs)
    N = length(vs)
    centers = map(v -> (v[1:(end - 1)] .+ v[2:end]) ./ 2, vs)
    ghosted(d) = vcat(2 * vs[d][1] - centers[d][1], centers[d], 2 * vs[d][end] - centers[d][end])
    grids = ntuple(d -> ntuple(k -> k == d ? vs[k] : ghosted(k), N), N)
    particles = init_particles(backend, 4^N, 2 * 4^N, 2^N, grids...)
    phases, = init_cell_arrays(particles, Val(1))
    # two phases on either side of a curved interface, and a thin strip along the first
    # x boundary so that boundary nodes see both phases
    index, coords, host = JustPIC.to_cpu(particles.index), JustPIC.to_cpu.(particles.coords), JustPIC.to_cpu(phases)
    for I in CartesianIndices(size(index)), ip in cellaxes(index)
        (CAI.@index index[ip, Tuple(I)...]) || continue
        p = ntuple(d -> CAI.@index(coords[d][ip, Tuple(I)...]), N)
        phase_one = sin(7 * p[1]) + cos(5 * p[2]) + p[N] > 1 || p[1] < vs[1][1] + (vs[1][2] - vs[1][1]) / 3
        CAI.@index host[ip, Tuple(I)...] = phase_one ? one(FT) : 2 * one(FT)
    end
    copyto!(phases.data, isone(CellArrays.blocklength(phases)) ? host.data : permutedims(host.data, (3, 2, 1)))
    ratios = PhaseRatios(FT, backend, 2, length.(vs) .- 1)
    update_phase_ratios!(ratios, particles, phases)
    nodes = N == 2 ? ((:Vx, (1, 0)), (:Vy, (0, 1))) :
        ((:Vx, (1, 0, 0)), (:Vy, (0, 1, 0)), (:Vz, (0, 0, 1)), (:xy, (1, 1, 0)), (:yz, (0, 1, 1)), (:xz, (1, 0, 1)))
    for (name, offsets) in nodes
        reference = reference_phase_ratios(particles, phases, vs, offsets, 2)
        actual = JustPIC.to_cpu(getproperty(ratios, name))
        @testset "$name" begin
            @test all(CartesianIndices(reference)) do M
                a, r = collect(actual[M]), reference[M]
                all(isnan, r) ? all(isnan, a) : isapprox(a, r; atol = 64 * eps(FT))
            end
        end
    end
    return nothing
end
