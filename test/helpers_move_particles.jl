# Fixtures for the `move_particles!` slot-occupancy regression tests (2D and 3D).
import KernelAbstractions: @kernel, @index

@kernel function cached_cell_lookup_kernel!(actual, expected, grid, positions, seeds)
    k = @index(Global)
    x, i = positions[k], seeds[k]
    actual[k] = JustPIC.move_cell_index(x, grid, i, JustPIC.move_cell_bounds(grid, i))
    expected[k] = JustPIC.half_open_cell(x, grid, i)
end

function check_cached_cell_lookup(backend, ::Type{T}) where {T}
    be = JustPIC.ka_backend(TA(backend)(zeros(T, 1)))
    for nodes in (
            LinRange(T(0), T(1), 7),
            range(T(0); step = T(0.125), length = 7),
            T[0, 0.03, 0.12, 0.35, 0.61, 0.82, 1],
        )
        grid = JustPIC.backend_grid(be, nodes, T)
        vertices = collect(nodes)
        queries = vcat(
            prevfloat.(vertices), vertices, nextfloat.(vertices),
            (vertices[1:(end - 1)] .+ vertices[2:end]) ./ 2,
            T[-2, 3],
        )
        # Every seed: staying, neighboring, long-jump, boundary and clamped cases.
        positions = repeat(queries, length(nodes) - 1)
        seeds = repeat(Int32.(1:(length(nodes) - 1)); inner = length(queries))
        actual = TA(backend)(zeros(Int32, length(positions)))
        expected = similar(actual)
        JustPIC.launch!(
            be, cached_cell_lookup_kernel!, length(positions),
            actual, expected, grid, TA(backend)(positions), TA(backend)(seeds),
        )
        @test Array(actual) == Array(expected)
    end
    return nothing
end

# Writes particle `n` into slot `slots[n]` of cell `(cells[1][n], cells[2][n], ...)`;
# companion field `k` receives `k * ids[n]`.
@kernel function place_particles_kernel!(
        index, coords, fields, cells::NTuple{N}, slots, pos::NTuple{N}, ids
    ) where {N}
    n = @index(Global)
    I = ntuple(d -> cells[d][n], Val(N))
    ip = slots[n]
    CAI.@index index[ip, I...] = true
    for d in 1:N
        CAI.@index coords[d][ip, I...] = pos[d][n]
    end
    for k in eachindex(fields)
        CAI.@index fields[k][ip, I...] = k * ids[n]
    end
end

function clear_particles!(particles, fields)
    fill!(particles.index.data, false)
    foreach((particles.coords..., fields...)) do x
        fill!(x.data, convert(eltype(x.data), NaN))
    end
    return nothing
end

function check_boundary_move(backend, particles, fields)
    T = eltype(eltype(particles.coords[1]))
    N = length(particles.coords)
    source = ntuple(_ -> 3, Val(N))
    vertices = Array.(particles.xvi)
    dev = TA(backend)
    sweep() = JustPIC.sweep_cells!(
        particles, particles.xvi, fields,
        JustPIC.physical_domain_limits(particles), ntuple(_ -> false, Val(N)),
        ntuple(_ -> 1, Val(N)), false,
    )
    for d in 1:N, side in (0, 1)
        destination = ntuple(i -> source[i] + (i == d ? side : 0), Val(N))
        position = ntuple(Val(N)) do i
            i == d ? vertices[i][source[i] + side] : (vertices[i][3] + vertices[i][4]) / 2
        end
        clear_particles!(particles, fields)
        JustPIC.launch!(
            JustPIC.ka_backend(particles.index), place_particles_kernel!, 1,
            particles.index, particles.coords, fields,
            ntuple(i -> dev([source[i]]), Val(N)), dev([1]),
            ntuple(i -> dev([position[i]]), Val(N)), dev(T[1]),
        )
        # Two sweeps make a repeated self-move fail without hanging the test runner.
        sweep()
        @test !sweep().progress
        @test count(Array(particles.index.data)) == 1
        index_h = to_cpu(particles.index)
        coords_h, fields_h = to_cpu.(particles.coords), to_cpu.(fields)
        @test CAI.@index(index_h[1, destination...])
        @test map(c -> CAI.@index(c[1, destination...]), coords_h) == position
        @test map(f -> CAI.@index(f[1, destination...]), fields_h) == ntuple(k -> T(k), length(fields))
    end
    return nothing
end

# One source cell holds `leaving[k]` in slot `k`: a particle whose coordinates lie in the
# neighbour `source + leaving[k]` (or in `source` itself for a zero offset). Every
# destination cell listed in `free` is otherwise full, keeping only `free[offset]` empty.
# After `move_particles!` each particle must sit, with its fields and coordinates, in a
# free slot of its own destination cell, and the residents must not have moved.
function check_fragmented_move(
        backend, particles, fields, source::NTuple{N, Int}, leaving, free
    ) where {N}
    T = eltype(eltype(particles.coords[1]))
    max_xcell = particles.max_xcell
    @assert length(leaving) ≤ max_xcell
    xci = Array.(particles.xci)
    centre(cell) = ntuple(d -> xci[d][cell[d]], Val(N))

    cells = NTuple{N, Int}[]
    slots = Int[]
    pos = NTuple{N, T}[]
    expected = Dict{T, Any}()
    function add!(cell, slot, x, cell_after, slots_after)
        push!(cells, cell)
        push!(slots, slot)
        push!(pos, x)
        expected[T(length(cells))] = (; cell = cell_after, slots = slots_after, x)
        return nothing
    end

    for (slot, offset) in enumerate(leaving)
        dest = source .+ offset
        moves = any(!iszero, offset)
        add!(source, slot, centre(dest), moves ? dest : source, moves ? free[offset] : [slot])
    end
    for (offset, free_slots) in free, slot in setdiff(1:max_xcell, free_slots)
        dest = source .+ offset
        add!(dest, slot, centre(dest), dest, [slot])
    end

    total = length(cells)
    clear_particles!(particles, fields)
    dev = TA(backend)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, total,
        particles.index, particles.coords, fields,
        ntuple(d -> dev(getindex.(cells, d)), Val(N)), dev(slots),
        ntuple(d -> dev(getindex.(pos, d)), Val(N)), dev(T.(1:total)),
    )
    move_particles!(particles, fields)

    index_h = to_cpu(particles.index)
    coords_h = to_cpu.(particles.coords)
    fields_h = to_cpu.(fields)
    found = NamedTuple[]
    for I in CartesianIndices(size(index_h)), ip in 1:JustPIC.cellnum(index_h)
        cell = Tuple(I)
        CAI.@index(index_h[ip, cell...]) || continue
        push!(
            found, (;
                id = CAI.@index(fields_h[1][ip, cell...]),
                cell, slot = ip,
                x = map(c -> CAI.@index(c[ip, cell...]), coords_h),
                f = map(f -> CAI.@index(f[ip, cell...]), fields_h),
            )
        )
    end

    @test length(found) == total
    @test sort(map(p -> p.id, found)) == T.(1:total)
    @test all(p -> p.cell == expected[p.id].cell, found)
    @test all(p -> p.slot in expected[p.id].slots, found)
    @test all(p -> p.x == expected[p.id].x, found)
    @test all(p -> p.f == ntuple(k -> k * p.id, length(fields)), found)
    return nothing
end

function check_full_destination_overflow(particles, fields)
    T = eltype(eltype(particles.coords[1]))
    N = length(particles.coords)
    max_xcell = particles.max_xcell
    source = ntuple(_ -> 3, Val(N))
    destination = ntuple(_ -> 4, Val(N))
    xci = Array.(particles.xci)
    position = ntuple(d -> xci[d][destination[d]], Val(N))

    total = max_xcell + 1
    cells = ntuple(d -> fill(destination[d], total), Val(N))
    cells = ntuple(d -> (cells[d][end] = source[d]; cells[d]), Val(N))
    slots = vcat(collect(1:max_xcell), [1])
    positions = ntuple(d -> fill(position[d], total), Val(N))
    ids = T.(1:total)
    clear_particles!(particles, fields)
    dev = TA(backend)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, total,
        particles.index, particles.coords, fields,
        ntuple(d -> dev(cells[d]), Val(N)), dev(slots),
        ntuple(d -> dev(positions[d]), Val(N)), dev(ids),
    )

    @test isnothing(move_particles!(particles, fields; verbose = true))
    index = Array(particles.index.data)
    @test count(index) == max_xcell
    @test all(CAI.@index(particles.index[slot, destination...]) for slot in 1:max_xcell)
    @test !any(CAI.@index(particles.index[slot, source...]) for slot in 1:max_xcell)
    for slot in 1:max_xcell, (k, field) in enumerate(fields)
        @test CAI.@index(field[slot, destination...]) == k * slot
    end
    return nothing
end

# Three cells in a row along the first direction: the full cell `a` sends all its particles
# to the full cell `b`, which sends all its particles to the empty cell `c`. `a` is swept
# before `b`, so `b` is full only until its own particles have left (#378); nothing may be
# dropped.
function check_transiently_full_destination(particles, fields)
    T = eltype(eltype(particles.coords[1]))
    N = length(particles.coords)
    max_xcell = particles.max_xcell
    a, b, c = ntuple(i -> ntuple(d -> d == 1 ? i + 1 : 3, Val(N)), 3)
    xci = Array.(particles.xci)
    centre(cell) = ntuple(d -> T(xci[d][cell[d]]), Val(N))

    total = 2 * max_xcell
    cells = ntuple(d -> [fill(a[d], max_xcell); fill(b[d], max_xcell)], Val(N))
    slots = repeat(1:max_xcell, 2)
    positions = ntuple(d -> [fill(centre(b)[d], max_xcell); fill(centre(c)[d], max_xcell)], Val(N))
    clear_particles!(particles, fields)
    dev = TA(backend)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, total,
        particles.index, particles.coords, fields,
        ntuple(d -> dev(cells[d]), Val(N)), dev(slots),
        ntuple(d -> dev(positions[d]), Val(N)), dev(T.(1:total)),
    )
    move_particles!(particles, fields)

    fields_h = to_cpu.(fields)
    @test count(particles.index.data) == total
    for (cell, ids) in ((b, 1:max_xcell), (c, (max_xcell + 1):total))
        @test sort([CAI.@index(fields_h[1][slot, cell...]) for slot in 1:max_xcell]) == T.(ids)
        @test all(CAI.@index(fields_h[2][slot, cell...]) == 2 * CAI.@index(fields_h[1][slot, cell...]) for slot in 1:max_xcell)
    end
    return nothing
end

# Three cells in a row along the first direction: `c` is full and its particles stay, the full
# cell `b` sends all its particles to `c`, and `a` sends one particle to `b`. The particles of
# `b` can never enter `c` and are dropped, which frees `b` for the particle from `a`.
function check_full_destination_chain(particles, fields)
    T = eltype(eltype(particles.coords[1]))
    N = length(particles.coords)
    max_xcell = particles.max_xcell
    a, b, c = ntuple(i -> ntuple(d -> d == 1 ? i + 1 : 3, Val(N)), 3)
    xci = Array.(particles.xci)
    centre(cell) = ntuple(d -> T(xci[d][cell[d]]), Val(N))

    total = 2 * max_xcell + 1
    cells = ntuple(d -> [fill(c[d], max_xcell); fill(b[d], max_xcell); a[d]], Val(N))
    slots = [repeat(1:max_xcell, 2); 1]
    positions = ntuple(d -> [fill(centre(c)[d], 2 * max_xcell); centre(b)[d]], Val(N))
    clear_particles!(particles, fields)
    dev = TA(backend)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, total,
        particles.index, particles.coords, fields,
        ntuple(d -> dev(cells[d]), Val(N)), dev(slots),
        ntuple(d -> dev(positions[d]), Val(N)), dev(T.(1:total)),
    )
    move_particles!(particles, fields)

    index_h = to_cpu(particles.index)
    fields_h = to_cpu.(fields)
    ids(cell) = sort([CAI.@index(fields_h[1][slot, cell...]) for slot in 1:max_xcell if CAI.@index(index_h[slot, cell...])])
    @test count(Array(particles.index.data)) == max_xcell + 1
    @test ids(c) == T.(1:max_xcell)
    @test ids(b) == [T(total)]
    @test isempty(ids(a))
    return nothing
end

# All three cells are full and swept in order a, b, c. The particles in c leave
# the domain, so later sweeps must propagate its vacancies without dropping a or b.
function check_exit_unblocks_destination(backend, ::Type{T}, ::Val{N}) where {T, N}
    xv = LinRange(zero(T), one(T), 9)
    xc_extended = LinRange(-one(T) / 16, T(17) / 16, 10)
    velocity_grids = ntuple(d -> ntuple(i -> i == d ? xv : xc_extended, Val(N)), Val(N))
    particles = init_particles(backend, 4, 4, 1, velocity_grids...)
    fields = init_cell_arrays(particles, Val(2))
    capacity = particles.max_xcell
    a, b, c = ntuple(i -> ntuple(d -> d == 1 ? i + 3 : 3, Val(N)), 3)
    xci = Array.(particles.xci)
    centre(cell) = ntuple(d -> T(xci[d][cell[d]]), Val(N))
    outside = ntuple(d -> d == 1 ? T(2) : centre(c)[d], Val(N))
    total = 3 * capacity
    cells = ntuple(d -> repeat([a[d], b[d], c[d]]; inner = capacity), Val(N))
    positions = ntuple(d -> repeat([centre(b)[d], centre(c)[d], outside[d]]; inner = capacity), Val(N))
    clear_particles!(particles, fields)
    dev = TA(backend)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, total,
        particles.index, particles.coords, fields,
        ntuple(d -> dev(cells[d]), Val(N)), dev(repeat(1:capacity, 3)),
        ntuple(d -> dev(positions[d]), Val(N)), dev(T.(1:total)),
    )
    move_particles!(particles, fields)

    index_h = to_cpu(particles.index)
    coords_h = to_cpu.(particles.coords)
    fields_h = to_cpu.(fields)
    @test count(Array(particles.index.data)) == 2 * capacity
    @test !any(CAI.@index(index_h[slot, a...]) for slot in 1:capacity)
    for (cell, ids) in ((b, 1:capacity), (c, (capacity + 1):(2 * capacity)))
        @test all(CAI.@index(index_h[slot, cell...]) for slot in 1:capacity)
        @test sort([CAI.@index(fields_h[1][slot, cell...]) for slot in 1:capacity]) == T.(ids)
        @test all(CAI.@index(fields_h[2][slot, cell...]) == 2 * CAI.@index(fields_h[1][slot, cell...]) for slot in 1:capacity)
        @test all(CAI.@index(coords_h[d][slot, cell...]) == centre(cell)[d] for d in 1:N, slot in 1:capacity)
    end
    return nothing
end

function check_clean_particles(particles, fields)
    T = eltype(eltype(particles.coords[1]))
    N = length(particles.coords)
    cell = ntuple(_ -> 3, Val(N))
    destination = ntuple(_ -> 4, Val(N))
    xvi = Array.(particles.xvi)
    position = ntuple(d -> xvi[d][destination[d]] + (xvi[d][destination[d] + 1] - xvi[d][destination[d]]) / 2, Val(N))

    clear_particles!(particles, fields)
    dev = TA(backend)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, 1,
        particles.index, particles.coords, fields,
        ntuple(_ -> dev([cell[1]]), Val(N)), dev([1]),
        ntuple(d -> dev([position[d]]), Val(N)), dev(T[1]),
    )

    clean_particles!(particles, particles.xvi, fields)
    @test !any(Array(particles.index.data))
    for coords in particles.coords
        @test all(isnan, Array(coords.data))
    end

    # cells are half-open, as in `move_particles!`: the lower corner of `cell` belongs to it
    # and its upper corner does not
    lower = ntuple(d -> T(xvi[d][cell[d]]), Val(N))
    upper = ntuple(d -> T(xvi[d][cell[d] + 1]), Val(N))
    clear_particles!(particles, fields)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, 2,
        particles.index, particles.coords, fields,
        ntuple(d -> dev([cell[d], cell[d]]), Val(N)), dev([1, 2]),
        ntuple(d -> dev([lower[d], upper[d]]), Val(N)), dev(T[1, 2]),
    )
    clean_particles!(particles, particles.xvi, fields)
    @test count(Array(particles.index.data)) == 1
    @test CAI.@index(particles.index[1, cell...])
    @test ntuple(d -> CAI.@index(particles.coords[d][1, cell...]), Val(N)) == lower
    return nothing
end

# Particles on cell faces (common in Float32): `v` lies on the vertex between the cells `a` and
# `a + e₁`, and the full cell `f` holds one resident on its lower face along direction 2 and
# receives `q` from its right neighbour. A face belongs to the cell above it, so `v` moves once
# into `a + e₁`, `f` is settled and `q` is dropped. The second sweep must report neither
# progress nor a full destination; otherwise `move_particles!` never ends (#387).
function check_particles_on_cell_faces(particles, fields)
    T = eltype(eltype(particles.coords[1]))
    N = length(particles.coords)
    max_xcell = particles.max_xcell
    xvi = Array.(particles.xvi)
    xci = Array.(particles.xci)
    centre(cell) = ntuple(d -> T(xci[d][cell[d]]), Val(N))
    a = ntuple(_ -> 3, Val(N))
    f = ntuple(_ -> 4, Val(N))
    right(cell) = ntuple(d -> cell[d] + (d == 1), Val(N))

    v = ntuple(d -> d == 1 ? T(xvi[1][a[1] + 1]) : centre(a)[d], Val(N))
    on_face = ntuple(d -> d == 2 ? T(xvi[2][f[2]]) : centre(f)[d], Val(N))
    cells = [a; fill(f, max_xcell); right(f)]
    slots = [1; 1:max_xcell; 1]
    positions = [v; on_face; fill(centre(f), max_xcell - 1); centre(f)]
    clear_particles!(particles, fields)
    dev = TA(backend)
    JustPIC.launch!(
        JustPIC.ka_backend(particles.index), place_particles_kernel!, length(cells),
        particles.index, particles.coords, fields,
        ntuple(d -> dev(getindex.(cells, d)), Val(N)), dev(slots),
        ntuple(d -> dev(getindex.(positions, d)), Val(N)), dev(T.(eachindex(cells))),
    )

    sweep() = JustPIC.sweep_cells!(
        particles, particles.xvi, fields,
        JustPIC.physical_domain_limits(particles), ntuple(_ -> false, Val(N)),
        ntuple(_ -> 1, Val(N)), false,
    )
    @test sweep() == (; jump = ntuple(_ -> 0, Val(N)), full = false, progress = true, dropped = 1)
    @test sweep() == (; jump = ntuple(_ -> 0, Val(N)), full = false, progress = false, dropped = 0)

    @test count(Array(particles.index.data)) == max_xcell + 1
    @test CAI.@index(particles.index[1, right(a)...])
    @test ntuple(d -> CAI.@index(particles.coords[d][1, right(a)...]), Val(N)) == v
    @test all(CAI.@index(particles.index[slot, f...]) for slot in 1:max_xcell)
    return nothing
end

# Particles of the unit box with `n` uniform cells per side
function unit_box_particles(backend, ::Type{T}, n, ::Val{N}) where {T, N}
    h = one(T) / n
    xv, xg = LinRange(zero(T), one(T), n + 1), LinRange(-h / 2, 1 + h / 2, n + 2)
    return init_particles(backend, 2^N, 2^N, 1, ntuple(c -> ntuple(d -> d == c ? xv : xg, N), N)...)
end

# Grids of the unit box whose ghost-extended vertex range `particles.xvi` places a wall node a
# rounding error inside (`inward`) or outside the domain, as `(n, side)` with side 1 for the
# lower wall and 2 for the upper one: the first such `n` for each side, if any.
function rounded_wall_grids(backend, ::Type{T}, inward) where {T}
    found = Tuple{Int, Int}[]
    for side in 1:2
        n = findfirst(3:200) do n
            x = Array(unit_box_particles(backend, T, n, Val(2)).xvi[1])
            node = side == 1 ? x[2] : x[end - 1]
            wall = side == 1 ? zero(T) : one(T)
            side == 1 ? (node > wall) == inward && node != wall : (node < wall) == inward && node != wall
        end
        isnothing(n) || push!(found, (n + 2, side))
    end
    return found
end

# A particle inside the domain but beyond a wall node shifted inwards stays in its interior wall
# cell through `move_particles!`, the sweep of `move_particles!`, and `clean_particles!`. A particle
# outside the domain but within a wall cell widened by a node shifted outwards is removed.
function check_particles_at_rounded_walls(backend, ::Type{T}, ::Val{N}) where {T, N}
    dev = TA(backend)
    for inward in (true, false)
        grids = rounded_wall_grids(backend, T, inward)
        # Float32 and Float64 both have such grids for n ≤ 200, in each direction
        @test !isempty(grids)
        for (n, side) in grids, d in 1:N
            particles = unit_box_particles(backend, T, n, Val(N))
            fields = init_cell_arrays(particles, Val(1))
            x, xci = Array(particles.xvi[d]), Array.(particles.xci)
            node = side == 1 ? x[2] : x[end - 1]
            # inward: between the node and the wall; outward: the wall itself (upper; the domain
            # is half-open) or between the wall and the node (lower)
            xd = side == 2 ? (inward ? prevfloat(one(T)) : one(T)) : node / 2
            cell = ntuple(i -> i == d ? (side == 1 ? 2 : n + 1) : 2 + n ÷ 2, Val(N))
            position = ntuple(i -> i == d ? xd : xci[i][cell[i]], Val(N))
            sweep!(p) = JustPIC.sweep_cells!(
                p, p.xvi, fields, JustPIC.physical_domain_limits(p),
                ntuple(_ -> false, Val(N)), ntuple(_ -> 1, Val(N)), false,
            )
            operations = (
                "move_particles!" => p -> move_particles!(p, fields),
                "sweep" => sweep!,
                "clean_particles!" => p -> clean_particles!(p, p.xvi, fields),
            )
            for (name, op!) in operations
                label = "$name, n = $n, node $(inward ? "inside" : "outside") the $(side == 1 ? "lower" : "upper") wall of axis $d"
                @testset "$label" begin
                    clear_particles!(particles, fields)
                    JustPIC.launch!(
                        JustPIC.ka_backend(particles.index), place_particles_kernel!, 1,
                        particles.index, particles.coords, fields,
                        ntuple(i -> dev([cell[i]]), Val(N)), dev([1]),
                        ntuple(i -> dev([position[i]]), Val(N)), dev(T[1]),
                    )
                    op!(particles)
                    @test count(Array(particles.index.data)) == inward
                    index_h = to_cpu(particles.index)
                    @test CAI.@index(index_h[1, cell...]) == inward
                end
            end
        end
    end
    return nothing
end
