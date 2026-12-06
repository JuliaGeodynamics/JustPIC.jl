const BACKEND_NAME = get(ENV, "JULIA_JUSTPIC_BACKEND", "CPU")

@static if BACKEND_NAME == "AMDGPU"
    using AMDGPU
elseif BACKEND_NAME == "CUDA"
    using CUDA
elseif BACKEND_NAME == "Metal"
    using Metal
end

using JustPIC, CellArrays, Test, LinearAlgebra, Statistics
import CellArraysIndexing as CAI
import KernelAbstractions: @kernel, @index, CPU

const backend = @static if BACKEND_NAME == "AMDGPU"
    AMDGPU.ROCBackend
elseif BACKEND_NAME == "CUDA"
    CUDA.CUDABackend
elseif BACKEND_NAME == "Metal"
    Metal.MetalBackend
else
    CPU
end

# Metal has no Float64; JULIA_JUSTPIC_PRECISION=Float32 runs the same paths on CPU
const FT = if BACKEND_NAME == "Metal" || get(ENV, "JULIA_JUSTPIC_PRECISION", "") == "Float32"
    Float32
else
    Float64
end

include(joinpath(@__DIR__, "helpers_backend.jl"))
include(joinpath(@__DIR__, "helpers_phase_geometry.jl"))
check_backend(BACKEND_NAME, backend, FT)

function expand_range(x::LinRange)
    dx = x[2] - x[1]
    n = length(x)
    x1, x2 = extrema(x)
    xI = x1 - dx
    xF = x2 + dx
    return LinRange(xI, xF, n + 2)
end

function expand_range(x::AbstractVector)
    dx_left = x[2] - x[1]
    dx_right = x[end] - x[end - 1]
    x1, x2 = extrema(x)
    xI = x1 - dx_left
    xF = x2 + dx_right
    return vcat(xI, x, xF)
end

function _nodal_weights(x)
    weights = Vector{eltype(x)}(undef, length(x))
    weights[1] = (x[2] - x[1]) / 2
    weights[end] = (x[end] - x[end - 1]) / 2
    for i in 2:(length(x) - 1)
        weights[i] = (x[i + 1] - x[i - 1]) / 2
    end
    return weights
end

function _weighted_integral_2D(field, xvi)
    values = Array(field)[2:(end - 1), 2:(end - 1)]
    wx, wy = _nodal_weights.(xvi)
    return sum(values .* reshape(wx, :, 1) .* reshape(wy, 1, :))
end

# Analytical flow solution
vx_stream(x, y) = 250 * sin(π * x) * cos(π * y)
vy_stream(x, y) = -250 * cos(π * x) * sin(π * y)

# Analytical flow solution
vi_stream(x) = π * FT(1.0e-5) * (x - FT(0.5))

phase_ratio_sums_ok(A) = all(x -> iszero(x) || x ≈ 1, sum.(to_cpu(A)))

function setup_circle_particles(particles, pPhases, n_circle, x_circle, y_circle, x_shift)
    for ip in 1:n_circle
        particles.coords[1].data[1, ip, 1] = x_circle[ip]
        particles.coords[2].data[1, ip, 1] = y_circle[ip]
        particles.index.data[1, ip, 1] = true
        pPhases.data[1, ip, 1] = 1.0
    end

    # Move the circular cluster to the right before reinjection.
    for ip in 1:n_circle
        particles.coords[1].data[1, ip, 1] += x_shift
    end

    return particles, pPhases
end
struct ForceInjectionPoint2D{T}
    coords::NTuple{2, T}
    active::Bool
end


Base.isnan(p::ForceInjectionPoint2D) = !p.active
Base.getindex(p::ForceInjectionPoint2D, i::Int) = p.coords[i]

@testset "Uniform nonperiodic grids stay as ranges" begin
    for xv in (LinRange(FT(0), FT(1), 5), range(FT(0); step = FT(0.25), length = 5))
        xc = xv isa LinRange ? LinRange(FT(0.125), FT(0.875), 4) : range(FT(0.125); step = FT(0.25), length = 4)
        xc_ghosted = JustPIC.add_periodic_ghost_nodes(xc)
        for N in (2, 3)
            grids = ntuple(d -> ntuple(i -> i == d ? xv : xc_ghosted, N), N)
            for periodic in (ntuple(_ -> false, N), ntuple(d -> isone(d), N))
                _, xci, xvi, di, _ = JustPIC.staggered_grids(backend, grids; periodic)
                @test all(x -> x isa AbstractRange{FT}, xci)
                @test all(x -> x isa AbstractRange{FT}, xvi)
                @test all(x -> collect(x) ≈ FT[-0.125, 0.125, 0.375, 0.625, 0.875, 1.125], xci)
                @test all(x -> collect(x) ≈ FT[-0.25, 0, 0.25, 0.5, 0.75, 1, 1.25], xvi)
                @test all(dx -> dx isa FT && dx ≈ FT(0.25), di.center)
                @test all(dx -> dx isa FT && dx ≈ FT(0.25), di.vertex)
            end
        end
    end
end

@testset "Subgrid diffusion 2D" begin
    nxcell, max_xcell, min_xcell = 12, 12, 1
    n = 5 # number of vertices
    nx = ny = n - 1
    Lx = Ly = FT(1)
    # nodal vertices
    xvi = xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dxi = dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    # nodal centers
    xc, yc = LinRange(0 + dx / 2, Lx - dx / 2, n - 1), LinRange(0 + dy / 2, Ly - dy / 2, n - 1)
    # staggered grid velocity nodal locations
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv
    grid_vel = grid_vx, grid_vy
    # Initialize particles & particle fields
    particles = JustPIC.init_particles(
        backend, nxcell, max_xcell, min_xcell, grid_vel...; periodic = (true, true),
    )

    arrays = JustPIC.SubgridDiffusionCellArrays(particles)
    # Test they are allocated in the right backend
    @test arrays.ΔT_subgrid isa TA(backend)
    @test arrays.pT0.data isa TA(backend)
    @test arrays.pΔT.data isa TA(backend)
    @test arrays.dt₀.data isa TA(backend)

    @test_throws ArgumentError SubgridDiffusionCellArrays(1)

    # with `d = 0` the subgrid correction vanishes and the particles pick up
    # the resolved increment as it stands
    xvi_p = JustPIC.add_periodic_ghost_nodes.(xvi)
    xci_p = JustPIC.add_periodic_ghost_nodes.((xc, yc))
    ΔT_const = FT(3.5)
    ΔT_grid = TA(backend)(fill(ΔT_const, size(particles.index)))
    active = Array(particles.index.data)

    T_vertex = TA(backend)([y for x in xvi_p[1], y in xvi_p[2]])
    pT, = JustPIC.init_cell_arrays(particles, Val(1))
    JustPIC.grid2particle!(pT, T_vertex, particles)
    pT_before = copy(Array(pT.data))
    subgrid_diffusion!(pT, T_vertex, ΔT_grid, arrays, particles, FT(1); d = FT(0))
    @test Array(pT.data)[active] ≈ (pT_before .+ ΔT_const)[active]

    arrays_c = JustPIC.SubgridDiffusionCellArrays(particles; loc = :center)
    T_centroid = TA(backend)([y for x in xci_p[1], y in xci_p[2]])
    pTc, = JustPIC.init_cell_arrays(particles, Val(1))
    JustPIC.centroid2particle!(pTc, T_centroid, particles)
    pTc_before = copy(Array(pTc.data))
    subgrid_diffusion_centroid!(pTc, T_centroid, ΔT_grid, arrays_c, particles, FT(1); d = FT(0))
    @test Array(pTc.data)[active] ≈ (pTc_before .+ ΔT_const)[active]
    # stale ghost values of the subgrid buffer must not leak into boundary particles
    fill!(arrays_c.ΔT_subgrid, FT(1.0e6))
    JustPIC.centroid2particle!(pTc, T_centroid, particles)
    subgrid_diffusion_centroid!(pTc, T_centroid, ΔT_grid, arrays_c, particles, FT(1); d = FT(0))
    @test Array(pTc.data)[active] ≈ (pTc_before .+ ΔT_const)[active]
    @test all(≈(ΔT_const), Array(arrays_c.ΔT_subgrid))

    # an increment linear in x is interpolated exactly, which pins down the layout of
    # `ΔT_grid` and the ghost values the boundary particles read; with a zero temperature
    # and `d = 0` the particles end up with the interpolated increment
    px_active = Array(particles.coords[1].data)[active]
    for (diffuse!, arrs, nodes) in (
            (subgrid_diffusion!, arrays, Array(particles.xvi[1])),
            (subgrid_diffusion_centroid!, arrays_c, Array(particles.xci[1])),
        )
        ΔT_linear = TA(backend)([nodes[i] for i in axes(particles.index, 1), j in axes(particles.index, 2)])
        T_zero = TA(backend)(zeros(FT, length(nodes), length(nodes)))
        pT_linear, = JustPIC.init_cell_arrays(particles, Val(1))
        diffuse!(pT_linear, T_zero, ΔT_linear, arrs, particles, FT(1); d = FT(0))
        @test Array(pT_linear.data)[active] ≈ px_active
    end

    # a resolved-grid increment without ghost nodes is rejected rather than read out of bounds
    @test_throws "ΔT_grid must have the size of the ghosted cell grid" subgrid_diffusion!(
        pT, T_vertex, TA(backend)(zeros(FT, nx, ny)), arrays, particles, FT(1)
    )
    @test_throws "ΔT_grid must have the size of the ghosted cell grid" subgrid_diffusion_centroid!(
        pTc, T_centroid, TA(backend)(zeros(FT, nx, ny)), arrays_c, particles, FT(1)
    )
end

@testset "Staggered phase ratios on a refined grid 2D" begin
    check_staggered_phase_ratios((FT[0, 0.1, 0.4, 0.6, 1], FT[0, 0.3, 0.5, 0.55, 0.8, 1]))
end

@testset "Particles initialization 2D" begin
    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 12, 24, 6
    n = 101
    nx = ny = n - 1
    ni = nx, ny
    Lx = Ly = FT(1)
    # nodal vertices
    xvi = xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dxi = dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    # nodal centers
    xc, yc = LinRange(0 + dx / 2, Lx - dx / 2, n - 1), LinRange(0 + dy / 2, Ly - dy / 2, n - 1)
    # staggered grid velocity nodal locations
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    particles1 = JustPIC.init_particles(
        backend, nxcell, max_xcell, min_xcell, (grid_vx, grid_vy)...,
    )

    particles2 = JustPIC.init_particles(
        backend, nxcell, max_xcell, min_xcell, (grid_vx, grid_vy)...,
    )

    @test particles1.min_xcell == particles2.min_xcell
    @test particles1.max_xcell == particles2.max_xcell
    @test particles1.np == particles2.np
end

@testset "Regularly spaced particles initialization 2D" begin
    nxdim, max_xcell, min_xcell = (3, 2), 4, 2
    n = 5 # number of vertices
    Lx = Ly = FT(1)
    xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    xc, yc = LinRange(dx / 2, Lx - dx / 2, n - 1), LinRange(dy / 2, Ly - dy / 2, n - 1)
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    particles = JustPIC.init_particles(
        backend, nxdim, max_xcell, min_xcell, grid_vx, grid_vy,
    )

    @test particles.nxcell == prod(nxdim)
    # `max_xcell` is raised to fit the requested layout
    @test particles.max_xcell == prod(nxdim)
    @test particles.np == prod(nxdim) * prod(size(particles.index))

    index = to_cpu(particles.index)
    px, py = to_cpu.(particles.coords)
    ni = size(index)

    for I in CartesianIndices(ni)
        interior = all(i -> 1 < I[i] < ni[i], 1:2)
        @test count(index[I]) == (interior ? prod(nxdim) : 0)
    end

    # first physical cell: its lower-left vertex is the first non-ghost node
    I = CartesianIndex(2, 2)
    @test sort(unique(px[I])) ≈ [xv[1] + (i - FT(0.5)) * dx / nxdim[1] for i in 1:nxdim[1]]
    @test sort(unique(py[I])) ≈ [yv[1] + (j - FT(0.5)) * dy / nxdim[2] for j in 1:nxdim[2]]

    # the sub-grid spacing carries across cell boundaries
    J = CartesianIndex(3, 2)
    @test minimum(px[J]) ≈ maximum(px[I]) + dx / nxdim[1]

    # the velocity grids may also be given as plain vectors
    particles_vec = JustPIC.init_particles(
        backend, nxdim, max_xcell, min_xcell, collect.(grid_vx), collect.(grid_vy),
    )
    @test to_cpu(particles_vec.coords[1])[I] ≈ px[I]
    @test to_cpu(particles_vec.coords[2])[I] ≈ py[I]

    @test_throws "number of particles per cell direction must be positive" JustPIC.init_particles(
        backend, (nxdim[1], 0), max_xcell, min_xcell, grid_vx, grid_vy,
    )
end

@testset "Particle injection skips ghost cells 2D" begin
    nxcell, max_xcell, min_xcell = 8, 12, 8
    n = 5
    Lx = Ly = FT(1)
    xvi = xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    xc, yc = LinRange(dx / 2, Lx - dx / 2, n - 1), LinRange(dy / 2, Ly - dy / 2, n - 1)
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    particles = JustPIC.init_particles(
        backend, nxcell, max_xcell, min_xcell, grid_vx, grid_vy,
    )
    pT, = JustPIC.init_cell_arrays(particles, Val(1))
    JustPIC.inject_particles!(particles, (pT,))

    index_cpu = to_cpu(particles.index)
    ghost_empty = all(
        count(index_cpu[i, j]) == 0 for i in axes(index_cpu, 1), j in axes(index_cpu, 2)
            if i in (1, size(index_cpu, 1)) || j in (1, size(index_cpu, 2))
    )
    @test ghost_empty
    @test count(index_cpu[2, 2]) ≥ min_xcell

    fill!(particles.index.data, false)
    foreach(coord -> fill!(coord.data, FT(NaN)), particles.coords)
    @test_nowarn JustPIC.inject_particles!(particles, (pT,))
    @test count(Array(particles.index.data)) == 0
    JustPIC.inject_particles!(particles, ())
    @test count(Array(particles.index.data)) > 0
end

@testset "Particle injection fills every quadrant 2D" begin
    nxcell, max_xcell, min_xcell = 8, 16, 8
    n = 5
    Lx = Ly = FT(1)
    xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    xc, yc = LinRange(dx / 2, Lx - dx / 2, n - 1), LinRange(dy / 2, Ly - dy / 2, n - 1)
    particles = init_particles(
        backend, nxcell, max_xcell, min_xcell, (xv, expand_range(yc)), (expand_range(xc), yv),
    )

    # leave a single cell populated, with every particle in its lower-left quadrant
    cell = (2, 2)
    x0, y0 = xv[1], yv[1]
    fill!(particles.index.data, false)
    foreach(coord -> fill!(coord.data, FT(NaN)), particles.coords)
    for ip in 1:3
        CAI.@index particles.index[ip, cell...] = true
        CAI.@index particles.coords[1][ip, cell...] = x0 + dx * FT(ip) / 16
        CAI.@index particles.coords[2][ip, cell...] = y0 + dy * FT(ip) / 16
    end

    inject_particles!(particles, ())

    # every quadrant, not just the one that was already populated, must be filled
    idx_cell = to_cpu(particles.index)[cell...]
    px_cell = to_cpu(particles.coords[1])[cell...]
    py_cell = to_cpu(particles.coords[2])[cell...]
    min_xquadrant = cld(min_xcell, 4)
    for offset in ((0, 0), (1, 0), (0, 1), (1, 1))
        xlo = x0 + offset[1] * dx / 2
        ylo = y0 + offset[2] * dy / 2
        n_quadrant = count(
            ip -> idx_cell[ip] &&
                xlo ≤ px_cell[ip] < xlo + dx / 2 &&
                ylo ≤ py_cell[ip] < ylo + dy / 2,
            eachindex(idx_cell),
        )
        @test n_quadrant ≥ min_xquadrant
    end
end

@testset "Cell index 2D" begin
    n = 11
    x = range(0, stop = 1, length = n)
    xv = x, x

    px = rand()
    idx = JustPIC.cell_index(px, x)
    @test x[idx] ≤ px < x[idx + 1]

    px, py = rand(2)
    i, j = JustPIC.cell_index((px, py), xv)
    @test x[i] ≤ px < x[i + 1]
    @test x[j] ≤ py < x[j + 1]

    x = range(0, stop = 1, length = n)
    y = range(-1, stop = 0, length = n)
    px, py = rand(), -rand()
    idx = cell_index(py, y)
    @test y[idx] ≤ py < y[idx + 1]

    xv = x, y
    i, j = JustPIC.cell_index((px, py), xv)
    @test x[i] ≤ px < x[i + 1]
    @test y[j] ≤ py < y[j + 1]
    @test JustPIC.find_parent_cell_bisection(last(x), x, length(x)) == length(x) - 1
end

@testset "Ghost nodes 2D" begin
    x = FT[0.0, 0.25, 0.5]
    dx = FT(0.25)
    @test Array(add_ghost_nodes(x, dx; backend)) ≈ FT[-0.25, 0.0, 0.25, 0.5, 0.75]
    # only the lower end lies on the global boundary (0, 1)
    @test Array(add_global_ghost_nodes(x, dx, (FT(0), FT(1)); backend)) ≈ FT[-0.25, 0.0, 0.25, 0.5]
    @test (@test_deprecated add_ghost_nodes(x, dx, (FT(0), FT(1)))) == add_ghost_nodes(x, dx)
end

@testset "Periodic ghost nodes 2D" begin
    xv_uniform = LinRange(FT(0), FT(1), 5)
    xv_uniform_periodic = JustPIC.add_periodic_ghost_nodes(xv_uniform)
    @test xv_uniform_periodic isa LinRange
    @test Array(xv_uniform_periodic) ≈ [-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25]

    xv_refined = FT[0.0, 0.1, 0.3, 0.6, 1.0]
    xv_refined_periodic = JustPIC.add_periodic_ghost_nodes(xv_refined)
    @test xv_refined_periodic isa Vector
    @test xv_refined_periodic ≈ FT[-0.4, 0.0, 0.1, 0.3, 0.6, 1.0, 1.1]

    @test collect(JustPIC.add_periodic_ghost_nodes(0:4)) == [-1, 0, 1, 2, 3, 4, 5]

    xc = LinRange(FT(0.125), FT(0.875), 4)
    grid_vx = xv_uniform, expand_range(xc)
    grid_vy = expand_range(xc), xv_uniform
    particles = init_particles(backend, 4, 8, 2, grid_vx, grid_vy)
    field, = init_cell_arrays(particles, Val(1))

    function reset_particle!(cell, position)
        fill!(particles.index.data, false)
        foreach(coord -> fill!(coord.data, FT(NaN)), particles.coords)
        fill!(field.data, FT(NaN))
        CAI.@index particles.index[1, cell...] = true
        CAI.@index particles.coords[1][1, cell...] = position[1]
        CAI.@index particles.coords[2][1, cell...] = position[2]
        CAI.@index field[1, cell...] = FT(42)
        return nothing
    end

    reset_particle!((5, 3), (FT(1.01), FT(0.375)))
    move_particles!(particles, (field,); periodic_1 = true)
    @test count(Array(particles.index.data)) == 1
    @test CAI.@index(particles.index[1, 2, 3])
    @test CAI.@index(particles.coords[1][1, 2, 3]) ≈ FT(0.01)
    @test CAI.@index(field[1, 2, 3]) == FT(42)

    reset_particle!((2, 3), (FT(-0.01), FT(0.375)))
    move_particles!(particles, (field,); periodic_1 = true)
    @test count(Array(particles.index.data)) == 1
    @test CAI.@index(particles.index[1, 5, 3])
    @test CAI.@index(particles.coords[1][1, 5, 3]) ≈ FT(0.99)
    @test CAI.@index(field[1, 5, 3]) == FT(42)

    reset_particle!((2, 3), (FT(-0.01), FT(0.375)))
    move_particles!(particles, (field,))
    @test count(Array(particles.index.data)) == 0

    # wrapping maps the upper limit onto the lower one, which is inside the domain
    reset_particle!((5, 3), (FT(1), FT(0.375)))
    move_particles!(particles, (field,); periodic_1 = true)
    @test count(Array(particles.index.data)) == 1
    @test CAI.@index(particles.index[1, 2, 3])
    @test CAI.@index(particles.coords[1][1, 2, 3]) == FT(0)
    @test CAI.@index(field[1, 2, 3]) == FT(42)

    Vx = TA(backend)(fill(FT(1), length.(grid_vx)))
    Vy = TA(backend)(fill(FT(0), length.(grid_vy)))
    for method in (Euler(), RungeKutta2(), RungeKutta4())
        reset_particle!((5, 3), (FT(0.99), FT(0.375)))
        advection!(particles, method, (Vx, Vy), FT(0.02); periodic_1 = true)
        move_particles!(particles, (field,); periodic_1 = true)
        @test count(Array(particles.index.data)) == 1
        @test CAI.@index(particles.index[1, 2, 3])
        @test CAI.@index(particles.coords[1][1, 2, 3]) ≈ FT(0.01)
        @test CAI.@index(field[1, 2, 3]) == FT(42)
    end

    for advection_fn in (advection_LinP!, advection_MQS!)
        for method in (Euler(), RungeKutta2(), RungeKutta4())
            reset_particle!((5, 3), (FT(0.99), FT(0.375)))
            advection_fn(particles, method, (Vx, Vy), FT(0.02); periodic_1 = true)
            move_particles!(particles, (field,); periodic_1 = true)
            @test count(Array(particles.index.data)) == 1
            @test CAI.@index(particles.index[1, 2, 3])
            @test CAI.@index(particles.coords[1][1, 2, 3]) ≈ FT(0.01)
            @test CAI.@index(field[1, 2, 3]) == FT(42)
        end
    end

    # the ghost cells of a periodic direction must be empty, but are ordinary cells otherwise
    reset_particle!((1, 3), (FT(0.6), FT(0.375)))
    @test_throws ArgumentError move_particles!(particles, (field,); periodic_1 = true)
    move_particles!(particles, (field,))
    @test count(Array(particles.index.data)) == 1
    @test CAI.@index(particles.index[1, 4, 3])
    @test CAI.@index(field[1, 4, 3]) == FT(42)
end

@testset "Nonperiodic ghost nodes 2D" begin
    xv = FT[0, 0.1, 0.3, 0.6, 1]
    yv = FT[0, 0.2, 0.5, 0.7, 1]
    xc = (xv[1:(end - 1)] .+ xv[2:end]) ./ 2
    yc = (yv[1:(end - 1)] .+ yv[2:end]) ./ 2
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    particles = init_particles(
        backend, 8, 12, 4, grid_vx, grid_vy; periodic = (true, false),
    )

    extend_nonperiodic(x, lower, upper) = vcat(x[1] - (x[2] - x[1]), x, x[end] + (x[end] - x[end - 1]))
    @test Array.(particles.xvi) == (JustPIC.add_periodic_ghost_nodes(xv), extend_nonperiodic(yv, yv[1], yv[end]))
    @test Array.(particles.xci) == (JustPIC.add_periodic_ghost_nodes(xc), extend_nonperiodic(yc, yv[1], yv[end]))

    expected_xci = JustPIC.add_periodic_ghost_nodes(xc)
    expected_yci = extend_nonperiodic(yc, yv[1], yv[end])
    field = TA(backend)([y for _ in expected_xci, y in expected_yci])
    pfield, = init_cell_arrays(particles, Val(1))
    centroid2particle!(pfield, field, particles)
    active = Array(particles.index.data)
    @test Array(pfield.data)[active] ≈ Array(particles.coords[2].data)[active]

    xr = LinRange(FT(0), FT(1), 5)
    cr = LinRange(FT(0.125), FT(0.875), 4)
    particles_range = init_particles(
        backend, 8, 12, 4, (xr, expand_range(cr)), (expand_range(cr), xr);
        periodic = (false, false),
    )
    @test all(x -> x isa AbstractRange{FT}, particles_range.xvi)
    @test all(x -> x isa AbstractRange{FT}, particles_range.xci)
    @test all(isapprox.(Array.(particles_range.xvi), (extend_nonperiodic(xr, xr[1], xr[end]), extend_nonperiodic(xr, xr[1], xr[end]))))
    @test all(isapprox.(Array.(particles_range.xci), (extend_nonperiodic(cr, xr[1], xr[end]), extend_nonperiodic(cr, xr[1], xr[end]))))
end

include(joinpath(@__DIR__, "helpers_move_particles.jl"))

@testset "Particle movement fills free slots per destination 2D" begin
    @testset "cached cell lookup preserves boundaries and long jumps" begin
        check_cached_cell_lookup(backend, FT)
    end
    xv = LinRange(FT(0), FT(1), 5)
    xc = LinRange(FT(0.125), FT(0.875), 4)
    grid_vx = xv, expand_range(xc)
    grid_vy = expand_range(xc), xv
    particles = init_particles(backend, 4, 4, 1, grid_vx, grid_vy)
    fields = init_cell_arrays(particles, Val(2))

    @testset "cell boundaries settle without repeated movement" begin
        check_boundary_move(backend, particles, fields)
    end

    L, R, D, U = (-1, 0), (1, 0), (0, -1), (0, 1)
    scenarios = (
        "two destinations" => ([L, R], Dict(L => [4], R => [1])),
        "four destinations" => ([L, R, D, U], Dict(L => [4], R => [1], D => [2], U => [3])),
        "alternating destinations" => ([L, R, L, R], Dict(L => [3, 4], R => [1, 2])),
        "shared destination and a staying particle" => ([R, L, R, (0, 0)], Dict(R => [2, 3], L => [1])),
        "diagonal destinations" => ([(1, 1), (-1, -1), R, D], Dict((1, 1) => [4], (-1, -1) => [1], R => [3], D => [2])),
    )
    for (name, (leaving, free)) in scenarios
        @testset "$name" begin
            check_fragmented_move(backend, particles, fields, (3, 3), leaving, free)
        end
    end

    @testset "full destination reports overflow" begin
        check_full_destination_overflow(particles, fields)
    end

    @testset "transiently full destination keeps its incoming particles" begin
        check_transiently_full_destination(particles, fields)
    end

    @testset "particles bound for a settled full cell free their source" begin
        check_full_destination_chain(particles, fields)
    end

    @testset "domain exits unblock incoming particles" begin
        check_exit_unblocks_destination(backend, FT, Val(2))
    end

    @testset "particles on cell faces settle" begin
        check_particles_on_cell_faces(particles, fields)
    end

    @testset "clean removes out-of-cell particles without compaction" begin
        check_clean_particles(particles, fields)
    end
end

include(joinpath(@__DIR__, "helpers_move_jumps.jl"))

@testset "Particle movement coloring" begin
    # cells of one color are moved concurrently, so they have to be far enough apart that their
    # destination cells cannot overlap, also across the seam of a periodic direction
    for ncells in 3:40, max_jump in 0:6, periodic in (false, true)
        axis = JustPIC.ColorAxis(ncells, max_jump, periodic)
        cells_by_color = map(1:axis.ncolors) do color
            filter(!iszero, [JustPIC.color_cell(axis, color, block) for block in 1:axis.nblocks])
        end
        scheduled = sort(reduce(vcat, cells_by_color))
        @test scheduled == (periodic ? collect(2:(ncells - 1)) : collect(1:ncells))

        separation = 2 * max_jump + 1
        ring = ncells - 2
        for cells in cells_by_color
            gaps = diff(sort(cells))
            periodic && length(cells) > 1 && push!(gaps, minimum(cells) + ring - maximum(cells))
            @test all(≥(separation), gaps)
        end
    end
end

@testset "Particle movement with converging jumps 2D" begin
    ncells = (30, 26)
    xv, yv = LinRange(FT(0), FT(1), ncells[1] + 1), LinRange(FT(0), FT(1), ncells[2] + 1)
    xc = LinRange(xv[1] + step(xv) / 2, xv[end] - step(xv) / 2, ncells[1])
    yc = LinRange(yv[1] + step(yv) / 2, yv[end] - step(yv) / 2, ncells[2])
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    for max_jump in (1, 2, 3, (3, 0), (0, 2)), periodicity in ((false, false), (true, false), (true, true))
        particles = init_particles(backend, 4, 40, 2, grid_vx, grid_vy)
        args = init_cell_arrays(particles, Val(2))
        expected = load_jumping_particles!(particles, args, max_jump, periodicity)

        move_particles!(particles, args; periodic_1 = periodicity[1], periodic_2 = periodicity[2])

        report = audit_jumping_particles(particles, args, expected)
        @test report == (; found = length(expected), duplicated = 0, misplaced = 0, corrupted = 0, lost = 0)
    end
end

# `x0 + dx * r` rounds onto the cell's upper vertex for the largest `r < 1`.
@testset "Random placement stays in its cell 2D" begin
    for T in (Float32, Float64)
        x0, dx = T(0.5), T(0.25)
        x = x0 + dx * prevfloat(one(T))
        @test x == x0 + dx
        @test x0 ≤ JustPIC.below(x, x0 + dx) < x0 + dx
    end
end

@testset "Particle movement accounting 2D" begin
    # remaining + domain exits + capacity losses = particles before the move
    ncells = (12, 10)
    xv, yv = LinRange(FT(0), FT(1), ncells[1] + 1), LinRange(FT(0), FT(1), ncells[2] + 1)
    xc = LinRange(xv[1] + step(xv) / 2, xv[end] - step(xv) / 2, ncells[1])
    yc = LinRange(yv[1] + step(yv) / 2, yv[end] - step(yv) / 2, ncells[2])
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    for max_jump in (1, 3), periodicity in ((false, false), (true, false))
        particles = init_particles(backend, 4, 8, 2, grid_vx, grid_vy)
        args = init_cell_arrays(particles, Val(2))
        expected = load_jumping_particles!(particles, args, max_jump, periodicity; occupancy = 0.9, exits = 0.1)
        limits = JustPIC.physical_domain_limits(particles)
        out = count(x -> !all(d -> limits[d][1] ≤ x[d] < limits[d][2], 1:2), values(expected))

        dropped = reported_drops() do
            move_particles!(particles, args; periodic_1 = periodicity[1], periodic_2 = periodicity[2], verbose = true)
        end

        report = audit_jumping_particles(particles, args, expected)
        @test out > 0 && dropped > 0
        @test (report.duplicated, report.misplaced, report.corrupted) == (0, 0, 0)
        @test report.found == length(expected) - out - dropped
    end
end

@testset "Refined grid advection helpers 2D" begin
    xv = TA(backend)(FT[0.0, 0.1, 0.3, 0.6, 1.0])
    yv = TA(backend)(collect(LinRange(FT(0), FT(1), 5)))
    xc = TA(backend)([(xv[i] + xv[i + 1]) / 2 for i in 1:(length(xv) - 1)])
    yc = TA(backend)([(yv[i] + yv[i + 1]) / 2 for i in 1:(length(yv) - 1)])

    grid_vx = xv, TA(backend)(expand_range(Array(yc)))
    grid_vy = TA(backend)(expand_range(Array(xc))), yv
    grid_vi = grid_vx, grid_vy
    dxi_velocity = JustPIC.compute_dx.(grid_vi)
    dxi_vertex = JustPIC.compute_dx((xv, yv))

    p = (FT(0.22), FT(0.48))
    idx = (3, 3)
    corrected_idx = (
        JustPIC.find_parent_cell_bisection(p[1], xv, idx[1]),
        JustPIC.find_parent_cell_bisection(p[2], yv, idx[2]),
    )

    Vx = TA(backend)([FT(2) * x + y for x in Array(grid_vx[1]), y in Array(grid_vx[2])])
    Vy = TA(backend)([x - FT(3) * y for x in Array(grid_vy[1]), y in Array(grid_vy[2])])

    v_linp = JustPIC.interp_velocity2particle_LinP(p, grid_vi, dxi_velocity, (Vx, Vy), idx)
    v_mqs = JustPIC.interp_velocity2particle_MQS(p, grid_vi, dxi_velocity, (Vx, Vy), idx)
    v_linp_corrected = JustPIC.interp_velocity2particle_LinP(p, grid_vi, dxi_velocity, (Vx, Vy), corrected_idx)
    v_mqs_corrected = JustPIC.interp_velocity2particle_MQS(p, grid_vi, dxi_velocity, (Vx, Vy), corrected_idx)

    @test all(v_linp .≈ v_linp_corrected)
    @test all(v_mqs .≈ v_mqs_corrected)

    F0 = TA(backend)([x + FT(2) * y for x in Array(xv), y in Array(yv)])
    F_tuple = similar(F0)
    F_linp = similar(F0)
    F_mqs = similar(F0)
    copyto!(F_tuple, F0)
    copyto!(F_linp, F0)
    copyto!(F_mqs, F0)

    Vx_const = TA(backend)(fill(FT(0.08), size(Vx)))
    Vy_const = TA(backend)(fill(FT(0.02), size(Vy)))
    dt = FT(1)

    semilagrangian_advection!((F_tuple,), (F0,), RungeKutta2(), (Vx_const, Vy_const), grid_vi, (xv, yv), dt)
    semilagrangian_advection_LinP!((F_linp,), (F0,), RungeKutta2(), (Vx_const, Vy_const), grid_vi, (xv, yv), dt)
    semilagrangian_advection_MQS!((F_mqs,), (F0,), RungeKutta2(), (Vx_const, Vy_const), grid_vi, (xv, yv), dt)

    p_backtrack = (xv[3] - FT(0.08), yv[3] - FT(0.02))
    I_backtrack = (
        JustPIC.find_parent_cell_bisection(p_backtrack[1], xv, 3),
        JustPIC.find_parent_cell_bisection(p_backtrack[2], yv, 3),
    )
    di_backtrack = (dxi_vertex[1][I_backtrack[1]], dxi_vertex[2][I_backtrack[2]])
    expected = JustPIC._grid2particle(
        p_backtrack, (xv, yv), di_backtrack, F0, I_backtrack
    )
    tol = FT === Float32 ? 1.0f-5 : 1.0e-12
    @test F_tuple[3, 3] ≈ expected atol = tol rtol = tol
    @test F_linp[3, 3] ≈ expected atol = tol rtol = tol
    @test F_mqs[3, 3] ≈ expected atol = tol rtol = tol
    @test F_tuple[3, 3] ≈ F_linp[3, 3] atol = tol rtol = tol
    @test F_linp[3, 3] ≈ F_mqs[3, 3] atol = tol rtol = tol
    @test F_linp[3, 3] != F0[3, 3]
end

@testset "Semi-Lagrangian tuple backtracking translates affine field on refined grid 2D" begin
    xv = TA(backend)(FT[-1, 0, 1, 3, 6, 10])
    yv = TA(backend)(FT[-1, 0, 1, 3, 6, 10])
    xc = TA(backend)([(xv[i] + xv[i + 1]) / 2 for i in 1:(length(xv) - 1)])
    yc = TA(backend)([(yv[i] + yv[i + 1]) / 2 for i in 1:(length(yv) - 1)])
    grid_vi = (xv, TA(backend)(expand_range(Array(yc)))), (TA(backend)(expand_range(Array(xc))), yv)

    vx, vy, dt = FT(1), FT(1 // 4), FT(1 // 2)
    Vx = TA(backend)(fill(vx, length(xv), length(yv) + 1))
    Vy = TA(backend)(fill(vy, length(xv) + 1, length(yv)))
    F0 = TA(backend)([x + 2y for x in Array(xv), y in Array(yv)])
    F = similar(F0)
    fill!(F, zero(FT))

    semilagrangian_advection!((F,), (F0,), RungeKutta2(), (Vx, Vy), grid_vi, (xv, yv), dt)

    inner = 2:(length(xv) - 1)
    expected = [(x - vx * dt) + 2 * (y - vy * dt) for x in Array(xv)[inner], y in Array(yv)[inner]]
    tol = FT === Float32 ? 1.0f-5 : 1.0e-12
    @test Array(F)[inner, inner] ≈ expected atol = tol rtol = tol
end

@testset "Refined grid particle initialization 2D" begin
    xv = FT[0.0, 0.1, 0.3, 0.6, 1.0]
    yv = FT[0.0, 0.2, 0.5, 0.7, 1.0]
    xvi = (xv, yv)
    xci = (
        [(xv[i] + xv[i + 1]) / 2 for i in 1:(length(xv) - 1)],
        [(yv[i] + yv[i + 1]) / 2 for i in 1:(length(yv) - 1)],
    )
    grid_vi = (
        (xv, expand_range(xci[2])),
        (expand_range(xci[1]), yv),
    )

    nxcell, max_xcell, min_xcell = 8, 12, 4
    particles = JustPIC.init_particles(
        backend, nxcell, max_xcell, min_xcell, grid_vi...,
    )

    @test Array.(particles.xvi) == JustPIC.add_nonperiodic_ghost_nodes.(xvi, first.(xvi), last.(xvi))
    @test Array.(particles.xci) == JustPIC.add_nonperiodic_ghost_nodes.(xci, first.(xvi), last.(xvi))
    @test Array.(particles.xi_vel[1]) == grid_vi[1]
    @test Array.(particles.xi_vel[2]) == grid_vi[2]
end

@testset "Passive markers 2D" begin
    # Initialize particles -------------------------------
    n = 51
    Lx = Ly = FT(1)
    # nodal vertices
    xvi = xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dxi = dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    # nodal centers
    xc, yc = LinRange(0 + dx / 2, Lx - dx / 2, n - 1), LinRange(0 + dy / 2, Ly - dy / 2, n - 1)
    # staggered grid velocity nodal locations
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    # Cell fields -------------------------------
    Vx = TA(backend)([-vi_stream(y) for x in grid_vx[1], y in grid_vx[2]])
    Vy = TA(backend)([ vi_stream(x) for x in grid_vy[1], y in grid_vy[2]])

    T = TA(backend)([y for x in xv, y in yv])
    P = TA(backend)([x for x in xv, y in yv])
    V = Vx, Vy

    w = π * 1.0e-5  # angular velocity
    period = 1  # revolution number
    tmax = period / (w / (2 * π))
    dt = FT(200)

    np = 256 # number of passive markers
    passive_coords = ntuple(Val(2)) do i
        TA(backend)((rand(FT, np) .+ 1) .* Lx / 4)
    end

    passive_markers = init_passive_markers(backend, passive_coords)
    T_marker = TA(backend)(zeros(FT, np))
    P_marker = TA(backend)(zeros(FT, np))

    for _ in 1:50
        JustPIC.advection!(passive_markers, RungeKutta2(2 / 3), V, (grid_vx, grid_vy), dt)
    end

    # interpolate grid fields T and P onto the marker locations
    JustPIC.grid2particle!((T_marker, P_marker), xvi, (T, P), passive_markers)
    x_marker = passive_markers.coords[1]
    y_marker = passive_markers.coords[2]

    @test y_marker ≈ T_marker
    @test x_marker ≈ P_marker
end


@testset "Forced injection 2D" begin
    nxcell, max_xcell, min_xcell = 0, 40, 5

    n = 3 # number of vertices
    Lx = Ly = FT(1) # domain size

    # nodal vertices
    xvi = xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dxi = dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    # nodal centers
    xci = xc, yc = LinRange(0 + dx / 2, Lx - dx / 2, n - 1), LinRange(0 + dy / 2, Ly - dy / 2, n - 1)
    # staggered grid velocity nodal locations
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv
    grid_vel = grid_vx, grid_vy

    # Initialize particles & particle fields
    particles = JustPIC.init_particles(backend, nxcell, max_xcell, min_xcell, grid_vel...)
    pPhases, = JustPIC.init_cell_arrays(particles, Val(1))

    n_circle = 16 # number of particles in the circular cluster
    θ = LinRange(FT(0), FT(2π * (1 - 1 / n_circle)), n_circle)
    x_circle = FT(0.25) .+ FT(0.12) .* cos.(θ)
    y_circle = FT(0.5) .+ FT(0.12) .* sin.(θ)
    x_shift = FT(0.3)


    particles, pPhases = setup_circle_particles(particles, pPhases, n_circle, x_circle, y_circle, x_shift)
    ni = size(particles.index)
    nslots = cellnum(particles.index)
    p_invalid = ForceInjectionPoint2D((FT(0), FT(0)), false)
    p_new = TA(backend)(fill(p_invalid, ni..., nslots))
    nx_plot = 8
    ny_plot = ceil(Int, nslots / nx_plot)
    for c in 1:nslots
        ix = (c - 1) % nx_plot + 1
        j = (c - 1) ÷ nx_plot + 1
        x = FT(0.05) + FT(0.4) * ix / (nx_plot + 1)
        y = FT(j / (ny_plot + 1))
        p_new[1, 1, c] = ForceInjectionPoint2D((x, y), true)
    end

    index_before = vec(Array(particles.index.data))
    JustPIC.force_injection!(particles, p_new, (pPhases,), (FT(3),))

    index_after = vec(Array(particles.index.data))
    x_data = vec(Array(particles.coords[1].data))
    y_data = vec(Array(particles.coords[2].data))
    phase_data = vec(Array(pPhases.data))

    active_mask = index_after .== true
    injected_mask = (.!index_before) .& active_mask
    existing_mask = index_before .& active_mask

    @test count(index_before) == n_circle
    @test count(active_mask) == nslots
    @test count(injected_mask) == nslots - n_circle
    @test count(existing_mask) == n_circle

    x_existing = x_data[existing_mask]
    y_existing = y_data[existing_mask]
    expected_x = x_circle .+ x_shift
    expected_y = y_circle
    p_existing = sortperm(eachindex(x_existing); by = i -> (x_existing[i], y_existing[i]))
    p_expected = sortperm(eachindex(expected_x); by = i -> (expected_x[i], expected_y[i]))

    @test x_existing[p_existing] ≈ expected_x[p_expected]
    @test y_existing[p_existing] ≈ expected_y[p_expected]
    @test all(phase_data[injected_mask] .== 3.0)
    @test all(phase_data[existing_mask] .== 1.0)

    particles_no_fields = JustPIC.init_particles(backend, nxcell, max_xcell, min_xcell, grid_vel...)
    JustPIC.force_injection!(particles_no_fields, p_new)
    @test count(vec(Array(particles_no_fields.index.data))) == nslots

    particles_skip = JustPIC.init_particles(backend, nxcell, max_xcell, min_xcell, grid_vel...)
    pPhases_skip, = JustPIC.init_cell_arrays(particles_skip, Val(1))
    particles_skip, pPhases_skip = setup_circle_particles(
        particles_skip, pPhases_skip, n_circle, x_circle, y_circle, x_shift,
    )
    p_empty = TA(backend)(fill(p_invalid, ni..., nslots))
    JustPIC.force_injection!(particles_skip, p_empty)
    @test count(vec(Array(particles_skip.index.data))) == n_circle

    particles_partial = JustPIC.init_particles(backend, nxcell, max_xcell, min_xcell, grid_vel...)
    p_partial = TA(backend)(fill(p_invalid, ni..., nslots))
    p_partial[1, 1, 1] = ForceInjectionPoint2D((FT(0.2), FT(0.3)), true)
    JustPIC.force_injection!(particles_partial, p_partial)
    @test count(vec(Array(particles_partial.index.data))) == 1
    @test all(isfinite, Array(particles_partial.coords[1].data)[Array(particles_partial.index.data)])
    @test all(isfinite, Array(particles_partial.coords[2].data)[Array(particles_partial.index.data)])
end

@testset "Pure shear 2D" begin

    @kernel function InitialFieldsParticles!(phases, px, py, index)
        I = @index(Global, NTuple)
        for ip in cellaxes(phases)
            # quick escape
            CAI.@index(index[ip, I...]) == 0 && continue
            x = CAI.@index px[ip, I...]
            y = CAI.@index py[ip, I...]
            # setcellindex! requires the exact eltype; Float64 literals break Metal
            if x < y
                CAI.@index phases[ip, I...] = one(x)
            else
                CAI.@index phases[ip, I...] = 2 * one(x)
            end
        end
    end

    year = 365 * 3600 * 24
    L = (x = FT(1), y = FT(1))
    Nc = (x = 128, y = 128)
    Nv = (x = Nc.x + 1, y = Nc.y + 1)
    Δ = (x = L.x / Nc.x, y = L.y / Nc.y)
    Nt = 20
    Nout = 1
    C = FT(0.25)

    verts = (x = LinRange(-L.x / 2, L.x / 2, Nv.x), y = LinRange(-L.y / 2, L.y / 2, Nv.y))
    cents = (x = LinRange(-L.x / 2 + Δ.x / 2, L.x / 2 - Δ.x / 2, Nc.x), y = LinRange(-L.y / 2 + Δ.y / 2, L.y / 2 - Δ.y / 2, Nc.y))
    cents_ext = (x = LinRange(-L.x / 2 - Δ.x / 2, L.x / 2 + Δ.x / 2, Nc.x + 2), y = LinRange(-L.y / 2 - Δ.y / 2, L.y / 2 + Δ.y / 2, Nc.y + 2))
    size_x = (Nc.x + 1, Nc.y + 2)
    size_y = (Nc.x + 2, Nc.y + 1)
    V = (
        x = TA(backend)(zeros(FT, size_x)),
        y = TA(backend)(zeros(FT, size_y)),
    )

    # Set velocity field
    ε̇bg = FT(-1)
    for i in 1:size(V.x, 1),  j in 1:size(V.x, 2)
        V.x[i, j] = verts.x[i] * ε̇bg
    end

    for i in 1:size(V.y, 1),  j in 1:size(V.y, 2)
        V.y[i, j] = -verts.y[j] * ε̇bg
    end

    grid_vx = (verts.x, cents_ext.y)
    grid_vy = (cents_ext.x, verts.y)

    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 60, 80, 50
    particles = init_particles(
        backend,
        nxcell,
        max_xcell,
        min_xcell,
        (grid_vx, grid_vy)...,
    ) # random position by default

    # Initialise phase field
    particle_args = phases, = init_cell_arrays(particles, Val(1))  # cool

    launch!(ka_backend(particles), InitialFieldsParticles!, size(phases), phases, particles.coords..., particles.index)

    phase_ratios = JustPIC.PhaseRatios(FT, backend, 2, inner_size(particles.index))
    update_phase_ratios!(phase_ratios, particles, phases)

    @test phase_ratio_sums_ok(phase_ratios.vertex)
    @test phase_ratio_sums_ok(phase_ratios.center)
    @test phase_ratio_sums_ok(phase_ratios.Vx)
    @test phase_ratio_sums_ok(phase_ratios.Vy)

    # Time step
    t = 0.0e0
    Δt = C * min(Δ...) / max(maximum(abs.(V.x)), maximum(abs.(V.y)))

    # Create necessary tuples

    Vxc = FT(0.5) * (V.x[1:(end - 1), 2:(end - 1)] .+ V.x[2:(end - 0), 2:(end - 1)])
    Vyc = FT(0.5) * (V.y[2:(end - 1), 1:(end - 1)] .+ V.y[2:(end - 1), 2:(end - 0)])

    for it in 1:Nt
        advection!(particles, RungeKutta2(), values(V), Δt)
        move_particles!(particles, particle_args)
        inject_particles_phase!(particles, phases, (), ())
        update_phase_ratios!(phase_ratios, particles, phases)
    end

    @test phase_ratio_sums_ok(phase_ratios.vertex)
    @test phase_ratio_sums_ok(phase_ratios.center)
    @test phase_ratio_sums_ok(phase_ratios.Vx)
    @test phase_ratio_sums_ok(phase_ratios.Vy)
end

function advection_test_2D()
    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 25, 50, 10
    n = 65
    nx = ny = n - 1
    Lx = Ly = FT(1)
    # nodal vertices
    xvi = xv, yv = LinRange(0, Lx, n), LinRange(0, Ly, n)
    dxi = dx, dy = xv[2] - xv[1], yv[2] - yv[1]
    # nodal centers
    xci = xc, yc = LinRange(0 + dx / 2, Lx - dx / 2, n - 1), LinRange(0 + dy / 2, Ly - dy / 2, n - 1)
    # staggered grid velocity nodal locations
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    particles = JustPIC.init_particles(
        backend, nxcell, max_xcell, min_xcell, (grid_vx, grid_vy)...,
    )

    # Cell fields -------------------------------
    Vx = TA(backend)([vx_stream(x, y) for x in grid_vx[1], y in grid_vx[2]])
    Vy = TA(backend)([vy_stream(x, y) for x in grid_vy[1], y in grid_vy[2]])
    xvi_p = JustPIC.add_periodic_ghost_nodes.(xvi)
    T = TA(backend)([y for x in xvi_p[1], y in xvi_p[2]])
    T0 = deepcopy(T)
    V = Vx, Vy

    dt = min(dx / maximum(abs.(Array(Vx))), dy / maximum(abs.(Array(Vy)))) / 2

    # Advection test
    particle_args = pT, = init_cell_arrays(particles, Val(1))
    JustPIC.grid2particle!(pT, xvi_p, T, particles, diff.(xvi_p))

    # Particle-to-grid interpolation is nonconservative; weighted integral checks bounded drift.
    sumT = _weighted_integral_2D(T, xvi)

    niter = 25
    for it in 1:niter
        JustPIC.particle2grid!(T, pT, particles)
        copyto!(T0, T)
        JustPIC.advection!(particles, RungeKutta2(2 / 3), V, dt)
        JustPIC.move_particles!(particles, particle_args)
        JustPIC.inject_particles!(particles, (pT,))
        JustPIC.grid2particle!(pT, xvi_p, T, particles, diff.(xvi_p))
    end

    sumT_final = _weighted_integral_2D(T, xvi)

    return abs(sumT - sumT_final) / sumT

end

function test_advection_2D()
    err = advection_test_2D()
    tol = 1.0e-2
    passed = err < tol

    return passed
end

function advection_test_2D_refined()
    nxcell, max_xcell, min_xcell = 25, 50, 10
    xv = FT[0.0, 0.05, 0.12, 0.21, 0.32, 0.45, 0.6, 0.77, 0.91, 1.0]
    yv = FT[0.0, 0.04, 0.1, 0.18, 0.29, 0.43, 0.58, 0.74, 0.89, 1.0]
    xvi = (xv, yv)
    xc = [(xv[i] + xv[i + 1]) / 2 for i in 1:(length(xv) - 1)]
    yc = [(yv[i] + yv[i + 1]) / 2 for i in 1:(length(yv) - 1)]
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    particles = JustPIC.init_particles(
        backend, nxcell, max_xcell, min_xcell, grid_vx, grid_vy,
    )

    Vx = TA(backend)([vx_stream(x, y) for x in grid_vx[1], y in grid_vx[2]])
    Vy = TA(backend)([vy_stream(x, y) for x in grid_vy[1], y in grid_vy[2]])
    xvi_p = Array.(particles.xvi)
    T = TA(backend)([y for x in xvi_p[1], y in xvi_p[2]])
    T0 = deepcopy(T)
    V = Vx, Vy

    dx_min = minimum(diff(xv))
    dy_min = minimum(diff(yv))
    dt = min(dx_min / maximum(abs.(Array(Vx))), dy_min / maximum(abs.(Array(Vy)))) / 2

    particle_args = pT, = init_cell_arrays(particles, Val(1))
    JustPIC.grid2particle!(pT, T, particles)

    # Refined-grid check remains a bounded-drift check for nonconservative interpolation.
    sumT = _weighted_integral_2D(T, xvi)

    niter = 25
    for _ in 1:niter
        JustPIC.particle2grid!(T, pT, particles)
        copyto!(T0, T)
        JustPIC.advection!(particles, RungeKutta2(2 / 3), V, dt)
        JustPIC.move_particles!(particles, particle_args)
        JustPIC.inject_particles!(particles, (pT,))
        JustPIC.grid2particle!(pT, T, particles)
    end

    sumT_final = _weighted_integral_2D(T, xvi)

    return abs(sumT - sumT_final) / sumT
end

function test_advection_2D_refined()
    err = advection_test_2D_refined()
    tol = 1.0e-1
    passed = err < tol

    return passed
end

function test_rotating_circle(; dt = FT(200), period_fraction = 1)
    n = 64
    xv = yv = LinRange(FT(0), FT(1), n)
    xc = yc = LinRange(FT(0.5) / (n - 1), FT(1) - FT(0.5) / (n - 1), n - 1)
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv
    Vx = TA(backend)([-vi_stream(y) for x in grid_vx[1], y in grid_vx[2]])
    Vy = TA(backend)([vi_stream(x) for x in grid_vy[1], y in grid_vy[2]])
    V = Vx, Vy

    center = FT(0.25), FT(0.5)
    radius = FT(0.12)
    nmarker = 64
    θ = LinRange(FT(0), FT(2π) * (FT(1) - FT(1) / FT(nmarker)), nmarker)
    initial = (center[1] .+ radius .* cos.(θ), center[2] .+ radius .* sin.(θ))
    markers = init_passive_markers(backend, TA(backend).(initial))

    w = FT(π) * FT(1.0e-5)
    tmax = FT(period_fraction) * 2 * FT(π) / w
    t = zero(FT)
    it = 0
    while t < tmax
        step_dt = min(dt, tmax - t)
        JustPIC.advection!(markers, JustPIC.RungeKutta2(), V, (grid_vx, grid_vy), step_dt)
        t += step_dt
        it += 1
    end

    final = Array.(markers.coords)
    angle = w * tmax
    target = ntuple(Val(2)) do dim
        if dim == 1
            FT(0.5) .+ (initial[1] .- FT(0.5)) .* cos(angle) .-
                (initial[2] .- FT(0.5)) .* sin(angle)
        else
            FT(0.5) .+ (initial[1] .- FT(0.5)) .* sin(angle) .+
                (initial[2] .- FT(0.5)) .* cos(angle)
        end
    end
    trajectory_error = maximum(hypot.(final[1] .- target[1], final[2] .- target[2]))
    target_radius = hypot.(target[1] .- FT(0.5), target[2] .- FT(0.5))
    final_radius = hypot.(final[1] .- FT(0.5), final[2] .- FT(0.5))
    shape_error = maximum(abs.(final_radius .- target_radius))
    centroid_error = hypot(mean(final[1]) - mean(target[1]), mean(final[2]) - mean(target[2]))
    radius_error = maximum(abs.(final_radius .- target_radius)) / radius
    return (; trajectory_error, shape_error, centroid_error, radius_error, grid_spacing = xv[2] - xv[1], it)
end

function test_rotation_2D()
    result = test_rotating_circle()
    tol = FT(4) * result.grid_spacing
    @test result.trajectory_error < tol
    @test result.shape_error < tol
    @test result.centroid_error < tol
    @test result.radius_error < tol / FT(0.12)
    return true
end

function test_rotation_timestep_refinement_2D()
    coarse = test_rotating_circle(; dt = FT(400), period_fraction = FT(0.1))
    fine = test_rotating_circle(; dt = FT(200), period_fraction = FT(0.1))
    observed_order = log2(coarse.centroid_error / fine.centroid_error)
    @test fine.centroid_error < coarse.centroid_error
    @test observed_order > FT(0.5)
    return true
end

@testset "Miniapps" begin
    @testset "1. Advection 2D" begin
        @test test_advection_2D()
    end

    @testset "1b. Advection 2D refined grid" begin
        @test test_advection_2D_refined()
    end

    @testset "2. Rotating circle 2D" begin
        @test test_rotation_2D()
    end

    @testset "2b. Rotating circle timestep refinement" begin
        @test test_rotation_timestep_refinement_2D()
    end
end
