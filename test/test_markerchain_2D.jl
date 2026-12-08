const BACKEND_NAME = get(ENV, "JULIA_JUSTPIC_BACKEND", "CPU")

@static if BACKEND_NAME == "AMDGPU"
    using AMDGPU
elseif BACKEND_NAME == "CUDA"
    using CUDA
elseif BACKEND_NAME == "Metal"
    using Metal
end

using JustPIC, Test, Statistics
using CellArrays: field
using GridGeometryUtils: Point, Segment
import KernelAbstractions: CPU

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
const TEST_PRECISIONS = FT === Float32 ? (Float32,) : (Float64, Float32)

include(joinpath(@__DIR__, "helpers_backend.jl"))
check_backend(BACKEND_NAME, backend, FT)

host_data(A) = dropdims(to_cpu(A).data; dims = 1)
host_grid(x) = to_cpu(x)

function host_chain(chain)
    px = host_data(chain.coords[1])
    py = host_data(chain.coords[2])
    index = host_data(chain.index)
    cell_vertices = host_grid(chain.cell_vertices)
    return px, py, index, cell_vertices
end

chain_tol(chain) = eltype(to_cpu(chain.h_vertices)) <: Float32 ? 1.0f-5 : 1.0e-10
chain_mean(h) = (sum(h) - (first(h) + last(h)) / 2) / (length(h) - 1)
chain_mean(h, x) = sum(diff(x) .* (h[1:(end - 1)] .+ h[2:end])) / (2 * (last(x) - first(x)))

# set slot `ip` of cell `cell` without assuming the backend's CellArray data layout
function set_cell_slot!(A, ip, cell, val)
    f = field(A, ip)
    h = to_cpu(f)
    h[cell] = val
    copyto!(f, h)
    return nothing
end
active_counts(index) = [count(@view index[:, i]) for i in axes(index, 2)]

function markerchain_expand_range(x)
    dx = x[2] - x[1]
    return range(first(x) - dx, last(x) + dx; length = length(x) + 2)
end

function markerchain_velocity_grid(n = 17)
    xv = range(FT(0), FT(1); length = n)
    yv = range(FT(0), FT(1); length = n)
    dx = xv[2] - xv[1]
    dy = yv[2] - yv[1]
    xc = range(dx / 2, FT(1) - dx / 2; length = n - 1)
    yc = range(dy / 2, FT(1) - dy / 2; length = n - 1)
    grid_vx = xv, markerchain_expand_range(yc)
    grid_vy = markerchain_expand_range(xc), yv
    return xv, yv, grid_vx, grid_vy
end

# strictly increasing, with cell widths growing left to right by a factor of `ratio`
function markerchain_graded_grid(n, ratio = FT(4))
    widths = FT[1 + (ratio - 1) * (i - 1) / (n - 2) for i in 1:(n - 1)]
    xv = cumsum(vcat(zero(FT), widths))
    return xv ./ last(xv)
end

function markerchain_expand_vector(x)
    return vcat(x[1] - (x[2] - x[1]), x, x[end] + (x[end] - x[end - 1]))
end

# Staggered velocity grids on graded meshes refined in opposite directions, so a kernel
# that reuses the x-component spacing for the y component gives a wrong answer.
function markerchain_refined_velocity_grid(n = 17)
    xv = markerchain_graded_grid(n)
    yv = reverse(one(FT) .- markerchain_graded_grid(n))
    xc = (xv[1:(end - 1)] .+ xv[2:end]) ./ 2
    yc = (yv[1:(end - 1)] .+ yv[2:end]) ./ 2
    grid_vx = TA(backend)(xv), TA(backend)(markerchain_expand_vector(yc))
    grid_vy = TA(backend)(markerchain_expand_vector(xc)), TA(backend)(yv)
    return xv, yv, grid_vx, grid_vy
end

function constant_markerchain_velocity(grid_vx, grid_vy, vx, vy)
    Vx = TA(backend)(fill(vx, length(grid_vx[1]), length(grid_vx[2])))
    Vy = TA(backend)(fill(vy, length(grid_vy[1]), length(grid_vy[2])))
    return Vx, Vy
end

function assert_chain_invariants(chain)
    px, py, index, cell_vertices = host_chain(chain)
    @test size(px) == size(py) == size(index)
    for i in axes(index, 2), ip in axes(index, 1)
        if index[ip, i]
            @test !isnan(px[ip, i])
            @test !isnan(py[ip, i])
            @test cell_vertices[i] < px[ip, i] < cell_vertices[i + 1]
        else
            @test isnan(px[ip, i])
            @test isnan(py[ip, i])
        end
    end
    return nothing
end

function assert_markers_on_line(chain, a, b)
    px, py, index, _ = host_chain(chain)
    atol = chain_tol(chain)
    for i in axes(index, 2), ip in axes(index, 1)
        if index[ip, i]
            @test isapprox(py[ip, i], a * px[ip, i] + b; atol, rtol = atol)
        end
    end
    return nothing
end

@testset "MarkerChain initialization 2D" begin
    nxcell, min_xcell, max_xcell = 3, 2, 5

    for T in TEST_PRECISIONS
        xv_cpu = collect(range(T(0), T(1); length = 9))
        xv = TA(backend)(xv_cpu)
        elevation = T(0.25)
        chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
        px, py, index, cell_vertices = host_chain(chain)

        @test size(px) == (max_xcell, length(xv_cpu) - 1)
        # marker storage must inherit the grid/elevation precision, not be forced to
        # Float64 by a bare NaN literal (regression guard for the allocation bug)
        @test eltype(eltype(chain.coords[1])) === T
        @test eltype(eltype(chain.coords[2])) === T
        @test eltype(chain.h_vertices) === T
        @test active_counts(index) == fill(nxcell, length(xv_cpu) - 1)
        @test count(index) == nxcell * (length(xv_cpu) - 1)
        @test all(to_cpu(chain.h_vertices) .≈ elevation)
        @test to_cpu(chain.h_vertices0) == to_cpu(chain.h_vertices)
        @test chain.coords0[1].data !== chain.coords[1].data
        @test chain.coords0[2].data !== chain.coords[2].data
        previous_x = host_data(chain.coords0[1])
        set_cell_slot!(chain.coords[1], 1, 1, px[1, 1] + eps(T))
        @test isequal(host_data(chain.coords0[1]), previous_x)
        set_cell_slot!(chain.coords[1], 1, 1, px[1, 1])
        assert_chain_invariants(chain)

        for i in axes(index, 2)
            @test all(diff(px[1:nxcell, i]) .> 0)
            @test all(py[1:nxcell, i] .≈ elevation)
            @test all((cell_vertices[i] .< px[1:nxcell, i]) .& (px[1:nxcell, i] .< cell_vertices[i + 1]))
            @test !any(index[(nxcell + 1):end, i])
        end

        topo_y = collect(range(T(0.1), T(0.3); length = length(xv_cpu)))
        chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, TA(backend)(topo_y))
        _, py, index, _ = host_chain(chain)
        @test isapprox(to_cpu(chain.h_vertices), topo_y; atol = chain_tol(chain), rtol = chain_tol(chain))
        for i in axes(index, 2)
            expected_y = range(topo_y[i], topo_y[i + 1]; length = nxcell + 2)[2:(end - 1)]
            @test py[1:nxcell, i] ≈ expected_y
        end
        compute_topography_vertex!(chain)
        @test isapprox(to_cpu(chain.h_vertices), topo_y; atol = chain_tol(chain), rtol = chain_tol(chain))
        assert_chain_invariants(chain)
    end

    # the initialization kernel indexes both the grid and a vertex-wise elevation, so host
    # inputs have to reach the device
    host_xv = collect(range(FT(0), FT(1); length = 7))
    host_elevation = collect(range(FT(0.1), FT(0.3); length = 7))
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, host_xv, host_elevation)
    @test chain.cell_vertices isa TA(backend)
    @test chain.h_vertices isa TA(backend)
    @test chain.h_vertices !== chain.h_vertices0
    @test isapprox(
        to_cpu(chain.h_vertices), host_elevation; atol = chain_tol(chain), rtol = chain_tol(chain)
    )
    assert_chain_invariants(chain)

    @static if BACKEND_NAME == "CPU"
        xv = collect(range(0.0, 1.0; length = 6))
        original = init_markerchain(CPU, 3, 2, 5, xv, 0.4)
        reconstructed = MarkerChain(original.coords, original.index, xv, 2, 5)
        @test to_cpu(reconstructed.h_vertices) ≈ fill(0.4, length(xv))
        @test reconstructed.coords0[1].data !== reconstructed.coords[1].data
        @test reconstructed.min_xcell == 2
        @test reconstructed.max_xcell == 5
    end

    # refined grids are supported; the grid only has to be strictly increasing
    nonuniform_xv = TA(backend)(FT[0, 0.2, 0.5, 1])
    refined = init_markerchain(backend, 2, 1, 4, nonuniform_xv, FT(0.4))
    assert_chain_invariants(refined)
    @test_throws ArgumentError init_markerchain(
        backend, 2, 1, 4, TA(backend)(FT[0, 0.5, 0.2, 1]), FT(0.4)
    )
    @test_throws ArgumentError init_markerchain(
        backend, 2, 1, 4, TA(backend)(FT[0, 0.5, 0.5, 1]), FT(0.4)
    )
    @test_throws ArgumentError init_markerchain(
        backend, 2, 1, 4, TA(backend)(FT[0.0]), FT(0.4)
    )
end

@testset "MarkerChain topography reconstruction 2D" begin
    nxcell, min_xcell, max_xcell = 4, 2, 6
    xv_cpu = collect(range(FT(0), FT(1); length = 18))
    xv = TA(backend)(xv_cpu)
    flat_y = FT(0.35)
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, flat_y)

    compute_topography_vertex!(chain)
    @test all(to_cpu(chain.h_vertices) .≈ flat_y)
    assert_chain_invariants(chain)

    a, b = FT(0.2), FT(0.15)
    topo_y = a .* xv_cpu .+ b
    fill_chain_from_vertices!(chain, TA(backend)(topo_y))
    @test isapprox(to_cpu(chain.h_vertices), topo_y; atol = chain_tol(chain), rtol = chain_tol(chain))
    @test to_cpu(chain.h_vertices0) == to_cpu(chain.h_vertices)
    @test isequal(host_data(chain.coords0[1]), host_data(chain.coords[1]))
    @test isequal(host_data(chain.coords0[2]), host_data(chain.coords[2]))
    assert_chain_invariants(chain)
    assert_markers_on_line(chain, a, b)

    compute_topography_vertex!(chain)
    h_vertices = to_cpu(chain.h_vertices)
    @test isapprox(h_vertices, topo_y; atol = chain_tol(chain), rtol = chain_tol(chain))
end

@testset "MarkerChain reconstruct non-contiguous index 2D" begin
    # move_particles! can leave interior holes in a cell's occupancy mask;
    # reconstruct_chain_from_vertices! must refill every active slot, not stop at the
    # first inactive one (regression guard for the contiguity assumption)
    xv_cpu = collect(range(FT(0), FT(1); length = 6))
    xv = TA(backend)(xv_cpu)
    chain = init_markerchain(backend, 4, 2, 8, xv, FT(0.3))

    # punch a hole at slot 2 of cell 2 -> [T, F, T, T, ...]
    set_cell_slot!(chain.index, 2, 2, false)
    set_cell_slot!(chain.coords[1], 2, 2, NaN)
    set_cell_slot!(chain.coords[2], 2, 2, NaN)

    JustPIC.reconstruct_chain_from_vertices!(chain)

    px2, py2, index2, cell_vertices = host_chain(chain)
    active2 = index2[:, 2]
    @test count(active2) == 3
    @test all(.!isnan.(px2[active2, 2]))
    @test all(.!isnan.(py2[active2, 2]))
    @test all(cell_vertices[2] .< px2[active2, 2] .< cell_vertices[3])
    @test all(diff(px2[active2, 2]) .> 0)
    assert_chain_invariants(chain)
end

@testset "MarkerChain multi-cell movement 2D" begin
    xv_cpu = collect(range(FT(0), FT(1); length = 9))
    chain = init_markerchain(backend, 1, 1, 4, TA(backend)(xv_cpu), FT(0.4))

    # Two distant sources converge on cell 4. This exercises both arbitrary-distance
    # jumps and collision-free destination writes on threaded/GPU backends.
    set_cell_slot!(chain.coords[1], 1, 1, FT(0.4))
    set_cell_slot!(chain.coords[1], 1, 7, FT(0.46))
    move_particles!(chain)

    _, _, index, _ = host_chain(chain)
    @test count(index) == length(xv_cpu) - 1
    @test active_counts(index) == [0, 1, 1, 3, 1, 1, 0, 1]
    assert_chain_invariants(chain)
end

@testset "MarkerChain full destination reports overflow" begin
    xv_cpu = collect(range(FT(0), FT(1); length = 5))
    chain = init_markerchain(backend, 1, 1, 2, TA(backend)(xv_cpu), FT(0.3))
    fill!(chain.index.data, false)
    foreach(coords -> fill!(coords.data, FT(NaN)), chain.coords)

    for slot in 1:2
        set_cell_slot!(chain.index, slot, 3, true)
        set_cell_slot!(chain.coords[1], slot, 3, FT(0.56 + 0.02 * slot))
        set_cell_slot!(chain.coords[2], slot, 3, FT(0.3))
    end
    set_cell_slot!(chain.index, 1, 2, true)
    set_cell_slot!(chain.coords[1], 1, 2, FT(0.56))
    set_cell_slot!(chain.coords[2], 1, 2, FT(0.3))

    @test isnothing(move_particles!(chain; verbose = true))
    _, _, index, _ = host_chain(chain)
    @test count(index) == 2
    @test all(index[:, 3])
    @test !any(index[:, 2])
    assert_chain_invariants(chain)
end

@testset "MarkerChain fill from chain 2D" begin
    nxcell, min_xcell, max_xcell = 3, 1, 4
    xv_cpu = collect(range(FT(0), FT(1); length = 8))
    xv = TA(backend)(xv_cpu)
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, FT(0))

    topo_x = FT[]
    topo_y = FT[]
    flat_y = FT(0.42)
    for i in 1:(length(xv_cpu) - 1)
        dx = xv_cpu[i + 1] - xv_cpu[i]
        push!(topo_x, xv_cpu[i] + dx / 3)
        push!(topo_x, xv_cpu[i] + 2 * dx / 3)
        push!(topo_y, flat_y)
        push!(topo_y, flat_y)
    end

    fill_chain_from_chain!(chain, TA(backend)(topo_x), TA(backend)(topo_y))
    px, py, index, _ = host_chain(chain)
    @test active_counts(index) == fill(2, length(xv_cpu) - 1)
    @test all(to_cpu(chain.h_vertices) .≈ flat_y)
    assert_chain_invariants(chain)

    for i in axes(index, 2)
        j = 2 * i - 1
        @test px[1:2, i] ≈ topo_x[j:(j + 1)]
        @test py[1:2, i] ≈ topo_y[j:(j + 1)]
    end
end

@testset "MarkerChain resample 2D" begin
    xv_cpu = collect(range(FT(0), FT(1); length = 17))
    xv = TA(backend)(xv_cpu)

    chain = init_markerchain(backend, 2, 4, 6, xv, FT(0.2))
    resample!(chain)
    _, py, index, _ = host_chain(chain)
    @test active_counts(index) == fill(4, length(xv_cpu) - 1)
    @test all(py[index] .≈ FT(0.2))
    assert_chain_invariants(chain)

    chain = init_markerchain(backend, 4, 2, 6, xv, FT(0.2))
    px0, py0, index0, _ = host_chain(chain)
    px0, py0, index0 = copy(px0), copy(py0), copy(index0)
    resample!(chain)
    px, py, index, _ = host_chain(chain)
    @test isequal(px, px0)
    @test isequal(py, py0)
    @test index == index0
    assert_chain_invariants(chain)

    chain = init_markerchain(backend, 2, 4, 6, xv, FT(0))
    a, b = FT(0.15), FT(0.1)
    fill_chain_from_vertices!(chain, TA(backend)(a .* xv_cpu .+ b))
    resample!(chain)
    _, _, index, _ = host_chain(chain)
    @test active_counts(index) == fill(4, length(xv_cpu) - 1)
    assert_chain_invariants(chain)
    assert_markers_on_line(chain, a, b)

    chain = init_markerchain(backend, 4, 2, 6, xv, FT(0.2))
    for ip in 1:4
        set_cell_slot!(chain.index, ip, 1, false)
        set_cell_slot!(chain.coords[1], ip, 1, NaN)
        set_cell_slot!(chain.coords[2], ip, 1, NaN)
    end
    resample!(chain)
    px, py, index, _ = host_chain(chain)
    @test count(index[:, 1]) == 2
    @test all(isfinite, px[index])
    @test all(isfinite, py[index])
    assert_chain_invariants(chain)
end

@testset "MarkerChain advection 2D" begin
    xv, _, grid_vx, grid_vy = markerchain_velocity_grid()
    grid_vi = grid_vx, grid_vy
    nxcell, min_xcell, max_xcell = 3, 2, 6
    elevation = FT(0.45)
    dt = FT(0.1)

    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
    px0, py0, index0, _ = host_chain(chain)
    px0, py0, index0 = copy(px0), copy(py0), copy(index0)
    V = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), FT(0))
    advection!(chain, Euler(), V, grid_vi, dt)
    px, py, index, _ = host_chain(chain)
    @test isequal(px, px0)
    @test isequal(py, py0)
    @test index == index0
    assert_chain_invariants(chain)

    vx = FT(0.05)
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
    px0, py0, index0, _ = host_chain(chain)
    px0, py0, index0 = copy(px0), copy(py0), copy(index0)
    V = constant_markerchain_velocity(grid_vx, grid_vy, vx, FT(0))
    advection!(chain, Euler(), V, grid_vi, dt)
    px, py, index, _ = host_chain(chain)
    @test isapprox(px[index], px0[index0] .+ vx * dt; atol = chain_tol(chain), rtol = chain_tol(chain))
    @test py[index] ≈ py0[index0]
    @test index == index0
    assert_chain_invariants(chain)

    vy = FT(0.04)
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
    px0, py0, index0, _ = host_chain(chain)
    px0, py0, index0 = copy(px0), copy(py0), copy(index0)
    V = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), vy)
    advection!(chain, Euler(), V, grid_vi, dt)
    px, py, index, _ = host_chain(chain)
    @test px[index] ≈ px0[index0]
    @test isapprox(py[index], py0[index0] .+ vy * dt; atol = chain_tol(chain), rtol = chain_tol(chain))
    @test index == index0
    assert_chain_invariants(chain)

    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
    h0 = copy(to_cpu(chain.h_vertices))
    V = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), vy)
    advect_markerchain!(chain, Euler(), V, grid_vi, dt)
    @test chain_mean(to_cpu(chain.h_vertices)) ≈ chain_mean(h0)
    assert_chain_invariants(chain)

    profile = @. FT(0.35) + FT(0.08) * sin(FT(2pi) * xv) + FT(0.03) * xv^2
    chain = init_markerchain(backend, 4, 2, 8, xv, FT(0))
    fill_chain_from_vertices!(chain, TA(backend)(collect(profile)))
    h0 = copy(to_cpu(chain.h_vertices))
    V0 = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), FT(0))
    for _ in 1:20
        advect_markerchain!(chain, RungeKutta2(), V0, grid_vi, dt)
    end
    h = to_cpu(chain.h_vertices)
    tol = FT === Float32 ? 2.0f-4 : 1.0e-9
    @test isapprox(h, h0; atol = tol, rtol = tol)
    @test isapprox(chain_mean(h), chain_mean(h0); atol = tol, rtol = tol)
    assert_chain_invariants(chain)
end

@testset "MarkerChain velocity interpolation 2D" begin
    xv, _, grid_vx, grid_vy = markerchain_velocity_grid()
    grid_vi = grid_vx, grid_vy
    chain = init_markerchain(backend, 3, 2, 6, xv, FT(0.45))
    vx, vy = FT(0.03), FT(-0.02)
    V = constant_markerchain_velocity(grid_vx, grid_vy, vx, vy)
    chain_V = ntuple(_ -> cell_array(backend, FT(0), (chain.max_xcell,), size(chain.index)), Val(2))

    interpolate_velocity_to_markerchain!(chain, chain_V, V, grid_vi)
    Vx_chain = host_data(chain_V[1])
    Vy_chain = host_data(chain_V[2])
    _, _, index, _ = host_chain(chain)

    @test all(Vx_chain[index] .≈ vx)
    @test all(Vy_chain[index] .≈ vy)
end

@testset "MarkerChain semi-Lagrangian characteristic consistency" begin
    for make_grid in (markerchain_velocity_grid, markerchain_refined_velocity_grid)
        xv, yv, grid_vx, grid_vy = make_grid()
        grid_vi = grid_vx, grid_vy
        grid = TA(backend)(collect(xv)), TA(backend)(collect(yv))
        dt = FT(0.2)
        elevation, slope = FT(0.3), FT(0.4)
        # Vertical extension follows the forward RK amplification factor.
        Vstretch = (
            TA(backend)(zeros(FT, length.(grid_vx)...)),
            TA(backend)([y for x in host_grid(grid_vy[1]), y in host_grid(grid_vy[2])]),
        )
        # Horizontal shear transports a line into h(x,t) = (b + m*x)/(1 + m*t).
        Vshear = (
            TA(backend)([y for x in host_grid(grid_vx[1]), y in host_grid(grid_vx[2])]),
            TA(backend)(zeros(FT, length.(grid_vy)...)),
        )
        for method in (RungeKutta2(), RungeKutta2(FT(0.75)), RungeKutta4())
            chain = init_markerchain(backend, 3, 2, 6, xv, elevation)
            semilagrangian_advection!(chain, method, Vstretch, grid_vi, grid, dt)
            R = 1 + dt + dt^2 / 2
            method isa RungeKutta4 && (R += dt^3 / 6 + dt^4 / 24)
            @test all(isapprox.(to_cpu(chain.h_vertices), elevation * R; atol = chain_tol(chain)))

            # A large vertical step needs no convergence tolerance or root solve.
            chain = init_markerchain(backend, 3, 2, 6, xv, elevation)
            semilagrangian_advection!(chain, method, Vstretch, grid_vi, grid, FT(2))
            amplification = method isa RungeKutta4 ? FT(7) : FT(5)
            @test all(isapprox.(to_cpu(chain.h_vertices), elevation * amplification; atol = chain_tol(chain)))

            profile = @. elevation + slope * xv
            fill_chain_from_vertices!(chain, TA(backend)(collect(profile)))
            semilagrangian_advection!(chain, method, Vshear, grid_vi, grid, dt)
            # Exclude inflow vertices, where the boundary height is extended constantly.
            inside = findall(x -> x > elevation * dt, xv)
            @test isapprox(
                to_cpu(chain.h_vertices)[inside], profile[inside] ./ (1 + slope * dt);
                atol = chain_tol(chain), rtol = chain_tol(chain)
            )
        end
    end
end

@testset "MarkerChain semi-Lagrangian convergence and state" begin
    xv, yv, grid_vx, grid_vy = markerchain_velocity_grid(9)
    grid_vi, grid = (grid_vx, grid_vy), (xv, yv)
    V = (
        TA(backend)(zeros(FT, length.(grid_vx)...)),
        TA(backend)([y for x in grid_vy[1], y in grid_vy[2]]),
    )
    # No spatial interpolation error for a flat surface in v_y = y, so these
    # errors isolate the temporal order of the forward trajectories.
    if FT === Float64
        for (method, minimum_ratio) in ((RungeKutta2(), 3.5), (RungeKutta4(), 14))
            errors = map((4, 8, 16)) do nsteps
                chain = init_markerchain(backend, 3, 2, 6, xv, FT(0.2))
                for _ in 1:nsteps
                    semilagrangian_advection!(chain, method, V, grid_vi, grid, FT(0.8 / nsteps))
                end
                maximum(abs.(to_cpu(chain.h_vertices) .- FT(0.2) * exp(FT(0.8))))
            end
            @test all(errors[1:2] ./ errors[2:3] .> minimum_ratio)
        end
    end

    chain = init_markerchain(backend, 3, 2, 6, xv, FT(0.3))
    counts = active_counts(host_data(chain.index))
    for _ in 1:200
        semilagrangian_advection_markerchain!(
            chain, RungeKutta2(), V, grid_vi, grid, FT(0.001);
            conserve_mean = false, max_slope_angle = nothing
        )
    end
    @test all(isapprox.(to_cpu(chain.h_vertices), FT(0.3) * exp(FT(0.2)); atol = FT(1.0e-5)))
    @test active_counts(host_data(chain.index)) == counts
    @test to_cpu(chain.h_vertices0) == to_cpu(chain.h_vertices)
    for d in 1:2
        @test isequal(host_data(chain.coords0[d]), host_data(chain.coords[d]))
    end
    assert_chain_invariants(chain)

    # A low-level step intentionally leaves the cached old state untouched. The
    # next wrapper must conserve its input surface, not revert to that stale cache.
    semilagrangian_advection!(chain, RungeKutta2(), V, grid_vi, grid, FT(0.1))
    before = copy(to_cpu(chain.h_vertices))
    V0 = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), FT(0))
    semilagrangian_advection_markerchain!(chain, RungeKutta2(), V0, grid_vi, grid, FT(0.1))
    @test to_cpu(chain.h_vertices) ≈ before

    @test_throws ArgumentError semilagrangian_advection!(chain, Euler(), V, grid_vi, grid, FT(0.1))
    @test_throws DimensionMismatch semilagrangian_advection!(chain, RungeKutta2(), V, grid_vi, (xv[1:3], yv), FT(0.1))
    @test to_cpu(chain.h_vertices) ≈ before

    # Horizontal shear folds a descending line: reject before committing any heights.
    folded = init_markerchain(backend, 3, 2, 6, xv, FT(0))
    profile = FT.(0.8 .- 0.6 .* xv)
    fill_chain_from_vertices!(folded, TA(backend)(collect(profile)))
    Vfold = (
        TA(backend)([y for x in grid_vx[1], y in grid_vx[2]]),
        TA(backend)(zeros(FT, length.(grid_vy)...)),
    )
    @test_throws ErrorException semilagrangian_advection!(folded, RungeKutta2(), Vfold, grid_vi, grid, FT(2))
    @test to_cpu(folded.h_vertices) == collect(profile)

    # A non-finite trajectory must not partially overwrite the chain.
    Vbad = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), FT(NaN))
    @test_throws ErrorException semilagrangian_advection_markerchain!(chain, RungeKutta2(), Vbad, grid_vi, grid, FT(0.1))
    @test to_cpu(chain.h_vertices) ≈ before
    @test to_cpu(chain.h_vertices0) ≈ before

    @test_throws ArgumentError semilagrangian_advection_markerchain!(chain, RungeKutta2(), V, grid_vi, grid, FT(0.1); max_slope_angle = -1)
    @test to_cpu(chain.h_vertices) ≈ before
end

@testset "MarkerChain refined topography corrections" begin
    xv, yv, grid_vx, grid_vy = markerchain_refined_velocity_grid(7)
    grid_vi, grid = (grid_vx, grid_vy), (xv, yv)
    chain = init_markerchain(backend, 3, 2, 6, xv, FT(0))
    profile = @. FT(0.2) + FT(2) * xv
    fill_chain_from_vertices!(chain, TA(backend)(profile))
    JustPIC.smooth_slopes!(chain, FT(deg2rad(5)))
    @test isapprox(to_cpu(chain.h_vertices), profile; atol = chain_tol(chain))

    profile = FT[0.2, 0.2, 0.5, 0.2, 0.2, 0.2, 0.2]
    fill_chain_from_vertices!(chain, TA(backend)(profile))
    @test JustPIC.mean_height(chain) ≈ chain_mean(profile, xv)
    V = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), FT(0))
    # 90 degrees disables smoothing even when Float32 pi/2 rounds upward.
    semilagrangian_advection_markerchain!(chain, RungeKutta2(), V, grid_vi, grid, FT(0.1); max_slope_angle = FT(90))
    @test to_cpu(chain.h_vertices) ≈ profile
    semilagrangian_advection_markerchain!(chain, RungeKutta2(), V, grid_vi, grid, FT(0.1))
    @test isapprox(chain_mean(to_cpu(chain.h_vertices), xv), chain_mean(profile, xv); atol = chain_tol(chain))
end

@testset "MarkerChain semi-Lagrangian advection 2D" begin
    xv, yv, grid_vx, grid_vy = markerchain_velocity_grid()
    grid_vi = grid_vx, grid_vy
    grid = xv, yv
    nxcell, min_xcell, max_xcell = 3, 2, 6
    elevation = FT(0.5)
    dt = FT(0.1)

    # zero velocity leaves the topography untouched
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
    h0 = copy(to_cpu(chain.h_vertices))
    V0 = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), FT(0))
    semilagrangian_advection_markerchain!(chain, RungeKutta2(), V0, grid_vi, grid, dt)
    @test isapprox(to_cpu(chain.h_vertices), h0; atol = chain_tol(chain), rtol = chain_tol(chain))
    assert_chain_invariants(chain)

    # low-level backtracking step: a uniform vertical velocity lifts a flat surface by vy*dt
    vy = FT(0.03)
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
    Vup = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), vy)
    JustPIC.semilagrangian_advection!(chain, RungeKutta2(), Vup, grid_vi, grid, dt)
    @test isapprox(to_cpu(chain.h_vertices), fill(elevation + vy * dt, length(xv)); atol = (FT === Float32 ? 1.0f-5 : 1.0e-6))

    # the full wrapper reapplies mass conservation, so the mean height is preserved
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, elevation)
    h0 = copy(to_cpu(chain.h_vertices))
    semilagrangian_advection_markerchain!(chain, RungeKutta2(), Vup, grid_vi, grid, dt)
    @test chain_mean(to_cpu(chain.h_vertices)) ≈ chain_mean(h0)
    assert_chain_invariants(chain)

    slope = FT(0.1)
    profile = @. FT(0.3) + slope * xv
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, FT(0))
    fill_chain_from_vertices!(chain, TA(backend)(collect(profile)))
    vx = FT(0.05)
    Vright = constant_markerchain_velocity(grid_vx, grid_vy, vx, FT(0))
    JustPIC.semilagrangian_advection!(chain, RungeKutta2(), Vright, grid_vi, grid, dt)
    expected = @. profile - slope * vx * dt
    @test isapprox(
        to_cpu(chain.h_vertices)[2:(end - 1)], expected[2:(end - 1)];
        atol = (FT === Float32 ? 1.0f-5 : 1.0e-12), rtol = chain_tol(chain)
    )

    steep = fill(FT(0.4), length(xv))
    steep[2] += FT(0.2)
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, FT(0))
    fill_chain_from_vertices!(chain, TA(backend)(steep))
    mean0 = chain_mean(steep)
    semilagrangian_advection_markerchain!(
        chain, RungeKutta2(), V0, grid_vi, grid, dt; max_slope_angle = 5
    )
    @test isapprox(
        chain_mean(to_cpu(chain.h_vertices)), mean0;
        atol = (FT === Float32 ? 1.0f-5 : 1.0e-12), rtol = chain_tol(chain)
    )

    # Float32 grid: the SL path must recast its grids/integrator and keep the topography
    # precision (guards against Float64 promotion, which breaks Metal)
    n32 = length(xv)
    xv32 = range(0.0f0, 1.0f0; length = n32)
    yv32 = range(0.0f0, 1.0f0; length = n32)
    dx32 = xv32[2] - xv32[1]
    dy32 = yv32[2] - yv32[1]
    xc32 = range(dx32 / 2, 1.0f0 - dx32 / 2; length = n32 - 1)
    yc32 = range(dy32 / 2, 1.0f0 - dy32 / 2; length = n32 - 1)
    grid_vx32 = xv32, markerchain_expand_range(yc32)
    grid_vy32 = markerchain_expand_range(xc32), yv32
    grid_vi32 = grid_vx32, grid_vy32
    grid32 = xv32, yv32
    Vup32 = constant_markerchain_velocity(grid_vx32, grid_vy32, 0.0f0, Float32(vy))
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, xv32, 0.5f0)
    JustPIC.semilagrangian_advection!(chain, RungeKutta2(), Vup32, grid_vi32, grid32, 0.1f0)
    h32 = to_cpu(chain.h_vertices)
    @test eltype(h32) === Float32
    @test all(isapprox.(h32[2:(end - 1)], 0.5f0 + Float32(vy) * 0.1f0; atol = 1.0f-5))
end

@testset "MarkerChain multi-step advection pipeline 2D" begin
    # A flat interface stays single-valued under a uniform horizontal flow, so the full
    # advect → move → resample → reconstruct pipeline can be driven for many steps. The
    # markers drift several cells (0.05 * 0.1 * 50 ≈ 4 cells), exercising move_particles!
    # and the resampling that refills the emptied leading cells.
    xv, yv, grid_vx, grid_vy = markerchain_velocity_grid()
    grid_vi = grid_vx, grid_vy
    elevation = FT(0.5)
    V = constant_markerchain_velocity(grid_vx, grid_vy, FT(0.05), FT(0))

    chain = init_markerchain(backend, 6, 3, 12, xv, elevation)
    h0 = copy(to_cpu(chain.h_vertices))
    for _ in 1:50
        advect_markerchain!(chain, RungeKutta2(), V, grid_vi, FT(0.1))
    end

    h = to_cpu(chain.h_vertices)
    @test all(isfinite, h)
    @test all(h .≈ elevation)
    @test chain_mean(h) ≈ chain_mean(h0)
    assert_chain_invariants(chain)
end

@testset "MarkerChain cell rock area 2D" begin
    for T in TEST_PRECISIONS
        min_corner = T(2), T(-1)
        di = T(4), T(2)
        r = JustPIC.rectangle_from_min_corner(min_corner, di)

        @test r.center == JustPIC.Point(T(4), T(0))

        horizontal(y) = JustPIC.Segment(
            JustPIC.Point(T(2), T(y)), JustPIC.Point(T(6), T(y))
        )
        @test JustPIC.cell_rock_area(horizontal(-1), r) == T(0)
        @test JustPIC.cell_rock_area(horizontal(0), r) == T(0.5)
        @test JustPIC.cell_rock_area(horizontal(1), r) == T(1)

        rising = JustPIC.Segment(JustPIC.Point(T(2), T(-2)), JustPIC.Point(T(6), T(0)))
        falling = JustPIC.Segment(JustPIC.Point(T(2), T(0.5)), JustPIC.Point(T(6), T(-0.5)))
        @test JustPIC.cell_rock_area(rising, r) == T(0.125)
        @test JustPIC.cell_rock_area(falling, r) == T(0.5)

        clipped = JustPIC.clip_chain_to_cell(rising, r)
        clipped_reversed = JustPIC.Segment(clipped.p2, clipped.p1)
        @test JustPIC.intersecting_area(clipped, r) / JustPIC.area(r) == T(0.125)
        @test JustPIC.intersecting_area(clipped_reversed, r) / JustPIC.area(r) == T(0.875)
    end
end

@testset "MarkerChain small offset cut cells 2D" begin
    # Rift-sized horizontal resolution: quarter cells are small compared with
    # their absolute x coordinates. Recentring by subtraction used to leave
    # chord endpoints outside GridGeometryUtils' relative boundary tolerance.
    for T in TEST_PRECISIONS
        xv = collect(range(T(-0.5), T(0.5); length = 1801))
        for i in 2:(length(xv) - 1), side in (-1, 1)
            width = side < 0 ? (xv[i] - xv[i - 1]) / 2 : (xv[i + 1] - xv[i]) / 2
            x0 = side < 0 ? xv[i] - width : xv[i]
            height = T(0.001)
            r = JustPIC.Rectangle((x0 + width / 2, zero(T)), width, height; θ = zero(T))
            for (y1, y2, expected) in (
                    (zero(T), zero(T), T(0.5)),
                    (-height, zero(T), T(0.125)),
                    (height, -height, T(0.5)),
                )
                segment = Segment(Point(x0, y1), Point(x0 + width, y2))
                fraction = JustPIC.cell_rock_area(segment, r)
                @test fraction isa T
                @test isapprox(fraction, expected; atol = 20 * eps(T), rtol = 20 * eps(T))
            end
        end
    end

    # Exercise all four actual kernels, including boundary and interior vertices,
    # on a short nonuniform vertical grid with a flat interface through a cell.
    xv = collect(range(FT(-0.5), FT(0.5); length = 1801))
    yv = FT[-0.001, 0.0015, 0.004]
    xvi = TA(backend)(xv), TA(backend)(yv)
    dxi = TA(backend)(diff(xv)), TA(backend)(diff(yv))
    chain = init_markerchain(backend, 3, 2, 6, xvi[1], zero(FT))
    ratios = (
        center = TA(backend)(zeros(FT, length(xv) - 1, length(yv) - 1)),
        vertex = TA(backend)(zeros(FT, length(xv), length(yv))),
        Vx = TA(backend)(zeros(FT, length(xv), length(yv) - 1)),
        Vy = TA(backend)(zeros(FT, length(xv) - 1, length(yv))),
    )
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        values = to_cpu(field)
        @test all(isfinite, values)
        @test all(0 .≤ values .≤ 1)
    end
    @test all(isapprox.(to_cpu(ratios.center)[:, 1], FT(0.4); atol = 20 * eps(FT)))
    @test all(isapprox.(to_cpu(ratios.Vx)[:, 1], FT(0.4); atol = 20 * eps(FT)))
    @test all(isapprox.(to_cpu(ratios.vertex)[:, 1], FT(0.8); atol = 20 * eps(FT)))
    @test all(isapprox.(to_cpu(ratios.Vy)[:, 1], FT(0.8); atol = 20 * eps(FT)))
end

@testset "MarkerChain small cut cells 2D" begin
    # cells far smaller than GridGeometryUtils' absolute tolerance near zero (1000 eps)
    for T in TEST_PRECISIONS, scale in (T(1.0e-2), T(1.0e-4), T(1.0e-6)), offset in (zero(T), T(0.9))
        # the cell must be resolvable at its offset
        eps(offset) < scale / 1000 || continue
        width, height = 2 * scale, scale
        x0, y0 = offset, offset / 2
        r = JustPIC.rectangle_from_min_corner((x0, y0), (width, height))
        for (t1, t2) in ((1 // 10, 1 // 10), (1 // 10, 7 // 10), (9 // 10, 3 // 10))
            y1, y2 = y0 + T(t1) * height, y0 + T(t2) * height
            fraction = JustPIC.cell_rock_area(Segment(Point(x0, y1), Point(x0 + width, y2)), r)
            # exact fraction of the rounded geometry
            expected = ((big(y1) - y0) + (big(y2) - y0)) / (2 * big(r.h))
            @test isapprox(fraction, expected; atol = 1000 * eps(T) + 8 * eps(offset) / scale)
        end
    end
end

@testset "MarkerChain rock fraction 2D" begin
    # A 2x2 cell spanning x ∈ [1, 3], y ∈ [2, 4], repeated at offsets of many cell widths:
    # the geometry is evaluated relative to the cell, so the answers must not degrade as the
    # cell moves away from the coordinate origin.
    for T in TEST_PRECISIONS, offset in (T(0), T(1.0e2), T(1.0e4))
        r = JustPIC.rectangle_from_min_corner((T(1) + offset, T(2) + offset), (T(2), T(2)))
        chain_area(y1, y2) = JustPIC.cell_rock_area(
            Segment(Point(T(1) + offset, y1 + offset), Point(T(3) + offset, y2 + offset)), r
        )

        @test chain_area(T(3), T(3)) ≈ T(0.5)          # flat, mid-height
        @test chain_area(T(1), T(3)) ≈ T(0.125)        # in through the floor, out at the NE corner
        @test chain_area(T(3), T(1)) ≈ T(0.125)        # mirror image
        @test chain_area(T(1), T(5)) ≈ T(0.5)          # in through the floor, out through the ceiling
        @test chain_area(T(5), T(1)) ≈ T(0.5)          # mirror image
        @test chain_area(T(2), T(4)) ≈ T(0.5)          # corner to corner
        @test chain_area(T(2), T(2)) ≈ T(0)            # flat, on the floor
        @test chain_area(T(4), T(4)) ≈ T(1)            # flat, on the ceiling
        @test chain_area(T(-10), T(-10)) ≈ T(0)        # far below
        @test chain_area(T(10), T(10)) ≈ T(1)          # far above
        @test chain_area(T(2), T(3)) ≈ T(0.25)         # floor corner to the right edge
        @test chain_area(T(3), T(4)) ≈ T(0.75)         # left edge to the ceiling corner
    end

    n = 9
    xv = range(FT(0), FT(1); length = n)
    yv = range(FT(0), FT(1); length = n)
    dx = xv[2] - xv[1]
    dy = yv[2] - yv[1]
    xvi = TA(backend)(collect(xv)), TA(backend)(collect(yv))
    dxi = dx, dy

    make_ratios() = (
        center = TA(backend)(zeros(FT, n - 1, n - 1)),
        vertex = TA(backend)(zeros(FT, n, n)),
        Vx = TA(backend)(zeros(FT, n, n - 1)),
        Vy = TA(backend)(zeros(FT, n - 1, n)),
    )

    chain = init_markerchain(backend, 3, 2, 6, xv, FT(0.5))

    # chain above the whole domain: every control volume is fully rock
    copyto!(chain.h_vertices, TA(backend)(fill(FT(2), n)))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        @test all(to_cpu(field) .≈ 1)
    end

    # chain below the whole domain: every control volume is fully air
    copyto!(chain.h_vertices, TA(backend)(fill(FT(-1), n)))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        @test all(to_cpu(field) .≈ 0)
    end

    # flat interface straddling one row of cell centres: exact area fraction
    h = FT(0.42)
    copyto!(chain.h_vertices, TA(backend)(fill(h, n)))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    rock_fraction(y_bottom, height) = clamp(
        (h - y_bottom) / height, zero(FT), one(FT)
    )

    center = to_cpu(ratios.center)
    for j in axes(center, 2)
        expected = rock_fraction(yv[j], dy)
        @test all(center[:, j] .≈ expected)
    end

    vx = to_cpu(ratios.Vx)
    for j in axes(vx, 2)
        expected = rock_fraction(yv[j], dy)
        @test all(vx[:, j] .≈ expected)
    end

    vertex = to_cpu(ratios.vertex)
    vy = to_cpu(ratios.Vy)
    for j in axes(vertex, 2)
        expected = if j == firstindex(yv)
            rock_fraction(yv[j], dy / 2)
        elseif j == lastindex(yv)
            rock_fraction(yv[j] - dy / 2, dy / 2)
        else
            (
                rock_fraction(yv[j] - dy / 2, dy / 2) +
                    rock_fraction(yv[j], dy / 2)
            ) / 2
        end
        @test all(vertex[:, j] .≈ expected)
        @test all(vy[:, j] .≈ expected)
    end

    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        data = to_cpu(field)
        @test all(0 .≤ data .≤ 1)
    end

    topo = @. FT(0.25) + FT(0.3) * xv
    copyto!(chain.h_vertices, TA(backend)(collect(topo)))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    @test isapprox(to_cpu(ratios.vertex)[2, 3], FT(0.8); atol = (FT === Float32 ? 1.0f-5 : 1.0e-12))

    # the same flat interface on a grid sitting hundreds of cell widths from the origin
    shift = FT(500)
    xv_far = range(shift, shift + FT(1); length = n)
    xvi_far = TA(backend)(collect(xv_far)), TA(backend)(collect(range(shift, shift + FT(1); length = n)))
    chain_far = init_markerchain(backend, 3, 2, 6, xv_far, shift + FT(0.42))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain_far, xvi_far, dxi)
    center = to_cpu(ratios.center)
    for j in axes(center, 2)
        y_bottom = xv_far[j]
        expected = clamp((shift + FT(0.42) - y_bottom) / dy, FT(0), FT(1))
        @test all(isapprox.(center[:, j], expected; atol = (FT === Float32 ? 1.0f-2 : 1.0e-6)))
    end
    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        data = to_cpu(field)
        @test all(isfinite, data)
        @test all(0 .≤ data .≤ 1)
    end
end

@testset "MarkerChain slope smoothing 2D" begin
    n = 7
    xv = TA(backend)(collect(range(FT(0), FT(1); length = n)))
    chain = init_markerchain(backend, 3, 2, 6, xv, FT(0))

    # a single steep interior spike is redistributed onto its neighbours
    H = FT(0.3)
    spike = zeros(FT, n)
    spike[4] = H
    copyto!(chain.h_vertices, TA(backend)(spike))
    JustPIC.smooth_slopes!(chain, FT(deg2rad(5)))
    expected = FT[0, 0, 0.25H, 0.5H, 0.25H, 0, 0]
    @test isapprox(to_cpu(chain.h_vertices), expected; atol = (FT === Float32 ? 1.0f-6 : 1.0e-12))

    # a gentle slope stays below the limiter and is left untouched
    a = FT(0.05)
    linear = a .* collect(range(FT(0), FT(1); length = n))
    copyto!(chain.h_vertices, TA(backend)(linear))
    JustPIC.smooth_slopes!(chain, FT(deg2rad(45)))
    @test to_cpu(chain.h_vertices) ≈ linear

    # fewer than three vertices: no-op
    xv2 = TA(backend)(collect(range(FT(0), FT(1); length = 2)))
    chain2 = init_markerchain(backend, 1, 1, 2, xv2, FT(0))
    copyto!(chain2.h_vertices, TA(backend)(FT[0.1, 0.9]))
    JustPIC.smooth_slopes!(chain2, FT(deg2rad(5)))
    @test to_cpu(chain2.h_vertices) == FT[0.1, 0.9]
end

# `verification/JustPIC/MarkerChain.lean` proves `smooth_affine`, `smooth_eq_average`, and
# `fit_affine`; these run the kernels on a refined grid.
@testset "MarkerChain refined smoothing and vertex fit 2D" begin
    xv_cpu = cumsum(FT[0, 0.1, 0.25, 0.3, 0.5, 0.55, 0.8, 1.0])
    n = length(xv_cpu)
    xv = TA(backend)(xv_cpu)
    tol = 32 * eps(FT)

    # a straight line steeper than the limit is smoothed at every interior vertex and stays
    a, b = FT(3), FT(0.2)
    line = a .* xv_cpu .+ b
    chain = init_markerchain(backend, 3, 2, 6, xv, line)
    JustPIC.smooth_slopes!(chain, FT(deg2rad(5)))
    @test isapprox(to_cpu(chain.h_vertices), line; atol = tol, rtol = tol)

    # each smoothed vertex is the average of itself and its neighbors' interpolant
    h = FT[0, 0.3, -0.1, 0.4, 0, 0.2, -0.3, 0.1]
    copyto!(chain.h_vertices, TA(backend)(h))
    JustPIC.smooth_slopes!(chain, FT(deg2rad(1)))
    x = xv_cpu
    expected = [
        i in (1, n) ? h[i] :
            (h[i] + h[i - 1] + (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1]) * (h[i + 1] - h[i - 1])) / 2
            for i in 1:n
    ]
    @test isapprox(to_cpu(chain.h_vertices), expected; atol = tol, rtol = tol)

    # the column fits recover a straight chain at the vertices
    chain = init_markerchain(backend, 3, 2, 6, xv, line)
    fill!(chain.h_vertices, zero(FT))
    compute_topography_vertex!(chain)
    @test isapprox(to_cpu(chain.h_vertices), line; atol = tol, rtol = tol)
end

@testset "MarkerChain interpolation helpers 2D" begin
    # linear interpolation kernel is exact on a line
    @test JustPIC._interp1D(0.5, 0.0, 1.0, 0.0, 2.0) ≈ 1.0
    @test JustPIC._interp1D(0.25, 0.0, 1.0, 3.0, 7.0) ≈ 4.0

    # interp1D_extremas interpolates inside and extrapolates past both ends (y = 2x)
    x = [0.0, 1.0, 2.0]
    y = [0.0, 2.0, 4.0]
    @test JustPIC.interp1D_extremas(0.5, x, y) ≈ 1.0
    @test JustPIC.interp1D_extremas(1.5, x, y) ≈ 3.0
    @test JustPIC.interp1D_extremas(-0.5, x, y) ≈ -1.0
    @test JustPIC.interp1D_extremas(2.5, x, y) ≈ 5.0

    # isdistorded flags gaps larger than 2*dx_ideal, tolerates trailing NaNs
    @test !JustPIC.isdistorded([0.1, 0.2, 0.3], 0.1)
    @test JustPIC.isdistorded([0.1, 0.5], 0.1)
    @test !JustPIC.isdistorded([0.1, 0.2, NaN, NaN], 0.1)

    # first_last_particle_incell bins an interior cell of an open polyline
    topo_x = [0.5, 1.5, 1.6, 2.5]
    cell_vertices = [0.0, 1.0, 2.0, 3.0]
    @test JustPIC.first_last_particle_incell(topo_x, cell_vertices, 2) == (2, 3)
    @test JustPIC.first_last_particle_incell([0.1, 0.2], cell_vertices, 2) == (1, 0)
end

@testset "MarkerChain refined grid initialization 2D" begin
    nxcell, min_xcell, max_xcell = 3, 2, 6
    xv_cpu = markerchain_graded_grid(9)
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, TA(backend)(xv_cpu), FT(0.4))

    px, _, index, _ = host_chain(chain)
    @test active_counts(index) == fill(nxcell, length(xv_cpu) - 1)
    assert_chain_invariants(chain)

    # each column is populated according to its own width
    for i in axes(index, 2)
        dx = xv_cpu[i + 1] - xv_cpu[i]
        expected = xv_cpu[i] .+ dx .* (1:nxcell) ./ (nxcell + 1)
        @test px[1:nxcell, i] ≈ expected
    end
end

@testset "MarkerChain cell_length 2D" begin
    xv_cpu = markerchain_graded_grid(9)
    refined = init_markerchain(backend, 2, 2, 4, TA(backend)(xv_cpu), FT(0.4))
    for i in 1:(length(xv_cpu) - 1)
        @test cell_length(refined, i) ≈ xv_cpu[i + 1] - xv_cpu[i]
    end
    @test_throws "cell_vertices are not uniformly spaced" cell_length(refined)
    @test_throws "cell_length(chain, i)" cell_length(refined)

    xv_uniform = collect(range(FT(0), FT(1); length = 9))
    dx = xv_uniform[2] - xv_uniform[1]
    uniform = init_markerchain(backend, 2, 2, 4, TA(backend)(xv_uniform), FT(0.4))
    @test cell_length(uniform) ≈ dx
    @test all(cell_length(uniform, i) ≈ dx for i in 1:(length(xv_uniform) - 1))

    ranged = init_markerchain(backend, 2, 2, 4, range(FT(0), FT(1); length = 9), FT(0.4))
    @test cell_length(ranged) ≈ dx
    @test cell_length(ranged, 1) ≈ dx
end

@testset "MarkerChain refined grid movement 2D" begin
    xv_cpu = markerchain_graded_grid(9)
    ncells = length(xv_cpu) - 1
    chain = init_markerchain(backend, 1, 1, 4, TA(backend)(xv_cpu), FT(0.4))

    # a marker crossing several columns of differing width lands in the right one, and one
    # pushed past the right edge of the domain is deleted
    set_cell_slot!(chain.coords[1], 1, 1, (xv_cpu[6] + xv_cpu[7]) / 2)
    set_cell_slot!(chain.coords[1], 1, ncells, FT(1.5))
    move_particles!(chain)

    _, _, index, _ = host_chain(chain)
    counts = active_counts(index)
    @test counts[1] == 0
    @test counts[6] == 2
    @test counts[ncells] == 0
    @test count(index) == ncells - 1
    assert_chain_invariants(chain)
end

@testset "MarkerChain refined grid resample 2D" begin
    xv_cpu = markerchain_graded_grid(9)
    ncells = length(xv_cpu) - 1
    min_xcell, max_xcell = 4, 6
    # the widest column is several times the narrowest, so a single global spacing cannot
    # satisfy both
    @test (xv_cpu[end] - xv_cpu[end - 1]) > 3 * (xv_cpu[2] - xv_cpu[1])

    chain = init_markerchain(backend, 2, min_xcell, max_xcell, TA(backend)(xv_cpu), FT(0.2))
    resample!(chain)
    px, py, index, _ = host_chain(chain)
    @test active_counts(index) == fill(min_xcell, ncells)
    @test all(py[index] .≈ FT(0.2))
    assert_chain_invariants(chain)

    for i in (1, ncells)
        dx = (xv_cpu[i + 1] - xv_cpu[i]) / (min_xcell + 1)
        @test diff(px[1:min_xcell, i]) ≈ fill(dx, min_xcell - 1)
    end
end

@testset "MarkerChain refined grid velocity interpolation 2D" begin
    xv, _, grid_vx, grid_vy = markerchain_refined_velocity_grid()
    grid_vi = grid_vx, grid_vy
    chain = init_markerchain(backend, 3, 2, 6, TA(backend)(xv), FT(0.45))
    chain_V = ntuple(_ -> cell_array(backend, FT(0), (chain.max_xcell,), size(chain.index)), Val(2))

    vx_field(x, y) = FT(0.1) * x + FT(0.2) * y
    vy_field(x, y) = FT(-0.3) * x + FT(0.05) * y
    gvx, gvy = Array.(grid_vx), Array.(grid_vy)
    V = (
        TA(backend)([vx_field(x, y) for x in gvx[1], y in gvx[2]]),
        TA(backend)([vy_field(x, y) for x in gvy[1], y in gvy[2]]),
    )

    interpolate_velocity_to_markerchain!(chain, chain_V, V, grid_vi)
    px, py, index, _ = host_chain(chain)
    Vx_chain = host_data(chain_V[1])
    Vy_chain = host_data(chain_V[2])

    # bilinear interpolation of a linear field is exact only when each component is
    # normalized by the spacing of its own staggered grid
    atol = FT === Float32 ? 1.0f-5 : 1.0e-12
    @test all(isapprox.(Vx_chain[index], vx_field.(px[index], py[index]); atol, rtol = atol))
    @test all(isapprox.(Vy_chain[index], vy_field.(px[index], py[index]); atol, rtol = atol))
end

@testset "MarkerChain refined grid advection 2D" begin
    xv, yv, grid_vx, grid_vy = markerchain_refined_velocity_grid()
    grid_vi = grid_vx, grid_vy
    grid = TA(backend)(xv), TA(backend)(yv)
    nxcell, min_xcell, max_xcell = 3, 2, 6
    elevation = FT(0.45)
    dt = FT(0.1)
    vx, vy = FT(0.03), FT(-0.02)
    V = constant_markerchain_velocity(grid_vx, grid_vy, vx, vy)

    reference = init_markerchain(backend, nxcell, min_xcell, max_xcell, TA(backend)(xv), elevation)
    px0, py0, index0, _ = host_chain(reference)

    for method in (Euler(), RungeKutta2(), RungeKutta4())
        chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, TA(backend)(xv), elevation)
        advection!(chain, method, V, grid_vi, dt)
        px, py, index, _ = host_chain(chain)
        atol = chain_tol(chain)
        @test index == index0
        @test all(isapprox.(px[index], px0[index0] .+ vx * dt; atol, rtol = atol))
        @test all(isapprox.(py[index], py0[index0] .+ vy * dt; atol, rtol = atol))
    end

    # a uniform vertical velocity lifts a flat surface by vy*dt
    chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, TA(backend)(xv), elevation)
    Vup = constant_markerchain_velocity(grid_vx, grid_vy, FT(0), vy)
    JustPIC.semilagrangian_advection!(chain, RungeKutta2(), Vup, grid_vi, grid, dt)
    @test isapprox(
        to_cpu(chain.h_vertices), fill(elevation + vy * dt, length(xv));
        atol = (FT === Float32 ? 1.0f-5 : 1.0e-6)
    )

    # both wrappers conserve the mean height
    Vright = constant_markerchain_velocity(grid_vx, grid_vy, FT(0.05), FT(0))
    for advect! in (
            (c) -> advect_markerchain!(c, RungeKutta2(), Vright, grid_vi, FT(0.05)),
            (c) -> semilagrangian_advection_markerchain!(c, RungeKutta2(), Vright, grid_vi, grid, FT(0.05)),
        )
        chain = init_markerchain(backend, nxcell, min_xcell, max_xcell, TA(backend)(xv), elevation)
        h0 = chain_mean(to_cpu(chain.h_vertices))
        for _ in 1:10
            advect!(chain)
        end
        h = to_cpu(chain.h_vertices)
        @test all(isfinite, h)
        @test isapprox(chain_mean(h), h0; atol = chain_tol(chain), rtol = chain_tol(chain))
        assert_chain_invariants(chain)
    end
end

@testset "MarkerChain refined grid rock fraction 2D" begin
    n = 9
    xv = markerchain_graded_grid(n)
    yv = reverse(one(FT) .- markerchain_graded_grid(n))
    dx = diff(xv)
    dy = diff(yv)
    xvi = TA(backend)(xv), TA(backend)(yv)
    dxi = TA(backend)(dx), TA(backend)(dy)

    make_ratios() = (
        center = TA(backend)(zeros(FT, n - 1, n - 1)),
        vertex = TA(backend)(zeros(FT, n, n)),
        Vx = TA(backend)(zeros(FT, n, n - 1)),
        Vy = TA(backend)(zeros(FT, n - 1, n)),
    )

    chain = init_markerchain(backend, 3, 2, 6, TA(backend)(xv), FT(0.5))

    copyto!(chain.h_vertices, TA(backend)(fill(FT(2), n)))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        @test all(to_cpu(field) .≈ 1)
    end

    copyto!(chain.h_vertices, TA(backend)(fill(FT(-1), n)))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        @test all(to_cpu(field) .≈ 0)
    end

    # flat interface: every control volume gets the fraction of its own height below `h`
    h = FT(0.42)
    copyto!(chain.h_vertices, TA(backend)(fill(h, n)))
    ratios = make_ratios()
    compute_rock_fraction!(ratios, chain, xvi, dxi)
    rock_fraction(y_bottom, height) = clamp((h - y_bottom) / height, zero(FT), one(FT))

    center = to_cpu(ratios.center)
    for j in axes(center, 2)
        @test all(center[:, j] .≈ rock_fraction(yv[j], dy[j]))
    end

    vx = to_cpu(ratios.Vx)
    for j in axes(vx, 2)
        @test all(vx[:, j] .≈ rock_fraction(yv[j], dy[j]))
    end

    vertex = to_cpu(ratios.vertex)
    vy = to_cpu(ratios.Vy)
    for j in axes(vertex, 2)
        # the two halves straddling vertex `j` are cut from rows of different height, so
        # the control-volume fraction weights them by area, not by count
        expected = if j == firstindex(yv)
            rock_fraction(yv[j], dy[j] / 2)
        elseif j == lastindex(yv)
            rock_fraction(yv[j] - dy[j - 1] / 2, dy[j - 1] / 2)
        else
            (
                dy[j - 1] * rock_fraction(yv[j] - dy[j - 1] / 2, dy[j - 1] / 2) +
                    dy[j] * rock_fraction(yv[j], dy[j] / 2)
            ) / (dy[j - 1] + dy[j])
        end
        @test all(vertex[:, j] .≈ expected)
        @test all(vy[:, j] .≈ expected)
    end

    for field in (ratios.center, ratios.vertex, ratios.Vx, ratios.Vy)
        data = to_cpu(field)
        @test all(isfinite, data)
        @test all(0 .≤ data .≤ 1)
    end
end

# Exact fraction of the rectangle [x0, x1] x [y0, y1] lying below the line y = h0 + s * x.
# The integrand is piecewise linear with breakpoints where the line crosses the floor and
# the ceiling, so the trapezoid rule over those nodes is exact.
function markerchain_rock_fraction(h0, s, x0, x1, y0, y1)
    g(x) = clamp((h0 + s * x - y0) / (y1 - y0), zero(FT), one(FT))
    breaks = iszero(s) ? FT[] : FT[(y0 - h0) / s, (y1 - h0) / s]
    nodes = sort(vcat(FT[x0, x1], filter(x -> x0 < x < x1, breaks)))
    total = zero(FT)
    for k in 1:(length(nodes) - 1)
        total += (g(nodes[k]) + g(nodes[k + 1])) * (nodes[k + 1] - nodes[k]) / 2
    end
    return total / (x1 - x0)
end

@testset "MarkerChain sloping interface rock fraction 2D" begin
    n = 9
    xv = markerchain_graded_grid(n)
    yv = reverse(one(FT) .- markerchain_graded_grid(n))
    dx = diff(xv)
    dy = diff(yv)
    xvi = TA(backend)(xv), TA(backend)(yv)
    dxi = TA(backend)(dx), TA(backend)(dy)

    h0, slope = FT(0.25), FT(0.5)
    chain = init_markerchain(backend, 3, 2, 6, TA(backend)(xv), FT(0.5))
    copyto!(chain.h_vertices, TA(backend)(h0 .+ slope .* xv))

    ratios = (
        center = TA(backend)(zeros(FT, n - 1, n - 1)),
        vertex = TA(backend)(zeros(FT, n, n)),
        Vx = TA(backend)(zeros(FT, n, n - 1)),
        Vy = TA(backend)(zeros(FT, n - 1, n)),
    )
    compute_rock_fraction!(ratios, chain, xvi, dxi)

    # extents of the staggered control volumes, truncated at the domain boundary; the
    # sub-cells tiling them have unequal areas on a graded grid, so a count-weighted average
    # of their fractions is wrong
    left(i) = i == 1 ? xv[1] : xv[i] - dx[i - 1] / 2
    right(i) = i == n ? xv[n] : xv[i] + dx[i] / 2
    bottom(j) = j == 1 ? yv[1] : yv[j] - dy[j - 1] / 2
    top(j) = j == n ? yv[n] : yv[j] + dy[j] / 2

    atol = FT === Float32 ? 1.0f-4 : 1.0e-9

    center = to_cpu(ratios.center)
    for j in axes(center, 2), i in axes(center, 1)
        expected = markerchain_rock_fraction(h0, slope, xv[i], xv[i + 1], yv[j], yv[j + 1])
        @test isapprox(center[i, j], expected; atol, rtol = atol)
    end

    vertex = to_cpu(ratios.vertex)
    for j in axes(vertex, 2), i in axes(vertex, 1)
        expected = markerchain_rock_fraction(h0, slope, left(i), right(i), bottom(j), top(j))
        @test isapprox(vertex[i, j], expected; atol, rtol = atol)
    end

    vx = to_cpu(ratios.Vx)
    for j in axes(vx, 2), i in axes(vx, 1)
        expected = markerchain_rock_fraction(h0, slope, left(i), right(i), yv[j], yv[j + 1])
        @test isapprox(vx[i, j], expected; atol, rtol = atol)
    end

    vy = to_cpu(ratios.Vy)
    for j in axes(vy, 2), i in axes(vy, 1)
        expected = markerchain_rock_fraction(h0, slope, xv[i], xv[i + 1], bottom(j), top(j))
        @test isapprox(vy[i, j], expected; atol, rtol = atol)
    end
end

@testset "MarkerChain periodic x 2D ($method)" for method in (RungeKutta2(), RungeKutta4())
    n = 17
    xv, yv, grid_vx, grid_vy = markerchain_velocity_grid(n)
    grid_vi = grid_vx, grid_vy
    grid = xv, yv
    dx = xv[2] - xv[1]
    xvi = TA(backend)(collect(xv)), TA(backend)(collect(yv))
    dxi = dx, yv[2] - yv[1]
    tol = FT === Float32 ? 1.0f-5 : 1.0e-10

    # periodic in x, with slopes steep enough near the seam to trigger the slope smoothing
    profile(shift) = [FT(0.5) + FT(0.3) * sinpi(2 * (x - FT(0.1) - shift * dx)) for x in xv]
    unique_vertices(h) = h[1:(end - 1)]

    # uniform vx, and a vy periodic in x, translated by `shift` cells
    function periodic_velocity(vx, shift)
        Vx = fill(vx, length(grid_vx[1]), length(grid_vx[2]))
        Vy = [FT(0.05) * sinpi(2 * (x - shift * dx)) for x in grid_vy[1], _ in grid_vy[2]]
        return TA(backend)(Vx), TA(backend)(Vy)
    end

    function advect(h0, V, dt; kwargs...)
        chain = init_markerchain(backend, 3, 2, 6, xv, FT(0))
        fill_chain_from_vertices!(chain, TA(backend)(h0))
        semilagrangian_advection_markerchain!(chain, method, V, grid_vi, grid, dt; periodic_1 = true, kwargs...)
        assert_chain_invariants(chain)
        return to_cpu(chain.h_vertices)
    end

    # a uniform flow over a whole number of cells carries the surface that many cells across
    # the seam: every advected vertex lands on a grid vertex
    k, vx = 3, FT(0.25)
    h0 = profile(0)
    V = constant_markerchain_velocity(grid_vx, grid_vy, vx, FT(0))
    h = advect(h0, V, k * dx / vx; max_slope_angle = nothing)
    expected = circshift(unique_vertices(h0), k)
    @test isapprox(unique_vertices(h), expected; atol = tol, rtol = tol)
    @test h[end] == h[1]

    # A leftward shift of 2.3 cells, through a vy that varies in x, with slope smoothing:
    # translating the surface and the flow by `m` cells gives the step's result translated by
    # `m` cells, the seam included. The midpoint stage of the first vertex lies beyond the
    # ghost column, where only a wrapped position samples the right velocity.
    m, dt = 5, FT(2.3) * dx / vx
    a = advect(profile(0), periodic_velocity(-vx, 0), dt)
    b = advect(profile(m), periodic_velocity(-vx, m), dt)
    @test a[end] == a[1] && b[end] == b[1]
    @test isapprox(circshift(unique_vertices(a), m), unique_vertices(b); atol = tol, rtol = tol)
    @test chain_mean(a) ≈ chain_mean(profile(0))

    # rock fractions: the two seam planes carry one control volume, and the fractions
    # translate with the surface
    make_ratios() = (
        center = TA(backend)(zeros(FT, n - 1, n - 1)),
        vertex = TA(backend)(zeros(FT, n, n)),
        Vx = TA(backend)(zeros(FT, n, n - 1)),
        Vy = TA(backend)(zeros(FT, n - 1, n)),
    )
    function fractions(h)
        chain = init_markerchain(backend, 3, 2, 6, xv, FT(0))
        fill_chain_from_vertices!(chain, TA(backend)(h))
        ratios = make_ratios()
        compute_rock_fraction!(ratios, chain, xvi, dxi; periodic_1 = true)
        return map(to_cpu, ratios)
    end
    ra, rb = fractions(profile(0)), fractions(profile(m))
    for f in (ra.vertex, ra.Vx)
        @test f[1, :] == f[end, :]
    end
    for name in (:vertex, :Vx)
        @test isapprox(
            circshift(getproperty(ra, name)[1:(end - 1), :], (m, 0)), getproperty(rb, name)[1:(end - 1), :];
            atol = tol, rtol = tol
        )
    end
    for name in (:center, :Vy)
        @test isapprox(circshift(getproperty(ra, name), (m, 0)), getproperty(rb, name); atol = tol, rtol = tol)
    end
end

@testset "MarkerChain periodic refined seam 2D" begin
    n = 9
    xv = markerchain_graded_grid(n)
    yv = reverse(one(FT) .- markerchain_graded_grid(n))
    dx, dy = diff(xv), diff(yv)
    h = FT(0.5) .+ FT(0.2) .* sinpi.(2 .* xv)
    h[end] = h[1]
    chain = init_markerchain(backend, 3, 2, 6, TA(backend)(xv), FT(0))
    fill_chain_from_vertices!(chain, TA(backend)(h))
    ratios = (
        center = TA(backend)(zeros(FT, n - 1, n - 1)),
        vertex = TA(backend)(zeros(FT, n, n)),
        Vx = TA(backend)(zeros(FT, n, n - 1)),
        Vy = TA(backend)(zeros(FT, n - 1, n)),
    )
    compute_rock_fraction!(ratios, chain, map(x -> TA(backend)(x), (xv, yv)), map(x -> TA(backend)(x), (dx, dy)); periodic_1 = true)
    atol = FT === Float32 ? 1.0f-4 : 1.0e-9
    # Integrate the two seam halves independently; their widths differ on this grid.
    sl = (h[1] - h[end - 1]) / dx[end]
    sr = (h[2] - h[1]) / dx[1]
    seam_fraction(y0, y1) = (
        dx[end] * markerchain_rock_fraction(h[1], sl, -dx[end] / 2, FT(0), y0, y1) +
            dx[1] * markerchain_rock_fraction(h[1], sr, FT(0), dx[1] / 2, y0, y1)
    ) / (dx[end] + dx[1])
    vx, vertex = to_cpu(ratios.Vx), to_cpu(ratios.vertex)
    for j in 1:(n - 1)
        @test isapprox(vx[1, j], seam_fraction(yv[j], yv[j + 1]); atol, rtol = atol)
    end
    for j in 1:n
        y0 = j == 1 ? yv[j] : yv[j] - dy[j - 1] / 2
        y1 = j == n ? yv[j] : yv[j] + dy[j] / 2
        @test isapprox(vertex[1, j], seam_fraction(y0, y1); atol, rtol = atol)
    end
    @test vx[1, :] == vx[end, :]
    @test vertex[1, :] == vertex[end, :]
    for f in ratios
        @test all(x -> isfinite(x) && 0 ≤ x ≤ 1, to_cpu(f))
    end
end

@testset "MarkerChain periodic full rotation 2D ($method)" for method in (RungeKutta2(), RungeKutta4())
    n = 17
    xv, yv, grid_vx, grid_vy = markerchain_velocity_grid(n)
    h = FT(0.5) .+ FT(0.1) .* sinpi.(2 .* collect(xv))
    h[end] = h[1]
    chain = init_markerchain(backend, 3, 2, 6, xv, FT(0))
    fill_chain_from_vertices!(chain, TA(backend)(h))
    V = constant_markerchain_velocity(grid_vx, grid_vy, FT(1), FT(0))
    dt = xv[2] - xv[1]
    for _ in 1:(n - 1)
        semilagrangian_advection_markerchain!(chain, method, V, (grid_vx, grid_vy), (xv, yv), dt; periodic_1 = true, max_slope_angle = nothing)
        @test to_cpu(chain.h_vertices)[1] == to_cpu(chain.h_vertices)[end]
    end
    @test to_cpu(chain.h_vertices) ≈ h
    assert_chain_invariants(chain)
end

# A sparse inner column resamples by interpolating toward its neighbors' end markers; an empty
# neighbor has none, and the new markers must still get finite heights.
import JustPIC: CAI

@testset "Resampling next to an empty column 2D" begin
    xv = collect(range(0.0, 1.0, length = 9))
    for (empty, fractions) in ((5, (0.05, 0.1)), (3, (0.9, 0.95)))
        chain = init_markerchain(CPU, 4, 3, 8, xv, 0.4)
        (; coords, index) = chain
        for (column, kept) in ((empty, ()), (4, fractions)), ip in 1:8
            active = ip ≤ length(kept)
            CAI.@index index[ip, column] = active
            CAI.@index coords[1][ip, column] = active ? xv[4] + kept[ip] * (xv[5] - xv[4]) : NaN
            CAI.@index coords[2][ip, column] = active ? 0.4 : NaN
        end
        resample!(chain)
        heights = [CAI.@index(coords[2][ip, 4]) for ip in 1:8 if CAI.@index(index[ip, 4])]
        @test length(heights) == 3
        @test all(≈(0.4), heights)
    end
end
