const BACKEND_NAME = get(ENV, "JULIA_JUSTPIC_BACKEND", "CPU")

@static if BACKEND_NAME == "AMDGPU"
    using AMDGPU
elseif BACKEND_NAME == "CUDA"
    using CUDA
elseif BACKEND_NAME == "Metal"
    using Metal
end

using Test
using JustPIC
using LinearAlgebra
using StaticArrays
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
const FT = if BACKEND_NAME == "Metal" || get(ENV, "JULIA_JUSTPIC_PRECISION", "") == "Float32"
    Float32
else
    Float64
end
include("helpers_backend.jl")
check_backend(BACKEND_NAME, backend, FT)

const FRAMES = CubedSphereFrames(Float64)

# logical coordinates (a, b) of the direction d on panel p, beyond the panel too (no choice of panel)
function panel_coordinates(p, d)
    c = dot(FRAMES.n[p], d)
    return atan(dot(FRAMES.e1[p], d) / c) / (π / 2) + 0.5, atan(dot(FRAMES.e2[p], d) / c) / (π / 2) + 0.5
end

# logical velocity (ṡ, ȧ, ḃ) of the rigid rotation v = ω × x at the logical point (s, a, b) of panel p
function rotation_velocity(ω, p, s, a, b; r0 = 0.5, r1 = 1.0)
    x = (r0 + s * (r1 - r0)) * cubedsphere_direction(FRAMES, p, a, b)
    v = cross(ω, x)
    ε = 1.0e-6
    ap, bp = panel_coordinates(p, x + ε * v)
    am, bm = panel_coordinates(p, x - ε * v)
    return (0.0, (ap - am) / 2ε, (bp - bm) / 2ε)
end

cartesian(p, s, a, b; r0 = 0.5, r1 = 1.0) =
    isnan(s) ? SVector(NaN, NaN, NaN) : (r0 + s * (r1 - r0)) * cubedsphere_direction(FRAMES, p, Float64(a), Float64(b))

@testset "Cubed sphere: panel maps" begin
    F = CubedSphereFrames(Float64)
    for p in 1:6
        # right-handed frames: n = e1 × e2
        @test cross(F.e1[p], F.e2[p]) ≈ F.n[p]
        for (a, b) in ((0.5, 0.5), (0.1, 0.9), (0.999, 0.001), (0.3, 0.7))
            q, a2, b2 = cubedsphere_locate(F, cubedsphere_direction(F, p, a, b))
            @test q == p
            @test a2 ≈ a atol = 1.0e-14
            @test b2 ≈ b atol = 1.0e-14
        end
        # past an edge: the neighbouring panel, on its edge
        d = cubedsphere_direction(F, p, 1.05, 0.5)
        q, a, b = cubedsphere_locate(F, d)
        @test q != p
        @test cubedsphere_direction(F, q, a, b) ≈ d
        @test min(a, b, 1 - a, 1 - b) < 0.1
    end
    # every direction belongs to the panel with the largest n ⋅ d
    for d in (SVector(1.0, 0.2, -0.3), SVector(-0.1, -1.0, 0.99), SVector(0.4, 0.4, -1.0))
        q, = cubedsphere_locate(F, d)
        @test q == argmax([dot(F.n[k], d) for k in 1:6])
    end
end

@testset "Cubed sphere: velocity grids" begin
    nr, n, halo = 3, 8, 2
    gs, ga, gb = cubedsphere_velocity_grids(nr, n; halo, T = FT)
    @test length.(gs) == (nr + 1, n + 2halo, n + 2halo)
    @test length.(ga) == (nr + 2, n + 2halo + 1, n + 2halo)
    @test length.(gb) == (nr + 2, n + 2halo, n + 2halo + 1)
    @test first(ga[2]) ≈ -halo / n
    @test last(ga[2]) ≈ 1 + halo / n
    @test eltype(gs[1]) === FT
    @test_throws ArgumentError cubedsphere_velocity_grids(nr, n; halo = 0)
end

@testset "Cubed sphere: rigid rotation ($BACKEND_NAME)" begin
    nr, n, halo = 3, 8, 2
    # 16 particles per cell (12 rounded up to the 8 quadrants), room for the density changes of the logical cells
    cs = init_cubedsphere_particles(backend, 12, 40, 6, nr, n; halo, T = FT)
    @test length(cs.panels) == 6
    @test size(cs.panels[1].index) == (nr + 2, n + 2, n + 2)

    ω = normalize(SVector(0.3, 0.5, 0.8))
    grids = cubedsphere_velocity_grids(nr, n; halo, T = FT)
    V = ntuple(
        p -> ntuple(
            c -> TA(backend)([FT(rotation_velocity(ω, p, s, a, b)[c]) for s in grids[c][1], a in grids[c][2], b in grids[c][3]]),
            3,
        ),
        6,
    )
    # the initial Cartesian position of every particle, carried as particle fields
    args = ntuple(p -> init_cell_arrays(cs.panels[p], Val(3)), 6)
    for p in 1:6
        P = cs.panels[p]
        X = cartesian.(p, Array(P.coords[1].data), Array(P.coords[2].data), Array(P.coords[3].data))
        for c in 1:3
            copyto!(args[p][c].data, FT.(getindex.(X, c)))
        end
    end
    count_all() = sum(p -> count(Array(cs.panels[p].index.data)), 1:6)
    N0 = count_all()

    # one full turn, CFL 0.25 (the logical speed is at most ~1.6 at the panel corners)
    nt = ceil(Int, 2π / (0.25 / n / 1.6))
    dt = 2π / nt
    crossed = moved = dropped = 0
    for _ in 1:nt
        for p in 1:6
            advection!(cs.panels[p], RungeKutta2(), V[p], dt)
            move_particles!(cs.panels[p], args[p])
        end
        st = exchange_crossers!(cs, args)
        crossed += st.crossed
        moved += st.moved
        dropped += st.dropped
    end

    # no particle is lost, every crossing is found, and the particles return to where they started
    @test crossed > 0
    @test moved == crossed
    @test dropped == 0
    @test count_all() == N0
    err = 0.0
    for p in 1:6
        P = cs.panels[p]
        X = cartesian.(p, Array(P.coords[1].data), Array(P.coords[2].data), Array(P.coords[3].data))
        x0 = (Array(args[p][1].data), Array(args[p][2].data), Array(args[p][3].data))
        for k in eachindex(X)
            isnan(X[k][1]) && continue
            err = max(err, norm(X[k] - SVector(x0[1][k], x0[2][k], x0[3][k])))
        end
    end
    @test err < 0.25 * (π / 2) * 0.5 / n         # a quarter of the smallest cell (RK2, trilinear velocity)
    # every particle is in the panel that contains it, within its cell
    for p in 1:6
        P = cs.panels[p]
        s, a, b = (Array(P.coords[c].data) for c in 1:3)
        live = .!isnan.(s)
        @test all(0 .<= a[live] .<= 1)
        @test all(0 .<= b[live] .<= 1)
    end
end
