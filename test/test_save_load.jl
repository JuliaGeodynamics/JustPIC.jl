const BACKEND_NAME = get(ENV, "JULIA_JUSTPIC_BACKEND", "CPU")

@static if BACKEND_NAME == "AMDGPU"
    using AMDGPU
elseif BACKEND_NAME == "CUDA"
    using CUDA
elseif BACKEND_NAME == "Metal"
    using Metal
end

using JLD2, JustPIC, Test
import CellArraysIndexing as CAI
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

function expand_range(x::AbstractRange)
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

same_values(a, b) = size(a) == size(b) && all(isequal.(a, b))

@testset "Passive marker conversions" begin
    markers = init_passive_markers(backend, JustPIC.TA(backend).((collect(FT, 1:4), collect(FT, 5:8))))
    markers_copy = copy(markers)
    markers_cpu = Array(markers)
    markers_f32 = Array(Float32, markers)

    @test markers_copy !== markers
    @test markers_copy.coords !== markers.coords
    @test markers_cpu isa PassiveMarkers
    @test markers_f32 isa PassiveMarkers
    @test eltype(markers_f32.coords[1]) === Float32
    @test markers_cpu.coords == markers.coords
    @test markers_f32.coords == ntuple(i -> Float32.(markers.coords[i]), 2)
end

@testset "Periodic restart 2D" begin
    xv = LinRange(FT(0), FT(1), 5)
    xc = LinRange(FT(0.125), FT(0.875), 4)
    grid_vx = xv, expand_range(xc)
    grid_vy = expand_range(xc), xv
    particles = init_particles(backend, 4, 8, 2, grid_vx, grid_vy)
    field, = init_cell_arrays(particles, Val(1))

    fill!(particles.index.data, false)
    foreach(coord -> fill!(coord.data, FT(NaN)), particles.coords)
    fill!(field.data, FT(NaN))
    CAI.@index particles.index[1, 5, 3] = true
    CAI.@index particles.coords[1][1, 5, 3] = FT(0.99)
    CAI.@index particles.coords[2][1, 5, 3] = FT(0.375)
    CAI.@index field[1, 5, 3] = FT(42)

    mktempdir() do checkpoint_dir
        checkpointing_particles(checkpoint_dir, particles; particle_args = (field,))
        data = load(joinpath(checkpoint_dir, "particles_checkpoint.jld2"))
        restarted_particles = data["particles"]
        restarted_args = data["particle_args"]

        Vx = fill(FT(1), length.(grid_vx))
        Vy = fill(FT(0), length.(grid_vy))
        advection!(
            restarted_particles, RungeKutta2(), (Vx, Vy), FT(0.02); periodic_1 = true
        )
        move_particles!(restarted_particles, restarted_args; periodic_1 = true)

        @test count(restarted_particles.index.data) == 1
        @test CAI.@index(restarted_particles.index[1, 2, 3])
        @test CAI.@index(restarted_particles.coords[1][1, 2, 3]) ≈ 0.01
        @test CAI.@index(restarted_args[1][1, 2, 3]) == 42.0
    end
end

@testset "Checkpoint replacement and compatibility" begin
    xv = LinRange(FT(0), FT(1), 5)
    xc = LinRange(FT(0.125), FT(0.875), 4)
    particles = init_particles(backend, 4, 8, 2, (xv, expand_range(xc)), (expand_range(xc), xv))
    field, = init_cell_arrays(particles, Val(1))
    fill!(field.data, FT(7))

    mktempdir() do dir
        fname = joinpath(dir, "particles_checkpoint.jld2")
        checkpointing_particles(dir, particles; particle_args = (field,), extra = (; a = field, b = (1.0, "x")), t = 1.5)

        data = load_checkpoint(fname)
        @test data["checkpoint_schema"] == JustPIC.checkpoint_schema_version()
        @test data["justpic_version"] == string(pkgversion(JustPIC))
        @test isnothing(data["partition"])
        @test data["time"] == 1.5
        @test data["particle_args"][1].data == to_cpu(field).data
        @test data["extra"].a.data == to_cpu(field).data
        @test data["extra"].b == (1.0, "x")

        # a failed write leaves the previous checkpoint and no temporary file behind
        @test_throws "simulated write failure" JustPIC._replace_atomically(fname) do tmpfname
            write(tmpfname, "partial checkpoint")
            error("simulated write failure")
        end
        @test readdir(dir) == [basename(fname)]
        @test load_checkpoint(fname)["time"] == 1.5

        # invalid payloads are rejected before the checkpoint is touched
        @test_throws "cannot checkpoint a value of type Dict" checkpointing_particles(dir, particles; bad = Dict(1 => 2), t = 2.0)
        @test_throws "reserved checkpoint key" checkpointing_particles(dir, particles; checkpoint_schema = 2)
        @test_throws "reserved checkpoint key" checkpointing_particles(dir, particles; time = 2.0)
        @test readdir(dir) == [basename(fname)]
        @test load_checkpoint(fname)["time"] == 1.5

        newer = joinpath(dir, "newer.jld2")
        jldsave(newer; checkpoint_schema = JustPIC.checkpoint_schema_version() + 1, justpic_version = "99.0.0")
        @test_throws "reads schema versions up to $(JustPIC.checkpoint_schema_version())" load_checkpoint(newer)

        legacy = joinpath(dir, "legacy.jld2")
        jldsave(legacy; particles = Array(particles))
        @test (@test_logs (:warn, r"no schema version") load_checkpoint(legacy)) isa Dict

        @test_throws "does not exist" load_checkpoint(joinpath(dir, "missing.jld2"))

        checkpointing_particles(dir, particles, 3; t = 1.0)
        @test load_checkpoint(dir, 3)["partition"].rank == 3
        cp(JustPIC.checkpoint_name(dir, 3), JustPIC.checkpoint_name(dir, 2))
        @test_throws "written by rank 3, not rank 2" load_checkpoint(dir, 2)
        cp(fname, JustPIC.checkpoint_name(dir, 1))
        @test_throws "not written as a rank-local checkpoint" load_checkpoint(dir, 1)

        topology = (; dims = (2, 1, 1), coords = (1, 0, 0))
        checkpointing_particles(dir, particles, 1; topology)
        @test load_checkpoint(dir, 1; topology)["partition"].dims == (2, 1, 1)
        @test_throws "written with MPI topology" load_checkpoint(dir, 1; topology = (; dims = (1, 2, 1), coords = (0, 1, 0)))
    end
end

@testset "Save and load 2D" begin
    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 6, 6, 6
    n = 64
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
    grid_vel = grid_vx, grid_vy

    particles = JustPIC.init_particles(backend, nxcell, max_xcell, min_xcell, grid_vel...)
    phases, pT = JustPIC.init_cell_arrays(particles, Val(2))
    particle_args = (phases, pT)
    particle_args_reduced = (phases,)
    particle_args_kwarg = (phases,)
    phase_ratios = JustPIC.PhaseRatios(FT, backend, 2, ni)
    initial_elevation = Ly / 2
    chain = JustPIC.init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, initial_elevation)
    @views particles.index.data[:, 1:3, 1] .= true
    @views particles.index.data[:, 4:6, 1] .= false

    JustPIC.checkpointing_particles(pwd(), particles; phases = phases, phase_ratios = phase_ratios, chain = chain, particle_args = particle_args, particle_args_reduced = particle_args_reduced, particle_args_kwarg = particle_args_kwarg)

    # test type conversion
    @test eltype(eltype(to_cpu(phases))) === FT
    @test eltype(eltype(to_cpu(Float64, phases))) === Float64
    @test eltype(eltype(to_cpu(Float32, phases))) === Float32
    @test eltype(eltype(Array(particles).coords[1].data)) === FT
    @test eltype(eltype(Array(Float64, particles).coords[1].data)) === Float64
    @test eltype(eltype(Array(Float32, particles).coords[1].data)) === Float32
    @test eltype(eltype(Array(particles).index.data)) === Bool
    @test eltype(eltype(Array(Float32, particles).index.data)) === Bool
    @test eltype(eltype(Array(Float64, particles).index.data)) === Bool
    @test eltype(eltype(Array(phase_ratios).vertex.data)) === FT
    @test eltype(eltype(Array(Float64, phase_ratios).vertex.data)) === Float64
    @test eltype(eltype(Array(Float32, phase_ratios).vertex.data)) === Float32

    jldsave(
        joinpath(pwd(), "particles.jld2");
        particles = Array(particles),
        phases = to_cpu(phases),
        phase_ratios = Array(phase_ratios)
    )

    data = load(joinpath(pwd(), "particles.jld2"))
    particles2 = data["particles"]
    phases2 = data["phases"]
    phase_ratios2 = data["phase_ratios"]

    @test same_values(Array(particles).coords[1].data, particles2.coords[1].data)
    @test same_values(Array(particles).coords[2].data, particles2.coords[2].data)
    @test Array(particles).index.data == particles2.index.data
    @test Array(phase_ratios).center.data == phase_ratios2.center.data
    @test Array(phase_ratios).vertex.data == phase_ratios2.vertex.data
    @test to_cpu(phases).data == phases2.data
    @test size(Array(particles).coords[1].data) == size(particles2.coords[1].data)
    @test size(Array(particles).coords[2].data) == size(particles2.coords[2].data)
    @test size(Array(particles).index.data) == size(particles2.index.data)
    @test size(Array(phase_ratios).center.data) == size(phase_ratios2.center.data)
    @test size(Array(phase_ratios).vertex.data) == size(phase_ratios2.vertex.data)
    @test size(to_cpu(phases).data) == size(phases2.data)

    data1 = load(joinpath(pwd(), "particles_checkpoint.jld2"))
    particles3 = data1["particles"]
    phases3 = data1["phases"]
    phase_ratios3 = data1["phase_ratios"]
    chain3 = data1["chain"]
    particle_args3 = data1["particle_args"]
    particle_args_reduced3 = data1["particle_args_reduced"]
    particle_args_kwarg3 = data1["particle_args_kwarg"]

    # checkpoints store host containers, whatever backend wrote them
    @test chain3 isa JustPIC.MarkerChain{CPU}
    @test particle_args3 isa Tuple
    @test particle_args_reduced3 isa Tuple
    @test particle_args_kwarg3 isa Tuple
    @test same_values(Array(particles).coords[1].data, particles3.coords[1].data)
    @test same_values(Array(particles).coords[2].data, particles3.coords[2].data)
    @test Array(particles).index.data == particles3.index.data
    @test Array(phase_ratios).center.data == phase_ratios3.center.data
    @test Array(phase_ratios).vertex.data == phase_ratios3.vertex.data
    @test to_cpu(phases).data == phases3.data
    @test size(Array(particles).coords[1].data) == size(particles3.coords[1].data)
    @test size(Array(particles).coords[2].data) == size(particles3.coords[2].data)
    @test size(Array(particles).index.data) == size(particles3.index.data)
    @test size(Array(phase_ratios).center.data) == size(phase_ratios3.center.data)
    @test size(Array(phase_ratios).vertex.data) == size(phase_ratios3.vertex.data)
    @test size(to_cpu(phases).data) == size(phases3.data)

    # Test on GPU card, if available
    isCUDA = BACKEND_NAME == "CUDA"
    isAMDGPU = BACKEND_NAME == "AMDGPU"

    if isCUDA || isAMDGPU
        T = isCUDA ? CuArray : ROCArray
        Backend = isCUDA ? CUDA.CUDABackend : AMDGPU.ROCBackend

        particles2 = Array(particles)
        phases2 = to_cpu(phases)
        phase_ratios2 = Array(phase_ratios)
        particles_gpu = T(particles2)
        phase_ratios_gpu = T(phase_ratios2)
        phases_gpu = T(phases2)
        particles_gpu2 = T(particles3)
        phase_ratios_gpu2 = T(phase_ratios3)
        phases_gpu2 = T(phases3)
        chain_gpu = T(chain)
        particle_args_gpu2 = T.(particle_args)
        particle_args_reduced_gpu2 = T.(particle_args_reduced)
        particle_args_kwarg_gpu2 = T.(particle_args_kwarg)

        @test particles_gpu isa JustPIC.Particles{Backend}
        @test phase_ratios_gpu isa JustPIC.PhaseRatios{Backend}
        @test last(typeof(phases_gpu).parameters) <: T{FT, 3}
        # moving a `CellArray` to the device transposes its data layout, so the
        # reference is the CPU container each device container was built from
        @test size(particles_gpu.coords[1].data) == size(permutedims(particles2.coords[1].data, (3, 2, 1)))
        @test size(particles_gpu.coords[2].data) == size(permutedims(particles2.coords[2].data, (3, 2, 1)))
        @test size(particles_gpu.index.data) == size(permutedims(particles2.index.data, (3, 2, 1)))
        @test size(phase_ratios_gpu.center.data) == size(permutedims(phase_ratios2.center.data, (3, 2, 1)))
        @test size(phase_ratios_gpu.vertex.data) == size(permutedims(phase_ratios2.vertex.data, (3, 2, 1)))
        @test size(phases_gpu.data) == size(permutedims(phases2.data, (3, 2, 1)))

        @test particles_gpu2 isa JustPIC.Particles{Backend}
        @test phase_ratios_gpu2 isa JustPIC.PhaseRatios{Backend}
        @test chain_gpu isa JustPIC.MarkerChain{Backend}
        @test particle_args_gpu2 isa Tuple
        @test particle_args_reduced_gpu2 isa Tuple
        @test particle_args_kwarg_gpu2 isa Tuple
        @test last(typeof(phases_gpu2).parameters) <: T{FT, 3}
        @test size(particles_gpu2.coords[1].data) == size(permutedims(particles3.coords[1].data, (3, 2, 1)))
        @test size(particles_gpu2.coords[2].data) == size(permutedims(particles3.coords[2].data, (3, 2, 1)))
        @test size(particles_gpu2.index.data) == size(permutedims(particles3.index.data, (3, 2, 1)))
        @test size(phase_ratios_gpu2.center.data) == size(permutedims(phase_ratios3.center.data, (3, 2, 1)))
        @test size(phase_ratios_gpu2.vertex.data) == size(permutedims(phase_ratios3.vertex.data, (3, 2, 1)))
        @test size(phases_gpu2.data) == size(permutedims(phases3.data, (3, 2, 1)))

        # test type conversion
        @test eltype(eltype(T(phases))) === FT
        @test eltype(eltype(T(Float64, phases))) === Float64
        @test eltype(eltype(T(Float32, phases))) === Float32
        @test eltype(eltype(T(particles).coords[1].data)) === FT
        @test eltype(eltype(T(Float64, particles).coords[1].data)) === Float64
        @test eltype(eltype(T(Float32, particles).coords[1].data)) === Float32
        @test eltype(eltype(T(phase_ratios).vertex.data)) === FT
        @test eltype(eltype(T(Float64, phase_ratios).vertex.data)) === Float64
        @test eltype(eltype(T(Float32, phase_ratios).vertex.data)) === Float32
        @test eltype(eltype(T(particles).index.data)) === Bool
        @test eltype(eltype(T(Float32, particles).index.data)) === Bool
        @test eltype(eltype(T(Float64, particles).index.data)) === Bool
    end

    # Metal has no Float64: only the eltype-typed Float32 conversions apply
    if BACKEND_NAME == "Metal"
        particles_gpu = MtlArray(Float32, particles2)
        phase_ratios_gpu = MtlArray(Float32, phase_ratios2)
        phases_gpu = MtlArray(Float32, phases2)
        chain_gpu = MtlArray(Float32, chain3)
        particles_gpu2 = MtlArray(Float32, particles3)
        phases_gpu2 = MtlArray(Float32, phases3)

        @test particles_gpu isa JustPIC.Particles{Metal.MetalBackend}
        @test phase_ratios_gpu isa JustPIC.PhaseRatios{Metal.MetalBackend}
        @test chain_gpu isa JustPIC.MarkerChain{Metal.MetalBackend}
        @test particles_gpu2 isa JustPIC.Particles{Metal.MetalBackend}
        @test eltype(eltype(phases_gpu)) === Float32
        @test eltype(eltype(phases_gpu2)) === Float32
        @test eltype(eltype(particles_gpu.coords[1].data)) === Float32
        @test eltype(eltype(particles_gpu.index.data)) === Bool
        @test eltype(eltype(phase_ratios_gpu.vertex.data)) === Float32
        @test size(particles_gpu.coords[1].data) == size(permutedims(particles2.coords[1].data, (3, 2, 1)))
        @test size(particles_gpu.index.data) == size(permutedims(particles2.index.data, (3, 2, 1)))
        @test size(phase_ratios_gpu.vertex.data) == size(permutedims(phase_ratios2.vertex.data, (3, 2, 1)))
        @test size(phases_gpu.data) == size(permutedims(phases2.data, (3, 2, 1)))
    end

    rm("particles_checkpoint.jld2") # cleanup
    rm("particles.jld2") # cleanup
end
@testset "Save and load 3D" begin
    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 6, 6, 6
    n = 64
    nx = ny = nz = n - 1
    ni = nx, ny, nz
    Lx = Ly = Lz = FT(1)
    Li = Lx, Ly, Lz
    # nodal vertices
    xvi = xv, yv, zv = ntuple(i -> LinRange(0, Li[i], n), Val(3))
    # grid spacing
    dxi = dx, dy, dz = ntuple(i -> xvi[i][2] - xvi[i][1], Val(3))
    # nodal centers
    xci = xc, yc, zc = ntuple(i -> LinRange(0 + dxi[i] / 2, Li[i] - dxi[i] / 2, ni[i]), Val(3))
    # staggered grid velocity nodal locations
    grid_vx = xv, expand_range(yc), expand_range(zc)
    grid_vy = expand_range(xc), yv, expand_range(zc)
    grid_vz = expand_range(xc), expand_range(yc), zv
    grid_vel = grid_vx, grid_vy, grid_vz

    particles = JustPIC.init_particles(backend, nxcell, max_xcell, min_xcell, grid_vel...)
    phases, pT = JustPIC.init_cell_arrays(particles, Val(2))
    phase_ratios = JustPIC.PhaseRatios(FT, backend, 2, ni)
    particle_args = (phases, pT)
    particle_args_reduced = (phases,)
    particle_args_kwarg = (phases,)
    initial_elevation = Ly / 2
    chain = JustPIC.init_markerchain(backend, nxcell, min_xcell, max_xcell, xv, initial_elevation)
    it = 500
    @views particles.index.data[:, 1:3, 1] .= true
    @views particles.index.data[:, 4:6, 1] .= false

    JustPIC.checkpointing_particles(pwd(), particles; phases = phases, phase_ratios = phase_ratios, particle_args = particle_args, particle_args_reduced = particle_args_reduced, particle_args_kwarg = particle_args_kwarg, it = it)

    # test type conversion
    @test eltype(eltype(to_cpu(phases))) === FT
    @test eltype(eltype(to_cpu(Float64, phases))) === Float64
    @test eltype(eltype(to_cpu(Float32, phases))) === Float32
    @test eltype(eltype(Array(particles).coords[1].data)) === FT
    @test eltype(eltype(Array(Float64, particles).coords[1].data)) === Float64
    @test eltype(eltype(Array(Float32, particles).coords[1].data)) === Float32
    @test eltype(eltype(Array(phase_ratios).vertex.data)) === FT
    @test eltype(eltype(Array(Float64, phase_ratios).vertex.data)) === Float64
    @test eltype(eltype(Array(Float32, phase_ratios).vertex.data)) === Float32
    @test eltype(eltype(Array(particles).index.data)) === Bool
    @test eltype(eltype(Array(Float32, particles).index.data)) === Bool
    @test eltype(eltype(Array(Float64, particles).index.data)) === Bool

    jldsave(
        "particles.jld2";
        particles = Array(particles),
        phases = to_cpu(phases),
        phase_ratios = Array(phase_ratios)
    )

    data = load("particles.jld2")
    particles2 = data["particles"]
    phases2 = data["phases"]
    phase_ratios2 = data["phase_ratios"]

    data1 = load("particles_checkpoint.jld2")
    particles3 = data1["particles"]
    phases3 = data1["phases"]
    phase_ratios3 = data1["phase_ratios"]
    chain3 = data1["chain"]
    particle_args3 = data1["particle_args"]
    particle_args_reduced3 = data1["particle_args_reduced"]
    particle_args_kwarg3 = data1["particle_args_kwarg"]
    it1 = data1["it"]

    @test chain3 isa Nothing
    @test particle_args3 isa Tuple
    @test particle_args_reduced3 isa Tuple
    @test particle_args_kwarg3 isa Tuple
    @test same_values(Array(particles).coords[1].data, particles2.coords[1].data)
    @test same_values(Array(particles).coords[2].data, particles2.coords[2].data)
    @test Array(particles).index.data == particles2.index.data
    @test Array(phase_ratios).center.data == phase_ratios2.center.data
    @test Array(phase_ratios).vertex.data == phase_ratios2.vertex.data
    @test to_cpu(phases).data == phases2.data
    @test size(Array(particles).coords[1].data) == size(particles2.coords[1].data)
    @test size(Array(particles).coords[2].data) == size(particles2.coords[2].data)
    @test size(Array(particles).index.data) == size(particles2.index.data)
    @test size(Array(phase_ratios).center.data) == size(phase_ratios2.center.data)
    @test size(Array(phase_ratios).vertex.data) == size(phase_ratios2.vertex.data)
    @test size(to_cpu(phases).data) == size(phases2.data)

    @test same_values(Array(particles).coords[1].data, particles3.coords[1].data)
    @test same_values(Array(particles).coords[2].data, particles3.coords[2].data)
    @test Array(particles).index.data == particles3.index.data
    @test Array(phase_ratios).center.data == phase_ratios3.center.data
    @test Array(phase_ratios).vertex.data == phase_ratios3.vertex.data
    @test to_cpu(phases).data == phases3.data
    @test size(Array(particles).coords[1].data) == size(particles3.coords[1].data)
    @test size(Array(particles).coords[2].data) == size(particles3.coords[2].data)
    @test size(Array(particles).index.data) == size(particles3.index.data)
    @test size(Array(phase_ratios).center.data) == size(phase_ratios3.center.data)
    @test size(Array(phase_ratios).vertex.data) == size(phase_ratios3.vertex.data)
    @test size(to_cpu(phases).data) == size(phases3.data)

    # Test on GPU card, if available
    isCUDA = BACKEND_NAME == "CUDA"
    isAMDGPU = BACKEND_NAME == "AMDGPU"

    if isCUDA || isAMDGPU
        T = isCUDA ? CuArray : ROCArray
        Backend = isCUDA ? CUDA.CUDABackend : AMDGPU.ROCBackend

        particles2 = Array(particles)
        phases2 = to_cpu(phases)
        phase_ratios2 = Array(phase_ratios)
        particles_gpu = T(particles2)
        phase_ratios_gpu = T(phase_ratios2)
        phases_gpu = T(phases2)
        particles_gpu2 = T(particles3)
        phase_ratios_gpu2 = T(phase_ratios3)
        phases_gpu2 = T(phases3)
        particle_args_gpu2 = T.(particle_args)
        particle_args_reduced_gpu2 = T.(particle_args_reduced)

        @test particles_gpu isa JustPIC.Particles{Backend}
        @test phase_ratios_gpu isa JustPIC.PhaseRatios{Backend}
        @test last(typeof(phases_gpu).parameters) <: T{FT, 3}
        # moving a `CellArray` to the device transposes its data layout, so the
        # reference is the CPU container each device container was built from
        @test size(particles_gpu.coords[1].data) == size(permutedims(particles2.coords[1].data, (3, 2, 1)))
        @test size(particles_gpu.coords[2].data) == size(permutedims(particles2.coords[2].data, (3, 2, 1)))
        @test size(particles_gpu.index.data) == size(permutedims(particles2.index.data, (3, 2, 1)))
        @test size(phase_ratios_gpu.center.data) == size(permutedims(phase_ratios2.center.data, (3, 2, 1)))
        @test size(phase_ratios_gpu.vertex.data) == size(permutedims(phase_ratios2.vertex.data, (3, 2, 1)))
        @test size(phases_gpu.data) == size(permutedims(phases2.data, (3, 2, 1)))

        @test particles_gpu2 isa JustPIC.Particles{Backend}
        @test phase_ratios_gpu2 isa JustPIC.PhaseRatios{Backend}
        @test particle_args_gpu2 isa Tuple
        @test particle_args_reduced_gpu2 isa Tuple
        @test last(typeof(phases_gpu2).parameters) <: T{FT, 3}
        @test size(particles_gpu2.coords[1].data) == size(permutedims(particles3.coords[1].data, (3, 2, 1)))
        @test size(particles_gpu2.coords[2].data) == size(permutedims(particles3.coords[2].data, (3, 2, 1)))
        @test size(particles_gpu2.index.data) == size(permutedims(particles3.index.data, (3, 2, 1)))
        @test size(phase_ratios_gpu2.center.data) == size(permutedims(phase_ratios3.center.data, (3, 2, 1)))
        @test size(phase_ratios_gpu2.vertex.data) == size(permutedims(phase_ratios3.vertex.data, (3, 2, 1)))
        @test size(phases_gpu2.data) == size(permutedims(phases3.data, (3, 2, 1)))

        # test type conversion
        @test eltype(eltype(T(phases))) === FT
        @test eltype(eltype(T(Float64, phases))) === Float64
        @test eltype(eltype(T(Float32, phases))) === Float32
        @test eltype(eltype(T(particles).coords[1].data)) === FT
        @test eltype(eltype(T(Float64, particles).coords[1].data)) === Float64
        @test eltype(eltype(T(Float32, particles).coords[1].data)) === Float32
        @test eltype(eltype(T(phase_ratios).vertex.data)) === FT
        @test eltype(eltype(T(Float64, phase_ratios).vertex.data)) === Float64
        @test eltype(eltype(T(Float32, phase_ratios).vertex.data)) === Float32
        @test eltype(eltype(T(particles).index.data)) === Bool
        @test eltype(eltype(T(Float32, particles).index.data)) === Bool
        @test eltype(eltype(T(Float64, particles).index.data)) === Bool
    end

    # Metal has no Float64: only the eltype-typed Float32 conversions apply
    if BACKEND_NAME == "Metal"
        particles_gpu = MtlArray(Float32, particles2)
        phase_ratios_gpu = MtlArray(Float32, phase_ratios2)
        phases_gpu = MtlArray(Float32, phases2)
        particles_gpu2 = MtlArray(Float32, particles3)
        phases_gpu2 = MtlArray(Float32, phases3)

        @test particles_gpu isa JustPIC.Particles{Metal.MetalBackend}
        @test phase_ratios_gpu isa JustPIC.PhaseRatios{Metal.MetalBackend}
        @test particles_gpu2 isa JustPIC.Particles{Metal.MetalBackend}
        @test eltype(eltype(phases_gpu)) === Float32
        @test eltype(eltype(phases_gpu2)) === Float32
        @test eltype(eltype(particles_gpu.coords[1].data)) === Float32
        @test eltype(eltype(particles_gpu.index.data)) === Bool
        @test eltype(eltype(phase_ratios_gpu.vertex.data)) === Float32
        @test size(particles_gpu.coords[1].data) == size(permutedims(particles2.coords[1].data, (3, 2, 1)))
        @test size(particles_gpu.index.data) == size(permutedims(particles2.index.data, (3, 2, 1)))
        @test size(phase_ratios_gpu.vertex.data) == size(permutedims(phase_ratios2.vertex.data, (3, 2, 1)))
        @test size(phases_gpu.data) == size(permutedims(phases2.data, (3, 2, 1)))
    end

    rm("particles.jld2") # cleanup
    rm("particles_checkpoint.jld2") # cleanup
end
