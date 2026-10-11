using JustPIC
using MPI: MPI
using HaloArrays: HaloArrays
using Printf, Statistics

# Halo backend adapter: only this block differs between the IGG baseline (mpi_halo_igg.jl) and this file.
halo_name() = "haloarrays"
function halo_init(nb)
    MPI.Initialized() || MPI.Init()
    topo = HaloArrays.topology((0, 0, 0); periods = (false, false, false))
    gbase = HaloArrays.grid(topo, (nb, nb, nb); origin_on_vertex = true)
    fbase = HaloArrays.field(zeros(nb, nb, nb))
    xyz_g = ntuple(d -> HaloArrays.nglobal(gbase, fbase, d), 3)
    dx = 1.0 / (xyz_g[1] - 1)
    gnode = HaloArrays.grid(topo, (nb + 1, nb + 1, nb + 1); origin = (-dx / 2, -dx / 2, -dx / 2), origin_on_vertex = true)
    gpart = HaloArrays.grid(topo, (nb + 2, nb + 2, nb + 2))
    return topo.rank, topo.dims, xyz_g, (; nb, gbase, gnode, gpart)
end
halo_update!(halo, args...) = update_cell_halo!(halo.gpart, args...)
halo_finalize(halo) = nothing
function halo_coord(halo, dim, i, d, A)
    return if size(A, dim) == halo.nb
        HaloArrays.coord_g(halo.gbase, HaloArrays.field(A), dim, i, d)
    else
        HaloArrays.coord_g(halo.gnode, HaloArrays.field(A; overlaps = (3, 3, 3)), dim, i, d)
    end
end

const BACKEND_NAME = get(ENV, "BENCH_BACKEND", "CPU")
if BACKEND_NAME == "CUDA"
    using CUDA
    const backend = CUDA.CUDABackend
else
    const backend = JustPIC.CPU
end

vx_stream(x, z) = 250 * sin(π * x) * cos(π * z)
vz_stream(x, z) = -250 * cos(π * x) * sin(π * z)

function timeit(f, nrep; warmup = 5)
    for _ in 1:warmup
        f()
    end
    ts = Float64[]
    for _ in 1:nrep
        MPI.Barrier(MPI.COMM_WORLD)
        t = time_ns()
        f()
        push!(ts, (time_ns() - t) * 1.0e-9)
    end
    return ts
end

function report(me, name, ts)
    tmax = [MPI.Allreduce(t, MPI.MAX, MPI.COMM_WORLD) for t in ts]
    if me == 0
        @printf(
            "RESULT,%s,%s,np=%d,%s,min=%.6e,median=%.6e,mean=%.6e\n",
            halo_name(), BACKEND_NAME, MPI.Comm_size(MPI.COMM_WORLD), name,
            minimum(tmax), median(tmax), mean(tmax)
        )
    end
    return nothing
end

function main()
    n = parse(Int, get(ENV, "BENCH_N", "32"))
    nrep = parse(Int, get(ENV, "BENCH_NREP", "50"))
    nsteps = parse(Int, get(ENV, "BENCH_NSTEPS", "20"))
    nxcell, max_xcell, min_xcell = 24, 36, 12
    nx = ny = nz = n - 1

    me, dims, (nxg, nyg, nzg), halo = halo_init(n - 1)
    L = 1.0
    dxi = dx, dy, dz = L / (nxg - 1), L / (nyg - 1), L / (nzg - 1)

    xv, yv, zv = let
        dummy = zeros(n, n, n)
        TA(backend)([halo_coord(halo, 1, i, dx, dummy) for i in axes(dummy, 1)]),
            TA(backend)([halo_coord(halo, 2, i, dy, dummy) for i in axes(dummy, 2)]),
            TA(backend)([halo_coord(halo, 3, i, dz, dummy) for i in axes(dummy, 3)])
    end
    xc, yc, zc = let
        dummy = zeros(nx, ny, nz)
        TA(backend)([halo_coord(halo, 1, i, dx, dummy) for i in axes(dummy, 1)]),
            TA(backend)([halo_coord(halo, 2, i, dy, dummy) for i in axes(dummy, 2)]),
            TA(backend)([halo_coord(halo, 3, i, dz, dummy) for i in axes(dummy, 3)])
    end

    grid_vx = xv, add_ghost_nodes(yc, dy, (0.0, L)), add_ghost_nodes(zc, dz, (0.0, L))
    grid_vy = add_ghost_nodes(xc, dx, (0.0, L)), yv, add_ghost_nodes(zc, dz, (0.0, L))
    grid_vz = add_ghost_nodes(xc, dx, (0.0, L)), add_ghost_nodes(yc, dy, (0.0, L)), zv
    grid_vel = grid_vx, grid_vy, grid_vz

    particles = init_particles(backend, nxcell, max_xcell, min_xcell, grid_vel...)
    hvx, hvz = Array.(grid_vx), Array.(grid_vz)
    Vx = TA(backend)([vx_stream(x, z) for x in hvx[1], y in hvx[2], z in hvx[3]])
    Vy = TA(backend)(zeros(length.(grid_vy)))
    Vz = TA(backend)([vz_stream(x, z) for x in hvz[1], y in hvz[2], z in hvz[3]])
    V = Vx, Vy, Vz
    xvi_p = Array.(particles.xvi)
    T = TA(backend)([z for x in xvi_p[1], y in xvi_p[2], z in xvi_p[3]])
    pT, = init_cell_arrays(particles, Val(1))
    grid2particle!(pT, T, particles)
    dt = mapreduce(x -> x[1] / MPI.Allreduce(maximum(abs.(x[2])), MPI.MAX, MPI.COMM_WORLD), min, zip(dxi, V)) / 2

    me == 0 && @info "benchmark" halo = halo_name() backend = BACKEND_NAME n nxcell np = MPI.Comm_size(MPI.COMM_WORLD) dims

    report(
        me, "halo_coords_index_T", timeit(nrep) do
            halo_update!(halo, particles.coords..., pT, particles.index)
        end
    )
    report(
        me, "halo_index", timeit(nrep) do
            halo_update!(halo, particles.index)
        end
    )

    function step!()
        advection!(particles, RungeKutta2(), V, dt)
        halo_update!(halo, particles.coords..., pT, particles.index)
        move_particles!(particles, (pT,))
        particle2grid!(T, pT, particles)
        return nothing
    end
    report(me, "step_advect_halo_move_p2g", timeit(step!, nsteps; warmup = 2))

    nparts = MPI.Allreduce(sum(particles.index.data), MPI.SUM, MPI.COMM_WORLD)
    me == 0 && @printf("RESULT,%s,%s,np=%d,nparticles_after=%d\n", halo_name(), BACKEND_NAME, MPI.Comm_size(MPI.COMM_WORLD), nparts)
    return halo_finalize(halo)
end

main()
