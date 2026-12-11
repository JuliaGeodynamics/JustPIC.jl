using JustPIC

# Threads is the default backend,
# to run on a CUDA GPU load CUDA.jl (i.e. "using CUDA"),
# and to run on an AMD GPU load AMDGPU.jl (i.e. "using AMDGPU")
const backend = JustPIC.CPU # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend

using GLMakie
using HaloGrids: HaloGrids
using MPI: MPI

# Analytical flow solution
vx_stream(x, z) = 250 * sin(π * x) * cos(π * z)
vy_stream(x, z) = 0.0
vz_stream(x, z) = -250 * cos(π * x) * sin(π * z)
g(x) = Point2f(
    vx_stream(x[1], x[3]),
    vy_stream(x[1], x[3]),
    vz_stream(x[1], x[3]),
)

function main()
    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 25, 40, 15
    n = 32
    nx = ny = nz = n - 1
    MPI.Initialized() || MPI.Init()
    topo = HaloGrids.topology((0, 0, 0); periods = (false, false, false))
    me, dims = topo.rank, topo.dims
    gcell = HaloGrids.grid(topo, (nx, ny, nz); origin_on_vertex = true)
    fcell = HaloGrids.field(zeros(nx, ny, nz))
    Lx = Ly = Lz = 1.0
    dxi = dx, dy, dz = Lx / (HaloGrids.nglobal(gcell, fcell, 1) - 1), Ly / (HaloGrids.nglobal(gcell, fcell, 2) - 1), Lz / (HaloGrids.nglobal(gcell, fcell, 3) - 1)
    # vertex arrays are one node larger than the base grid: 3 shared lines, origin shifted by -dx/2
    gnode = HaloGrids.grid(topo, (n, n, n); origin = (-dx / 2, -dy / 2, -dz / 2), origin_on_vertex = true)
    fnode = HaloGrids.field(zeros(n, n, n); overlaps = (3, 3, 3))
    # halo of the particle cell arrays: one ghost cell per side, 4 shared lines
    halo = HaloGrids.grid(topo, (nx + 2, ny + 2, nz + 2))
    # nodal vertices
    xvi = xv, yv, zv = let
        dummy = zeros(n, n, n)
        xv = TA(backend)([HaloGrids.x_g(i, dx, gnode, fnode) for i in axes(dummy, 1)])
        yv = TA(backend)([HaloGrids.y_g(i, dy, gnode, fnode) for i in axes(dummy, 2)])
        zv = TA(backend)([HaloGrids.z_g(i, dz, gnode, fnode) for i in axes(dummy, 3)])
        xv, yv, zv
    end
    # nodal centers
    xci = xc, yc, zc = let
        dummy = zeros(nx, ny, nz)
        xc = TA(backend)([HaloGrids.x_g(i, dx, gcell, fcell) for i in axes(dummy, 1)])
        yc = TA(backend)([HaloGrids.y_g(i, dy, gcell, fcell) for i in axes(dummy, 2)])
        zc = TA(backend)([HaloGrids.z_g(i, dz, gcell, fcell) for i in axes(dummy, 3)])
        xc, yc, zc
    end

    # staggered grid for the velocity components
    grid_vx = xv, add_ghost_nodes(yc, dy), add_ghost_nodes(zc, dz)
    grid_vy = add_ghost_nodes(xc, dx), yv, add_ghost_nodes(zc, dz)
    grid_vz = add_ghost_nodes(xc, dx), add_ghost_nodes(yc, dy), zv
    grid_vel = grid_vx, grid_vy, grid_vz

    particles = init_particles(
        backend, nxcell, max_xcell, min_xcell, grid_vel...
    )

    # Cell fields -------------------------------
    Vx = TA(backend)([vx_stream(x, z) for x in grid_vx[1], y in grid_vx[2], z in grid_vx[3]])
    Vy = TA(backend)([vy_stream(x, z) for x in grid_vy[1], y in grid_vy[2], z in grid_vy[3]])
    Vz = TA(backend)([vz_stream(x, z) for x in grid_vz[1], y in grid_vz[2], z in grid_vz[3]])
    xvi_p = Array.(particles.xvi)
    T = TA(backend)([z for x in xvi_p[1], y in xvi_p[2], z in xvi_p[3]])
    V = Vx, Vy, Vz

    # plotting buffers
    nx_v = (size(T, 1) - 2) * dims[1]
    ny_v = (size(T, 2) - 2) * dims[2]
    nz_v = (size(T, 3) - 2) * dims[3]
    T_v = zeros(nx_v, ny_v, nz_v)
    T_nohalo = TA(backend)(zeros(size(T) .- 2))

    dt = mapreduce(x -> x[1] / MPI.Allreduce(maximum(abs.(x[2])), MPI.MAX, MPI.COMM_WORLD), min, zip(dxi, V)) / 2

    # Advection test
    particle_args = pT, = init_cell_arrays(particles, Val(1))
    grid2particle!(pT, T, particles)
    !isdir("figs") && mkdir("figs")

    niter = 125 #250
    for iter in 1:niter
        me == 0 && @show iter

        # advect particles
        advection!(particles, RungeKutta2(), V, dt)

        # update halos
        update_cell_halo!(halo, particles.coords..., particle_args..., particles.index)

        # shuffle particles
        move_particles!(particles, particle_args)
        # interpolate T from particle to grid
        particle2grid!(T, pT, particles)

        @views T_nohalo .= T[2:(end - 1), 2:(end - 1), 2:(end - 1)]
        HaloGrids.gather!(Array(T_nohalo), T_v, topo)

        if me == 0 && iter % 10 == 0
            x_global = LinRange(0, Lx, size(T_v, 1))
            z_global = LinRange(0, Lz, size(T_v, 3))
            f, = heatmap(x_global, z_global, T_v[:, 2, :])
            save("figs/T_MPI_$iter.png", f)
        end

    end

    return nothing

end

main()
