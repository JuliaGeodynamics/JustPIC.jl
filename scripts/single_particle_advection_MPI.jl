using JustPIC

# Threads is the default backend,
# to run on a CUDA GPU load CUDA.jl (i.e. "using CUDA"),
# and to run on an AMD GPU load AMDGPU.jl (i.e. "using AMDGPU")
const backend = JustPIC.CPU # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend

using GLMakie
using HaloArrays: HaloArrays
using MPI: MPI

function expand_range(x::AbstractRange)
    dx = x[2] - x[1]
    n = length(x)
    x1, x2 = extrema(x)
    xI = x1 - dx
    xF = x2 + dx
    return LinRange(xI, xF, n + 2)
end

# Analytical flow solution
vx_stream(x, y) = 250 * sin(π * x) * cos(π * y)
vy_stream(x, y) = -250 * cos(π * x) * sin(π * y)
g(x) = Point2f(
    vx_stream(x[1], x[2]),
    vy_stream(x[1], x[2])
)

function main()
    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 24, 40, 1
    n = 64
    nx = ny = n - 1
    MPI.Initialized() || MPI.Init()
    topo = HaloArrays.topology((0, 0); periods = (false, false))
    me, dims = topo.rank, topo.dims
    gnode = HaloArrays.grid(topo, (n, n); origin_on_vertex = true)
    fnode = HaloArrays.field(zeros(n, n))
    Lx = Ly = 1.0
    dxi = dx, dy = Lx / (HaloArrays.nglobal(gnode, fnode, 1) - 1), Ly / (HaloArrays.nglobal(gnode, fnode, 2) - 1)
    gcell = HaloArrays.grid(topo, (nx, ny); origin = (dx / 2, dy / 2), origin_on_vertex = true)
    fcell = HaloArrays.field(zeros(nx, ny))
    # halo of the particle cell arrays: one ghost cell per side, 3 lines shared with each neighbour
    halo = HaloArrays.grid(topo, (nx + 2, ny + 2))
    # nodal vertices
    xvi = xv, yv = let
        dummy = zeros(n, n)
        xv = [HaloArrays.x_g(i, dx, gnode, fnode) for i in axes(dummy, 1)]
        yv = [HaloArrays.y_g(i, dy, gnode, fnode) for i in axes(dummy, 2)]
        LinRange(first(xv), last(xv), n), LinRange(first(yv), last(yv), n)
    end
    # nodal centers
    xci = xc, yc = let
        dummy = zeros(nx, ny)
        xc = [HaloArrays.x_g(i, dx, gcell, fcell) for i in axes(dummy, 1)]
        yc = [HaloArrays.y_g(i, dy, gcell, fcell) for i in axes(dummy, 2)]
        LinRange(first(xc), last(xc), nx), LinRange(first(yc), last(yc), ny)
    end

    # staggered grid for the velocity components
    grid_vx = xv, expand_range(yc)
    grid_vy = expand_range(xc), yv

    particles = init_particles(
        backend, nxcell, max_xcell, min_xcell, grid_vx, grid_vy
    )

    particle_args = ()

    # Cell fields -------------------------------
    Vx = TA(backend)([vx_stream(x, y) for x in grid_vx[1], y in grid_vx[2]])
    Vy = TA(backend)([vy_stream(x, y) for x in grid_vy[1], y in grid_vy[2]])
    V = Vx, Vy

    dt = mapreduce(x -> x[1] / MPI.Allreduce(maximum(abs.(x[2])), MPI.MAX, MPI.COMM_WORLD), min, zip(dxi, V)) / 2

    nx_v = (size(particles.coords[1].data, 2) - 2) * dims[1]
    ny_v = (size(particles.coords[1].data, 3) - 2) * dims[2]
    px_v = fill(NaN, nx_v, ny_v)
    py_v = fill(NaN, nx_v, ny_v)
    index_v = fill(false, nx_v, ny_v)
    px_nohalo = fill(NaN, size(particles.coords[1].data, 2) - 2, size(particles.coords[1].data, 3) - 2)
    py_nohalo = fill(NaN, size(particles.coords[1].data, 2) - 2, size(particles.coords[1].data, 3) - 2)
    index_nohalo = fill(false, size(particles.coords[1].data, 2) - 2, size(particles.coords[1].data, 3) - 2)

    p = [(NaN, NaN)]
    !isdir("figs") && mkdir("figs")

    # Advection test
    niter = 150
    for iter in 1:niter

        # advect particles
        advection!(particles, RungeKutta2(), V, dt)
        # update halos
        update_cell_halo!(halo, particles.coords..., particles.index; overlaps = (3, 3))

        # shuffle particles
        move_particles!(particles, particle_args)

        # gather particle data - for plotting only
        @views px_nohalo .= particles.coords[1].data[1, 2:(end - 1), 2:(end - 1)]
        @views py_nohalo .= particles.coords[2].data[1, 2:(end - 1), 2:(end - 1)]
        @views index_nohalo .= particles.index.data[1, 2:(end - 1), 2:(end - 1)]
        HaloArrays.gather!(px_nohalo, px_v, topo)
        HaloArrays.gather!(py_nohalo, py_v, topo)
        HaloArrays.gather!(index_nohalo, index_v, topo)

        if me == 0 && any(index_v)
            p_i = (px_v[index_v][1], py_v[index_v][1])
            push!(p, p_i)
        end

        if me == 0 && iter % 10 == 0
            w = 0.504
            offset = 0.5 - (w - 0.5)
            f, ax, = lines(
                [0, w, w, 0, 0],
                [0, 0, w, w, 0],
                linewidth = 3
            )
            lines!(
                ax,
                [0, w, w, 0, 0] .+ offset,
                [0, 0, w, w, 0],
                linewidth = 3
            )
            lines!(
                ax,
                [0, w, w, 0, 0] .+ offset,
                [0, 0, w, w, 0] .+ offset,
                linewidth = 3
            )
            lines!(
                ax,
                [0, w, w, 0, 0],
                [0, 0, w, w, 0] .+ offset,
                linewidth = 3
            )
            streamplot!(ax, g, LinRange(0, 1, 100), LinRange(0, 1, 100))
            lines!(ax, p, color = :red)
            scatter!(ax, p[end], color = :black)
            save("figs/trajectory_MPI_$iter.png", f)
        end
    end

    return nothing
end

main()
