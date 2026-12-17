# One figure showing both halves of JustPIC: particle transport (top row) and
# particle-to-grid transfer (bottom row) of the same material at the same times.
#
# Writes particle_grid.png (dark) and particle_grid_transparent.png (for light pages).
#
#   julia --startup-file=no --project=docs -t auto paper/particle_grid_figure.jl [--render-only]
#
# GLMakie needs a display. The full run takes about three minutes on ten threads.
using JustPIC, JLD2, TOML
import GLMakie
using GLMakie: RGBf, RGBAf, Vec3f, Point3f, Rect3f

const OUTPUT = joinpath(@__DIR__, "figures")
const DATA = joinpath(OUTPUT, "particle_grid_data.jld2")

# Divergence-free, with zero normal velocity on the faces of the unit cube.
deformation_velocity(x, y, z) = (
    2 * sinpi(x)^2 * sinpi(2y) * sinpi(2z),
    -sinpi(y)^2 * sinpi(2x) * sinpi(2z),
    -sinpi(z)^2 * sinpi(2x) * sinpi(2y),
)

tube_distance(x, y, z) = hypot(hypot(x - 0.5, y - 0.5) - 0.25, z - 0.5)

function simulate(::Type{T}; n, steps, per_cell = 16, radius = T(0.07)) where {T}
    @assert iseven(steps)
    h = inv(T(n))
    vertices = range(zero(T), one(T); length = n + 1)
    extended = range(-h / 2, one(T) + h / 2; length = n + 2)
    grids = ntuple(d -> ntuple(i -> i == d ? vertices : extended, 3), 3)
    # Particles fill the whole cube, so that every grid vertex has support. Their random
    # placement matters: the strain collapses a regular lattice into sheets with gaps.
    particles = init_particles(JustPIC.CPU, per_cell, 4per_cell, 0, grids...)
    velocity = ntuple(3) do d
        T[deformation_velocity(x, y, z)[d] for x in grids[d][1], y in grids[d][2], z in grids[d][3]]
    end
    working_velocity = map(similar, velocity)

    # Each particle carries its material flag, the cosine and sine of its initial
    # azimuth (the angle itself cannot be averaged across ±π), and its start position.
    # The cosine and sine are zero outside the material, so only the material sets the
    # azimuth reconstructed on the grid.
    material, cosine, sine = init_cell_arrays(particles, Val(3))
    origin = map(copy, particles.coords)
    x, y, z = map(c -> c.data, origin)
    distance = @. sqrt((hypot(x - T(0.5), y - T(0.5)) - T(0.25))^2 + (z - T(0.5))^2)
    azimuth = @. atan(y - T(0.5), x - T(0.5))
    material.data .= distance .< radius
    cosine.data .= material.data .* cos.(azimuth)
    sine.data .= material.data .* sin.(azimuth)
    carried = (material, cosine, sine, origin...)

    count₀ = count(particles.index.data)
    buffer = zeros(T, length.(particles.xvi)...)
    function to_grid(values)
        particle2grid!(buffer, values, particles)
        physical = buffer[2:(end - 1), 2:(end - 1), 2:(end - 1)]
        @assert all(isfinite, physical) "grid vertex without particle support"
        return physical
    end
    function snapshot()
        inside = particles.index.data .& (material.data .> T(0.5))
        return (;
            points = Point3f.((c.data[inside] for c in particles.coords)...),
            point_azimuth = Float32.(atan.(sine.data[inside], cosine.data[inside])),
            fraction = Float32.(to_grid(material)),
            grid_azimuth = Float32.(atan.(to_grid(sine), to_grid(cosine))),
        )
    end

    snapshots = [snapshot()]
    duration = T(2)
    for step in 1:steps
        amplitude = cos(T(pi) * (T(step) - T(0.5)) / steps)
        foreach((w, v) -> w .= amplitude .* v, working_velocity, velocity)
        advection!(particles, RungeKutta4(), working_velocity, duration / steps)
        move_particles!(particles, carried)
        step in (steps ÷ 2, steps) && push!(snapshots, snapshot())
    end

    active = particles.index.data
    @assert count(active) == count₀ "particles were lost"
    return_error = maximum(sqrt.(sum((particles.coords[d].data[active] .- origin[d].data[active]) .^ 2 for d in 1:3)))
    grid_error = maximum(abs, snapshots[3].fraction .- snapshots[1].fraction)
    @assert return_error < 0.002 "particles did not return to their start"
    return (; snapshots, n, steps, per_cell, count = count₀, return_error, grid_error)
end

# Plotted part of the unit cube; it contains every particle of the material.
const VIEW = ((0.16, 0.84), (0.16, 0.84), (0.25, 0.75))
const DARK = (; background = RGBf(0.035, 0.045, 0.075), ink = RGBf(0.93, 0.94, 0.96), muted = RGBf(0.62, 0.67, 0.75))
const LIGHT = (; background = RGBf(1, 1, 1), ink = RGBf(0.1, 0.11, 0.14), muted = RGBf(0.36, 0.4, 0.47))

function stage!(position, theme)
    ax = GLMakie.Axis3(
        position; aspect = Tuple(last.(VIEW) .- first.(VIEW)), azimuth = 1.7pi, elevation = 0.17pi, perspectiveness = 0.35,
        viewmode = :fitzoom, protrusions = 0, backgroundcolor = theme.background
    )
    GLMakie.hidedecorations!(ax)
    GLMakie.hidespines!(ax)
    GLMakie.Makie.set_ambient_light!(ax.scene, RGBf(0.36, 0.37, 0.42))
    GLMakie.Makie.set_lights!(
        ax.scene, [
            GLMakie.DirectionalLight(RGBf(1.0, 0.96, 0.9), Vec3f(-0.5, 0.6, -1)),
            GLMakie.DirectionalLight(RGBf(0.3, 0.38, 0.55), Vec3f(0.8, 0.5, 0.4)),
        ]
    )
    ax.scene.ssao.radius[] = 0.03
    ax.scene.ssao.bias[] = 0.002
    ax.scene.ssao.blur[] = 3
    box = [Point3f(corner) for corner in Iterators.product(VIEW...)]
    edges = [(box[i], box[j]) for i in 1:8 for j in (i + 1):8 if count(!=(0), box[i] - box[j]) == 1]
    GLMakie.linesegments!(ax, edges; color = (theme.muted, 0.35), linewidth = 1.2, transparency = true)
    GLMakie.limits!(ax, VIEW...)
    return ax
end

# Path of length `arc` through the flow at t = 0, centered on the seed, as points spaced
# evenly along it.
function flow_path(seed; arc, points = 121)
    ds = Float32(arc / (points - 1))
    direction(p) = (v = Vec3f(deformation_velocity(p...)); v / hypot(v...))
    march(sign) = accumulate(1:(points ÷ 2); init = Point3f(seed)) do p, _
        middle = p + sign * ds / 2 * direction(p)
        p + sign * ds * direction(middle)
    end
    return vcat(reverse(march(-1)), [Point3f(seed)], march(1))
end

# Trails that fade in toward an arrowhead. Skipped are paths that touch the ring, cross its
# hole, leave the view, or crowd an earlier path.
function streamlines!(ax, theme)
    (; r, g, b) = theme.muted
    visible(p) = tube_distance(p...) > 0.085 && hypot(p[1] - 0.5, p[2] - 0.5) > 0.17 &&
        all(first.(VIEW) .< Tuple(p) .< last.(VIEW))
    drawn = Point3f[]
    for seed in Iterators.product(0.2:0.1:0.8, 0.2:0.1:0.8, (0.32, 0.38, 0.62, 0.68))
        hypot(deformation_velocity(seed...)...) > 0.35 || continue
        path = flow_path(seed; arc = 0.26)
        all(visible, path) || continue
        any(hypot((p - q)...) < 0.075 for p in path, q in drawn) && continue
        append!(drawn, path)
        fade = range(0, 1; length = length(path))
        GLMakie.lines!(ax, path; color = [RGBAf(r, g, b, f) for f in fade], linewidth = 0.6 .+ 2.2 .* fade, transparency = true)
        GLMakie.meshscatter!(
            ax, path[end]; marker = GLMakie.Makie.Cone(Point3f(0), Point3f(0, 0, 1), 0.36f0),
            rotation = path[end] - path[end - 1], markersize = 0.028, color = theme.muted
        )
    end
    return nothing
end

function compose(result, theme; colormap = :romaO)
    GLMakie.activate!(; ssao = true, fxaa = true)
    fig = GLMakie.Figure(; size = (1400, 900), figure_padding = (16, 16, 16, 20), backgroundcolor = theme.background)
    shared = (;
        colormap, colorrange = (-pi, pi), ssao = true, fxaa = true,
        diffuse = Vec3f(0.85), specular = Vec3f(0.35), shininess = 32.0f0,
    )
    h = 1 / result.n
    @assert all(s -> all(p -> all(first.(VIEW) .<= Tuple(p) .<= last.(VIEW)), s.points), result.snapshots)
    for (column, snapshot) in enumerate(result.snapshots)
        title = ("t = 0", "t = 1", "t = 2")[column]
        GLMakie.Label(fig[0, column], title; fontsize = 32, color = theme.ink, tellwidth = false)
        particles_ax = stage!(fig[1, column], theme)
        GLMakie.meshscatter!(particles_ax, snapshot.points; color = snapshot.point_azimuth, markersize = 0.0048, shared...)
        column == 1 && streamlines!(particles_ax, theme)
        grid_ax = stage!(fig[2, column], theme)
        # Cube volume is proportional to the material fraction at its vertex.
        filled = findall(>(0.02), snapshot.fraction)
        edge = 0.92f0 * Float32(h) .* cbrt.(snapshot.fraction[filled])
        vertices = [Point3f((Tuple(I) .- 1) .* h) for I in filled]
        GLMakie.meshscatter!(
            grid_ax, vertices; color = snapshot.grid_azimuth[filled],
            marker = Rect3f(Point3f(-0.5), Vec3f(1)), markersize = Vec3f.(edge), shared...
        )
    end
    GLMakie.Label(fig[1, 0], "Particles"; rotation = pi / 2, fontsize = 32, font = :bold, color = theme.ink, tellheight = false)
    GLMakie.Label(fig[2, 0], "Grid"; rotation = pi / 2, fontsize = 32, font = :bold, color = theme.ink, tellheight = false)
    GLMakie.Colorbar(
        fig[3, 1:3]; colormap, limits = (-pi, pi), vertical = false, flipaxis = false, height = 14, tellwidth = false,
        width = GLMakie.Relative(0.42), label = "Starting angle around the ring", labelsize = 24, ticklabelsize = 22,
        labelcolor = theme.ink, ticklabelcolor = theme.ink, tickcolor = theme.muted, spinewidth = 0,
        ticks = ([-pi, 0, pi], ["−π", "0", "π"])
    )
    GLMakie.colgap!(fig.layout, 0)
    GLMakie.rowgap!(fig.layout, 0)
    GLMakie.rowgap!(fig.layout, 2, 12)
    return fig
end

# The copy is required: GLMakie can reuse the returned buffer for the next render.
render(result, theme; px_per_unit) = RGBf.(GLMakie.Makie.colorbuffer(compose(result, theme); px_per_unit))

# GLMakie renders opaque images. The same scene over white and over black gives the
# opacity of every pixel, because only the background differs between the two.
function transparent(over_white, over_black)
    return map(over_white, over_black) do w, b
        alpha = clamp(1 - ((w.r - b.r) + (w.g - b.g) + (w.b - b.b)) / 3, 0, 1)
        # White, so that software that ignores opacity shows a white background.
        alpha < 1 / 255 && return RGBAf(1, 1, 1, 0)
        return RGBAf((clamp(c / alpha, 0, 1) for c in (b.r, b.g, b.b))..., alpha)
    end
end

function draw(result; px_per_unit = 3)
    GLMakie.FileIO.save(joinpath(OUTPUT, "particle_grid.png"), render(result, DARK; px_per_unit))
    over_white = render(result, LIGHT; px_per_unit)
    over_black = render(result, merge(LIGHT, (; background = RGBf(0, 0, 0))); px_per_unit)
    image = transparent(over_white, over_black)
    @assert image[1, 1] == RGBAf(1, 1, 1, 0) "background is not transparent"
    GLMakie.FileIO.save(joinpath(OUTPUT, "particle_grid_transparent.png"), image)
    return nothing
end

function main(args)
    if args == ["--render-only"]
        return draw(load(DATA, "result"))
    end
    isempty(args) || error("Usage: particle_grid_figure.jl [--render-only]")
    single = simulate(Float32; n = 16, steps = 240)
    result = simulate(Float64; n = 64, steps = 480)
    jldsave(DATA; result)
    summary(r) = Dict(
        "cells_per_axis" => r.n, "steps" => r.steps, "particles_per_cell" => r.per_cell, "particles" => r.count,
        "material_particles" => length(r.snapshots[1].points),
        "max_particle_return_error" => r.return_error, "max_grid_fraction_return_error" => r.grid_error
    )
    metadata = Dict(
        "backend" => "CPU", "julia_version" => string(VERSION), "justpic_version" => string(pkgversion(JustPIC)),
        "git_revision" => readchomp(`git -C $(@__DIR__) rev-parse HEAD`),
        "float64_plotted" => summary(result), "float32_check" => summary(single)
    )
    open(io -> TOML.print(io, metadata; sorted = true), joinpath(OUTPUT, "particle_grid_validation.toml"), "w")
    return draw(result)
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
