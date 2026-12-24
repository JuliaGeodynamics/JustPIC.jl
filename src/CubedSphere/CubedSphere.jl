# Particles on a cubed-sphere shell: one `Particles` container per panel, in the panel's logical coordinates.
#
# Each of the six panels of a spherical shell is the logical unit cube (s, a, b) ∈ [0, 1]³: s the radial coordinate
# (radius r₀ + s (r₁ − r₀)) and (a, b) the equiangular gnomonic coordinates of the panel. The direction of the
# panel point (a, b) is
#
#     d ∝ n + tan(α) e₁ + tan(β) e₂,   α = (2a − 1) π/4,  β = (2b − 1) π/4,
#
# with the frame (n, e₁, e₂) of the panel (`CubedSphereFrames`). The grids are uniform in (s, a, b), so all the
# panels share one particle grid, and every JustPIC routine (advection, interpolation, phase ratios, injection)
# works on each panel as it is. The velocity a panel is advected with is the logical (contravariant) velocity
# (ṡ, ȧ, ḃ), given on velocity grids that extend `halo` cells past the four panel edges (`cubedsphere_velocity_grids`):
# the caller fills that halo from the neighbouring panels. A particle that crosses a panel edge then keeps a finite
# velocity, and `move_particles!` keeps it in the boundary cell of its panel. `exchange_crossers!` moves those
# particles to the panel that contains them (the panel with the largest n·d), converting their coordinates.
#
# The exchange is a pull: each boundary cell of a panel copies, from a precomputed list of nearby boundary cells of the
# neighbouring panels, the crossing particles that land in it; then every panel deletes its crossing particles. A cell
# writes only to itself, so no atomics are needed (the counters excepted).

"""
    CubedSphereFrames(n, e1, e2)
    CubedSphereFrames(T = Float64)

The frames of the six panels of a cubed sphere: the panel centre direction `n[p]` and the directions `e1[p]`,
`e2[p]` of its logical coordinates `a` and `b`. Each is a 6-tuple of `SVector{3}`. The default frames are, in
order, the panels +x, +y, −x, −y, +z, −z:

| panel | n | e1 | e2 |
|---|---|---|---|
| 1 | +x | +y | +z |
| 2 | +y | −x | +z |
| 3 | −x | −y | +z |
| 4 | −y | +x | +z |
| 5 | +z | +x | +y |
| 6 | −z | +y | +x |
"""
struct CubedSphereFrames{T}
    n::NTuple{6, SVector{3, T}}
    e1::NTuple{6, SVector{3, T}}
    e2::NTuple{6, SVector{3, T}}
end

function CubedSphereFrames(::Type{T} = Float64) where {T}
    v(x, y, z) = SVector{3, T}(x, y, z)
    n = (v(1, 0, 0), v(0, 1, 0), v(-1, 0, 0), v(0, -1, 0), v(0, 0, 1), v(0, 0, -1))
    e1 = (v(0, 1, 0), v(-1, 0, 0), v(0, -1, 0), v(1, 0, 0), v(1, 0, 0), v(0, 1, 0))
    e2 = (v(0, 0, 1), v(0, 0, 1), v(0, 0, 1), v(0, 0, 1), v(0, 1, 0), v(1, 0, 0))
    return CubedSphereFrames{T}(n, e1, e2)
end

Base.convert(::Type{CubedSphereFrames{T}}, F::CubedSphereFrames) where {T} =
    CubedSphereFrames{T}(map(x -> SVector{3, T}(x), F.n), map(x -> SVector{3, T}(x), F.e1), map(x -> SVector{3, T}(x), F.e2))

@inline _dot3(x, y) = x[1] * y[1] + x[2] * y[2] + x[3] * y[3]

"""
    cubedsphere_direction(frames, p, a, b) -> SVector{3}

Unit direction of the point with logical coordinates `(a, b)` of panel `p` (any `a`, `b` with |2a − 1|, |2b − 1| < 2).
"""
@inline function cubedsphere_direction(F::CubedSphereFrames, p::Integer, a::T, b::T) where {T}
    q = T(π) / 4
    t1 = tan((2 * a - 1) * q)
    t2 = tan((2 * b - 1) * q)
    d = F.n[p] + t1 * F.e1[p] + t2 * F.e2[p]
    return d / sqrt(d[1] * d[1] + d[2] * d[2] + d[3] * d[3])
end

"""
    cubedsphere_locate(frames, d) -> (p, a, b)

The panel `p` that contains the direction `d` (the largest n[p] ⋅ d, the first panel on a tie) and the logical
coordinates `(a, b)` ∈ [0, 1]² of `d` on it. `d` need not be normalised.
"""
@inline function cubedsphere_locate(F::CubedSphereFrames, d::SVector{3, T}) where {T}
    p = 1
    c = _dot3(F.n[1], d)
    for k in 2:6
        ck = _dot3(F.n[k], d)
        if ck > c
            c = ck
            p = k
        end
    end
    q = T(π) / 2
    a = atan(_dot3(F.e1[p], d) / c) / q + T(0.5)
    b = atan(_dot3(F.e2[p], d) / c) / q + T(0.5)
    return p, clamp(a, zero(T), one(T)), clamp(b, zero(T), one(T))
end

"""
    cubedsphere_velocity_grids(nr, n; halo = 2, T = Float64) -> (grid_vs, grid_va, grid_vb)

The staggered logical velocity grids of a panel with `nr` radial cells and `n × n` angular cells: the face grids of
the velocity components ṡ, ȧ, ḃ, extended by `halo` cells past the four panel edges along a and b, and by one ghost
node along s for the tangential components (as the velocity grids of `init_particles`). The velocity arrays then
have the sizes `(nr + 1, n + 2halo, n + 2halo)`, `(nr + 2, n + 2halo + 1, n + 2halo)` and
`(nr + 2, n + 2halo, n + 2halo + 1)`.
"""
function cubedsphere_velocity_grids(nr::Integer, n::Integer; halo::Integer = 2, T = Float64)
    halo >= 1 || throw(ArgumentError("`halo` must be at least 1, got $halo"))
    ds, da = one(T) / nr, one(T) / n
    sv = LinRange(zero(T), one(T), nr + 1)
    sc = LinRange(-ds / 2, 1 + ds / 2, nr + 2)
    av = LinRange(-halo * da, 1 + halo * da, n + 2halo + 1)
    ac = LinRange(-halo * da + da / 2, 1 + halo * da - da / 2, n + 2halo)
    return (sv, ac, ac), (sc, av, ac), (sc, ac, av)
end

# the grids of the particle cells of a panel (the velocity grids of `init_particles` without the halo)
function _panel_velocity_grids(nr, n, T)
    ds, da = one(T) / nr, one(T) / n
    sv = LinRange(zero(T), one(T), nr + 1)
    sc = LinRange(-ds / 2, 1 + ds / 2, nr + 2)
    av = LinRange(zero(T), one(T), n + 1)
    ac = LinRange(-da / 2, 1 + da / 2, n + 2)
    return (sv, ac, ac), (sc, av, ac), (sc, ac, av)
end

# `particles` with other velocity grids (the particle grids, coordinates and storage are kept)
function _with_velocity_grids(particles::Particles{B}, backend, xi_vel_cpu) where {B}
    xi_vel, _, _, di_vel, _ = staggered_grids(backend, xi_vel_cpu)
    di = (; center = particles.di.center, vertex = particles.di.vertex, velocity = di_vel.velocity)
    return Particles(
        B, particles.coords, particles.index, particles.nxcell, particles.max_xcell, particles.min_xcell,
        particles.np, di, inverse_spacing(di), particles.xci, particles.xvi, xi_vel,
    )
end

"""
    CubedSphereParticles

Particles of a cubed-sphere shell: `panels`, a 6-tuple of `Particles` (one per panel, logical coordinates
(s, a, b) ∈ [0, 1]³), the panel `frames`, the grid size (`nr` radial cells, `n × n` cells per panel), the velocity
`halo`, and the exchange lists of `exchange_crossers!`. Build it with [`init_cubedsphere_particles`](@ref).
"""
struct CubedSphereParticles{P, F, L, C}
    panels::NTuple{6, P}
    frames::F
    nr::Int
    n::Int
    halo::Int
    links::L       # (q, p, dest, src): boundary cells of panel q and the boundary cells of panel p near each
    border::C      # boundary cells of a panel (2 × nb, angular cell indices)
end

"""
    init_cubedsphere_particles(backend, nxcell, max_xcell, min_xcell, nr, n; halo = 2, frames = CubedSphereFrames(), T = Float64)

Particles on the six panels of a cubed-sphere shell with `nr` radial cells and `n × n` angular cells per panel, in
logical coordinates (s, a, b) ∈ [0, 1]³ (see the module notes). `nxcell`, `max_xcell`, `min_xcell` as in
[`init_particles`](@ref). Each panel's velocity grids are `cubedsphere_velocity_grids(nr, n; halo, T)`, so the
public `advection!(panel, method, V, dt)` takes the velocity components on those grids. `T`: the precision of the
coordinates (`Float32` on Metal).

The time step of an advection must keep every particle within one cell of its parent cell (CFL ≤ 1), and within
the halo.
"""
function init_cubedsphere_particles(
        backend, nxcell, max_xcell, min_xcell, nr::Integer, n::Integer;
        halo::Integer = 2, frames::CubedSphereFrames = CubedSphereFrames(), T = Float64,
    )
    n >= 2 || throw(ArgumentError("`n` must be at least 2, got $n"))
    frames = convert(CubedSphereFrames{T}, frames)
    grids = _panel_velocity_grids(nr, n, T)
    vgrids = cubedsphere_velocity_grids(nr, n; halo, T)
    panels = ntuple(
        _ -> _with_velocity_grids(init_particles(backend, nxcell, max_xcell, min_xcell, grids...), backend, vgrids),
        Val(6),
    )
    border, links = _cubedsphere_links(frames, n)
    dev(x) = TA(backend)(x)
    links = map(l -> (l[1], l[2], dev(l[3]), dev(l[4])), links)
    return CubedSphereParticles(panels, frames, Int(nr), Int(n), Int(halo), links, dev(border))
end

# The boundary cells (j, k) of a panel (the cells next to an edge) and, for each ordered pair of edge-adjacent
# panels (q, p), the boundary cells of p whose centre is within 3 cells (in angle) of each boundary cell of q: a
# particle that leaves p by less than one cell lies in one of those. Host computation, Float64.
function _cubedsphere_links(frames, n)
    F = convert(CubedSphereFrames{Float64}, frames)
    border = [(j, k) for k in 1:n for j in 1:n if j == 1 || j == n || k == 1 || k == n]
    centre(p, j, k) = cubedsphere_direction(F, p, (j - 0.5) / n, (k - 0.5) / n)
    dirs = [[centre(p, j, k) for (j, k) in border] for p in 1:6]
    R = 3 * (π / 2) / n
    links = []
    for q in 1:6, p in 1:6
        p == q && continue
        lists = [
            [Int32.(border[s]) for s in eachindex(border) if acos(clamp(_dot3(dirs[q][e], dirs[p][s]), -1.0, 1.0)) < R]
                for e in eachindex(border)
        ]
        any(!isempty, lists) || continue                  # the opposite panel
        dest = [e for e in eachindex(border) if !isempty(lists[e])]
        K = maximum(length, lists)
        d = zeros(Int32, 2, length(dest))
        s = zeros(Int32, 2, K, length(dest))
        for (c, e) in enumerate(dest)
            d[:, c] .= border[e]
            for (m, js) in enumerate(lists[e])
                s[:, m, c] .= js
            end
        end
        push!(links, (q, p, d, s))
    end
    b = zeros(Int32, 2, length(border))
    for (c, jk) in enumerate(border)
        b[:, c] .= jk
    end
    return b, Tuple(links)
end

# cell (1 … n) of a logical coordinate x ∈ [0, 1]
@inline _cs_cell(x::T, n) where {T} = clamp(unsafe_trunc(Int, x * n) + 1, 1, n)

# Panel q pulls, into its boundary cell (i, dest[:, e]) (radial cell i), the crossing particles of the listed boundary
# cells of panel p that land in it, converting their coordinates. `counters[1]`: particles moved, `counters[2]`:
# particles dropped because the cell was full.
@kernel function cubedsphere_pull_kernel!(
        coords_q, index_q, args_q, coords_p, index_p, args_p, dest, src, frames, q, p, n, counters,
    )
    e, i = @index(Global, NTuple)
    D = (i + 1, Int(dest[1, e]) + 1, Int(dest[2, e]) + 1)
    nslots = lastindex(cellaxes(index_q))
    free = 0
    moved = dropped = 0
    for m in axes(src, 2)
        js = Int(src[1, m, e])
        iszero(js) && break
        S = (i + 1, js + 1, Int(src[2, m, e]) + 1)
        for ip in cellaxes(index_p)
            doskip(index_p, ip, S...) && continue
            pc = cache_particle(coords_p, ip, S)
            d = cubedsphere_direction(frames, p, pc[2], pc[3])
            qq, a, b = cubedsphere_locate(frames, d)
            (qq == q && _cs_cell(a, n) == D[2] - 1 && _cs_cell(b, n) == D[3] - 1) || continue
            free = next_free_slot(index_q, free, D)
            if free > nslots
                dropped += 1
                continue
            end
            CAI.@index index_q[free, D...] = true
            fill_particle!(coords_q, (pc[1], a, b), free, D)
            fill_particle!(args_q, cache_args(args_p, ip, S), free, D)
            moved += 1
        end
    end
    iszero(moved) || KernelAbstractions.@atomic counters[1] += convert(eltype(counters), moved)
    iszero(dropped) || KernelAbstractions.@atomic counters[2] += convert(eltype(counters), dropped)
end

# Panel p deletes its particles that lie in another panel. `counters[3]`: particles deleted.
@kernel function cubedsphere_clear_kernel!(coords, index, args, border, frames, p, counters)
    e, i = @index(Global, NTuple)
    I = (i + 1, Int(border[1, e]) + 1, Int(border[2, e]) + 1)
    removed = 0
    for ip in cellaxes(index)
        doskip(index, ip, I...) && continue
        pc = cache_particle(coords, ip, I)
        qq, _, _ = cubedsphere_locate(frames, cubedsphere_direction(frames, p, pc[2], pc[3]))
        qq == p && continue
        CAI.@index index[ip, I...] = false
        empty_particle!(coords, ip, I)
        empty_particle!(args, ip, I)
        removed += 1
    end
    iszero(removed) || KernelAbstractions.@atomic counters[3] += convert(eltype(counters), removed)
end

"""
    exchange_crossers!(cs::CubedSphereParticles, args) -> (; crossed, moved, dropped)

Move the particles that left their panel (after `advection!` and `move_particles!` on every panel) to the panel
that contains them, with their fields `args`: a 6-tuple, `args[p]` the tuple of particle fields of panel `p` (as in
`move_particles!`). Returns the number of particles that crossed a panel edge, the number moved, and the number
dropped because their new cell was full. A crossing particle neither moved nor dropped was not found by the exchange
lists (it moved by more than one cell); `crossed == moved + dropped` otherwise.
"""
function exchange_crossers!(cs::CubedSphereParticles, args::NTuple{6, Any})
    backend = ka_backend(cs.panels[1])
    counters = KernelAbstractions.zeros(backend, Int32, 3)
    for (q, p, dest, src) in cs.links
        Pq, Pp = cs.panels[q], cs.panels[p]
        launch!(
            backend, cubedsphere_pull_kernel!, (size(dest, 2), cs.nr),
            Pq.coords, Pq.index, args[q], Pp.coords, Pp.index, args[p], dest, src, cs.frames, q, p, cs.n, counters,
        )
    end
    for p in 1:6
        Pp = cs.panels[p]
        launch!(
            backend, cubedsphere_clear_kernel!, (size(cs.border, 2), cs.nr),
            Pp.coords, Pp.index, args[p], cs.border, cs.frames, p, counters,
        )
    end
    c = Array(counters)
    return (; crossed = Int(c[3]), moved = Int(c[1]), dropped = Int(c[2]))
end
