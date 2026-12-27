using Statistics

"""
    compute_topography_vertex!(chain::MarkerChain)

Interpolate the marker-chain geometry back to the vertex-based topography array
`chain.h_vertices`.

This is typically called after marker advection or resampling.
"""
function compute_topography_vertex!(chain::MarkerChain)
    (; coords, index, cell_vertices, h_vertices) = chain
    chain_x, chain_y = coords

    launch!(
        ka_backend(h_vertices), _compute_h_vertex!, length(cell_vertices),
        h_vertices, chain_x, chain_y, cell_vertices, index
    )

    return nothing
end

@kernel function _compute_h_vertex!(
        h_vertices, chain_x, chain_y, cell_vertices, index
    )
    ivertex = @index(Global)
    _compute_h_vertex_kernel!(
        h_vertices, chain_x, chain_y, cell_vertices, index, ivertex
    )
end

function _compute_h_vertex_kernel!(
        h_vertices, chain_x, chain_y, cell_vertices, index, ivertex
    )
    xcorner = cell_vertices[ivertex]
    h = zero(xcorner)
    n = 0

    for j in (ivertex - 1):ivertex
        if 0 < j < length(cell_vertices)
            h_cell, isvalid = _fit_cell_height(chain_x, chain_y, index, j, xcorner)
            h += ifelse(isvalid, h_cell, zero(h_cell))
            n += isvalid
        end
    end
    iszero(n) || (h_vertices[ivertex] = h / n)

    return nothing
end

@inline function _fit_cell_height(chain_x, chain_y, index, icell, xq)
    n = 0
    sd = zero(xq)
    sy = zero(xq)
    sdd = zero(xq)
    sdy = zero(xq)
    for ip in cellaxes(index)
        CAI.@index(index[ip, icell]) || continue
        x = CAI.@index chain_x[ip, icell]
        y = CAI.@index chain_y[ip, icell]
        d = x - xq
        n += 1
        sd += d
        sy += y
        sdd += d * d
        sdy += d * y
    end

    iszero(n) && return zero(xq), false
    dmean = sd / n
    ymean = sy / n
    denominator = sdd - sd * dmean
    slope = ifelse(iszero(denominator), zero(xq), (sdy - sd * ymean) / denominator)
    return muladd(-slope, dmean, ymean), true
end

"""
    mean_height(chain::MarkerChain)

Return the domain mean of the piecewise-linear vertex topography.
"""
function mean_height(h::AbstractVector)
    n = length(h)
    endpoints = sum(@view h[1:1]) + sum(@view h[n:n])
    return (n * mean(h) - endpoints / 2) / (n - 1)
end

mean_height(chain::MarkerChain) = mean_height(chain.h_vertices, chain.cell_vertices)

function mean_height(h, x)
    x isa AbstractRange && return mean_height(h)
    widths = @views x[2:end] .- x[1:(end - 1)]
    return sum(@views (h[1:(end - 1)] .+ h[2:end]) .* widths) / (2 * sum(widths))
end

# Both advection wrappers finish by rebuilding the markers and refreshing old state.
function finish_markerchain_step!(chain, target_mean)
    isnothing(target_mean) ||
        (chain.h_vertices .-= _global_mean_height(chain.halo, chain.h_vertices, chain.cell_vertices) - target_mean)
    reconstruct_chain_from_vertices!(chain)
    foreach((dst, src) -> copyto!(dst.data, src.data), chain.coords0, chain.coords)
    copyto!(chain.h_vertices0, chain.h_vertices)
    return nothing
end

######################################

"""
    reconstruct_chain_from_vertices!(chain::MarkerChain)

Rebuild the markers of each column by evenly distributing them along the straight segment
joining the two bounding `h_vertices`.

The number of markers per column is preserved (empty slots are skipped, so the column need
not be contiguously packed). This is the inverse of [`compute_topography_vertex!`](@ref) and
is used after the vertex topography has been modified (e.g. by the mass-conservation step of
[`advect_markerchain!`](@ref) or the slope limiting of
[`semilagrangian_advection_markerchain!`](@ref)).
"""
function reconstruct_chain_from_vertices!(chain::MarkerChain)
    (; coords, index, cell_vertices, h_vertices) = chain
    chain_x, chain_y = coords

    launch!(
        ka_backend(index), _reconstruct_h_from_vertex!, length(index),
        h_vertices, chain_x, chain_y, cell_vertices, index
    )

    return nothing
end

@kernel function _reconstruct_h_from_vertex!(
        h_vertices, chain_x, chain_y, cell_vertices, index
    )
    ivertex = @index(Global)
    _reconstruct_h_from_vertex_kernel!(
        h_vertices, chain_x, chain_y, cell_vertices, index, ivertex
    )
end

function _reconstruct_h_from_vertex_kernel!(
        h_vertices, chain_x, chain_y, cell_vertices, index, ivertex
    )
    xcorner_left = cell_vertices[ivertex]
    xcorner_right = cell_vertices[ivertex + 1]
    lx = xcorner_right - xcorner_left
    ycorner_left = h_vertices[ivertex]
    ycorner_right = h_vertices[ivertex + 1]
    ly = ycorner_right - ycorner_left

    # count active particles; slots need not be contiguous (move_particles! can leave
    # interior holes), so skip inactive slots instead of stopping at the first one
    np = 0
    for ip in cellaxes(index)
        CAI.@index(index[ip, ivertex]) && (np += 1)
    end

    Δx = lx / (np + 1)
    Δy = ly / (np + 1)
    xp_new = xcorner_left
    yp_new = ycorner_left

    # fill cell arrays with new particle coordinates
    for ip in cellaxes(index)
        CAI.@index(index[ip, ivertex]) || continue

        xp_new += Δx
        yp_new += Δy
        CAI.@index chain_x[ip, ivertex] = xp_new
        CAI.@index chain_y[ip, ivertex] = yp_new
    end

    return nothing
end

"""
    smooth_slopes!(chain::MarkerChain, max_angle::Real; periodic_1 = false)

Smooth local slopes exceeding `max_angle` (in radians) in one pass.

Interior vertices whose left or right slope is steeper than `tan(max_angle)` are averaged
with the linear interpolant between their neighbours. This preserves straight lines on
refined grids and reduces to a 3-point average on uniform grids. This suppresses
the spurious spikes that semi-Lagrangian backtracking can introduce on a steep interface;
it is applied automatically inside [`semilagrangian_advection_markerchain!`](@ref). Chains
with fewer than three vertices are left untouched. This is not a strict slope bound.
With `periodic_1 = true` the two end vertices are one interior vertex of a surface that
repeats in x: it is smoothed with its neighbours across the seam and written to both ends.
"""
function smooth_slopes!(chain::MarkerChain, max_angle::Real; periodic_1::Bool = false)
    _check_periodic_chain(chain.halo, periodic_1)
    smooth_slopes!(chain.h_vertices, chain.cell_vertices, max_angle; periodic_1)
    # the end vertices of a rank are left unsmoothed; take them from their owners
    _update_chain_halo!(chain.halo, chain.h_vertices)
    return nothing
end

function smooth_slopes!(h_vertices, cell_vertices, max_angle::Real; periodic_1::Bool = false)
    n = length(h_vertices)

    n < 3 && return nothing  # Need at least 3 vertices for smoothing

    tan_max_angle = convert(eltype(h_vertices), tan(max_angle))

    h_smoothed = copy(h_vertices)

    launch!(
        ka_backend(h_vertices), smooth_slopes_kernel!, periodic_1 ? n - 1 : n - 2,
        h_smoothed, h_vertices, cell_vertices, tan_max_angle, periodic_1
    )

    # Copy results back
    copyto!(h_vertices, h_smoothed)
    return nothing
end

@kernel function smooth_slopes_kernel!(
        h_smoothed, h_vertices, cell_vertices, tan_max_angle, periodic
    )
    i0 = @index(Global)
    n = length(h_vertices)
    # a periodic chain also smooths vertex 1, whose left neighbour is vertex n - 1 one period back
    i = periodic ? i0 : i0 + 1
    seam = i == 1

    # Each thread handles one vertex independently
    dx_left = seam ? cell_vertices[n] - cell_vertices[n - 1] : cell_vertices[i] - cell_vertices[i - 1]
    dx_right = cell_vertices[i + 1] - cell_vertices[i]
    dh_left = h_vertices[i] - h_vertices[ifelse(seam, n - 1, i - 1)]
    dh_right = h_vertices[i + 1] - h_vertices[i]

    slope_left = abs(dh_left / dx_left)
    slope_right = abs(dh_right / dx_right)

    # If either adjacent slope is too steep, apply smoothing
    if slope_left > tan_max_angle || slope_right > tan_max_angle
        h = h_vertices[i] +
            (dx_left * dh_right - dx_right * dh_left) / (2 * (dx_left + dx_right))
        h_smoothed[i] = h
        seam && (h_smoothed[n] = h)
    end
end
