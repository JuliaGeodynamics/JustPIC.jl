"""
    resample!(chain::MarkerChain)

Resample the markers within each chain cell when the chain becomes too sparse or
too distorted.

This keeps the marker spacing reasonably regular, which improves interpolation
quality and the stability of subsequent marker-chain operations.
"""
function resample!(chain::MarkerChain)
    (; coords, index, cell_vertices, h_vertices, min_xcell, max_xcell) = chain
    nx = length(index)

    # sort marker chain
    sort_chain!(chain)
    # Snapshot reads so neighboring cells never observe coordinates being overwritten.
    coords_read = map(copy, coords)

    # call kernel
    launch!(
        ka_backend(index), resample_kernel!, nx,
        coords, coords_read, cell_vertices, h_vertices, index, min_xcell, max_xcell
    )
    return nothing
end

@kernel function resample_kernel!(
        coords, coords_read, cell_vertices, h_vertices, index, min_xcell, max_xcell
    )
    i = @index(Global)
    resample_cell!(
        coords, coords_read, cell_vertices, h_vertices, index, min_xcell, max_xcell, i
    )
end

function resample_cell!(
        coords::NTuple{2, T}, coords_read, cell_vertices, h_vertices, index,
        min_xcell, max_xcell, I
    ) where {T}

    # cell particles coordinates
    index_I = @cell index[I]
    px, py = coords[1], coords[2]
    px_read, py_read = coords_read
    x_cell = @cell px_read[I]
    y_cell = @cell py_read[I]

    # lower-left corner of the cell
    cell_vertex = cell_vertices[I]
    dx_cells = cell_width(cell_vertices, I)
    # number of p`articles in the cell
    np = count(index_I)
    # dx of the new chain
    dx_chain = dx_cells / (np + 1)
    # resample the cell if the number of particles is
    # less than min_xcell or it is too distorted
    do_resampling = (np < min_xcell) || isdistorded(x_cell, dx_chain)

    np_new = max(min_xcell, np)
    dx_chain = dx_cells / (np_new + 1)
    if do_resampling
        # fill index array
        for ip in 1:np_new
            # x query point
            xq = cell_vertex + dx_chain * ip
            # interpolated y coordinated
            yq = if np < 2
                _interp1D(
                    xq, cell_vertices[I], cell_vertices[I + 1],
                    h_vertices[I], h_vertices[I + 1]
                )
            elseif 1 < I < length(index)
                # inner cells; an empty neighbor column gives NaN, so extrapolate from this
                # column's markers as in the first and last cells
                y = interp1D_inner(xq, x_cell, y_cell, coords_read, I)
                isnan(y) ? interp1D_extremas(xq, x_cell, y_cell) : y
            else
                # first and last cells
                interp1D_extremas(xq, x_cell, y_cell)
            end
            CAI.@index px[ip, I] = xq
            CAI.@index py[ip, I] = yq
            CAI.@index index[ip, I] = true
        end
        # fill empty memory locations
        nan = convert(eltype(eltype(px)), NaN)
        for ip in (np_new + 1):max_xcell
            CAI.@index px[ip, I] = nan
            CAI.@index py[ip, I] = nan
            CAI.@index index[ip, I] = false
        end
    end
    return nothing
end

function isdistorded(x_cell, dx_ideal)
    for ip in eachindex(x_cell)[1:(end - 1)]
        # current particle
        current_x = x_cell[ip]
        # if there is no particle in this memory location,
        # we do nothing
        isnan(current_x) && continue
        # next particle
        next_x = x_cell[ip + 1]
        # check whether next memory location holds a particle;
        # if thats the case, find the next particle
        if isnan(next_x)
            next_index = findnext(!isnan, x_cell, ip + 1)
            isnothing(next_index) && break
            next_x = x_cell[next_index]
        end
        # check if the distance between particles is greater than 2*dx_ideal
        # if so, return true so that the cell is resampled
        dx = next_x - current_x
        if dx > 2 * dx_ideal
            return true
        end
    end
    return false
end

# sort marker chain cells
function sort_chain!(chain::MarkerChain)
    (; coords, index, max_xcell) = chain
    nx = length(index)
    launch!(ka_backend(index), sort_chain_kernel!, nx, coords, index, max_xcell)
    return nothing
end

# per-cell insertion sort of the slots by x; `isless` keeps NaN (empty) slots last,
# matching the previous host-side `sortperm(...; dims = 2)` ordering
@kernel function sort_chain_kernel!(coords, index, max_xcell)
    I = @index(Global)
    px, py = coords
    for j in 2:max_xcell
        xj = CAI.@index px[j, I]
        yj = CAI.@index py[j, I]
        idxj = CAI.@index index[j, I]
        k = j - 1
        while k ≥ 1
            xk = CAI.@index px[k, I]
            isless(xj, xk) || break
            yk = CAI.@index py[k, I]
            idxk = CAI.@index index[k, I]
            CAI.@index px[k + 1, I] = xk
            CAI.@index py[k + 1, I] = yk
            CAI.@index index[k + 1, I] = idxk
            k -= 1
        end
        CAI.@index px[k + 1, I] = xj
        CAI.@index py[k + 1, I] = yj
        CAI.@index index[k + 1, I] = idxj
    end
end
