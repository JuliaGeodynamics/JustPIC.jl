# Multi-rank MPI test for `update_cell_halo!` on HaloGrids grids.
#
# Not part of the default `runtests()`; launch explicitly with, e.g.:
#
#     using MPI; run(`$(mpiexec()) -n 4 $(Base.julia_cmd()) --project=. test/test_cell_halo_mpi.jl`)
#
# Fills each rank's particle-style CellArray (size nx + 2, neighbours share
# `JustPIC.PARTICLE_HALO_OVERLAP` lines) with a function of the global cell index
# and checks that after the exchange every halo line holds the neighbour's value
# while all other lines are untouched.

using MPI, HaloGrids, JustPIC, CellArrays, StaticArrays, Test

MPI.Initialized() || MPI.Init()
const overlap = JustPIC.PARTICLE_HALO_OVERLAP

function check_decomposition(dims_request, periods, nx)
    N = length(dims_request)
    topo = HaloGrids.topology(dims_request; periods)
    ni = ntuple(_ -> nx + 2, N)
    halo = HaloGrids.grid(topo, ni)
    ng = ntuple(d -> topo.dims[d] * (ni[d] - overlap) + (periods[d] ? 0 : overlap), N)

    # global index of local line i along d; periodic runs wrap into 1:ng
    gidx(d, i) = begin
        ig = topo.coords[d] * (ni[d] - overlap) + i - (periods[d] ? overlap ÷ 2 : 0)
        periods[d] ? mod1(ig, ng[d]) : ig
    end
    value(I) = sum(((d, i),) -> gidx(d, i) * 10^(d - 1) * 1000.0, enumerate(I))

    A = CellArrays.CPUCellArray{SVector{2, Float64}, 1}(undef, ni)
    B = CellArrays.CPUCellArray{SVector{2, Bool}, 1}(undef, ni)
    fill!(A.data, -1.0)
    fill!(B.data, false)
    expected = Array{Float64}(undef, ni...)
    for I in CartesianIndices(ni)
        v = value(Tuple(I))
        expected[I] = v
        A[I] = SVector(v, 2v)
        B[I] = SVector(isodd(round(Int, v)), true)
    end
    # Halo lines (half the overlap on each side) hold garbage before the exchange
    hw = overlap ÷ 2
    for d in 1:N, side in (1:hw, (ni[d] - hw + 1):ni[d])
        for I in CartesianIndices(ntuple(k -> k == d ? side : (1:ni[k]), N))
            A[I] = SVector(NaN, NaN)
            B[I] = SVector(false, false)
        end
    end
    update_cell_halo!(halo, A, B)

    # Cells with a neighbour in direction d are exchanged; on a physical (non-periodic)
    # boundary the halo line keeps its pre-exchange value.
    ok = true
    for I in CartesianIndices(ni)
        on_physical_halo = any(1:N) do d
            has_lo = topo.coords[d] > 0 || periods[d]
            has_hi = topo.coords[d] < topo.dims[d] - 1 || periods[d]
            (I[d] ≤ hw && !has_lo) || (I[d] > ni[d] - hw && !has_hi)
        end
        on_physical_halo && continue
        a = A[I]
        ok &= a[1] == expected[I] && a[2] == 2 * expected[I]
        ok &= B[I][1] == isodd(round(Int, expected[I])) && B[I][2]
    end
    return ok
end

@testset "update_cell_halo! MPI ($(MPI.Comm_size(MPI.COMM_WORLD)) ranks)" begin
    for periods in ((false, false), (true, true), (true, false))
        @test check_decomposition((0, 0), periods, 6)
    end
    for periods in ((false, false, false), (true, true, true))
        @test check_decomposition((0, 0, 0), periods, 5)
    end
end
