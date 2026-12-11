# KernelAbstractions launch + allocation helpers.
#
# This is the compatibility layer that lets JustPIC kernels be written once with
# `@kernel` and launched on any backend. It replaces the old backend-global
# launcher and allocation machinery:
#
#   * `ka_backend(x)`      -> the KernelAbstractions backend of an array/container
#   * `launch!(...)`       -> synchronous kernel launch
#   * `cell_array(be, ...)`-> backend-aware `CellArray` allocation
#
# The GPU backends add methods for `ka_backend` / `undef_cell_array` in their
# package extensions; everything else here is backend-agnostic.

# Imported unqualified (not `using`) so KernelAbstractions' `@index` export does
# not clash with CellArraysIndexing's `@index`, which the kernels rely on.
import KernelAbstractions

# ---------------------------------------------------------------------------
# Backend accessors
# ---------------------------------------------------------------------------

"""
    ka_backend(x)

Return the KernelAbstractions backend instance (for example `CPU()`) that stores `x`:
an array, a `CellArray`, or a `Particles`, `MarkerChain`, `PassiveMarkers`, or
`PhaseRatios` container.
"""
@inline ka_backend(A::AbstractArray) = KernelAbstractions.get_backend(A)
@inline ka_backend(A::CellArray) = KernelAbstractions.get_backend(A.data)
@inline ka_backend(p::Particles) = KernelAbstractions.get_backend(p.index.data)
@inline ka_backend(p::MarkerChain) = KernelAbstractions.get_backend(p.index.data)
@inline ka_backend(p::PassiveMarkers) = KernelAbstractions.get_backend(p.coords[1])
@inline ka_backend(p::JustPIC.PhaseRatios) = KernelAbstractions.get_backend(p.center.data)

# ---------------------------------------------------------------------------
# GPU-safe coordinate ranges
# ---------------------------------------------------------------------------

# Base's `LinRange` and `TwicePrecision`-backed ranges (`range(a, b, len)`,
# `a:s:b`) index through `Float64` internally (`Base.lerpi`, `TwicePrecision`
# arithmetic). GPUs without `Float64` support (Metal) cannot compile that, even
# for an otherwise-`Float32` range. `recast_grid` rebuilds a uniform coordinate
# range as a plain `StepRangeLen{T,T,T}`, which indexes purely in `T`.
#
# This is applied where a grid range is passed *directly* into a kernel (marker
# chains, passive markers). It is a no-op on the `Float64` CPU/CUDA/AMDGPU path
# (`T === Float64`) so those backends keep their exact grid values.
#
# Array grids carry no `TwicePrecision` machinery, but they must still reach the
# kernel in `T`: an `eltype` that disagrees with the field being computed widens
# the whole kernel to the coordinates' precision, which a `Float64`-less GPU
# cannot compile. They are converted only on a mismatch, so the common path
# returns the caller's own array and allocates nothing.
@inline recast_grid(x, ::Type{T}) where {T} = x
@inline recast_grid(x::Tuple, ::Type{T}) where {T} = map(g -> recast_grid(g, T), x)
@inline function recast_grid(x::AbstractArray, ::Type{T}) where {T}
    eltype(x) === T && return x
    return T.(x)
end
@inline function recast_grid(x::AbstractRange, ::Type{T}) where {T}
    T === Float64 && return x
    return StepRangeLen(convert(T, first(x)), convert(T, step(x)), length(x))
end

# Counterpart of `backend_grid` for the constructors that receive the backend as a type
# parameter rather than as a `ka_backend` instance. A refined (non-range) grid is indexed
# directly inside kernels, so it has to live on the device.
@inline device_grid(::Type{B}, x::AbstractRange, ::Type{T}) where {B, T} = recast_grid(x, T)
@inline function device_grid(::Type{B}, x::AbstractVector, ::Type{T}) where {B, T}
    A = TA(B)
    x isa A && eltype(x) === T && return x
    return A{T}(x)
end

@inline backend_grid(::Any, x, ::Type{T}) where {T} = convert(T, x)
@inline backend_grid(backend, x::Tuple, ::Type{T}) where {T} = map(g -> backend_grid(backend, g, T), x)
@inline backend_grid(::Any, x::AbstractRange, ::Type{T}) where {T} = recast_grid(x, T)
@inline function backend_grid(backend, x::AbstractArray, ::Type{T}) where {T}
    ka_backend(x) === backend && eltype(x) === T && return x
    return TA(typeof(backend)){T}(x)
end

# ---------------------------------------------------------------------------
# Kernel launch
# ---------------------------------------------------------------------------

"""
    launch!(backend, kernel!, ndrange, args...; workgroupsize = nothing)

Instantiate and run KernelAbstractions `kernel!` on `backend` over `ndrange`,
then block until it completes. A `workgroupsize` tuple fixes the work-group
shape; `nothing` lets the backend choose.

The trailing `synchronize` keeps the package's historical synchronous launch
semantics: host reads, MPI halo exchanges and injection/cleanup all assume the
previous kernel has finished. A later optimization pass may drop per-launch
synchronization in favor of synchronizing only before host access.
"""
@inline function launch!(backend, kernel!::F, ndrange, args::Vararg{Any, N}; workgroupsize = nothing) where {F, N}
    kernel = isnothing(workgroupsize) ? kernel!(backend) : kernel!(backend, workgroupsize)
    kernel(args...; ndrange = ndrange)
    KernelAbstractions.synchronize(backend)
    return nothing
end

# ---------------------------------------------------------------------------
# CellArray allocation
# ---------------------------------------------------------------------------

# Uninitialized `CellArray` of cell-type `T` on `backend`, using the
# backend-appropriate block length (1 == array-of-struct on the CPU,
# 0 == struct-of-array on the GPU). GPU backends define their own methods.
@inline function undef_cell_array(
        ::Type{CPU}, ::Type{T}, ni::NTuple{N, <:Integer}
    ) where {T, N}
    return CPUCellArray{T, 1}(undef, ni)
end

"""
    cell_array(backend, x, ncells::NTuple, ni::NTuple)
    cell_array(x, ncells::NTuple, ni::NTuple)

Allocate a `CellArray` on `backend` (a KernelAbstractions backend type such as
`CPU`), with `ncells` entries per grid cell over a grid of size `ni`, and fill
every entry with `x`.

The backend form is the preferred allocation path for particle storage and
phase-ratio arrays. The backend-less form allocates on `CPU`.

# Examples
```julia
index = cell_array(CPU, false, (24,), (64, 64))
field = cell_array(CPU, 0.0, (3,), (64, 64))
```
"""
@inline function cell_array(
        backend::Type{<:Backend}, x::T, ncells::NTuple{Nc, <:Integer}, ni::NTuple{Nd, <:Integer}
    ) where {T, Nc, Nd}
    celltype = SArray{Tuple{ncells...}, T, Nc, prod(ncells)}
    A = undef_cell_array(backend, celltype, ni)
    fill!(A.data, x)
    return A
end

@inline function cell_array(x::T, ncells::NTuple{Nc, <:Integer}, ni::NTuple{Nd, <:Integer}) where {T, Nc, Nd}
    return cell_array(CPU, x, ncells, ni)
end
