# Formal verification

This project proves exact-arithmetic properties of recursive interpolation in
[`src/Interpolations/ndlerp.jl`](../src/Interpolations/ndlerp.jl) movement
scheduling and particle accounting in [`src/Particles/move_safe.jl`](../src/Particles/move_safe.jl)
and [`src/Particles/move_pull.jl`](../src/Particles/move_pull.jl), velocity reconstruction for
advection, and phase-ratio
normalization in [`src/PhaseRatios/`](../src/PhaseRatios/).
It adds no Julia runtime dependencies. Lean and mathlib are pinned to compatible
releases; `lake-manifest.json` locks transitive dependencies.

## Run

Install [elan](https://lean-lang.org/install/manual/), then from this directory:

```sh
lake exe cache get
lake build
lake check
lake env lean --run ExportCases.lean > /tmp/lean_interpolation.tsv
diff -u ../test/fixtures/lean_interpolation.tsv /tmp/lean_interpolation.tsv
lake exe exportScheduling > /tmp/lean_scheduling.tsv
diff -u ../test/fixtures/lean_scheduling.tsv /tmp/lean_scheduling.tsv
lake exe exportPhases > /tmp/lean_phases.tsv
diff -u ../test/fixtures/lean_phases.tsv /tmp/lean_phases.tsv
lake env lean --run ExportVelocity.lean > /tmp/lean_velocity.tsv
diff -u ../test/fixtures/lean_velocity.tsv /tmp/lean_velocity.tsv
```

`lake check` replays proofs through the kernel and rejects nonstandard axioms,
including unfinished proofs. Its sandbox requires Linux and `bubblewrap`.
On macOS, use `lake build` for normal proof development; a trusted local project
can additionally be checked with `lake check --inadvisably-no-sandbox`.
CI runs the sandboxed Linux command. All proof modules are imported by the
default `JustPIC` library target.

Julia's ordinary tests do not need Lean. The existing interpolation suite
includes `test/helpers_lean_interpolation.jl`, which consumes the committed
reference cases on CPU in both precisions and on the selected GPU backend in
its configured precision. It checks both host calls and a KernelAbstractions
kernel calling the production `JustPIC.lerp`. Existing grid-to-particle tests
continue to exercise complete interpolation kernels.

The existing 2D suite includes `test/helpers_lean_scheduling.jl`, replacing its
previous coloring testset. Scheduling arithmetic is checked on the host on
every backend; the existing 2D/3D movement tests exercise kernel execution.

To run only the new checks on CPU from the repository root:

```sh
julia --project=. --startup-file=no -e 'using JustPIC, Test; import KernelAbstractions: CPU;
    const backend = CPU; const FT = Float64; include("test/helpers_lean_interpolation.jl")'
julia --project=. --startup-file=no -e 'using JustPIC, Test; include("test/helpers_lean_scheduling.jl")'
julia --project=. --startup-file=no -e 'using JustPIC, Test; import KernelAbstractions: CPU;
    const backend = CPU; const FT = Float64; include("test/helpers_lean_phases.jl")'
```

## Properties and source correspondence

`JustPIC/Interpolation.lean` proves, for any number of dimensions:

- Scalar interpolation equals `(1 - t) * a + t * b`.
- Endpoint/corner values and constant fields are reproduced.
- Affine fields are reproduced in normalized cell coordinates.
- Inside the unit cell, interpolation stays within bounds containing all corners.
- Recursive interpolation weights sum to one and are nonnegative inside the cell.

The scalar model preserves Julia's expression `t*b + (-t*a + a)` before proving
the weighted-average identity. The recursive model consumes coordinates from
highest to lowest dimension; Julia consumes `t[N]` first. Boolean vertex paths
use that same order, with `false` selecting the lower half. The exporter reverses
Julia-order coordinate lists and indexes corner values with the first Julia
coordinate varying fastest.

Coordinates are already normalized: conversion from a physical cell requires
positive cell widths. Bounds assume every normalized coordinate lies in
`[0, 1]`; affine reproduction does not require this restriction. Unsupported
particle-to-grid points producing NaN are covered by existing Julia tests,
outside this exact-arithmetic model.

## Reference cases and changes

`ExportCases.lean` evaluates the proved model over exact rationals. It exports
29 deterministic cases across 1D, 2D, and 3D: every corner, asymmetric interior
values, constants, affine fields, cancellation to zero, and extrapolation.
Julia parses the rational expectations and compares them with floating-point
results using an absolute tolerance scaled by precision, interpolation count,
and corner magnitude. This is a test tolerance, not a proved rounding bound.

When changing interpolation, review the model and corner ordering even if tests
pass. If cases change intentionally, regenerate the fixture, review its diff,
and run both proof checks and the Julia interpolation suite. CI rejects stale
fixtures by regenerating and comparing them.

## Trust boundary

These proofs certify Lean definitions, not universal equivalence with Julia.
Shared cases check agreement on selected inputs only. They do not verify IEEE
rounding or `muladd`, Julia or Lean compilation, GPU memory behavior, MPI, or
complete particle movement. Continue the existing numerical and physical validation.
No exact/conservative grid-particle round-trip property is claimed.

## Movement scheduling

`JustPIC/SchedulingModel.lean` mirrors the integer arithmetic in `ColorAxis`
and `color_cell`. The exporter imports this small model without mathlib tactics;
`JustPIC/Scheduling.lean` imports the same definitions and proves:

| Theorem | Guarantee |
| --- | --- |
| `axis_cover` | Each physical cell has a valid color/block assignment. |
| `axis_unique` | A nonzero scheduled cell cannot occur at two different assignments. |
| `axis_bounds` | Nonzero indices are valid; periodic ghost cells are excluded. |
| `axis_separation` | Distinct blocks of the same color are at least `2*jump+1` cells apart, including the periodic seam. |
| `axis_disjoint` | Two such sources cannot write to the same destination using offsets in `[-jump, jump]`. |

The proofs hold for arbitrary integer sizes with `n ≥ 1` for nonperiodic axes,
`n ≥ 3` for periodic axes (two ghost cells), and `jump ≥ 0`. Launch assignments
use colors `1:ncolors` and blocks `1:nblocks`; zero is the padding sentinel.
Periodic blocks use ceiling boundaries to tile the physical ring. When only
one block fits, same-color pair separation is vacuous.

Lean uses unbounded integers and Euclidean division. All divisions modeling
valid Julia launch assignments have nonnegative numerators and positive
denominators, so they agree with Julia's truncating `÷`. Correspondence also
assumes all intermediate arithmetic fits Julia's `Int`, including block/period
products and `2*jump+1`; no machine-integer overflow theorem is claimed.

`ExportScheduling.lean` emits 546 schedules: every `n` in `1:40`, jump in `0:6`,
and periodicity, excluding periodic axes with fewer than three cells. Julia
checks all constructor fields and every scheduled index, including zero
sentinels. It also checks exact coverage, ordinary/seam gaps, and pairwise
disjoint radius-jump write regions. CI regenerates and compares this fixture.

Per-axis separation gives the geometric condition used by Cartesian 2D/3D
sweeps: different source tuples differ along at least one separated axis.
The proofs do not establish complete kernel race freedom, atomic counter
correctness, synchronization, particle transfer, capacity-loss behavior, or
termination of `move_particles!`. The nonperiodic pull path is separate and
is not modeled here. Kernel completion/order and the enforced jump bound
remain assumptions of the geometric argument.

## Phase normalization

`JustPIC/PhaseModel.lean` mirrors `accumulate_weight`, normalization by
`support_inverse`, and `bilinear_weight` over an arbitrary ordered field.
`JustPIC/PhaseNormalization.lean` proves:

| Theorem | Guarantee |
| --- | --- |
| `bins_sum` | Binning by phase label in `1:n` preserves total weight. |
| `bins_nonneg` | Nonnegative sample weights give nonnegative per-phase totals. |
| `phase_fractions` | With positive support, fractions sum to one and lie in `[0, 1]`. |
| `spatial_weight_bounds` | Each spatial weight lies in `[0, 1]` when every axis distance is in `[0, spacing]` and spacing is positive. |

Labels outside `1:n` are dropped by both Julia and the model, so `bins_sum`
assumes valid labels. Zero support is not covered by the theorems; Julia
returns NaN, which the tests check separately. Julia computes `|a - b|` and
uses `muladd`; the model takes the distance as given and uses exact arithmetic.

`ExportPhases.lean` emits 12 cases in 2D and 3D. `test/test_validation.jl`
includes `test/helpers_lean_phases.jl`, which evaluates the production helpers
in a KernelAbstractions kernel against the fixture, and checks
`update_phase_ratios!` sums, bounds, and empty-support NaNs on every staggered
location. CI regenerates and compares this fixture.

## Particle movement accounting

`JustPIC/Movement.lean` models a grid of cells with `cap` slots each. A particle is the whole
record held by one slot, coordinates and companion fields together. Removed particles are
collected in two multisets: domain exits (`out`) and capacity losses (`full`). Every theorem holds
for any cell type, capacity, routing, and processing order.

| Theorem | Guarantee |
| --- | --- |
| `sweep_accounting` | After a colored sweep (`move_kernel!` applied to source slots in any order), stored + exits + losses = particles before. |
| `sweep_nodup` | A sweep never duplicates a particle. |
| `run_all` | The same identity after all pull rounds (`pull_particles!`). |
| `run_nodup` | Pull rounds never duplicate a particle. |
| `run_pending` | Pull rounds end with no slot pending. |
| `run` termination | The round loop terminates: each round either clears a slot or raises the level, and a level-2 round drops every waiting particle. |

The identities are equalities of multisets of particle records. They therefore imply the count
identity `count_after = count_before - exits - losses` and the absence of duplicates. A moved
record is written intact to a free slot, so companion fields stay with their coordinates. A move
writes only to a slot that `find_free_memory`/`next_free_slot` reports free, so it never
overwrites a particle. The slot type bounds the occupancy of each cell by its capacity.

Correspondence assumptions, checked by review rather than proved:

- One sweep is modeled as the colored launches executed one slot at a time. The scheduling
  proofs show that same-color cells write disjoint cells. Atomic counters and synchronization are
  outside the model.
- `route` abstracts the cell lookup (`containing_cell`, `indomain`, the `max_jump` test). `keep`
  abstracts `!drop && !settled(d)`. Accounting holds for every choice of either.
- A pull copies a particle into an empty slot of its destination. That slot already holds
  `SLOT_STAY`, because classification and clearing give every empty slot that code; the model
  writes `SLOT_STAY` explicitly.
- `busy d` stands for a nonzero `outgoing[d]`. The model clears every slot in each round; Julia
  skips cells whose `outgoing` is zero, which holds no pending code.
- `run` measures progress as a decrease in the number of pending slots. Under the empty-slot
  invariant above, this is exactly Julia's `PROGRESS` flag.

Not proved: termination of the outer sweep loop in `move_particles!`, which depends on the
geometry of `containing_cell`; the `SLOT_FAR` fallback from the pull path to the sweep; and
injection.

`test_2D.jl` checks the accounting identity on production `move_particles!` in the testset
"Particle movement accounting 2D". Dense random jumps overflow destination cells, and some
particles leave the domain. The test covers the pull path, the sweep path, and periodic
sweeps. It reads the drop count from `verbose` output and checks that surviving particles equal
`total - exits - drops`, with no duplicated, misplaced, or corrupted record. There is no
fixture: which particle is lost depends on slot order, so only the identity is shared.

## Velocity reconstruction for advection

`JustPIC/VelocityModel.lean` models how a velocity component `c` is reconstructed at a
particle by the three advection paths, in 2D and 3D:

- **Linear.** `interp_velocity2particle` interpolates the cell corners returned by
  `extract_field_corners`.
- **LinP.** `interp_velocity2particle_LinP` combines the linear value with `VP`, using
  weights 2/3 and 1/3. `VP` copies the stencil tables of `augment_offset`, the rows that
  `interpolate_V_to_P` reads, the `swap_F` permutation, and the pressure cell of
  `pressure_cell`.
- **MQS.** `MQS` in `src/Interpolations/MQS.jl`, with each corrected edge (`mqs_edge`,
  `second_difference`) and every plane taken from the same nodes as Julia.
- **Fallback.** `reconstruct` selects linear interpolation outside interior cells, as both
  Julia paths do.

Of the wall treatment of `advection_MQS!` (`src/Interpolations/MQS_walls.jl`), the weights next to
a wall and the wall strain rate are modeled in `JustPIC/VelocityDivergence.lean`; the choice of
nodes and the tensor product over the axes are only tested.

The field is a function of the node offset from the lower corner of the particle's cell. Node
coordinates are arbitrary per axis (`X d k`), so refined grids are covered; a uniform grid has
`X d k = k`. `t` holds the normalized coordinates.

`JustPIC/Velocity.lean` proves:

| Theorem | Guarantee |
| --- | --- |
| `linear_affine` | Linear reconstruction is exact for affine fields on any grid. |
| `pressure_affine` | `VP` is exact for affine fields on any grid, for every component and for either pressure cell, provided the node offset and the cell use the same side. |
| `linP_affine` | LinP is exact for affine fields on any grid. |
| `mqs_affine` | MQS is exact for affine fields on any grid, for every component. |
| `reconstruct_affine` | With the boundary fallback, every scheme is exact for affine fields. |
| `node_offsets` | LinP reads nodes within `[-1, 2]` of the corner along `c` and `[0, 1]` across it. |
| `interior_reads` | In an interior cell (`2 ≤ i ≤ n - 2` on every axis) those offsets give valid indices, so the clamps in `interpolate_V_to_P` change nothing; MQS reads the same range. |
| `edge_midpoint` | The two MQS branches agree at the midpoint, where they switch. |
| `edge_face` | MQS edges are continuous across cell faces on any grid. |
| `edge_quadratic` | On a uniform grid and `q(x) = α + βx + γx²`, an MQS edge equals `q(t) + γ/4`: exact slope, constant offset. |

`JustPIC/VelocityDivergence.lean` proves, with derivatives stated as centered differences, which are
exact for quadratics:

| Theorem | Statement |
|---|---|
| `linP_corrected2`, `linP_corrected3` | LinP equals linear interpolation plus `abs(t - 1/2) / 6` times the second difference, on any grid. |
| `lineStrain_lower`, `lineStrain_upper` | Between a pressure node and a velocity node, the MQS strain rate interpolates the cell values with the linear weight times the ratio of the two cell widths. |
| `mqs_divergence2`, `mqs_divergence3` | On a uniform grid the MQS divergence interpolates the discrete divergence of the cells, so a discretely divergence-free field stays divergence-free. |
| `mqs_divergence_refined` | Where the width changes, a discretely divergence-free field gets a divergence proportional to the width ratio minus one and to the jump of the strain rate. |
| `wall_strain1`, `wall_strain2`, `wall_joins`, `wall_residual` | Next to a wall, the normal and tangential weights of MQS give strain rates in one basis; the pieces join, no flow crosses the wall, and the strain rates at the wall cancel. |

`JustPIC/VelocityMap.lean` covers refined grids, where `advection_MQS!` reconstructs the fluxes
through the cell faces on an index grid (`index_position` and `flux_weights`). It works over the reals,
because the map contains a square root, and proves for any positive cell widths:

| Theorem | Statement |
|---|---|
| `mapIndex_solves`, `mapIndex_centers` | `index_position` solves the quadratic equation of the map, which takes cell centers to cell centers. |
| `mapWidth_lerp`, `mapIndex_deriv` | The local width interpolates the cell widths, and the index coordinate has the derivative one over the local width. |
| `mapped_divergence2`, `mapped_divergence3` | If the fluxes of every cell balance, the normal strain rates exist at every point strictly between the centers and sum to zero, in 2D and 3D. |
| `between_centers` | The hypotheses of these theorems hold at every such point. |
| `mapped_uniform` | A uniform velocity is reproduced. |

Next to a wall the widths are constant, so the wall theorems above apply in index coordinates.

The exactness theorems need a field of characteristic zero. LinP additionally needs the
pressure cell to have nonzero width, which holds on any strictly increasing grid.
`pressure_affine` holds for both values of `up`. Julia therefore only has to derive the node
offset (`offset_LinP`) and the pressure cell (`pressure_cell`) from the same comparison, and it
does. Floating-point rounding of that comparison cannot break exactness.

`ExportVelocity.lean` emits 100 cases: uniform and refined grids, 2D and 3D, every component,
both halves of the cell, a corner, and the exact midpoint, each on an affine field and on a
field with quadratic and cross terms. On the refined grid, adjacent node spacings differ by
factors of up to 4. `test/test_interpolation_kernels.jl` includes
`test/helpers_lean_velocity.jl`, which compares all three production reconstructions with the
exact values, on the host in `Float32` and `Float64`. Advection tests exercise them inside
kernels. CI regenerates the fixture.

## Cell lookup

`JustPIC/CellLookup.lean` models `find_parent_cell_bisection`: the seed and neighbor checks,
the bisection loop, and the final clamp. On strictly increasing nodes `x 1 < … < x n` with
`n ≥ 2`, and from any integer seed:

| Theorem | Guarantee |
| --- | --- |
| `findCell_inside` | If `x 1 ≤ px < x n`, the result `i` lies in `[1, n - 1]` with `x i ≤ px < x (i + 1)`. |
| `findCell_below` | If `px < x 1`, the result is 1. |
| `findCell_above` | If `x n ≤ px`, the result is `n - 1`. |

Termination is part of the definition. The model's loop has one guard that Julia lacks: it
returns if `lo ≤ seed ≤ hi` fails. That guard is unreachable from Julia's start, because the
loop preserves this invariant. NaN coordinates are outside the model; every `px` is ordered.

The same helper file checks the specification directly, from every seed in `-1:n + 1`. It
compares `find_parent_cell_bisection` with `clamp(searchsortedlast(x, px), 1, n - 1)` on
random grids, at every node, outside both ends, and at interior points.

## Time integrators

`JustPIC/Integrators.lean` models `advect_particle` for `Euler`, `RungeKutta2`, and `RungeKutta4`
in any vector space, with `wrap_position` applied where Julia applies it.

| Theorem | Guarantee |
| --- | --- |
| `rk2_eq` | RK2 is the explicit two-stage method with node `α` and weights `1 - 1/(2α)`, `1/(2α)`, followed by one wrap, for every `α ≠ 0`; the `α = 1/2` branch agrees. |
| `rk4_eq` | RK4 is the classical tableau followed by one wrap. |
| `rk2_order`, `rk4_order` | The tableaus satisfy the order conditions for orders 2 and 4. |
| `exact_wrap` | In exact arithmetic, `lo + mod(x - lo, L)` lies in `[lo, hi)` and differs from `x` by whole periods. |
| `guarded_wrap` | `wrap_coordinate` returns a value in `[lo, hi)` whatever `mod` rounds to, as long as the result is at least `lo`. |

`rk2_eq` and `rk4_eq` assume a velocity that is periodic under the wrap, `v (w x) = v x`, so
wrapping intermediate stages changes nothing. Euler matches by definition.
`test/test_integrators.jl` checks `wrap_coordinate` on values just below `lo`, where `mod`
rounds onto `hi`.

## Driver loops of `move_particles!`

`JustPIC/MoveLoops.lean` proves that both loops of `move_particles!` end. The proofs hold for
any implementation of one round that meets the round's specification; scheduling is left open.

- **Sweep loop.** `SweepOK` specifies one `sweep_cells!` call. Particles only leave the set
  `U` of particles outside their containing cell, and `progress` reports whether one did.
  Particles beyond `max_jump` stay, and with `drop` every other particle is moved or dropped.
  `sweep_loop_terminates`: with the update `max_jump = jump`,
  `drop = !(far || progress)`, the loop exits within `3 |U| + 2` sweeps. `exit_settled`: when
  it exits, `U` is empty.
- **Pull loop.** `RoundOK` specifies one pull-and-clear round. Particles only stop waiting,
  `progress` reports whether one did, and level 2 drops every waiting particle.
  `pull_loop_terminates`: the waiting set empties within `3 |W| + 2` rounds.

The movement tests (`test/helpers_move_jumps.jl`) check the exit condition: no particle is
left outside its containing cell, with far jumps and full destinations in 2D and 3D.

## Marker chains

`JustPIC/MarkerChain.lean` proves properties of the marker-chain code in exact arithmetic.

| Theorem | Guarantee |
| --- | --- |
| `same_color_disjoint` | In `move_particles!(::MarkerChain)`, two columns of the same color (`2 max_jump + 1` apart) never write to the same column. |
| `launches_cover`, `launches_unique` | The color launches visit every column exactly once. |
| `smooth_eq_average` | `smooth_slopes!` replaces a vertex by the average of itself and the linear interpolant of its neighbors. |
| `smooth_affine`, `smooth_uniform` | It leaves straight lines unchanged on any grid, and is the 1-2-1 average on a uniform grid. |
| `fit_affine` | The column fit of `compute_topography_vertex!` returns a straight chain's height at the vertex whenever the column has two distinct marker x positions. |
| `owned_partition` | `_owned_cells` assigns every global cell along a decomposed direction to exactly one rank, for any rank count and local size `n ≥ 3`. |
| `slabs_meet` | The y-slabs of `_reduce_chain_positions_y!` leave no gap between ranks. |

`test/test_markerchain_2D.jl` runs the smoothing and the column fit on a refined grid, and
`test/test_markerchain_mpi.jl` checks the ownership on four ranks. A column with a single marker
fits slope 0 and returns that marker's height, which is why `fit_affine` needs two positions.

The smoothing theorems take a vertex and its two neighbors as given positions and heights. On a
periodic chain (`periodic_1 = true`) the seam vertex's left neighbor is vertex `n - 1` shifted one
period back, so the theorems apply to it as well; writing the result to both ends is not modeled.
