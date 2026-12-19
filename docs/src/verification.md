# Verification

Some of JustPIC's core algorithms are modeled and proved correct in
[Lean 4](https://lean-lang.org) with the [mathlib](https://github.com/leanprover-community/mathlib4)
library. The Lean project lives in
[`verification/`](https://github.com/JuliaGeodynamics/JustPIC.jl/tree/main/verification).
Its [README](https://github.com/JuliaGeodynamics/JustPIC.jl/blob/main/verification/README.md)
lists every theorem, the Julia code each one models, and the assumptions that link the two.

## What is proved

The proofs hold in exact arithmetic, for any grid size and, where it applies, any number of
dimensions.

| Area | Julia code | Properties |
| --- | --- | --- |
| Interpolation | `lerp` (`src/Interpolations/ndlerp.jl`) | Weights are nonnegative and sum to one; corners, constants and affine fields are reproduced; values stay within the corner bounds |
| Movement scheduling | `ColorAxis`, `color_cell` | Every cell is scheduled exactly once; cells of one color are far enough apart that their destinations never overlap, also across periodic seams |
| Particle accounting | `move_particles!` | After a move, remaining particles + domain exits + capacity losses = particles before, with no duplicates; the driver loops terminate |
| Velocity reconstruction | LinP and MQS | Affine velocity fields are reproduced exactly on uniform and refined grids; MQS is continuous across cell faces. On uniform grids, and on refined grids with `advection_MQS!`, MQS is divergence-free if the grid velocity is; next to walls this is proved for the interpolation weights, not for the selection of nodes |
| Phase ratios | `accumulate_weight`, `support_inverse`, `bilinear_weight` | Phase fractions are nonnegative and sum to one wherever particles contribute |
| Cell lookup and time integration | `find_parent_cell_bisection`, `advect_particle`, `wrap_coordinate` | The cell search returns the cell that contains a point; RK2 and RK4 follow their Butcher tableaus and meet the order conditions for orders 2 and 4; a periodic wrap stays in `[xmin, xmax)` |
| Marker chains | coloring, smoothing, column fit, MPI ownership | Concurrent launches touch disjoint columns; smoothing and the vertex fit reproduce straight chains; each column is owned by exactly one rank |

## How the proofs are tied to the Julia code

A proof is about a Lean model of an algorithm, not about the Julia code itself. Two
mechanisms keep the two aligned:

- **Reference cases.** Lean programs evaluate the proved models on chosen inputs in exact
  rational arithmetic and write the results to `test/fixtures/*.tsv`. The
  `test/helpers_lean_*.jl` tests run the production Julia functions and kernels on the same
  inputs, on every backend, in the regular test suite, and compare them within a
  floating-point tolerance.
- **Review.** The README states, theorem by theorem, which Julia function a model mirrors and
  what the correspondence assumes. A change to one of those functions should be checked
  against its model.

Rounding, GPU memory behavior, and MPI communication are outside the models. They are
covered by the Julia test suite.

## Continuous integration

The `FormalVerification` workflow runs on every pull request into `main` and on every push to
`main`. On Ubuntu, it:

1. installs Lean through elan, which selects the version pinned in
   `verification/lean-toolchain`;
2. downloads prebuilt mathlib modules (`lake exe cache get`);
3. builds every proof (`lake build`);
4. replays the proofs through Lean's kernel with `lake check`, which fails on an unfinished
   proof (`sorry`) or on any axiom beyond Lean's standard three;
5. exports the reference cases again and compares them with the committed
   `test/fixtures/*.tsv`, so a change to a model that is not reflected in the fixtures fails.

The Julia test workflows do not install Lean: they read the committed fixtures. JustPIC has no
runtime or test dependency on Lean.

## Running the proofs locally

Install [elan](https://lean-lang.org/install/manual/), then, from `verification/`:

```sh
lake exe cache get
lake build
```

`lake check` needs Linux with `bubblewrap` for its sandbox. On macOS,
`lake check --inadvisably-no-sandbox` runs the same check on a trusted local checkout.
