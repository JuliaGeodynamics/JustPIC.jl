# JustPIC.jl JOSS manuscript

First draft prepared on 5 November 2026 against checkout
`efb7b64920031673bb228cb3f48da880cb89f22b` (package version 0.7.16).
This is a working manuscript, not a submission-ready paper.

## Files

- [paper.md](paper.md): manuscript in JOSS Markdown format.
- [paper.bib](paper.bib): five references used in the draft.
- [PLAN.md](PLAN.md): writing plan and remaining preparation work.
- [particle_grid_figure.jl](particle_grid_figure.jl): CPU simulation and rendering of the figure, using the existing docs environment.
- [figures/](figures/): the figure in two versions and its validation metadata.
- [reference-MagmaThermoKinematics.pdf](reference-MagmaThermoKinematics.pdf): the supplied reference paper, moved from the repository root and renamed to prevent accidental overwrite.

The reference PDF remains a local file excluded by the repository's existing
`*.pdf` ignore rule. No ignore rules were changed.

The manuscript follows the current [JOSS format](https://joss.readthedocs.io/en/latest/paper.html)
and [metadata example](https://joss.readthedocs.io/en/latest/example_paper.html).
The reference PDF guides style only; no application results or figures were copied.

## Progress and author decisions

- [x] Move manuscript preparation materials into this folder.
- [x] Write the first draft with all required section headings.
- [x] Use the four authors, order, affiliations, and ORCIDs from `.zenodo.json`; the user approved this choice for the draft.
- [x] Check core design claims against implementation and documentation.
- [x] Establish a published downstream integration and historical release evidence.
- [x] Add bibliography entries from primary sources and the dependency's preferred citation.
- [ ] Confirm corresponding author, each coauthor's consent, and current metadata.
- [ ] Have the developers verify the build-versus-contribute rationale and design trade-offs.
- [ ] Confirm all funding, grant numbers, sponsor roles, and conflicts. The draft uses only the funding stated in the root README; `.zenodo.json` lists additional support requiring reconciliation.
- [ ] Complete the AI disclosure for historical code/documentation work and verify the model description. Add human review/validation assurances only after the authors perform those checks.
- [ ] Add further research uses if desired. Do not describe the JustRelax integration as independent external adoption: authors overlap.
- [ ] Choose the reviewed release and verify its archive DOI. The JustRelax bibliography links JustPIC's concept DOI, `10.5281/zenodo.10212675`, and a historical v0.5.10 archive, `10.5281/zenodo.15704602`. Neither is asserted to be the DOI for the current checkout.
- [ ] Run installation, CPU tests, and relevant backend checks for the reviewed revision; inspect the actual CI results.
- [x] Include one numerical illustration with a regenerating script and assertions; see the figure methods below.
- [ ] Compile with the JOSS toolchain and obtain coauthor approval.

Author actions are also marked with HTML comments in the manuscript. Those comments
do not appear in the rendered paper; they must be resolved before submission.

## Evidence behind the draft

Sources accessed on 5 November 2026. Repository implementation claims refer to the
local checkout; remote `main` files may evolve.

| Claim | Evidence | Limit |
| --- | --- | --- |
| Shared backend implementation | [`src/JustPIC.jl`](../src/JustPIC.jl), [`src/common.jl`](../src/common.jl), [`CUDA extension`](../ext/JustPICCUDAExt.jl) | No performance equivalence inferred. |
| Cell-local storage and capacity | [`CellArrays guide`](../docs/src/CellArrays.md), [`particle lifecycle`](../docs/src/particle_lifecycle.md), [`move_safe.jl`](../src/Particles/move_safe.jl) | Capacity and non-periodic escape may remove particles. |
| Nodal gather avoids competing particle writes | [`particle_to_grid.jl`](../src/Interpolations/particle_to_grid.jl), [`interpolation guide`](../docs/src/interpolations.md) | Specific to this transfer; not a blanket claim that the package uses no atomics. |
| Precision and distributed support | [`support matrix`](../docs/src/support_matrix.md) | Metal lacks Float64; material-particle MPI is experimental; multi-rank passive markers are unsupported. |
| Published research integration | [JustRelax JOSS article](https://joss.theoj.org/papers/10.21105/joss.09365), [paper source](https://github.com/PTsolvers/JustRelax.jl/blob/main/docs/paper/paper.md) | Explicitly identifies JustPIC; no new scientific results claimed here. |
| Inspectable downstream use | [JustRelax README](https://github.com/PTsolvers/JustRelax.jl/blob/main/README.md), [shear-band example](https://ptsolvers.github.io/JustRelax.jl/dev/man/ShearBand2D), [`downstream workflow`](../.github/workflows/Downstream.yml) | Existence checked; execution was not checked. |
| Development over multiple years | [v0.2.2, 28 February 2024](https://github.com/JuliaGeodynamics/JustPIC.jl/releases/tag/v0.2.2), [v0.7.16, 2 November 2026](https://github.com/JuliaGeodynamics/JustPIC.jl/releases/tag/v0.7.16) | Release records support history; they do not independently prove continuous public visibility or every editorial gate. |
| Research role of alternatives | [Underworld2 paper](https://joss.theoj.org/papers/10.21105/joss.01797), [ASPECT paper](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1365-246x.2012.05609.x), [ASPECT particle cookbook](https://aspect-documentation.readthedocs.io/en/latest/user/cookbooks/cookbooks-particles.html) | No hardware ranking or speed comparison. |
| Julia citation metadata | [SIAM article](https://epubs.siam.org/doi/10.1137/141000671), [JustRelax bibliography](https://github.com/PTsolvers/JustRelax.jl/blob/main/docs/paper/paper.bib) | Bibliographic metadata checked; not a review of the language paper. |
| KernelAbstractions citation | [preferred citation](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/main/CITATION.cff) | Preferred citation specifies no year; none invented. Zenodo resolution was unavailable during preparation. |

## Figure methods and regeneration

Run from the repository root using the existing docs environment:

```sh
julia --startup-file=no --project=docs -t auto paper/particle_grid_figure.jl
```

The script needs a display for GLMakie and takes about three minutes on ten
threads. Add `--render-only` to redraw from `figures/particle_grid_data.jld2`
without rerunning the simulation. Git ignores that file, so a fresh clone needs a
full run first.

**Flow:** on the unit cube,
`u = 2sin(πx)² sin(2πy) sin(2πz)`,
`v = -sin(πy)² sin(2πx) sin(2πz)`, and
`w = -sin(πz)² sin(2πx) sin(2πy)`, all multiplied by `cos(πt/2)`.
The flow is divergence-free and has zero normal velocity on the cube faces. It
reverses at `t = 1`, so exact trajectories return to their start at `t = 2`.

**Particles:** the grid has 64³ cells with sixteen randomly placed particles per
cell and 64 slots per cell. Random placement is required: the strain collapses a
regular lattice into sheets with gaps that leave grid vertices without support.
The material is the torus
`(hypot(x - 0.5, y - 0.5) - 0.25)² + (z - 0.5)² < 0.07²`. The run takes 480 RK4
steps in Float64 on the CPU, with the flow amplitude sampled at each step
midpoint and no injection.

**Grid row:** `particle2grid!` transfers the material flag, which gives the
material fraction at each vertex, and the cosine and sine of the starting
azimuth, which give the color. Both are zero outside the material, so only the
material sets the color. Each cube's volume is proportional to the fraction;
fractions of 0.02 or less are not drawn.

**Checks:** the script stops if the particle count changes, if a grid vertex has
no particle support, if a particle ends more than 0.002 from its start, or if
material falls outside the plotted region. A 16³ Float32 run repeats the
simulation checks. Particle counts, return errors, versions, and the revision are
in `figures/particle_grid_validation.toml`. Random placement makes the counts and
errors vary slightly between runs. These are illustrative checks, not a
convergence study, a benchmark, or a test of GPU execution.

**Outputs:** the paper uses `figures/particle_grid_transparent.png`, which has a
transparent background and dark text. Its transparent pixels are stored as white,
so software that ignores transparency shows a white background.
`figures/particle_grid.png` is the same figure on a dark background, for talks and
web pages.

The trails in the first panel follow the flow at `t = 0` and fade in toward the
arrowhead; their length does not show speed. The color map is `romaO`. Sphere
size and lighting are visual aids.

## Validation and rendering

Run the repository-independent Markdown scanner from the installed reviewer-two
skill, if available:

```powershell
node C:/Users/Albert/.codex/plugins/cache/reviewer-two/reviewer-two/0.2.0/skills/manuscript-conventions/scripts/mdscan.js paper/paper.md
```

For an official JOSS preview, run the following **from the repository root** on a
machine with Docker. The mounted folder contains all manuscript inputs and
receives the generated `paper.pdf`; the reference PDF has a different name.

```powershell
$manuscriptDir = (Resolve-Path ./paper).Path
docker run --rm --volume "${manuscriptDir}:/data" --env JOURNAL=joss openjournals/inara
```

This follows the [JOSS build instructions](https://joss.readthedocs.io/en/latest/paper.html#checking-that-your-paper-compiles).
The Markdown source scan found no citation, label, or missing-image issues.
All local links and required section headings were checked; the draft is within
the 750–1750-word range.
The figure-generation script has been run on the CPU, including its small
Float32 checks; the PNG was visually inspected. This does
not replace the package test suite or backend checks. The manuscript itself has
not been compiled with the JOSS toolchain; Docker, Pandoc, and Quarto were absent
from PATH during preparation. Its final PDF layout, font embedding, and rendered
treatment of the undated software citation still need checking.
