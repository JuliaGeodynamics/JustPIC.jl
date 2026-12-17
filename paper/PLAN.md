# Plan for the JustPIC.jl JOSS paper

Prepared 5 November 2026. Updated 17 December 2026 at `adm/JOSS` commit f805b798 (package version 0.7.19).

This file is the only task list for the paper. [README.md](README.md) in this folder holds the claim-to-evidence table and the figure methods. The manuscript is [paper.md](paper.md).

## Aim

Publish a short software paper in the Journal of Open Source Software (JOSS) titled **JustPIC.jl: Particle-in-cell advection and particle–grid coupling on CPUs and GPUs**.

The paper argues one point: JustPIC is a reusable Julia library that moves particles and exchanges data between particles and a grid, so that a geodynamic solver does not have to implement this itself. One shared implementation covers 2D and 3D on CPUs and NVIDIA, AMD, and Apple GPUs.

**The paper does not:**

- claim that JustPIC solves the geodynamic equations;
- document the API, derive methods, or present new research results;
- claim speedups, scaling, conservation, unlimited particle capacity, or identical results on every backend;
- claim general MPI support. The [support matrix](../docs/src/support_matrix.md) lists MPI as tested only for marker surfaces and for semi-Lagrangian marker chains on the CPU. It is unsupported for passive markers and experimental for everything else, including material particles.

## Where things stand

The draft has every required section and one figure, but it is not ready to submit. Four problems matter most:

1. **The AI disclosure is incomplete.** It names only Codex for manuscript work. Git records 68 commit trailers naming Claude models, on commits that touch `src/`, `test/`, and `docs/`.
2. **The draft shows only one research use.** It cites only JustRelax.jl, a geodynamic solver that shares three of this paper's four authors. Use by an outside group exists but is not mentioned.
3. **The comparison is incomplete.** It covers two complete modeling frameworks but no particle library, and does not say why JustPIC is separate from JustRelax.
4. **Some sections are too thin.** The comparison has 136 words and needs about 250. The AI disclosure is far from complete.

Nobody has compiled the paper with the JOSS toolchain yet.

## Journal requirements

Checked 17 December 2026. Recheck just before submission.

JOSS rejects a submission without review if it fails any of these four [screening criteria](https://joss.readthedocs.io/en/latest/submitting.html#pre-review-screening-criteria):

| Criterion | Evidence | Status |
| --- | --- | --- |
| Public for more than six months, with activity throughout | In Julia's General registry since 26 January 2024, which requires a public repository. Commits in every quarter since the start of 2023. | Met |
| Demonstrated research use | See the [research-use table](#research-use). | Met; the draft must cite more of these uses |
| Good open-source practice | MIT license, releases, CI, contribution guide, code of conduct, issues and pull requests from outside the author list. | Met |
| Iterative development | Releases from v0.1.0 (November 2023) to v0.7.19 (December 2026). | Met |

"Met" is our reading; the editor decides. Other rules that affect this paper:

- **Length:** 750–1750 words, with the [required sections](https://joss.readthedocs.io/en/latest/paper.html#what-should-my-paper-contain).
- **AI use:** name the tools and versions, where they were used (code, documentation, paper), and what they did. The authors must state that humans reviewed, edited, and validated the output and made the core design decisions. An incomplete disclosure can be treated as an ethical breach. AI may not write the authors' replies to editors or reviewers, except to translate them. [Policy](https://joss.readthedocs.io/en/latest/submitting.html#ai-usage-policy).
- **Related papers:** declare published, submitted, or nearly submitted related work in the submission form.
- **Funding and conflicts:** acknowledge all funding, say whether sponsors were involved, and disclose conflicts of interest.

## Research use

| Use | What it shows | Limit |
| --- | --- | --- |
| [JustRelax.jl JOSS paper](https://doi.org/10.21105/joss.09365) | Names JustPIC as its particle-advection component. | Three shared authors. |
| [JustRelax.jl v0.8 GMD manuscript, as a preprint](https://doi.org/10.5194/egusphere-2026-5366) | Credits JustPIC for advection and interpolation, and cites its archive. | All four authors are on it. Cite it for implementation details; see decision 1. |
| [QuakeSystem/Subduction2D](https://github.com/QuakeSystem/Subduction2D) | A subduction model that calls JustPIC directly. No draft author is among its contributors. | A repository, not a publication. Ask the group before citing it. |
| [GeophysicalModelGenerator.jl](https://github.com/JuliaGeodynamics/GeophysicalModelGenerator.jl) | Ships and tests a JustPIC extension; its listed authors are not on this paper. | Same GitHub organization. |
| [Caldera-collapse paper](https://doi.org/10.1029/2026jb034434) (JGR Solid Earth, 2026) | Published science using JustRelax.jl. | Full text not checked for JustPIC. Two shared authors. |

## Outline and word budget

Target about 1420 words of text plus 60 words for one caption. That leaves about 270 words for changes requested in review. Count with `python3 paper/wordcount.py`, run from the repository root. It counts inline math as words and skips headings, comments, and displayed equations. The draft now has 1253 words with the caption, against a limit of 1750.

| Section | Now | Target | Change |
| --- | ---: | ---: | --- |
| Summary | 126 | 130 | None, unless review finds jargon. |
| Statement of need | 158 | 160 | None. |
| State of the field | 136 | 250 | Add a particle library and the reason JustPIC is separate from JustRelax. |
| Software design | 355 | 330 | State each trade-off as the developers' own reasoning. Cite the GMD manuscript for how it is implemented. |
| Numerical illustration | 146 | 150 | Done. README.md holds the equations and checks. |
| Research impact statement | 201 | 230 | Use the table above. Cut the release-history detail. |
| AI usage disclosure | 58 | 120 | Rewrite from the inventory in step 2. |
| Acknowledgements | 18 | 50 | Add missing funding, the sponsor statement, Ivan Utkin, and Boris Kaus. |
| **Text total** | **1198** | **1420** | |
| Caption | 55 | 60 | Done. |

**State of the field** must answer three questions:

1. Why not use a complete framework? Underworld2 and ASPECT include particles, but tied to their own solvers and meshes.
2. Why not use an existing particle library? [Cabana](https://doi.org/10.21105/joss.04115) is the closest: particle storage and particle–grid interpolation on CPUs and GPUs, in C++. [PETSc DMSwarm](https://petsc.org/release/manualpages/DMSwarm/) is a second candidate.
3. Why is JustPIC not simply part of JustRelax?

**Software design** should explain two trade-offs: storing particles by cell keeps neighbors close in memory but fixes the capacity of each cell, and sharing kernels across backends reduces duplicated code but leaves little tuning per device. Today that tuning is limited to memory layout and launch settings. Read [move_safe.jl](../src/Particles/move_safe.jl) and [move_pull.jl](../src/Particles/move_pull.jl) before describing what happens to particles that change cells.

## Decisions

Made by Albert de Montserrat on 17 December 2026.

| # | Question | Decision |
| --- | --- | --- |
| 1 | Overlap with the JustRelax manuscript submitted to Geoscientific Model Development (GMD), whose section 4.1 describes JustPIC's interpolation, advection, and cell-based storage. | Cite the GMD manuscript for implementation details. This paper covers the library: reuse, backends, population management, and design trade-offs. Declare the manuscript at submission. |
| 2 | Software version. | The latest `main` at the moment of submission. |
| 3 | Figures. | One figure, redesigned. See step 3. |
| 4 | Ivan Utkin and Boris Kaus, who have contributed code. | Acknowledge both for now. |
| 5 | Corresponding author and date. | Albert de Montserrat. The submission date is open. |

## Work steps

**Lead** means the corresponding author, Albert de Montserrat. Tasks without a name belong to the lead. Steps 1–3 can run in parallel; steps 4–7 follow in order. Do steps 5–7 close together, because the paper must match the latest `main` when it is submitted.

### 1. Settle the author inputs

- [ ] Coauthors: raise any objection to the decisions above.
- [ ] Lead: ask Ivan Utkin and Boris Kaus whether they agree to be acknowledged by name.
- [ ] All authors: confirm consent, name, affiliation, and ORCID. The draft copies these from [.zenodo.json](../.zenodo.json).
- [ ] All authors: confirm funding and conflicts of interest. The draft lists only PASC GPU4GEO. `.zenodo.json` also lists PASC ∂GPU4GEO (c44) and European Commission grant 771143.
- [ ] Lead: write down, in the developers' own words, why JustPIC was built separately and why the two design trade-offs were accepted. Link an issue or pull request where one exists.

**Done when** every coauthor has replied.

### 2. Collect the missing evidence

- [ ] Lead: list AI use by tool, model, period, and area (code, tests, documentation, paper) in a table in README.md. Start from git:

  ```sh
  git log -i --grep='co-authored-by: claude' --date=short --format='%h %ad %s' --name-only
  git log --author=Claude --date=short --format='%h %ad %s' --name-only
  ```

  Git gives only a minimum. It misses untagged use, such as any Codex work on the `codex/surface-aware-injection` branch, the Codex work on this paper, and the Claude Code review of this plan.
- [ ] All authors: add their own AI use to that list, and confirm which AI-assisted work they reviewed.
- [ ] Pascal Aellig (first author): check whether the caldera paper names JustPIC. If it does not, cite it only as JustRelax use.
- [ ] Lead: ask the QuakeSystem group whether the paper may mention their model and how to cite it.
- [ ] Lead: check the Cabana and DMSwarm documentation for storage, grid coupling, and GPU support before comparing.

**Done when** the AI list is complete and each use in the research-use table is either confirmed or dropped.

### 3. Design the figure

One figure must show both things the library does: move particles and exchange data with a grid.

- [x] Build a first version: `figures/particle_grid.png`, made by `particle_grid_figure.jl`. The top row shows a ring of particles folding and returning. The bottom row shows the same material transferred to the grid, where cube volume is the material fraction at each vertex.
- [x] Check that it reads in grayscale. The color map, `romaO`, is designed for color-blind readers.
- [x] Add flow trails to the first panel, and a transparent version, `figures/particle_grid_transparent.png`.
- [x] Use the transparent version in the paper, and keep the dark one for talks and web pages.
- [ ] All authors: approve the design.
- [ ] Check in the compiled PDF that it reads at the printed page width and has a white background.
- [x] Remove the old figure images and describe the new figure in README.md.
- [ ] Remove what only the old figures used: `generate_figures.jl` and, in `figures/`, `figure_data.jld2`, `validation.toml`, and `rendering.toml`.

**Done when** the authors have approved one figure that the script can regenerate.

### 4. Revise the paper

- [x] Replace the two figures and their text with the new figure. Record its equations, resolution, and error checks in README.md, not in `paper.md`.
- [ ] Correct the sentence saying that injection replenishes cells below a threshold. [injection.jl](../src/Particles/injection.jl) checks each quadrant (2D) or octant (3D) of a cell. It adds particles only where there is a free slot and a nearby particle to copy from.
- [ ] Rewrite the sections to the word budget, in this order: AI usage disclosure, State of the field, Research impact, Software design, Acknowledgements.
- [ ] Mark Albert de Montserrat as corresponding author in `paper.md`. Set the date at submission.
- [ ] Add references: the GMD manuscript (cite the preprint until the final paper is out), Cabana, PETSc if DMSwarm is compared, CellArrays.jl, and any confirmed use.
- [ ] Resolve and delete every HTML comment in `paper.md`. Delete the one about the archive DOI without adding a DOI, because the archive is made after review.
- [ ] Use American spelling throughout.
- [ ] Clean up README.md: remove its checklist, the missing reference PDF, the Windows-only commands, and the old version and reference counts.

**Done when** the text is within budget and no comments remain.

### 5. Freeze the software and recheck the claims

- [ ] Release the latest `main` and merge it into `adm/JOSS`. Record the version and commit at the top of README.md.
- [ ] Recheck the Software design section and README.md's claim-to-evidence table against that commit. The draft was written for 0.7.16, and 50 source and documentation files had changed by 17 December 2026.
- [ ] Check whether these pull requests were merged, because each can change a claim: #415 (MPI communication), #376 (Metal fixes), and #373 (renamed interpolation functions, which also affects `particle_grid_figure.jl`).
- [ ] Confirm that CPU, CUDA, AMDGPU, and Metal tests pass on that commit. Link each job in README.md. Open the Buildkite jobs instead of trusting the overall status, because a GPU job that exits with status 3 does not fail the build. Say in README.md what Metal skips: currently the 3D RK4 test of `advection_MQS!`, and the example runs on Julia 1.10.
- [ ] Regenerate the figure from that commit.

**Done when** one commit has passing tests, a matching figure, and checked claims. If `main` gains source changes before submission, repeat this step.

### 6. Compile and approve

- [ ] Add the [Open Journals draft-PDF workflow](https://joss.readthedocs.io/en/latest/paper.html#github-action) as `.github/workflows/draft-pdf.yml`, with `paper-path: paper/paper.md`, run only when `paper/` changes. It needs no local Docker or Pandoc.
- [ ] Check the PDF for author names, citations, the figure reference, and overflowing text. If the KernelAbstractions.jl reference looks wrong without a year, add the year of the cited Zenodo release.
- [ ] Optional: ask someone outside the author list to install JustPIC and run one example, as the reviewers will.
- [ ] All authors: approve the compiled PDF, including the AI disclosure.

**Done when** every author has approved the same PDF.

### 7. Submit and publish

- [ ] Lead: recheck the journal requirements, then submit from a public branch that contains both the paper and the software. Declare the JustRelax JOSS paper and the GMD manuscript as related work.
- [ ] Lead: answer reviewers without AI-written replies (translation is allowed). JOSS asks for a response within two weeks and changes within four to six.
- [ ] After acceptance in review, tag a release, archive that exact version on Zenodo, and give JOSS the version and DOI. Update `.zenodo.json` first: it omits Metal and wrongly lists matrix-free solvers.

**Done when** JOSS publishes the paper.
