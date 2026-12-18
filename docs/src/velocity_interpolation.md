# Velocity interpolation

Particle and marker advection needs velocities at particle positions, while
geodynamic velocity fields are usually stored on staggered grids. JustPIC offers
three interpolation paths for this step.

## Linear

The default `advection!` path uses bilinear interpolation in 2D and trilinear
interpolation in 3D. This is the cheapest and most general option, and it is the
right default for most examples and tests.

## LinP

`advection_LinP!` uses the linear-plus-pressure interpolation described by
[Pusok et al. 2017](https://link.springer.com/article/10.1007/s00024-016-1431-8).
The velocity at the `m`-th particle is given by

$u_m = A u_L + (1-A) u_P$

where $u_L$ is the bi- or trilinear interpolation from velocity nodes to the
particle, $u_P$ is the interpolation from pressure nodes to the particle, and
$A = 2/3$ is an empirical coefficient.

This is the linear interpolation with a correction. For the $u_x$ component, each
edge along $x$ gets

$\frac{1-A}{2} \left|t_x - \frac{1}{2}\right| \, \delta^2 u$

where $\delta^2 u$ is the second difference along $x$ over the three nodes closest
to the particle. JustPIC evaluates this form. [MQS](@ref "Modified Quadratic Spline")
differs only in the weight, $\frac{1}{2} \left(t_x - \frac{1}{2}\right)^2$.

![LinP velocity interpolation stencil](assets/LinP.png)

## Modified Quadratic Spline

`advection_MQS!` uses the modified quadratic spline interpolation from
[Gerya et al. 2021](https://meetingorganizer.copernicus.org/EGU21/EGU21-15308.html).
The scheme is designed so that velocity derivatives can be reconstructed from
pressure-node locations where they are constrained by the continuity equation.
Near boundaries, where the required stencil is unavailable, the implementation
falls back to the linear interpolation path.

Example for the $u_x$ component in 2D:

![Modified quadratic spline stencil for the `x` velocity component in 2D](assets/MQS.png)

Step 1: compute the normalized distances between the particle and the velocity
node $(i, j)$ at the lower-left corner of the interpolation cell:

$t_{x} = \frac{x_m - x_i}{\Delta x}$

$t_{y} = \frac{y_m - y_j}{\Delta y}$

Step 2: lerp along $x$ on the bottom and top edges of the cell:

$u_{m}^{\text{bot}} = (1 - t_x) u_{i,j} + t_x u_{i+1,j}$

$u_{m}^{\text{top}} = (1 - t_x) u_{i,j+1} + t_x u_{i+1,j+1}$

Step 3: add the quadratic correction, a second difference along $x$ over the
three nodes closest to the particle. Which triplet that is depends on which half
of the cell the particle sits in — the figure above shows the $t_x < 1/2$ case:

```math
u_{m}^{\text{bot}} \mathrel{+}= \frac{1}{2} \left(t_x - \frac{1}{2}\right)^2
\begin{cases}
u_{i-1,j} - 2 u_{i,j} + u_{i+1,j} & t_x < 1/2 \\
u_{i,j} - 2 u_{i+1,j} + u_{i+2,j} & t_x \geq 1/2
\end{cases}
```

```math
u_{m}^{\text{top}} \mathrel{+}= \frac{1}{2} \left(t_x - \frac{1}{2}\right)^2
\begin{cases}
u_{i-1,j+1} - 2 u_{i,j+1} + u_{i+1,j+1} & t_x < 1/2 \\
u_{i,j+1} - 2 u_{i+1,j+1} + u_{i+2,j+1} & t_x \geq 1/2
\end{cases}
```

Step 4: lerp the corrected values along $y$:

$u_{m} = (1-t_y) u_{m}^{\text{bot}} + t_y u_{m}^{\text{top}}$

The $u_y$ component uses the same construction with the roles of the two
directions exchanged.

On a refined grid the second difference of the nodes $x_0 < x_1 < x_2$ is
weighted by their spacings $h_{01} = x_1 - x_0$ and $h_{12} = x_2 - x_1$:

```math
\frac{2\left(h_{01} (u_2 - u_1) - h_{12} (u_1 - u_0)\right)}{h_{01} + h_{12}},
```

which equals $u_0 - 2 u_1 + u_2$ on a uniform grid and vanishes for affine data.
Two cells that share a node use the same three nodes there, so the interpolant
stays continuous across cell faces.

## Exactness

All three schemes reproduce affine velocity fields exactly in exact arithmetic,
on uniform and refined grids. Near boundaries, LinP and MQS fall back to linear
interpolation, which is also exact. For LinP this holds for a particle on
either side of the cell midpoint, including exactly on it. MQS is continuous
across cell faces and across the midpoint where its stencil switches. On a
uniform grid and a field that is quadratic along the interpolated direction,
MQS has the exact derivative and a constant offset of
$\Delta x^2 \partial_x^2 u / 8$ from the field's value. These properties are
machine-checked in Lean (see [Verification](verification.md)) and tested
against the implementation.

## Choosing a Scheme

- Use `advection!` for the default linear interpolation.
- Use `advection_LinP!` when matching the LinP reconstruction from the cited PIC literature.
- Use `advection_MQS!` when the modified quadratic spline stencil is desired and the grid has enough interior support.
- Use `semilagrangian_advection!`, `semilagrangian_advection_LinP!`, or `semilagrangian_advection_MQS!` for grid-field backtracking with the corresponding velocity reconstruction.
