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

The correction needs the node beyond the cell on the particle's side of the cell
midpoint. Where that node lies beyond the boundary, in the half cell touching it,
LinP is linear.

## Modified Quadratic Spline

`advection_MQS!` uses the modified quadratic spline interpolation from
[Gerya et al. 2021](https://meetingorganizer.copernicus.org/EGU21/EGU21-15308.html).
The scheme is designed so that velocity derivatives can be reconstructed from
pressure-node locations where they are constrained by the continuity equation.
The stencil does not fit next to a boundary. `advection_MQS!` on a uniform grid
treats walls as described in [MQS next to walls](@ref); in all other cases the
velocity is interpolated linearly there.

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

### MQS on refined grids

On a uniform grid the divergence of MQS at any point is the multilinear
interpolation of the discrete divergence of the surrounding cells, so a discretely
divergence-free flow stays divergence-free between the nodes. `advection_MQS!`
keeps this property on refined grids by applying the formulas above in index
coordinates, where the grid is uniform, to the fluxes through the cell faces:

1. Along each axis the local cell width $h$ is interpolated linearly, in the index
   coordinate, between the cell centers. With the widths $h_0$ and $h_1$ of the two
   cells around the particle, and its distance $d$ from the center of the first,

   ```math
   h = \sqrt{h_0^2 + 2 (h_1 - h_0) d}, \qquad a = \frac{2 d}{h_0 + h},
   ```

   where $a \in [0, 1]$ is the index coordinate from the first center.
2. MQS interpolates the fluxes $U_x = u_x h_y$ and $U_y = u_y h_x$ (in 3D, velocity
   times face area) at the index coordinates.
3. The velocity is the flux over the local widths, $u_x = U_x / h(y)$ and
   $u_y = U_y / h(x)$.

The divergence of the velocity is that of the fluxes over the local cell volume,
hence zero. The velocity is continuous and a uniform velocity is reproduced. It is
second-order accurate where the cell width varies smoothly. Where the width jumps
it is first-order accurate, because the node between two cells of different width
maps to a point $(h_1 - h_0)/8$ away from it.

With `advection_MQS!(...; mapped = false)`, and in `semilagrangian_advection_MQS!`,
the velocities are interpolated instead. The second difference of the nodes
$x_0 < x_1 < x_2$ is then weighted by their spacings $h_{01} = x_1 - x_0$ and
$h_{12} = x_2 - x_1$:

```math
\frac{2\left(h_{01} (u_2 - u_1) - h_{12} (u_1 - u_0)\right)}{h_{01} + h_{12}},
```

which equals $u_0 - 2 u_1 + u_2$ on a uniform grid and vanishes for affine data.
Two cells that share a node use the same three nodes there, so the interpolant
stays continuous across cell faces. It is second-order accurate also where the
width jumps, but a discretely divergence-free flow gets a divergence proportional
to $h_{12}/h_{01} - 1$ and to the change of the strain rate between the cells.

### MQS next to walls

On a uniform grid, MQS is a B-spline whose coefficients are the grid velocities.
`advection_MQS!` keeps it divergence-free up to the walls by ending the spline on
them; on refined grids the same rules apply to the fluxes in index coordinates.
Take $u_x$ in a cell of size $h$ next to a wall.

- **Wall parallel to $x$** (e.g. the bottom). The wall velocity is the mean of
  the ghost node and the first node inside, $u_w = (u_g + u_1)/2$. The profile
  across the wall is linear between $u_w$ on the wall, $(4u_1 - u_w)/3$ at the
  first node, and the unchanged second node.
- **Wall normal to $x$** (e.g. the left side). The spline has one more
  coefficient, $u_w + \frac{h}{4} \partial_x u_x$, where $\partial_x u_x$ on the
  wall is minus the sum of the other normal strain rates. Where several walls
  meet, the components normal to them share the residual of the corner or edge
  equally.

The velocity through a wall is the one stored on its nodes, so particles do not
cross an impermeable wall other than by time-integration error.

The boundary condition enters through the ghost nodes, which must be filled
before advection. For free slip ($u_g = u_1$) the first rule leaves the profile
of MQS unchanged. If the tangential velocity changes across the wall cell, as for
no slip, conserving mass costs accuracy: the velocity in that cell is first-order
accurate, and a linear shear profile is not reproduced exactly within
$1.5h$ of the wall.

Every boundary is a wall unless it is periodic, according to the `periodic_*`
keywords, or shared with another MPI rank. Interpolation remains linear next to
those boundaries, next to all boundaries of grids with fewer than three cells
along an axis, with `mapped = false` on refined grids, and in
`semilagrangian_advection_MQS!`.

## Exactness

All three schemes reproduce affine velocity fields exactly in exact arithmetic,
on uniform and refined grids. Near boundaries, LinP and MQS fall back to linear
interpolation, which is also exact. The exception is `advection_MQS!` next to
[walls](@ref "MQS next to walls") along which the velocity is sheared and on
[refined grids](@ref "MQS on refined grids"). For LinP this holds for a particle on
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
