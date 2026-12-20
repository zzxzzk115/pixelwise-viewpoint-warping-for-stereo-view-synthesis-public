# Baselines

| Baseline | Selected with | Shader |
| --- | --- | --- |
| Graphics-based (mesh) warping [1] | `--warp-method graphics` | [`warp/warp_grid.slang`](../assets/shaders/slang/warp/warp_grid.slang) |
| 2x2 depth splatting [2, 3] | `--splat-kernel corner2x2` | [`warp/warp_forward.slang`](../assets/shaders/slang/warp/warp_forward.slang) |
| Single-layer iterative depth warping [4, 5] | `--warp-method iterative` | [`warp/iterative_depth_search.slang`](../assets/shaders/slang/warp/iterative_depth_search.slang) |

The baselines are our implementations, written for this comparison; none of them is the code of
the cited authors.

- Mesh warping draws a regular triangle grid with one vertex per source pixel (`--grid-size 1`),
  the densest and therefore the most accurate and the most expensive setting, and the one the
  paper was measured with. `--grid-size` selects a coarser regular grid, and `--adaptive-grid` a
  grid that is divided only where the source depth varies (see
  [below](#coarser-and-adaptive-grids)).
- 2x2 depth splatting writes each source depth to a fixed 2x2 footprint and is otherwise the
  forward pass of our method.
- Iterative depth warping uses the fixed-point inversion of [4] with the bounded search of [5].
  Neither publication comes with source code; the min-max motion pyramid, the bound tightening
  (three steps) and the search follow the pseudocode of [5] (its Figs. 4 and 5), with 32
  stratified seeds and at most eight updates per seed, a search counting as converged when its
  update is shorter than half a target pixel. [5] reports that 32 seeds saturate the quality of
  a single layer and that two to three updates suffice. Differences from [5]: one source depth
  layer and axis-aligned search bounds, without the hidden layers and the oriented bounds;
  motion and depth are point-sampled; and a pixel at depth 1, which ends a search in [5], is the
  sky here and is searched as a surface on the far plane, because the sky is part of the image.

All methods read the same source color and depth, and all use the same depth-aware pull-push
inpainting, after Gortler et al. [8] and dos Anjos et al. [9]. Splatting and iterative warping
also share the scanline depth filling and the whole backward pass of our method, including
the source visibility test and the search for a depth guide that were added after the paper (see
[CHANGES.md](CHANGES.md)). Mesh warping has no backward pass: it rasterizes the grid and takes
the depth guide of a hole from the triangles stretched across it.

## Coarser and adaptive grids

The paper compares against the grid with one vertex per source pixel, the most accurate setting
of mesh warping. Two coarser settings are available for readers who want to see what a cheaper
grid costs in accuracy; neither can be more accurate than the 1:1 grid, because the depth inside
a cell is interpolated between its corners.

- `--grid-size <n>` draws a regular grid with cells of *n* x *n* source pixels (1 to 16).
- `--adaptive-grid`, added after the paper, divides the grid only where the source depth varies.
  A quadtree over the source image, with cells of up to `--grid-size` pixels (a power of two, 16
  by default), is divided down to one pixel wherever a cell may not be kept whole. Three compute
  passes build a pyramid over the cells and select them
  ([`warp/adaptive_grid_select.slang`](../assets/shaders/slang/warp/adaptive_grid_select.slang));
  the cells are then drawn in one indirect draw. A vertex that lies inside the edge of a larger
  neighbouring cell is placed on that edge, so the grid has no cracks. `--adaptive-grid-criterion`
  selects when a cell is kept whole, with `--adaptive-grid-tolerance` in target pixels (default
  0.5); with a tolerance of 0 every cell is divided and the image is identical to that of the
  1:1 grid. The cells are drawn in the order in which the select pass appends them, which can
  change from run to run; where two cells cover a pixel at the same depth, the image can then
  differ in single pixels by one level.
  - `depth-range` (default), after Didyk et al. [6]: the depth range of the cell, from a min-max
    pyramid, moves its content by at most the tolerance relative to each other. Didyk et al.
    used 3 pixels. A slanted surface has a large depth range, so it is divided even where it is
    planar.
  - `collinear`, after the partial cross-kernel surface reduction of Schollmeyer et al. [7]
    (Sec. 4.1.2): three adjacent pixels are collinear when the change of their differences is
    below the tolerance; a cell is a surface when its children are surfaces whose pixel rows and
    columns continue collinearly across the sides they share, so a planar cell is kept whole at
    any slant, and a cell next to a depth edge can still be one. Schollmeyer et al. test source
    depth; here the test is applied to the target position of each pixel, so that it is in
    target pixels like the other criterion. They also split a
    surface whose accumulated estimation error exceeds a threshold without stating the bound;
    here the largest change of differences *e* bounds the deviation of the interpolation across a
    cell of *n* pixels, and a cell is kept if *e n*² / 4 does not exceed the tolerance.
    Not implemented from that paper: the rectangular cells of the irregular grid reduction
    (Sec. 4.1.3), vertex depths chosen from the connectivity of neighbouring cells (Sec. 5.1),
    and its hole filling and ray casting of transparent fragments, which do not concern the
    warp of opaque pixels.

The quality script lists both, at grid sizes 2, 4, 8 and 16, after the methods of the paper
(see [MEASUREMENTS.md](MEASUREMENTS.md#expected-output)).

Time of the warp itself in ms, without inpainting, in the lateral setting of the quality script
(*s* = 0.35): the grid passes for mesh warping, and the forward pass, depth filling and backward
pass for our method. The values are from an NVIDIA RTX 4090 Laptop GPU and indicate the
relation between the settings, not the timings of the paper.

| Setting | `sculpture-a`, 3234 x 3826 | `teaser`, 1600 x 1600 |
| --- | --- | --- |
| Mesh, 1:1 grid | 8.97 | 1.81 |
| Mesh, 1:2 grid | 3.45 | 0.70 |
| Mesh, 1:4 grid | 1.02 | 0.20 |
| Mesh, 1:8 grid | 0.77 | 0.11 |
| Mesh, 1:16 grid | 0.65 | 0.09 |
| Mesh, depth-range adaptive grid up to 1:2 | 6.85 | 1.44 |
| Mesh, depth-range adaptive grid up to 1:4 | 3.89 | 0.69 |
| Mesh, depth-range adaptive grid up to 1:8 | 3.19 | 0.44 |
| Mesh, depth-range adaptive grid up to 1:16 | 3.00 | 0.40 |
| Mesh, collinearity adaptive grid up to 1:2 | 6.97 | 1.47 |
| Mesh, collinearity adaptive grid up to 1:4 | 3.50 | 0.75 |
| Mesh, collinearity adaptive grid up to 1:8 | 2.75 | 0.57 |
| Mesh, collinearity adaptive grid up to 1:16 | 2.69 | 0.54 |
| Ours | 1.59 | 0.25 |

## References

1. W. R. Mark, L. McMillan, G. Bishop. Post-rendering 3D warping. *Symposium on Interactive 3D
   Graphics*, 1997.
2. S. Rusinkiewicz, M. Levoy. QSplat: a multiresolution point rendering system for large meshes.
   *SIGGRAPH*, 2000.
3. L. Westover. Footprint evaluation for volume rendering. *SIGGRAPH*, 1990.
4. H. Bowles, K. Mitchell, R. W. Sumner, J. Moore, M. Gross. Iterative image warping. *Computer
   Graphics Forum* 31(2), 2012.
5. S. Lee, Y. Kim, E. Eisemann. Iterative depth warping. *ACM Transactions on Graphics* 37(5),
   2018.
6. P. Didyk, T. Ritschel, E. Eisemann, K. Myszkowski, H.-P. Seidel. Adaptive image-space stereo
   view synthesis. *Vision, Modeling, and Visualization*, 2010.
7. A. Schollmeyer, S. Schneegans, S. Beck, A. Steed, B. Froehlich. Efficient hybrid image warping
   for high frame-rate stereoscopic rendering. *IEEE Transactions on Visualization and Computer
   Graphics* 23(4), 2017.
8. S. J. Gortler, R. Grzeszczuk, R. Szeliski, M. F. Cohen. The lumigraph. *SIGGRAPH*, 1996.
9. R. K. dos Anjos, D. Walton, K. Akşit, S. Friston, D. Swapp, A. Steed, T. Ritschel. Metameric
   inpainting for image warping. *IEEE Transactions on Visualization and Computer Graphics*
   29(12), 2023.
