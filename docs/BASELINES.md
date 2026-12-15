# Baselines

| Baseline | Selected with | Shader |
| --- | --- | --- |
| Graphics-based (mesh) warping [1] | `--warp-method graphics` | [`warp/warp_grid.slang`](../assets/shaders/slang/warp/warp_grid.slang) |
| 2x2 depth splatting [2, 3] | `--splat-kernel corner2x2` | [`warp/warp_forward.slang`](../assets/shaders/slang/warp/warp_forward.slang) |
| Single-layer iterative depth warping [4, 5] | `--warp-method iterative` | [`warp/iterative_depth_search.slang`](../assets/shaders/slang/warp/iterative_depth_search.slang) |

The baselines are our implementations, written for this comparison; none of them is the code of
the cited authors.

- Mesh warping draws a regular triangle grid with one vertex per source pixel (`--grid-size 1`),
  the densest and therefore the most accurate and the most expensive setting. The adaptive
  subdivision of Didyk et al. [6] and Schollmeyer et al. [7] is not implemented; `--grid-size`
  selects a coarser regular grid.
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
the source visibility test and the column search that were added after the paper (see
[CHANGES.md](CHANGES.md)). Mesh warping has no backward pass: it rasterizes the grid and takes
the depth guide of a hole from the triangles stretched across it.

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
