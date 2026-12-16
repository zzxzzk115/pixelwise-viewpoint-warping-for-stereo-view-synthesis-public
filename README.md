# Pixel-wise Viewpoint Warping for Stereo View Synthesis

[![Project page](https://img.shields.io/badge/project-page-orange)](https://zzxzzk115.github.io/pixelwise-viewpoint-warping-project-page/)
[![CI](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public?sort=semver&include_prereleases)](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/releases)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTVCG.2026.3764782-blue)](https://doi.org/10.1109/TVCG.2026.3764782)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Paper version](https://img.shields.io/badge/paper%20version-tvcg--2026-informational)](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/tree/tvcg-2026)

Source code for the paper

> Kexuan Zhang, Markus Billeter, Gordon D. Love, and Rafael Kuffner dos Anjos.
> *Pixel-wise Viewpoint Warping for Stereo View Synthesis.*
> IEEE Transactions on Visualization and Computer Graphics.
> [doi:10.1109/TVCG.2026.3764782](https://doi.org/10.1109/TVCG.2026.3764782)

The [project page](https://zzxzzk115.github.io/pixelwise-viewpoint-warping-project-page/) has an overview of the method and a [live demo](https://zzxzzk115.github.io/pixelwise-viewpoint-warping-project-page/#live-demo)
that runs the pipeline in the browser with WebGPU.

![Both eye views synthesized from a central image](media/teaser.jpg)

*Stereo view synthesis from a single rendered image. Both eye views are generated from a central
image by compute-based warping, which reduces the warping offset per eye. The warped results
(bottom corners) contain disoccluded regions, highlighted in magenta, which the depth-aware
inpainting fills. (Fig. 1 of the paper.)*

The repository contains a small Vulkan renderer that implements the method, the baselines it is
compared against, and the measurements reported in the paper.

The tag [`tvcg-2026`](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/tree/tvcg-2026)
is the implementation that corresponds to the paper, with two additions to the measurement
scripts that leave the method unchanged: the hole region is scored as in the paper, and the runs
of a viewpoint share one process. The `main` branch adds improvements made after acceptance;
all are listed under [Changes since the paper](docs/CHANGES.md).

## Overview

One eye (lateral warping) or a center view (center warping) is rendered conventionally. The
other view or views are synthesized in four stages:

![The four stages of the pipeline](media/pipeline.png)

*(a) Forward warping projects the source depth into the target view; holes are shown in magenta.
(b) Depth filling repairs isolated one-pixel gaps and keeps the hole flags elsewhere.
(c) Backward reconstruction samples the source image, guided by the warped depth.
(d) Depth-aware pull-push inpainting fills the remaining holes. (Fig. 2 of the paper.)*

| Stage | Paper | Shader |
| --- | --- | --- |
| Forward depth projection | Sec. IV-A, Alg. 1 | [`warp/warp_forward.slang`](assets/shaders/slang/warp/warp_forward.slang) |
| Scanline depth filling | Sec. IV-B, Alg. 2 | [`warp/depth_scanline_fill.slang`](assets/shaders/slang/warp/depth_scanline_fill.slang) |
| Backward color reconstruction and outlier correction | Sec. IV-C, IV-D, Alg. 3 | [`warp/warp_backward.slang`](assets/shaders/slang/warp/warp_backward.slang) |
| Depth-aware pull-push inpainting | Sec. V-D, Alg. 4 | [`inpaint/pull.slang`](assets/shaders/slang/inpaint/pull.slang), [`inpaint/push.slang`](assets/shaders/slang/inpaint/push.slang) |

Algorithm numbers refer to the supplementary material.

Baselines:

| Baseline | After | Selected with | Shader |
| --- | --- | --- | --- |
| Direct stereo rendering | | `--warp-mode none` | |
| Graphics-based (mesh) warping | Mark et al. 1997 | `--warp-method graphics` | [`warp/warp_grid.slang`](assets/shaders/slang/warp/warp_grid.slang) |
| 2x2 depth splatting | Rusinkiewicz and Levoy 2000, Westover 1990 | `--splat-kernel corner2x2` | [`warp/warp_forward.slang`](assets/shaders/slang/warp/warp_forward.slang) |
| Single-layer iterative depth warping | Bowles et al. 2012, Lee et al. 2018 | `--warp-method iterative` | [`warp/iterative_depth_search.slang`](assets/shaders/slang/warp/iterative_depth_search.slang) |

The baselines are our implementations. [docs/BASELINES.md](docs/BASELINES.md) describes their
configuration, what they share with our method, and the publications they follow.

The C++ side lives in [`source/app`](source/app): render passes in `src/passes`, the warp and
inpainting stages in `src/stages`, and the three application modes in `src/modes`.

## Getting started

```bash
git clone https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public.git
cd pixelwise-viewpoint-warping-for-stereo-view-synthesis-public
xmake f -m release -y
xmake build -y pvw
xmake run pvw          # with an OpenXR runtime: a headset or a simulator
xmake run pvw --sim    # without one
```

This needs [xmake](https://xmake.io), a C++23 compiler and a Vulkan-capable GPU. The first run
downloads the default scene (about 2.6 GB). Without `--sim` the program loads the active OpenXR
runtime and creates its Vulkan device through it, so that `--mode vr` renders to a headset or to
a simulator such as the Meta XR Simulator; `--sim` skips OpenXR and simulates the two eyes on the
desktop, for a machine with neither (see [docs/CLI.md](docs/CLI.md#openxr-and-the-desktop-rig)). `scripts/reproduce_quality_table.ps1` (or `.sh`)
then reproduces the method comparison of the paper.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/BUILD.md](docs/BUILD.md) | Requirements, build and packaging |
| [docs/SCENES.md](docs/SCENES.md) | Scenes, their sources and licenses, and how they are downloaded |
| [docs/BASELINES.md](docs/BASELINES.md) | The baselines: configuration, what they share with our method, references |
| [docs/CLI.md](docs/CLI.md) | Running the viewer, the baselines and VR; command-line options |
| [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) | Image quality, timing and flicker measurements; the script that reproduces the method comparison and its expected output |
| [docs/CHANGES.md](docs/CHANGES.md) | Changes since the paper, differences from it and known limitations |
| [REPLICABILITY.txt](REPLICABILITY.txt) | Step-by-step instructions for replicating one result on a clean Windows machine |

## Citation

```bibtex
@article{zhang2026pixelwise,
  author  = {Zhang, Kexuan and Billeter, Markus and Love, Gordon D. and dos Anjos, Rafael Kuffner},
  title   = {Pixel-wise Viewpoint Warping for Stereo View Synthesis},
  journal = {IEEE Transactions on Visualization and Computer Graphics},
  year    = {2026},
  doi     = {10.1109/TVCG.2026.3764782}
}
```

## License

The code is released under the [MIT License](LICENSE). Scenes and environment maps are subject
to the licenses of their respective authors.

The lookup tables `assets/textures/ltc_1.dds` and `ltc_2.dds` are from Heitz et al.,
*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines* (2016).
