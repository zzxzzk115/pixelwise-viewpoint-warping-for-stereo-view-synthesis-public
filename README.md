# Pixel-wise Viewpoint Warping for Stereo View Synthesis

Source code for the paper

> Kexuan Zhang, Markus Billeter, Gordon D. Love, and Rafael Kuffner dos Anjos.
> *Pixel-wise Viewpoint Warping for Stereo View Synthesis.*
> IEEE Transactions on Visualization and Computer Graphics.

![Both eye views synthesized from a central image](media/teaser.jpg)

*Stereo view synthesis from a single rendered image. Both eye views are generated from a central
image by compute-based warping, which reduces the warping offset per eye. The warped results
(bottom corners) contain disoccluded regions, highlighted in magenta, which the depth-aware
inpainting fills. (Fig. 1 of the paper.)*

The repository contains a small Vulkan renderer that implements the method, the baselines it is
compared against, and the measurements reported in the paper.

The tag [`tvcg-2026`](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/tree/tvcg-2026)
is the implementation that corresponds to the paper. The `main` branch adds improvements made
after acceptance; they are listed under [Changes since the paper](#changes-since-the-paper).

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

| Baseline | Selected with | Shader |
| --- | --- | --- |
| Direct stereo rendering | `--warp-mode none` | |
| Graphics-based (mesh) warping | `--warp-method graphics` | [`warp/warp_grid.slang`](assets/shaders/slang/warp/warp_grid.slang) |
| 2x2 depth splatting | `--splat-kernel corner2x2` | [`warp/warp_forward.slang`](assets/shaders/slang/warp/warp_forward.slang) |
| Single-layer iterative depth warping | `--warp-method iterative` | [`warp/iterative_depth_search.slang`](assets/shaders/slang/warp/iterative_depth_search.slang) |

The C++ side lives in [`source/app`](source/app): render passes in `src/passes`, the warp and
inpainting stages in `src/stages`, and the three application modes in `src/modes`.

## Requirements

- A Vulkan-capable GPU on Windows and Linux. The graphics-based baseline needs geometry shaders.
  The measurements in the paper were taken on an NVIDIA RTX 4080 SUPER under Windows 11. On
  macOS the build selects the Metal backend; it is compiled in continuous integration but has
  not been run, and Metal has no geometry shaders.
- [xmake](https://xmake.io) and a C++23 compiler (MSVC 2022 on Windows, GCC or Clang on Linux).
- For VR output, an OpenXR runtime. Without one, `--sim` uses a desktop stereo rig.

Dependencies are fetched and built by xmake on first configuration.

## Build

```bash
git clone https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public.git
cd pixelwise-viewpoint-warping-for-stereo-view-synthesis-public
xmake f -m release -y
xmake build -y pvw
```

Shaders are written in Slang and cooked into `assets/shaders/pvw.vshlib` during the build.
`scripts/build.ps1` (Windows) and `scripts/build.sh` (Linux) run the same two commands.

Configuring with `--pvw_bundle_assets=y` copies the shader library, the camera tracks and the
lookup textures next to the executable, which then finds them relative to its own location. The
release workflow builds such packages for Windows and Linux.

## Scenes

```powershell
scripts\fetch_assets.ps1
```

(or `scripts/fetch_assets.sh` on Linux) downloads the scenes of the paper (about 2.6 GB) from the
[release page](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/releases/tag/assets-v1),
verifies their checksums and extracts them to `assets/models/`.

The script is optional. When the models of the selected scene profile are missing, the program
downloads the archives it needs from the same release, verifies them and extracts them before
loading; the window shows the progress and stays responsive. A failed transfer is retried and
continues where it stopped, also after the program was closed. `--no-asset-download` turns this off
and `--asset-url <url>` names another location that serves the archives.

| Scene profile | Models | Original |
| --- | --- | --- |
| `intel-sponza-study` | `Intel_Sponza`, `Ehrengrab_Johannes_Benk` | Sponza 2022 from the [Intel Sample Library](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html) (F. Meinl, A. Kaplanyan; CC BY 4.0); [Ehrengrab Johannes Benk](https://sketchfab.com/3d-models/ehrengrab-johannes-benk-d33712df3716461bba26a589711b8ec5) by noe-3d.at (CC0) |
| `intel-sponza-tree` (default) | the above and `Intel_Sponza_Tree` | Cypress tree add-on of the Intel Sample Library (CC BY 4.0) |
| `bistro` | `BistroOfficial/BistroExterior.fbx` with its textures | [Amazon Lumberyard Bistro](https://developer.nvidia.com/orca/amazon-lumberyard-bistro) (ORCA, CC BY 4.0), exterior scene; downloaded by `fetch_assets` with `-Bistro` (`--bistro`) |

The Sponza scenes and the statue are adaptations of the originals: each was imported into Blender
and exported as glTF 2.0. Bistro is the unmodified exterior scene of version 5.2 with the textures
it uses. The license and credits of the original are in each model directory.

Any glTF file can be loaded with `--scene <path>`. To keep the assets outside the repository,
pass `--pvw_asset_root=<dir>` to `xmake f` (or `--asset-root <dir>` at run time), where `<dir>`
contains `models/` and `textures/`.

The first time a scene is loaded, its textures are compressed and cached (about 2 GB for the
default scene, in `%LOCALAPPDATA%\vrf` on Windows). This takes about a minute and a half, during
which the window shows the loading progress; later runs load in about ten seconds.

The Bistro views use an environment map,
[`citrus_orchard_puresky_4k.hdr`](https://polyhaven.com/a/citrus_orchard_puresky) (Poly Haven,
CC0), passed with `--sky --env-map <path>`. `scripts\fetch_assets.ps1 -Bistro` also downloads
the Bistro scene (0.6 GB) and the environment map, to `assets/models/BistroOfficial` and
`assets/textures/environment`.

## Running

```bash
# Interactive viewer, left eye rendered and warped to the right eye (the default).
xmake run pvw --sim

# Center warping.
xmake run pvw --sim --warp-mode center

# Baselines.
xmake run pvw --sim --warp-method graphics
xmake run pvw --sim --warp-method iterative
xmake run pvw --sim --splat-kernel corner2x2

# VR (OpenXR). With --sim the same mode runs on the desktop stereo rig.
xmake run pvw --mode vr
```

Frequently used options (`xmake run pvw --help` lists all of them):

| Option | Meaning |
| --- | --- |
| `--warp-mode none \| left-to-right \| right-to-left \| center` | Direct stereo, lateral warping, or center warping |
| `--warp-method compute \| graphics \| iterative` | Our method or a baseline |
| `--wider-reference <s>` | Source widening *s* |
| `--center-alpha <a>` | Center-view field-of-view factor (Table I) |
| `--headset-profile valve-index \| pimax-crystal \| pimax-8kx` | Per-eye resolution and projection of a headset |
| `--no-depth-filling`, `--no-repair-silhouette-depth`, `--point-sampling` | Component ablations |
| `--scene-profile`, `--scene`, `--camera-pos`, `--camera-yaw`, `--camera-pitch` | Scene and viewpoint |
| `--render-width`, `--render-height` | Per-eye resolution |
| `--debug-view forward \| filled \| corrected \| warp \| warp-holes \| pullpush` | Show an intermediate result |
| `--dump-intermediates <prefix>` | With `--max-frames`: also write the error map and every intermediate result to `<prefix><name>.bmp` |
| `--max-frames <n>`, `--dump-frame <file.bmp>`, `--dump-view <panel>` | Run a fixed number of frames and save an image |

## Measurements

Image quality. With `--live-metrics` (or `--error-map`) the viewer compares the synthesized eye
against the same eye rendered directly and logs PSNR, SSIM and FLIP for the full image and for
the hole region:

```bash
xmake run pvw --sim --scene-profile intel-sponza-study --error-map --max-frames 40
```

Timing. The benchmark mode plays a camera track, measures every pass on the GPU, and writes a
CSV with one row per configuration and a per-pass breakdown:

```bash
xmake run pvw --mode benchmark --sim --benchmark-run --headset-profile pimax-crystal \
  --camera-track assets/camera_tracks/intel_sponza_hall.track --benchmark-output timings.csv
```

Method comparison. `scripts/reproduce_quality_table.ps1` (or `reproduce_quality_table.sh`, which
needs `python3` and writes the same values) reproduces the full-image comparison at
the first Sculpture viewpoint of supplementary Table 3: graphics-based warping, 2x2 depth
splatting, single-layer iterative depth warping and our method at 3234 x 3826 per eye with
*s* = 0.35. It saves the images and writes the scores to `results/quality_table.csv`. For figures
it also writes `results/quality_table.json` (the same scores, the scores over the hole region and
the image file names) and, per method, the intermediate images in `results/intermediate/`:
forward-projected depth, depth after scanline filling, depth after outlier correction, the
warped image before inpainting with and without the holes marked, and the FLIP error map.

`-Viewpoints all` (`--viewpoints all`), or a comma-separated list of `sculpture-a`, `teaser`,
`bistro-pipeline`, `bistro-balcony` and `bistro-balcony-near`, renders further viewpoints
instead: the one above, those of Fig. 1 and Fig. 2, and the two ends of the near-field sequence
of the supplementary video. Each gets the same files in `results/<id>/`, and
`results/viewpoints.json` lists them with their camera settings. The Bistro viewpoints need
`fetch_assets -Bistro`.

`-Center` (`--center`) adds center warping for each viewpoint, in a `center/` directory next to
its other files: both eyes synthesized from one view at the head center (alpha = 1.05, z-offset
0.5, no source widening), each compared with the same eye rendered directly. Its
`quality_table.json` holds the scores per method and eye. `--center-eye left` makes the metrics
and the intermediate views of the application follow the left eye instead of the right.

Expected output of the script without arguments on an NVIDIA RTX 4080 SUPER:

| Method | PSNR (dB) | FLIP | Paper PSNR (dB) | Paper FLIP |
| --- | --- | --- | --- | --- |
| Mesh-based warping | 37.357 | 0.0190 | 37.334 | 0.01862 |
| 2x2 depth splatting | 33.961 | 0.0215 | 33.886 | 0.02125 |
| Iterative depth (single layer) | 37.104 | 0.0188 | 37.009 | 0.01878 |
| Ours | 37.671 | 0.0182 | 37.686 | 0.01819 |

The SSIM column of the script comes from the application's own metric pass and is not
comparable with the SSIM values of the paper, which were computed from the saved images.

Temporal consistency. `--flicker-csv <file>` records the frame-to-frame change of the image
error along a camera track:

```bash
xmake run pvw --sim --scene-profile intel-sponza-study --max-frames 480 \
  --camera-track assets/camera_tracks/intel_sponza_flicker_study.track --flicker-csv flicker.csv
```

## Changes since the paper

None in this version.

## Differences from the paper and known limitations

Metrics computed by the application. The quality values that the application logs are not the
values of the paper. PSNR and SSIM are evaluated on linear colour before the display transfer
function, and FLIP assumes 67.02 pixels per degree. The paper computed all three from the saved
images in display RGB (gamma 2.2), with FLIP at 3826 / 70 pixels per degree. For this reason
`scripts/reproduce_quality_table.ps1` recomputes PSNR from the saved images.

Hole encoding. A hole stores its depth guide in the alpha channel, where values up to 0.5 mean
a valid pixel. A hole whose guide depth is 0.5 or less, that is, next to geometry within about
twice the near-plane distance, is therefore treated as valid and stays black. The warped image
is a 16-bit floating-point texture, so guide depths are quantized to about 5e-4; beyond roughly
2 m this is coarser than the depth tolerance of the first pull-push level.

Virtual reality. While a scene is loading the application submits no frames to an active
OpenXR session, so changing the scene inside a session stalls the headset until the scene is
ready. The OpenXR path has not been tested for this release.

Closing the window while the textures are being compressed on the first run takes effect only
when the current model is finished.

## Citation

```bibtex
@article{zhang2026pixelwise,
  author  = {Zhang, Kexuan and Billeter, Markus and Love, Gordon D. and dos Anjos, Rafael Kuffner},
  title   = {Pixel-wise Viewpoint Warping for Stereo View Synthesis},
  journal = {IEEE Transactions on Visualization and Computer Graphics},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). Scenes and environment maps are subject
to the licenses of their respective authors.

The lookup tables `assets/textures/ltc_1.dds` and `ltc_2.dds` are from Heitz et al.,
*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines* (2016).
