# Measurements

## Image quality

With `--live-metrics` (or `--error-map`) the viewer compares the synthesized eye
against the same eye rendered directly and logs PSNR, SSIM and FLIP for the full image and for
the hole region:

```bash
xmake run pvw --sim --scene-profile intel-sponza-study --error-map --max-frames 40
```

The hole region is the method's own holes, unless `--hole-mask <bmp>` gives another mask. Hole
SSIM averages the SSIM map over the region; its windows extend past it.

## Timing

The benchmark mode plays a camera track, measures every pass on the GPU, and writes a
CSV with one row per configuration and a per-pass breakdown:

```bash
xmake run pvw --mode benchmark --sim --benchmark-run --headset-profile pimax-crystal \
  --camera-track assets/camera_tracks/intel_sponza_hall.track --benchmark-output timings.csv
```

## Scores along a camera track

`--metrics-csv <file>` scores every frame instead of sampling on an interval and writes one line
per frame: PSNR, SSIM, FLIP and RMSE over the frame and over the method's own holes, and the
number of hole pixels. With `--camera-track` the scores follow the track, frame by frame, and
their mean is the score of the sequence:

```bash
xmake run pvw --sim --headless --render-width 3234 --render-height 3826 --camera-fov 70 \
  --warp-mode left-to-right --wider-reference 0.35 --max-frames 602 \
  --camera-track assets/camera_tracks/intel_sponza_hall.track --metrics-csv scores.csv
```

The frame column is the index of the scored frame, counted from 0; `--dump-sequence 1` numbers
the frames it writes from 1. Each frame waits for the GPU, so the frame times of such a run are
not representative. The hole scores of this file are taken on each method's own holes, unless
`--hole-mask` gives a mask.

To score the methods on a shared hole region along a track, as the method comparison below does
for one view, give `--hole-mask` a path with a run of `#`, such as `union/u_####.bmp`: the run
stands for the frame index of the CSV, zero-padded to its length, and each frame is scored on its
own mask. The masks can be written by a run per method with `--error-map --metrics-csv <file>
--dump-view "Hole mask" --dump-frame <prefix>.bmp --dump-sequence 1`, which writes the method's
hole mask of every frame (numbered from 1, so file *n* is frame *n* - 1); their union per frame
is the shared region. 1- and 8-bit BMPs are read, so a sequence of masks can be stored at one bit
per pixel.

## Write counts

`--debug-view write-count` counts the depth updates (atomic minimums, Eq. 1) that the forward
pass issues to each target pixel in the current frame, as the write-count captures of
supplementary Sec. 5 do. Our method issues one update per source pixel that lands in the
target image; the 2x2 depth splatting baseline (`--splat-kernel corner2x2`) issues up to four.
`--dump-view "Write count"` saves the counts as a grayscale BMP whose channels hold the count,
clamped to 255; a pixel with count 0 received no update and is a hole of the forward pass. For
the Sculpture viewpoint of the method comparison below:

```bash
xmake run pvw --sim --headless --scene-profile intel-sponza-tree --area-light-profile none \
  --render-width 3234 --render-height 3826 --camera-fov 70 --warp-offset 0.065 --no-ssr \
  --warp-mode left-to-right --wider-reference 0.35 --warp-method compute --max-frames 32 \
  --debug-view write-count --dump-view "Write count" --dump-frame ours_write_count.bmp
```

Adding `--splat-kernel corner2x2` gives the counts of 2x2 depth splatting. The counter is a
separate variant of the forward shader, used only while this view is selected, so it does not
change the result and is not part of any timing.

## Temporal consistency

`--flicker-csv <file>` records the frame-to-frame change of the image
error along a camera track:

```bash
xmake run pvw --sim --scene-profile intel-sponza-study --max-frames 480 \
  --camera-track assets/camera_tracks/intel_sponza_flicker_study.track --flicker-csv flicker.csv
```

## Method comparison

`scripts/reproduce_quality_table.ps1` (or `reproduce_quality_table.sh`, which
needs `python3` and writes the same values) reproduces the full-image comparison at
the first Sculpture viewpoint of supplementary Table 3: graphics-based warping, 2x2 depth
splatting, single-layer iterative depth warping and our method at 3234 x 3826 per eye with
*s* = 0.35. It saves the images and writes the scores to `results/quality_table.csv`. For figures
it also writes `results/quality_table.json` (the same scores, the scores over the hole region and
the image file names) and, per method, the intermediate images in `results/intermediate/`:
forward-projected depth, depth after scanline filling, depth after outlier correction, the
warped image before inpainting with and without the holes marked, the FLIP error map and the
method's hole mask.

As in the paper (Sec. VII), the hole scores of every method are taken over one region, the union
of the holes that the four methods of the paper leave to inpainting (`results/hole_mask.bmp`),
so that they cover the same pixels; scored over its own holes, a method that leaves fewer holes
would be scored on fewer, and harder, pixels. The script runs those four methods first, merges
their masks, and scores every method over the union with `--hole-mask`. `Hole_px` remains the
count of the method's own holes.

The runs of a viewpoint are executed in one process with `--batch` and `--headless`, which load
the scene once and render without a window. Each run starts from a newly attached mode and gives
the same images as a separate process.

After those four methods the table lists mesh warping with coarser grids: the regular grid with
cells of 2, 4, 8 and 16 source pixels (`--grid-size`), and the
[adaptive grid](BASELINES.md#coarser-and-adaptive-grids) whose largest cells have those sizes, with
the depth-range and the collinearity criterion. The first
row, "1:1 grid", is the mesh baseline of the paper, with one vertex per source pixel.
For the mesh rows the column `Grid_cells_pct` (`grid_cells` and `grid_cells_percent` in the JSON
file) gives the number of grid cells drawn, in percent of the cells of the 1:1 grid.

### Further viewpoints

`-Viewpoints all` (`--viewpoints all`), or a comma-separated list of `sculpture-a`, `teaser`,
`bistro-pipeline`, `bistro-balcony` and `bistro-balcony-near`, renders further viewpoints
instead: the one above, those of Fig. 1 and Fig. 2, and the two ends of the near-field sequence
of the supplementary video. Each gets the same files in `results/<id>/`, and
`results/viewpoints.json` lists them with their camera settings. The Bistro viewpoints need
`fetch_assets -Bistro`.

### Center warping

`-Center` (`--center`) adds center warping for each viewpoint, in a `center/` directory next to
its other files: both eyes synthesized from one view at the head center (alpha = 1.05, z-offset
0.5, no source widening), each compared with the same eye rendered directly. Its
`quality_table.json` holds the scores per method and eye. `--center-eye left` makes the metrics
and the intermediate views of the application follow the left eye instead of the right.

### Expected output

Expected output of the script without arguments, measured on an NVIDIA RTX 4090 Laptop GPU:

| Method | PSNR (dB) | FLIP | Grid cells (%) | Paper PSNR (dB) | Paper FLIP |
| --- | --- | --- | --- | --- | --- |
| Mesh-based warping (1:1 grid) | 37.471 | 0.0189 | 100 | 37.334 | 0.01862 |
| 2x2 depth splatting | 37.972 | 0.0179 | | 33.886 | 0.02125 |
| Iterative depth (single layer) | 37.536 | 0.0183 | | 37.009 | 0.01878 |
| Ours | 38.416 | 0.0176 | | 37.686 | 0.01819 |
| Mesh-based warping (1:2 grid) | 36.565 | 0.0201 | 25.01 | | |
| Mesh-based warping (1:4 grid) | 35.521 | 0.0213 | 6.26 | | |
| Mesh-based warping (1:8 grid) | 34.204 | 0.0232 | 1.57 | | |
| Mesh-based warping (1:16 grid) | 33.047 | 0.0259 | 0.39 | | |
| Mesh-based warping (depth-range adaptive grid up to 1:2) | 37.475 | 0.0189 | 29.90 | | |
| Mesh-based warping (depth-range adaptive grid up to 1:4) | 37.474 | 0.0189 | 14.40 | | |
| Mesh-based warping (depth-range adaptive grid up to 1:8) | 37.473 | 0.0189 | 11.28 | | |
| Mesh-based warping (depth-range adaptive grid up to 1:16) | 37.472 | 0.0190 | 10.81 | | |
| Mesh-based warping (collinearity adaptive grid up to 1:2) | 37.481 | 0.0189 | 28.24 | | |
| Mesh-based warping (collinearity adaptive grid up to 1:4) | 37.480 | 0.0189 | 11.84 | | |
| Mesh-based warping (collinearity adaptive grid up to 1:8) | 37.480 | 0.0189 | 8.57 | | |
| Mesh-based warping (collinearity adaptive grid up to 1:16) | 37.479 | 0.0189 | 8.14 | | |

The rows with coarser grids were not part of the paper, which compares against the 1:1 grid.
A coarser regular grid loses accuracy everywhere. The adaptive grids keep one-pixel cells
wherever a cell may not be kept whole at a tolerance of half a target pixel, so their scores
stay close to those of the 1:1 grid. The collinearity criterion keeps planar cells whole at any
slant and draws fewer cells than the depth-range criterion here; at the viewpoint
`bistro-balcony-near`, close to slanted surfaces, it draws 4.99% of the cells of the 1:1 grid
at the largest cell size, against 20.41%.

The difference from the published values comes mostly from the changes made after
publication.

- Inpainting, all methods: when a hole pixel is filled from the coarser level, coarse texels
  in front of its depth guide are left out of the filtering (`sampleCoarse` in
  [`inpaint/push.slang`](../assets/shaders/slang/inpaint/push.slang)). Before the change, occluder
  color spread into the hole along silhouettes, and the script gave 37.357, 33.961, 37.104 and
  37.671 dB; after it the three baselines give 37.480, 33.997 and 37.108 dB.
- Backward pass ([`warp/warp_backward.slang`](../assets/shaders/slang/warp/warp_backward.slang)):
  a target pixel whose back-projected point is hidden in the source view becomes a hole, and
  the depth guide of a hole pixel is also searched along its column (`columnGuide`), so that a
  surface ending at the hole does not spread into it. Both steps act on the warped depth,
  whichever method produced it, so they apply to every method that uses the backward pass:
  they raised our method to 38.281 dB, 2x2 depth splatting to 37.868 dB and iterative depth
  warping to 37.333 dB. Mesh warping has no backward pass and is unchanged.
- Pull-push ([`inpaint/pull.slang`](../assets/shaders/slang/inpaint/pull.slang),
  [`inpaint/push.slang`](../assets/shaders/slang/inpaint/push.slang)): the levels are read at
  integer texel indices instead of with a point sampler. At odd level extents the samples fall
  on texel borders, which GPUs resolve differently; a border now always belongs to the texel
  before it. This makes the results the same on every GPU; before it the script gave 37.480,
  37.868, 37.333 and 38.281 dB, after it 37.471, 37.920, 37.348 and 38.338 dB.
- Backward pass: a depth guide that the source view contradicts is replaced by a farther one
  that the source supports (`consistentGuide`), searched in the four directions instead of along
  the column only (see [CHANGES.md](CHANGES.md)). This gives the values above; mesh warping is
  unchanged.

The SSIM column of the script comes from the application's own metric pass and is not
comparable with the SSIM values of the paper, which were computed from the saved images.
