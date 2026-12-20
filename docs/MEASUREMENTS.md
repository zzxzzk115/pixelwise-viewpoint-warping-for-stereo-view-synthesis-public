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

Expected output of the script without arguments on an NVIDIA RTX 4080 SUPER:

| Method | PSNR (dB) | FLIP | Paper PSNR (dB) | Paper FLIP |
| --- | --- | --- | --- | --- |
| Mesh-based warping | 37.357 | 0.0190 | 37.334 | 0.01862 |
| 2x2 depth splatting | 33.961 | 0.0215 | 33.886 | 0.02125 |
| Iterative depth (single layer) | 37.104 | 0.0188 | 37.009 | 0.01878 |
| Ours | 37.671 | 0.0182 | 37.686 | 0.01819 |

The SSIM column of the script comes from the application's own metric pass and is not
comparable with the SSIM values of the paper, which were computed from the saved images.
