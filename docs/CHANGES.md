# Changes since the paper and known limitations

## Changes since the paper

The quality script scores the hole region as the paper does. It took the hole scores of each
method over that method's own holes, so the scores of different methods covered different
pixels, and a method that leaves fewer holes was scored on fewer and harder ones. Every method is
now scored over the union of the holes of the four methods of the paper, which is the region of
Table III of the paper. `--hole-mask` gives the application that region; the full-image scores
are unchanged.

`--batch` runs a list of runs in one process, which loads the scene once, and `--headless` renders
without a window, so that the measurements also run on a machine without a display. The quality
script uses both, one process per viewpoint, and gives the same images as before.

Scanline depth filling is evaluated in parallel. The paper's timings were measured with one
thread walking each row; `main` evaluates the same algorithm with 256 threads per row (a prefix
maximum finds the last valid pixel before each hole). The output is identical bit for bit. On an
NVIDIA RTX 4080 SUPER the pass takes 0.03 ms instead of 0.25 ms at 1440 x 1600 per eye, and
0.17 ms instead of 1.18 ms at 3234 x 3826.

The outlier correction of the backward pass (Sec. IV-D) also tests pixels at the far plane. In
the paper it tests finite depths only, so a source sky pixel that lands in a gap of a magnified
near surface kept its depth and the sky color: close to the railing at the viewpoint
`bistro-balcony-near`, rows of sky-colored pixels appeared on the railing. Sky cannot be seen
through a surface, and the same test now replaces such a pixel with the depth of the surface
around it. This applies to every method that uses the backward pass; our method gains 0.31 dB
there (28.127 to 28.439 dB). The viewpoint of the expected output below has no sky and is
unchanged.

The baselines use the whole backward pass. The source visibility test and the column search of
the depth guide were at first applied to our method only, which favored it in the comparison:
neither step depends on how the warped depth was obtained. 2x2 depth splatting and iterative
depth warping now use both, which raises them by 3.87 dB and 0.23 dB at the viewpoint of the
quality table.

Single-layer iterative depth warping clamps the depth it stores. Before, a pixel at the far plane
was stored as a hole, so the sky was inpainted instead of warped. Views without visible sky, such
as that of the quality table, are unaffected.

Single-layer iterative depth warping searches the sky. Our implementation gave sky pixels no
motion, which is wrong when the source view is widened: next to geometry the search for a sky
pixel failed, and the hole was inpainted with the color of the geometry. The sky is now a
surface on the far plane with the motion of its projection, like any other pixel. At the
`bistro-balcony` viewpoint this raises the baseline from 21.16 dB to 31.53 dB; views without
visible sky are unaffected. The bound tightening now also follows the pseudocode of Lee et al.
literally (each step replaces the bound instead of intersecting it with the previous one), which
did not change any score we measured.

Mesh warping can use an adaptive grid. `--adaptive-grid` divides the grid only where the source
depth varies, by the depth range of a cell (Didyk et al.) or by the collinearity of its pixels
(Schollmeyer et al.); the regular grid with one vertex per source pixel, which the
paper was measured with, stays the default. An adaptive grid is less accurate than a vertex per
pixel by construction, which is why the paper compares against the latter; the option is there
for readers who want to see the trade-off. See [BASELINES.md](BASELINES.md#coarser-and-adaptive-grids) for the
method and its cost.

Switching the scene in the Controls window applies the settings of the new scene profile: the
shadow camera, the sun, the area lights and the sky, and the camera starts at the spawn pose of
the new scene. They used to stay those of the previous scene, so that Bistro opened from Sponza
kept the area lights of Sponza and no sky. The profiles now also set the sky, which the Bistro
profile draws from its environment map; `--no-sky` turns it off, the Lighting section switches
it at run time, and an environment map that cannot be read leaves the analytic sky model instead
of stopping the program. The method comparison is unchanged.

The two changes that affect the scores of the method comparison are described with its
[expected output](MEASUREMENTS.md#expected-output).

The coarsest level of the pull-push pyramid always holds a color. A pull texel takes no color
when every color of its footprint lies in front of the farthest depth guide; the push step
replaces such texels from the coarser level, which works down from the top, but nothing refines
the top level itself. When it had no color, every hole whose footprints had none up to the top
was filled with black, which showed as gray, stepped blocks after anti-aliasing. A texel without
a contributing color now carries the mean of the colors in its footprint, and the 1 x 1 level
keeps that color. Only views whose top level had no color change; the measurements of the
quality table and the five evaluation viewpoints are unchanged.

The pull-push pyramid is read at integer texel indices instead of with a point sampler. Each
level halves the previous one, rounded down, so at odd extents the pull samples and the coarse
lookups of the push fall exactly on texel borders, and GPUs resolve a border differently:
NVIDIA GPUs take the texel before it, Apple GPUs the texel after it. On an iPhone a hole beside
the sculpture took the yellow of the lit floor near the letters this way. A border now always
belongs to the texel before it, so the pyramid is the same on every GPU. The quality table
changes by up to 0.06 dB (see [MEASUREMENTS.md](MEASUREMENTS.md)); the four 1600 x 1600
viewpoints change by less than 0.01 dB. The version of the paper (tag `tvcg-2026`) keeps the
point sampler, so on GPUs other than NVIDIA its pull-push can differ in single views.

The depth guide of a hole is checked against the source view. Scanline filling takes the guide
from the valid pixel on the far side of the hole; where that pixel belongs to a surface that
ends at the hole, the guide is wrong, and the column search, which looks only up and down,
adopted the nearest farther guide it found. Next to the head of the sculpture of the camera
track `intel_sponza_sculpture_cypress.track` this spread the pale scalp, or blocks of the
column guide, over the curtain behind the head. The backward pass now projects a contradicted
guide into the source: a candidate from the column search or from the valid pixels that end
the hole in the four directions is taken only if the source shows its surface there, or, when
an occluder hides it, shows that surface again just past the occluder's edge. At the viewpoint
of the quality table our method gains 0.08 dB (38.338 to 38.416 dB), 2x2 depth splatting
0.05 dB and iterative depth warping 0.19 dB; mesh warping is unchanged. Over the five
viewpoints, with and without center warping, no score drops by more than 0.011 dB, and over
the two camera tracks the mean PSNR of every method rises by 0.1 to 0.45 dB. The backward pass
is not slower.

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
2 m this is coarser than the depth tolerance of the first pull-push level. Far from the camera a
guide can therefore test as farther than the colors of the same surface; with the change above
this no longer leaves black regions, but such a hole can be filled with the color of a coarse
level.

Virtual reality. While a scene is loading the application submits no frames to an active OpenXR
session, so changing the scene inside a session stalls the headset until the scene is ready. The
OpenXR path has been tested with a headset, and on Windows with the Meta XR Simulator 83 in
--mode vr with lateral and center warping, the three baselines and direct rendering, in both
scenes. One of 48 runs with the simulator, Bistro with center warping, stopped with a heap
corruption a few frames into the session; the same configuration did not fail again in 16
further runs, nor in 10 runs on the desktop rig, and the cause is not known. On macOS the build
binds its Metal device to OpenXR (vrf v0.1.6, `XR_KHR_metal_enable`); the macOS package has been
tested on an Apple silicon MacBook Pro, with the Meta XR Simulator and with `--sim`.

Large disocclusions. A hole is filled only from what the source view shows. Where the source
hides a surface over a large region, as the sculpture's head hides the middle of a curtain and
a window from the left eye during the camera track `intel_sponza_sculpture_cypress.track`, the
hole takes the depth of the right surface but pull-push inpainting can only blur the colors
around it into the region.

Closing the window while the textures are being compressed on the first run takes effect only
when the current model is finished.
