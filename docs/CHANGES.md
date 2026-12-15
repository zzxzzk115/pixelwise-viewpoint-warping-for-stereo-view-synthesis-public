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

Virtual reality. While a scene is loading the application submits no frames to an active OpenXR
session, so changing the scene inside a session stalls the headset until the scene is ready. The
OpenXR path has been tested with a headset, and on Windows with the Meta XR Simulator 83 in
--mode vr with lateral and center warping, the three baselines and direct rendering, in both
scenes. One of 48 runs with the simulator, Bistro with center warping, stopped with a heap
corruption a few frames into the session; the same configuration did not fail again in 16
further runs, nor in 10 runs on the desktop rig, and the cause is not known. On macOS the build
binds its Metal device to OpenXR (vrf v0.1.6, `XR_KHR_metal_enable`); the macOS package has been
tested on an Apple silicon MacBook Pro, with the Meta XR Simulator and with `--sim`.

Closing the window while the textures are being compressed on the first run takes effect only
when the current model is finished.
