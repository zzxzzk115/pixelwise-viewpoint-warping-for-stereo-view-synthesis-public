# Running the program

```bash
# Interactive viewer, left eye rendered and warped to the right eye (the default).
xmake run pvw --sim

# Center warping.
xmake run pvw --sim --warp-mode center

# Baselines.
xmake run pvw --sim --warp-method graphics
xmake run pvw --sim --warp-method iterative
xmake run pvw --sim --splat-kernel corner2x2

# VR (OpenXR): both eyes to the headset, entering VR at startup.
xmake run pvw --mode vr --enter-vr
```

## OpenXR and the desktop rig

Without `--sim` the program loads the active OpenXR runtime at startup, a headset runtime or a
simulator such as the Meta XR Simulator, and creates its Vulkan device through it, as
`XR_KHR_vulkan_enable2` requires. In `--mode vr` the Enter VR button of the Controls window, or
`--enter-vr` at startup, then starts a session and renders both eyes to the headset; Exit VR
returns to the window. The other modes render to the window only. When no runtime is found, the
program uses the desktop stereo rig.

`--sim` skips OpenXR and always uses the desktop stereo rig, which simulates the two eyes in the
window. Use it on a machine without a headset or simulator, and for measurements, so that an
installed runtime is not started. The examples above pass it for that reason. On macOS the
program creates its Metal device through OpenXR in the same way.

## Options

Frequently used options (`xmake run pvw --help` lists all of them):

| Option | Meaning |
| --- | --- |
| `--warp-mode none \| left-to-right \| right-to-left \| center` | Direct stereo, lateral warping, or center warping |
| `--warp-method compute \| graphics \| iterative` | Our method or a baseline |
| `--wider-reference <s>` | Source widening *s* |
| `--grid-size <n>`, `--adaptive-grid`, `--adaptive-grid-tolerance <px>`, `--adaptive-grid-criterion depth-range\|collinear` | Mesh warping: source pixels per grid cell; with `--adaptive-grid` the largest cell of a grid that is divided where the source depth varies, by the depth range of a cell or the collinearity of its pixels (see [BASELINES.md](BASELINES.md#coarser-and-adaptive-grids)) |
| `--center-alpha <a>` | Center-view field-of-view factor (Table I) |
| `--headset-profile valve-index \| pimax-crystal \| pimax-8kx` | Per-eye resolution and projection of a headset |
| `--no-depth-filling`, `--no-repair-silhouette-depth`, `--point-sampling` | Component ablations |
| `--scene-profile`, `--scene`, `--camera-pos`, `--camera-yaw`, `--camera-pitch` | Scene and viewpoint |
| `--render-width`, `--render-height` | Per-eye resolution |
| `--debug-view forward \| filled \| corrected \| warp \| warp-holes \| pullpush` | Show an intermediate result |
| `--debug-view write-count` | Compute warping: show the depth updates (atomic minimums) the forward pass issued to each target pixel; `--dump-view "Write count"` saves the counts (see [MEASUREMENTS.md](MEASUREMENTS.md#write-counts)) |
| `--dump-intermediates <prefix>` | With `--max-frames`: also write the error map and every intermediate result to `<prefix><name>.bmp` |
| `--max-frames <n>`, `--dump-frame <file.bmp>`, `--dump-view <panel>` | Run a fixed number of frames and save an image |
| `--camera-track <file>`, `--metrics-csv <file>`, `--flicker-csv <file>` | Play a camera track; score every frame, or the frame-to-frame flicker, and write the scores to a CSV file |
| `--hole-mask <file.bmp>` | Score the hole region over this mask instead of the method's own holes; with `--metrics-csv`, a run of `#` in the path is the frame index, for one mask per frame |
| `--batch <file>` | Run each line of the file as one run with these further arguments, in one process that loads the scene once; a line `union <out.bmp> <in.bmp>...` writes the union of hole masks |
| `--headless` | No window and no UI; the frames are rendered offscreen (needs `--render-width` and `--render-height`) |

The options that measure image quality and timing are described in
[MEASUREMENTS.md](MEASUREMENTS.md).
