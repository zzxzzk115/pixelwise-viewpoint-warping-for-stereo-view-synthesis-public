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

# VR (OpenXR). With --sim the same mode runs on the desktop stereo rig.
xmake run pvw --mode vr
```

## Options

Frequently used options (`xmake run pvw --help` lists all of them):

| Option | Meaning |
| --- | --- |
| `--warp-mode none \| left-to-right \| right-to-left \| center` | Direct stereo, lateral warping, or center warping |
| `--warp-method compute \| graphics \| iterative` | Our method or a baseline |
| `--wider-reference <s>` | Source widening *s* |
| `--grid-size <n>` | Mesh warping: source pixels per grid cell |
| `--center-alpha <a>` | Center-view field-of-view factor (Table I) |
| `--headset-profile valve-index \| pimax-crystal \| pimax-8kx` | Per-eye resolution and projection of a headset |
| `--no-depth-filling`, `--no-repair-silhouette-depth`, `--point-sampling` | Component ablations |
| `--scene-profile`, `--scene`, `--camera-pos`, `--camera-yaw`, `--camera-pitch` | Scene and viewpoint |
| `--render-width`, `--render-height` | Per-eye resolution |
| `--debug-view forward \| filled \| corrected \| warp \| warp-holes \| pullpush` | Show an intermediate result |
| `--debug-view write-count` | Compute warping: show the depth updates (atomic minimums) the forward pass issued to each target pixel; `--dump-view "Write count"` saves the counts (see [MEASUREMENTS.md](MEASUREMENTS.md#write-counts)) |
| `--dump-intermediates <prefix>` | With `--max-frames`: also write the error map and every intermediate result to `<prefix><name>.bmp` |
| `--max-frames <n>`, `--dump-frame <file.bmp>`, `--dump-view <panel>` | Run a fixed number of frames and save an image |
| `--hole-mask <file.bmp>` | Score the hole region over this mask instead of the method's own holes |
| `--batch <file>` | Run each line of the file as one run with these further arguments, in one process that loads the scene once; a line `union <out.bmp> <in.bmp>...` writes the union of hole masks |
| `--headless` | No window and no UI; the frames are rendered offscreen (needs `--render-width` and `--render-height`) |

The options that measure image quality and timing are described in
[MEASUREMENTS.md](MEASUREMENTS.md).
