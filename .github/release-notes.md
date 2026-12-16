Prebuilt packages of the renderer for the paper *Pixel-wise Viewpoint Warping for Stereo View
Synthesis* (IEEE TVCG), built from the `main` branch. The [project page](https://zzxzzk115.github.io/pixelwise-viewpoint-warping-project-page/) has an
overview of the method and a live demo in the browser. They include the improvements made after
publication, which are listed in [Changes since the paper](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/blob/main/docs/CHANGES.md). The
sources of the implementation that corresponds to the paper are at the tag
[`tvcg-2026`](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/tree/tvcg-2026).

Each package contains the executable, the cooked shader library, the
camera tracks and the lookup textures. The scenes are not included: the program downloads the
default scene (about 2.6 GB) from the `assets-v1` release on first use and caches its compressed
textures (about 2 GB).

| Package | Platform | Graphics API |
| --- | --- | --- |
| `windows-x64` | Windows 10 or 11, x64 | Vulkan |
| `linux-x64` | Ubuntu 24.04 or newer, x64 (built on Ubuntu 24.04) | Vulkan |
| `macos-arm64` | macOS on Apple silicon | Metal |

Run the viewer from the unpacked directory:

```
pvw                        # with an OpenXR runtime (headset or simulator)
pvw --mode vr --enter-vr   # the same, rendering both eyes to the headset at once
pvw --sim                  # without an OpenXR runtime
```

Without `--sim` the program loads the active OpenXR runtime and creates its Vulkan device (Metal
on macOS) through it; `--mode vr` then renders to the headset after Enter VR. `--sim` skips OpenXR
and simulates the two eyes on the desktop.
[docs/CLI.md](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/blob/main/docs/CLI.md) lists the options, and [docs/MEASUREMENTS.md](https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/blob/main/docs/MEASUREMENTS.md)
the measurements. The scripts that reproduce the method comparison are in the source repository and use a build from
source.

Requirements: a GPU with Vulkan and geometry shader support on Windows and Linux, the Vulkan
loader (`libvulkan1` on Ubuntu) on Linux, and an Apple silicon Mac on macOS.

The executables are not signed. Windows may show a SmartScreen warning ("More info", then "Run
anyway"). On macOS, remove the quarantine attribute after unpacking:

```
xattr -dr com.apple.quarantine pvw-*-macos-arm64
```
