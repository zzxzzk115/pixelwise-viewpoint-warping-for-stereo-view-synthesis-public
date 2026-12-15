# Building

## Requirements

- A Vulkan-capable GPU on Windows and Linux. The graphics-based baseline needs geometry shaders.
  The measurements in the paper were taken on an NVIDIA RTX 4080 SUPER under Windows 11. On
  macOS the build selects the Metal backend, which has been run on an Apple silicon MacBook Pro;
  Metal has no geometry shaders.
- [xmake](https://xmake.io) and a C++23 compiler (MSVC 2022 on Windows, GCC or Clang on Linux).
- For VR output, an OpenXR runtime: a headset runtime or a simulator such as the Meta XR
  Simulator. Without one, `--sim` uses a desktop stereo rig. On macOS the Metal device is bound to
  OpenXR through `XR_KHR_metal_enable`, which has been tested on an Apple silicon MacBook Pro with
  the Meta XR Simulator.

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

The scenes are downloaded separately or by the program itself; see [SCENES.md](SCENES.md).
