# Scenes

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

The Bistro profile draws the sky from an environment map,
[`citrus_orchard_puresky_4k.hdr`](https://polyhaven.com/a/citrus_orchard_puresky) (Poly Haven,
CC0), and uses the analytic sky model while the map has not been downloaded.
`scripts\fetch_assets.ps1 -Bistro` downloads the Bistro scene (0.6 GB) and the environment map,
to `assets/models/BistroOfficial` and `assets/textures/environment`.

Each profile sets the spawn pose, the shadow camera, the sun direction, the area lights and
whether the sky is drawn: Sponza has area lights and no sky, Bistro has sky and no area lights.
Switching the profile in the Controls window applies those of the new scene. `--sky`, `--no-sky`,
`--env-map` and `--area-light-profile` override them at startup, and the Lighting section of the
Render Settings switches the sky and the lights at run time.
