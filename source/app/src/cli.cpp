#include "cli.hpp"
#include "headset_profiles.hpp"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <string_view>
#include <utility>

#include <argparse/argparse.hpp>
#include <vrf/core/log.hpp>

#include "light_presets.hpp"
#include "mode_registry.hpp"
#include "scene_profile.hpp"

namespace pvw
{
    namespace
    {
        // Reads an enumerated flag value. An unknown value is reported together with the
        // accepted values.
        template<typename T>
        [[nodiscard]] bool parseEnum(const argparse::ArgumentParser&                       program,
                                     const char*                                           flag,
                                     std::initializer_list<std::pair<std::string_view, T>> table,
                                     T&                                                    out)
        {
            const auto value = program.get<std::string>(flag);
            for (const auto& [name, enumerator] : table)
            {
                if (value == name)
                {
                    out = enumerator;
                    return true;
                }
            }
            std::fprintf(stderr, "[pvw] unknown %s value: %s\n[pvw]   expected one of:", flag, value.c_str());
            for (const auto& [name, enumerator] : table)
            {
                (void)enumerator;
                std::fprintf(stderr, " %.*s", static_cast<int>(name.size()), name.data());
            }
            std::fprintf(stderr, "\n");
            return false;
        }

        constexpr std::initializer_list<std::pair<std::string_view, IntermediateView>> kDebugViews {
            {"none", IntermediateView::None},
            {"forward", IntermediateView::WarpForwardDepth},
            {"filled", IntermediateView::WarpFilledDepth},
            {"corrected", IntermediateView::WarpCorrectedDepth},
            {"warp", IntermediateView::WarpBackward},
            {"warp-holes", IntermediateView::WarpBackwardHoles},
            {"pullpush", IntermediateView::PullPushResult},
            {"write-count", IntermediateView::WarpWriteCount},
        };

        // Argument declarations, grouped like RenderSettings. Optional settings are applied only
        // when their flag was passed (is_used), which leaves the RenderSettings default unchanged.
        void declareArguments(argparse::ArgumentParser& program, const std::string& modeNames)
        {
            program.add_argument("--asset-root")
                .default_value(std::string {})
                .help("assets directory containing models/ and textures/ (default: set at build time)");
            program.add_argument("--shader-library")
                .default_value(std::string {})
                .help("cooked shader library (default: the pvw.vshlib produced by the build)");
            program.add_argument("--no-asset-download")
                .default_value(false)
                .implicit_value(true)
                .help("do not download a built-in scene that is missing from the asset root");
            program.add_argument("--asset-url")
                .default_value(std::string {})
                .help("base URL of the scene archives (default: the release page of the repository)");
            // --- session --------------------------------------------------------------------
            program.add_argument("--mode").default_value(std::string {"debug"}).help("startup mode: " + modeNames);
            program.add_argument("--sim").default_value(false).implicit_value(true).help(
                "do not probe OpenXR; the stereo modes use the desktop simulator rig");
            program.add_argument("--headless")
                .default_value(false)
                .implicit_value(true)
                .help("open no window and draw no UI; the frames are rendered offscreen, so that "
                      "--dump-frame, --dump-intermediates and --batch also run without a display. "
                      "Needs --render-width and --render-height, given in each run of a --batch, and "
                      "implies --sim");
            program.add_argument("--enter-vr")
                .default_value(false)
                .implicit_value(true)
                .help("--mode vr: enter the OpenXR session at startup instead of waiting for the Enter "
                      "VR button (falls back to the simulator rig when no session can be started). "
                      "Ignored by the other modes, which render to the window only");
            program.add_argument("--headset-profile")
                .default_value(std::string {})
                .help("render with a headset's per-eye resolution and asymmetric projection: "
                      "valve-index | pimax-crystal | pimax-8kx (the headsets of Table I). "
                      "The device IPD is logged "
                      "but not applied; "
                      "the eye separation remains the value of --warp-offset. "
                      "--render-width and --render-height "
                      "override the resolution");
            program.add_argument("--scene")
                .default_value(std::string {})
                .help("model file replacing the profile's models");
            program.add_argument("--scene-profile")
                .default_value(std::string {"intel-sponza-tree"})
                .help("built-in scene: intel-sponza-tree (Intel Sponza with cypress and sculpture) | "
                      "intel-sponza-study (the same without the cypress) | bistro. A profile "
                      "also sets the spawn pose, the shadow camera and the default --area-light-profile");
            program.add_argument("--max-frames")
                .default_value(0u)
                .scan<'i', uint32_t>()
                .help("exit after N frames (0 = run until the window is closed)");
            program.add_argument("--dump-frame")
                .default_value(std::string {})
                .help("write the final frame as a .bmp to this path (requires --max-frames). Also the "
                      "path template for --dump-sequence");
            program.add_argument("--dump-sequence")
                .default_value(0u)
                .scan<'i', uint32_t>()
                .help("with --dump-frame: write every frame from frame N on (1-based), with _NNNN "
                      "inserted before the file extension (0 = final frame only)");
            program.add_argument("--dump-view")
                .default_value(std::string {})
                .help("with --dump-frame: write the Viewport panel whose label contains this string "
                      "(case-insensitive) at render resolution instead of the window, "
                      "e.g. --dump-view Error. "
                      "The window is written when no label matches");
            program.add_argument("--dump-intermediates")
                .default_value(std::string {})
                .help("debug mode, with --max-frames: after the final frame also write the panels "
                      "the current settings produce to <prefix><name>.bmp at render resolution, "
                      "name being flip_error and hole_mask (both need --error-map), forward_depth, "
                      "filled_depth, corrected_depth, warped and warped_holes");
            program.add_argument("--batch")
                .default_value(std::string {})
                .help("run the lines of this text file one after another in one process, which "
                      "loads the scene once. Each line holds further arguments for one run, which "
                      "needs --max-frames; the arguments on the command line are common to all runs. "
                      "The scene, its profile, the render size and the mode must be the same in "
                      "every run. A line 'union <out.bmp> <in.bmp>...' writes the union of hole "
                      "masks instead. Empty lines and lines starting with # are skipped");
            // Debug-mode viewpoint. The values match the Position/Yaw/Pitch readout of the Debug
            // panel.
            program.add_argument("--camera-pos")
                .nargs(3)
                .scan<'g', float>()
                .help("debug mode: camera position x y z in world units "
                      "(default: the scene spawn)");
            program.add_argument("--camera-yaw")
                .scan<'g', float>()
                .help("debug mode: camera yaw in degrees (default: look at the scene spawn target)");
            program.add_argument("--camera-pitch").scan<'g', float>().help("debug mode: camera pitch in degrees");
            program.add_argument("--camera-fov")
                .scan<'g', float>()
                .help("debug mode: vertical field of view "
                      "of the symmetric camera frustum, "
                      "in degrees "
                      "(default: 60)");
            program.add_argument("--render-width")
                .default_value(0u)
                .scan<'i', uint32_t>()
                .help("fixed render width in pixels, used with --render-height (0 = resolution profile)");
            program.add_argument("--render-height")
                .default_value(0u)
                .scan<'i', uint32_t>()
                .help("fixed render height in pixels, used with --render-width (0 = resolution profile)");
            program.add_argument("--pass-csv")
                .default_value(std::string {})
                .help("write per-pass GPU times in ms, averaged over the run, to this CSV file (any mode)");
            program.add_argument("--benchmark-warmup")
                .default_value(15u)
                .scan<'i', uint32_t>()
                .help("benchmark mode: warm-up frames per configuration (minimum 4)");
            program.add_argument("--benchmark-frames")
                .default_value(45u)
                .scan<'i', uint32_t>()
                .help("benchmark mode: measured frames per configuration");
            program.add_argument("--benchmark-output")
                .default_value(std::string {"benchmark_results.csv"})
                .help("benchmark mode: path of the result CSV");
            program.add_argument("--benchmark-run")
                .default_value(false)
                .implicit_value(true)
                .help("benchmark mode: start the run immediately and exit when it finishes. "
                      "Without this flag the mode waits "
                      "for its Start button");
            program.add_argument("--benchmark-atomics")
                .default_value(false)
                .implicit_value(true)
                .help("benchmark mode: time the forward pass with atomicMin and with a plain store "
                      "(supplementary Sec. 5), three interleaved repetitions each. The report is "
                      "written to <benchmark-output stem>_atomics.md");
            program.add_argument("--camera-track")
                .default_value(std::string {})
                .help("debug and benchmark modes: move the camera along a keyframed track file instead "
                      "of the interactive camera or the benchmark orbit. Each line is "
                      "'px py pz tx ty tz frames [easing]': position, look-at target, frames from the "
                      "previous keyframe, and easing (linear | quad | cubic | smoothstep | sine). "
                      "The track is evaluated by frame index, so every run sees the same viewpoints");

            // --- warp ------------------------------------------------------------------------
            program.add_argument("--warp-mode")
                .default_value(std::string {"left-to-right"})
                .help("none (render both eyes) | left-to-right | right-to-left (lateral warping) | center");
            program.add_argument("--warp-method")
                .default_value(std::string {"compute"})
                .help("compute (the paper's method) | graphics (mesh warping) | iterative (iterative depth)");
            program.add_argument("--time-warp")
                .default_value(false)
                .implicit_value(true)
                .help("benchmark mode: time-warping (Sec. V-C). Frames alternate: one frame renders "
                      "both eyes and stores color and depth per eye, the next "
                      "warps the stored images to the current head pose with the selected "
                      "--warp-method and fills the holes by pull-push. "
                      "Cannot be combined "
                      "with --warp-mode center");
            program.add_argument("--splat-kernel")
                .default_value(std::string {"single"})
                .help("compute warp, forward-pass footprint: single (one pixel) | corner2x2 (2x2 splatting)");
            program.add_argument("--iterative-seeds")
                .default_value(32u)
                .scan<'i', uint32_t>()
                .help("iterative depth warping: number of stratified seeds, 1..64");
            program.add_argument("--iterative-iterations")
                .default_value(8u)
                .scan<'i', uint32_t>()
                .help("iterative depth warping: maximum updates per seed, 1..32");
            program.add_argument("--warp-offset")
                .default_value(0.065f)
                .scan<'g', float>()
                .help("distance between the two eye views in metres (the IPD)");
            program.add_argument("--grid-size")
                .default_value(1u)
                .scan<'i', uint32_t>()
                .help("graphics warp: source pixels per grid cell, 1..16; with --adaptive-grid the largest "
                      "cell, a power of two (default 16)");
            program.add_argument("--adaptive-grid")
                .default_value(false)
                .implicit_value(true)
                .help("graphics warp: divide the grid where the source depth varies, down to one pixel, "
                      "and keep cells of up to --grid-size pixels elsewhere, instead of the regular grid");
            program.add_argument("--adaptive-grid-tolerance")
                .default_value(0.5f)
                .scan<'g', float>()
                .help("graphics warp with --adaptive-grid: error, in target pixels, up to which a cell is "
                      "kept whole");
            program.add_argument("--adaptive-grid-criterion")
                .default_value(std::string {"depth-range"})
                .choices("depth-range", "collinear")
                .help("graphics warp with --adaptive-grid: keep a cell whole by its depth range (Didyk et al. "
                      "2010) or by the collinearity of its pixels (Schollmeyer et al. 2017)");
            program.add_argument("--side-len-threshold")
                .default_value(0.0f)
                .scan<'g', float>()
                .help("graphics warp: NDC edge length that marks a stretched triangle (unset: derived)");
            program.add_argument("--wider-reference")
                .default_value(0.0f)
                .scan<'g', float>()
                .help("source widening s (Sec. V-A, Eq. 6, Table I), 0..1: widens the source frustum "
                      "toward the target view. 0 disables it; at 1 the source covers the target "
                      "frustum at every depth. The target resolution, the output and "
                      "the metrics are unchanged");
            program.add_argument("--center-alpha")
                .scan<'g', float>()
                .help("center warping: FoV scale alpha (Sec. V-B, Table I). "
                      "It multiplies the horizontal tangents of the center frustum: "
                      "tan(theta_C) = alpha * tan(theta). "
                      "Default 1.05. "
                      "In debug mode it is not applied "
                      "when --wider-reference is set");
            program.add_argument("--center-z-offset")
                .scan<'g', float>()
                .help("center warping: distance by which the center camera is moved back, "
                      "as a fraction of (offset / 2) * tan(theta_h), "
                      "with theta_h the horizontal half-angle "
                      "(default 0.5; 0 keeps the camera between the eyes)");
            program.add_argument("--center-eye")
                .default_value(std::string {"right"})
                .help("center warping, debug mode: the synthesized eye that the metrics, the error map "
                      "and the intermediate views follow: left | right");
            program.add_argument("--headset-jitter")
                .default_value(false)
                .implicit_value(true)
                .help("debug and benchmark modes: simulated head micro-motion, indexed by frame");

            // --- inpaint ---------------------------------------------------------------------
            program.add_argument("--inpaint-grid-size")
                .default_value(2u)
                .scan<'i', uint32_t>()
                .help("pull-push inpainting, pull footprint N: 2 | 4 | 8");
            program.add_argument("--no-depth-aware")
                .default_value(false)
                .implicit_value(true)
                .help("use plain pull-push inpainting instead of the depth-aware variant");
            program.add_argument("--inpaint-depth-threshold")
                .scan<'g', float>()
                .help("pull-push tolerance at the finest level (supplementary Eq. 3, Table 1; default "
                      "0.01), relative to depth. It doubles per coarser level up to 0.1");

            // --- disocclusion ----------------------------------------------------------------
            program.add_argument("--color-sample-threshold")
                .default_value(0.1f)
                .scan<'g', float>()
                .help("color tolerance t_c (supplementary Eq. 1, Table 1): relative depth tolerance of "
                      "the bilinear color samples. The compute warp discards incompatible samples; "
                      "the graphics warp uses the nearest sample instead");
            program.add_argument("--same-surface-threshold")
                .default_value(0.05f)
                .scan<'g', float>()
                .help("same-surface tolerance t_s (supplementary Eq. 1, Table 1): relative depth "
                      "tolerance within which an opposing neighbor pair supports outlier correction");
            program.add_argument("--silhouette-threshold")
                .default_value(0.01f)
                .scan<'g', float>()
                .help("outlier tolerance t_o (supplementary Eq. 2, Table 1): relative depth by "
                      "which a pixel must lie behind a neighbor pair for its depth to be corrected");
            program.add_argument("--no-depth-filling")
                .default_value(false)
                .implicit_value(true)
                .help("disable scanline depth filling (Sec. IV-B, supplementary Alg. 2)");
            program.add_argument("--point-sampling")
                .default_value(false)
                .implicit_value(true)
                .help("use point sampling for color in the backward pass instead of depth-filtered "
                      "bilinear sampling; outlier correction and inpainting are unchanged");
            program.add_argument("--no-repair-silhouette-depth")
                .default_value(false)
                .implicit_value(true)
                .help("disable outlier correction in the backward pass (Sec. IV-D)");
            program.add_argument("--vb-warp")
                .default_value(false)
                .implicit_value(true)
                .help("restrict color filtering and outlier correction by geometry ID (supplementary Sec. 1.3)");

            // --- lighting --------------------------------------------------------------------
            program.add_argument("--point-lights")
                .default_value(0u)
                .scan<'i', uint32_t>()
                .help("enable N point lights in a fixed layout (0..128)");
            program.add_argument("--hide-area-light")
                .default_value(-1)
                .scan<'i', int>()
                .help("hide the emitter surface of one area light by zero-based index (-1: none)");
            program.add_argument("--emitter-radiance")
                .default_value(0.08f)
                .scan<'g', float>()
                .help("scales the visible surface radiance "
                      "of the area-light emitters; "
                      "the illumination they cast "
                      "is unchanged");
            program.add_argument("--sky").default_value(false).implicit_value(true).help(
                "render the distant environment where no geometry is visible, instead of leaving "
                "those pixels black. It uses the environment map of the scene profile or of "
                "--env-map, or the analytic sky model without one. On by default for the bistro "
                "profile");
            program.add_argument("--no-sky")
                .default_value(false)
                .implicit_value(true)
                .help("leave the pixels where no geometry is visible black, also for a profile that "
                      "draws the sky");
            program.add_argument("--env-map")
                .default_value(std::string {})
                .help("equirectangular HDR environment map (.hdr/.exr) for the sky, instead of that "
                      "of the scene profile. It is loaded once, when the mode starts");
            program.add_argument("--area-light-profile")
                .default_value(std::string {"vr"})
                .help("rectangular area-light layout: vr (bars forming the letters VR in Sponza) | "
                      "vr-key (vr plus a key light on the sculpture) | "
                      "vr-sculpture (vr plus a fill light on the sculpture) | "
                      "none. "
                      "Without this flag "
                      "the scene profile selects the layout: "
                      "vr for the Sponza profiles, none for bistro");
            program.add_argument("--no-shadows")
                .default_value(false)
                .implicit_value(true)
                .help("disable the directional-light shadow map");
            program.add_argument("--shadow-map-size")
                .scan<'u', uint32_t>()
                .help("resolution of the directional shadow map "
                      "in texels per side, "
                      "256..16384 "
                      "(default 4096)");

            // --- post ------------------------------------------------------------------------
            program.add_argument("--no-hbao")
                .default_value(false)
                .implicit_value(true)
                .help("disable horizon-based ambient occlusion (HBAO)");
            program.add_argument("--no-ssr")
                .default_value(false)
                .implicit_value(true)
                .help("disable screen-space reflections (enabled by default only in "
                      "--mode benchmark)");
            program.add_argument("--ssr").default_value(false).implicit_value(true).help(
                "enable screen-space reflections. "
                "They are off by default "
                "in debug and vr modes "
                "and on in benchmark mode");
            program.add_argument("--no-fxaa")
                .default_value(false)
                .implicit_value(true)
                .help("disable FXAA anti-aliasing");
            program.add_argument("--tone-mapping")
                .default_value(false)
                .implicit_value(true)
                .help("apply tone mapping in the post-process (see --tone-map-operator)");
            program.add_argument("--tone-map-operator")
                .default_value(std::string {"aces"})
                .help("tone-mapping curve applied by --tone-mapping: "
                      "aces (fitted ACES curve, Narkowicz 2015) | "
                      "reinhard (L / (1 + L) per channel, Reinhard et al. 2002) | "
                      "gamma (L^(1/2.2) per channel). "
                      "Giving this flag without --tone-mapping "
                      "is an error");
            program.add_argument("--no-vsync")
                .default_value(false)
                .implicit_value(true)
                .help("present without vsync (Immediate instead of Fifo), which uncaps the frame rate");

            // --- debug -----------------------------------------------------------------------
            program.add_argument("--live-metrics")
                .default_value(false)
                .implicit_value(true)
                .help("debug mode: also render the target view directly and compare the synthesized "
                      "view against it (RMSE, PSNR, SSIM and FLIP, over the frame and over the hole "
                      "region). Results appear in the Stats panel and in the log. "
                      "The additional render adds to the frame time");
            program.add_argument("--live-metrics-interval")
                .default_value(30u)
                .scan<'i', uint32_t>()
                .help("frames between --live-metrics measurements (minimum 5)");
            program.add_argument("--error-map")
                .default_value(false)
                .implicit_value(true)
                .help("show the per-pixel FLIP error of the whole frame (magma colormap) in an "
                      "'Error map' viewport panel, updated at each measurement. Implies "
                      "--live-metrics. Write it to disk with --dump-view Error");
            program.add_argument("--hole-mask")
                .default_value(std::string {})
                .help("debug mode: score the hole-region metrics on this mask instead of the method's "
                      "own: a BMP of the render size whose red channel is above 127 at a hole, as "
                      "written by --dump-intermediates (hole_mask.bmp); 1- and 8-bit BMPs are read as well. Lets "
                      "several methods be scored on one shared mask. With --metrics-csv, a run of # in "
                      "the path stands for the frame index (mask_####.bmp), and each frame is scored "
                      "on its own mask");
            program.add_argument("--flicker-csv")
                .default_value(std::string {})
                .help("debug mode: write per-frame flicker, over the frame and over the hole region, "
                      "to this CSV file. Flicker is the frame-to-frame change of the synthesized view "
                      "that the directly rendered view does not show. "
                      "Implies --live-metrics and renders the target view directly every frame; "
                      "the per-frame readback makes the frame times unusable");
            program.add_argument("--metrics-csv")
                .default_value(std::string {})
                .help("debug mode: score every frame and write PSNR, SSIM, FLIP and RMSE, over the "
                      "frame and over the hole region, to this CSV file, one line per frame. With "
                      "--camera-track this gives the scores along the track. Implies --live-metrics "
                      "and renders the target view directly every frame; the per-frame readback "
                      "makes the frame times unusable");
            program.add_argument("--debug-view")
                .default_value(std::string {"none"})
                .help("intermediate result panel: none | forward | filled | corrected | warp | warp-holes | pullpush | "
                      "write-count. write-count (compute warping) shows the depth updates the forward pass "
                      "issued to each target pixel, clamped to 255, as gray levels: --dump-view \"Write count\" "
                      "saves the counts");
        }

        void applySession(const argparse::ArgumentParser& program, SessionOptions& s)
        {
            s.mode     = program.get<std::string>("--mode");
            s.headless = program.get<bool>("--headless");
            s.forceSim = program.get<bool>("--sim") || s.headless;
            s.enterVr  = program.get<bool>("--enter-vr");
            if (const auto profile = program.get<std::string>("--headset-profile"); !profile.empty())
            {
                const int index = FindHeadsetProfile(profile);
                if (index < 0)
                {
                    std::fprintf(
                        stderr, "[pvw] unknown --headset-profile: %s\n[pvw]   expected one of:", profile.c_str());
                    for (const auto& p : kHeadsetProfiles)
                        if (p.id != nullptr)
                            std::fprintf(stderr, " %s", p.id);
                    std::fprintf(stderr, "\n");
                    std::_Exit(1);
                }
                s.headsetProfile = index;
            }
            s.assetRoot         = program.get<std::string>("--asset-root");
            s.shaderLibrary     = program.get<std::string>("--shader-library");
            s.assetDownload     = !program.get<bool>("--no-asset-download");
            s.assetUrl          = program.get<std::string>("--asset-url");
            s.scene             = program.get<std::string>("--scene");
            s.sceneProfile      = program.get<std::string>("--scene-profile");
            s.maxFrames         = program.get<uint32_t>("--max-frames");
            s.dumpFrame         = program.get<std::string>("--dump-frame");
            s.dumpSequenceStart = program.get<uint32_t>("--dump-sequence");
            s.dumpView          = program.get<std::string>("--dump-view");
            s.dumpIntermediates = program.get<std::string>("--dump-intermediates");
            s.batch             = program.get<std::string>("--batch");
            s.passCsv           = program.get<std::string>("--pass-csv");
            s.renderWidth       = program.get<uint32_t>("--render-width");
            s.renderHeight      = program.get<uint32_t>("--render-height");
            if (program.is_used("--camera-pos"))
            {
                const auto p     = program.get<std::vector<float>>("--camera-pos");
                s.cameraPosition = glm::vec3 {p[0], p[1], p[2]};
            }
            if (program.is_used("--camera-yaw"))
                s.cameraYawDeg = program.get<float>("--camera-yaw");
            if (program.is_used("--camera-pitch"))
                s.cameraPitchDeg = program.get<float>("--camera-pitch");
            if (program.is_used("--camera-fov"))
                s.cameraFovYDeg = program.get<float>("--camera-fov");
            s.benchmarkOutput        = program.get<std::string>("--benchmark-output");
            s.benchmarkWarmupFrames  = program.get<uint32_t>("--benchmark-warmup");
            s.benchmarkMeasureFrames = std::max(program.get<uint32_t>("--benchmark-frames"), 1u);
            s.benchmarkRun           = program.get<bool>("--benchmark-run");
            s.benchmarkAtomics       = program.get<bool>("--benchmark-atomics");
            s.cameraTrack            = program.get<std::string>("--camera-track");
            s.flickerCsv             = program.get<std::string>("--flicker-csv");
            s.metricsCsv             = program.get<std::string>("--metrics-csv");
            s.holeMask               = program.get<std::string>("--hole-mask");
        }

        // Screen-space reflections are enabled by default only in benchmark mode.
        [[nodiscard]] bool ssrDefaultFor(const SessionOptions& s) { return s.mode == "benchmark"; }

        // Writes the parsed flags into RenderSettings. Prints a diagnostic and returns false when
        // a value is invalid.
        [[nodiscard]] bool applyRenderSettings(const argparse::ArgumentParser& program,
                                               const SceneProfile&             profile,
                                               RenderSettings&                 r,
                                               std::string&                    resolvedAreaLightProfile,
                                               const bool                      ssrModeDefault)
        {
            const auto used = [&program](const char* flag) { return program.is_used(flag); };
            const auto setF = [&](const char* flag, float& dst) {
                if (used(flag))
                    dst = program.get<float>(flag);
            };

            // --- warp ---
            if (!parseEnum(program,
                           "--warp-mode",
                           {{"none", WarpMode::None},
                            {"left-to-right", WarpMode::LeftToRight},
                            {"right-to-left", WarpMode::RightToLeft},
                            {"center", WarpMode::CenterToLeftRight}},
                           r.warp.mode))
                return false;
            {
                const auto requested = program.get<std::string>("--warp-method");
                bool       matched   = false;
                for (size_t i = 0; i < kWarpMethodCount; ++i)
                {
                    if (requested == kWarpMethods[i].id)
                    {
                        r.warp.method = static_cast<WarpMethod>(i);
                        matched       = true;
                        break;
                    }
                }
                if (!matched)
                {
                    std::fprintf(
                        stderr, "[pvw] unknown --warp-method value: %s\n[pvw]   expected one of:", requested.c_str());
                    for (const auto& desc : kWarpMethods)
                        std::fprintf(stderr, " %s", desc.id);
                    std::fprintf(stderr, "\n");
                    return false;
                }
            }
            {
                const auto requested = program.get<std::string>("--splat-kernel");
                bool       matched   = false;
                for (size_t i = 0; i < kSplatKernelCount; ++i)
                {
                    if (requested == kSplatKernels[i].id)
                    {
                        r.warp.splatKernel = static_cast<SplatKernel>(i);
                        matched            = true;
                        break;
                    }
                }
                if (!matched)
                {
                    std::fprintf(
                        stderr, "[pvw] unknown --splat-kernel value: %s\n[pvw]   expected one of:", requested.c_str());
                    for (const auto& desc : kSplatKernels)
                        std::fprintf(stderr, " %s", desc.id);
                    std::fprintf(stderr, "\n");
                    return false;
                }
            }
            r.warp.iterativeSeeds      = program.get<uint32_t>("--iterative-seeds");
            r.warp.iterativeIterations = program.get<uint32_t>("--iterative-iterations");
            if (r.warp.iterativeSeeds < 1 || r.warp.iterativeSeeds > 64 || r.warp.iterativeIterations < 1 ||
                r.warp.iterativeIterations > 32 ||
                (r.warp.method == WarpMethod::Iterative && r.warp.splatKernel != SplatKernel::Single))
            {
                std::fprintf(stderr, "[pvw] Invalid iterative search settings or incompatible splat kernel\n");
                return false;
            }
            setF("--warp-offset", r.warp.offset);
            if (used("--grid-size"))
            {
                r.warp.gridSize = std::clamp(program.get<uint32_t>("--grid-size"), 1u, 16u);
                // sideLenThreshold is derived per frame from the grid size and the render extent
                // unless --side-len-threshold sets it below.
            }
            r.warp.adaptiveGrid = program.get<bool>("--adaptive-grid");
            if (r.warp.adaptiveGrid && !used("--grid-size"))
                r.warp.gridSize = 16;
            r.warp.adaptiveGridTolerance = std::max(program.get<float>("--adaptive-grid-tolerance"), 0.0f);
            r.warp.adaptiveGridCollinear = program.get<std::string>("--adaptive-grid-criterion") == "collinear";
            if (used("--side-len-threshold"))
            {
                setF("--side-len-threshold", r.warp.sideLenThreshold);
                r.warp.autoSideLen = false; // an explicit value disables the derived threshold
            }
            if (program.get<bool>("--time-warp"))
            {
                if (r.warp.mode == WarpMode::CenterToLeftRight)
                {
                    std::fprintf(stderr, "[pvw] --time-warp and --warp-mode center are mutually exclusive\n");
                    return false;
                }
                r.warp.timeWarp = true;
            }
            if (used("--wider-reference"))
                r.warp.widerReferenceScale = std::clamp(program.get<float>("--wider-reference"), 0.0f, 1.0f);
            setF("--center-alpha", r.warp.centerFovXScale);
            setF("--center-z-offset", r.warp.centerZOffsetFactor);
            r.warp.headsetJitter = program.get<bool>("--headset-jitter");

            // --- inpaint ---
            if (used("--inpaint-grid-size"))
            {
                const uint32_t grid = program.get<uint32_t>("--inpaint-grid-size");
                if (grid != 2 && grid != 4 && grid != 8)
                {
                    std::fprintf(stderr, "[pvw] --inpaint-grid-size must be 2, 4 or 8 (got %u)\n", grid);
                    return false;
                }
                r.inpaint.gridSize = grid;
            }
            if (program.get<bool>("--no-depth-aware"))
                r.inpaint.depthAware = false;
            setF("--inpaint-depth-threshold", r.inpaint.depthThreshold);

            // --- disocclusion ---
            if (used("--no-depth-filling"))
                r.disocclusion.depthFilling = false;
            if (used("--vb-warp"))
                r.disocclusion.visibilityBufferWarping = true;
            setF("--color-sample-threshold", r.disocclusion.colorSampleThreshold);
            r.disocclusion.pointSampling = program.get<bool>("--point-sampling");
            setF("--same-surface-threshold", r.disocclusion.sameSurfaceThreshold);
            setF("--silhouette-threshold", r.disocclusion.silhouetteThreshold);
            r.disocclusion.repairSilhouetteDepth = !program.get<bool>("--no-repair-silhouette-depth");

            // --- lighting ---
            // The shadow camera, sun, area lights and sky follow the scene profile; the flags below
            // override them.
            if (used("--shadow-map-size"))
                r.shadow.mapSize = program.get<uint32_t>("--shadow-map-size");
            const std::string areaLightProfile = used("--area-light-profile") ?
                                                     program.get<std::string>("--area-light-profile") :
                                                     profile.areaLightProfile;
            resolvedAreaLightProfile           = areaLightProfile;
            if (!ApplySceneProfile(profile, areaLightProfile, r))
            {
                std::fprintf(stderr,
                             "[pvw] unknown --area-light-profile value: %s\n[pvw]   expected one of: "
                             "vr vr-key vr-sculpture none\n",
                             areaLightProfile.c_str());
                return false;
            }
            r.lighting.pointLights = makeBenchmarkPointLights(std::min(program.get<uint32_t>("--point-lights"), 128u));
            r.lighting.pointLightsEnabled = !r.lighting.pointLights.empty();
            const int hiddenAreaLight     = program.get<int>("--hide-area-light");
            if (hiddenAreaLight < -1 || hiddenAreaLight >= static_cast<int>(r.lighting.areaLights.size()))
            {
                std::fprintf(stderr, "[pvw] --hide-area-light index is outside the selected light profile\n");
                return false;
            }
            if (hiddenAreaLight >= 0)
                r.lighting.areaLights[static_cast<size_t>(hiddenAreaLight)].visible = false;
            r.lighting.emitterRadianceScale = program.get<float>("--emitter-radiance");
            if (used("--sky") && used("--no-sky"))
            {
                std::fprintf(stderr, "[pvw] --sky and --no-sky are contradictory; pass one\n");
                return false;
            }
            if (used("--sky"))
                r.lighting.environment.enabled = true;
            if (used("--no-sky"))
                r.lighting.environment.enabled = false;
            if (used("--env-map"))
                r.lighting.environment.mapPath = program.get<std::string>("--env-map");
            r.lighting.shadows = !program.get<bool>("--no-shadows");

            // --- post ---
            r.post.hbao = !program.get<bool>("--no-hbao");
            if (used("--ssr") && used("--no-ssr"))
            {
                std::fprintf(stderr, "[pvw] --ssr and --no-ssr are contradictory; pass one\n");
                return false;
            }
            r.post.ssr         = used("--ssr") ? true : used("--no-ssr") ? false : ssrModeDefault;
            r.post.fxaa        = !program.get<bool>("--no-fxaa");
            r.post.toneMapping = program.get<bool>("--tone-mapping");
            {
                const auto requested = program.get<std::string>("--tone-map-operator");
                bool       matched   = false;
                for (size_t i = 0; i < kToneMapOperatorCount; ++i)
                {
                    if (requested == kToneMapOperators[i].id)
                    {
                        r.post.toneMapOperator = static_cast<ToneMapOperator>(i);
                        matched                = true;
                        break;
                    }
                }
                if (!matched)
                {
                    std::fprintf(stderr,
                                 "[pvw] unknown --tone-map-operator value: %s\n[pvw]   expected one of:",
                                 requested.c_str());
                    for (const auto& desc : kToneMapOperators)
                        std::fprintf(stderr, " %s", desc.id);
                    std::fprintf(stderr, "\n");
                    return false;
                }
                // --tone-map-operator without --tone-mapping would have no effect and is rejected.
                if (used("--tone-map-operator") && !r.post.toneMapping)
                {
                    std::fprintf(stderr,
                                 "[pvw] --tone-map-operator %s was given without --tone-mapping; "
                                 "no tone map would be applied\n",
                                 requested.c_str());
                    return false;
                }
            }
            r.presentation.vsync = !program.get<bool>("--no-vsync");

            // --- debug ---
            if (!parseEnum(program, "--debug-view", kDebugViews, r.debug.intermediateView))
                return false;
            r.debug.errorMapView = program.get<bool>("--error-map");
            {
                const auto eye = program.get<std::string>("--center-eye");
                if (eye != "left" && eye != "right")
                {
                    std::fprintf(stderr, "[pvw] --center-eye must be left or right\n");
                    return false;
                }
                r.debug.centerLeftEye = eye == "left";
            }
            r.debug.liveMetrics = program.get<bool>("--live-metrics") ||
                                  !program.get<std::string>("--flicker-csv").empty() ||
                                  !program.get<std::string>("--metrics-csv").empty() || r.debug.errorMapView;
            // The command-line flag also enables logging of each measurement.
            r.debug.liveMetricsLog      = r.debug.liveMetrics;
            r.debug.liveMetricsInterval = std::max(program.get<uint32_t>("--live-metrics-interval"), 5u);
            return true;
        }
    } // namespace

    // Applies the projection and IPD of --headset-profile to the camera settings.
    void resolveCameraProjection(const SessionOptions& session, RenderSettings& settings)
    {
        const bool haveProfile = session.headsetProfile >= 0 && kHeadsetProfiles[session.headsetProfile].hasProjection;

        if (haveProfile)
        {
            const auto& p                 = kHeadsetProfiles[session.headsetProfile];
            settings.camera.pinProjection = true;
            settings.camera.projection    = p.projection;
            settings.camera.sourceProfile = session.headsetProfile;
            settings.camera.profileIpdM   = p.defaultIpdM;
            vrf::LogInfo("pvw: headset profile '{}' - {} projection in use; requests {}x{} per eye "
                         "(--render-width and --render-height override the extent); device IPD {:.4f} m "
                         "(reported only; --warp-offset is unchanged at {:.4f})",
                         p.id,
                         p.confidence == ProfileConfidence::Measured ? "measured" : "derived",
                         p.perEye.width,
                         p.perEye.height,
                         p.defaultIpdM,
                         settings.warp.offset);
            vrf::LogInfo("pvw:   source: {}", p.source);
        }
    }

    bool applyCli(int argc, char** argv, SessionOptions& session, RenderSettings& settings)
    {
        argparse::ArgumentParser program("pvw");
        program.add_description("Pixel-wise viewpoint warping for stereo view synthesis "
                                "(debug / vr / benchmark modes)");

        std::string modeNames;
        for (const auto& name : ModeRegistry::instance().names())
            modeNames += modeNames.empty() ? name : (", " + name);
        declareArguments(program, modeNames);

        try
        {
            program.parse_args(argc, argv);
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "%s\n", e.what());
            std::fprintf(stderr, "%s\n", program.help().str().c_str());
            return false;
        }

        applySession(program, session);
        session.arguments.assign(argv + 1, argv + argc);
        {
            const auto&       modes = ModeRegistry::instance().names();
            const char* const error =
                std::find(modes.begin(), modes.end(), session.mode) == modes.end() ?
                    "unknown --mode value" :
                (!session.dumpFrame.empty() || session.dumpSequenceStart != 0) && session.maxFrames == 0 ?
                    "--dump-frame and --dump-sequence require --max-frames" :
                !session.dumpView.empty() && session.dumpFrame.empty() ?
                    "--dump-view requires --dump-frame" :
                (session.renderWidth == 0) != (session.renderHeight == 0) ?
                    "--render-width and --render-height must be given together" :
                session.headless && session.batch.empty() && session.renderWidth == 0 ?
                    "--headless requires --render-width and --render-height" :
                session.headless && session.enterVr ? "--headless and --enter-vr are mutually exclusive" :
                session.benchmarkRun && session.mode != "benchmark" ? "--benchmark-run requires --mode benchmark" :
                session.cameraFovYDeg && (*session.cameraFovYDeg <= 0.0f || *session.cameraFovYDeg >= 180.0f) ?
                                                                      "--camera-fov must lie in (0, 180) degrees" :
                                                                      nullptr;
            if (error != nullptr)
            {
                std::fprintf(stderr, "[pvw] %s\n", error);
                return false;
            }
        }
        resolveCameraProjection(session, settings);
        // A warm-up below the minimum is rejected, not clamped.
        if (session.benchmarkWarmupFrames < AppContext::kMinBenchmarkWarmupFrames)
        {
            std::fprintf(stderr,
                         "[pvw] --benchmark-warmup %u is below the minimum of %u\n",
                         session.benchmarkWarmupFrames,
                         AppContext::kMinBenchmarkWarmupFrames);
            return false;
        }
        const SceneProfile* profile = FindSceneProfile(session.sceneProfile);
        if (profile == nullptr)
        {
            std::fprintf(stderr,
                         "[pvw] unknown --scene-profile value: %s\n[pvw]   expected one of:",
                         session.sceneProfile.c_str());
            for (const auto& known : kSceneProfiles)
                std::fprintf(stderr, " %s", known.id);
            std::fprintf(stderr, "\n");
            return false;
        }
        const bool  ssrModeDefault = ssrDefaultFor(session);
        const char* ssrSource      = program.is_used("--ssr")    ? "--ssr, explicit" :
                                     program.is_used("--no-ssr") ? "--no-ssr, explicit" :
                                                                   "mode default";
        const bool  ssrOn = program.is_used("--ssr") ? true : program.is_used("--no-ssr") ? false : ssrModeDefault;
        vrf::LogInfo("pvw: SSR {} ({}; --mode {} defaults {})",
                     ssrOn ? "ON" : "off",
                     ssrSource,
                     session.mode,
                     ssrModeDefault ? "ON" : "off");

        return applyRenderSettings(program, *profile, settings, session.areaLightProfile, ssrModeDefault);
    }
} // namespace pvw
