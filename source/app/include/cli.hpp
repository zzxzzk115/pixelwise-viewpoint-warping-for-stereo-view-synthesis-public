/*
 * Command-line parsing. Render options are written directly into RenderSettings. SessionOptions
 * holds what describes the run rather than the image: mode, assets, stop conditions and output
 * files.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "camera_projection.hpp"
#include "render_settings.hpp"

namespace pvw
{
    // What to run, what to load, when to stop and where to write.
    struct SessionOptions
    {
        // --- what runs ---
        std::string mode {"debug"};
        bool        forceSim {false}; // --sim: do not use OpenXR
        bool        enterVr {false};  // --enter-vr: start the VR session at launch
        // --headless: no window, swapchain or UI; the frames are rendered to an offscreen target.
        bool headless {false};

        // --- what loads ---
        std::string assetRoot;
        std::string shaderLibrary;
        bool        assetDownload {true}; // download a missing built-in scene
        std::string assetUrl;             // --asset-url (empty = the release page)
        std::string scene;                // --scene (empty = the profile's built-in)
        std::string sceneProfile {"intel-sponza-tree"};

        // --- when it stops, and what it leaves behind ---
        uint32_t    maxFrames {0}; // exit after N frames (0 = until closed)
        std::string dumpFrame;     // write the final frame to this .bmp
        // First frame (1-based) from which every frame is dumped, numbered _NNNN before the
        // extension. 0 dumps only the final frame.
        uint32_t    dumpSequenceStart {0};
        std::string dumpView; // dump this viewport panel at render resolution, not the window
        // Path prefix: after the final frame, also write the error map and each intermediate view
        // to <prefix><name>.bmp.
        std::string dumpIntermediates;
        std::string passCsv; // per-pass GPU timings, any mode
        // Text file of runs executed in one process (--batch); see BatchLine in batch.hpp.
        std::string batch;
        // The command-line arguments after the program name, to which a run of a batch adds
        // its own.
        std::vector<std::string> arguments;

        // --- render resolution (overrides the headset profile) ---
        uint32_t renderWidth {0};
        uint32_t renderHeight {0};

        // --- viewpoint (debug mode); empty = the scene spawn ---
        std::optional<glm::vec3> cameraPosition;
        std::optional<float>     cameraYawDeg;
        std::optional<float>     cameraPitchDeg;
        int                      headsetProfile {-1}; // index into kHeadsetProfiles, or -1
        std::optional<float>     cameraFovYDeg;
        std::string              areaLightProfile;

        // --- benchmark mode ---
        std::string benchmarkOutput {"benchmark_results.csv"};
        uint32_t    benchmarkWarmupFrames {15};
        uint32_t    benchmarkMeasureFrames {45};
        // Start the sweep immediately and exit when it ends. Otherwise the mode waits for its
        // Start button.
        bool benchmarkRun {false};
        // Sweep the forward-pass atomic variants (min and store, three repetitions each) instead
        // of the warp configurations.
        bool benchmarkAtomics {false};
        // Keyframed camera track file; empty = the benchmark's orbit. See camera_track.hpp.
        std::string cameraTrack;
        // Per-frame flicker CSV path (debug mode); empty = off.
        std::string flickerCsv;
        // Per-frame image quality CSV path (debug mode); empty = off.
        std::string metricsCsv;
        // Hole mask BMP for the hole-region metrics (debug mode); empty = the method's own mask.
        std::string holeMask;
    };

    // Parses argv into `session` and `settings` and prints its own diagnostics. Returns false
    // when the command line is unusable. --help prints and exits inside the parser.
    [[nodiscard]] bool applyCli(int argc, char** argv, SessionOptions& session, RenderSettings& settings);
} // namespace pvw
