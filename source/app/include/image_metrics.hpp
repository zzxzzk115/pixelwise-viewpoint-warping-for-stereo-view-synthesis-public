/*
 * Result types produced by MetricsPass.
 */
#pragma once

#include <cstdint>

namespace pvw
{
    // One metric over the full frame and over the disocclusion (hole) mask.
    struct MetricPair
    {
        double frame {0.0};
        double hole {0.0};
    };

    struct ImageMetrics
    {
        MetricPair rmse;
        MetricPair psnr; // dB; an exact match has no finite PSNR and reports 0
        MetricPair ssim;
        MetricPair flip;
        // Mean |(I_t - I_{t-1}) - (R_t - R_{t-1})| in [0,1] units, averaged over all pixels and
        // frame pairs since the sequence began. I is the test image, R the reference. Zero when
        // the test sequence changes exactly as the reference does.
        MetricPair flicker;
        uint64_t   pixels {0};     // pixels the error terms cover
        uint64_t   ssimPixels {0}; // pixels whose 11x11 window lies inside the image
        uint64_t   holePixels {0};
        uint64_t   flickerFrames {0}; // consecutive frame pairs the average covers; 0 = not measured
        bool       valid {false};
    };

    // What a mode reports to the Stats panel. Metrics are sampled on an interval and read back
    // a few frames after they were submitted; `framesAgo` is the age of the figure.
    struct LiveMetrics
    {
        ImageMetrics metrics;
        uint32_t     framesAgo {0};
        // True while the mode renders the extra ground-truth view for measurement. Timings
        // taken meanwhile include that cost.
        bool active {false};
    };
} // namespace pvw
