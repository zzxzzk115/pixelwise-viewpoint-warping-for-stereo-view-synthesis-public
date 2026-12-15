/*
 * Runs of one process (--batch). Each line of the batch file adds arguments to those of the
 * command line and describes one run; the application keeps the scene loaded and re-attaches the
 * mode between runs, so that each run starts from the state a separate process would have. A line
 * "union <out.bmp> <in.bmp>..." writes the union of hole masks, so that runs later in the file can
 * score on it with --hole-mask.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <vrf/core/result.hpp>

namespace pvw
{
    struct BatchLine
    {
        uint32_t                 number {0}; // line number in the file, for messages
        bool                     maskUnion {false};
        std::vector<std::string> words; // arguments of a run, or output and inputs of a union
    };

    // Reads a batch file. Words are separated by white space; double quotes enclose a word that
    // contains spaces.
    [[nodiscard]] vrf::Expected<std::vector<BatchLine>> ReadBatch(const std::string& path);

    // Writes the union of hole masks (red channel above 127 at a hole) as a mask in the same
    // encoding and returns the number of hole pixels.
    [[nodiscard]] vrf::Expected<uint64_t> WriteMaskUnion(const std::string&              output,
                                                         const std::vector<std::string>& inputs);
} // namespace pvw
