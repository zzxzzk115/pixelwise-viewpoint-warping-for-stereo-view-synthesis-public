// Batch files and the union of hole masks.
#include "batch.hpp"

#include <fstream>

#include "texture_io.hpp"

namespace pvw
{
    namespace
    {
        // Splits a line into words; a double-quoted word may contain spaces.
        [[nodiscard]] bool splitWords(const std::string& line, std::vector<std::string>& words)
        {
            size_t i = 0;
            while (i < line.size())
            {
                while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r'))
                    ++i;
                if (i == line.size())
                    break;
                std::string word;
                if (line[i] == '"')
                {
                    const size_t end = line.find('"', i + 1);
                    if (end == std::string::npos)
                        return false;
                    word = line.substr(i + 1, end - i - 1);
                    i    = end + 1;
                }
                else
                {
                    while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r')
                        word += line[i++];
                }
                words.push_back(std::move(word));
            }
            return true;
        }
    } // namespace

    vrf::Expected<std::vector<BatchLine>> ReadBatch(const std::string& path)
    {
        std::ifstream file {path};
        if (!file)
            return vrf::MakeError("batch: cannot open " + path);

        std::vector<BatchLine> lines;
        std::string            text;
        for (uint32_t number = 1; std::getline(file, text); ++number)
        {
            BatchLine line {.number = number};
            if (!splitWords(text, line.words))
                return vrf::MakeError(path + ":" + std::to_string(number) + ": unmatched quote");
            if (line.words.empty() || line.words.front().starts_with('#'))
                continue;
            if (line.words.front() == "union")
            {
                line.words.erase(line.words.begin());
                if (line.words.size() < 2)
                    return vrf::MakeError(path + ":" + std::to_string(number) +
                                          ": union needs an output and at least one input");
                line.maskUnion = true;
            }
            lines.push_back(std::move(line));
        }
        return lines;
    }

    vrf::Expected<uint64_t> WriteMaskUnion(const std::string& output, const std::vector<std::string>& inputs)
    {
        uint32_t             width = 0, height = 0;
        std::vector<uint8_t> holes; // 1 at a hole, one byte per pixel
        for (const std::string& input : inputs)
        {
            uint32_t             w = 0, h = 0;
            std::vector<uint8_t> rgba;
            if (auto read = readBmp(input, w, h, rgba); !read)
                return std::unexpected(read.error());
            if (holes.empty())
            {
                width  = w;
                height = h;
                holes.assign(static_cast<size_t>(w) * h, 0);
            }
            else if (w != width || h != height)
                return vrf::MakeError("batch: the hole masks differ in size: " + input);
            for (size_t i = 0; i < holes.size(); ++i)
                holes[i] |= rgba[i * 4] > 127 ? 1 : 0;
        }

        uint64_t             count = 0;
        std::vector<uint8_t> bgra(holes.size() * 4, 0);
        for (size_t i = 0; i < holes.size(); ++i)
        {
            bgra[i * 4 + 2] = holes[i] != 0 ? 255 : 0;
            bgra[i * 4 + 3] = 255;
            count += holes[i];
        }
        if (!writeBmp(output, bgra.data(), width, height))
            return vrf::MakeError("batch: cannot write " + output);
        return count;
    }
} // namespace pvw
