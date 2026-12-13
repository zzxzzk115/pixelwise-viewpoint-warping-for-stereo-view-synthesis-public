// Scanline depth filling (Sec. IV-B, supplementary Alg. 2).
//
// Operates in place on the payload buffer written by the forward pass. Each row is traversed in
// the direction given by the warp. A hole receives the depth of the last valid pixel in its
// lower 31 bits and keeps its hole flag; this depth guides the pull-push inpainting. An isolated
// valid-hole-valid gap that follows finite geometry is converted to a valid pixel.
//
// Hole payloads after this pass:
//   0xFFFFFFFF      unknown hole, no valid pixel precedes it in the row
//   0xFFFFFFFE      sky-guided hole, the last valid pixel is sky
//   0x80000000 | d  hole with the 31-bit depth guide d
import vsh;

static const uint kHoleBit = 0x80000000u;
static const uint kDepthMask = 0x7FFFFFFFu;

struct WarpBlock
{
    float4x4 forward;
    float4x4 backward;
};
[[vk::binding(0, 0)]] ConstantBuffer<WarpBlock> u_Warp;
[[vk::binding(0, 1)]] RWStructuredBuffer<uint> s_HoleDepth;

struct PushConstants
{
    int2 size;
};
[[vk::push_constant]] PushConstants pc;

bool isHole(uint payload) { return (payload & kHoleBit) != 0u; }
uint depthBits(uint payload) { return payload & kDepthMask; }
uint makeHoleWithDepth(uint depth) { return kHoleBit | (depth & kDepthMask); }

// Traversal direction from v = F (0, 0, 0, 1)^T: -1 (left to right) when
// v.x / max(|v.w|, 1e-6) >= 0, +1 (right to left) otherwise.
int inferWarpDirection()
{
    const float4 origin = mul(u_Warp.forward, float4(0.0, 0.0, 0.0, 1.0));
    const float x = origin.x / max(abs(origin.w), 1e-6);
    return x >= 0.0 ? -1 : 1;
}

static const uint kGroupSize = 256u; // threads per row
static const uint kChunkSize = 8u;   // consecutive scan positions per thread
static const uint kTileSize = kGroupSize * kChunkSize;
static const uint kNone = 0xFFFFFFFFu; // no valid pixel yet; also pads a tile past the row end

groupshared uint g_Tile[kTileSize];
// Two banks of kGroupSize entries, swapped by each step of the prefix maximum.
groupshared uint g_Last[kGroupSize * 2u];
// Last valid payload of the tiles already processed, or kNone.
groupshared uint g_Carry;

// Alg. 2, steps 2-11 for one row, evaluated by kGroupSize threads.
//
// The sequential traversal carries one value from pixel to pixel: the last valid payload. The
// gap test of step 8 reads only the two neighbours, because a repaired pixel is always followed
// by a valid one. The row is therefore processed in tiles of kTileSize scan positions: each
// thread finds the last valid pixel of its chunk, a prefix maximum over the threads gives every
// chunk the last valid pixel before it, and g_Carry links the tiles.
void fillScanline(uint row, uint lane)
{
    const uint width = uint(pc.size.x);
    const uint rowBase = row * width;
    // Scan position s is column s when the row is traversed left to right, width - 1 - s
    // otherwise.
    const bool reverse = inferWarpDirection() >= 0;
#define COLUMN(scan) (reverse ? width - 1u - (scan) : (scan))

    if (lane == 0u)
        g_Carry = kNone; // step 2
    for (uint tile = 0u; tile < width; tile += kTileSize)
    {
        // Neighbouring threads load neighbouring words.
        for (uint i = lane; i < kTileSize; i += kGroupSize)
        {
            uint value = kNone;
            if (tile + i < width)
                value = s_HoleDepth[rowBase + COLUMN(tile + i)];
            g_Tile[i] = value;
        }
        GroupMemoryBarrierWithGroupSync();

        // In-tile position + 1 of the last valid pixel of this chunk; 0 when it has none.
        uint last = 0u;
        for (uint i = lane * kChunkSize; i < (lane + 1u) * kChunkSize; ++i)
        {
            if (!isHole(g_Tile[i]))
                last = i + 1u;
        }
        g_Last[lane] = last;
        GroupMemoryBarrierWithGroupSync();
        uint bank = 0u;
        for (uint offset = 1u; offset < kGroupSize; offset *= 2u)
        {
            uint prefix = g_Last[bank + lane];
            if (lane >= offset)
                prefix = max(prefix, g_Last[bank + lane - offset]);
            const uint nextBank = kGroupSize - bank;
            g_Last[nextBank + lane] = prefix;
            GroupMemoryBarrierWithGroupSync();
            bank = nextBank;
        }

        // Last valid payload before this chunk.
        const uint preceding = lane > 0u ? g_Last[bank + lane - 1u] : 0u;
        uint guide = preceding != 0u ? g_Tile[preceding - 1u] : g_Carry;
        uint nextCarry = g_Carry;
        if (lane == 0u && g_Last[bank + kGroupSize - 1u] != 0u)
            nextCarry = g_Tile[g_Last[bank + kGroupSize - 1u] - 1u];

        uint results[kChunkSize];
        [unroll]
        for (uint item = 0u; item < kChunkSize; ++item)
        {
            const uint i = lane * kChunkSize + item;
            const uint scan = tile + i;
            const uint value = g_Tile[i];
            uint result = value;
            if (!isHole(value))
            {
                guide = value;
            }
            else if (scan < width)
            {
                // The neighbours across a tile border are read from the buffer. The previous
                // tile has been written back, which does not change whether its last pixel is
                // valid when this pixel is a hole; the next tile is still untouched.
                uint previous = kNone;
                if (i > 0u)
                    previous = g_Tile[i - 1u];
                else if (scan > 0u)
                    previous = s_HoleDepth[rowBase + COLUMN(scan - 1u)];
                uint next = kNone;
                if (i + 1u < kTileSize)
                    next = g_Tile[i + 1u]; // padded with kNone past the row end
                else if (scan + 1u < width)
                    next = s_HoleDepth[rowBase + COLUMN(scan + 1u)];

                if (!isHole(previous) && previous != kDepthMask && !isHole(next))
                {
                    // Step 8: a valid-hole-valid pattern is treated as a coverage gap of the
                    // forward projection. The pixel becomes valid with the preceding depth. Sky
                    // (depth 1) does not count as a valid predecessor, and a next pixel outside
                    // the image counts as invalid.
                    result = previous;
                }
                else if (guide == kNone)
                {
                    result = 0xFFFFFFFFu;
                }
                else
                {
                    // Step 7: propagate the guide and keep the hole flag. Sky-guided holes use
                    // the reserved payload 0xFFFFFFFE. Its depth bits 0x7FFFFFFE are never
                    // produced by the forward pass: encoded 32-bit float depths just below 1 are
                    // 128 apart.
                    result = guide == kDepthMask ? 0xFFFFFFFEu : makeHoleWithDepth(guide);
                }
            }
            results[item] = result;
        }
        // Every read of the original tile has finished; it now stages the results.
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint item = 0u; item < kChunkSize; ++item)
            g_Tile[lane * kChunkSize + item] = results[item];
        if (lane == 0u)
            g_Carry = nextCarry;
        GroupMemoryBarrierWithGroupSync();
        for (uint i = lane; i < kTileSize && tile + i < width; i += kGroupSize)
            s_HoleDepth[rowBase + COLUMN(tile + i)] = g_Tile[i];
        // The next tile reads the last pixel of this one from the buffer.
        AllMemoryBarrierWithGroupSync();
    }
#undef COLUMN
}

// One work group per row. Dispatched as (height, 1, 1).
[shader("compute")]
[numthreads(256, 1, 1)]
void computeMain(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex)
{
    fillScanline(groupId.x, lane);
}
