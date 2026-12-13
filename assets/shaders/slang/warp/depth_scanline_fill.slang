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

// Alg. 2, steps 2-11 for row y. The traversal is sequential because every hole depends on the
// pixels visited before it.
void fillScanline(RWStructuredBuffer<uint> payload, int y)
{
    const int direction = inferWarpDirection();
    const int first = direction >= 0 ? pc.size.x - 1 : 0;
    const int end = direction >= 0 ? -1 : pc.size.x;
    const int step = direction >= 0 ? -1 : 1;

    // Step 2: last depth 1, type unknown, previous pixel not valid.
    uint lastDepth = kDepthMask;
    bool lastWasValid = false;
    bool lastWasSky = false;
    for (int x = first; x != end; x += step)
    {
        const uint index = uint(y * pc.size.x + x);
        const uint value = payload[index];
        if (!isHole(value))
        {
            lastDepth = depthBits(value);
            lastWasSky = lastDepth == kDepthMask;
            // Steps 5 and 10: sky (depth 1) is recorded as a guide but does not count as a
            // valid predecessor, so a gap that follows sky is never repaired.
            lastWasValid = lastDepth != kDepthMask;
            continue;
        }

        const int nextX = x + step;
        if (lastWasValid && nextX != end)
        {
            const uint nextPayload = payload[uint(y * pc.size.x + nextX)];
            if (!isHole(nextPayload))
            {
                // Step 8: a valid-hole-valid pattern is treated as a coverage gap of the forward
                // projection. The pixel becomes valid with the preceding depth. A next pixel
                // outside the image counts as invalid.
                payload[index] = lastDepth;
                lastWasValid = true;
                continue;
            }
        }

        // Step 7: propagate the guide and keep the hole flag. Sky-guided holes use the reserved
        // payload 0xFFFFFFFE. Its depth bits 0x7FFFFFFE are never produced by the forward pass:
        // encoded 32-bit float depths just below 1 are 128 apart.
        payload[index] = lastWasSky ? 0xfffffffeu : makeHoleWithDepth(lastDepth);
        lastWasValid = false;
    }
}

// One row per thread: rows are independent, so 64 of them share a work group.
// Dispatched as ((height + 63) / 64, 1, 1).
[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 globalId : SV_DispatchThreadID)
{
    const int y = int(globalId.x);
    if (y >= pc.size.y)
        return;

    fillScanline(s_HoleDepth, y);
}
