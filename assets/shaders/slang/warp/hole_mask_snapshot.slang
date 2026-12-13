// Copies the payload buffer of the compute warp into two textures: the hole flag (bit 31) as a
// mask, 1 = hole, and the lower 31 bits as normalized depth. For a hole the depth is its guide.
//
// When scanline depth filling is enabled it has already run, so repaired one-pixel gaps count
// as valid here.
import vsh;

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;

[[vk::binding(0, 0)]] StructuredBuffer<uint> s_Payload;
[[vk::binding(1, 0)]] [format("r8")] RWTexture2D<float> t_Mask;
[[vk::binding(2, 0)]] [format("r32f")] RWTexture2D<float> t_Depth;

struct PushConstants
{
    int2 texSize;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    const int2 coord = int2(tid.xy);
    if (coord.x >= pc.texSize.x || coord.y >= pc.texSize.y)
        return;

    const uint payload = s_Payload[uint(coord.y) * uint(pc.texSize.x) + uint(coord.x)];
    t_Mask[coord]      = (payload & 0x80000000u) != 0u ? 1.0 : 0.0;
    t_Depth[coord]     = float(payload & 0x7FFFFFFFu) / float(0x7FFFFFFFu);
}
