// Copies the write counts of the forward pass (WRITE_COUNT variant of warp_forward) into a
// grayscale image: each channel holds min(count, 255) / 255, so an 8-bit dump of the image gives
// the number of payload updates issued to each target pixel (supplementary Sec. 5).
import vsh;

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;

[[vk::binding(0, 0)]] StructuredBuffer<uint> s_WriteCount;
[[vk::binding(1, 0)]] [format("rgba8")] RWTexture2D<float4> t_Count;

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

    const uint  count = s_WriteCount[uint(coord.y) * uint(pc.texSize.x) + uint(coord.x)];
    const float v     = float(min(count, 255u)) / 255.0;
    t_Count[coord]    = float4(v, v, v, 1.0);
}
