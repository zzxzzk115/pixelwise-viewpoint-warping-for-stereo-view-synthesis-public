// Temporal change of the reconstruction error between consecutive frames (Sec. VII-A, Eq. 13):
//
//   delta_t = (I_t - G_t) - (I_{t-1} - G_{t-1})
//
// with I the synthesized and G the ground-truth frame. The pass sums |delta_t| over pixels and
// channels, for the full image and for the pixels of the current hole mask. No motion
// compensation is applied. A reconstruction equal to the ground truth scores 0.
//
// The previous frames are kept in two persistent images that this pass reads and then
// overwrites. Each thread accesses only its own pixel. The pass has to run on consecutive
// frames; historyValid is 0 on the first frame of a sequence, which stores the history and
// contributes a zero count.
import vsh;

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;
static const int kThreads        = kWorkGroupSizeX * kWorkGroupSizeY;

[[vk::binding(0, 0)]] Texture2D t_Reference;
[[vk::binding(1, 0)]] Texture2D t_Test;
// One float4 per work group: (sum of |delta| over the three channels, 0, 0, pixel count). The
// full-image partials are followed by the hole-masked ones. The sums are formed without
// atomics, so they do not depend on execution order.
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> s_Partials;
[[vk::binding(3, 0)]] Texture2D<float> t_HoleMask;
[[vk::binding(4, 0)]] [format("rgba16f")] RWTexture2D<float4> t_PrevReference;
[[vk::binding(5, 0)]] [format("rgba16f")] RWTexture2D<float4> t_PrevTest;

struct PushConstants
{
    int2 texSize;
    int  groupsX;
    int  numGroups;    // hole-masked partials start here
    int  historyValid; // 0: store the history only
    int  pad0;
};
[[vk::push_constant]] PushConstants pc;

groupshared float4 g_Reduce[kThreads];
groupshared float4 g_ReduceHole[kThreads];

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint localIndex: SV_GroupIndex)
{
    const int2 coord  = int2(tid.xy);
    const bool inside = coord.x < pc.texSize.x && coord.y < pc.texSize.y;

    float error = 0.0;
    float count = 0.0;
    bool  hole  = false;

    if (inside)
    {
        const float3 refC  = t_Reference.Load(int3(coord, 0)).rgb;
        const float3 testC = t_Test.Load(int3(coord, 0)).rgb;

        if (pc.historyValid != 0)
        {
            const float3 e = abs((testC - t_PrevTest[coord].rgb) - (refC - t_PrevReference[coord].rgb));
            error = e.r + e.g + e.b; // the mean divides by 3 * count
            count = 1.0;
        }

        t_PrevReference[coord] = float4(refC, 1.0);
        t_PrevTest[coord]      = float4(testC, 1.0);

        hole = t_HoleMask.Load(int3(coord, 0)).r > 0.5;
    }

    // Parallel sum over the work group.
    const float4 partial = float4(error, 0.0, 0.0, count);
    g_Reduce[localIndex]     = partial;
    g_ReduceHole[localIndex] = hole ? partial : float4(0.0, 0.0, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = kThreads / 2; stride > 0; stride >>= 1)
    {
        if (localIndex < stride)
        {
            g_Reduce[localIndex] += g_Reduce[localIndex + stride];
            g_ReduceHole[localIndex] += g_ReduceHole[localIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (localIndex == 0)
    {
        const uint slot                       = gid.y * uint(pc.groupsX) + gid.x;
        s_Partials[slot]                      = g_Reduce[0];
        s_Partials[uint(pc.numGroups) + slot] = g_ReduceHole[0];
    }
}
