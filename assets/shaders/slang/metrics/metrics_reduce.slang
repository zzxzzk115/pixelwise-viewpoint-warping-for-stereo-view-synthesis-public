// Sums the per-work-group partial results of a metric pass into one accumulator slot.
//
// A single work group of 256 threads: each thread sums every 256th partial, then the group
// reduces its 256 sums. Neither this shader nor the metric passes use atomics, so the totals
// do not depend on execution order.
//
// The accumulator is a 6x1 RGBA32F texture that persists across frames and is read back on the
// CPU. Slots 0/1: squared error and SSIM sums, full image and hole region. Slots 2/3: FLIP.
// Slots 4/5: temporal error change.
import vsh;

static const int kThreads = 256;

[[vk::binding(0, 0)]] StructuredBuffer<float4> s_Partials;
[[vk::binding(1, 0)]] [format("rgba32f")] RWTexture2D<float4> t_Accum;

struct PushConstants
{
    int count;  // number of partials in this block
    int outX;   // accumulator slot to write
    int offset; // first partial of the block; the full-image block precedes the hole-region block
    // Non-zero adds to the slot instead of replacing it. The temporal metric keeps a running
    // total over a sequence; 0 on the first frame of a sequence resets it.
    int accumulate;
};
[[vk::push_constant]] PushConstants pc;

groupshared float4 g_Reduce[kThreads];

[shader("compute")]
[numthreads(kThreads, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID, uint localIndex: SV_GroupIndex)
{
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    for (int i = int(localIndex); i < pc.count; i += kThreads)
        sum += s_Partials[pc.offset + i];

    g_Reduce[localIndex] = sum;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = kThreads / 2; stride > 0; stride >>= 1)
    {
        if (localIndex < stride)
            g_Reduce[localIndex] += g_Reduce[localIndex + stride];
        GroupMemoryBarrierWithGroupSync();
    }

    if (localIndex == 0)
    {
        const float4 prior = pc.accumulate != 0 ? t_Accum[int2(pc.outX, 0)] : float4(0.0, 0.0, 0.0, 0.0);
        t_Accum[int2(pc.outX, 0)] = prior + g_Reduce[0];
    }
}
