// Squared error (for RMSE and PSNR) and SSIM of a synthesized image against the ground truth
// rendered in the same frame, for the full image and for the hole region.
//
// SSIM: Wang, Bovik, Sheikh, Simoncelli, "Image quality assessment: from error visibility to
// structural similarity", IEEE Transactions on Image Processing 13(4), 2004. Computed on
// Rec. 709 luma with an 11x11 Gaussian window of standard deviation 1.5, C1 = (0.01 L)^2,
// C2 = (0.03 L)^2 and population (not sample) covariance. Only pixels whose window lies inside
// the image contribute; the regional SSIM averages the full-image map over those pixels of the
// region (supplementary Sec. 4). The parameters correspond to scikit-image's
// structural_similarity with gaussian_weights=True and use_sample_covariance=False.
import vsh;

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;
static const int kThreads        = kWorkGroupSizeX * kWorkGroupSizeY;

static const int   kSsimRadius = 5;
static const float kSsimSigma  = 1.5;

// Data range L. The inputs are display-referred color in [0, 1].
static const float kL  = 1.0;
static const float kC1 = (0.01 * kL) * (0.01 * kL);
static const float kC2 = (0.03 * kL) * (0.03 * kL);

[[vk::binding(0, 0)]] Texture2D t_Reference;
[[vk::binding(1, 0)]] Texture2D t_Test;
// One float4 per work group: (squared error summed over the three channels, SSIM sum, number
// of SSIM values, pixel count). The full-image partials are followed by the hole-region ones.
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> s_Partials;
// Hole mask, 1 = hole (hole_mask_snapshot.slang or hole_mask_alpha.slang).
[[vk::binding(3, 0)]] Texture2D<float> t_HoleMask;

struct PushConstants
{
    int2 texSize;
    int  groupsX;
    int  numGroups; // hole-masked partials start here
};
[[vk::push_constant]] PushConstants pc;

groupshared float4 g_Reduce[kThreads];
groupshared float4 g_ReduceHole[kThreads];

float3 fetch(Texture2D tex, int2 coord)
{
    return tex.Load(int3(coord, 0)).rgb;
}

// Rec. 709 luma.
float luma(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float gaussian(int dx, int dy)
{
    const float d2 = float(dx * dx + dy * dy);
    return exp(-d2 / (2.0 * kSsimSigma * kSsimSigma));
}

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint localIndex: SV_GroupIndex)
{
    const int2 coord = int2(tid.xy);
    const bool inside = coord.x < pc.texSize.x && coord.y < pc.texSize.y;

    float se        = 0.0;
    float ssim      = 0.0;
    float ssimCount = 0.0;
    float count     = 0.0;

    if (inside)
    {
        const float3 refC  = fetch(t_Reference, coord);
        const float3 testC = fetch(t_Test, coord);
        const float3 diff  = refC - testC;
        se    = dot(diff, diff);
        count = 1.0;

        const bool windowFits = coord.x >= kSsimRadius && coord.y >= kSsimRadius &&
                                coord.x < pc.texSize.x - kSsimRadius &&
                                coord.y < pc.texSize.y - kSsimRadius;
        if (windowFits)
        {
            float wSum = 0.0, muX = 0.0, muY = 0.0;
            for (int dy = -kSsimRadius; dy <= kSsimRadius; ++dy)
            {
                for (int dx = -kSsimRadius; dx <= kSsimRadius; ++dx)
                {
                    const float w = gaussian(dx, dy);
                    wSum += w;
                    muX  += w * luma(fetch(t_Reference, coord + int2(dx, dy)));
                    muY  += w * luma(fetch(t_Test, coord + int2(dx, dy)));
                }
            }
            muX /= wSum;
            muY /= wSum;

            float varX = 0.0, varY = 0.0, cov = 0.0;
            for (int dy = -kSsimRadius; dy <= kSsimRadius; ++dy)
            {
                for (int dx = -kSsimRadius; dx <= kSsimRadius; ++dx)
                {
                    const float w  = gaussian(dx, dy);
                    const float x  = luma(fetch(t_Reference, coord + int2(dx, dy))) - muX;
                    const float y  = luma(fetch(t_Test, coord + int2(dx, dy))) - muY;
                    varX += w * x * x;
                    varY += w * y * y;
                    cov  += w * x * y;
                }
            }
            // Population covariance: normalized by the weight sum.
            varX /= wSum;
            varY /= wSum;
            cov  /= wSum;

            ssim = ((2.0 * muX * muY + kC1) * (2.0 * cov + kC2)) /
                   ((muX * muX + muY * muY + kC1) * (varX + varY + kC2));
            ssimCount = 1.0;
        }
    }

    const bool hole =
        inside && t_HoleMask.Load(int3(coord, 0)).r > 0.5;

    // Parallel sum over the work group.
    g_Reduce[localIndex]     = float4(se, ssim, ssimCount, count);
    g_ReduceHole[localIndex] = hole ? float4(se, ssim, ssimCount, count) : float4(0.0, 0.0, 0.0, 0.0);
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
