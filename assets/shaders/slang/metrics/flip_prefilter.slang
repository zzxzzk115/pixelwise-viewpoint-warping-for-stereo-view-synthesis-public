// FLIP, first pass: horizontal half of the two separable filters.
//
// Andersson, Nilsson, Akenine-Moller, Oskarsson, Astrom, Fairchild, "FLIP: A Difference
// Evaluator for Alternating Images", Proceedings of the ACM on Computer Graphics and
// Interactive Techniques 3(2), 2020. Constants, color space conversions and filter
// construction follow the reference implementation (NVlabs/flip, FLIP.h).
//
// FLIP filters the image pair twice: a spatial contrast-sensitivity filter on YCxCz, and a
// feature filter (a Gaussian with its first and second derivatives) on the gray channel. Both
// are separable, so this pass applies the horizontal halves and flip_final.slang the vertical
// ones.
//
// Input: the reference implementation takes sRGB and linearizes it. The inputs here are
// already linear, so they are only clamped to [0, 1].
import vsh;

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;

// Spatial filter constants (GaussianConstants in FLIP.h).
static const float3 kA1 = float3(1.0, 1.0, 34.1);
static const float3 kB1 = float3(0.0047, 0.0053, 0.04);
static const float3 kA2 = float3(0.0, 0.0, 13.5);
static const float3 kB2 = float3(1.0e-5, 1.0e-5, 0.025);

// Width parameter gw of the feature filter.
static const float kGw = 0.082;

static const float kPi   = 3.14159265358979323846;
static const float kPiSq = kPi * kPi;

[[vk::binding(0, 0)]] Texture2D t_Reference;
[[vk::binding(1, 0)]] Texture2D t_Test;
// (Y, Cx, Cz1, Cz2) after the horizontal spatial filter. The Cz filter is a sum of two
// Gaussians; each is filtered separately and the vertical pass adds them.
[[vk::binding(2, 0)]] [format("rgba32f")] RWTexture2D<float4> t_SpatialRef;
[[vk::binding(3, 0)]] [format("rgba32f")] RWTexture2D<float4> t_SpatialTest;
// (dx, ddx, gaussian, 0) after the horizontal feature filter.
[[vk::binding(4, 0)]] [format("rgba32f")] RWTexture2D<float4> t_FeatureRef;
[[vk::binding(5, 0)]] [format("rgba32f")] RWTexture2D<float4> t_FeatureTest;

struct PushConstants
{
    int2  texSize;
    float ppd;
    int   spatialRadius;
    int   featureRadius;
    int   pad0;
    int   pad1;
    int   pad2;
};
[[vk::push_constant]] PushConstants pc;

// Gaussian in the (a, b) form of the spatial filter.
float gaussianAB(float x2, float a, float b)
{
    return a * sqrt(kPi / b) * exp(-kPiSq * x2 / b);
}

// Square-root form, which separates the two Gaussians of the Cz filter.
float gaussianSqrtAB(float x2, float a, float b)
{
    return sqrt(a * sqrt(kPi / b)) * exp(-kPiSq * x2 / b);
}

float gaussianSigma(float x, float sigma)
{
    return exp(-(x * x) / (2.0 * sigma * sigma));
}

float3 linearRgbToXyz(float3 rgb)
{
    return float3(dot(rgb, float3(10135552.0 / 24577794.0, 8788810.0 / 24577794.0, 4435075.0 / 24577794.0)),
                  dot(rgb, float3(2613072.0 / 12288897.0, 8788810.0 / 12288897.0, 887015.0 / 12288897.0)),
                  dot(rgb, float3(1425312.0 / 73733382.0, 8788810.0 / 73733382.0, 70074185.0 / 73733382.0)));
}

// Reciprocal of the D65 reference illuminant.
static const float3 kInvIlluminant = float3(1.052156925, 1.0, 0.918357670);

float3 xyzToYCxCz(float3 xyz)
{
    xyz *= kInvIlluminant;
    return float3(116.0 * xyz.y - 16.0, 500.0 * (xyz.x - xyz.y), 200.0 * (xyz.y - xyz.z));
}

float3 fetchYCxCz(Texture2D tex, int2 coord)
{
    const int2 c = clamp(coord, int2(0, 0), pc.texSize - int2(1, 1));
    // The input is linear. FLIP is defined on [0, 1].
    const float3 linearRgb = saturate(tex.Load(int3(c, 0)).rgb);
    return xyzToYCxCz(linearRgbToXyz(linearRgb));
}

float yCxCzToGray(float3 ycxcz)
{
    return (ycxcz.x + 16.0) / 116.0;
}

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    const int2 coord = int2(tid.xy);
    if (coord.x >= pc.texSize.x || coord.y >= pc.texSize.y)
        return;

    const float deltaX = 1.0 / pc.ppd;

    // Spatial filter, horizontal. The first loop sums the weights for normalization.
    float2 sumYCx = float2(0.0, 0.0);
    float2 sumCz  = float2(0.0, 0.0);
    for (int i = -pc.spatialRadius; i <= pc.spatialRadius; ++i)
    {
        const float ix2 = (float(i) * deltaX) * (float(i) * deltaX);
        sumYCx += float2(gaussianAB(ix2, kA1.x, kB1.x), gaussianAB(ix2, kA1.y, kB1.y));
        sumCz += float2(gaussianSqrtAB(ix2, kA1.z, kB1.z), gaussianSqrtAB(ix2, kA2.z, kB2.z));
    }
    const float2 normYCx = float2(1.0 / sumYCx.x, 1.0 / sumYCx.y);
    const float  normCz  = 1.0 / sqrt(sumCz.x * sumCz.x + sumCz.y * sumCz.y);

    float4 spatialRef  = float4(0.0, 0.0, 0.0, 0.0);
    float4 spatialTest = float4(0.0, 0.0, 0.0, 0.0);
    for (int i = -pc.spatialRadius; i <= pc.spatialRadius; ++i)
    {
        const float ix2 = (float(i) * deltaX) * (float(i) * deltaX);
        const float2 wYCx = float2(gaussianAB(ix2, kA1.x, kB1.x) * normYCx.x,
                                   gaussianAB(ix2, kA1.y, kB1.y) * normYCx.y);
        const float2 wCz  = float2(gaussianSqrtAB(ix2, kA1.z, kB1.z) * normCz,
                                   gaussianSqrtAB(ix2, kA2.z, kB2.z) * normCz);

        const float3 r = fetchYCxCz(t_Reference, coord + int2(i, 0));
        const float3 t = fetchYCxCz(t_Test, coord + int2(i, 0));
        spatialRef += float4(wYCx.x * r.x, wYCx.y * r.y, wCz.x * r.z, wCz.y * r.z);
        spatialTest += float4(wYCx.x * t.x, wYCx.y * t.y, wCz.x * t.z, wCz.y * t.z);
    }
    t_SpatialRef[coord]  = spatialRef;
    t_SpatialTest[coord] = spatialTest;

    // Feature filter, horizontal. Positive and negative derivative weights are normalized
    // separately.
    const float stdDev = 0.5 * kGw * pc.ppd;

    float gSum = 0.0, dgPos = 0.0, dgNeg = 0.0, ddgPos = 0.0, ddgNeg = 0.0;
    for (int i = -pc.featureRadius; i <= pc.featureRadius; ++i)
    {
        const float g = gaussianSigma(float(i), stdDev);
        gSum += g;
        const float dg = -float(i) * g;
        if (dg > 0.0)
            dgPos += dg;
        else
            dgNeg -= dg;
        const float ddg = (float(i) * float(i) / (stdDev * stdDev) - 1.0) * g;
        if (ddg > 0.0)
            ddgPos += ddg;
        else
            ddgNeg -= ddg;
    }

    float3 featureRef  = float3(0.0, 0.0, 0.0); // (dx, ddx, gaussian)
    float3 featureTest = float3(0.0, 0.0, 0.0);
    for (int i = -pc.featureRadius; i <= pc.featureRadius; ++i)
    {
        const float g   = gaussianSigma(float(i), stdDev) / gSum;
        const float dgR = -float(i) * gaussianSigma(float(i), stdDev);
        const float dg  = dgR / (dgR > 0.0 ? dgPos : dgNeg);
        const float ddgR =
            (float(i) * float(i) / (stdDev * stdDev) - 1.0) * gaussianSigma(float(i), stdDev);
        const float ddg = ddgR / (ddgR > 0.0 ? ddgPos : ddgNeg);

        const float gr = yCxCzToGray(fetchYCxCz(t_Reference, coord + int2(i, 0)));
        const float gt = yCxCzToGray(fetchYCxCz(t_Test, coord + int2(i, 0)));
        featureRef += float3(dg * gr, ddg * gr, g * gr);
        featureTest += float3(dg * gt, ddg * gt, g * gt);
    }
    t_FeatureRef[coord]  = float4(featureRef, 0.0);
    t_FeatureTest[coord] = float4(featureTest, 0.0);
}
