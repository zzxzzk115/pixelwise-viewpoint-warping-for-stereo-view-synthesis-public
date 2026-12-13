// FLIP, second pass: vertical half of the two separable filters, then the per-pixel error
//
//     error = colorDifference ^ (1 - featureDifference)
//
// and its sum. Provenance and input conventions are given in flip_prefilter.slang, which
// produces the four intermediate images read here. Outputs one float4 per work group,
// (sum of error, 0, 0, pixel count), full image first and hole region second.
import vsh;

[VshKeyword("ERROR_MAP", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef ERROR_MAP
#define ERROR_MAP 0
#endif

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;
static const int kThreads        = kWorkGroupSizeX * kWorkGroupSizeY;

static const float3 kA1 = float3(1.0, 1.0, 34.1);
static const float3 kB1 = float3(0.0047, 0.0053, 0.04);
static const float3 kA2 = float3(0.0, 0.0, 13.5);
static const float3 kB2 = float3(1.0e-5, 1.0e-5, 0.025);

// Spatial filter constants, as in flip_prefilter.slang.
static const float kGqc = 0.7;
static const float kGpc = 0.4;
static const float kGpt = 0.95;
static const float kGw  = 0.082;
static const float kGqf = 0.5;

static const float kPi   = 3.14159265358979323846;
static const float kPiSq = kPi * kPi;

static const float3 kIlluminant    = float3(0.950428545, 1.0, 1.088900371);
static const float3 kInvIlluminant = float3(1.052156925, 1.0, 0.918357670);

[[vk::binding(0, 0)]] Texture2D t_SpatialRef;
[[vk::binding(1, 0)]] Texture2D t_SpatialTest;
[[vk::binding(2, 0)]] Texture2D t_FeatureRef;
[[vk::binding(3, 0)]] Texture2D t_FeatureTest;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> s_Partials;
// Hole mask, 1 = hole.
[[vk::binding(5, 0)]] Texture2D<float> t_HoleMask;
#if ERROR_MAP
// Per-pixel error of the full image with the magma color map.
[[vk::binding(6, 0)]] [format("rgba8")] RWTexture2D<float4> t_ErrorMap;
#endif

struct PushConstants
{
    int2  texSize;
    float ppd;
    int   spatialRadius;
    int   featureRadius;
    int   groupsX;
    int   numGroups; // hole-masked partials start here
    int   pad1;
};
[[vk::push_constant]] PushConstants pc;

groupshared float4 g_Reduce[kThreads];
groupshared float4 g_ReduceHole[kThreads];

float gaussianAB(float x2, float a, float b)
{
    return a * sqrt(kPi / b) * exp(-kPiSq * x2 / b);
}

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

float3 xyzToLinearRgb(float3 xyz)
{
    return float3(dot(xyz, float3(3.241003275, -1.537398934, -0.498615861)),
                  dot(xyz, float3(-0.969224334, 1.875930071, 0.041554224)),
                  dot(xyz, float3(0.055639423, -0.204011202, 1.057148933)));
}

float3 yCxCzToXyz(float3 ycxcz)
{
    const float y  = (ycxcz.x + 16.0) / 116.0;
    const float cx = ycxcz.y / 500.0;
    const float cz = ycxcz.z / 200.0;
    return float3(y + cx, y, y - cz) * kIlluminant;
}

float3 xyzToCieLab(float3 xyz)
{
    const float delta      = 6.0 / 29.0;
    const float deltaCube  = delta * delta * delta;
    const float factor     = 1.0 / (3.0 * delta * delta);
    const float term       = 4.0 / 29.0;

    xyz *= kInvIlluminant;
    const float3 f = float3(xyz.x > deltaCube ? pow(xyz.x, 1.0 / 3.0) : factor * xyz.x + term,
                            xyz.y > deltaCube ? pow(xyz.y, 1.0 / 3.0) : factor * xyz.y + term,
                            xyz.z > deltaCube ? pow(xyz.z, 1.0 / 3.0) : factor * xyz.z + term);
    return float3(116.0 * f.y - 16.0, 500.0 * (f.x - f.y), 200.0 * (f.y - f.z));
}

float hunt(float luminance, float chrominance)
{
    return 0.01 * luminance * chrominance;
}

float hyab(float3 a, float3 b)
{
    return abs(a.x - b.x) + sqrt((a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

// Largest color difference: HyAB distance between green and blue, as in the reference
// implementation. It scales the remapping of the color difference to [0, 1].
float maxDistance()
{
    float3 green = xyzToCieLab(linearRgbToXyz(float3(0.0, 1.0, 0.0)));
    float3 blue  = xyzToCieLab(linearRgbToXyz(float3(0.0, 0.0, 1.0)));
    green = float3(green.x, hunt(green.x, green.y), hunt(green.x, green.z));
    blue  = float3(blue.x, hunt(blue.x, blue.y), hunt(blue.x, blue.z));
    return pow(hyab(green, blue), kGqc);
}

float4 loadClamped(Texture2D tex, int2 coord)
{
    return tex.Load(int3(clamp(coord, int2(0, 0), pc.texSize - int2(1, 1)), 0));
}

#if ERROR_MAP
// Magma color map, which FLIP uses for error maps. Polynomial fit by Matt Zucker (Shadertoy
// 3lBXR3, CC0).
float3 magma(float t)
{
    const float3 c0 = float3(-0.002136485053939582, -0.000749655052795221, -0.005386127855323933);
    const float3 c1 = float3(0.2516605407371642, 0.6775232436837668, 2.494026599312351);
    const float3 c2 = float3(8.353717279216625, -3.577719514958484, 0.3144679030132573);
    const float3 c3 = float3(-27.66873308576866, 14.26473078096533, -13.64921318813922);
    const float3 c4 = float3(52.17613981234068, -27.94360607168351, 12.94416944238394);
    const float3 c5 = float3(-50.76852536473588, 29.04658282127291, 4.23415299384598);
    const float3 c6 = float3(18.65570506591883, -11.48977351997711, -5.601961508734096);
    return c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
}
#endif

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint localIndex: SV_GroupIndex)
{
    const int2 coord  = int2(tid.xy);
    const bool inside = coord.x < pc.texSize.x && coord.y < pc.texSize.y;

    float error = 0.0;
    float count = 0.0;

    if (inside)
    {
        const float deltaX = 1.0 / pc.ppd;

        // Spatial filter, vertical, then the color difference.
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

        float4 filteredRef  = float4(0.0, 0.0, 0.0, 0.0);
        float4 filteredTest = float4(0.0, 0.0, 0.0, 0.0);
        for (int i = -pc.spatialRadius; i <= pc.spatialRadius; ++i)
        {
            const float ix2 = (float(i) * deltaX) * (float(i) * deltaX);
            const float2 wYCx = float2(gaussianAB(ix2, kA1.x, kB1.x) * normYCx.x,
                                       gaussianAB(ix2, kA1.y, kB1.y) * normYCx.y);
            const float2 wCz  = float2(gaussianSqrtAB(ix2, kA1.z, kB1.z) * normCz,
                                       gaussianSqrtAB(ix2, kA2.z, kB2.z) * normCz);

            const float4 r = loadClamped(t_SpatialRef, coord + int2(0, i));
            const float4 t = loadClamped(t_SpatialTest, coord + int2(0, i));
            filteredRef += float4(wYCx.x * r.x, wYCx.y * r.y, wCz.x * r.z, wCz.y * r.w);
            filteredTest += float4(wYCx.x * t.x, wYCx.y * t.y, wCz.x * t.z, wCz.y * t.w);
        }

        // Cz is the sum of its two separated Gaussians. The filtered color is clamped in linear
        // RGB, since filtering can leave the [0, 1] range FLIP is defined on.
        float3 ycxczRef  = float3(filteredRef.x, filteredRef.y, filteredRef.z + filteredRef.w);
        float3 ycxczTest = float3(filteredTest.x, filteredTest.y, filteredTest.z + filteredTest.w);
        float3 labRef    = saturate(xyzToLinearRgb(yCxCzToXyz(ycxczRef)));
        float3 labTest   = saturate(xyzToLinearRgb(yCxCzToXyz(ycxczTest)));
        labRef  = xyzToCieLab(linearRgbToXyz(labRef));
        labTest = xyzToCieLab(linearRgbToXyz(labTest));
        labRef  = float3(labRef.x, hunt(labRef.x, labRef.y), hunt(labRef.x, labRef.z));
        labTest = float3(labTest.x, hunt(labTest.x, labTest.y), hunt(labTest.x, labTest.z));

        const float cmax   = maxDistance();
        const float pccmax = kGpc * cmax;
        float colorDifference = pow(hyab(labRef, labTest), kGqc);
        // Remap to [0, 1]: values below pccmax to [0, gpt], the rest to (gpt, 1].
        colorDifference = colorDifference < pccmax
                              ? colorDifference * (kGpt / pccmax)
                              : kGpt + ((colorDifference - pccmax) / (cmax - pccmax)) * (1.0 - kGpt);

        // Feature filter, vertical, then the feature difference.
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

        float dxRef = 0.0, ddxRef = 0.0, dyRef = 0.0, ddyRef = 0.0;
        float dxTest = 0.0, ddxTest = 0.0, dyTest = 0.0, ddyTest = 0.0;
        for (int i = -pc.featureRadius; i <= pc.featureRadius; ++i)
        {
            const float gRaw   = gaussianSigma(float(i), stdDev);
            const float g      = gRaw / gSum;
            const float dgRaw  = -float(i) * gRaw;
            const float dg     = dgRaw / (dgRaw > 0.0 ? dgPos : dgNeg);
            const float ddgRaw = (float(i) * float(i) / (stdDev * stdDev) - 1.0) * gRaw;
            const float ddg    = ddgRaw / (ddgRaw > 0.0 ? ddgPos : ddgNeg);

            const float3 r = loadClamped(t_FeatureRef, coord + int2(0, i)).xyz;
            const float3 t = loadClamped(t_FeatureTest, coord + int2(0, i)).xyz;

            // The x derivatives were taken in the first pass and need only the Gaussian here.
            // The y derivatives are taken from the horizontally smoothed channel.
            dxRef += g * r.x;
            ddxRef += g * r.y;
            dyRef += dg * r.z;
            ddyRef += ddg * r.z;
            dxTest += g * t.x;
            ddxTest += g * t.y;
            dyTest += dg * t.z;
            ddyTest += ddg * t.z;
        }

        const float edgeRef   = sqrt(dxRef * dxRef + dyRef * dyRef);
        const float edgeTest  = sqrt(dxTest * dxTest + dyTest * dyTest);
        const float pointRef  = sqrt(ddxRef * ddxRef + ddyRef * ddyRef);
        const float pointTest = sqrt(ddxTest * ddxTest + ddyTest * ddyTest);

        const float featureDifference =
            pow(max(abs(edgeRef - edgeTest), abs(pointRef - pointTest)) / sqrt(2.0), kGqf);

        error = pow(colorDifference, 1.0 - featureDifference);
        count = 1.0;
#if ERROR_MAP
        t_ErrorMap[coord] = float4(saturate(magma(error)), 1.0);
#endif
    }

    const bool hole =
        inside && t_HoleMask.Load(int3(coord, 0)).r > 0.5;

    // Parallel sum over the work group.
    g_Reduce[localIndex]     = float4(error, 0.0, 0.0, count);
    g_ReduceHole[localIndex] = hole ? float4(error, 0.0, 0.0, count) : float4(0.0, 0.0, 0.0, 0.0);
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
