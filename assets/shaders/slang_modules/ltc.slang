// Linearly transformed cosines for rectangular area lights.
//
// Heitz, Dupuy, Hill, Neubelt, "Real-Time Polygonal-Light Shading with Linearly Transformed
// Cosines", ACM Transactions on Graphics 35(4), SIGGRAPH 2016. A GGX lobe is approximated by a
// linear transform of a clamped cosine, so its integral over a polygon has a closed form. The
// transform and the BRDF magnitude are tabulated over (roughness, view angle) in two 64x64
// lookup tables. Edge integration, horizon clipping and table lookup follow the authors'
// reference implementation.

module ltc;

public static const float kLtcLutSize = 64.0;
public static const float kLtcLutScale = (kLtcLutSize - 1.0) / kLtcLutSize;
public static const float kLtcLutBias = 0.5 / kLtcLutSize;
static const float kLtcPi = 3.14159265358979323846;

float3 safeNormalize(float3 value)
{
    const float lengthSquared = dot(value, value);
    return lengthSquared > 1e-12 ? value * rsqrt(lengthSquared) : float3(0.0);
}

// Edge integral of the clamped cosine between two unit vectors. A rational fit replaces
// acos(x) / sin(x) and includes the factor 1 / (2 pi).
float3 integrateEdgeVector(float3 v1, float3 v2)
{
    const float x = clamp(dot(v1, v2), -0.999999, 0.999999);
    const float y = abs(x);
    const float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    const float b = 3.4175940 + (4.1616724 + y) * y;
    const float value = a / b;
    const float thetaSinTheta =
        x > 0.0 ? value : 0.5 * rsqrt(max(1.0 - x * x, 1e-7)) - value;
    return cross(v1, v2) * thetaSinTheta;
}

float integrateEdge(float3 v1, float3 v2)
{
    return integrateEdgeVector(v1, v2).z;
}

// Clips the quad to the upper hemisphere z > 0. config has one bit per vertex above the
// horizon; count is the resulting vertex count, 0 when the quad is entirely below.
void clipQuadToHorizon(inout float3 L[5], out int count)
{
    int config = 0;
    if (L[0].z > 0.0) config += 1;
    if (L[1].z > 0.0) config += 2;
    if (L[2].z > 0.0) config += 4;
    if (L[3].z > 0.0) config += 8;
    count = 0;

    if (config == 1)
    {
        count = 3;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[3].z * L[0] + L[0].z * L[3];
    }
    else if (config == 2)
    {
        count = 3;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    }
    else if (config == 3)
    {
        count = 4;
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
        L[3] = -L[3].z * L[0] + L[0].z * L[3];
    }
    else if (config == 4)
    {
        count = 3;
        L[0] = -L[3].z * L[2] + L[2].z * L[3];
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
    }
    else if (config == 6)
    {
        count = 4;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    }
    else if (config == 7)
    {
        count = 5;
        L[4] = -L[3].z * L[0] + L[0].z * L[3];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    }
    else if (config == 8)
    {
        count = 3;
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
        L[1] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = L[3];
    }
    else if (config == 9)
    {
        count = 4;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[2].z * L[3] + L[3].z * L[2];
    }
    else if (config == 11)
    {
        count = 5;
        L[4] = L[3];
        L[3] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    }
    else if (config == 12)
    {
        count = 4;
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
    }
    else if (config == 13)
    {
        count = 5;
        L[4] = L[3];
        L[3] = L[2];
        L[2] = -L[1].z * L[2] + L[2].z * L[1];
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
    }
    else if (config == 14)
    {
        count = 5;
        L[4] = -L[0].z * L[3] + L[3].z * L[0];
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
    }
    else if (config == 15)
    {
        count = 4;
    }

    if (count == 3) L[3] = L[0];
    if (count == 4) L[4] = L[0];
}

// Inverse LTC transform for (roughness, n.v). brdfWeights receives the two terms that scale
// the specular result by f0 and by 1 - f0.
float3x3 inverseMatrixFromLut(float roughness,
                              float nDotV,
                              Texture2D ltcMatrix,
                              Texture2D ltcMagnitude,
                              SamplerState samplerState,
                              out float2 brdfWeights)
{
    float2 uv = float2(roughness, sqrt(max(1.0 - saturate(nDotV), 0.0)));
    uv = uv * kLtcLutScale + kLtcLutBias;
    const float4 t1 = ltcMatrix.SampleLevel(samplerState, uv, 0);
    const float4 t2 = ltcMagnitude.SampleLevel(samplerState, uv, 0);
    brdfWeights = t2.xy;
    // Rows of the matrix as used with mul(M, v).
    return float3x3(t1.x, 0.0, t1.z,
                    0.0,  1.0, 0.0,
                    t1.y, 0.0, t1.w);
}

// Integrates the transformed cosine over the quad as seen from position. The identity matrix
// gives the diffuse (clamped cosine) integral.
float3 evaluateLtc(float3 normal,
                   float3 viewDirection,
                   float3 position,
                   float3x3 inverseMatrix,
                   float3 points[4],
                   bool twoSided)
{
    float3 tangent1 = viewDirection - normal * dot(viewDirection, normal);
    if (dot(tangent1, tangent1) <= 1e-12)
    {
        const float3 axis =
            abs(normal.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
        tangent1 = cross(axis, normal);
    }
    tangent1 = safeNormalize(tangent1);
    const float3 tangent2 = cross(normal, tangent1);
    const float3x3 worldToBasis =
        float3x3(tangent1.x, tangent1.y, tangent1.z,
                 tangent2.x, tangent2.y, tangent2.z,
                 normal.x,   normal.y,   normal.z);
    inverseMatrix = mul(inverseMatrix, worldToBasis);

    float3 L[5];
    L[0] = mul(inverseMatrix, points[0] - position);
    L[1] = mul(inverseMatrix, points[1] - position);
    L[2] = mul(inverseMatrix, points[2] - position);
    L[3] = mul(inverseMatrix, points[3] - position);
    L[4] = 0.0;

    int count = 0;
    clipQuadToHorizon(L, count);
    if (count == 0)
        return 0.0;
    for (int i = 0; i < 5; ++i)
        L[i] = safeNormalize(L[i]);

    float sum = integrateEdge(L[0], L[1]) +
                integrateEdge(L[1], L[2]) +
                integrateEdge(L[2], L[3]);
    if (count >= 4) sum += integrateEdge(L[3], L[4]);
    if (count == 5) sum += integrateEdge(L[4], L[0]);
    sum = twoSided ? abs(sum) : max(0.0, sum);
    // sum is the form factor divided by 2 pi and is at most 0.5 for a valid polygon. The clamp
    // only bounds the result for numerically degenerate polygons at the horizon.
    sum = min(sum, kLtcPi);
    return float3(sum);
}

public struct LtcResult
{
    public float3 specular;
    public float3 diffuse;
};

public LtcResult evaluateLtcRect(float3 normal,
                                float3 viewDirection,
                                float3 position,
                                float3 points[4],
                                float roughness,
                                float3 diffuseColor,
                                float3 f0,
                                bool twoSided,
                                Texture2D ltcMatrix,
                                Texture2D ltcMagnitude,
                                SamplerState samplerState)
{
    float2 weights = 0.0;
    const float3x3 inverseMatrix =
        inverseMatrixFromLut(roughness,
                             saturate(dot(normal, viewDirection)),
                             ltcMatrix,
                             ltcMagnitude,
                             samplerState,
                             weights);
    LtcResult result;
    result.specular =
        evaluateLtc(normal, viewDirection, position, inverseMatrix, points, twoSided);
    result.specular *= f0 * weights.x + (1.0 - f0) * weights.y;
    const float3x3 identity =
        float3x3(1.0, 0.0, 0.0,
                 0.0, 1.0, 0.0,
                 0.0, 0.0, 1.0);
    result.diffuse =
        evaluateLtc(normal, viewDirection, position, identity, points, twoSided) *
        diffuseColor;
    return result;
}
