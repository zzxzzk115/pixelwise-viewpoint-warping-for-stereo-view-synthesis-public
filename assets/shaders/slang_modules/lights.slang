// Light uniform block, rectangular area-light geometry and shadow-map sampling.
// The struct layouts match the CPU structs in source/app/include/upload_blocks.hpp.
module lights;

public static const int kMaxPointLights = 128;
public static const int kMaxAreaLights  = 32;

public struct DirectionalLight
{
    public float3   direction;
    public float    shadowBias;
    public float3   color;
    public float    intensity;
    public float4x4 lightSpaceMatrix;
};

public struct PointLight
{
    public float4 posIntensity; // xyz position, w intensity
    public float4 colorRadius;  // rgb color, a radius
};

public struct AreaLight
{
    public float4 posIntensity; // xyz position, w intensity
    public float4 uTwoSided;    // xyz half-axis U, w twoSided (0/1)
    public float4 vPadding;     // xyz half-axis V, w = 1: the emitter quad is not drawn
    public float4 color;        // rgb color, a unused
};

public struct LightBlock
{
    public int              useDirectionalLight;
    // The CPU side uploads an ivec4 here; std140 pads to directionalLight's 16-byte alignment.
    public int              _reservedY;
    public int              shadowsEnabled; // 0: the shadow map is not sampled
    public int              _reservedZ;
    public DirectionalLight directionalLight;
    public int              pointLightCount;
    public PointLight       pointLights[kMaxPointLights];
    public int              areaLightCount;
    // Occupies std140 padding between areaLightCount and the 16-byte aligned array.
    public float            emitterRadianceScale; // see areaLightEmissive
    public int              _reservedAreaZ;
    public int              _reservedAreaW;
    public AreaLight        areaLights[kMaxAreaLights];
    // Environment (environment module).
    //   skyParams  x = mode (0 off, 1 analytic, 2 map), y = radiance scale,
    //              z = cos(sun angular radius), w = sun radiance
    //   skyZenith / skyHorizon / skyGround  rgb radiance; skyHorizon.a = yaw of the map in turns
    public float4           skyParams;
    public float4           skyZenith;
    public float4           skyHorizon;
    public float4           skyGround;
};

// Area-light emitters are not scene meshes; their quads are generated in a vertex shader
// (area_light_debug.slang).

// Geometry ID written for emitter surfaces, outside the 1-based range of scene geometry.
public static const uint kAreaLightGeometryId = 0xFFFFu;

// Radiance of the visible emitter surface. At scale 1 it equals the radiance the area-light
// shading integrates over the quad; a smaller scale dims the visible quad only.
public float3 areaLightEmissive(float3 color, float intensity, float scale)
{
    return color * intensity * scale;
}

// Quad corners, drawn as the triangles 0-1-2 and 0-2-3.
public void areaLightCorners(AreaLight light, out float3 corners[4])
{
    const float3 center = light.posIntensity.xyz;
    const float3 u      = light.uTwoSided.xyz;
    const float3 v      = light.vPadding.xyz;
    corners[0] = center - u - v;
    corners[1] = center + u - v;
    corners[2] = center + u + v;
    corners[3] = center - u + v;
}

// Shadow visibility (1 = lit) of a light-clip-space position, with 3x3 percentage-closer
// filtering. Clip space is Y-up with depth in [0, 1]. Positions outside the light frustum are
// lit.
public float sampleShadowVisibility(float4 lightClip,
                                    Texture2D<float> shadowMap,
                                    SamplerComparisonState comparisonSampler,
                                    float depthBias)
{
    if (lightClip.w <= 0.0)
        return 1.0;

    const float3 ndc = lightClip.xyz / lightClip.w;
    const float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z < 0.0 || ndc.z > 1.0)
        return 1.0;

    uint width = 0, height = 0;
    shadowMap.GetDimensions(width, height);
    const float2 texel = 1.0 / float2(width, height);
    const float referenceDepth = ndc.z - max(depthBias, 0.0);

    float visibility = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            const float2 tapUv = uv + float2(x, y) * texel;
            // Samples outside the map are lit. This is tested explicitly, since a border color
            // for comparison samplers is not available on every backend.
            if (any(tapUv < 0.0) || any(tapUv > 1.0))
                visibility += 1.0;
            else
                visibility += shadowMap.SampleCmpLevelZero(
                    comparisonSampler, tapUv, referenceDepth);
        }
    }
    return visibility / 9.0;
}
