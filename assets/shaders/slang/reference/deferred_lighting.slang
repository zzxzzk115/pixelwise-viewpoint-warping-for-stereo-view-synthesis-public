// Deferred lighting of the reference renderer. A fullscreen pass shades the G-buffer with the
// OpenPBR surface model (openpbr module): one shadowed directional light, point lights,
// rectangular area lights and an ambient term. ENABLE_LTC evaluates the area lights with
// linearly transformed cosines (ltc module). Sky pixels (depth 1) show the environment.
import vsh;
import camera;
import lights;
import openpbr;
import environment;

[VshKeyword("ENABLE_HBAO", "bool", "permute", "global")]
[VshKeyword("ENABLE_LTC", "bool", "permute", "global")]
[VshKeyword("ENABLE_ENV_MAP", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef ENABLE_HBAO
#define ENABLE_HBAO 0
#endif
#ifndef ENABLE_LTC
#define ENABLE_LTC 0
#endif
#ifndef ENABLE_ENV_MAP
#define ENABLE_ENV_MAP 0
#endif

[[vk::binding(0, 0)]] ConstantBuffer<Camera> u_Camera;
[[vk::binding(1, 0)]] ConstantBuffer<LightBlock> u_LightBlock;

[[vk::binding(0, 1)]] Texture2D t_GAlbedo;
[[vk::binding(1, 1)]] Texture2D t_GNormal;
[[vk::binding(2, 1)]] Texture2D t_GEmissive;
[[vk::binding(3, 1)]] Texture2D t_GMetallicRoughnessAO;
[[vk::binding(4, 1)]] Texture2D t_GDepth;
[[vk::binding(5, 1)]] Texture2D<float> t_ShadowMap;
#if ENABLE_HBAO
[[vk::binding(6, 1)]] Texture2D t_HBAO;
#endif
[[vk::binding(7, 1)]] SamplerState s_Linear;
[[vk::binding(11, 1)]] SamplerComparisonState s_Shadow;
[[vk::binding(8, 1)]] Texture2D t_GCoatSpec; // specular weight, coat weight and roughness, coat IOR
#if ENABLE_LTC
[[vk::binding(9, 1)]] Texture2D t_LtcMatrix;
[[vk::binding(10, 1)]] Texture2D t_LtcMagnitude;
#endif
#if ENABLE_ENV_MAP
[[vk::binding(12, 1)]] Texture2D t_EnvMap;
[[vk::binding(13, 1)]] SamplerState s_EnvMap;
#endif

struct VSOutput
{
    float4 clipPos : SV_Position;
    float2 uv : TEXCOORD0;
};

#if ENABLE_HBAO
float sampleBlurredHbao(float2 uv)
{
    uint width = 0, height = 0;
    t_HBAO.GetDimensions(width, height);
    const float2 texel = 1.0 / float2(width, height);
    float result = 0.0;
    const float weights[3] = {1.0, 2.0, 1.0};
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            result += t_HBAO.SampleLevel(s_Linear, uv + float2(x, y) * texel, 0).r *
                      weights[x + 1] * weights[y + 1];
        }
    }
    return result / 16.0;
}
#endif

[shader("vertex")]
VSOutput vertexMain(uint vertexId: SV_VertexID)
{
    VSOutput o;
    // Fullscreen triangle. Clip space is Y-up and texture v grows downward, so v is flipped.
    const float2 corner = float2((vertexId << 1) & 2, vertexId & 2);
    o.clipPos           = float4(corner * 2.0 - 1.0, 0.0, 1.0);
    o.uv                = float2(corner.x, 1.0 - corner.y);
    return o;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target0
{
    // Depth 1 classifies the pixel as sky. It is loaded at the integer pixel coordinate so that
    // the classification is exact per pixel.
    const float depth = t_GDepth.Load(int3(int2(input.clipPos.xy), 0)).r;
    if (depth >= 1.0)
    {
        if (!environmentEnabled(u_LightBlock))
            discard;
        const float3 rayDir = environmentRayDirection(u_Camera, input.uv);
#if ENABLE_ENV_MAP
        return float4(evalEnvironmentMap(u_LightBlock, t_EnvMap, s_EnvMap, rayDir), 1.0);
#else
        return float4(evalEnvironment(u_LightBlock, rayDir), 1.0);
#endif
    }

    const float4 albedoSample        = t_GAlbedo.Sample(s_Linear, input.uv);
    const float4 normalSample        = t_GNormal.Sample(s_Linear, input.uv);
    const float4 emissiveSample      = t_GEmissive.Sample(s_Linear, input.uv);
    const float3 albedo              = albedoSample.rgb;
    const float3 normal              = normalSample.rgb;
    const float3 emissive            = emissiveSample.rgb;
    const float4 metallicRoughnessAO = t_GMetallicRoughnessAO.Sample(s_Linear, input.uv);

    // A zero normal marks emissive-only surfaces (area light quads, unlit materials).
    if (length(normal) < 1e-5)
        return float4(emissive, 1.0);

    const float3 fragPosViewSpace = viewPositionFromDepth(depth, input.uv, u_Camera.inversedProjection);
    const float3 fragPos          = mul(u_Camera.inversedView, float4(fragPosViewSpace, 1.0)).xyz;

    float ao = metallicRoughnessAO.b;
#if ENABLE_HBAO
    ao *= sampleBlurredHbao(input.uv);
#endif

    // OpenPBR base and specular lobes from the metallic-roughness parameters.
    OpenPBRSurface surface = makeOpenPBRFromMR(albedo, emissive, metallicRoughnessAO.r, metallicRoughnessAO.g, ao);

    // Specular weight, specular color and coat parameters from the G-buffer. IORs are stored
    // remapped from [1, 3] to [0, 1]. The specular color is in the alpha channels of the albedo,
    // normal and emissive targets.
    const float4 coatSpec  = t_GCoatSpec.Sample(s_Linear, input.uv);
    surface.specular_weight = coatSpec.r;
    surface.specular_ior    = 1.0 + 2.0 * metallicRoughnessAO.a;
    surface.specular_color  = float3(albedoSample.a, normalSample.a, emissiveSample.a);
    surface.coat_weight     = coatSpec.g;
    surface.coat_roughness  = clamp(coatSpec.b, 0.03, 1.0);
    surface.coat_ior        = 1.0 + 2.0 * coatSpec.a;

    const float3 viewDir = normalize(cameraPosition(u_Camera) - fragPos);

    const float4 lightClip =
        mul(u_LightBlock.directionalLight.lightSpaceMatrix, float4(fragPos, 1.0));
    const float directionalVisibility =
        u_LightBlock.shadowsEnabled == 0
            ? 1.0
            : sampleShadowVisibility(lightClip,
                                     t_ShadowMap,
                                     s_Shadow,
                                     u_LightBlock.directionalLight.shadowBias);

    float3 finalColor =
        evalOpenPBR(
            surface, u_LightBlock, normal, viewDir, fragPos, directionalVisibility, !ENABLE_LTC);
#if ENABLE_LTC
    finalColor += evalOpenPBRAreaLtc(
        surface, u_LightBlock, normal, viewDir, fragPos, t_LtcMatrix, t_LtcMagnitude, s_Linear);
#endif

    return float4(finalColor, 1.0);
}
