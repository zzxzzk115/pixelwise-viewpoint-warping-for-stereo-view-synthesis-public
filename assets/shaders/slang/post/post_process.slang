// Post-processing of the reference renderer: FXAA, screen-space reflections and tone mapping,
// each optional and applied in that order.
//
// FXAA: T. Lottes, "FXAA", NVIDIA white paper, 2009.
// Screen-space reflections: a depth-buffer march in screen space after M. McGuire and M. Mara,
// "Efficient GPU Screen-Space Ray Tracing", Journal of Computer Graphics Techniques 3(4), 2014.
import vsh;
import camera;
import brdf;

[VshKeyword("ENABLE_SSR", "bool", "permute", "global")]
[VshKeyword("ENABLE_TONEMAP", "bool", "permute", "global")]
[VshKeyword("ENABLE_FXAA", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef ENABLE_SSR
#define ENABLE_SSR 0
#endif
#ifndef ENABLE_TONEMAP
#define ENABLE_TONEMAP 0
#endif
#ifndef ENABLE_FXAA
#define ENABLE_FXAA 0
#endif

[[vk::binding(0, 0)]] ConstantBuffer<Camera> u_Camera;
[[vk::binding(0, 1)]] Texture2D t_Color;
[[vk::binding(1, 1)]] Texture2D t_Depth;
[[vk::binding(2, 1)]] Texture2D t_Normal;
[[vk::binding(3, 1)]] Texture2D t_MetallicRoughnessAO;
[[vk::binding(4, 1)]] SamplerState s_Linear;

struct PostSettings
{
    float reflectionFactor;
    uint maxSteps;
    uint binaryRefinement;
    float stride;
    float thickness;
    uint toneMapOperator; // curve applied by ENABLE_TONEMAP; see toneMap()
};
[[vk::push_constant]] PostSettings u_Post;

struct VSOutput
{
    float4 clipPos : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint vertexId : SV_VertexID)
{
    VSOutput o;
    const float2 corner = float2((vertexId << 1) & 2, vertexId & 2);
    o.clipPos = float4(corner * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(corner.x, 1.0 - corner.y);
    return o;
}

float luminance(float3 color)
{
    return dot(color, float3(0.299, 0.587, 0.114));
}

// Edge-directed blur along the local luma gradient, from four diagonal neighbors.
float3 fxaa(float2 uv)
{
    uint width = 0, height = 0;
    t_Color.GetDimensions(width, height);
    const float2 rcpFrame = 1.0 / float2(width, height);
    const float2 shifted = uv - rcpFrame * 0.75;
    const float3 rgbNW = t_Color.SampleLevel(s_Linear, shifted, 0).rgb;
    const float3 rgbNE = t_Color.SampleLevel(s_Linear, shifted + float2(rcpFrame.x, 0.0), 0).rgb;
    const float3 rgbSW = t_Color.SampleLevel(s_Linear, shifted + float2(0.0, rcpFrame.y), 0).rgb;
    const float3 rgbSE = t_Color.SampleLevel(s_Linear, shifted + rcpFrame, 0).rgb;
    const float3 rgbM = t_Color.SampleLevel(s_Linear, uv, 0).rgb;

    const float lumaNW = luminance(rgbNW);
    const float lumaNE = luminance(rgbNE);
    const float lumaSW = luminance(rgbSW);
    const float lumaSE = luminance(rgbSE);
    const float lumaM = luminance(rgbM);
    const float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    const float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

    float2 direction;
    direction.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    direction.y = (lumaNW + lumaSW) - (lumaNE + lumaSE);
    const float reduce =
        max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 / 16.0), 1.0 / 64.0);
    const float reciprocalMin = 1.0 / (min(abs(direction.x), abs(direction.y)) + reduce);
    direction = clamp(direction * reciprocalMin, -16.0, 16.0) * rcpFrame;

    const float3 rgbA =
        0.5 * (t_Color.SampleLevel(s_Linear, uv + direction * (1.0 / 3.0 - 0.5), 0).rgb +
               t_Color.SampleLevel(s_Linear, uv + direction * (2.0 / 3.0 - 0.5), 0).rgb);
    const float3 rgbB =
        rgbA * 0.5 +
        0.25 * (t_Color.SampleLevel(s_Linear, uv + direction * -0.5, 0).rgb +
                t_Color.SampleLevel(s_Linear, uv + direction * 0.5, 0).rgb);
    const float lumaB = luminance(rgbB);
    return (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
}

float3 hash33(float3 value)
{
    value = frac(value * 0.8);
    value += dot(value, value.yxz + 19.19);
    return frac((value.xxy + value.yxx) * value.zyx);
}

float3 projectViewToUv(float3 position)
{
    const float4 clip = mul(u_Camera.projection, float4(position, 1.0));
    const float3 ndc = clip.xyz / clip.w;
    return float3(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

// Marches a view-space ray through the depth buffer in texture space (uv, depth). The step is
// halved after each overshoot. hitMask fades hits near the screen border, on rough surfaces and
// with distance.
bool traceSsr(float3 originView,
              float3 rayDirectionView,
              float roughness,
              out float2 hitUv,
              out float hitMask)
{
    const float3 startUv = projectViewToUv(originView);
    const float3 endUv = projectViewToUv(originView + rayDirectionView);
    float3 rayUv = endUv - startUv;
    const float maxAxis = max(abs(rayUv.x), abs(rayUv.y));
    if (maxAxis < 1e-5)
        return false;
    rayUv *= max(u_Post.stride, 0.001) / maxAxis;

    float3 current = startUv + rayUv * 2.0;
    float3 rayStep = rayUv * 2.0;
    const float3 samplesToEdge = ((sign(rayStep) * 0.5 + 0.5) - current) / rayStep;
    const float edgeSamples =
        min(samplesToEdge.x, min(samplesToEdge.y, samplesToEdge.z)) * 1.05;
    const float sampleCount = min(float(clamp(u_Post.maxSteps, 1u, 128u)), edgeSamples);
    if (sampleCount <= 0.0)
        return false;
    rayStep *= edgeSamples / sampleCount;
    const float depthError = max(u_Post.thickness, 1.3 * abs(rayStep.z));

    float index = 0.0;
    bool found = false;
    for (uint i = 0u; i < 128u; ++i)
    {
        if (index >= sampleCount)
            break;
        if (any(current.xy < 0.0) || any(current.xy > 1.0))
            return false;
        const float sampledDepth = t_Depth.SampleLevel(s_Linear, current.xy, 0).r;
        const float difference = current.z - sampledDepth;
        if (difference >= 0.0)
        {
            if (difference < depthError)
            {
                found = true;
                break;
            }
            current -= rayStep;
            rayStep *= 0.5;
        }
        current += rayStep;
        index += 1.0;
    }
    if (!found)
        return false;

    // Optional binary refinement of the hit, at most 16 steps.
    for (uint refinement = 0u; refinement < 16u; ++refinement)
    {
        if (refinement >= u_Post.binaryRefinement)
            break;
        rayStep *= 0.5;
        const float sampledDepth = t_Depth.SampleLevel(s_Linear, current.xy, 0).r;
        current += (current.z >= sampledDepth) ? -rayStep : rayStep;
    }

    hitUv = current.xy;
    const float borderDistance =
        min(1.0 - max(hitUv.x, hitUv.y), min(hitUv.x, hitUv.y));
    const float borderFade = saturate(borderDistance / 0.1);
    const float roughFade = saturate((0.9 - roughness) * 20.0);
    const float hitDepth = t_Depth.SampleLevel(s_Linear, hitUv, 0).r;
    const float3 hitView = viewPositionFromDepth(hitDepth, hitUv, u_Camera.inversedProjection);
    const float distanceFade = exp(-length(hitView - originView) * 0.02);
    hitMask = borderFade * roughFade * distanceFade;
    return hitMask > 0.0;
}

float3 screenSpaceReflection(float2 uv, float depth, float3 baseColor)
{
    if (depth >= 1.0)
        return baseColor;
    const float3 fragmentView =
        viewPositionFromDepth(depth, uv, u_Camera.inversedProjection);
    const float3 worldNormal = normalize(t_Normal.SampleLevel(s_Linear, uv, 0).xyz);
    const float3 normalView = normalize(mul((float3x3)u_Camera.view, worldNormal));
    const float3 viewDirection = normalize(-fragmentView);
    const float2 material =
        saturate(t_MetallicRoughnessAO.SampleLevel(s_Linear, uv, 0).rg);
    const float metallic = material.x;
    const float roughness = material.y;
    if (roughness > 0.9 || metallic < 0.1)
        return baseColor;

    const float nDotV = saturate(dot(normalView, viewDirection));
    float3 jitter = hash33(fragmentView) * roughness * 0.1;
    jitter.x = 0.0;
    const float3 reflected = normalize(reflect(-viewDirection, normalView));
    const float3 rayDirection = normalize(reflected + jitter);
    float2 hitUv = 0.0;
    float hitMask = 0.0;
    if (!traceSsr(fragmentView, rayDirection, roughness, hitUv, hitMask))
        return baseColor;

    const float3 reflectedColor =
        t_Color.SampleLevel(s_Linear, hitUv, roughness * 5.0).rgb;
    const float3 f0 = lerp(float3(0.04), baseColor, metallic);
    const float3 fresnel = fresnelSchlick(nDotV, f0);
    const float visibility = 1.0 - max(dot(viewDirection, reflected), 0.0);
    const float2 edgeShape =
        smoothstep(float2(0.2), float2(0.6), abs(float2(0.5) - hitUv));
    const float screenEdge = saturate(1.0 - edgeShape.x - edgeShape.y);
    const float reflectionMultiplier =
        pow(metallic, 3.0) * screenEdge * max(-reflected.z, 0.0);
    const float3 reflection =
        reflectedColor * fresnel * visibility * reflectionMultiplier *
        hitMask * max(u_Post.reflectionFactor, 0.0);
    return baseColor + reflection;
}

// Tone-map operators. toneMapOperator holds the ordinal of ToneMapOperator in
// render_settings.hpp: 0 ACES, 1 Reinhard, 2 gamma.
float3 toneMapAces(float3 color)
{
    // Fitted ACES curve: K. Narkowicz, "ACES Filmic Tone Mapping Curve", 2015.
    return saturate((color * (2.51 * color + 0.03)) /
                    (color * (2.43 * color + 0.59) + 0.14));
}

float3 toneMapReinhard(float3 color)
{
    // Reinhard et al., "Photographic Tone Reproduction for Digital Images", SIGGRAPH 2002,
    // Eq. 3, applied per channel: L_d = L / (1 + L).
    return saturate(color / (1.0 + max(color, 0.0)));
}

float3 toneMapGamma(float3 color)
{
    // Gamma compression, L_d = L^(1/2.2), clamped.
    return saturate(pow(max(color, 0.0), 1.0 / 2.2));
}

float3 toneMap(float3 color)
{
    if (u_Post.toneMapOperator == 1)
        return toneMapReinhard(color);
    if (u_Post.toneMapOperator == 2)
        return toneMapGamma(color);
    return toneMapAces(color);
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
#if ENABLE_FXAA
    float3 color = fxaa(input.uv);
#else
    float3 color = t_Color.SampleLevel(s_Linear, input.uv, 0).rgb;
#endif
#if ENABLE_SSR
    const float depth = t_Depth.SampleLevel(s_Linear, input.uv, 0).r;
    color = screenSpaceReflection(input.uv, depth, color);
#endif
#if ENABLE_TONEMAP
    color = toneMap(color);
#endif
    return float4(color, 1.0);
}
