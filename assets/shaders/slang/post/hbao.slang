// Screen-space ambient occlusion for the reference renderer, after Bavoil, Sainz, Dimitrov,
// "Image-space horizon-based ambient occlusion", SIGGRAPH 2008 Talks. For each of several
// jittered screen directions the depth buffer is marched and the occlusion of each sample that
// rises above the current horizon is accumulated with a distance falloff.
import vsh;
import camera;

[[vk::binding(0, 0)]] ConstantBuffer<Camera> u_Camera;
[[vk::binding(0, 1)]] Texture2D t_Depth;
[[vk::binding(1, 1)]] Texture2D t_Normal;
[[vk::binding(2, 1)]] SamplerState s_Linear;

struct HbaoSettings
{
    float radius;
    float bias;
    float intensity;
    float negInvRadius2;
    int maxRadiusPixels;
    int stepCount;
    int directionCount;
    int padding0;
};
[[vk::push_constant]] HbaoSettings u_Hbao;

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

float hash12(float2 p)
{
    const float3 p3 = frac(float3(p.xyx) * 0.1031);
    const float3 q = p3 + dot(p3, p3.yzx + 33.33);
    return frac((q.x + q.y) * q.z);
}

float falloff(float distanceSquare)
{
    return distanceSquare * u_Hbao.negInvRadius2 + 1.0;
}

float computeAO(float3 center, float3 normal, float3 samplePosition, inout float top)
{
    const float3 horizonVector = samplePosition - center;
    const float distanceToSample = length(horizonVector);
    if (distanceToSample <= 1e-5)
        return 0.0;
    const float sinBlock = dot(normal, horizonVector) / distanceToSample;
    const float difference = max(sinBlock - top - u_Hbao.bias, 0.0);
    top = max(sinBlock, top);
    const float attenuation = 1.0 / (1.0 + distanceToSample * distanceToSample);
    return saturate(difference) * saturate(falloff(distanceToSample * distanceToSample)) * attenuation;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    const float depth = t_Depth.SampleLevel(s_Linear, input.uv, 0).r;
    if (depth >= 1.0)
        return 1.0;

    uint width = 0, height = 0;
    t_Depth.GetDimensions(width, height);
    const float2 texel = 1.0 / float2(width, height);
    const float3 center = viewPositionFromDepth(depth, input.uv, u_Camera.inversedProjection);
    const float3 worldNormal = t_Normal.SampleLevel(s_Linear, input.uv, 0).xyz;
    const float3 normal = normalize(mul((float3x3)u_Camera.view, worldNormal));
    const int directions = clamp(u_Hbao.directionCount, 1, 16);
    const int steps = clamp(u_Hbao.stepCount, 1, 16);
    const float radiusPixels =
        min(abs(u_Hbao.radius / max(abs(center.z), 1e-4)), float(u_Hbao.maxRadiusPixels));
    const float stepSize = radiusPixels / float(steps + 1);
    const float randomAngle = hash12(input.uv * float2(width, height));
    const float randomOffset = hash12(input.uv.yx * float2(height, width) + 19.19);

    float occlusion = 0.0;
    for (int d = 0; d < 16; ++d)
    {
        if (d >= directions)
            break;
        const float angle = (6.28318530718 * (float(d) + randomAngle)) / float(directions);
        const float2 direction = float2(cos(angle), sin(angle));
        float rayPixels = frac(randomOffset) * stepSize;
        float top = 0.0;
        for (int s = 0; s < 16; ++s)
        {
            if (s >= steps)
                break;
            const float2 sampleUv = input.uv + direction * rayPixels * texel;
            const float sampleDepth = t_Depth.SampleLevel(s_Linear, sampleUv, 0).r;
            const float3 samplePosition =
                viewPositionFromDepth(sampleDepth, sampleUv, u_Camera.inversedProjection);
            rayPixels += stepSize;
            occlusion += computeAO(center, normal, samplePosition, top);
        }
    }

    const float ao =
        saturate(1.0 - occlusion * u_Hbao.intensity / float(directions * steps));
    return float4(ao, ao, ao, 1.0);
}
