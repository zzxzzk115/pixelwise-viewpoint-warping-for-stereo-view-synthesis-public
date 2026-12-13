// Draws the rectangular area lights as emissive quads into the G-buffer, so that the emitters
// are visible in the reference image. Six vertices per light, generated from SV_VertexID.
// The zero normal marks the surface as emissive-only for the deferred lighting pass.
import vsh;
import camera;
import lights;

[[vk::binding(0, 0)]] ConstantBuffer<Camera> u_Camera;
[[vk::binding(1, 0)]] ConstantBuffer<LightBlock> u_LightBlock;

struct VSOutput
{
    float4 clipPos : SV_Position;
    float3 emissive : COLOR0;
};

[shader("vertex")]
VSOutput vertexMain(uint vertexId : SV_VertexID)
{
    VSOutput o;
    const uint lightIndex = vertexId / 6u;
    if (lightIndex >= uint(max(u_LightBlock.areaLightCount, 0)))
    {
        o.clipPos = float4(2.0, 2.0, 0.0, 1.0);
        o.emissive = 0.0;
        return o;
    }

    const uint triangleVertex = vertexId % 6u;
    const AreaLight light = u_LightBlock.areaLights[lightIndex];
    if (light.vPadding.w > 0.5)
    {
        o.clipPos = float4(2.0, 2.0, 0.0, 1.0);
        o.emissive = 0.0;
        return o;
    }
    float3 corners[4];
    areaLightCorners(light, corners);
    const uint indices[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    o.clipPos = mul(u_Camera.viewProjection, float4(corners[indices[triangleVertex]], 1.0));
    o.emissive = areaLightEmissive(light.color.rgb, light.posIntensity.w, u_LightBlock.emitterRadianceScale);
    return o;
}

struct GBufferOut
{
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
    float4 emissive : SV_Target2;
    float4 metallicRoughnessAO : SV_Target3;
    float4 coatSpec : SV_Target4;
    uint visibility : SV_Target5;
};

[shader("fragment")]
GBufferOut fragmentMain(VSOutput input)
{
    GBufferOut o;
    o.albedo = float4(0.0, 0.0, 0.0, 1.0);
    o.normal = float4(0.0);
    o.emissive = float4(input.emissive, 1.0);
    o.metallicRoughnessAO = float4(0.0, 1.0, 0.0, 0.25);
    o.coatSpec = float4(1.0, 0.0, 0.0, 0.25);
    o.visibility = kAreaLightGeometryId;
    return o;
}

