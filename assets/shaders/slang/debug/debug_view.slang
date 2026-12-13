// Debug view of an intermediate image: clamps linear color to [0, 1] and applies the sRGB
// transfer function. Alpha is replaced by 1.
import vsh;

[[vk::binding(0, 0)]] Texture2D<float4> t_Source;
[[vk::binding(1, 0)]] SamplerState s_Source;

struct VSOutput
{
    float4 clipPos : SV_Position;
    float2 uv : TEXCOORD0;
};

float3 linearToSrgb(float3 value)
{
    value = max(value, 0.0);
    const float3 low = value * 12.92;
    const float3 high = 1.055 * pow(value, 1.0 / 2.4) - 0.055;
    return float3(value.r <= 0.0031308 ? low.r : high.r,
                  value.g <= 0.0031308 ? low.g : high.g,
                  value.b <= 0.0031308 ? low.b : high.b);
}

[shader("vertex")]
VSOutput vertexMain(uint vertexId : SV_VertexID)
{
    VSOutput o;
    const float2 corner = float2((vertexId << 1) & 2, vertexId & 2);
    o.clipPos = float4(corner * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(corner.x, 1.0 - corner.y); // clip space is Y-up, texture v grows downward
    return o;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    const float4 sampleValue = t_Source.SampleLevel(s_Source, input.uv, 0);
    return float4(linearToSrgb(saturate(sampleValue.rgb)), 1.0);
}
