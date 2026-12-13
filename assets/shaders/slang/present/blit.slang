// Fullscreen copy of a window of the source image. GAMMA_CORRECTION encodes linear color with
// gamma 2.2 for a UNORM target.
import vsh;

[VshKeyword("GAMMA_CORRECTION", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef GAMMA_CORRECTION
#define GAMMA_CORRECTION 0
#endif

[[vk::binding(0, 0)]] Texture2D t_Source;
[[vk::binding(1, 0)]] SamplerState s_Linear;

// Source window: offset + uv * scale. (0, 0, 1, 1) is the whole image. Lateral warping uses the
// window to crop the original field of view out of the widened source view (Sec. V-A).
struct BlitPush
{
    float2 uvOffset;
    float2 uvScale;
};
[[vk::push_constant]] BlitPush pc;

struct VSOutput
{
    float4 clipPos : SV_Position;
    float2 uv : TEXCOORD0;
};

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
float4 fragmentMain(VSOutput input) : SV_Target
{
    float3 color = t_Source.Sample(s_Linear, pc.uvOffset + input.uv * pc.uvScale).rgb;
#if GAMMA_CORRECTION
    color = pow(color, 1.0 / 2.2);
#endif
    return float4(color, 1.0);
}
