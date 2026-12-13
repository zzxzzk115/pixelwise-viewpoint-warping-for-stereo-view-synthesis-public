// Draws the hole mask in magenta over an image, as in the paper's figures of warped results
// before inpainting. Alpha is passed through.
import vsh;

[[vk::binding(0, 0)]] Texture2D t_Color;
[[vk::binding(1, 0)]] Texture2D<float> t_HoleMask;

struct OverlayPush
{
    uint  width;
    uint  height;
};
[[vk::push_constant]] OverlayPush pc;

static const float3 kHoleColor = float3(1.0, 0.0, 1.0);

struct VSOutput
{
    float4 clipPos : SV_Position;
};

[shader("vertex")]
VSOutput vertexMain(uint vertexId: SV_VertexID)
{
    VSOutput o;
    const float2 corner = float2((vertexId << 1) & 2, vertexId & 2);
    o.clipPos           = float4(corner * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    const int2   pixel = int2(min(uint2(input.clipPos.xy), uint2(pc.width - 1, pc.height - 1)));
    const float4 color = t_Color.Load(int3(pixel, 0));
    if (t_HoleMask.Load(int3(pixel, 0)) > 0.5)
        return float4(kHoleColor, color.a);
    return color;
}
