// Depth visualization for figures. Normalized depth is converted to view depth and mapped
// logarithmically between the near plane (white) and the far plane (black). With markHoles the
// holes are drawn in magenta; without it they show the depth stored for them, which after depth
// filling is their guide.
//
// With alphaDepth the depth is decoded from the alpha channel the compute warp writes with
// depth filling (warp_backward.slang): d / 2 for a reconstructed pixel, d for a hole with a depth
// guide, 1 or -1 for a hole without one. This is the depth each pixel was reconstructed with,
// after the outlier correction, which the payload buffer does not show.
import vsh;

[[vk::binding(0, 0)]] Texture2D t_Depth;
[[vk::binding(1, 0)]] Texture2D<float> t_HoleMask;

struct FigureDepthPush
{
    uint  width;
    uint  height;
    float zNear;
    float zFar;
    uint  markHoles;
    uint  alphaDepth;
};
[[vk::push_constant]] FigureDepthPush pc;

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
    const int2 pixel = int2(min(uint2(input.clipPos.xy), uint2(pc.width - 1, pc.height - 1)));

    const float4 texel = t_Depth.Load(int3(pixel, 0));
    float        ndc   = texel.r;
    if (pc.alphaDepth != 0u)
    {
        const float a    = texel.a;
        const bool  hole = a > 0.5 || a < 0.0 || t_HoleMask.Load(int3(pixel, 0)) > 0.5;
        ndc              = hole ? ((a < 0.0 || a >= 0.999) ? 1.0 : a) : a * 2.0;
    }
    const float linearDepth = pc.zNear * pc.zFar / max(pc.zFar + ndc * (pc.zNear - pc.zFar), 1e-6);
    const float t           = saturate(log2(max(linearDepth / pc.zNear, 1.0)) / max(log2(pc.zFar / pc.zNear), 1e-6));
    const float v           = 1.0 - t;

    if (pc.markHoles != 0u && t_HoleMask.Load(int3(pixel, 0)) > 0.5)
        return float4(kHoleColor, 1.0);
    return float4(v, v, v, 1.0);
}
