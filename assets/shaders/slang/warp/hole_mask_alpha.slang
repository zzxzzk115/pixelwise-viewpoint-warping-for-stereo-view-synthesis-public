// Hole mask of the graphics-based warp (1 = hole), derived from the alpha channel of the warped
// image. The mesh warp has no payload buffer; its holes are the pixels not covered by a valid
// triangle, which alpha encodes.
//
// The threshold 0.5 separates both encodings. Depth-aware: valid [0, 0.5], invalid (0.5, 1],
// sky-guided hole -1. Non-depth-aware: valid 0, hole 1.

import vsh;

static const int kWorkGroupSizeX = 16;
static const int kWorkGroupSizeY = 16;

[[vk::binding(0, 0)]] Texture2D t_Warped;
[[vk::binding(1, 0)]] [format("r8")] RWTexture2D<float> t_Mask;

struct PushConstants
{
    int2 texSize;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(kWorkGroupSizeX, kWorkGroupSizeY, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    const int2 coord = int2(tid.xy);
    if (coord.x >= pc.texSize.x || coord.y >= pc.texSize.y)
        return;

    const float alpha = t_Warped.Load(int3(coord, 0)).a;
    t_Mask[coord] = alpha > 0.5 || alpha < 0.0 ? 1.0 : 0.0;
}
