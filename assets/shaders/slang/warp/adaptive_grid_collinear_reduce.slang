// Adaptive grid of the mesh warping baseline, collinearity criterion, stage 2 of 3: one level of
// the surface-estimation pyramid (Schollmeyer et al. 2017, Sec. 4.1.2; see
// adaptive_grid_collinear_init).
//
// A cell is a surface if its four children are surfaces and connected to each other across the
// sides they share. Its side flags are those of the children merged by a logical and, and its
// estimation error is the largest of theirs.
import vsh;
import adaptive_grid_common;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint2> s_Pyramid;
[[vk::push_constant]] AdaptiveGridConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    const int2 q = int2(tid.xy);
    if (any(q >= pc.outputSize)) return;
    // Children: 0 top left, 1 top right, 2 bottom left, 3 bottom right. A cell inside the image
    // has its four children inside it.
    uint2 n[4];
    for (int k = 0; k < 4; ++k)
    {
        const int2 c = q * 2 + int2(k & 1, k >> 1);
        n[k] = s_Pyramid[pc.inputOffset + c.y * pc.inputSize.x + c.x];
    }
    const uint all4 = n[0].x & n[1].x & n[2].x & n[3].x;
    const bool joined = (n[0].x & kNodeRight) != 0 && (n[1].x & kNodeLeft) != 0 &&
                        (n[2].x & kNodeRight) != 0 && (n[3].x & kNodeLeft) != 0 &&
                        (n[0].x & kNodeBottom) != 0 && (n[2].x & kNodeTop) != 0 &&
                        (n[1].x & kNodeBottom) != 0 && (n[3].x & kNodeTop) != 0;
    const bool surface = (all4 & kNodeSurface) != 0 && joined;
    const uint flags = (all4 & (kNodeLeft | kNodeRight | kNodeTop | kNodeBottom)) | (surface ? kNodeSurface : 0u);
    const float error = max(max(asfloat(n[0].y), asfloat(n[1].y)), max(asfloat(n[2].y), asfloat(n[3].y)));
    s_Pyramid[pc.outputOffset + q.y * pc.outputSize.x + q.x] = uint2(flags, asuint(error));
}
