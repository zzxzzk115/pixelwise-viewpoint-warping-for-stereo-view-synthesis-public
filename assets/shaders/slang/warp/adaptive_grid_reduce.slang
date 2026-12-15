// Adaptive grid of the mesh warping baseline, depth-range criterion, stage 2 of 3: one level of
// the depth-range pyramid.
//
// Each output entry is the union of the ranges of its four child cells. All levels live in one
// buffer; inputOffset and outputOffset address the two levels of this step.
import vsh;
import adaptive_grid_common;

[[vk::binding(0, 0)]] RWStructuredBuffer<float2> s_Pyramid;
[[vk::push_constant]] AdaptiveGridConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    const int2 q = int2(tid.xy);
    if (any(q >= pc.outputSize)) return;
    float2 range = float2(1.0, 0.0);
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x)
        {
            // A cell inside the image has its four children inside it.
            const int2 c = q * 2 + int2(x, y);
            const float2 child = s_Pyramid[pc.inputOffset + c.y * pc.inputSize.x + c.x];
            range = float2(min(range.x, child.x), max(range.y, child.y));
        }
    s_Pyramid[pc.outputOffset + q.y * pc.outputSize.x + q.x] = range;
}
