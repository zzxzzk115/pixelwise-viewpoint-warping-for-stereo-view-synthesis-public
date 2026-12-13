// Iterative depth warping baseline, stage 2 of 3: one level of the min-max motion pyramid.
//
// Each output entry is the union of the 2x2 bounding boxes of the level below. All levels live
// in one buffer; inputOffset and outputOffset address the two levels of this step.
import vsh;
import iterative_depth_common;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> s_Bounds;
[[vk::push_constant]] IterativeConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    const int2 q = int2(tid.xy);
    if (any(q >= pc.outputSize)) return;
    float4 b = emptyBounds();
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x)
        {
            const int2 c = q * 2 + int2(x, y);
            if (all(c < pc.inputSize))
                b = unionBounds(b, s_Bounds[pc.inputOffset + c.y * pc.inputSize.x + c.x]);
        }
    s_Bounds[pc.outputOffset + q.y * pc.outputSize.x + q.x] = b;
}
