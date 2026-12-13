// Iterative depth warping baseline, stage 1 of 3: level 0 of the motion-bounds pyramid.
//
// Each source pixel stores the motion to its target position as a degenerate bounding box
// (min.xy, max.xy) in source-pixel units. Sky and pixels that do not project to a depth in
// [0, 1) store an empty box.
import vsh;
import iterative_depth_common;

[[vk::binding(0, 0)]] ConstantBuffer<IterativeWarpBlock> u_Warp;
[[vk::binding(0, 1)]] Texture2D<float> t_Depth;
[[vk::binding(1, 1)]] RWStructuredBuffer<float4> s_Bounds;
[[vk::push_constant]] IterativeConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    const int2 q = int2(tid.xy);
    if (any(q >= pc.sourceSize)) return;
    const float3 s = projectedMotion(u_Warp.forward, q, t_Depth.Load(int3(q, 0)), pc.sourceSize);
    s_Bounds[q.y * pc.sourceSize.x + q.x] =
        (s.z >= 0.0 && s.z < 1.0 && all(isfinite(s))) ? float4(s.xy, s.xy) : emptyBounds();
}
