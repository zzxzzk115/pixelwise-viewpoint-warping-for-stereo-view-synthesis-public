// Adaptive grid of the mesh warping baseline, depth-range criterion, stage 1 of 3: level 1 of
// the depth-range pyramid.
//
// The grid is divided where the source depth varies, after the adaptive subdivision of Didyk et
// al., "Adaptive image-space stereo view synthesis", Vision, Modeling, and Visualization, 2010.
// Each entry holds the minimum and the maximum source depth over the 3x3 vertices of a 2x2-pixel
// cell. The first thread also resets the draw arguments at the head of the cell buffer.
import vsh;
import adaptive_grid_common;

[[vk::binding(0, 0)]] Texture2D<float> t_Depth;
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> s_Pyramid;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> s_Cells;
[[vk::push_constant]] AdaptiveGridConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    if (all(tid.xy == uint2(0, 0)))
    {
        s_Cells[0] = 6; // two triangles per cell
        s_Cells[1] = 0; // cells, counted by the select stage
        s_Cells[2] = 0;
        s_Cells[3] = 0;
    }
    const int2 q = int2(tid.xy);
    if (any(q >= pc.outputSize)) return;
    float2 range = float2(1.0, 0.0);
    for (int y = 0; y <= 2; ++y)
        for (int x = 0; x <= 2; ++x)
        {
            const float d = t_Depth.Load(int3(q * 2 + int2(x, y), 0));
            range = float2(min(range.x, d), max(range.y, d));
        }
    s_Pyramid[pc.outputOffset + q.y * pc.outputSize.x + q.x] = range;
}
