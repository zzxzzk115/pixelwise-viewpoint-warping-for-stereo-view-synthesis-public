// Adaptive grid of the mesh warping baseline, stage 3 of 3: the cells that are drawn.
//
// One thread per one-pixel cell finds the cell of the quadtree that contains it: the largest
// enclosing cell whose depth range moves its content by at most pc.tolerance target pixels
// relative to each other, or the one-pixel cell itself. The range of a cell contains those of
// its children, so the first such cell from the top is the one. Its level is stored for the
// vertex stage, and the thread at the cell's origin appends the cell to the draw list.
import vsh;
import adaptive_grid_common;

[[vk::binding(0, 0)]] ConstantBuffer<AdaptiveGridWarpBlock> u_Warp;
[[vk::binding(0, 1)]] StructuredBuffer<float2> s_Range;
[[vk::binding(1, 1)]] RWStructuredBuffer<uint> s_Level;
[[vk::binding(2, 1)]] RWStructuredBuffer<uint> s_Cells;
[[vk::push_constant]] AdaptiveGridConstants pc;

// Target position, in pixels, of the source pixel center `pixel` at normalized depth `depth`.
float2 targetPosition(int2 pixel, float depth)
{
    const float2 uv = (float2(pixel) + 0.5) / float2(pc.sourceSize);
    const float4 p = mul(u_Warp.forward, float4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, depth, 1.0));
    return (p.xy / p.w) * float2(0.5, -0.5) * float2(pc.targetSize);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    const int2 q = int2(tid.xy);
    const int2 cells = pc.sourceSize - 1;
    if (any(q >= cells)) return;

    uint level = 0;
    for (uint l = pc.levels; l >= 1; --l)
    {
        const int2 c = q >> l;
        const int2 size = levelSize(pc.sourceSize, l);
        if (any(c >= size)) continue; // the cell of this level reaches outside the image
        const float2 range = s_Range[pc.levelOffset[l - 1] + c.y * size.x + c.x];
        const int2 origin = c << l;
        if (distance(targetPosition(origin, range.x), targetPosition(origin, range.y)) <= pc.tolerance)
        {
            level = l;
            break;
        }
    }
    s_Level[q.y * cells.x + q.x] = level;

    const int2 origin = (q >> level) << level;
    if (all(q == origin))
    {
        uint slot;
        InterlockedAdd(s_Cells[1], 1u, slot);
        s_Cells[kCellListStart + slot] = packCell(origin, level);
    }
}
