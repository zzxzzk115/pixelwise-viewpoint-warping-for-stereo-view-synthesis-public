// Adaptive grid of the mesh warping baseline, stage 3 of 3: the cells that are drawn.
//
// One thread per one-pixel cell finds the cell of the quadtree that contains it: the largest
// enclosing cell that is kept whole, or the one-pixel cell itself. Its level is stored for the
// vertex stage, and the thread at the cell's origin appends the cell to the draw list. Cells
// are tested from the top, so all one-pixel cells of a kept cell find the same cell.
//
// A cell is kept whole
//   - depth-range criterion (Didyk et al. 2010): if its depth range moves its content by at most
//     pc.tolerance target pixels relative to each other;
//   - collinearity criterion (Schollmeyer et al. 2017; COLLINEAR_GRID): if it is a surface and
//     its estimation error stays within the tolerance. Schollmeyer et al. split a connected cell
//     whose accumulated error exceeds a threshold without stating the bound; here the error e
//     is the largest change of differences between adjacent pixels, which bounds the deviation of
//     the interpolation across a cell of n pixels by e n^2 / 8 per axis, so a cell is kept if
//     e n^2 / 4 <= pc.tolerance.
import vsh;
import adaptive_grid_common;

[VshKeyword("COLLINEAR_GRID", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef COLLINEAR_GRID
#define COLLINEAR_GRID 0
#endif

// The collinearity criterion needs no warp matrices; its variant has a single descriptor set.
#if COLLINEAR_GRID
[[vk::binding(0, 0)]] StructuredBuffer<uint2> s_Pyramid;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> s_Level;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> s_Cells;
#else
[[vk::binding(0, 0)]] ConstantBuffer<AdaptiveGridWarpBlock> u_Warp;
[[vk::binding(0, 1)]] StructuredBuffer<float2> s_Pyramid;
[[vk::binding(1, 1)]] RWStructuredBuffer<uint> s_Level;
[[vk::binding(2, 1)]] RWStructuredBuffer<uint> s_Cells;
#endif
[[vk::push_constant]] AdaptiveGridConstants pc;

bool keepWhole(uint level, uint index, int2 origin)
{
#if COLLINEAR_GRID
    const uint2 node = s_Pyramid[index];
    const float n = float(1u << level);
    return (node.x & kNodeSurface) != 0 && asfloat(node.y) * n * n * 0.25 <= pc.tolerance;
#else
    const float2 range = s_Pyramid[index];
    return distance(targetPosition(u_Warp.forward, pc.sourceSize, pc.targetSize, origin, range.x),
                    targetPosition(u_Warp.forward, pc.sourceSize, pc.targetSize, origin, range.y)) <= pc.tolerance;
#endif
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
        if (keepWhole(l, pc.levelOffset[l - 1] + c.y * size.x + c.x, c << l))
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
