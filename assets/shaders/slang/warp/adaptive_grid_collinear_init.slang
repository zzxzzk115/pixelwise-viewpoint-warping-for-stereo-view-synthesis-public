// Adaptive grid of the mesh warping baseline, collinearity criterion, stage 1 of 3: level 1 of
// the surface-estimation pyramid.
//
// Follows the partial cross-kernel surface reduction of Schollmeyer et al., "Efficient hybrid
// image warping for high frame-rate stereoscopic rendering", IEEE TVCG 23(4), 2017, Sec. 4.1.
// Three adjacent pixels are collinear when the change of their differences,
// |(p[i-1] - p[i]) - (p[i] - p[i+1])|, is below the tolerance. Schollmeyer et al. apply the test
// to source depth; here p is the target position of the pixel, so that the test and the
// tolerance are in target pixels, as with the depth-range criterion. For a planar surface p is
// an affine function of the pixel position under a stereo warp, and the test is exact.
//
// A one-pixel cell (four pixels) is connected to a neighboring cell if both pixel rows (or
// columns) it shares with that neighbor are collinear; a larger cell is a surface if its
// children are surfaces and connected to each other. This stage evaluates level 1 directly:
// the cell of 3 x 3 pixels with origin o is a surface if its three rows and three columns are
// collinear, and its side flags are those of its children, merged by a logical and. The
// estimation error is the largest deviation of the tests that passed, as in the paper.
import vsh;
import adaptive_grid_common;

[[vk::binding(0, 0)]] ConstantBuffer<AdaptiveGridWarpBlock> u_Warp;
[[vk::binding(0, 1)]] Texture2D<float> t_Depth;
[[vk::binding(1, 1)]] RWStructuredBuffer<uint2> s_Pyramid;
[[vk::binding(2, 1)]] RWStructuredBuffer<uint> s_Cells;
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

    // Target positions of the pixels o - 1 .. o + 3 per axis: the cell and one pixel around it.
    const int2 o = q * 2;
    float2 p[5][5];
    bool inside[5][5];
    for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 5; ++i)
        {
            const int2 pixel = o + int2(i - 1, j - 1);
            inside[j][i] = all(pixel >= 0) && all(pixel < pc.sourceSize);
            p[j][i] = inside[j][i] ?
                          targetPosition(u_Warp.forward, pc.sourceSize, pc.targetSize, pixel,
                                         t_Depth.Load(int3(pixel, 0))) :
                          float2(0.0, 0.0);
        }

    // Tests centered on the pixels of the cell (indices 1..3), along rows (h) and columns (v).
    // h[j][i]: the pixels (i - 1, i, i + 1) of row j are collinear.
    bool h[3][3], v[3][3];
    float error = 0.0;
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
        {
            const int r = j + 1, c = i + 1;
            const float fh = length((p[r][c - 1] - p[r][c]) - (p[r][c] - p[r][c + 1]));
            h[j][i] = inside[r][c - 1] && inside[r][c + 1] && fh < pc.tolerance;
            const float fv = length((p[r - 1][c] - p[r][c]) - (p[r][c] - p[r + 1][c]));
            v[j][i] = inside[r - 1][c] && inside[r + 1][c] && fv < pc.tolerance;
            if (h[j][i]) error = max(error, fh);
            if (v[j][i]) error = max(error, fv);
        }

    // Rows: tests at column 0 join the cell to its left neighbor, at column 2 to its right one,
    // at column 1 the two halves of the cell; columns likewise.
    bool left = true, right = true, top = true, bottom = true, surface = true;
    for (int k = 0; k < 3; ++k)
    {
        left    = left && h[k][0] && h[k][1];
        right   = right && h[k][1] && h[k][2];
        top     = top && v[0][k] && v[1][k];
        bottom  = bottom && v[1][k] && v[2][k];
        surface = surface && h[k][1] && v[1][k];
    }
    const uint flags = (left ? kNodeLeft : 0u) | (right ? kNodeRight : 0u) | (top ? kNodeTop : 0u) |
                       (bottom ? kNodeBottom : 0u) | (surface ? kNodeSurface : 0u);
    s_Pyramid[pc.outputOffset + q.y * pc.outputSize.x + q.x] = uint2(flags, asuint(error));
}
