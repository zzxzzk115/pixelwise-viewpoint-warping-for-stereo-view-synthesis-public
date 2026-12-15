// Graphics-based (mesh) warping, the rasterization baseline of the paper (supplementary Sec. 4),
// after Mark, McMillan, Bishop, "Post-rendering 3D warping", Symposium on Interactive 3D
// Graphics, 1997. The grid is regular, or with ADAPTIVE_GRID divided where the source depth
// varies, by the depth-range criterion of Didyk et al., "Adaptive image-space stereo view
// synthesis", 2010, or the collinearity criterion of Schollmeyer et al., "Efficient hybrid image
// warping for high frame-rate stereoscopic rendering", 2017 (see adaptive_grid_select).
//
// A triangular grid over the source image, one vertex every gridSize source pixels, is drawn
// with its vertices displaced by the forward projection F. The geometry stage measures the
// longest projected edge of each triangle. A triangle longer than sideLenThreshold spans a
// disocclusion: it is marked invalid and moved behind the valid geometry, where it supplies a
// depth guide for the inpainting instead of color. The fragment stage samples the source color
// per pixel and writes the same alpha encoding as the compute warp, so both share the
// pull-push inpainting.
//
// Output alpha with USE_DEPTH_AWARE, d being the normalized target depth:
//   d / 2        valid fragment, in [0, 0.5]
//   d / 2 + 0.5  fragment of a stretched triangle, d its depth guide, in (0.5, 1)
//   0.5          sky reconstructed inside a stretched triangle
//   -1           sky-guided hole
// Pixels not covered by any triangle keep the clear value of the target. Without
// USE_DEPTH_AWARE valid fragments store 0 and stretched ones 1.
//
// With ADAPTIVE_GRID the regular grid is replaced by the quadtree cells that the adaptive_grid
// stages select: larger cells where the source depth is nearly constant, one-pixel cells
// elsewhere. Each cell is one instance of two triangles.
import vsh;
import adaptive_grid_common;

[VshKeyword("USE_DEPTH_AWARE", "bool", "permute", "global")]
[VshKeyword("ADAPTIVE_GRID", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef USE_DEPTH_AWARE
#define USE_DEPTH_AWARE 0
#endif
#ifndef ADAPTIVE_GRID
#define ADAPTIVE_GRID 0
#endif

struct WarpBlock
{
    float4x4 forward;
    float4x4 backward;
};
[[vk::binding(0, 0)]] ConstantBuffer<WarpBlock> u_Warp;

[[vk::binding(0, 1)]] Texture2D t_Color;
[[vk::binding(1, 1)]] Texture2D t_Depth;
[[vk::binding(2, 1)]] SamplerState s_Linear;
#if ADAPTIVE_GRID
[[vk::binding(3, 1)]] StructuredBuffer<uint> s_Cells; // draw arguments, then the cells
[[vk::binding(4, 1)]] StructuredBuffer<uint> s_Level; // quadtree level of each one-pixel cell
#endif

struct PushConstants
{
    int   gridSize;         // source pixels per grid cell (>= 1)
    float sideLenThreshold; // longest projected edge, in NDC units, of a valid triangle
    int2  targetSize;
    uint  skyAware; // non-zero: reconstruct sky-guided fragments from source sky
};
[[vk::push_constant]] PushConstants pc;

// Margin that keeps encoded alpha away from the class boundary 0.5.
static const float kAlphaClassEps = 1.0 / 255.0;

struct VSOutput
{
    float4 clipPos : SV_Position;
    // Source texture coordinate of the vertex. It is interpolated so that the fragment stage
    // samples color per pixel, independent of the grid resolution.
    float2 srcUv : TEXCOORD0;
    // Normalized depth in the source view.
    float refDepth : TEXCOORD1;
    // Edge length of the grid cell in units of the regular grid's cell.
    float cellSize : TEXCOORD2;
};

struct GSOutput
{
    float4              clipPos : SV_Position;
    float2              srcUv : TEXCOORD0;
    nointerpolation int valid : TEXCOORD1;         // 0 for a stretched triangle
    nointerpolation int skyGuide : TEXCOORD2;      // stretched triangle with a sky vertex
    nointerpolation float backgroundU : TEXCOORD5; // source u of the farthest vertex
};

// Cells per axis: ceil((extent - 1) / gridSize), so that the last vertex lies on the last
// source pixel. The index buffer built by GraphicsWarpPass uses the same count.
int2 gridCells()
{
    uint width = 0, height = 0;
    t_Color.GetDimensions(width, height);
    const int gridSize = max(pc.gridSize, 1);
    return int2(max((int(width) + gridSize - 2) / gridSize, 1), max((int(height) + gridSize - 2) / gridSize, 1));
}

int2 gridExtent() { return gridCells() + int2(1, 1); }

// Projects a grid vertex into the target view, with the source depth at the vertex or, where
// the vertex lies on the edge of a larger cell, the depth given in `edgeDepth` (negative: none).
VSOutput warpGridPoint(float2 gridCoord, int2 cells, float edgeDepth = -1.0, float cellSize = 1.0)
{
    uint width = 0, height = 0;
    t_Color.GetDimensions(width, height);

    // Grid coordinate to source pixel. The vertex spacing is (extent - 1) / cells, which covers
    // the image exactly and equals one pixel at gridSize 1.
    const float2 srcPos = gridCoord * float2(float(width) - 1.0, float(height) - 1.0) /
                          float2(float(max(cells.x, 1)), float(max(cells.y, 1)));

    const int2 srcPixel = clamp(int2(round(srcPos)), int2(0, 0), int2(int(width) - 1, int(height) - 1));

    const float depth = edgeDepth >= 0.0 ? edgeDepth : t_Depth.Load(int3(srcPixel, 0)).r;

    VSOutput o;
    o.refDepth = depth;
    o.cellSize = cellSize;
    // The NDC position below is derived from this texture coordinate, so the projected vertex
    // and the color sampled at it refer to the same source position.
    o.srcUv = (srcPos + 0.5) / float2(float(width), float(height));
    if (depth >= 1.0)
    {
        // A sky vertex on the source border is moved from the pixel center to the image edge,
        // so that sky covers the whole border pixel after rasterization.
        if (gridCoord.x <= 0.0) o.srcUv.x = 0.0;
        if (gridCoord.y <= 0.0) o.srcUv.y = 0.0;
        if (gridCoord.x >= float(cells.x)) o.srcUv.x = 1.0;
        if (gridCoord.y >= float(cells.y)) o.srcUv.y = 1.0;
    }

    // NDC is Y-up: source row 0 maps to y = +1.
    const float ndcX = 2.0 * o.srcUv.x - 1.0;
    const float ndcY = 1.0 - 2.0 * o.srcUv.y;

    // The position is output after the homogeneous division, with w = 1. Sky keeps depth 1.
    float4 ndcWarped = mul(u_Warp.forward, float4(ndcX, ndcY, depth, 1.0));
    ndcWarped /= ndcWarped.w;
    if (depth >= 1.0)
        ndcWarped.z = 1.0;

    o.clipPos = ndcWarped;
    return o;
}

#if ADAPTIVE_GRID
// Depth of the grid vertex v where it lies inside an edge of a larger cell, negative otherwise.
// Such a vertex takes the depth interpolated between the two ends of that edge, so that it stays
// on the edge after warping and the smaller cells on its other side leave no gap. Of several
// larger cells the largest decides: the ends of the edges of the others lie on its edge too.
float edgeDepthAt(int2 v, int2 cells)
{
    float depth = -1.0;
    uint  best = 0;
    for (int i = 0; i < 4; ++i)
    {
        const int2 n = v - int2(i & 1, i >> 1); // the four one-pixel cells around v
        if (any(n < 0) || any(n >= cells)) continue;
        const uint level = s_Level[n.y * cells.x + n.x];
        if (level <= best) continue;
        const int  size = 1 << level;
        const int2 origin = (n >> level) << level;
        const int2 rel = v - origin;
        const bool2 onLine = (rel == int2(0, 0)) || (rel == int2(size, size));
        if (onLine.x == onLine.y) continue; // a corner of that cell
        const int2 a = onLine.x ? int2(v.x, origin.y) : int2(origin.x, v.y);
        const int2 b = onLine.x ? int2(v.x, origin.y + size) : int2(origin.x + size, v.y);
        const float t = float(onLine.x ? rel.y : rel.x) / float(size);
        depth = lerp(t_Depth.Load(int3(a, 0)).r, t_Depth.Load(int3(b, 0)).r, t);
        best = level;
    }
    return depth;
}

// One instance per cell, six vertices in the winding of the regular grid's strips.
[shader("vertex")]
VSOutput vertexMain(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID)
{
    static const int2 kCorners[6] = {int2(0, 0), int2(0, 1), int2(1, 0), int2(1, 0), int2(0, 1), int2(1, 1)};
    uint width = 0, height = 0;
    t_Color.GetDimensions(width, height);
    const int2 cells = int2(int(width) - 1, int(height) - 1);
    const uint cell = s_Cells[kCellListStart + instanceId];
    const int  size = 1 << cellLevel(cell);
    const int2 v = cellOrigin(cell) + kCorners[vertexId % 6] * size;
    return warpGridPoint(float2(v), cells, edgeDepthAt(v, cells), float(size));
}
#else
// The grid has no vertex buffer; the grid coordinate is derived from SV_VertexID.
[shader("vertex")]
VSOutput vertexMain(uint vertexId: SV_VertexID)
{
    const int2 verts = gridExtent();
    const int2 pixelCoords = int2(int(vertexId) % verts.x, int(vertexId) / verts.x);
    return warpGridPoint(float2(pixelCoords), verts - int2(1, 1));
}
#endif


// Classifies each triangle as valid or stretched and remaps its depth accordingly.
[shader("geometry")]
[maxvertexcount(3)]
void geometryMain(triangle VSOutput input[3], inout TriangleStream<GSOutput> output)
{
    const float maxSideLen = max(length(input[0].clipPos.xy - input[1].clipPos.xy),
                                 max(length(input[0].clipPos.xy - input[2].clipPos.xy),
                                     length(input[1].clipPos.xy - input[2].clipPos.xy)));

    // The threshold is that of the regular grid's cell; a larger cell is longer at rest.
    const bool valid = maxSideLen <= pc.sideLenThreshold * input[0].cellSize;

    // A stretched triangle takes the depth of its farthest vertex as the guide.
    const float maxDepth = max(input[0].clipPos.z, max(input[1].clipPos.z, input[2].clipPos.z));
    int backgroundVertex = input[1].refDepth > input[0].refDepth ? 1 : 0;
    if (input[2].refDepth > input[backgroundVertex].refDepth) backgroundVertex = 2;

    for (int i = 0; i < 3; ++i)
    {
        GSOutput o;
        o.srcUv   = input[i].srcUv;
        o.valid   = valid ? 1 : 0;
        o.skyGuide = !valid && maxDepth >= 1.0 ? 1 : 0;
        o.backgroundU = input[backgroundVertex].srcUv.x;
        o.clipPos = input[i].clipPos;

#if USE_DEPTH_AWARE
        // The depth range is split: valid triangles use [0, 0.5], stretched ones [0.5, 1). The
        // depth test then always prefers valid geometry, and the fragment stage reads the
        // class and the depth back from SV_Position.z.
        if (valid)
        {
            o.clipPos.z = o.clipPos.z * 0.5;
        }
        else
        {
            // Kept below 1 so that a triangle with a sky vertex passes the less-than depth test
            // against a depth buffer cleared to 1.
            o.clipPos.z = min(maxDepth * 0.5 + 0.5, 0.9999999);
        }
#else
        // Stretched triangles are moved to the far plane.
        o.clipPos.z = valid ? o.clipPos.z : 1.0;
#endif

        output.Append(o);
    }

    output.RestartStrip();
}

// Sky lookup for a sky-guided fragment: back-projects the fragment at depth 1 and samples the
// source bilinearly. Succeeds only inside the source image where the filtered depth is 1.
bool resolveEnvironmentFragment(float4 svPosition, out float3 color)
{
    color = float3(0.0);
    if (pc.skyAware == 0u)
        return false;

    const float nx = (2.0 * svPosition.x) / float(pc.targetSize.x) - 1.0;
    const float ny = 1.0 - (2.0 * svPosition.y) / float(pc.targetSize.y);
    float4 ndc = mul(u_Warp.backward, float4(nx, ny, 1.0, 1.0));
    if (abs(ndc.w) < 1e-8)
        return false;
    ndc /= ndc.w;

    const float2 uv = float2((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)
        return false;
    if (t_Depth.SampleLevel(s_Linear, uv, 0.0).r < 1.0)
        return false;

    color = t_Color.SampleLevel(s_Linear, uv, 0.0).rgb;
    return true;
}


[shader("fragment")]
float4 fragmentMain(GSOutput input) : SV_Target
{
    // Source color at the interpolated coordinate, bilinear.
    float4 color = t_Color.SampleLevel(s_Linear, saturate(input.srcUv), 0.0);

    // A stretched triangle with a sky vertex assigns a sky guide only where the source depth on
    // the fragment's row, at the column of the triangle's farthest vertex, is also sky
    // (supplementary Sec. 4). Otherwise that depth becomes the guide.
    bool hasSkyGuide = input.skyGuide != 0;
    float backgroundDepth = 1.0;
    if (hasSkyGuide)
    {
        uint w, h;
        t_Depth.GetDimensions(w, h);
        const float2 backgroundUv = float2(input.backgroundU, input.srcUv.y);
        const int2 coord = clamp(int2(backgroundUv * float2(w,h)), int2(0), int2(w,h) - 1);
        backgroundDepth = t_Depth.Load(int3(coord, 0)).r;
        hasSkyGuide = backgroundDepth >= 1.0;
    }
    if (input.valid == 0 && hasSkyGuide)
    {
        float3 environmentColor;
        if (resolveEnvironmentFragment(input.clipPos, environmentColor))
        {
#if USE_DEPTH_AWARE
            return float4(environmentColor, 0.5);
#else
            return float4(environmentColor, 0.0);
#endif
        }
    }

#if USE_DEPTH_AWARE
    if (input.valid != 0)
    {
        color.a = clamp(input.clipPos.z, 0.0, 0.5);
    }
    else
    {
        // SV_Position.z already holds d / 2 + 0.5 for the triangle's guide depth. When the sky
        // guide was rejected, the guide is the projected depth of the same-row source sample.
        float guideAlpha = input.clipPos.z;
        if (input.skyGuide != 0 && !hasSkyGuide)
        {
            const float4 ref = float4(2.0 * input.backgroundU - 1.0, 1.0 - 2.0 * input.srcUv.y, backgroundDepth, 1.0);
            const float4 warped = mul(u_Warp.forward, ref);
            guideAlpha = (warped.z / warped.w) * 0.5 + 0.5;
        }
        color.a = hasSkyGuide ? -1.0 : clamp(guideAlpha, 0.5 + kAlphaClassEps, 1.0 - 1e-6);
    }
#else
    // Binary encoding: 0 valid, 1 hole. Depth is not stored, since a valid depth of 1 would
    // coincide with the hole value.
    color.a = (input.valid != 0) ? 0.0 : 1.0;
#endif

    return color;
}
