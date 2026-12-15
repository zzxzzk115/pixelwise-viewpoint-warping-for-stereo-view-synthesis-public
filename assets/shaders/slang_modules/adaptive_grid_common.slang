// Shared declarations of the adaptive grid of the mesh warping baseline (the adaptive_grid_*
// stages and the ADAPTIVE_GRID variant of warp_grid).
//
// Grid vertices lie on the source pixel centers. A cell of level L has its origin at a multiple
// of 2^L and spans 2^L pixels per axis, from the vertex at its origin to the vertex 2^L further.
// The pyramid has one entry per cell of the levels 1..levels; level L holds
// ((width - 1) >> L) x ((height - 1) >> L) cells, those that lie inside the image. An entry is
// eight bytes: with the depth-range criterion the minimum and maximum source depth of the cell
// (float2), with the collinearity criterion its node flags and estimation error (uint2).
module adaptive_grid_common;

public static const uint kAdaptiveGridMaxLevels = 4; // cells of up to 16 x 16 pixels

public struct AdaptiveGridConstants
{
    public int2  sourceSize;
    public int2  targetSize;
    public int2  inputSize;    // reduce step: finer level
    public int2  outputSize;   // reduce step: coarser level
    public uint  inputOffset;
    public uint  outputOffset;
    public uint  levels;       // pyramid levels in use, at most kAdaptiveGridMaxLevels
    public float tolerance;    // in target pixels; see the criteria in adaptive_grid_select
    public uint4 levelOffset;  // offset of level L in the pyramid buffer, at index L - 1
};

public struct AdaptiveGridWarpBlock
{
    public float4x4 forward;
    public float4x4 backward;
};

// Target position, in pixels from the image center, of the source pixel center `pixel` at
// normalized depth `depth`.
public float2 targetPosition(float4x4 forward, int2 sourceSize, int2 targetSize, int2 pixel, float depth)
{
    const float2 uv = (float2(pixel) + 0.5) / float2(sourceSize);
    const float4 p = mul(forward, float4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, depth, 1.0));
    return (p.xy / p.w) * float2(0.5, -0.5) * float2(targetSize);
}

// Node flags of the collinearity criterion. A side flag is set when the pixel rows (or columns)
// of the cell continue collinearly across that side, a surface flag when the whole cell is.
public static const uint kNodeLeft    = 1u;
public static const uint kNodeRight   = 2u;
public static const uint kNodeTop     = 4u;
public static const uint kNodeBottom  = 8u;
public static const uint kNodeSurface = 16u;

// Cells of a pyramid level.
public int2 levelSize(int2 sourceSize, uint level) { return (sourceSize - 1) >> level; }

// Layout of the cell buffer: a VriDrawDesc (vertices, instances, first vertex, first instance)
// followed by one packed cell per instance.
public static const uint kCellListStart = 4;
public uint packCell(int2 origin, uint level) { return uint(origin.x) | (uint(origin.y) << 13) | (level << 26); }
public int2 cellOrigin(uint cell) { return int2(cell & 0x1FFFu, (cell >> 13) & 0x1FFFu); }
public uint cellLevel(uint cell) { return cell >> 26; }
