// Shared declarations of the adaptive grid of the mesh warping baseline (adaptive_grid_init,
// adaptive_grid_reduce, adaptive_grid_select and the ADAPTIVE_GRID variant of warp_grid).
//
// Grid vertices lie on the source pixel centers. A cell of level L has its origin at a multiple
// of 2^L and spans 2^L pixels per axis, from the vertex at its origin to the vertex 2^L further.
// The depth-range pyramid has one entry (minimum, maximum) per cell of the levels 1..levels;
// level L holds ((width - 1) >> L) x ((height - 1) >> L) cells, those that lie inside the image.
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
    public float tolerance;    // largest disparity range of a cell that is not divided, in target pixels
    public uint4 levelOffset;  // offset of level L in the pyramid buffer, at index L - 1
};

public struct AdaptiveGridWarpBlock
{
    public float4x4 forward;
    public float4x4 backward;
};

// Cells of a pyramid level.
public int2 levelSize(int2 sourceSize, uint level) { return (sourceSize - 1) >> level; }

// Layout of the cell buffer: a VriDrawDesc (vertices, instances, first vertex, first instance)
// followed by one packed cell per instance.
public static const uint kCellListStart = 4;
public uint packCell(int2 origin, uint level) { return uint(origin.x) | (uint(origin.y) << 13) | (level << 26); }
public int2 cellOrigin(uint cell) { return int2(cell & 0x1FFFu, (cell >> 13) & 0x1FFFu); }
public uint cellLevel(uint cell) { return cell >> 26; }
