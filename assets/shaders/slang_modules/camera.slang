// Camera uniform block and view-space reconstruction from depth.
// The layout of Camera matches the CPU struct in source/app/include/upload_blocks.hpp.
module camera;

public struct Camera
{
    public float4x4 projection;
    public float4x4 inversedProjection;
    public float4x4 view;
    public float4x4 inversedView;
    public float4x4 viewProjection;
    public float4x4 inversedViewProjection;
    public uint2    resolution;
    public uint2    padding0;
    public float    near;
    public float    far;
    public float    fovY;
    public float    padding1;
    public float4   frustumPlanes[6];
};

// Camera position in world space: the translation of the inverse view matrix. It is obtained by
// transforming the origin, which does not depend on the matrix indexing convention (in Slang
// m[3] is a row).
public float3 cameraPosition(Camera camera)
{
    return mul(camera.inversedView, float4(0.0, 0.0, 0.0, 1.0)).xyz;
}

public float3 clipToView(float4 v, float4x4 inversedProjection)
{
    const float4 view = mul(inversedProjection, v);
    return view.xyz / view.w;
}

public float3 viewPositionFromDepth(float z, float2 texCoord, float4x4 inversedProjection)
{
    // Texture coordinates have a top-left origin; clip space is Y-up.
    const float2 clipXY = float2(texCoord.x * 2.0 - 1.0,
                                1.0 - texCoord.y * 2.0);
    return clipToView(float4(clipXY, z, 1.0), inversedProjection);
}
