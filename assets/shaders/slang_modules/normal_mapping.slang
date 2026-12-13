module normal_mapping;

// Decodes a tangent-space normal. A two-channel (BC5) map stores x and y only; z is
// reconstructed on the positive hemisphere.
public float3 decodeNormalMap(float3 encoded, bool twoChannel)
{
    float3 normal = encoded * 2.0 - 1.0;
    if (twoChannel)
        normal.z = sqrt(saturate(1.0 - dot(normal.xy, normal.xy)));
    return normal;
}
