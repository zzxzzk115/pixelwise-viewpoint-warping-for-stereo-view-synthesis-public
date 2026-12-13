// Microfacet BRDF terms used by the openpbr module, and the sRGB decode.
//
// Fresnel: C. Schlick, "An Inexpensive BRDF Model for Physically-Based Rendering", 1994.
// Distribution: generalized Trowbridge-Reitz (GTR) of B. Burley, "Physically Based Shading at
// Disney", SIGGRAPH 2012 course; gamma = 2 is GGX.
// Geometry: Smith with the Schlick-GGX term and k = (roughness + 1)^2 / 8, as in B. Karis, "Real
// Shading in Unreal Engine 4", SIGGRAPH 2013 course.
module brdf;

public static const float PI = 3.14159265359;

// glTF base-color and emissive images are sRGB-encoded and sampled from UNORM textures, so
// they are decoded in the shader.
public float3 srgbToLinear(float3 value)
{
    const float3 low = value / 12.92;
    const float3 high = pow((value + 0.055) / 1.055, 2.4);
    return float3(value.r <= 0.04045 ? low.r : high.r,
                  value.g <= 0.04045 ? low.g : high.g,
                  value.b <= 0.04045 ? low.b : high.b);
}

public float3 fresnelSchlick(float cosTheta, float3 f0)
{
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

public float distributionGTR(float3 n, float3 h, float roughness, float gamma)
{
    const float alpha  = roughness * roughness;
    const float nDotH  = max(dot(n, h), 0.0);
    const float nDotH2 = nDotH * nDotH;
    const float alpha2 = alpha * alpha;

    float denom = nDotH2 * (alpha2 - 1.0) + 1.0;
    denom       = PI * pow(denom, gamma);

    return alpha2 / denom + 1e-12;
}

public float geometrySchlickGGX(float nDotV, float roughness)
{
    const float r = roughness + 1.0;
    const float k = (r * r) / 8.0;
    return nDotV / (nDotV * (1.0 - k) + k + 1e-12);
}

public float geometrySmith(float3 n, float3 v, float3 l, float roughness)
{
    const float nDotV = max(dot(n, v), 0.0);
    const float nDotL = max(dot(n, l), 0.0);
    return geometrySchlickGGX(nDotL, roughness) * geometrySchlickGGX(nDotV, roughness);
}
