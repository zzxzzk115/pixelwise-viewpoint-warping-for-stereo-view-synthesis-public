// Real-time subset of the OpenPBR Surface shading model (Andersson et al., "OpenPBR Surface",
// Academy Software Foundation, 2024), used by the deferred lighting pass of the reference
// renderer.
//
// Opaque layers only:
//   result         = coat over base_substrate
//   base_substrate = mix(dielectric_base, metal_base, base_metalness)
// The dielectric base is a GGX specular lobe over a Fresnel-attenuated diffuse lobe, with F0
// from specular_ior. The metal base is a conductor GGX lobe. The coat is evaluated only for
// coat_weight > 0. Sheen parameters are carried in the surface struct but not evaluated.
// Subsurface is approximated by wrap lighting.
module openpbr;
import lights;
import brdf;
import ltc;

// Fresnel reflectance at normal incidence of a dielectric in air. An IOR of 1.5 gives 0.04.
public float f0FromIor(float ior)
{
    const float r = (ior - 1.0) / (ior + 1.0);
    return r * r;
}

// Surface parameters, named as in the OpenPBR specification.
public struct OpenPBRSurface
{
    public float3 base_color;
    public float3 emissive;
    public float  ao;
    public float  opacity;

    public float base_metalness;
    public float specular_roughness;
    public float base_diffuse_roughness;

    public float  specular_weight;
    public float  specular_ior;
    public float3 specular_color;

    public float  coat_weight;
    public float  coat_roughness;
    public float  coat_ior;
    public float  coat_affect_color;

    public float3 sheen_color;
    public float  sheen_roughness;

    // Subsurface as a local wrap-lighting term added per light. A weight of 0 disables it.
    public float  subsurface_weight;
    public float3 subsurface_color;
};

// Surface from glTF metallic-roughness parameters; the remaining fields take defaults that
// disable coat, sheen and subsurface.
public OpenPBRSurface makeOpenPBRFromMR(float3 albedo, float3 emissive, float metallic, float roughness, float ao)
{
    OpenPBRSurface s;
    s.base_color            = albedo;
    s.emissive              = emissive;
    s.ao                    = ao;
    s.opacity               = 1.0;
    s.base_metalness        = metallic;
    s.specular_roughness    = clamp(roughness, 0.03, 1.0); // GGX is singular at roughness 0
    s.base_diffuse_roughness = 0.0;
    s.specular_weight       = 1.0;
    s.specular_ior          = 1.5;
    s.specular_color        = float3(1.0);
    s.coat_weight           = 0.0;
    s.coat_roughness        = 0.0;
    s.coat_ior              = 1.5;
    s.coat_affect_color     = 0.0;
    s.sheen_color           = float3(0.0);
    s.sheen_roughness       = 0.3;
    s.subsurface_weight     = 0.0;
    s.subsurface_color      = float3(1.0);
    return s;
}

// Wrap-lighting factor: light reaches past the terminator by w. The normalization follows
// S. Green, "Real-Time Approximations to Subsurface Scattering", GPU Gems, 2004.
float subsurfaceWrap(float noL, float w)
{
    return saturate((noL + w) / ((1.0 + w) * (1.0 + w)));
}

// Subsurface contribution of one light: wrap diffuse tinted by the subsurface color. The
// cosine is not clamped at 0, so the term extends past the terminator.
float3 evalSubsurfaceTerm(OpenPBRSurface s, float3 n, float3 l, float3 radiance)
{
    if (s.subsurface_weight <= 0.0)
        return float3(0.0);
    const float noL = clamp(dot(n, l), -1.0, 1.0);
    return s.subsurface_weight * s.subsurface_color * s.base_color *
           subsurfaceWrap(noL, 0.5) / PI * radiance;
}

// Qualitative Oren-Nayar factor (Oren and Nayar, "Generalization of Lambert's Reflectance
// Model", SIGGRAPH 1994). Returns 1, i.e. Lambert, for a roughness of 0.
float diffuseFactor(float3 n, float3 v, float3 l, float roughness)
{
    if (roughness <= 0.0)
        return 1.0;
    const float s2  = roughness * roughness;
    const float A   = 1.0 - 0.5 * s2 / (s2 + 0.33);
    const float B   = 0.45 * s2 / (s2 + 0.09);
    const float noL = clamp(dot(n, l), -1.0, 1.0);
    const float noV = clamp(dot(n, v), -1.0, 1.0);
    const float3 lProj = normalize(l - n * noL);
    const float3 vProj = normalize(v - n * noV);
    const float cosPhi = max(dot(lProj, vProj), 0.0);
    const float thetaL = acos(noL);
    const float thetaV = acos(noV);
    const float alpha  = max(thetaL, thetaV);
    const float beta   = min(thetaL, thetaV);
    return A + B * cosPhi * sin(alpha) * tan(beta);
}

// BRDF value f(n, v, l), without radiance and without the cosine term. The GGX distribution
// (GTR with gamma = 2) and the Smith term come from the brdf module.
public float3 evalOpenPBRBRDF(OpenPBRSurface s, float3 n, float3 v, float3 l)
{
    const float3 h   = normalize(v + l);
    const float  noV = max(dot(n, v), 1e-4);
    const float  noL = max(dot(n, l), 1e-4);
    const float  hoV = max(dot(h, v), 0.0);

    const float D = distributionGTR(n, h, s.specular_roughness, 2.0);
    const float G = geometrySmith(n, v, l, s.specular_roughness);
    const float denom = 4.0 * noV * noL + 1e-6;

    // Dielectric base: GGX specular with F0 from the IOR, over diffuse scaled by 1 - F.
    const float3 f0d    = s.specular_weight * s.specular_color * f0FromIor(s.specular_ior);
    const float3 Fd     = fresnelSchlick(hoV, f0d);
    const float3 specD  = (D * G * Fd) / denom;
    const float3 diff   = (1.0 - Fd) * s.base_color * diffuseFactor(n, v, l, s.base_diffuse_roughness) / PI;
    const float3 dielectric = diff + specD;

    // Metal base: conductor GGX with base_color as F0, no diffuse.
    const float3 Fm    = fresnelSchlick(hoV, s.base_color);
    const float3 metal = (D * G * Fm) / denom;

    float3 substrate = lerp(dielectric, metal, s.base_metalness);

    // Coat: dielectric GGX layer. The substrate is attenuated by the coat's Fresnel
    // transmission along the view and light directions.
    if (s.coat_weight > 0.0)
    {
        const float f0c   = f0FromIor(s.coat_ior);
        const float Dc    = distributionGTR(n, h, s.coat_roughness, 2.0);
        const float Gc    = geometrySmith(n, v, l, s.coat_roughness);
        const float FcH   = s.coat_weight * (f0c + (1.0 - f0c) * pow(1.0 - hoV, 5.0));
        const float coatS = (Dc * Gc * FcH) / denom;
        const float FcV   = s.coat_weight * (f0c + (1.0 - f0c) * pow(1.0 - noV, 5.0));
        const float FcL   = s.coat_weight * (f0c + (1.0 - f0c) * pow(1.0 - noL, 5.0));
        substrate = float3(coatS) + (1.0 - FcV) * (1.0 - FcL) * substrate;
    }

    return substrate;
}

// Unshadowed contribution of one point light: inverse-square attenuation with a smooth
// falloff to zero at the light's radius.
public float3 evalOnePointLight(OpenPBRSurface s, PointLight pl, float3 n, float3 v, float3 fragPos)
{
    const float3 lVec   = pl.posIntensity.xyz - fragPos;
    const float  disSqr = dot(lVec, lVec);
    const float  dis    = sqrt(disSqr);
    const float3 l      = lVec / max(dis, 1e-6);

    const float radius        = pl.colorRadius.a;
    const float normDist      = clamp(dis / max(radius, 1e-6), 0.0, 1.0);
    const float smoothFalloff = pow(1.0 - normDist, 2.0);
    const float attenuation   = smoothFalloff / max(disSqr, 1e-4);
    const float3 radiance     = pl.colorRadius.rgb * pl.posIntensity.w * attenuation;

    const float noL = max(dot(n, l), 0.0);
    return evalOpenPBRBRDF(s, n, v, l) * radiance * noL + evalSubsurfaceTerm(s, n, l, radiance);
}

// Shades a surface point: emissive, a constant ambient term scaled by AO, the directional
// light scaled by directionalVisibility (1 = lit), and the point lights. With
// approximateAreaLights the area lights are added from four point samples per quad, for use
// without the LTC lookup tables.
float3 evalOpenPBRImpl(OpenPBRSurface s,
                         LightBlock lights,
                         float3 n,
                         float3 v,
                         float3 fragPos,
                         float directionalVisibility,
                         bool approximateAreaLights)
{
    float3 color = s.emissive + float3(0.15) * s.base_color * s.ao;

    {
        const float3 l        = normalize(-lights.directionalLight.direction);
        const float3 radiance = lights.directionalLight.color * lights.directionalLight.intensity;
        const float  noL      = max(dot(n, l), 0.0);
        color += directionalVisibility *
                 (evalOpenPBRBRDF(s, n, v, l) * radiance * noL + evalSubsurfaceTerm(s, n, l, radiance));
    }

    for (int i = 0; i < lights.pointLightCount; ++i)
        color += evalOnePointLight(s, lights.pointLights[i], n, v, fragPos);

    if (approximateAreaLights)
    {
        for (int i = 0; i < lights.areaLightCount; ++i)
        {
            const AreaLight area = lights.areaLights[i];
            const float3 center = area.posIntensity.xyz;
            const float3 U = area.uTwoSided.xyz;
            const float3 W = area.vPadding.xyz;
            const float3 emitterNormal = normalize(cross(U, W));
            const float emitterArea = max(length(cross(U * 2.0, W * 2.0)), 1e-6);
            const bool twoSided = area.uTwoSided.w > 0.5;
            const float2 offsets[4] = {
                float2(-0.5, -0.5), float2(0.5, -0.5), float2(0.5, 0.5), float2(-0.5, 0.5)};
            for (int sampleIndex = 0; sampleIndex < 4; ++sampleIndex)
            {
                const float3 samplePosition =
                    center + U * offsets[sampleIndex].x + W * offsets[sampleIndex].y;
                const float3 lVec = samplePosition - fragPos;
                const float disSqr = max(dot(lVec, lVec), 1e-4);
                const float3 l = lVec * rsqrt(disSqr);
                float emitterCos = dot(emitterNormal, -l);
                emitterCos = twoSided ? abs(emitterCos) : max(emitterCos, 0.0);
                const float receiverCos = max(dot(n, l), 0.0);
                const float3 radiance =
                    area.color.rgb * area.posIntensity.w * (emitterArea * 0.25 * emitterCos / disSqr);
                color += evalOpenPBRBRDF(s, n, v, l) * radiance * receiverCos;
            }
        }
    }

    return color;
}

public float3 evalOpenPBR(OpenPBRSurface s,
                          LightBlock lights,
                          float3 n,
                          float3 v,
                          float3 fragPos,
                          float directionalVisibility,
                          bool approximateAreaLights)
{
    return evalOpenPBRImpl(s, lights, n, v, fragPos, directionalVisibility, approximateAreaLights);
}

// Area lights by linearly transformed cosines (ltc module). ltcMatrix holds the inverse
// transform of the GGX lobe, ltcMagnitude the BRDF magnitude and Fresnel terms. Unshadowed.
public float3 evalOpenPBRAreaLtc(OpenPBRSurface s,
                                LightBlock lights,
                                float3 n,
                                float3 v,
                                float3 fragPos,
                                Texture2D ltcMatrix,
                                Texture2D ltcMagnitude,
                                SamplerState samplerState)
{
    float3 color = 0.0;
    const float3 dielectricF0 =
        s.specular_weight * s.specular_color * f0FromIor(s.specular_ior);
    const float3 f0 = lerp(dielectricF0, s.base_color, s.base_metalness);

    for (int i = 0; i < lights.areaLightCount; ++i)
    {
        const AreaLight area = lights.areaLights[i];
        const float3 center = area.posIntensity.xyz;
        const float3 U = area.uTwoSided.xyz;
        const float3 W = area.vPadding.xyz;
        float3 points[4];
        points[0] = center - U - W;
        points[1] = center + U - W;
        points[2] = center + U + W;
        points[3] = center - U + W;

        const LtcResult result =
            evaluateLtcRect(n,
                            v,
                            fragPos,
                            points,
                            s.specular_roughness,
                            s.base_color,
                            f0,
                            area.uTwoSided.w > 0.5,
                            ltcMatrix,
                            ltcMagnitude,
                            samplerState);
        color += area.posIntensity.w * area.color.rgb *
                 (result.specular + result.diffuse);
    }
    // Ambient occlusion is not applied to this direct term.
    return color;
}
