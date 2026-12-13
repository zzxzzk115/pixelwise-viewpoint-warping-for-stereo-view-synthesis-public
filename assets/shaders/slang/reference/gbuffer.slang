// G-buffer pass of the reference renderer.
//
// Vertex inputs are declared in the order position, normal, tangent, color, uv. The VTX_HAS_*
// keywords select the attributes present in the mesh's vertex layout. Material factors and
// texture-presence flags are passed as push constants, which are limited to 128 bytes.
import vsh;
import camera;
import brdf;
import normal_mapping;

[VshKeyword("VTX_HAS_NORMAL", "bool", "permute", "global")]
[VshKeyword("VTX_HAS_TANGENT", "bool", "permute", "global")]
[VshKeyword("VTX_HAS_UV0", "bool", "permute", "global")]
[VshKeyword("VTX_HAS_COLOR", "bool", "permute", "global")]
[VshKeyword("ALPHA_MASKING", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef VTX_HAS_NORMAL
#define VTX_HAS_NORMAL 0
#endif
#ifndef VTX_HAS_TANGENT
#define VTX_HAS_TANGENT 0
#endif
#ifndef VTX_HAS_UV0
#define VTX_HAS_UV0 0
#endif
#ifndef VTX_HAS_COLOR
#define VTX_HAS_COLOR 0
#endif
#ifndef ALPHA_MASKING
#define ALPHA_MASKING 0
#endif

// Material flags, stored in the low 16 bits of MeshConstants::flagsGeometry.
static const uint kUseAlbedoTexture            = 1u << 0;
static const uint kUseMetallicTexture          = 1u << 1;
static const uint kUseRoughnessTexture         = 1u << 2;
static const uint kUseNormalTexture            = 1u << 3;
static const uint kUseAOTexture                = 1u << 4;
static const uint kUseEmissiveTexture          = 1u << 5;
static const uint kUseMetallicRoughnessTexture = 1u << 6;
static const uint kUnlitMaterial               = 1u << 7;
static const uint kUseSpecularTexture          = 1u << 8;
static const uint kUseSpecularColorTexture     = 1u << 9;
static const uint kUseCoatTexture              = 1u << 10;
static const uint kUseCoatRoughnessTexture     = 1u << 11;

struct MeshConstants
{
    float4x4 modelMatrix;
    float4   baseColor;
    float    emissiveFactorR;
    float    metallicFactor;
    float    roughnessFactor;
    float    alphaCutoff;
    uint     flagsGeometry;   // low 16 bits: material flags; high 16 bits: geometry ID
    // OpenPBR specular and coat parameters. Weights and roughness in [0, 1], IORs in [1, 3].
    float    specularWeight;
    float    specularIor;
    float    coatWeight;
    float    coatRoughness;
    float    emissiveFactorG;
    uint     specularColorPacked; // RGB, 8 bits per channel, R in the low byte
    float    emissiveFactorB;     // 124 bytes in total
};
[[vk::push_constant]] MeshConstants c_Mesh;

[[vk::binding(0, 0)]] ConstantBuffer<Camera> u_Camera;
[[vk::binding(7, 1)]] SamplerState s_Material;

[[vk::binding(0, 1)]] Texture2D t_Diffuse;
[[vk::binding(1, 1)]] Texture2D t_Metallic;
[[vk::binding(2, 1)]] Texture2D t_Roughness;
[[vk::binding(3, 1)]] Texture2D t_Normal;
[[vk::binding(4, 1)]] Texture2D t_AO;
[[vk::binding(5, 1)]] Texture2D t_Emissive;
[[vk::binding(6, 1)]] Texture2D t_MetallicRoughness;
[[vk::binding(8, 1)]] Texture2D t_Specular;
[[vk::binding(9, 1)]] Texture2D t_SpecularColor;
[[vk::binding(10, 1)]] Texture2D t_Coat;
[[vk::binding(11, 1)]] Texture2D t_CoatRoughness;

float4 sampleAlbedo(float2 uv)            { return t_Diffuse.Sample(s_Material, uv); }
float4 sampleMetallicRoughness(float2 uv) { return t_MetallicRoughness.Sample(s_Material, uv); }
float4 sampleNormalMap(float2 uv)         { return t_Normal.Sample(s_Material, uv); }
float4 sampleEmissive(float2 uv)          { return t_Emissive.Sample(s_Material, uv); }
float4 sampleAO(float2 uv)                { return t_AO.Sample(s_Material, uv); }
float4 sampleSpecular(float2 uv)          { return t_Specular.Sample(s_Material, uv); }
float4 sampleSpecularColor(float2 uv)     { return t_SpecularColor.Sample(s_Material, uv); }
float4 sampleCoat(float2 uv)              { return t_Coat.Sample(s_Material, uv); }
float4 sampleCoatRoughness(float2 uv)     { return t_CoatRoughness.Sample(s_Material, uv); }
float4 sampleMetallic(float2 uv)          { return t_Metallic.Sample(s_Material, uv); }
float4 sampleRoughness(float2 uv)         { return t_Roughness.Sample(s_Material, uv); }


struct VSInput
{
    float3 position : POSITION;
#if VTX_HAS_NORMAL
    float3 normal : NORMAL;
#endif
#if VTX_HAS_TANGENT
    float4 tangent : TANGENT; // xyz + handedness (w)
#endif
#if VTX_HAS_COLOR
    float4 color : COLOR0;
#endif
#if VTX_HAS_UV0
    float2 texCoord : TEXCOORD0;
#endif
};

struct VSOutput
{
    float4 clipPos : SV_Position;
    float4 color : COLOR0;
    float2 texCoord : TEXCOORD0;
    float3 fragPos : POSITION0;
    float3 tbn0 : TEXCOORD1; // tangent, bitangent, normal in world space
    float3 tbn1 : TEXCOORD2;
    float3 tbn2 : TEXCOORD3;
};

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    VSOutput o;

#if VTX_HAS_COLOR
    o.color = input.color;
#else
    o.color = float4(1.0);
#endif
#if VTX_HAS_UV0
    o.texCoord = input.texCoord;
#else
    o.texCoord = float2(0.0);
#endif

    o.fragPos = mul(c_Mesh.modelMatrix, float4(input.position, 1.0)).xyz;

    // Normals are transformed by the upper 3x3 of the model matrix, which assumes rigid or
    // uniformly scaled models.
    const float3x3 normalMatrix = (float3x3)c_Mesh.modelMatrix;
#if VTX_HAS_NORMAL
    float3 n = normalize(mul(normalMatrix, input.normal));
#else
    float3 n = float3(0.0, 1.0, 0.0);
#endif
#if VTX_HAS_TANGENT && VTX_HAS_NORMAL
    float3 t = normalize(mul(normalMatrix, input.tangent.xyz));
    t        = normalize(t - dot(t, n) * n); // Gram-Schmidt
    const float3 b = cross(n, t) * input.tangent.w;
#else
    const float3 t = float3(1.0, 0.0, 0.0);
    const float3 b = float3(0.0, 0.0, 1.0);
#endif
    o.tbn0 = t;
    o.tbn1 = b;
    o.tbn2 = n;

    o.clipPos = mul(u_Camera.viewProjection, float4(o.fragPos, 1.0));
    return o;
}


struct GBufferOut
{
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
    float4 emissive : SV_Target2;
    float4 metallicRoughnessAO : SV_Target3; // .a = remapped specular IOR
    float4 coatSpec : SV_Target4;            // specular weight, coat weight and roughness, coat IOR
    uint visibility : SV_Target5;            // geometry ID, 1-based; 0 is sky
};

// [earlydepthstencil] forces the depth test and depth write before the fragment shader (SPIR-V
// EarlyFragmentTests). The alpha-masked variant discards fragments, which would then already
// have written depth, so the attribute is limited to the opaque variant.
#if !ALPHA_MASKING
[earlydepthstencil]
#endif
[shader("fragment")]
GBufferOut fragmentMain(VSOutput input)
{
    const uint materialFlags = c_Mesh.flagsGeometry & 0xFFFFu;

    float4 baseSample = float4(1.0);
    if ((materialFlags & kUseAlbedoTexture) != 0)
        baseSample = sampleAlbedo(input.texCoord);
    // glTF COLOR_0 is linear and modulates all four base-color channels.
    const float4 albedo =
        float4(srgbToLinear(baseSample.rgb), baseSample.a) * c_Mesh.baseColor * input.color;

#if ALPHA_MASKING
    if (albedo.a < c_Mesh.alphaCutoff)
        discard;
#endif

    float3 normal = normalize(input.tbn2);
    if ((materialFlags & kUseNormalTexture) != 0)
    {
        // Flag bit 12: the normal map has two channels (BC5).
        const float3 tangentNormal = decodeNormalMap(sampleNormalMap(input.texCoord).xyz,
                                                     (materialFlags & (1u << 12)) != 0);
        normal = normalize(tangentNormal.x * input.tbn0 + tangentNormal.y * input.tbn1 + tangentNormal.z * input.tbn2);
    }

    // Emissive is an sRGB texture modulated by the linear glTF factor.
    const float3 emissiveFactor =
        float3(c_Mesh.emissiveFactorR, c_Mesh.emissiveFactorG, c_Mesh.emissiveFactorB);
    float3 emissive = emissiveFactor;
    if ((materialFlags & kUseEmissiveTexture) != 0)
        emissive *= srgbToLinear(sampleEmissive(input.texCoord).rgb);
    if ((materialFlags & kUnlitMaterial) != 0)
    {
        emissive = albedo.rgb;
        normal = 0.0; // a zero normal marks the surface as emissive-only
    }

    float metallic  = 1.0;
    float roughness = 1.0;
    float ao        = 1.0;
    if ((materialFlags & kUseMetallicTexture) != 0)
    {
        metallic = sampleMetallic(input.texCoord).r;
    }
    if ((materialFlags & kUseRoughnessTexture) != 0)
    {
        roughness = sampleRoughness(input.texCoord).r;
    }
    if ((materialFlags & kUseMetallicRoughnessTexture) != 0)
    {
        const float4 mr = sampleMetallicRoughness(input.texCoord);
        metallic  = mr.b;
        roughness = mr.g;
    }
    metallic *= c_Mesh.metallicFactor;
    roughness *= c_Mesh.roughnessFactor;
    if ((materialFlags & kUseAOTexture) != 0)
    {
        ao = sampleAO(input.texCoord).r;
    }

    // OpenPBR specular and coat parameters. IORs are remapped from [1, 3] to [0, 1] for the
    // 8-bit targets and unpacked as 1 + 2x in the lighting pass.
    float specularWeight = c_Mesh.specularWeight;
    if ((materialFlags & kUseSpecularTexture) != 0)
        specularWeight *= sampleSpecular(input.texCoord).a;
    float3 specularColor =
        float3(float((c_Mesh.specularColorPacked >> 0u) & 0xFFu),
               float((c_Mesh.specularColorPacked >> 8u) & 0xFFu),
               float((c_Mesh.specularColorPacked >> 16u) & 0xFFu)) / 255.0;
    if ((materialFlags & kUseSpecularColorTexture) != 0)
        specularColor *= srgbToLinear(sampleSpecularColor(input.texCoord).rgb);

    float coatWeight = c_Mesh.coatWeight;
    if ((materialFlags & kUseCoatTexture) != 0)
        coatWeight *= sampleCoat(input.texCoord).r;
    float coatRoughness = c_Mesh.coatRoughness;
    if ((materialFlags & kUseCoatRoughnessTexture) != 0)
        coatRoughness *= sampleCoatRoughness(input.texCoord).g;

    const float specIorPacked = clamp((c_Mesh.specularIor - 1.0) * 0.5, 0.0, 1.0);
    const float coatIorPacked = 0.25; // glTF clearcoat has the fixed dielectric IOR 1.5

    GBufferOut o;
    // The alpha channels of albedo, normal and emissive carry the specular color.
    o.albedo              = float4(albedo.rgb, specularColor.r);
    o.normal              = float4(normal, specularColor.g);
    o.emissive            = float4(emissive, specularColor.b);
    o.metallicRoughnessAO = float4(metallic, roughness, ao, specIorPacked);
    o.coatSpec            = float4(specularWeight, coatWeight, coatRoughness, coatIorPacked);
    o.visibility          = c_Mesh.flagsGeometry >> 16u;
    return o;
}
