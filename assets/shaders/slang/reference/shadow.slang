// Depth-only pass for the directional shadow map. MeshConstants and the alpha test match
// gbuffer.slang. Each variant declares only the vertex attributes it reads: position always,
// color and uv for the alpha-masked variant.
import vsh;

[VshKeyword("VTX_HAS_UV0", "bool", "permute", "global")]
[VshKeyword("VTX_HAS_COLOR", "bool", "permute", "global")]
[VshKeyword("ALPHA_MASKING", "bool", "permute", "global")]
void __vsh_meta() {}

#ifndef VTX_HAS_UV0
#define VTX_HAS_UV0 0
#endif
#ifndef VTX_HAS_COLOR
#define VTX_HAS_COLOR 0
#endif
#ifndef ALPHA_MASKING
#define ALPHA_MASKING 0
#endif

static const uint kUseAlbedoTexture = 1u << 0;

struct ShadowBlock
{
    float4x4 lightViewProj;
};

struct MeshConstants
{
    float4x4 modelMatrix;
    float4   baseColor;
    float    emissiveFactorR;
    float    metallicFactor;
    float    roughnessFactor;
    float    alphaCutoff;
    uint     flagsGeometry;
    float    specularWeight;
    float    specularIor;
    float    coatWeight;
    float    coatRoughness;
    float    emissiveFactorG;
    uint     specularColorPacked;
    float    emissiveFactorB;
};

[[vk::binding(0, 0)]] ConstantBuffer<ShadowBlock> u_Shadow;
[[vk::binding(0, 1)]] Texture2D t_Diffuse;
[[vk::binding(1, 1)]] SamplerState s_Material;
[[vk::push_constant]] MeshConstants c_Mesh;

struct VSInput
{
    float3 position : POSITION;
#if ALPHA_MASKING
#if VTX_HAS_COLOR
    float4 color : COLOR0;
#endif
#if VTX_HAS_UV0
    float2 texCoord : TEXCOORD0;
#endif
#endif
};

struct VSOutput
{
    float4 clipPos : SV_Position;
#if ALPHA_MASKING
    float2 texCoord : TEXCOORD0;
    float vertexAlpha : TEXCOORD1;
#endif
};

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    VSOutput o;
#if ALPHA_MASKING
#if VTX_HAS_UV0
    o.texCoord = input.texCoord;
#else
    o.texCoord = float2(0.0);
#endif
#if VTX_HAS_COLOR
    o.vertexAlpha = input.color.a;
#else
    o.vertexAlpha = 1.0;
#endif
#endif
    const float3 world = mul(c_Mesh.modelMatrix, float4(input.position, 1.0)).xyz;
    o.clipPos = mul(u_Shadow.lightViewProj, float4(world, 1.0));
    return o;
}

[shader("fragment")]
void fragmentMain(VSOutput input)
{
#if ALPHA_MASKING
    float alpha = c_Mesh.baseColor.a * input.vertexAlpha;
    if ((c_Mesh.flagsGeometry & kUseAlbedoTexture) != 0)
        alpha *= t_Diffuse.Sample(s_Material, input.texCoord).a;
    if (alpha < c_Mesh.alphaCutoff)
        discard;
#endif
}
