// Pipeline layouts, binding lookup by name and compute dispatch sizes, derived from shader
// reflection.

#include "passes/shader_layout.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <vrf/core/log.hpp>

#include <vrf/gpu/builders/pipeline_layout_builder.hpp>

namespace pvw
{
    namespace
    {
        // Read-only and read-write structured buffers share one reflected kind and differ only in
        // access, so both are needed to select the descriptor type.
        VriDescriptorType expectedType(const vrf::DescriptorKind kind, const vrf::ResourceAccess access)
        {
            switch (kind)
            {
                case vrf::DescriptorKind::UniformBuffer:
                    return VriDescriptorType_ConstantBuffer;
                case vrf::DescriptorKind::StorageBuffer:
                    return access == vrf::ResourceAccess::ReadOnly ? VriDescriptorType_StructuredBuffer :
                                                                     VriDescriptorType_StorageBuffer;
                case vrf::DescriptorKind::SampledImage:
                case vrf::DescriptorKind::CombinedImageSampler:
                    return VriDescriptorType_Texture;
                case vrf::DescriptorKind::StorageImage:
                    return VriDescriptorType_StorageTexture;
                case vrf::DescriptorKind::Sampler:
                    return VriDescriptorType_Sampler;
                default:
                    break;
            }
            return VriDescriptorType_MaxEnum;
        }

        // vrf and VRI number their stage bits differently, so the mapping is a table.
        VriShaderStageFlags toVriStages(const vrf::ShaderStageMask mask)
        {
            VriShaderStageFlags out = VriShaderStage_None;
            const struct
            {
                vrf::ShaderStageMask from;
                VriShaderStageFlags  to;
            } table[] = {
                {vrf::ShaderStageMask::Vertex, VriShaderStage_Vertex},
                {vrf::ShaderStageMask::Fragment, VriShaderStage_Fragment},
                {vrf::ShaderStageMask::Geometry, VriShaderStage_Geometry},
                {vrf::ShaderStageMask::Compute, VriShaderStage_Compute},
            };
            for (const auto& entry : table)
                if (vrf::HasStage(mask, entry.from))
                    out |= entry.to;
            return out;
        }

        // The frame graph has its own stage enumeration.
        vrf::fg::PipelineStage toFgStage(const vrf::ShaderStageMask mask)
        {
            auto out = static_cast<vrf::fg::PipelineStage>(0);
            const struct
            {
                vrf::ShaderStageMask   from;
                vrf::fg::PipelineStage to;
            } table[] = {
                {vrf::ShaderStageMask::Vertex, vrf::fg::PipelineStage::VertexShader},
                {vrf::ShaderStageMask::Fragment, vrf::fg::PipelineStage::FragmentShader},
                {vrf::ShaderStageMask::Geometry, vrf::fg::PipelineStage::GeometryShader},
                {vrf::ShaderStageMask::Compute, vrf::fg::PipelineStage::ComputeShader},
            };
            for (const auto& e : table)
                if (vrf::HasStage(mask, e.from))
                    out = out | e.to;
            return out;
        }

        const char* typeName(const VriDescriptorType type)
        {
            switch (type)
            {
                case VriDescriptorType_Sampler:
                    return "Sampler";
                case VriDescriptorType_Texture:
                    return "Texture";
                case VriDescriptorType_StorageTexture:
                    return "StorageTexture";
                case VriDescriptorType_ConstantBuffer:
                    return "ConstantBuffer";
                case VriDescriptorType_StructuredBuffer:
                    return "StructuredBuffer";
                case VriDescriptorType_StorageBuffer:
                    return "StorageBuffer";
                default:
                    return "<unmapped>";
            }
        }
    } // namespace

    namespace
    {
        // Group counts that cover w x h x d with the work-group size the shader declares in
        // [numthreads], read from reflection.
        VriDispatchDesc
        coverWith(const vrf::ResolvedShader& shader, const uint32_t w, const uint32_t h, const uint32_t d)
        {
            uint32_t gx = 8, gy = 8, gz = 1;
            if (shader.reflection != nullptr && shader.reflection->hasLocalSize)
            {
                gx = std::max(shader.reflection->localSize[0], 1u);
                gy = std::max(shader.reflection->localSize[1], 1u);
                gz = std::max(shader.reflection->localSize[2], 1u);
            }
            else
            {
                vrf::LogError("coverDispatch: variant carries no [numthreads] - assuming 8x8x1 "
                              "(stale .vshlib?)");
            }
            return VriDispatchDesc {(w + gx - 1) / gx, (h + gy - 1) / gy, (d + gz - 1) / gz};
        }
    } // namespace

    VriDispatchDesc coverDispatch(const vrf::ResolvedShader& shader, const vrf::Extent2D extent, const uint32_t z)
    {
        return coverWith(shader, extent.width, extent.height, z);
    }

    vrf::fg::BindingInfo shaderVar(const vrf::ResolvedShader& shader, const std::string_view name)
    {
        // Set 0, binding 0 is a real slot in several shaders and cannot serve as the value for a
        // missing name. An out-of-range set fails at bind time instead of aliasing a real binding.
        constexpr uint32_t kNoSuchSet = 0xFFFFFFFFu;

        if (shader.reflection != nullptr)
            if (const vrf::ReflectedDescriptor* d = shader.reflection->Find(name))
                return {.location = {.set = d->set, .binding = d->binding}, .pipelineStage = toFgStage(d->stageFlags)};

        vrf::LogError("shaderVar: no binding named '{}' in this shader variant", name);
        if (shader.reflection != nullptr)
            for (const vrf::ReflectedDescriptor& d : shader.reflection->descriptors)
            {
                // The push-constant block is reflected as a descriptor at a placeholder slot and is
                // not a binding, so it is not listed.
                bool isPush = false;
                for (const vrf::ReflectedBlock& b : shader.reflection->blocks)
                    if (b.pushConstant && b.name == d.name)
                        isPush = true;
                if (!isPush)
                    vrf::LogError("shaderVar:   it declares '{}' at {}:{}", d.name, d.set, d.binding);
            }
        else
            vrf::LogError("shaderVar:   the variant carries no reflection at all (stale .vshlib?)");
        assert(false && "shaderVar: unknown binding name");
        return {.location = {.set = kNoSuchSet, .binding = kNoSuchSet}};
    }

    // Builds a pipeline layout from the reflected descriptors of all given stages: one range per
    // (set, binding), with stage flags and array sizes merged across stages. `overrides` add range
    // flags or exclude a binding. `pushConstantSize` is checked against the reflected push-constant
    // block; a mismatch terminates the process.
    std::shared_ptr<vrf::fg::PipelineLayoutInfo>
    buildLayoutFromReflection(vrf::RenderDevice&                                device,
                              const std::string_view                            passName,
                              std::initializer_list<const vrf::ResolvedShader*> shaders,
                              const VriShaderStageFlags                         layoutStages,
                              const uint32_t                                    pushConstantSize,
                              std::initializer_list<LayoutOverride>             overrides)
    {
        const std::string pass {passName};

        std::map<std::pair<uint32_t, uint32_t>, VriDescriptorRangeDesc> ranges;
        bool                                                            anyRefl = false;
        uint32_t                   reflectedPushSize = 0;       // padded: constant blocks round up to 16
        uint32_t                   reflectedPushUsed = 0;       // past the last member the shader reads
        const vrf::ReflectedBlock* pushBlock         = nullptr; // for the diagnostic, which needs offsets

        for (const vrf::ResolvedShader* shader : shaders)
        {
            if (shader == nullptr || shader->reflection == nullptr)
                continue;
            anyRefl = true;
            for (const vrf::ReflectedBlock& b : shader->reflection->blocks)
                if (b.pushConstant)
                {
                    reflectedPushSize = std::max(reflectedPushSize, b.size);
                    for (const vrf::ReflectedBlockMember& m : b.members)
                        reflectedPushUsed = std::max(reflectedPushUsed, m.offset + m.size);
                    pushBlock = &b;
                }
            for (const vrf::ReflectedDescriptor& d : shader->reflection->descriptors)
            {
                // The push-constant block is reflected as a descriptor at a placeholder register.
                // It reaches the layout through AddPushConstant, so it is matched by name and
                // skipped.
                bool skip = false;
                for (const vrf::ReflectedBlock& b : shader->reflection->blocks)
                    if (b.pushConstant && b.name == d.name)
                    {
                        skip = true;
                        break;
                    }
                for (const LayoutOverride& o : overrides)
                    if (o.unbound && o.set == d.set && o.binding == d.binding)
                        skip = true;
                if (skip)
                    continue;

                const VriDescriptorType type = expectedType(d.kind, d.access);
                if (type == VriDescriptorType_MaxEnum)
                {
                    vrf::LogError("{}: {} at {}:{} has no VRI descriptor type", pass, d.name, d.set, d.binding);
                    return nullptr;
                }

                VriDescriptorRangeFlags flags = 0;
                for (const LayoutOverride& o : overrides)
                    if (o.set == d.set && o.binding == d.binding)
                        flags |= o.flags;

                const auto key = std::make_pair(d.set, d.binding);
                const auto it  = ranges.find(key);
                if (it == ranges.end())
                {
                    // One range per reflected binding. Adjacent registers of the same type are not
                    // merged, because binding a merged range stops at its first unpopulated
                    // register.
                    ranges.emplace(key,
                                   VriDescriptorRangeDesc {.baseRegister   = d.binding,
                                                           .descriptorNum  = d.count,
                                                           .descriptorType = type,
                                                           .shaderStages   = toVriStages(d.stageFlags),
                                                           .flags          = flags});
                }
                else
                {
                    if (it->second.descriptorType != type)
                    {
                        vrf::LogError("{}: {} at {}:{} is {} in one variant and {} in another",
                                      pass,
                                      d.name,
                                      d.set,
                                      d.binding,
                                      typeName(it->second.descriptorType),
                                      typeName(type));
                        return nullptr;
                    }
                    it->second.shaderStages |= toVriStages(d.stageFlags);
                    it->second.descriptorNum = std::max(it->second.descriptorNum, d.count);
                }
            }
        }

        if (!anyRefl)
        {
            vrf::LogError("{}: no reflection - cannot derive a layout (stale .vshlib?)", pass);
            return nullptr;
        }

        // std::map iterates in (set, binding) order, the register order BindSingleDescriptorSet
        // expects.
        std::vector<vrf::fg::PipelineLayoutInfo::Set> sets;
        for (const auto& [key, range] : ranges)
        {
            if (sets.empty() || sets.back().registerSpace != key.first)
                sets.push_back({.registerSpace = key.first, .ranges = {}});
            sets.back().ranges.push_back(range);
        }

        // The reflected block size is rounded up to 16 bytes, so the C++ struct may be smaller. It
        // must cover the last member the shader reads and must not exceed the block.
        if (pushConstantSize != 0 || reflectedPushUsed != 0)
        {
            const bool tooShort = pushConstantSize < reflectedPushUsed;
            const bool tooLong  = !tooShort && pushConstantSize > reflectedPushSize;
            if (tooShort || tooLong)
            {
                if (tooShort)
                    vrf::LogError("{}: push constant is {} bytes here but the shader reads up to {}",
                                  pass,
                                  pushConstantSize,
                                  reflectedPushUsed);
                else
                    vrf::LogError("{}: push constant is {} bytes here but the shader block is {}",
                                  pass,
                                  pushConstantSize,
                                  reflectedPushSize);
                if (pushBlock != nullptr)
                    for (const vrf::ReflectedBlockMember& m : pushBlock->members)
                        vrf::LogError("{}:   shader has {} at offset {} size {}", pass, m.name, m.offset, m.size);
                vrf::LogError("{}: refusing to build this pipeline. Fix the size passed to "
                              "buildLayoutFromReflection.",
                              pass);
                std::_Exit(EXIT_FAILURE);
            }
        }

        vrf::PipelineLayoutBuilder builder;
        builder.SetShaderStages(layoutStages);
        for (const auto& set : sets)
            builder.AddDescriptorSet(set.registerSpace, set.ranges);
        if (pushConstantSize != 0)
        {
            // The range uses the stages of the pipeline, not those of the reflected block.
            // CmdSetConstants is submitted with the stage mask of the layout, and a range with
            // fewer stages does not receive the update.
            builder.AddPushConstant(0, pushConstantSize, layoutStages);
        }
        auto handle = builder.Build(device);
        if (!handle)
        {
            vrf::LogError("{}: pipeline layout: {}", pass, handle.error().message);
            return nullptr;
        }

        auto info    = std::make_shared<vrf::fg::PipelineLayoutInfo>();
        info->sets   = std::move(sets);
        info->handle = *handle;
        return info;
    }

} // namespace pvw
