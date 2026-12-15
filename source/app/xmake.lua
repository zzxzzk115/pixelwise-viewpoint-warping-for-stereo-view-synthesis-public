add_requires("argparse")
-- Shader compiler, built for the host. v1.2.1 or newer is required: the descriptor layouts are
-- derived from per-variant reflection data, which older versions do not write correctly.
add_requires("vshadersystem~host v1.2.1", {kind = "binary"})

-- Cooks assets/shaders/pvw.vshlib from the Slang sources when any of them is newer than the
-- library. Modules under slang_modules/ are import-only and reached through -I.
rule("pvw.cook_shaders")
    before_build(function (target)
        import("core.project.project")

        local projectdir = os.projectdir()
        local shaderRoot = path.join(projectdir, "assets", "shaders", "slang")
        local moduleDir  = path.join(projectdir, "assets", "shaders", "slang_modules")
        local outlib     = path.join(projectdir, "assets", "shaders", "pvw.vshlib")

        local newest = 0
        for _, file in ipairs(table.join(os.files(path.join(shaderRoot, "**.slang")),
                                         os.files(path.join(moduleDir, "**.slang")))) do
            newest = math.max(newest, os.mtime(file))
        end
        if newest == 0 or (os.isfile(outlib) and os.mtime(outlib) >= newest) then
            return
        end

        local pkg = project.required_package("vshadersystem~host")
        assert(pkg, "vshadersystem~host tool is unavailable")
        local vshaderc = path.join(pkg:installdir(), "bin", "vshaderc")
        if is_host("windows") and not os.isfile(vshaderc) then
            vshaderc = vshaderc .. ".exe"
        end
        assert(os.isfile(vshaderc), "vshaderc host tool not found: " .. vshaderc)

        os.vrunv(vshaderc, {"build", "--shader_root", shaderRoot, "-I", moduleDir, "-o", outlib, "--no-wgsl"})
        cprint("${green}[cook]${clear} regenerated assets/shaders/pvw.vshlib")
    end)
rule_end()

target("pvw")
    set_kind("binary")

    -- VRI uses a clip space with Y up and depth in [0, 1]. GLM defaults to OpenGL's [-1, 1]
    -- depth unless this is defined before any GLM header.
    add_defines("GLM_FORCE_DEPTH_ZERO_TO_ONE")

    add_includedirs("include")

    add_headerfiles("include/**.hpp")

    -- By default the binary reads the assets and the shader library from the project directory
    -- (or from pvw_asset_root) and runs there. With pvw_bundle_assets the assets are copied next
    -- to the binary and the default paths are relative to the binary. The scenes are not copied; a
    -- bundled program downloads them on first use.
    local bundled = has_config("pvw_bundle_assets")
    local assetRoot = get_config("pvw_asset_root")
    if not assetRoot or #assetRoot == 0 then
        assetRoot = path.join(os.projectdir(), "assets")
    else
        assetRoot = path.absolute(assetRoot, os.projectdir())
    end
    local shaderLibrary = path.join(os.projectdir(), "assets", "shaders", "pvw.vshlib")
    if bundled then
        -- pvw_asset_root does not apply: the bundled files come from the project directory.
        assetRoot = "assets"
        shaderLibrary = "assets/shaders/pvw.vshlib"
        set_values("asset_files", "assets/shaders/pvw.vshlib", "assets/camera_tracks/**", "assets/textures/**")
        add_rules("copy_assets")
    else
        set_rundir(os.projectdir())
    end
    add_defines('PVW_DEFAULT_ASSET_ROOT="' .. assetRoot:gsub("\\", "/") .. '"')
    add_defines('PVW_DEFAULT_SHADER_LIBRARY="' .. shaderLibrary:gsub("\\", "/") .. '"')

    add_rules("pvw.cook_shaders", "linux.sdl.driver")

    add_files("src/**.cpp")

    -- The vrf package re-exports vri, glm, imgui and openxr according to the vrf_* options.
    add_packages("argparse", "vrf")
    if has_config("pvw_loader_fbx") then
        add_packages("openfbx")
        add_defines("PVW_ENABLE_FBX")
    end

    set_targetdir("$(builddir)/$(plat)/$(arch)/$(mode)/pvw")

    -- macOS: the OpenXR loader is a shared library. A bundled build carries it next to the binary,
    -- which finds it through @executable_path.
    if is_plat("macosx") and has_config("vrf_with_openxr") then
        add_packages("openxr")
        if bundled then
            add_rpathdirs("@executable_path")
            after_build(function (target)
                local openxr = target:pkg("openxr")
                assert(openxr, "the openxr package is unavailable")
                local loaders = os.files(path.join(openxr:installdir(), "lib", "libopenxr_loader*.dylib"))
                assert(#loaders > 0, "libopenxr_loader*.dylib not found in " .. openxr:installdir())
                for _, loader in ipairs(loaders) do
                    os.vcp(loader, target:targetdir())
                end
            end)
        end
    end
