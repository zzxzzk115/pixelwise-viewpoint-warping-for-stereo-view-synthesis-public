-- Root build script: project settings, build options, shared rules and package requirements.
set_project("Pixel-wise viewpoint warping for stereo view synthesis")

set_version("0.1.0")

set_languages("cxx23")

set_policy("platform.longpaths", true)

option("wayland")
    set_default(false)
    set_showmenu(true)
    set_description("Enable Wayland support")
    on_check(function (option)
        option:enable(is_plat("linux"))
    end)
option_end()

option("pvw_asset_root")
    set_default("")
    set_showmenu(true)
    set_description("Assets directory containing models/ and textures/ (default: assets/ in the project)")
option_end()
option("pvw_bundle_assets")
    set_default(false)
    set_showmenu(true)
    set_description("Copy the shader library, camera tracks and textures next to the binary for a standalone distribution")
option_end()

-- Copies the files matched by a target's asset_files values into its output directory.
rule("copy_assets")
    after_build(function (target)

        local function copy_if_newer(src, dst)
            if os.isfile(dst) and os.mtime(src) <= os.mtime(dst) then
                return false
            end
            local dir = path.directory(dst)
            if not os.exists(dir) then
                os.mkdir(dir)
            end
            os.cp(src, dst)
            return true
        end

        local asset_files = target:values("asset_files")
        if not asset_files then
            return
        end

        local projectdir = os.projectdir()
        local targetdir  = target:targetdir()

        for _, pattern in ipairs(asset_files) do
            for _, file in ipairs(os.files(pattern)) do
                local relpath = path.relative(file, projectdir)
                local dst = path.join(targetdir, relpath)

                if copy_if_newer(file, dst) then
                    print("Copying asset:", relpath)
                end
            end
        end
    end)
rule_end()

-- Selects the SDL video driver on Linux before a target runs.
rule("linux.sdl.driver")
    before_run(function (target)
        if is_plat("linux") then
            if has_config("wayland") then
                os.setenv("SDL_VIDEODRIVER", "wayland")
            else
                os.setenv("SDL_VIDEODRIVER", "x11")
            end
        end
    end)
rule_end()

-- Writes .clangd for the host platform. The compilation database is in .vscode/ and lists only
-- source files; clangd derives the command of a header from a source file and drops the language
-- standard while doing so, so the standard is added again in the syntax of the host compiler.
rule("clangd.config")
    on_config(function (target)
        local std = is_host("windows") and "/std:c++latest" or "-std=c++23"
        io.writefile(path.join(os.projectdir(), ".clangd"),
                     "CompileFlags:\n  CompilationDatabase: .vscode\n  Add: ['" .. std .. "']\n")
    end)
rule_end()

add_rules("mode.debug", "mode.release")
-- Release builds keep full optimization and also emit debug symbols.
if is_mode("release") then
    set_symbols("debug")
end
add_rules("plugin.vsxmake.autoupdate")
add_rules("plugin.compile_commands.autoupdate", {outputdir = ".vscode", lsp = "clangd"})
add_rules("clangd.config")

-- Additional package repository used by the requirements below.
add_repositories("my-xmake-repo https://github.com/zzxzzk115/xmake-repo.git backup")

-- Windows: packages and targets link the static runtime (MT, or MTd in debug).
if is_plat("windows") then
    add_requireconfs("**", {configs = {runtimes = is_mode("debug") and "MTd" or "MT"}})
    if is_mode("debug") then
        set_runtimes("MTd")
    else
        set_runtimes("MT")
    end
end

-- Options forwarded to the vrf framework package: {option suffix, package config, default}.
local vrf_options = {
    {"with_openxr", "openxr", true}, {"with_imgui", "imgui", true},
    {"with_tracy", "tracy", false},
    {"window_sdl3", "sdl3", true}, {"window_glfw", "glfw", false},
    {"loader_ktx2", "ktx2", false}, {"loader_draco", "draco", false},
    {"bake_bc7", "bake_bc7", true}, {"bake_bc7_simd", "bake_bc7_simd", true},
    {"backend_vulkan", "vulkan", true}, {"backend_d3d12", "d3d12", false},
    {"backend_metal", "metal", false}, {"backend_gl", "gl", false},
    {"backend_wgpu", "wgpu", false},
}
local vrf_configs = {}
for _, entry in ipairs(vrf_options) do
    local name = "vrf_" .. entry[1]
    option(name)
        set_default(entry[3])
        set_showmenu(true)
        set_description("vrf package: " .. entry[2])
    option_end()
    vrf_configs[entry[2]] = has_config(name)
end
-- macOS uses the Metal backend instead of Vulkan; OpenXR binds it through XR_KHR_metal_enable.
-- The platform is not known yet when option defaults are evaluated, so the values are set here.
if is_plat("macosx") then
    vrf_configs.vulkan = false
    vrf_configs.metal  = true
end
-- vrf::net downloads a missing scene at run time (source/app/src/asset_fetch.cpp).
vrf_configs.download = true
-- macOS: libcurl is the system's /usr/lib/libcurl, which brings its own TLS. Without this the
-- libcurl package (8.15 and newer) adds an OpenSSL 3 dependency, which xmake takes from Homebrew,
-- and the binary would then load libssl from /opt/homebrew, which other Macs do not have.
if is_plat("macosx") then
    add_requireconfs("vrf.libcurl", {configs = {openssl = false, openssl3 = false}})
end
add_requires("vrf v0.1.6", {configs = vrf_configs})
-- On macOS vrf links the OpenXR loader as a shared library. The same package is required here so
-- that a bundled build can copy the loader next to the binary (source/app/xmake.lua).
if is_plat("macosx") and vrf_configs.openxr then
    add_requires("openxr", {configs = {shared = true}})
end
-- OpenFBX loads the ORCA Bistro FBX scene (source/app/src/fbx_loader.cpp).
option("pvw_loader_fbx")
    set_default(not is_plat("wasm"))
    set_showmenu(true)
    set_description("Load official ORCA Bistro FBX assets")
option_end()
if has_config("pvw_loader_fbx") then
    add_requires("openfbx v0.9")
end

includes("source")
