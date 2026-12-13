/*
 * Entry point: parses the command line, resolves the asset paths and runs the application.
 */
#include "app.hpp"
#include "asset_paths.hpp"
#include "cli.hpp"
#include "render_settings.hpp"
#include <cstdio>

int main(int argc, char** argv)
{
    pvw::SessionOptions session;
    pvw::RenderSettings settings;
    if (!pvw::applyCli(argc, argv, session, settings))
    {
        return 1;
    }

    std::string pathError;
    if (!pvw::ConfigureAssetPaths(session.assetRoot, session.shaderLibrary, pathError))
    {
        std::fprintf(stderr, "[pvw] %s\n", pathError.c_str());
        return 1;
    }
    pvw::App app {std::move(session), std::move(settings)};
    return app.run();
}
