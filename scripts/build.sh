#!/usr/bin/env bash
# Configures and builds the renderer in release mode. xmake downloads and builds every library
# dependency on the first run. Requirements (see docs/BUILD.md): a C++23 compiler (GCC or Clang),
# the development packages of the windowing system, a Vulkan driver, and xmake.
set -euo pipefail

command -v xmake >/dev/null 2>&1 || { echo "xmake was not found on PATH. See https://xmake.io" >&2; exit 1; }

cd "$(dirname "$0")/.."
xmake f -m release -y
xmake build -y pvw
