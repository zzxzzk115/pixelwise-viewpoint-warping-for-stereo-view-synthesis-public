#!/usr/bin/env bash
# Downloads the scenes used in the paper (about 2.6 GB) from the release page of this repository,
# verifies their SHA-256 checksums and extracts them to assets/models/. The downloaded archives
# are deleted afterwards; an interrupted download resumes with the archives already verified.
#
# The scenes are adaptations of third-party assets, exported from Blender as glTF 2.0. Each
# extracted directory contains the license of the original:
#   Intel_Sponza, Intel_Sponza_Tree   Intel Sample Library (F. Meinl, A. Kaplanyan), CC BY 4.0
#   Ehrengrab_Johannes_Benk           noe-3d.at, CC0 1.0
#
# --from <dir> takes the archives from a local directory instead of downloading them.
#
# --bistro also downloads the scene of the Bistro views (0.6 GB) and its environment map from the
# same release, both unmodified:
#   BistroOfficial                Amazon Lumberyard Bistro v5.2 (ORCA), exterior scene, CC BY 4.0
#   citrus_orchard_puresky_4k.hdr Poly Haven, CC0 1.0, to assets/textures/environment/
# Requires curl, sha256sum or shasum, and unzip or python3.
set -euo pipefail

from=""
bistro=false
while [ $# -gt 0 ]; do
    case "$1" in
        --from)
            [ -n "${2:-}" ] || { echo "--from requires a directory" >&2; exit 1; }
            from="$(cd "$2" && pwd)"
            shift 2
            ;;
        --bistro) bistro=true; shift ;;
        *) echo "unknown argument '$1'" >&2; exit 1 ;;
    esac
done

base_url='https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public/releases/download/assets-v1'
archives=(
    'Intel_Sponza_scene.zip      f1277a6e32d3a516042719afc76b0b028d36f9381af1c346276ed87e270a8a76'
    'Intel_Sponza_textures_1.zip 1f434bb3403e3c59fd946668b5c88805c378eb5dad1d38a91a065d3ecc5213c4'
    'Intel_Sponza_textures_2.zip 8b4f5eb998d01527ced3bdc524fc67b896671bebd4bdddac4272a5bfefb4b78b'
    'Intel_Sponza_Tree.zip       926b7c9d1705437366b6e451e4fadbe4f556813a7f56d408c8ac75781b137d13'
    'Ehrengrab_Johannes_Benk.zip 75a19e2e74f3024e159b28a0b780c22f86675a66432eef2293c60338c01f36d0'
)

scene_files=(Intel_Sponza/scene.gltf Intel_Sponza_Tree/scene.gltf Ehrengrab_Johannes_Benk/scene.gltf)
if "$bistro"; then
    archives+=('BistroOfficial.zip 9a9c4206659401872b5583fec93b6928a79d6cbd016f4e63310c23dff330607f')
    scene_files+=(BistroOfficial/BistroExterior.fbx)
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
models="$root/assets/models"
download="${from:-$models/.download}"
mkdir -p "$models" "$download"

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

verified() {
    [ -f "$1" ] && [ "$(sha256 "$1")" = "$2" ]
}

extract() {
    if command -v unzip >/dev/null 2>&1; then
        unzip -q -o "$1" -d "$2"
    else
        python3 -m zipfile -e "$1" "$2"
    fi
}

for entry in "${archives[@]}"; do
    read -r name sum <<<"$entry"
    file="$download/$name"
    if ! verified "$file" "$sum"; then
        if [ -n "$from" ]; then
            echo "$name is missing from $from or does not match its checksum" >&2
            exit 1
        fi
        echo "downloading $name"
        curl --fail --location --retry 3 --output "$file" "$base_url/$name"
        verified "$file" "$sum" || { echo "$name does not match its checksum" >&2; exit 1; }
    fi
    echo "extracting $name"
    extract "$file" "$models"
done

if "$bistro"; then
    map_name='citrus_orchard_puresky_4k.hdr'
    map_sum='633637d9b6517c6f47eaca1a3b03bc2e958a984cc6cd0044f58336a741ee48b6'
    map_dir="$root/assets/textures/environment"
    if ! verified "$map_dir/$map_name" "$map_sum"; then
        mkdir -p "$map_dir"
        if [ -n "$from" ]; then
            cp "$from/$map_name" "$map_dir/$map_name"
        else
            echo "downloading $map_name"
            curl --fail --location --retry 3 --output "$map_dir/$map_name" "$base_url/$map_name"
        fi
        verified "$map_dir/$map_name" "$map_sum" || { echo "$map_name does not match its checksum" >&2; exit 1; }
    fi
fi

[ -n "$from" ] || rm -rf "$download"

for file in "${scene_files[@]}"; do
    [ -f "$models/$file" ] || { echo "$file is missing after extraction" >&2; exit 1; }
done
echo "scenes are in $models"

