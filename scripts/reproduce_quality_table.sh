#!/usr/bin/env bash
# Full-image quality of the four warping methods at the first Sculpture viewpoint of
# supplementary Table 3 (the row "Ours" is also the full method of supplementary Table 2):
# lateral warping (left eye rendered, right eye synthesized), 3234 x 3826 per eye, 70 degree
# vertical field of view, 0.065 m eye separation, source widening s = 0.35, depth-aware pull-push
# inpainting, area lights off.
#
# The script takes no arguments. For each method it saves the synthesized right eye, compares it
# with the directly rendered right eye, and writes results/quality_table.csv:
#   PSNR_dB   PSNR of the saved 8-bit images (display RGB), the measure used in the paper
#   SSIM, FLIP, Hole_px   reported by the application for the same frame; Hole_px is the number
#                         of pixels the method left to inpainting
# The images are kept in results/ as BMP files.
#
# Build first with scripts/build.sh and download the scenes with scripts/fetch_assets.sh.
# Requires python3 for the PSNR computation. This is the counterpart of
# reproduce_quality_table.ps1 and writes the same values.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"

exe=""
for candidate in "$root"/build/*/*/release/pvw/pvw "$root"/build/*/*/release/pvw/pvw.exe; do
    if [ -f "$candidate" ]; then
        exe="$candidate"
        break
    fi
done
[ -n "$exe" ] || { echo "pvw not found under $root/build. Run scripts/build.sh first." >&2; exit 1; }

python=""
for candidate in python3 python; do
    if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 6))' >/dev/null 2>&1; then
        python="$candidate"
        break
    fi
done
[ -n "$python" ] || { echo "python3 was not found on PATH" >&2; exit 1; }

out_dir="$root/results"
mkdir -p "$out_dir"

# PSNR over the three color channels of two uncompressed 24- or 32-bit BMP images, peak value 255.
psnr() {
    "$python" - "$1" "$2" <<'PY'
import math
import operator
import struct
import sys


def load(path):
    with open(path, "rb") as file:
        data = file.read()
    if data[:2] != b"BM":
        raise SystemExit(path + " is not a BMP file")
    offset, = struct.unpack_from("<I", data, 10)
    width, height = struct.unpack_from("<ii", data, 18)
    bits, compression = struct.unpack_from("<HI", data, 28)
    if bits not in (24, 32) or compression not in (0, 3):
        raise SystemExit(path + ": unsupported BMP encoding")
    channels = bits // 8
    stride = (width * channels + 3) & ~3
    rows = abs(height)
    return width, rows, channels, stride, memoryview(data)[offset:offset + stride * rows]


wa, ha, ca, sa, a = load(sys.argv[1])
wb, hb, cb, sb, b = load(sys.argv[2])
if (wa, ha, ca) != (wb, hb, cb):
    raise SystemExit("image sizes differ")

# SQUARE[d] is d * d for a difference d in [-255, 255]; negative d indexes from the end.
SQUARE = [d * d for d in range(256)] + [d * d for d in range(255, 0, -1)]
total = 0
for y in range(ha):
    row_a = a[y * sa:y * sa + wa * ca]
    row_b = b[y * sb:y * sb + wb * cb]
    for channel in range(3):
        total += sum(map(SQUARE.__getitem__, map(operator.sub, row_a[channel::ca], row_b[channel::cb])))
mse = total / (wa * ha * 3.0)
print("%.3f" % (10.0 * math.log10(255.0 * 255.0 / mse)))
PY
}

common=(--mode debug --sim --no-vsync
        --scene-profile intel-sponza-tree --area-light-profile none
        --render-width 3234 --render-height 3826 --camera-fov 70
        --warp-offset 0.065 --no-ssr
        --max-frames 32 --dump-view Right)

log="$out_dir/.pvw.log"

# run_pvw <description> <image> <arguments...>: runs the application and leaves its output in $log.
run_pvw() {
    local what="$1" image="$2"
    shift 2
    echo "running: $what"
    # An image left by an earlier run must not be mistaken for the result of this one.
    rm -f "$image"
    # The application logs to stderr.
    if ! "$exe" "${common[@]}" "$@" --dump-frame "$image" >"$log" 2>&1; then
        echo "pvw failed for '$what'" >&2
        exit 1
    fi
    [ -f "$image" ] || { echo "pvw did not save $image" >&2; exit 1; }
    if grep -q 'matched no panel' "$log"; then
        echo "pvw saved the window instead of the right-eye view for '$what'" >&2
        exit 1
    fi
}

truth="$out_dir/ground_truth.bmp"
run_pvw 'ground truth (right eye rendered directly)' "$truth" --warp-mode none

names=('Mesh-based warping' '2x2 depth splatting' 'Iterative depth (single layer)' 'Ours')
files=(mesh.bmp splat2x2.bmp iterative.bmp ours.bmp)
methods=('--warp-method graphics'
         '--warp-method compute --splat-kernel corner2x2'
         '--warp-method iterative'
         '--warp-method compute')

pattern='quality: frame FLIP \([^ ]*\) SSIM \([^ ]*\) PSNR [^ ]* RMSE [^ ]* | hole .* holes \([0-9]*\) px'

csv="$out_dir/quality_table.csv"
echo '"Method","PSNR_dB","SSIM","FLIP","Hole_px"' >"$csv"
for i in "${!names[@]}"; do
    image="$out_dir/${files[$i]}"
    # shellcheck disable=SC2086  # the method arguments are split on purpose
    run_pvw "${names[$i]}" "$image" --warp-mode left-to-right --wider-reference 0.35 \
            --live-metrics-interval 5 --error-map ${methods[$i]}
    line="$(grep 'quality: frame FLIP' "$log" | tail -n 1 || true)"
    values="$(printf '%s\n' "$line" | sed -n "s/.*$pattern.*/\1 \2 \3/p")"
    [ -n "$values" ] || { echo "no quality line in the log of '${names[$i]}'" >&2; exit 1; }
    read -r flip ssim holes <<<"$values"
    echo "\"${names[$i]}\",\"$(psnr "$image" "$truth")\",\"$ssim\",\"$flip\",\"$holes\"" >>"$csv"
done
rm -f "$log"

column -s, -t "$csv" 2>/dev/null | tr -d '"' || cat "$csv"
echo "wrote $csv"
