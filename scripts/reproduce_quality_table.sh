#!/usr/bin/env bash
# Full-image quality of the four warping methods at the first Sculpture viewpoint of
# supplementary Table 3 (the row "Ours" is also the full method of supplementary Table 2):
# lateral warping (left eye rendered, right eye synthesized), 3234 x 3826 per eye, 70 degree
# vertical field of view, 0.065 m eye separation, source widening s = 0.35, depth-aware pull-push
# inpainting, area lights off.
#
# Without arguments the script measures that viewpoint. For each method it saves the synthesized right eye, compares it
# with the directly rendered right eye, and writes results/quality_table.csv:
#   PSNR_dB   PSNR of the saved 8-bit images (display RGB), the measure used in the paper
#   SSIM, FLIP, Hole_px   reported by the application for the same frame; Hole_px is the number
#                         of pixels the method left to inpainting
#   Grid_cells_pct        mesh warping only: grid cells drawn, in percent of the cells of the grid
#                         with one vertex per source pixel
# After the four methods of the paper the table lists mesh warping with coarser grids: a regular
# grid with cells of 2, 4, 8 and 16 source pixels, and an adaptive grid whose largest cells have
# those sizes, divided by the depth range of a cell (Didyk et al. 2010) or by the collinearity of
# its pixels (Schollmeyer et al. 2017). The first row, "1:1 grid", is the mesh baseline of the
# paper.
# The images are kept in results/ as BMP files.
#
# For figures and web pages the script also writes
#   results/quality_table.json    the settings, the scores above, the scores over the hole region
#                                 and the file names of all images
#   results/intermediate/         per method: the forward-projected depth with holes in magenta,
#                                 the depth after scanline filling, where holes show their depth
#                                 guide, the depth each pixel is reconstructed with after the
#                                 outlier correction (none of the three for mesh warping, which
#                                 has no such stages), the warped image before inpainting, the
#                                 same with holes in magenta, the FLIP error map of the final
#                                 image, and its own hole mask
#   results/hole_mask.bmp         the hole region, red: the union of the pixels that the four
#                                 methods of the paper left to inpainting. As in the paper
#                                 (Sec. VII), every method is scored over this one region, so the
#                                 hole scores of different methods cover the same pixels; Hole_px
#                                 remains the count of the method's own holes. Hole SSIM averages
#                                 the SSIM map over the region, with windows that extend past it.
#
# --viewpoints all, or a comma-separated list of the ids below, renders further viewpoints for
# figures and web pages instead. Each one gets the same files in results/<id>/, and
# results/viewpoints.json lists them with their camera settings:
#   sculpture-a          the viewpoint above
#   teaser               Fig. 1, pose fitted to the published figure
#   bistro-pipeline      Fig. 2
#   bistro-balcony       far end of the near-field sequence of the supplementary video
#   bistro-balcony-near  near end of the same sequence
# The Bistro viewpoints need the Bistro scene and its environment map, which
# scripts/fetch_assets.sh --bistro installs. --bistro-scene and --env-map give their locations
# when they are elsewhere.
#
# --center adds center warping (Sec. V-B) for each viewpoint, in a center/ directory next to its
# other files: both eyes are synthesized from one view rendered at the head center, with the
# default alpha = 1.05 and z-offset 0.5 and without source widening, and each is compared with
# the same eye rendered directly. The camera of the viewpoint is the head center there, so the
# two eyes are not those of the lateral run.
#   center/center_view.bmp                 the center view, resampled to the eye resolution
#   center/ground_truth_<eye>.bmp          left and right eye rendered directly
#   center/<method>_<eye>.bmp              the synthesized eyes
#   center/intermediate/<method>_<eye>_*   the intermediate images of each
#   center/hole_mask_<eye>.bmp             the shared hole region of each eye
#   center/quality_table.json              scores per method and eye, and the settings
#
# Build first with scripts/build.sh and download the scenes with scripts/fetch_assets.sh.
# Requires python3 for the PSNR computation. This is the counterpart of
# reproduce_quality_table.ps1 and writes the same values.
set -euo pipefail

viewpoints=""
bistro_scene=""
env_map=""
center=false
while [ $# -gt 0 ]; do
    case "$1" in
        --viewpoints) viewpoints="$2"; shift 2 ;;
        --bistro-scene) bistro_scene="$2"; shift 2 ;;
        --env-map) env_map="$2"; shift 2 ;;
        --center) center=true; shift ;;
        *) echo "unknown argument '$1'" >&2; exit 1 ;;
    esac
done

root="$(cd "$(dirname "$0")/.." && pwd)"
# Paths in the batch file reach the application without the path translation of MSYS (Git Bash on
# Windows), so they are written in the form C:/... there.
if command -v cygpath >/dev/null 2>&1; then
    root="$(cygpath -m "$root")"
    [ -z "$bistro_scene" ] || bistro_scene="$(cygpath -m "$bistro_scene")"
    [ -z "$env_map" ] || env_map="$(cygpath -m "$env_map")"
fi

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

results_dir="$root/results"
mkdir -p "$results_dir"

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

# mask_count <mask>: the pixels of a hole mask written by pvw (red channel above 127).
mask_count() {
    "$python" - "$1" <<'PY'
import struct
import sys

with open(sys.argv[1], "rb") as file:
    data = file.read()
if data[:2] != b"BM":
    raise SystemExit(sys.argv[1] + " is not a BMP file")
offset, = struct.unpack_from("<I", data, 10)
width, height = struct.unpack_from("<ii", data, 18)
bits, compression = struct.unpack_from("<HI", data, 28)
if bits not in (24, 32) or compression not in (0, 3):
    raise SystemExit(sys.argv[1] + ": unsupported BMP encoding")
channels = bits // 8
stride = (width * channels + 3) & ~3
flag = bytes(1 if v > 127 else 0 for v in range(256))
count = 0
for y in range(abs(height)):
    row = data[offset + y * stride:offset + y * stride + width * channels]
    count += sum(row[2::channels].translate(flag))
print(count)
PY
}

# Viewpoints: id | label | scene | profile | width | height | fov | area lights | sky | position |
# yaw | pitch. Position, yaw and pitch are the values of --camera-pos, --camera-yaw and
# --camera-pitch; the first viewpoint is the spawn pose of the scene profile and is run without them.
table=(
    'sculpture-a|Sculpture, supplementary Table 3, viewpoint A|sponza|intel-sponza-tree|3234|3826|70|none|false|6.885 1.394 0.155|-165.8|-3.51'
    'teaser|Sponza, teaser (Fig. 1)|sponza|intel-sponza-tree|1600|1600|39.6|vr-sculpture|false|7.238 1.45 1.375|-143|-1.55'
    'bistro-pipeline|Bistro, pipeline (Fig. 2)|bistro|bistro|1600|1600|39.6|none|true|-1.9812 0.3047 0.8995|-19.332|1.404'
    'bistro-balcony|Bistro, balcony|bistro|bistro|1600|1600|60|none|true|-6.5 15.5 9.5|-45|0'
    'bistro-balcony-near|Bistro, balcony, near the railing|bistro|bistro|1600|1600|60|none|true|-5.85 15.5 8.85|-45|0'
)

eye_separation=0.065
widening=0.35

# The runs of one viewpoint are executed in one process (--batch), which loads the scene once and
# renders without a window (--headless). Each run renders 32 frames from a freshly attached mode,
# as a separate process would; the images are identical to those of separate processes.
# batch_reset <file>: starts a batch written to <file>.
batch_reset() {
    batch_file="$1"
    : >"$batch_file"
    batch_what=()
    batch_image=()
    batch_view=()
    batch_logs=()
}

# add_run <description> <image> <view> <logs> <arguments...>: adds a run. With an <image> the
# viewport panel whose label contains <view> is saved to it; its log is copied to each file of the
# space-separated list <logs>.
add_run() {
    local what="$1" image="$2" view="$3" logs="$4" word line=''
    shift 4
    if [ -n "$image" ]; then
        # An image left by an earlier run must not be mistaken for the result of this one.
        rm -f "$image"
        set -- "$@" --dump-view "$view" --dump-frame "$image"
    fi
    for word in "$@"; do
        case "$word" in
            *[[:space:]]*) line="$line \"$word\"" ;;
            *) line="$line $word" ;;
        esac
    done
    echo "${line# }" >>"$batch_file"
    batch_what+=("$what")
    batch_image+=("$image")
    batch_view+=("$view")
    batch_logs+=("$logs")
}

# add_union <output> <masks...>: adds a line that writes the union of hole masks to <output>.
add_union() {
    local word line='union'
    rm -f "$1"
    for word in "$@"; do
        case "$word" in
            *[[:space:]]*) line="$line \"$word\"" ;;
            *) line="$line $word" ;;
        esac
    done
    echo "$line" >>"$batch_file"
}

# run_batch <description>: executes the batch and copies the log of each run.
run_batch() {
    local log="$batch_file.log" i n part
    echo "running: $1 (${#batch_what[@]} runs in one process)"
    # The application logs to stderr.
    if ! "$exe" --headless --batch "$batch_file" >"$log" 2>&1; then
        tail -n 20 "$log" >&2
        echo "pvw failed for '$1'" >&2
        exit 1
    fi
    for i in "${!batch_what[@]}"; do
        n=$((i + 1))
        # The log of a run starts at its 'batch: run' line.
        part="$(awk -v n="$n" '/pvw: batch: run [0-9]+ of/ { split($0, a, "pvw: batch: run "); split(a[2], b, " "); r = b[1] + 0; next } r == n' "$log")"
        if [ -n "${batch_image[$i]}" ] && [ ! -f "${batch_image[$i]}" ]; then
            echo "pvw did not save ${batch_image[$i]}" >&2
            exit 1
        fi
        if printf '%s\n' "$part" | grep -q 'matched no panel'; then
            echo "pvw saved the window instead of the '${batch_view[$i]}' view for '${batch_what[$i]}'" >&2
            exit 1
        fi
        for file in ${batch_logs[$i]}; do printf '%s\n' "$part" >"$file"; done
    done
    rm -f "$batch_file" "$log"
}

names=('Mesh-based warping (1:1 grid)' '2x2 depth splatting' 'Iterative depth (single layer)' 'Ours')
keys=(mesh splat2x2 iterative ours)
methods=('--warp-method graphics'
         '--warp-method compute --splat-kernel corner2x2'
         '--warp-method iterative'
         '--warp-method compute')
# Mesh warping with coarser grids, by grid size in source pixels: the regular grid with cells of
# that size, then the adaptive grid whose largest cells have that size, with each of its two
# criteria. These rows follow the four methods of the paper.
for size in 2 4 8 16; do
    names+=("Mesh-based warping (1:$size grid)")
    keys+=("mesh_grid_$size")
    methods+=("--warp-method graphics --grid-size $size")
done
for size in 2 4 8 16; do
    names+=("Mesh-based warping (depth-range adaptive grid up to 1:$size)")
    keys+=("mesh_adaptive_$size")
    methods+=("--warp-method graphics --adaptive-grid --grid-size $size")
done
for size in 2 4 8 16; do
    names+=("Mesh-based warping (collinearity adaptive grid up to 1:$size)")
    keys+=("mesh_collinear_$size")
    methods+=("--warp-method graphics --adaptive-grid --adaptive-grid-criterion collinear --grid-size $size")
done

# grid_size <key> <cells of the 1:1 grid> <log>: grid size of a mesh warping run, from its log, as
# "<cells> <percent>": the cells drawn and their share of the grid with one vertex per source
# pixel. Prints nothing for the other methods. The 1:1 grid runs first; its count is the
# reference of the rows after it.
grid_size() {
    local log="$3"
    local size cells
    case "$1" in
        mesh | mesh_grid_*)
            size="$(sed -n 's/.*GraphicsWarpPass: grid \([0-9]*\)x\([0-9]*\).*/\1 \2/p' "$log" | tail -n 1)"
            [ -n "$size" ] || { echo "no grid size in the log of $1" >&2; exit 1; }
            cells="$(awk -v s="$size" 'BEGIN { split(s, a, " "); print (a[1] - 1) * (a[2] - 1) }')"
            if [ "$1" = mesh ]; then
                echo "$cells 100.00"
            else
                awk -v c="$cells" -v f="$2" 'BEGIN { printf "%d %.2f\n", c, 100 * c / f }'
            fi
            ;;
        mesh_adaptive_* | mesh_collinear_*)
            size="$(sed -n 's/.*adaptive grid \([0-9]*\) cells, \([0-9.]*\)% of.*/\1 \2/p' "$log" | tail -n 1)"
            [ -n "$size" ] || { echo "no adaptive grid size in the log of $1" >&2; exit 1; }
            echo "$size"
            ;;
    esac
}

# Intermediate images the application writes in the same run with --dump-intermediates. Mesh
# warping rasterizes the grid directly, so it has no forward depth projection and no depth filling.
views=(forward_depth filled_depth corrected_depth warped warped_holes flip_error hole_mask)

warp=(--warp-mode left-to-right --wider-reference "$widening")
measure=(--live-metrics-interval 5 --error-map)
pattern='quality: frame FLIP \([^ ]*\) SSIM \([^ ]*\) PSNR [^ ]* RMSE [^ ]* | hole FLIP \([^ ]*\) SSIM \([^ ]*\) PSNR \([^ ]*\) RMSE [^ ]* | holes \([0-9]*\) px'

center_alpha=1.05
center_z_offset=0.5

# settings_json <row> <indent> [<center view width> <center view height>]: the settings object of
# a viewpoint, of its center warping when the size of the center view is given.
settings_json() {
    local id label scene profile width height fov lights sky pos yaw pitch
    IFS='|' read -r id label scene profile width height fov lights sky pos yaw pitch <<<"$1"
    local in="$2"
    local mode='left-to-right' widen="$widening" extra=''
    if [ $# -ge 4 ]; then
        mode='center'
        widen=0
        extra=",
$in  \"center_alpha\": $center_alpha,
$in  \"center_z_offset\": $center_z_offset,
$in  \"center_view_width\": $3,
$in  \"center_view_height\": $4"
    fi
    cat <<JSON
{
$in  "scene": "$profile",
$in  "width": $width,
$in  "height": $height,
$in  "fov_y_deg": $fov,
$in  "eye_separation_m": $eye_separation,
$in  "source_widening": $widen,
$in  "warp": "$mode",
$in  "camera_pos": [${pos// /, }],
$in  "yaw": $yaw,
$in  "pitch": $pitch,
$in  "fov": $fov,
$in  "area_light_profile": "$lights",
$in  "sky": $sky$extra
$in}
JSON
}

# view_args <row> <position>: sets `common` to the arguments that select the scene, the camera and
# the image size of a viewpoint. A position, or any viewpoint but the first, passes the pose
# explicitly.
view_args() {
    local id label scene profile width height fov lights sky pos yaw pitch
    IFS='|' read -r id label scene profile width height fov lights sky pos yaw pitch <<<"$1"
    common=(--mode debug --sim --no-vsync
            --scene-profile "$profile" --area-light-profile "$lights"
            --render-width "$width" --render-height "$height" --camera-fov "$fov"
            --warp-offset "$eye_separation" --no-ssr --max-frames 32)
    if [ -n "$2" ] || [ "$id" != sculpture-a ]; then
        # shellcheck disable=SC2206  # the position is split into its three numbers on purpose
        common+=(--camera-pos ${2:-$pos} --camera-yaw "$yaw" --camera-pitch "$pitch")
    fi
    if [ "$scene" = bistro ]; then
        local model="${bistro_scene:-$root/assets/models/BistroOfficial/BistroExterior.fbx}"
        local map="${env_map:-$root/assets/textures/environment/citrus_orchard_puresky_4k.hdr}"
        [ -f "$model" ] || { echo "Bistro scene not found at $model (run fetch_assets with --bistro, or give the path with --bistro-scene)" >&2; exit 1; }
        [ -f "$map" ] || { echo "environment map not found at $map (run fetch_assets with --bistro, or give the path with --env-map)" >&2; exit 1; }
        if [ -n "$bistro_scene" ]; then common+=(--scene "$model"); fi
        common+=(--sky --env-map "$map")
    fi
}

# quality_values <log> <description>: the scores of the quality line of a log, as "<FLIP> <SSIM>
# <hole FLIP> <hole SSIM> <hole PSNR> <holes>".
quality_values() {
    local line values
    line="$(grep 'quality: frame FLIP' "$1" | tail -n 1 || true)"
    values="$(printf '%s\n' "$line" | sed -n "s/.*$pattern.*/\1 \2 \3 \4 \5 \6/p")"
    [ -n "$values" ] || { echo "no quality line in the log of '$2'" >&2; return 1; }
    echo "$values"
}

# add_methods <logs> <directory> <suffix> <intermediate directory> <panel> <mask> <description>
# <arguments...>: adds the runs of every method, which leave per method key the log of the run
# that produced its image as <logs>/<key>.log and the log with the scores over the shared hole
# region as <logs>/<key>.hole.log. The methods of the paper run first, each with its own mask; the
# union of their masks is written to <mask>. They are then scored once more over it, and the other
# methods over it directly.
add_methods() {
    local logs="$1" dir="$2" suffix="$3" mid="$4" panel="$5" mask="$6" what="$7"
    shift 7
    local i key masks=()
    mkdir -p "$logs"
    for i in 0 1 2 3; do
        key="${keys[$i]}"
        rm -f "$mid/${key}${suffix}_"*.bmp
        # shellcheck disable=SC2086  # the method arguments are split on purpose
        add_run "$what: ${names[$i]}" "$dir/${key}${suffix}.bmp" "$panel" "$logs/$key.log" "$@" ${methods[$i]} \
                --dump-intermediates "$mid/${key}${suffix}_"
        masks+=("$mid/${key}${suffix}_hole_mask.bmp")
    done
    add_union "$mask" "${masks[@]}"
    for i in "${!names[@]}"; do
        key="${keys[$i]}"
        if [ "$i" -lt 4 ]; then
            # shellcheck disable=SC2086
            add_run "$what: ${names[$i]}, shared hole region" '' "$panel" "$logs/$key.hole.log" "$@" ${methods[$i]} \
                    --hole-mask "$mask"
        else
            rm -f "$mid/${key}${suffix}_"*.bmp
            # shellcheck disable=SC2086
            add_run "$what: ${names[$i]}" "$dir/${key}${suffix}.bmp" "$panel" "$logs/$key.log $logs/$key.hole.log" \
                    "$@" ${methods[$i]} --hole-mask "$mask" --dump-intermediates "$mid/${key}${suffix}_"
        fi
    done
}

# paper_keys_json: the keys of the methods of the paper as a JSON array.
paper_keys_json() { printf '["%s", "%s", "%s", "%s"]' "${keys[0]}" "${keys[1]}" "${keys[2]}" "${keys[3]}"; }

# add_viewpoint <row> <directory>: adds the runs of the lateral setting of one viewpoint, the
# target eye rendered directly and synthesized with every method. write_viewpoint writes the
# table and the JSON file afterwards.
add_viewpoint() {
    local id="${1%%|*}" out_dir="$2"
    local common
    mkdir -p "$out_dir/intermediate"
    view_args "$1" ""
    add_run "$id: ground truth (right eye rendered directly)" "$out_dir/ground_truth.bmp" Right '' \
            "${common[@]}" --warp-mode none
    add_methods "$out_dir/.logs" "$out_dir" "" "$out_dir/intermediate" Right "$out_dir/hole_mask.bmp" "$id" \
                "${common[@]}" "${warp[@]}" "${measure[@]}"
}

# write_viewpoint <row> <directory>: writes the scores, the table and the JSON file of one
# viewpoint.
write_viewpoint() {
    local out_dir="$2"
    local truth="$out_dir/ground_truth.bmp"
    local logs="$out_dir/.logs" mask_px
    mask_px="$(mask_count "$out_dir/hole_mask.bmp")"

    local csv="$out_dir/quality_table.csv"
    local json="$out_dir/quality_table.json"
    echo '"Method","PSNR_dB","SSIM","FLIP","Hole_px","Grid_cells_pct"' >"$csv"
    # psnr_db is computed from the saved images; the hole_* scores are the application's figures
    # over the shared hole region, hole_px is the count of the method's own holes.
    {
        printf '{\n  "settings": '
        settings_json "$1" '  '
        printf '  ,\n  "ground_truth": "ground_truth.bmp",\n'
        printf '  "hole_region": {"image": "hole_mask.bmp", "px": %s, "methods": %s},\n  "methods": [\n' \
               "$mask_px" "$(paper_keys_json)"
    } >"$json"
    local i key image values flip ssim hole_flip hole_ssim hole_psnr holes score images count v file grid
    local full_cells=1
    for i in "${!names[@]}"; do
        key="${keys[$i]}"
        image="$out_dir/$key.bmp"
        values="$(quality_values "$logs/$key.log" "${names[$i]}")" || exit 1
        read -r flip ssim _ _ _ _ <<<"$values"
        values="$(quality_values "$logs/$key.hole.log" "${names[$i]}")" || exit 1
        read -r _ _ hole_flip hole_ssim hole_psnr _ <<<"$values"
        holes="$(mask_count "$out_dir/intermediate/${key}_hole_mask.bmp")"
        score="$(psnr "$image" "$truth")"
        grid="$(grid_size "$key" "$full_cells" "$logs/$key.log")"
        [ "$key" != mesh ] || full_cells="${grid% *}"
        echo "\"${names[$i]}\",\"$score\",\"$ssim\",\"$flip\",\"$holes\",\"${grid#* }\"" >>"$csv"
        [ -z "$grid" ] || grid="\"grid_cells\": ${grid% *}, \"grid_cells_percent\": ${grid#* }, "

        images="\"result\": \"$key.bmp\""
        count=0
        for v in "${views[@]}"; do
            file="intermediate/${key}_$v.bmp"
            [ -f "$out_dir/$file" ] || continue
            images="$images, \"$v\": \"$file\""
            count=$((count + 1))
        done
        [ "$count" -ge 3 ] || { echo "pvw did not save the intermediate images of '${names[$i]}'" >&2; exit 1; }

        [ "$i" -eq 0 ] || echo ',' >>"$json"
        printf '    {"key": "%s", "name": "%s", "psnr_db": %s, "ssim": %s, "flip": %s, "hole_px": %s, "hole_psnr_db": %s, "hole_ssim": %s, "hole_flip": %s, %s"images": {%s}}' \
               "$key" "${names[$i]}" "$score" "$ssim" "$flip" "$holes" "$hole_psnr" "$hole_ssim" "$hole_flip" "$grid" "$images" >>"$json"
    done
    printf '\n  ]\n}\n' >>"$json"
    rm -f "$logs"/*.log
    rmdir "$logs"

    column -s, -t "$csv" 2>/dev/null | tr -d '"' || cat "$csv"
    echo "wrote $csv"
    echo "wrote $json"
}

# add_center <row> <directory>: adds the runs of center warping of one viewpoint, written to
# <directory>/center by write_center.
add_center() {
    local id label scene profile width height fov lights sky pos yaw pitch
    IFS='|' read -r id label scene profile width height fov lights sky pos yaw pitch <<<"$1"
    local dir="$2/center"
    local common
    mkdir -p "$dir/intermediate" "$dir/.logs_left"

    # Without warping the camera is the left eye and the right eye is one eye separation to its
    # right. Moving it half a separation to the left of the head center gives the two eyes of
    # center warping. The camera's right vector is (-sin yaw, 0, cos yaw).
    local left_eye
    left_eye="$("$python" -c 'import math, sys
x, y, z, yaw, half = (float(v) for v in sys.argv[1:])
yaw = math.radians(yaw)
print("%.6f %.6f %.6f" % (x + math.sin(yaw) * half, y, z - math.cos(yaw) * half))' $pos "$yaw" "$("$python" -c "print($eye_separation / 2)")")"
    view_args "$1" "$left_eye"
    add_run "$id, center: left eye rendered directly" "$dir/ground_truth_left.bmp" Left '' "${common[@]}" --warp-mode none
    add_run "$id, center: right eye rendered directly" "$dir/ground_truth_right.bmp" Right '' "${common[@]}" --warp-mode none

    # The pose is passed explicitly for every run, also for the spawn viewpoint, so that the
    # directly rendered eyes and the center view share it exactly.
    view_args "$1" "$pos"
    local center_warp=(--warp-mode center --center-alpha "$center_alpha" --center-z-offset "$center_z_offset")
    # shellcheck disable=SC2086  # the method arguments are split on purpose
    add_run "$id, center: center view" "$dir/center_view.bmp" 'Center reference' "$dir/.logs_left/center_view.log" \
            "${common[@]}" "${center_warp[@]}" ${methods[3]}

    # Each eye has its own shared hole region, from the methods of the paper for that eye.
    local eye panel
    for eye in left right; do
        panel=Right
        [ "$eye" = right ] || panel=Left
        add_methods "$dir/.logs_$eye" "$dir" "_$eye" "$dir/intermediate" "$panel" "$dir/hole_mask_$eye.bmp" \
                    "$id, center, $eye eye" "${common[@]}" "${center_warp[@]}" "${measure[@]}" --center-eye "$eye"
    done
}

# write_center <row> <directory>: writes the scores and the JSON file of center warping of one
# viewpoint.
write_center() {
    local dir="$2/center"
    local size mask_left mask_right
    size="$(sed -n 's/.*center view \([0-9]*\) x \([0-9]*\).*/\1 \2/p' "$dir/.logs_left/center_view.log" | tail -n 1)"
    [ -n "$size" ] || { echo "no center view size in the log" >&2; exit 1; }
    mask_left="$(mask_count "$dir/hole_mask_left.bmp")"
    mask_right="$(mask_count "$dir/hole_mask_right.bmp")"

    local json="$dir/quality_table.json"
    {
        printf '{\n  "settings": '
        # shellcheck disable=SC2086  # width and height are two arguments
        settings_json "$1" '  ' $size
        printf '  ,\n  "center_view": "center_view.bmp",\n'
        printf '  "ground_truth": {"left": "ground_truth_left.bmp", "right": "ground_truth_right.bmp"},\n'
        printf '  "hole_region": {"left": {"image": "hole_mask_left.bmp", "px": %s}, "right": {"image": "hole_mask_right.bmp", "px": %s}, "methods": %s},\n  "methods": [\n' \
               "$mask_left" "$mask_right" "$(paper_keys_json)"
    } >"$json"
    local i key logs image values flip ssim hole_flip hole_ssim hole_psnr holes score images count v file grid eye
    local full_cells=1
    echo 'Method, eye: PSNR_dB, Hole_px'
    for i in "${!names[@]}"; do
        key="${keys[$i]}"
        [ "$i" -eq 0 ] || echo ',' >>"$json"
        printf '    {"key": "%s", "name": "%s", "eyes": {' "$key" "${names[$i]}" >>"$json"
        for eye in left right; do
            logs="$dir/.logs_$eye"
            image="$dir/${key}_$eye.bmp"
            values="$(quality_values "$logs/$key.log" "${names[$i]}, $eye eye")" || exit 1
            read -r flip ssim _ _ _ _ <<<"$values"
            values="$(quality_values "$logs/$key.hole.log" "${names[$i]}, $eye eye")" || exit 1
            read -r _ _ hole_flip hole_ssim hole_psnr _ <<<"$values"
            holes="$(mask_count "$dir/intermediate/${key}_${eye}_hole_mask.bmp")"
            score="$(psnr "$image" "$dir/ground_truth_$eye.bmp")"
            grid="$(grid_size "$key" "$full_cells" "$logs/$key.log")"
            [ "$key" != mesh ] || full_cells="${grid% *}"
            [ -z "$grid" ] || grid="\"grid_cells\": ${grid% *}, \"grid_cells_percent\": ${grid#* }, "
            echo "${names[$i]}, $eye: $score, $holes"

            images="\"result\": \"${key}_$eye.bmp\""
            count=0
            for v in "${views[@]}"; do
                file="intermediate/${key}_${eye}_$v.bmp"
                [ -f "$dir/$file" ] || continue
                images="$images, \"$v\": \"$file\""
                count=$((count + 1))
            done
            [ "$count" -ge 3 ] || { echo "pvw did not save the intermediate images of '${names[$i]}', $eye eye" >&2; exit 1; }

            [ "$eye" = left ] || printf ', ' >>"$json"
            printf '"%s": {"psnr_db": %s, "ssim": %s, "flip": %s, "hole_px": %s, "hole_psnr_db": %s, "hole_ssim": %s, "hole_flip": %s, %s"images": {%s}}' \
                   "$eye" "$score" "$ssim" "$flip" "$holes" "$hole_psnr" "$hole_ssim" "$hole_flip" "$grid" "$images" >>"$json"
        done
        printf '}}' >>"$json"
    done
    printf '\n  ]\n}\n' >>"$json"
    for eye in left right; do
        rm -f "$dir/.logs_$eye"/*.log
        rmdir "$dir/.logs_$eye"
    done
    echo "wrote $json"
}

# measure <row> <directory>: measures one viewpoint, with center warping when --center is given, in
# one process.
measure_viewpoint() {
    batch_reset "$2/batch.txt"
    add_viewpoint "$1" "$2"
    if "$center"; then add_center "$1" "$2"; fi
    run_batch "${1%%|*}"
    write_viewpoint "$1" "$2"
    if "$center"; then write_center "$1" "$2"; fi
}

if [ -z "$viewpoints" ]; then
    measure_viewpoint "${table[0]}" "$results_dir"
    exit 0
fi

IFS=',' read -r -a requested <<<"$viewpoints"
for id in "${requested[@]}"; do
    known=false
    for row in "${table[@]}"; do
        if [ "$id" = all ] || [ "$id" = "${row%%|*}" ]; then known=true; fi
    done
    "$known" || { echo "unknown viewpoint '$id'" >&2; exit 1; }
done

for row in "${table[@]}"; do
    id="${row%%|*}"
    case ",$viewpoints," in
        *",all,"* | *",$id,"*) measure_viewpoint "$row" "$results_dir/$id" ;;
    esac
done
# viewpoints.json lists every viewpoint that has been rendered, including those of earlier runs.
index="$results_dir/viewpoints.json"
first=true
echo '[' >"$index"
for row in "${table[@]}"; do
    IFS='|' read -r id label scene _ <<<"$row"
    [ -f "$results_dir/$id/quality_table.json" ] || continue
    "$first" || echo '  ,' >>"$index"
    first=false
    {
        printf '  {\n    "id": "%s",\n    "label": "%s",\n    "scene": "%s",\n    "dir": "%s",\n    "settings": ' "$id" "$label" "$scene" "$id"
        settings_json "$row" '    '
        # The center warping results of a viewpoint, when it has been rendered with --center.
        [ ! -f "$results_dir/$id/center/quality_table.json" ] || printf '    ,\n    "center": "%s/center"\n' "$id"
        printf '  }\n'
    } >>"$index"
done
echo ']' >>"$index"
echo "wrote $index"
