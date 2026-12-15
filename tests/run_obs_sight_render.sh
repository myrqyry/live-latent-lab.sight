#!/usr/bin/env bash
# Run a *real* OBS graphics cycle and reject errors even if the frame changes.
set -euo pipefail
log="$(mktemp)"
config=""
if [[ -z "${SIGHT_SMOKE_MODULE_CONFIG_ROOT:-}" ]]; then
    config="$(mktemp -d)"
    mkdir -p "$config/plugin_config"
    export SIGHT_SMOKE_MODULE_CONFIG_ROOT="$config/plugin_config"
fi
cleanup(){ rm -f "$log"; if [[ -n "$config" ]]; then rm -rf -- "$config"; fi; }
trap cleanup EXIT
status=0
xvfb-run -a -s '-screen 0 1280x720x24' "$@" > "$log" 2>&1 || status=$?
cat "$log"
if [[ "${SIGHT_SD_FEEDBACK_GUIDE:-}" == edge_mix ]] &&
    ! grep -Eq 'SIGHT_SD_EDGE_MIX .*mix=0.60 radius=3' "$log"; then
    echo 'FAIL: composite guide did not run' >&2; exit 1
fi
if [[ -n "${SIGHT_SD_FEEDBACK_LORA1:-}" && -n "${SIGHT_SD_FEEDBACK_LORA2:-}" ]]; then
    if [[ "$(grep -Fc 'SIGHT_SD_GENERATOR_CONTEXT_READY' "$log")" != 1 ]] ||
       ! grep -Eq 'SIGHT_SD_RUNTIME_LORA .*count=2 weight1=0.70 weight2=0.60' "$log" ||
       ! grep -Eq 'SIGHT_SD_RUNTIME_LORA .*count=2 weight1=0.25 weight2=0.60' "$log"; then
        echo 'FAIL: live LoRA edit did not reach a single retained context' >&2; exit 1
    fi
fi
if grep -Eq 'No vertex shader specified|missing vertex shader|Error compiling shader|effect_setval_inline: invalid param|device_draw [(]GL[)] failed|obs_source_draw: no active effect|Actual ONNX frame inference failed|Actual subject mask inference failed|Actual model inference failed|[[]Sight/Tasks[]] Real tracking failed|[[]Sight/Tasks[]] Tracker load failed|[[]Sight/Depth[]] Inference failed|[[]SegProcessor[]] Infer failed|BroadcastIterator::Append|[[]Enhance[]] Process failed' "$log"; then
    echo 'FAIL: OBS graphics or ONNX reported a real inference/draw error' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_SEMANTIC_MODEL:-}" && -z "${SIGHT_SMOKE_SEMANTIC_EXPECT_SLATE:-}" ]] &&
    ! grep -Eq 'SIGHT_SEMANTIC_REAL_V1 regions=[1-9][0-9]*' "$log"; then
    echo 'FAIL: real semantic detector did not produce positive regions' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_DEPTH_REJECT_STALE:-}" ]] &&
    ! grep -Fq '[Sight/Depth] Change-aware history blending active' "$log"; then
    echo 'FAIL: Depth change-aware blending branch never executed' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_DEPTH_VERIFY_EXPIRY:-}" ]] &&
    ! grep -Fq 'Last depth result expired; passing through source until inference recovers' "$log"; then
    echo 'FAIL: native Depth Camera never expired its old output' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_DEPTH_VERIFY_RESIZE:-}" ]] &&
    ! grep -Fq 'Source geometry changed to' "$log"; then
    echo 'FAIL: native Depth Camera never invalidated source geometry' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_EXPECT_RTMW_BACKEND:-}" ]] &&
   ! grep -Fq "RTMW_DETECTOR_BACKEND_20261118_Y927 detector=${SIGHT_SMOKE_EXPECT_RTMW_BACKEND} compiled=2" "$log"; then
    echo "FAIL: expected real persistent YOLOX+RTMW GPU backend" >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_EXPECT_TASK:-}" ]] && ! grep -Fq     "First real ${SIGHT_SMOKE_EXPECT_TASK} tracking output:" "$log"; then
    echo "FAIL: no real MediaPipe Tasks tracking output for ${SIGHT_SMOKE_EXPECT_TASK}" >&2
    exit 1
fi
if [[ "${SIGHT_SMOKE_EFFECT:-}" == "lll.sight.value_router_filter" ]] &&
    ! grep -Fq 'First numeric effect update:' "$log"; then
    echo "FAIL: no real effect property updated by value router" >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_ROUTER_GATE:-}" ]] &&
    ! grep -Fq 'SIGHT_AR_THRESHOLD_GATE_20261118_G419' "$log"; then
    echo 'FAIL: threshold gate identity marker absent' >&2
    exit 1
fi
if [[ "${SIGHT_SMOKE_EFFECT:-}" == "lll.sight.tracking_receiver_filter" ]]; then
    if [[ -n "${SIGHT_SMOKE_MATTE_FRAME:-}" ]]; then
        grep -Eq "SIGHT_MATTE_FRAME_REAL .*PASS=1" "$log"
    elif [[ -n "${SIGHT_SMOKE_FRAME_ASPECT:-}" ]]; then
        grep -Fq "SIGHT_FRAME_ASPECT_RESTORE PASS=1" "$log"
    elif [[ -n "${SIGHT_SMOKE_AUTO_FRAME:-}" ]]; then
        grep -Eq 'SIGHT_AUTO_FRAME_PIXELS .*PASS=1' "$log"
        grep -Fq 'SIGHT_AUTO_FRAME_LOSS exact_dry=1' "$log"
        grep -Fq 'SIGHT_AUTO_FRAME_CONTROLS PASS=1' "$log"
        grep -Fq 'SIGHT_AUTO_FRAME_IDENTITY tracking=1 foreign_dry=1 status_ui=1' "$log"
        grep -Eq 'SIGHT_AUTO_FRAME_AREA .*PASS=1' "$log"
        if [[ -n "${SIGHT_SMOKE_TRACKED_ASPECT:-}" ]]; then
            grep -Eq 'SIGHT_FRAME_ASPECT_FOREIGN_FIT .*PASS=1' "$log"
            grep -Eq 'SIGHT_TRACKED_ASPECT .*restored=1 PASS=1' "$log"
        fi
    elif ! grep -Fq 'First shared tracking signal' "$log"; then
        echo "FAIL: no cross-instance tracking signal consumed" >&2
        exit 1
    fi
fi
if { [[ -n "${SIGHT_SMOKE_HOLISTIC_OVERLAY:-}" ]] ||
       [[ -n "${SIGHT_SMOKE_HOLISTIC_LIVE_TOGGLE:-}" ]]; } &&
    ! grep -Fq 'SIGHT_HOLISTIC_GPU_OVERLAY_20261112_J728' "$log"; then
    echo 'FAIL: verified Holistic GPU overlay renderer never ran' >&2
    exit 1
fi
if { [[ -n "${SIGHT_SMOKE_HOLISTIC_PERSON_MASK:-}" ]] ||
       [[ -n "${SIGHT_SMOKE_HOLISTIC_MASK_TOGGLE:-}" ]]; } &&
    ! grep -Fq 'SIGHT_HOLISTIC_PERSON_MASK_20261113_R862' "$log"; then
    echo 'FAIL: native Holistic person mask never reached overlay stability' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_HOLISTIC_TRIPLE:-}" ]] &&
    ! grep -Fq 'SIGHT_HOLISTIC_NATIVE_V1_20261112_H153' "$log"; then
    echo 'FAIL: correct Holistic producer module identity never appeared' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_PERCEPTUAL_TRACKING:-}" ]]; then
    grep -Fq 'SIGHT_TRACKING_DEDUP_POLICY perceptual=1' "$log" || exit 1
fi
if ! grep -Fq 'ACTIVE_SKETCH_CUTOUT_DEPTH_TASKS_SIGNALS_HAND_TOUCH_EVENTS_20261010' "$log"; then
    echo 'FAIL: plugin identity marker absent (wrong binary loaded)' >&2
    exit 1
fi
case "${SIGHT_SMOKE_EXPECT_ONNX_DEVICE:-}" in
    cuda) grep -Fq 'SIGHT_ONNX_CUDA_4BE7: CUDA session ready' "$log" || exit 1 ;;
    cpu) grep -Fq '[Sight/ONNX] CPU session ready' "$log" &&
         ! grep -Fq 'SIGHT_ONNX_CUDA_4BE7: CUDA session ready' "$log" || exit 1 ;;
esac
if [[ -n "${SIGHT_SMOKE_REFINE_EDGES:-}" ]] &&
    ! grep -Fq 'SIGHT_EDGE_MATTE_REFINEMENT_20261117' "$log"; then
    echo 'FAIL: real Subject Cutout refinement branch never executed' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_MATTE_CONTROLS:-}" ]] &&
    { ! grep -Fq 'SIGHT_MATTE_CALIBRATION_20261117' "$log" ||
      ! grep -Fq 'SIGHT_MATTE_HISTORY_20261117' "$log" ||
      ! grep -Fq 'SIGHT_MATTE_LIVE_VIEWS=1' "$log"; }; then
    echo 'FAIL: real matte controls/history/views not exercised' >&2
    exit 1
fi
# A Sight-only instance skips native models. An explicit switch back to
# native tracking initializes the original runner on demand.
if [[ -v SIGHT_SMOKE_HYPERSHADER_MODULE ]]; then
    if [[ -v SIGHT_SMOKE_TEST_NATIVE_SWITCH ]]; then
        if ! grep -Fq '[HyperShader] MediaPipe Runner initialized' "$log"; then
            echo 'FAIL: switching back to native tracking did not initialize MediaPipe' >&2
            exit 1
        fi
    elif grep -Fq '[HyperShader] MediaPipe Runner initialized' "$log"; then
        echo 'FAIL: Sight-shared HyperShader instance redundantly loaded its own MediaPipe models' >&2
        exit 1
    fi
fi
if [[ -n "${SIGHT_SMOKE_EXPECT_CUDA_WARP:-}" ]] &&
    ! grep -Eq "SIGHT_CUDA_WARP_SMOKE expected=${SIGHT_SMOKE_EXPECT_CUDA_WARP} runs=[0-9]+ pass=1" "$log"; then
    echo 'FAIL: expected CUDA warp selection was not exercised' >&2
    exit 1
fi
if [[ -n "${SIGHT_SMOKE_EXPECT_WARP_GRAPH:-}" ]] &&
    ! grep -Eq "SIGHT_WARP_GRAPH_SMOKE expected=${SIGHT_SMOKE_EXPECT_WARP_GRAPH} replays=[0-9]+ pass=1" "$log"; then
    echo 'FAIL: expected CUDA graph selection was not exercised' >&2
    exit 1
fi
exit "$status"
