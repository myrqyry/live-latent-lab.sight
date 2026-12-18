# Micro Person Presence

The Linux Micro Person Presence filter checks the center of an OBS source for
a person using the TensorFlow Lite Micro CPU model. It passes the video
through unchanged. This is a binary presence signal, not tracking or
identification; a person outside the center crop can be missed.

This filter builds into the Sight module. It needs no service and makes
no downloads. To build it, provide a locally prepared, position-independent
TensorFlow Lite Micro archive and the matching
[TFLM checkout](https://github.com/tensorflow/tflite-micro/tree/c30ea54c20a5ca2c0ac5d43280c61ceef78e7fb0)
at revision `c30ea54c20a5ca2c0ac5d43280c61ceef78e7fb0`.
Set `SIGHT_ENABLE_MICRO_PRESENCE=ON`, `SIGHT_TFLM_ROOT` to that checkout,
and `SIGHT_TFLM_PIC_ARCHIVE` to the archive. CMake checks the exact model
digest and embeds the locally supplied model in this build. Source previews
do not include that archive, model, or a prebuilt module. Any distribution
of a custom build must separately account for TFLM, the model and their notices.

The read-only source procedure is
`sight_micro_presence_read_v1`. Pass `max_age_ms` in 1–500 ms. It
returns `available`, raw signed scores `person_raw` and `no_person_raw`,
`sequence`, and steady-clock `capture_ms`. Raw scores are not probabilities.
Disabling, hiding or detaching the filter invalidates old results.

For the real-libobs fixture check, prepare the upstream native x86-64 test
image objects in `gen/linux_x86_64_default_gcc` in the same checkout, then run:

```sh
tests/verify-micro-presence-obs.sh "$TFLM_ROOT" "$PIC_ARCHIVE" "$WORK_DIR"
```

It checks real person and no-person scores, stale result invalidation, and
pixel-identical passthrough in a disposable profile.
