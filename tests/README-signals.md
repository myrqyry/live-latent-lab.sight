# Sight Tracking Signal Bus

## Contract

A MediaPipe Tasks Face/Body/Hand filter is a producer, not the owner of every
effect using its output. The producer publishes an immutable snapshot after
each actual inference to a named channel, defaulting to `face`, `body` or `hand`.

Each snapshot contains:
- 478 face, 33 pose, or up to two sets of 21 hand landmarks;
- optional face expression blendshapes and facial transformation matrix;
- optional hand gesture class/score, handedness and pinch amount per hand;
- model kind, producer input dimensions, monotonic revision and timestamp;
- explicit empty subject landmarks if inference succeeds without a detection.

The `lll.sight Tracking Signal Receiver` is a separate OBS filter. It can
draw the latest body/face/hand landmarks from a specified channel without
opening a model or running inference. The producer's visual overlay can
be disabled independently. GPU compositing still preserves native-resolution
source colors.

The **bus is internal to a single Sight plugin inside one OBS process**.
It is not an OBS WebSocket API or cross-process service. External plugins can
now request a **read-only versioned snapshot** through the receiver's native
libobs procedure handler (described below). The receiver itself still only
draws landmark overlays; other consumers, including HyperShaderFX, decide
which fields to visualize.

## Interoperability: read-only OBS snapshot procedure (v1)

Create a **private** source of type \`lll.sight.tracking_receiver_filter\` after
Sight registers its source type. Obtain \`obs_source_get_proc_handler(reader)\`
and call \`sight_tracking_read_v1\` with:

- \`channel\` (string): publisher's named channel (\`face\`, \`body\`, \`hand\`
  by default).
- \`max_age_ms\` (int): 1–5000 ms; readers should usually use 750 ms.
- \`snapshot\` (pointer): caller-owned \`sight_snapshot_v1\`, initialized with
  \`abi_version=1\` and \`struct_size=sizeof(sight_snapshot_v1)\`.
- \`available\` (output bool): whether the requested immutable snapshot is
  fresh and copied successfully.

The fixed C struct is in \`src/core/sight_snapshot_v1.h\`. This has no C++
type/runtime dependency between modules: it includes the kind (1=face,
2=body, 3=hand), up to 478 normalized image-space points, up to two 21-point
hands, their pinch/gesture score/labels, up to 64 face blendshape scores,
optional 4×4 head transform, source dimensions and revision. Consumers must
copy the exact v1 header and check its version and size before reading.

Missing, expired and unsupported results are **not** silently reused.
A fresh no-detection result is available with a zero landmark count; a missing
or expired result has \`available=false\`. When a channel or publisher
disappears, consumers must clear their old textures or parameters rather
than keep the last result. The source is private to the consumer and should
be released when the consumer is destroyed. Sight's producing filter remains
the only task/model owner. An OBS filter is not a network protocol or an
unrestricted cross-plugin memory API.


## Lifetime and concurrency

- Multiple consumers may read snapshots independently.
- A channel has one owner; another producer must use another channel.
- Publisher IDs prevent an unrelated filter from withdrawing someone else's
  data. Deletion and changed model/resolution remove stale snapshots.
- The receiver defaults to 750 ms expiry (configurable 100-5000 ms), so a
  frozen producer cannot leave stale points permanently attached.
- A successful no-subject inference clears receiver overlays immediately.
- The producer uses its existing frame cadence and temporal smoothing; the
  receiver adds no inference work.
- Coordinates refer to the producer camera's normalized framing, not a
  global OBS canvas transform. Align source frames or add a coordinate
  transform if overlaying another camera.

## Sequence-aware receiver reuse (2026-12-03)

The native receiver checks the current channel's existence, age and
publication sequence together under the bus lock. When a fresh sequence
already has a valid uploaded overlay at the requested dimensions, the
bus leaves the output payload untouched: no landmark, blendshape or
nested hand-vector copy. New publications and changed overlay dimensions
still request the full snapshot. Missing, expired and empty detections
pass through; failed texture mappings do not certify a sequence and
are retried. The public v1 snapshot procedure continues returning full
caller-owned snapshots. Inference, timestamps, coordinates and cadence
are unchanged.

The read-only per-receiver procedure
`sight_tracking_receiver_stats_v1` returns cumulative `copies`,
`reuses` and successful `uploads`. These count receiver operations,
not all bus consumers or model allocations.

The focused bus regression verifies 120 unchanged reads leave the
destination untouched, forced full read, missing and expired channels,
explicit empty detection and owner withdrawal. Real MediaPipe face
receiver static-camera regression measured 110 renders, nine copies,
101 reuses and nine uploads with fresh publication heartbeats. All nine
focused bus, export, procedure and native hand/body/face receiver tests
passed on Linux with software OpenGL. A stale pre-rename procedure
test executable was rebuilt from its current source before the final
run. No physical GPU timing, injected driver failure or full-suite
qualification is claimed.

## Tests

- `sight_tracking_signal_bus_unit` tests multiple readers, copy isolation,
  frame expiry, duplicate-writer rejection, publisher-only withdrawal and
  explicit no-subject frames. It also registers an exit handler before the bus
  is first constructed, exercising late exit-time reads and publishes. Run
  the test with AddressSanitizer to catch static-destruction use-after-free:
  `g++ -std=c++20 -O1 -g -fsanitize=address -fno-omit-frame-pointer -pthread -Isrc -o /tmp/sight-bus-asan tests/tracking_signal_bus_test.cpp src/core/tracking_signal_bus.cpp && ASAN_OPTIONS=detect_leaks=0 /tmp/sight-bus-asan`.
  The pre-fix version produced an ASan `heap-use-after-free` during process
  exit. Sight now keeps the bus alive for the process lifetime. Normal OBS
  window close was separately verified with real Face Motion and VRM sources
  in an isolated profile. Abruptly terminating the X server instead can
  still trigger a third-party OpenCV TLS abort; this is not a clean OBS exit.
- `sight_signals_obs_face_receiver`: creates **two separate filter instances**
  on a real OBS Image source, disables the publisher's own overlay and proves
  a separate receiver visualizes **478 real MediaPipe landmarks**.
- `sight_signals_obs_body_receiver`: repeats for **33 body landmarks**.
- `sight_signals_obs_hand_receiver`: repeats for **21 real hand landmarks**
  and verifies publisher/receiver sharing without second inference.
- \`tests/sight_snapshot_export_test.cpp\` checks the bounded, versioned
  snapshot conversion, face/head/hand fields, missing results and ABI mismatches.
- \`tests/sight_snapshot_proc_obs_test.cpp\` loads the real Sight module,
  creates its private receiver and calls the libobs procedure; it verifies
  unavailable snapshots remain clear.
- The face/body/hand receiver smoke tests additionally assert the actual
  MediaPipe Tasks producer's landmark counts can be retrieved through that
  same native procedure (478/33/21). The hand run needs an explicit public
  512×512 image and installed Gesture Recognizer model.
- An opt-in \`SIGHT_SMOKE_HYPERSHADER_MODULE\` integration path also loads the
  separately built HyperShader module with its \`SIGHT_SMOKE_HYPERSHADER_DATA\`
  and \`SIGHT_SMOKE_HYPERSHADER_EFFECT\`, verifies actual shader pixels from
  the producer's point texture, then withdraws the producer and checks the
  750 ms expiry clears the output. The isolated test provides a queued UI
  dispatcher (normal OBS already provides one); it never modifies the user's
  scenes or OBS installation.
- These tests exercise graphics initialization and teardown, rejecting OBS
  shader errors and crashes, and retain the rest of Sight's existing suite.

## Exeldro Move comparison

In the user's Move fork, `mediapipe-move-filter.cpp` may directly change
another source/filter's settings using `obs_source_update()`, or directly
apply transforms using `obs_sceneitem_set_pos/rot/scale()`. That's effective
for a selected target, but it isn't a general pub/sub bus. Sight's bus
decouples obtaining a signal from consuming it, permitting multiple effects
with one inference. A Move-style scene-item action consumer remains future
work. We have not copied GPL code from Move into Sight.

### Tracking capture buffer rotation (2026-12-03)

Tracking now swaps owned CPU storage between render scratch, the
existing pending slot, the inference worker and the exact-frame dedup
cache. Successful inference exchanges the previous dedup allocation
instead of discarding it; skipped and failed inference also retain
the worker allocation. No additional pending frames are queued.
Mapped GPU memory is copied row-by-row and unmapped before taking
the existing input mutex. Capture dimensions, model generation checks,
dedup heartbeat and object inference policy are unchanged. Capacity
is retained for the current/recent inference sizes until source
destruction (four slots rather than a growing frame history).

The read-only producer procedure sight_tracking_capture_stats_v1
reports submitted captures and render-side vector capacity growths.
The unit regression verified 120 frames, 60 accepted and 60 duplicate
frames, and four growths. Real static OBS/MediaPipe tests measured:

| Mode | Captures | Capacity growths | Fresh heartbeat publications |
|---|---:|---:|---:|
| Face | 190 | 4 | 9 |
| Body | 167 | 4 | 9 |
| Hands | 197 | 4 | 9 |
| Holistic | 184 | 4 | 10 |

All nine focused tracking tests and the unified tracking real OBS
mode-switch regression passed (10 tests total). These are capacity
growth counts, not whole-process allocation counts or GPU frame-time
measurements. GPU staging and pixel copies remain. Dynamic resize
and model changes may require new capacity. Render-lock contention, full-suite and sanitizer qualification
remain future work. The subsequent shared-overlay capture change is
documented below. No active installation was performed at this checkpoint.

### Shared tracking and overlay capture (2026-12-03)

When a visible overlay is available, the upstream image is rendered
once at native resolution. Inference stages that texture directly
when dimensions match, otherwise samples it into the existing
inference-sized target with replacement blending. The original
overlay shader consumes the full-resolution image. Invisible
producers and startup before the first overlay retain direct
inference capture. Overlay updates are consumed before capture;
a result arriving during capture may appear on the following render.

The read-only sight_tracking_shared_capture_stats_v1 procedure
reports direct, shared, scaled, and full capture counts. The two
new real face OBS tests (512 and 256 inference edges) each observed
one startup direct submission and 15 shared submissions over 31
full captures; the 512 case staged directly and the 256 case
resampled all 15. Both passed the real landmark and visible overlay
checks. All ten focused native OBS tracking and unified mode-switch
tests passed. This avoids redundant upstream rendering when an
overlay is available; GPU readbacks remain. Resampling a native
image can differ from directly drawing an upstream source at a
reduced resolution, particularly for resolution-dependent shaders.
Bitwise inference equivalence for arbitrary source chains and
physical GPU performance are not established. No install or push.


## Matte framing channels

`sight_tracking_signal_bus_unit` checks sparse-edge trimming, source
identity, capture-time expiry, channel ownership and isolation from
landmark snapshots for matte observations. The native
`sight_autoframe_matte_obs` case checks Cutout in Original source view,
receiver channel discovery, actual crop pixels and producer-disable
fallback. See [Auto Frame](../docs/autoframing.md) for setup and fixture
requirements.
