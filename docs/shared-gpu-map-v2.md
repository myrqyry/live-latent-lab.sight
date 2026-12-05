# Shared GPU analysis maps

Sight exposes optional source-local texture provider procedures for
Depth Camera and Subject Cutout. Existing CPU snapshot ABIs remain
unchanged. Headers in src/core define the C layouts:

- sight_depth_gpu_v1.h and sight_matte_gpu_v1.h: exclusive v1 leases.
- sight_gpu_map_v2.h: bounded multi-reader v2 leases (eight readers).

Discover through sight_depth_gpu_provider_v1/v2 or
sight_matte_gpu_provider_v1/v2, passing a zero-initialized provider
structure with its ABI version and size set. Hold a strong reference
to the producer source and OBS graphics ownership for acquisition,
sampling and release. The texture is immutable producer-owned R8.
Never modify, destroy, retain it past release, or use its handle
outside the current graphics scope. v1 requires exactly one release
per successful acquire. v2 requires the returned nonzero token;
duplicate, zero and unknown releases cannot unpin another reader.
v1 and v2 cannot coexist on one producer.

## Eligibility and scheduling

Depth must be in original-source/share-depth mode; Cutout must use
the loaded U2Net family in original-source/share-matte mode. The
producer must directly target its parent, have matching weak capture
identity and source dimensions, and be enabled with valid current
model generation. Downstream consumers must independently validate
adjacency and any intervening transformations. Other modes/families
and unavailable providers use the existing CPU snapshot path.
No content-revision certification is implied.

Acquire checks graphics ownership, ABI version, structure size and
capture freshness (1–5000 ms). It posts demand and only borrows an
already prepared texture; cold requests may fail. A video tick
copies a bounded completed CPU snapshot under try-locks and uploads
outside worker locks. Same-sequence requests do not upload again.
No uploads or destruction while pinned. Idle demand expires after
two seconds, releasing texture and upload scratch on a subsequent
tick. Capture identity, inference failure and generation invalidation
prevent new leases of invalid results. A valid acquired lease remains
immutable until release. The map is separate from visual output,
not a zero-copy inference or GPU tensor pipeline.

The sight_depth_gpu_stats_v1 and sight_matte_gpu_stats_v1 procedures
return uploads, leases, active and bytes. Bytes are nominal texture
payload, not total driver VRAM.

## Qualification

The optional model-backed tests sight_depth_gpu_map_real_obs and
sight_matte_gpu_map_real_obs run when the corresponding local model
is configured in the Linux render smoke build. Actual Depth Anything
and U2Net inference plus libobs software OpenGL demonstrated cold
no-upload, invalid age/ABI/no-context refusal, eight simultaneous
views, ninth refusal, v1/v2 exclusion, duplicate-release isolation,
disable rejection, byte-exact R8 readback against the CPU snapshot
of the same sequence, unchanged pixels while pinned, no additional
uploads during acquisition, zero active leases and idle reclamation.

This qualifies the public producer and independent test readers,
not hardware OpenGL, native CUDA inference, a real downstream
HyperShader pairing, arbitrary filter chains, or frame-time gains.
The private development line has separate native evidence; that
evidence is not a substitute for testing this public integration.

## Depth capture evidence (CPU snapshots)

Depth Camera's optional "Reuse certified unchanged input" setting
allows visual reuse for cooperating direct SDR sources with temporal
smoothing disabled. Original-source/share-depth continues real capture
and inference even for unchanged input. The existing CPU snapshot ABI
can also be read through sight_depth_timed_v1, which returns capture_ms
(monotonic milliseconds) and video_frame (OBS video-frame time in
nanoseconds), or sight_depth_content_v1, which additionally returns
certified, content_generation, content_revision and capture_binding.
Both take the same inputs as sight_depth_read_v1 and preserve its
freshness checks and known-sequence behavior. Inspect outputs only
when available is true. Content evidence describes the actual captured
input; it does not certify the present source after that capture.
Uncertified captures return zero content fields. GPU lease layouts
and metadata are unchanged by this port.

## Cutout certified reuse and CPU timing

Subject Cutout's optional "Reuse certified unchanged matte" setting
(default off) applies to direct cooperating opaque SDR inputs using
U2Net without stabilization. A settled visual matte may skip redundant
captures. Valid matte and motion reader requests sustain ordinary
inference for five seconds after the last request, including expired
reads; analysis-only mode remains live. Other model families and
temporal stabilization retain ordinary capture. No synthetic freshness.

sight_matte_read_timed_v1 uses the same inputs and snapshot layout as
sight_matte_read_v1 and adds capture_ns (monotonic nanoseconds),
stream_id (nonzero producer instance identity) and generation
(inference settings/source generation). Inspect only when available
is true. GPU map lease ABI is unchanged.

## Depth GPU capture evidence

Optional sight_depth_gpu_timing_v1 takes the borrowed map's sequence
and returns capture_ms, video_frame and available.
sight_depth_gpu_content_v1 takes the same sequence and returns
certified, content_generation, content_revision, capture_binding
and available. sight_depth_gpu_identity_v1 additionally takes a live
caller-owned expected_source reference and returns source_matches.

The caller must hold graphics ownership, a live producer reference
and a matching pinned map. Wrong sequence, missing graphics ownership
or release of the final lease returns unavailable. Timing and content
are copied with the uploaded pixels, not read from the latest worker
publication. Multiple readers of the same map see the same evidence.
Uncertified maps remain usable with zero certificate identifiers.
Generation/policy invalidation withdraws certification. The original
v1/v2 texture/provider layouts and release protocols are unchanged.

For CPU readers sight_depth_identity_v1 extends sight_depth_content_v1
with expected_source and source_matches. Source identity is checked
against the weak lifetime of the actual certified capture; binding
and revision numbers are not global source identities. A false
source_matches does not invalidate the ordinary map. Neither API
certifies that the present input is still unchanged. No cross-filter
content gate, motion endpoint evidence or matte GPU revision fields
are provided by this checkpoint.

## Spatial Motion capture endpoints

The optional sight_flow_timed_v1 extends sight_flow_linked_v1 with
capture_ms, previous_capture_ms, video_frame and previous_video_frame
for the actual two processed captures. The sight_flow_content_v1
procedure adds content_generation, content_revision, capture_binding
and corresponding previous_* fields. All three identifiers must be
nonzero for a certified endpoint. sight_flow_identity_v1 additionally
takes expected_source (a live caller-owned source reference) and
returns source_matches and previous_source_matches using the retained
weak source lifetimes. Uncertified endpoints have zero identifiers.
Read only on available=true. The existing snapshot layout, freshness
limit and backward normalized displacement convention are unchanged.
Displacement is not velocity: interval_seconds describes the actual
capture interval.

Original-source Spatial Motion can certify a direct cooperating opaque
SDR input, or one immediately upstream Depth Camera in original-source
analysis mode. The optional sight_depth_analysis_path_v1 returns
passthrough and a policy identifier checked before and after capture.
It is not permission to skip rendering. Unknown intermediate filters
remain uncertified. Equal-size source/parent changes invalidate flow
history, including when the same depth filter moves between parents.
No arbitrary chain certification or consumer-side blending gate is
provided.
