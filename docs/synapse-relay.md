# Synapse Relay phone inference

The native Preprocessors filter offers Local (CPU/GPU) and Synapse Relay
(paired phone) for TEED, PiDiNet and Scribble PiDiNet. Select the same local exported ONNX file on
desktop and phone; the desktop hashes it for identity, but the selected
remote path does not create a local ONNX session. Choose the private
`obs.pairing` file from the desktop gateway, not the phone's connection code.
The phone makes a pinned-TLS connection to the gateway on the chosen local
network or tailnet; OBS uses the local TLS endpoint. No cloud provider or
implicit local inference fallback. A disconnected, busy or mismatched phone
passes through the original frame and expires stale output.

Remote resolution is limited to 512 pixels on the long side; a one-job lane
and bounded 2-second per-request deadline protect the existing preprocessor
worker. A changed OBS source generation cancels the desktop request and
prevents a stale result from publication; late phone work may still finish
and be discarded. The render thread does not connect or wait. On its first valid estimate,
the worker reads the pinned gateway's typed discovery information and checks
the exact task/model identity before submitting a frame. Discovery is
refreshed after errors and every ten seconds of active or idle use; capable
gateways negotiate a reusable TLS connection, while legacy gateways retain
single-request connections. Sight keeps the existing TEED/PiDiNet frame
operations; the companion's typed tensor extension is not required. The status
refresh button and `sight_preprocessor_relay_stats_v1` expose readiness and
successful remote frames without disclosing the pairing token.

Phone inference is especially suitable for sampled analysis; network round
trip and model latency can be substantially higher than local GPU inference.
The current relay is not qualified for full-rate live masks or realtime audio.
Desktop gateway setup is documented by the standalone Synapse Relay project;
platform-specific gateway installers provide automatic startup; Linux is
physically qualified, Windows/macOS installers need native runtime qualification.

The native transport header is a vendored copy of the companion project's
`desktop/relay_client.hpp`. Preserve its protocol identity when updating;
no phone addresses or credentials are embedded. The model-free
`sight_relay_discovery_tls` CTest checks pinned TLS negotiation, exact
model mismatch refusal, legacy behavior and rediscovery after an error
using synthetic peer results, not model parity. The test
`sight_relay_teed_test <private-obs.pairing> <matching-model.onnx>` compares
four real remote frames against the local CPU processor.
`sight_relay_pidinet_test <private-obs.pairing> <pidinet.onnx> <teed.onnx>`
compares four PiDiNet and four alternating TEED frames against real CPU
processors. The safe and smooth PiDiNet paths preserve the same RGB-to-BGR
conversion and quantization as local inference; scribble is applied on desktop. It is built but not
an unattended hardware CI test. Full module/package qualification is distinct
from this model-level test.

## December 27 transport adapter qualification

The synchronized companion header and lazy discovery worker were built in
`build-public` with the OBS module and both real-model parity executables.
The model-free TLS adapter regression verified legacy one-shot requests
(three connections for discovery and two frames), negotiated persistence
(one connection for the same three requests), rejection of a mismatched
model before sending a frame, and rediscovery after an error. The focused
CTest set passed 4/4 (including the actual OBS missing-model passthrough
tests); the broader model-free unit and contract selection passed 70/70.
On the physically connected Pixel 10 Pro, the TEED check produced four
byte-exact remote frames, and the mixed test yielded four further exact
TEED frames plus three exact PiDiNet frames and one pixel differing by
one gray level in the 256-pixel smooth case, matching the prior parity
baseline. The test's local reference used CPU fallback because its
process could not load libcublasLt.so.13. These results qualify the
updated adapter and model comparison, not a full CTest run, installed
production module, or GPU reference execution.
