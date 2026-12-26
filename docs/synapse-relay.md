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
and be discarded. The render thread does not connect or wait. The status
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
no phone addresses or credentials are embedded. The test
`sight_relay_teed_test <private-obs.pairing> <matching-model.onnx>` compares
four real remote frames against the local CPU processor.
`sight_relay_pidinet_test <private-obs.pairing> <pidinet.onnx> <teed.onnx>`
compares four PiDiNet and four alternating TEED frames against real CPU
processors. The safe and smooth PiDiNet paths preserve the same RGB-to-BGR
conversion and quantization as local inference; scribble is applied on desktop. It is built but not
an unattended hardware CI test. Full module/package qualification is distinct
from this model-level test.
