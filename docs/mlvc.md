# Local learned video codec (MLVC)

The Linux validated-effects build can register three MLVC entries in the
regular Sight plugin: the combined filter, the independent encoder filter,
and the decoder source. Their persistent OBS IDs are
`lll.sight.mlvc_filter`, `lll.sight.mlvc_encoder_filter`, and
`lll.sight.mlvc_decoder_source`.

Configure with `-DSIGHT_ENABLE_MLVC=ON -DSIGHT_MLVC_ROOT=/path/to/libmlvc`.
The checkout must include the qualified little-endian V6 native worker protocol
(`tools/live-worker/protocol.hpp`); configuration checks its checksum.
Upstream libmlvc alone may not contain this protocol. This source package
does not provide the qualified worker build, a patched libmlvc checkout, or
a model bundle.

For a compatible locally provisioned native worker, set `worker` (absolute
executable path) and `bundle` (absolute model directory) in Sight's
`mlvc.json` under its OBS plugin configuration directory. A pre-existing
compatible managed runtime is discovered under the plugin data directory.
OBS starts and stops the worker; no daemon needs to be running separately.
The filter passes through if the worker or model is unavailable. An independent
decoder stays transparent until a matching named MLVC stream is ready.

The optional build requires OpenCV core/imgproc and OpenSSL Crypto. GPU
userspace components, libmlvc, and model bundles retain their own licenses.
