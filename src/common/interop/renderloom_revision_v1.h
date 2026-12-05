/* Optional cooperating source contract; no link dependency on Renderloom. */
#ifndef RENDERLOOM_REVISION_V1_H
#define RENDERLOOM_REVISION_V1_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define RENDERLOOM_REVISION_ABI_V1 1u
#define RENDERLOOM_REVISION_PROC_V1 "renderloom_revision_provider_v1"
#define RENDERLOOM_REVISION_DECL_V1 "void renderloom_revision_provider_v1(in ptr provider)"
/* Separate opt-in for an already-settled, side-effect-free filter output.
 * Same layout; not a certificate for an arbitrary filter chain.
 * Read with graphics ownership, outside a caller-owned effect. Return 0
 * on disabled/detached/reordered input, unknown upstream revision,
 * pending work, settings/geometry change or contention. The consumer must
 * render normally on 0 so the producer can make progress. Nonzero pairs
 * identify the retained opaque SDR texture; never publish a pending result.
 * Consumers must revalidate before/after capture and on every reuse. */
#define RENDERLOOM_FILTER_REVISION_PROC_V1 "renderloom_filter_revision_provider_v1"
#define RENDERLOOM_FILTER_REVISION_DECL_V1 "void renderloom_filter_revision_provider_v1(in ptr provider)"
/* read returns 1 only if output is fully known, opaque SDR, tick-latched,
 * render-side-effect-free in standalone SDR rendering (no caller-owned
 * effect). A consumer must bypass in other rendering contexts.
 * Generation and revision are nonzero. No blocking, allocation, or GPU work.
 * A revision must change for every visible content change. Both values are
 * valid until the next video tick; no update may mutate latched content.
 * Callback and context live as long as the owning OBS source. */
typedef int (*renderloom_read_revision_v1)(void *context, uint64_t *generation, uint64_t *revision);
typedef struct renderloom_revision_provider_v1 {
    uint32_t size;
    uint32_t abi;
    void *context;
    renderloom_read_revision_v1 read;
} renderloom_revision_provider_v1;
#ifdef __cplusplus
}
#endif
#endif
