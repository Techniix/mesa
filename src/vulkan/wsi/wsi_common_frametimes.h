/*
 * Copyright © 2026 Quasar contributors
 * SPDX-License-Identifier: MIT
 *
 * Frame-time summaries for vkQueuePresentKHR on Haiku, for measuring
 * presentation before and after changes to it (Quasar docs/RENGA-WSI.md).
 * Off unless QUASAR_FRAMETIMES is set:
 *
 *   QUASAR_FRAMETIMES=1          a summary on stderr every 600 presents
 *   QUASAR_FRAMETIMES=<n>        every n presents (60 to 10000)
 *   QUASAR_FRAMETIMES_FILE=path  append the summaries to path instead
 */

#ifndef WSI_COMMON_FRAMETIMES_H
#define WSI_COMMON_FRAMETIMES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WSI_FRAMETIMES_MIN_PERIOD 60
#define WSI_FRAMETIMES_MAX_PERIOD 10000
#define WSI_FRAMETIMES_DEFAULT_PERIOD 600

/* The statistics, without I/O or clocks, so that they can be tested on
 * their own. All times are in nanoseconds. */
struct wsi_frametimes {
   uint32_t period;          /* presents per summary */
   uint32_t count;           /* presents recorded in this period */
   uint64_t last_start;      /* start of the previous present, 0 = none */
   uint64_t total;           /* presents since the start */
   uint32_t *interval_us;    /* start-to-start, period entries */
   uint32_t *present_us;     /* time inside vkQueuePresentKHR */
   uint32_t *scratch;        /* for sorting */
};

bool wsi_frametimes_init(struct wsi_frametimes *ft, uint32_t period);
void wsi_frametimes_finish(struct wsi_frametimes *ft);

/* Records one present that started at `start` and returned at `end`.
 * Returns true when a summary is due; then wsi_frametimes_summary() writes
 * it and starts the next period. */
bool wsi_frametimes_record(struct wsi_frametimes *ft, uint64_t start,
                           uint64_t end);

/* Writes one line: count, frame interval median/p95/p99/max, presents
 * longer than twice the median interval, and time in present median/p99/
 * max. Returns the length written, as snprintf. */
int wsi_frametimes_summary(struct wsi_frametimes *ft, char *buf,
                           size_t size);

/* Called by wsi_QueuePresentKHR around the present. */
void wsi_frametimes_present(uint64_t start, uint64_t end);

#ifdef __cplusplus
}
#endif

#endif
