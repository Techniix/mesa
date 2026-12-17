/*
 * Copyright © 2026 Quasar contributors
 * SPDX-License-Identifier: MIT
 */

#include "wsi_common_frametimes.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef WSI_FRAMETIMES_NO_RUNTIME
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#endif

static uint32_t
to_us(uint64_t ns)
{
   uint64_t us = ns / 1000;
   return us > UINT32_MAX ? UINT32_MAX : (uint32_t)us;
}

bool
wsi_frametimes_init(struct wsi_frametimes *ft, uint32_t period)
{
   memset(ft, 0, sizeof(*ft));
   if (period < WSI_FRAMETIMES_MIN_PERIOD)
      period = WSI_FRAMETIMES_MIN_PERIOD;
   if (period > WSI_FRAMETIMES_MAX_PERIOD)
      period = WSI_FRAMETIMES_MAX_PERIOD;
   ft->period = period;
   ft->interval_us = calloc(period, sizeof(uint32_t));
   ft->present_us = calloc(period, sizeof(uint32_t));
   ft->scratch = calloc(period, sizeof(uint32_t));
   if (ft->interval_us == NULL || ft->present_us == NULL ||
       ft->scratch == NULL) {
      wsi_frametimes_finish(ft);
      return false;
   }
   return true;
}

void
wsi_frametimes_finish(struct wsi_frametimes *ft)
{
   free(ft->interval_us);
   free(ft->present_us);
   free(ft->scratch);
   memset(ft, 0, sizeof(*ft));
}

bool
wsi_frametimes_record(struct wsi_frametimes *ft, uint64_t start,
                      uint64_t end)
{
   if (ft->period == 0)
      return false;

   uint64_t previous = ft->last_start;
   ft->last_start = start;
   ft->total++;
   /* The first present has no interval; it opens the first period. */
   if (previous == 0 || start < previous)
      return false;

   ft->interval_us[ft->count] = to_us(start - previous);
   ft->present_us[ft->count] = to_us(end > start ? end - start : 0);
   ft->count++;
   return ft->count == ft->period;
}

static int
compare_u32(const void *a, const void *b)
{
   uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
   return x < y ? -1 : x > y;
}

/* The value at fraction num/den of the sorted samples (nearest rank). */
static uint32_t
rank(const uint32_t *sorted, uint32_t n, uint32_t num, uint32_t den)
{
   uint64_t r = ((uint64_t)n * num + den - 1) / den;
   if (r == 0)
      r = 1;
   return sorted[r - 1];
}

static uint32_t
sorted_copy(struct wsi_frametimes *ft, const uint32_t *values)
{
   memcpy(ft->scratch, values, ft->count * sizeof(uint32_t));
   qsort(ft->scratch, ft->count, sizeof(uint32_t), compare_u32);
   return ft->count;
}

int
wsi_frametimes_summary(struct wsi_frametimes *ft, char *buf, size_t size)
{
   uint32_t n = ft->count;
   if (n == 0)
      return snprintf(buf, size, "frametimes: no presents\n");

   sorted_copy(ft, ft->interval_us);
   uint32_t i50 = rank(ft->scratch, n, 1, 2);
   uint32_t i95 = rank(ft->scratch, n, 95, 100);
   uint32_t i99 = rank(ft->scratch, n, 99, 100);
   uint32_t imax = ft->scratch[n - 1];
   uint64_t sum = 0;
   uint32_t long_frames = 0;
   for (uint32_t i = 0; i < n; i++) {
      sum += ft->interval_us[i];
      if ((uint64_t)ft->interval_us[i] > 2 * (uint64_t)i50)
         long_frames++;
   }
   double fps = sum ? (double)n * 1e6 / (double)sum : 0.0;

   sorted_copy(ft, ft->present_us);
   uint32_t p50 = rank(ft->scratch, n, 1, 2);
   uint32_t p99 = rank(ft->scratch, n, 99, 100);
   uint32_t pmax = ft->scratch[n - 1];

   ft->count = 0;
   return snprintf(buf, size,
      "frametimes: %u presents (%llu total), %.1f fps; interval ms "
      "median %.2f p95 %.2f p99 %.2f max %.2f; over 2x median %u; "
      "in present ms median %.2f p99 %.2f max %.2f\n",
      n, (unsigned long long)ft->total, fps,
      i50 / 1000.0, i95 / 1000.0, i99 / 1000.0, imax / 1000.0, long_frames,
      p50 / 1000.0, p99 / 1000.0, pmax / 1000.0);
}

#ifndef WSI_FRAMETIMES_NO_RUNTIME

/* One set of statistics per process: applications normally present one
 * swapchain, and a summary of several is still a summary of what the user
 * sees. */
static struct {
   simple_mtx_t lock;
   bool enabled;
   struct wsi_frametimes ft;
   FILE *out;
} frametimes = { .lock = SIMPLE_MTX_INITIALIZER };

static util_once_flag frametimes_once = UTIL_ONCE_FLAG_INIT;

static void
frametimes_setup(void)
{
   const char *env = getenv("QUASAR_FRAMETIMES");
   if (env == NULL || env[0] == '\0' || strcmp(env, "0") == 0)
      return;

   uint32_t period = (uint32_t)strtoul(env, NULL, 10);
   if (period <= 1)
      period = WSI_FRAMETIMES_DEFAULT_PERIOD;
   if (!wsi_frametimes_init(&frametimes.ft, period))
      return;

   frametimes.out = stderr;
   const char *path = getenv("QUASAR_FRAMETIMES_FILE");
   if (path != NULL && path[0] != '\0') {
      FILE *f = fopen(path, "a");
      if (f != NULL)
         frametimes.out = f;
   }
   frametimes.enabled = true;
}

void
wsi_frametimes_present(uint64_t start, uint64_t end)
{
   util_call_once(&frametimes_once, frametimes_setup);
   if (!frametimes.enabled)
      return;

   char line[256];
   int len = 0;
   simple_mtx_lock(&frametimes.lock);
   if (wsi_frametimes_record(&frametimes.ft, start, end))
      len = wsi_frametimes_summary(&frametimes.ft, line, sizeof(line));
   simple_mtx_unlock(&frametimes.lock);

   if (len > 0) {
      fputs(line, frametimes.out);
      fflush(frametimes.out);
   }
}

#endif
