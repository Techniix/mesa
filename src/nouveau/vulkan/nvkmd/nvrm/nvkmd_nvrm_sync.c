/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvrm.h"
#include "nvkmd_nvrm_retire.h"
#include "nvkmd_nvrm_log.h"
#include "nvkms-haiku.h"
#include "nvRmSemSurf.h"

#include <fcntl.h>
#include <unistd.h>
#include <poll.h>
#include <stdlib.h>
#include <stdio.h>
#include <inttypes.h>
#include <assert.h>
#include <errno.h>
#include <string.h>
#include <sys/ioctl.h>

#include "vk_log.h"
#include "nvk_device.h"

#include "util/futex.h"
#include "util/u_memory.h"
#include "util/macros.h"
#include "util/os_time.h"

#include "class/cl0005.h"               // NV01_EVENT_OS_EVENT, NV01_EVENT_NONSTALL_INTR
#include "class/cl2080_notification.h"  // NV2080_NOTIFIERS_FIFO_EVENT_MTHD
#include "ctrl/ctrl2080/ctrl2080event.h" // NV2080_CTRL_CMD_EVENT_SET_TRIGGER_FIFO


#define NVRM_SYNC_DEBUG 0

#if !UTIL_FUTEX_SUPPORTED
#error "the nvrm back end needs futex() for VK_SYNC_WAIT_PENDING waits"
#endif

/* Longest futex sleep of a WAIT_PENDING wait that involves a dedicated
 * (shareable) sync, whose signal may be emitted by another process and so
 * not wake this device's futex word (Renga request R-21), and of a
 * completion wait that got no wake event. */
#define NVRM_SYNC_POLL_US 250

/* Per-sync backing state.
 *
 * `value` is the semaphore payload the GPU releases to / acquires on and the
 * CPU reads. The remaining words are a coordination header. They live
 * alongside the payload in the pool slot or, for shareable syncs, in the
 * dedicated page that gets exported -- so the header is shared with importers.
 * OPAQUE_FD guarantees an importer is this same driver, so the layout is a
 * private ABI we fully control.
 *
 * `submit_seq` tracks the highest *submitted* payload value, advanced when a
 * signal is emitted (before the GPU release that completes it writes `value`).
 * It is what VK_SYNC_WAIT_PENDING resolves against; `value` is what a normal
 * (completion) wait resolves against.
 *
 * Binary scheme: the payload is monotonic. Each signal writes a fresh
 * `submit_seq` (++ per signal); each wait acquires its own `wait_seq`. Since
 * binary semaphore signal/wait pairs are 1:1 and ordered, the Nth wait pairs
 * the Nth signal and acquiring `>= wait_seq` matches exactly the value that
 * signal writes -- even for wait-before-signal. `reset` then never lowers
 * `value` (which would strand an in-flight GPU acquire); it raises `reset_mark`
 * so the CPU-visible state (signaled iff value > reset_mark) reads unsignaled
 * until a fresh signal. */
struct nvrm_sync_data {
   uint64_t value;       /* completed payload: GPU release / CPU signal writes it */
   uint64_t submit_seq;  /* highest submitted payload value (WAIT_PENDING target) */
   uint64_t wait_seq;    /* binary: ++ per emitted wait; the value it acquires */
   uint64_t reset_mark;  /* binary CPU state: signaled iff value > reset_mark */
};

/* One slot per sync, sized to hold nvrm_sync_data and keep slots naturally
 * aligned within a page (page base is page-aligned). */
#define NVRM_SYNC_SLOT_SIZE sizeof(struct nvrm_sync_data)


/*
 * Semaphore-word slot pool (non-shareable syncs)
 *
 * Each page is one GART allocation holding num_slots words. A used-slot bitmap
 * tracks occupancy; pages grow lazily and are freed only at device teardown.
 */

struct nvkmd_nvrm_sync_page {
   struct nvkmd_mem *mem;
   uint32_t num_slots;
   uint32_t free_count;
   uint64_t bitmap[];  /* used-slot bits; DIV_ROUND_UP(num_slots, 64) words */
};

/* An OS wake event (its fd plus the NV01_EVENT bound to it) pooled for reuse
 * by CPU waits. */
struct nvkmd_nvrm_sync_event {
   int fd;
   NvHandle hEvent;
};

static void sync_event_destroy(struct nvkmd_nvrm_dev *dev, int fd,
                               NvHandle hEvent);

static struct nvkmd_nvrm_sync *
to_nvkmd_nvrm_sync(struct vk_sync *sync)
{
   assert(vk_sync_type_is_nvkmd_nvrm_sync(sync->type));
   return container_of(sync, struct nvkmd_nvrm_sync, base);
}

static struct nvrm_sync_data *
sync_data(struct nvkmd_nvrm_sync *sync)
{
   return (struct nvrm_sync_data *)((uint8_t *)sync->mem->map + sync->offset);
}

/* Byte offset of a dedicated sync's payload in its page: a semaphore-surface
 * slot of its own. RM's slots are 32 bytes (payload, timestamp, monitored
 * fence threshold, max submitted; NV2080_CTRL_CMD_FB_GET_SEMAPHORE_SURFACE_
 * LAYOUT), and RM writes the threshold word of a slot it has waiters on, so
 * the payload the kernel's fence context watches cannot share slot 0 with
 * the header. Slot 0 keeps the header; RM never touches a slot without
 * waiters. Pooled syncs keep the payload in their header's `value`. */
static uint64_t
sync_dedicated_value_offset(const struct nvkmd_nvrm_pdev *pdev)
{
   return (uint64_t)pdev->syncValueSlot * pdev->semSurfLayout.size;
}

/* The payload word the GPU releases to and acquires on. */
static uint64_t *
sync_value(struct nvkmd_nvrm_sync *sync)
{
   if (!sync->dedicated)
      return &sync_data(sync)->value;
   const struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(sync->dev->base.pdev);
   return (uint64_t *)((uint8_t *)sync->mem->map + sync->offset +
                       sync_dedicated_value_offset(pdev));
}

static bool
sync_is_timeline(const struct vk_sync *sync)
{
   return sync->flags & VK_SYNC_IS_TIMELINE;
}

/* Notify all non-stall (HOST engine) events for the subdevice so blocked CPU
 * waiters re-check their values. A CPU write to a semaphore word raises no GPU
 * interrupt, so this is how a CPU signal reaches waiters; GPU releases reach
 * them via their own NON_STALL_INTERRUPT. */
static void
sync_trigger_fifo(struct nvkmd_nvrm_dev *dev)
{
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);
   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   NV2080_CTRL_EVENT_SET_TRIGGER_FIFO_PARAMS params = { .hEvent = 0 };
   nvRmApiControl(&rm, pdev->hSubdevice,
                  NV2080_CTRL_CMD_EVENT_SET_TRIGGER_FIFO,
                  &params, sizeof(params));
}

static uint32_t
sync_pool_slots_per_page(void)
{
   return 0x1000 / NVRM_SYNC_SLOT_SIZE;
}

static void sync_fence_backing_destroy(void *backing);

/* What a retire entry frees once its channels have retired (entry->kind). */
enum {
   SYNC_RETIRE_POOL_SLOT,  /* a pool slot: back to its page's free bitmap */
   SYNC_RETIRE_MEM_UNREF,  /* a dedicated sync's memory: drop our reference */
   SYNC_RETIRE_FENCE,      /* a dedicated sync's struct nvrm_fence_backing */
};

/* Return a slot to its page's free bitmap. Caller holds sync_mutex. */
static void
sync_pool_release_slot_locked(struct nvkmd_nvrm_dev *dev,
                              struct nvkmd_mem *mem, uint64_t offset)
{
   uint32_t slot = (uint32_t)(offset / NVRM_SYNC_SLOT_SIZE);

   util_dynarray_foreach(&dev->sync_pages, struct nvkmd_nvrm_sync_page *, it) {
      struct nvkmd_nvrm_sync_page *page = *it;
      if (page->mem == mem) {
         assert(page->bitmap[slot / 64] & (1ull << (slot % 64)));
         page->bitmap[slot / 64] &= ~(1ull << (slot % 64));
         page->free_count++;
         return;
      }
   }
   assert(!"sync slot freed into an unknown page");
}

/* Free what a retire entry names. Caller holds sync_mutex. */
static void
sync_retire_free_locked(struct nvkmd_nvrm_dev *dev, uint32_t kind,
                        void *obj, uint64_t offset)
{
   switch (kind) {
   case SYNC_RETIRE_MEM_UNREF:
      nvkmd_mem_unref(obj);
      break;
   case SYNC_RETIRE_FENCE:
      sync_fence_backing_destroy(obj);
      break;
   default:
      sync_pool_release_slot_locked(dev, obj, offset);
      break;
   }
}

static uint64_t
sync_chan_completed(const void *chan)
{
   return nvkmd_nvrm_channel_completed(chan);
}

static uint64_t
sync_chan_retire_point(const void *chan)
{
   return nvkmd_nvrm_channel_retire_point(chan);
}

/* Put freed slots whose channels have all retired the relevant work back into
 * the pool. Caller holds sync_mutex. */
static void
sync_pool_reclaim_locked(struct nvkmd_nvrm_dev *dev)
{
   struct nvrm_retire_entry **entries =
      util_dynarray_begin(&dev->sync_retiring);
   unsigned count = util_dynarray_num_elements(&dev->sync_retiring,
                                               struct nvrm_retire_entry *);
   unsigned kept = 0;
   for (unsigned i = 0; i < count; i++) {
      struct nvrm_retire_entry *e = entries[i];
      if (nvrm_retire_entry_ready(e, sync_chan_completed)) {
         sync_retire_free_locked(dev, e->kind, e->mem, e->offset);
         free(e);
      } else {
         entries[kept++] = e;
      }
   }
   dev->sync_retiring.size = kept * sizeof(struct nvrm_retire_entry *);
}

bool
nvkmd_nvrm_sync_register_channel(struct nvkmd_nvrm_dev *dev,
                                 struct nvkmd_nvrm_channel *chan)
{
   simple_mtx_lock(&dev->sync_mutex);
   struct nvkmd_nvrm_channel **slot =
      util_dynarray_grow(&dev->sync_channels, struct nvkmd_nvrm_channel *, 1);
   if (slot != NULL)
      *slot = chan;
   simple_mtx_unlock(&dev->sync_mutex);
   return slot != NULL;
}

void
nvkmd_nvrm_sync_unregister_channel(struct nvkmd_nvrm_dev *dev,
                                   struct nvkmd_nvrm_channel *chan)
{
   simple_mtx_lock(&dev->sync_mutex);

   bool found = false;
   util_dynarray_foreach(&dev->sync_channels, struct nvkmd_nvrm_channel *, it) {
      if (*it == chan) {
         util_dynarray_delete_unordered(&dev->sync_channels,
                                        struct nvkmd_nvrm_channel *, chan);
         found = true;
         break;
      }
   }

   /* The channel is being destroyed, so its work can no longer touch any
    * slot: stop waiting on it. */
   if (found) {
      util_dynarray_foreach(&dev->sync_retiring, struct nvrm_retire_entry *, it)
         nvrm_retire_entry_forget_chan(*it, chan);
      sync_pool_reclaim_locked(dev);
   }

   simple_mtx_unlock(&dev->sync_mutex);
}

static VkResult
sync_pool_alloc_slot(struct nvkmd_nvrm_dev *dev,
                     struct nvkmd_mem **mem_out, uint64_t *offset_out)
{
   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->sync_mutex);

   if (util_dynarray_num_elements(&dev->sync_retiring,
                                  struct nvrm_retire_entry *) > 0)
      sync_pool_reclaim_locked(dev);

   uint32_t per_page = sync_pool_slots_per_page();

   struct nvkmd_nvrm_sync_page *page = NULL;
   util_dynarray_foreach(&dev->sync_pages, struct nvkmd_nvrm_sync_page *, it) {
      if ((*it)->free_count > 0) {
         page = *it;
         break;
      }
   }

   if (page == NULL) {
      uint32_t words = DIV_ROUND_UP(per_page, 64);
      page = calloc(1, sizeof(*page) + words * sizeof(uint64_t));
      if (page == NULL) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto out;
      }
      VkResult vkRes = nvkmd_dev_alloc_mapped_mem(&dev->base, NULL, 0x1000, 0x1000,
                                                  NVKMD_MEM_GART, NVKMD_MEM_MAP_RDWR,
                                                  &page->mem);
      if (vkRes != VK_SUCCESS) {
         free(page);
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto out;
      }
      memset(page->mem->map, 0, page->mem->size_B);
      page->num_slots = per_page;
      page->free_count = per_page;
      util_dynarray_append_typed(&dev->sync_pages,
                                 struct nvkmd_nvrm_sync_page *, page);
   }

   uint32_t slot = 0;
   while (page->bitmap[slot / 64] & (1ull << (slot % 64)))
      slot++;
   assert(slot < page->num_slots);

   page->bitmap[slot / 64] |= (1ull << (slot % 64));
   page->free_count--;

   /* Clear any stale state left by a previous occupant (payload and header). */
   memset((uint8_t *)page->mem->map + (uint64_t)slot * NVRM_SYNC_SLOT_SIZE,
          0, NVRM_SYNC_SLOT_SIZE);

   *mem_out = page->mem;
   *offset_out = (uint64_t)slot * NVRM_SYNC_SLOT_SIZE;

out:
   simple_mtx_unlock(&dev->sync_mutex);
   return result;
}

/* Release a pool slot or a dedicated sync's memory. If any channel may still
 * execute a SEM method naming it, it is parked until that work has retired
 * (see nvkmd_nvrm_retire.h): reusing a slot now would zero a word a queued
 * GPU acquire or release still targets, and dropping the last reference to
 * dedicated memory would unmap it from under one. */
static void
sync_retire(struct nvkmd_nvrm_dev *dev, void *mem,
            uint64_t offset, uint32_t kind)
{
   simple_mtx_lock(&dev->sync_mutex);

   bool ready_now;
   struct nvrm_retire_entry *e =
      nvrm_retire_entry_create(mem, offset, kind,
                               util_dynarray_begin(&dev->sync_channels),
                               util_dynarray_num_elements(&dev->sync_channels,
                                                          struct nvkmd_nvrm_channel *),
                               sync_chan_completed, sync_chan_retire_point,
                               &ready_now);
   if (ready_now) {
      sync_retire_free_locked(dev, kind, mem, offset);
   } else if (e != NULL) {
      struct nvrm_retire_entry **slot =
         util_dynarray_grow(&dev->sync_retiring, struct nvrm_retire_entry *, 1);
      if (slot != NULL) {
         *slot = e;
         /* Normal operation, so the line is printed only when debugging:
          * it shows that a run took the deferred-reuse path. The flag is
          * always set; tests read it. */
         if (!dev->sync_retire_reported) {
            dev->sync_retire_reported = true;
            if (getenv("NVK_NVRM_DEBUG") != NULL)
               fprintf(stderr, "nvk/nvrm: deferring reuse of a sync slot until "
                       "queued GPU work retires (normal with a submit "
                       "thread; reported once per device)\n");
         }
      } else {
         free(e);  /* out of memory: never reuse it (leak) */
      }
   }
   /* else: out of memory recording it: never reuse it (leak). */

   simple_mtx_unlock(&dev->sync_mutex);
}

static void
sync_pool_free_slot(struct nvkmd_nvrm_dev *dev,
                    struct nvkmd_mem *mem, uint64_t offset)
{
   sync_retire(dev, mem, offset, SYNC_RETIRE_POOL_SLOT);
}

void
nvkmd_nvrm_sync_pool_finish(struct nvkmd_nvrm_dev *dev)
{
   /* Every channel is gone by now, so nothing the entries wait for can still
    * happen: release them. Pool pages are freed below. */
   assert(util_dynarray_num_elements(&dev->sync_channels,
                                     struct nvkmd_nvrm_channel *) == 0);
   util_dynarray_foreach(&dev->sync_retiring, struct nvrm_retire_entry *, it) {
      if ((*it)->kind != SYNC_RETIRE_POOL_SLOT)
         sync_retire_free_locked(dev, (*it)->kind, (*it)->mem, (*it)->offset);
      free(*it);
   }
   util_dynarray_fini(&dev->sync_retiring);
   util_dynarray_fini(&dev->sync_channels);

   util_dynarray_foreach(&dev->sync_events, struct nvkmd_nvrm_sync_event, ev)
      sync_event_destroy(dev, ev->fd, ev->hEvent);
   util_dynarray_fini(&dev->sync_events);

   util_dynarray_foreach(&dev->sync_pages, struct nvkmd_nvrm_sync_page *, it) {
      struct nvkmd_nvrm_sync_page *page = *it;
      nvkmd_mem_unref(page->mem);
      free(page);
   }
   util_dynarray_fini(&dev->sync_pages);
}

/* Release a sync's backing (pool slot back to the bitmap, or a dedicated mem
 * unreffed). Leaves sync->mem NULL. */
static void
sync_release_backing(struct nvkmd_nvrm_sync *sync)
{
   if (sync->fence != NULL) {
      /* Its pending sync_files and syncobj points signal once the GPU work
       * already queued gets there, as on Linux, even when the program
       * destroys the semaphore right after exporting one; so the context
       * goes only once that work has retired. */
      sync_retire(sync->dev, sync->fence, 0, SYNC_RETIRE_FENCE);
      sync->fence = NULL;
   }
   if (sync->mem == NULL)
      return;
   /* Both deferred until queued GPU work naming the word has retired. For
    * dedicated memory that matters when ours is the last reference, e.g. a
    * temporarily imported payload the runtime destroys right after submit. */
   if (sync->dedicated)
      sync_retire(sync->dev, sync->mem, 0, SYNC_RETIRE_MEM_UNREF);
   else
      sync_pool_free_slot(sync->dev, sync->mem, sync->offset);
   sync->mem = NULL;
}


/*
 * vk_sync implementation
 *
 * Each sync is backed by an nvrm_sync_data (see top of file). For a timeline
 * `value` is the user value directly; for a binary sync `value` is a monotonic
 * payload and the signaled/unsignaled state is derived from the header.
 */

/* A zeroed page of its own for a shareable sync (or a sync_file import):
 * header in slot 0, payload in slot pdev->syncValueSlot. */
static VkResult
sync_alloc_dedicated(struct nvkmd_nvrm_dev *dev, struct nvkmd_mem **mem_out)
{
   VkResult vkRes = nvkmd_dev_alloc_mapped_mem(&dev->base, NULL, 0x1000, 0x1000,
                                               NVKMD_MEM_GART | NVKMD_MEM_SHARED,
                                               NVKMD_MEM_MAP_RDWR, mem_out);
   if (vkRes != VK_SUCCESS)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   memset((*mem_out)->map, 0, (*mem_out)->size_B);
   return VK_SUCCESS;
}

static VkResult
nvkmd_nvrm_sync_init(struct vk_device *_device,
                    struct vk_sync *_sync,
                    uint64_t initial_value)
{
   struct nvk_device *vkDev = container_of(_device, struct nvk_device, vk);
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(vkDev->nvkmd);
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);

   sync->dev = dev;
   sync->mem = NULL;
   sync->offset = 0;
   sync->dedicated = false;
   sync->fence = NULL;

   if (_sync->flags & VK_SYNC_IS_SHAREABLE) {
      /* Shareable syncs need their own mem so the backing word can be exported
       * as an opaque fd without exposing neighbouring slots. */
      VkResult vkRes = sync_alloc_dedicated(dev, &sync->mem);
      if (vkRes != VK_SUCCESS)
         return vk_error(_device, vkRes);
      sync->dedicated = true;
   } else {
      VkResult result = sync_pool_alloc_slot(dev, &sync->mem, &sync->offset);
      if (result != VK_SUCCESS)
         return vk_error(_device, result);
   }

   /* The backing memory is freshly zeroed (pool slot cleared on alloc, or the
    * dedicated page memset above), so submit_seq/wait_seq/reset_mark start at
    * 0. Set the payload: a timeline's value directly (submitted == completed at
    * init), or -- for a binary sync created already-signaled (e.g. a fence with
    * VK_FENCE_CREATE_SIGNALED_BIT, initial_value != 0) -- one completed signal
    * so value (1) > reset_mark (0) reads as signaled. */
   struct nvrm_sync_data *d = sync_data(sync);
   if (sync_is_timeline(_sync)) {
      *sync_value(sync) = initial_value;
      d->submit_seq = initial_value;
   } else if (initial_value != 0) {
      d->submit_seq = 1;
      *sync_value(sync) = 1;
   }

   return VK_SUCCESS;
}

void
nvkmd_nvrm_sync_finish(struct vk_device *_device,
                      struct vk_sync *_sync)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);

   sync_release_backing(sync);
}

/* Raise submit_seq (the highest submitted payload value) to at least `v`.
 * Timeline values are non-decreasing per the spec but may be emitted from
 * several threads, so use an atomic max rather than a plain store. */
static void
sync_record_submit(struct nvrm_sync_data *d, uint64_t v)
{
   uint64_t cur = __atomic_load_n(&d->submit_seq, __ATOMIC_ACQUIRE);
   while (v > cur &&
          !__atomic_compare_exchange_n(&d->submit_seq, &cur, v, true,
                                       __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE))
      ;
}

/* Wake WAIT_PENDING waiters of this device after a signal was emitted or
 * a CPU signal applied. */
static void
sync_note_submit(struct nvkmd_nvrm_dev *dev)
{
   __atomic_add_fetch(&dev->sync_submit_gen, 1, __ATOMIC_SEQ_CST);
   if (__atomic_load_n(&dev->sync_pending_waiters, __ATOMIC_SEQ_CST) != 0)
      futex_wake(&dev->sync_submit_gen, INT32_MAX);
}

/* Apply a CPU-side signal to the payload. A timeline takes the value directly;
 * a binary sync advances the monotonic payload by handing out a fresh signal
 * sequence number, matching how a GPU release signals it (see
 * nvkmd_nvrm_sync_gpu_signal_value) so the payload never decreases. A CPU
 * signal completes immediately, so the submitted and completed values coincide. */
static void
sync_cpu_signal_data(struct nvkmd_nvrm_sync *sync, uint64_t value)
{
   struct nvrm_sync_data *d = sync_data(sync);
   uint64_t v;
   if (sync_is_timeline(&sync->base)) {
      v = value;
      sync_record_submit(d, v);
   } else {
      v = __atomic_add_fetch(&d->submit_seq, 1, __ATOMIC_SEQ_CST);
   }
   __atomic_store_n(sync_value(sync), v, __ATOMIC_SEQ_CST);
   sync_note_submit(sync->dev);
}

/* Reset a binary sync to unsignaled without lowering the payload. Zeroing
 * `value` would race a GPU acquire emitted by an earlier submit that re-reads
 * the slot at execution time (the runtime resets a binary wait-semaphore right
 * after vkQueueSubmit in IMMEDIATE mode), stalling the host on that acquire
 * forever. Instead raise the baseline, so "signaled" (value > reset_mark)
 * requires a fresh signal while the monotonic value stays put for any
 * in-flight acquire.
 *
 * The baseline must cover signals already *submitted*, not only completed
 * ones. The runtime resets right after submitting the wait, typically before
 * the GPU has run the signal it consumes (value = k-1, submit_seq = k). A
 * baseline of k-1 would make the sync read signaled again once that release
 * lands, and pending again at once; a later move of a binary wait then passes
 * its WAIT_PENDING on that stale state, swaps backings before the real next
 * signal has been emitted, and the moved acquire waits on the old slot for a
 * value that now goes to the new one. */
static void
sync_reset_data(struct nvkmd_nvrm_sync *sync)
{
   struct nvrm_sync_data *d = sync_data(sync);
   uint64_t v = __atomic_load_n(sync_value(sync), __ATOMIC_ACQUIRE);
   uint64_t submitted = __atomic_load_n(&d->submit_seq, __ATOMIC_ACQUIRE);
   __atomic_store_n(&d->reset_mark, MAX2(v, submitted), __ATOMIC_SEQ_CST);
}

static VkResult
nvkmd_nvrm_sync_signal(struct vk_device *_device,
                      struct vk_sync *_sync,
                      uint64_t value)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);

   sync_cpu_signal_data(sync, value);
   sync_trigger_fifo(sync->dev);

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvrm_sync_get_value(struct vk_device *_device,
                         struct vk_sync *_sync,
                         uint64_t *value)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);
   struct nvrm_sync_data *d = sync_data(sync);

   uint64_t v = __atomic_load_n(sync_value(sync), __ATOMIC_ACQUIRE);
   if (sync_is_timeline(_sync)) {
      *value = v;
   } else {
      uint64_t mark = __atomic_load_n(&d->reset_mark, __ATOMIC_ACQUIRE);
      *value = (v > mark) ? 1 : 0;
   }

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvrm_sync_reset(struct vk_device *_device,
                     struct vk_sync *_sync)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);

   assert(!sync_is_timeline(_sync));  /* reset is a non-timeline operation */
   sync_reset_data(sync);

   return VK_SUCCESS;
}

static bool
sync_wait_satisfied(const struct vk_sync_wait *waits, uint32_t wait_count,
                    enum vk_sync_wait_flags wait_flags)
{
   bool wait_any = wait_flags & VK_SYNC_WAIT_ANY;
   bool pending = wait_flags & VK_SYNC_WAIT_PENDING;
   bool all = true;

   for (uint32_t i = 0; i < wait_count; i++) {
      struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(waits[i].sync);

      /* The sync word is GPU-written into GART that is not mapped coherent, so
       * invalidate the CPU cache for the page before reading. Without this the
       * poll can spin forever on a stale cached value even though the GPU has
       * advanced it. No-op for COHERENT memory. */
      nvkmd_mem_sync_map_from_gpu(sync->mem, 0, sync->mem->size_B);

      struct nvrm_sync_data *d = sync_data(sync);

      /* The default resolves against the completed payload (value), advanced
       * when the GPU executes the release. WAIT_PENDING additionally accepts a
       * merely-submitted signal, so the runtime's submit-time wait
       * (vk_queue_submit_move_binary_waits_to_temps) doesn't deadlock waiting
       * for completion of work gated behind that same submit.
       *
       * Submission is tracked in submit_seq, advanced (CPU-side) when a signal
       * is emitted. But submit_seq is written through the signaller's mapping;
       * across a *separate* mapping of imported memory that CPU write may not be
       * visible, whereas the GPU-written value reaches every mapping. So take
       * the max: completion implies submission, and value covers the imported
       * case that submit_seq cannot. */
      uint64_t value = __atomic_load_n(sync_value(sync), __ATOMIC_ACQUIRE);
      uint64_t cur = value;
      if (pending) {
         uint64_t submitted = __atomic_load_n(&d->submit_seq, __ATOMIC_ACQUIRE);
         cur = MAX2(submitted, value);
      }

      bool reached;
      if (sync_is_timeline(waits[i].sync)) {
         reached = cur >= waits[i].wait_value;
      } else {
         /* Binary: signaled once the payload (or submitted count) has advanced
          * past the last reset baseline. */
         uint64_t mark = __atomic_load_n(&d->reset_mark, __ATOMIC_ACQUIRE);
         reached = cur > mark;
      }

      if (reached) {
         if (wait_any)
            return true;
      } else {
         all = false;
      }
   }

   return !wait_any && all;
}

/* Create a bare OS-event fd bound to the subdevice HOST non-stall interrupt,
 * used as the wake source for CPU waits. RM signals it on every HOST non-stall
 * interrupt (GPU semaphore release) and on every NV2080_CTRL_CMD_EVENT_SET_
 * TRIGGER_FIFO (CPU signal); the waiter re-checks its values on each wake. The
 * NV_ESC_ALLOC_OS_EVENT ioctl must run on the same fd being registered, so the
 * fd and its event are kept together and reused as a unit (see
 * sync_event_acquire). */
static int
sync_event_create(struct nvkmd_nvrm_dev *dev, NvHandle *hEvent_out)
{
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);
   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   int fd = open(rm.nodeName, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return -1;

   struct NvRmApi rmEv = rm;
   rmEv.fd = fd;
   if (nvRmApiAllocOsEvent(&rmEv, fd) != NV_OK) {
      close(fd);
      return -1;
   }

   NV0005_ALLOC_PARAMETERS eventParams = {
      .hParentClient = pdev->hClient,
      .hSrcResource = pdev->hSubdevice,
      .hClass = NV01_EVENT_OS_EVENT,
      .notifyIndex =
         NV2080_NOTIFIERS_FIFO_EVENT_MTHD |
         NV01_EVENT_NONSTALL_INTR |
         NV01_EVENT_WITHOUT_EVENT_DATA |
         NV01_EVENT_SUBDEVICE_SPECIFIC |
         DRF_NUM(0005, _NOTIFY_INDEX, _SUBDEVICE, 0),
      .data = (NvP64)(uintptr_t)fd,
   };
   NvHandle hEvent = 0;
   if (nvRmApiAlloc(&rm, pdev->hSubdevice, &hEvent, NV01_EVENT_OS_EVENT, &eventParams) != NV_OK) {
      nvRmApiFreeOsEvent(&rmEv, fd);
      close(fd);
      return -1;
   }

   *hEvent_out = hEvent;
   return fd;
}

static void
sync_event_destroy(struct nvkmd_nvrm_dev *dev, int fd, NvHandle hEvent)
{
   if (fd < 0)
      return;

   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);
   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   nvRmApiFree(&rm, hEvent);

   struct NvRmApi rmEv = rm;
   rmEv.fd = fd;
   nvRmApiFreeOsEvent(&rmEv, fd);
   close(fd);
}

/* Obtain a wake event for a CPU wait: reuse an idle one from the pool, or
 * create a fresh one if the pool is empty (the create path runs the RM ioctls
 * outside the lock). A reused event may carry a stale one-shot wake latch, so
 * the first poll on it can return immediately; the caller re-checks its values
 * on every wake, so that is harmless. Returns the fd, or -1 on failure. */
static int
sync_event_acquire(struct nvkmd_nvrm_dev *dev, NvHandle *hEvent_out)
{
   simple_mtx_lock(&dev->sync_mutex);
   if (dev->sync_events.size != 0) {
      struct nvkmd_nvrm_sync_event ev =
         util_dynarray_pop(&dev->sync_events, struct nvkmd_nvrm_sync_event);
      simple_mtx_unlock(&dev->sync_mutex);
      *hEvent_out = ev.hEvent;
      return ev.fd;
   }
   simple_mtx_unlock(&dev->sync_mutex);

   return sync_event_create(dev, hEvent_out);
}

/* Return a wake event to the pool for reuse. */
static void
sync_event_release(struct nvkmd_nvrm_dev *dev, int fd, NvHandle hEvent)
{
   if (fd < 0)
      return;

   struct nvkmd_nvrm_sync_event ev = { .fd = fd, .hEvent = hEvent };
   simple_mtx_lock(&dev->sync_mutex);
   util_dynarray_append_typed(&dev->sync_events,
                              struct nvkmd_nvrm_sync_event, ev);
   simple_mtx_unlock(&dev->sync_mutex);
}

/* A CPU wait that runs for seconds is almost always a lost signal. Say which
 * sync it is and where its counters stand, so a hang can be diagnosed from the
 * app's stderr instead of a debugger. Printed after STUCK_FIRST_NS and then
 * every STUCK_EVERY_NS; the wait itself carries on unchanged. */
#define STUCK_FIRST_NS (3ull * 1000000000ull)
#define STUCK_EVERY_NS (5ull * 1000000000ull)

static void
sync_wait_report_stuck(struct nvkmd_nvrm_dev *dev,
                       const struct vk_sync_wait *waits, uint32_t wait_count,
                       enum vk_sync_wait_flags wait_flags, uint64_t waited_ns,
                       bool with_channels)
{
   fprintf(stderr, "nvk/nvrm: CPU wait not satisfied after %.1f s "
           "(%u sync%s, %s%s)\n",
           waited_ns / 1e9, wait_count, wait_count == 1 ? "" : "s",
           (wait_flags & VK_SYNC_WAIT_ANY) ? "any" : "all",
           (wait_flags & VK_SYNC_WAIT_PENDING) ? ", pending" : "");
   for (uint32_t i = 0; i < wait_count; i++) {
      struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(waits[i].sync);
      struct nvrm_sync_data *d = sync_data(sync);
      fprintf(stderr, "nvk/nvrm:   [%u] %p (gpu 0x%" PRIx64 ") %s wait_value %" PRIu64
              ": value %" PRIu64 " submit_seq %" PRIu64
              " wait_seq %" PRIu64 " reset_mark %" PRIu64 "\n",
              i, (void *)sync, nvkmd_nvrm_sync_gpu_addr(waits[i].sync),
              sync_is_timeline(waits[i].sync) ? "timeline" : "binary",
              waits[i].wait_value,
              __atomic_load_n(sync_value(sync), __ATOMIC_ACQUIRE),
              __atomic_load_n(&d->submit_seq, __ATOMIC_ACQUIRE),
              __atomic_load_n(&d->wait_seq, __ATOMIC_ACQUIRE),
              __atomic_load_n(&d->reset_mark, __ATOMIC_ACQUIRE));
   }

   /* What the GPU is doing: whether each channel is idle, still working, or
    * stopped by an error, and the semaphore acquires it may be parked on. A
    * release of the waited-for value that shows as done, with the value still
    * short of it, means a later release wrote a lower value over it. */
   if (!with_channels)
      return;
   simple_mtx_lock(&dev->sync_mutex);
   util_dynarray_foreach(&dev->sync_channels, struct nvkmd_nvrm_channel *, it)
      nvkmd_nvrm_channel_report(*it);
   simple_mtx_unlock(&dev->sync_mutex);
}

/* Ring the doorbell of every channel with work the GPU hasn't completed.
 * Ringing it again is harmless; if a submission's doorbell reached the host
 * before its GPPut did, this is what gets the work running (see
 * chan_io_barrier() in nvkmd_nvrm_ctx.c). Returns how many it rang. */
static uint32_t
sync_kick_channels(struct nvkmd_nvrm_dev *dev)
{
   uint32_t kicked = 0;
   simple_mtx_lock(&dev->sync_mutex);
   util_dynarray_foreach(&dev->sync_channels, struct nvkmd_nvrm_channel *, it) {
      if (nvkmd_nvrm_channel_kick(*it))
         kicked++;
   }
   simple_mtx_unlock(&dev->sync_mutex);
   return kicked;
}

/* A channel RM has stopped with a robust-channel error never completes its
 * work again, so a CPU wait on anything it would signal can only hang. Report
 * it once and let the wait fail with VK_ERROR_DEVICE_LOST instead. */
static bool
sync_channel_lost(struct nvkmd_nvrm_dev *dev)
{
   bool lost = false;
   simple_mtx_lock(&dev->sync_mutex);
   util_dynarray_foreach(&dev->sync_channels, struct nvkmd_nvrm_channel *, it) {
      uint32_t rc = nvkmd_nvrm_channel_rc_status(*it);
      if (rc != 0 || __atomic_load_n(&(*it)->hung, __ATOMIC_ACQUIRE)) {
         fprintf(stderr, "nvk/nvrm: %s channel %p stopped (%s, RC error "
                 "status 0x%x); the device is lost\n",
                 (*it)->kind ? (*it)->kind : "?", (void *)*it,
                 (*it)->hung ? "hung" : "RC error", rc);
         nvkmd_nvrm_channel_report(*it);
         lost = true;
         break;
      }
   }
   simple_mtx_unlock(&dev->sync_mutex);
   return lost;
}

/* Hang detection, the counterpart of the job timeout Linux's DRM scheduler
 * gives nouveau (10 s): NVK on RM submits straight to the channels, with no
 * kernel scheduler to time a job out, so a channel parked for good (a
 * semaphore acquire that is never released, with no RC error) would keep
 * every CPU wait on it, and the process's exit, waiting forever.
 *
 * Progress is per device: the sum of the channels' completed fences. While
 * some channel has incomplete work and that sum has not moved for
 * hang_timeout_ns, every channel with incomplete work is stopped
 * (nvkmd_nvrm_channel_stop()), and waits then fail with
 * VK_ERROR_DEVICE_LOST. A channel waiting on a sibling that is still
 * completing work is not stopped. Called from every CPU wait loop; cheap
 * (one read per channel). Returns true if it stopped channels. */
bool
nvkmd_nvrm_dev_check_hang(struct nvkmd_nvrm_dev *dev)
{
   if (dev->hang_timeout_ns == 0)
      return false;

   bool stopped = false;
   uint64_t now = os_time_get_nano();
   simple_mtx_lock(&dev->sync_mutex);
   uint64_t progress = 0;
   bool busy = false;
   util_dynarray_foreach(&dev->sync_channels, struct nvkmd_nvrm_channel *, it) {
      if (nvkmd_nvrm_channel_lost(*it))
         continue;
      uint64_t done = nvkmd_nvrm_channel_completed(*it);
      progress += done;
      if (done < __atomic_load_n(&(*it)->wSeq, __ATOMIC_ACQUIRE))
         busy = true;
   }
   if (!busy || progress != dev->hang_progress) {
      dev->hang_progress = progress;
      dev->hang_progress_ns = now;
   } else if (now - dev->hang_progress_ns >= dev->hang_timeout_ns) {
      fprintf(stderr, "nvk/nvrm: no GPU progress for %.1f s with work "
              "queued; stopping the stalled channels (NVK_NVRM_HANG_TIMEOUT, "
              "0 turns this off)\n", (now - dev->hang_progress_ns) / 1e9);
      util_dynarray_foreach(&dev->sync_channels, struct nvkmd_nvrm_channel *, it) {
         if (nvkmd_nvrm_channel_lost(*it) ||
             nvkmd_nvrm_channel_completed(*it) >=
             __atomic_load_n(&(*it)->wSeq, __ATOMIC_ACQUIRE))
            continue;
         nvkmd_nvrm_channel_report(*it);
         nvkmd_nvrm_channel_stop(*it);
         stopped = true;
      }
      dev->hang_progress_ns = now;
   }
   simple_mtx_unlock(&dev->sync_mutex);
   return stopped;
}

static VkResult
sync_wait_impl(struct nvkmd_nvrm_dev *dev,
               uint32_t wait_count,
               const struct vk_sync_wait *waits,
               enum vk_sync_wait_flags wait_flags,
               uint64_t abs_timeout_ns)
{
   if (wait_count == 0)
      return VK_SUCCESS;
   if (sync_wait_satisfied(waits, wait_count, wait_flags))
      return VK_SUCCESS;
   if (abs_timeout_ns == 0)
      return VK_TIMEOUT;

   /* WAIT_PENDING resolves against submitted values rather than the completed
    * value the word carries, so there is no GPU wake event for it: sleep on
    * the device's futex word, which every emitted or CPU signal bumps. */
   bool pending = wait_flags & VK_SYNC_WAIT_PENDING;
   NvHandle hEvent = 0;
   int evFd = pending ? -1 : sync_event_acquire(dev, &hEvent);
   /* A completion wait without a wake event re-checks as often as before. */
   uint64_t futex_cap_ns = pending ? 100000000ull : NVRM_SYNC_POLL_US * 1000ull;
   if (pending) {
      for (uint32_t i = 0; i < wait_count; i++) {
         if (to_nvkmd_nvrm_sync(waits[i].sync)->dedicated)
            futex_cap_ns = NVRM_SYNC_POLL_US * 1000ull;
      }
      __atomic_add_fetch(&dev->sync_pending_waiters, 1, __ATOMIC_SEQ_CST);
   }

   VkResult result;
   const uint64_t wait_start = os_time_get_nano();
   uint64_t next_report = wait_start + STUCK_FIRST_NS;
   uint32_t reports = 0;
   uint32_t kicked = 0;
   for (;;) {
      uint32_t gen = __atomic_load_n(&dev->sync_submit_gen, __ATOMIC_SEQ_CST);
      if (sync_wait_satisfied(waits, wait_count, wait_flags)) {
         /* Report a recovery, so a run shows whether a lost doorbell was the
          * cause of a stall: printed only if the stall was reported and the
          * wait then completed after the channels were rung again. */
         if (kicked > 0) {
            fprintf(stderr, "nvk/nvrm: CPU wait completed %.1f s in, after "
                    "%u doorbell%s rung again, which points to a lost "
                    "doorbell\n",
                    (os_time_get_nano() - wait_start) / 1e9, kicked,
                    kicked == 1 ? " was" : "s were");
         }
         result = VK_SUCCESS;
         break;
      }

      nvkmd_nvrm_dev_check_hang(dev);
      if (sync_channel_lost(dev)) {
         result = VK_ERROR_DEVICE_LOST;
         break;
      }

      int64_t now = os_time_get_nano();
      if ((uint64_t)now >= abs_timeout_ns) {
         result = VK_TIMEOUT;
         break;
      }
      if ((uint64_t)now >= next_report) {
         /* Channel state on the first report, then every sixth (30 s). */
         sync_wait_report_stuck(dev, waits, wait_count, wait_flags,
                                (uint64_t)now - wait_start,
                                reports++ % 6 == 0);
         /* After the report, so it shows the state before the kick. */
         uint32_t n = sync_kick_channels(dev);
         if (n > 0) {
            fprintf(stderr, "nvk/nvrm: rang the doorbell of %u channel%s "
                    "with incomplete work again\n", n, n == 1 ? "" : "s");
         }
         kicked += n;
         next_report = (uint64_t)now + STUCK_EVERY_NS;
      }

      /* Unsigned, so a near-UINT64_MAX (effectively infinite) timeout doesn't
       * overflow into a negative span and collapse the wait into a tight spin;
       * each path caps the span to its own re-check interval anyway. */
      uint64_t remaining_ns = abs_timeout_ns - (uint64_t)now;
      if (evFd >= 0) {
         /* Cap the block so a missed wakeup still re-checks the values. */
         uint64_t budget_ms = remaining_ns / 1000000;
         if (budget_ms > 100)
            budget_ms = 100;
         struct pollfd pfd = { .fd = evFd, .events = POLLIN | POLLPRI };
         poll(&pfd, 1, budget_ms > 0 ? (int)budget_ms : 1);
      } else {
         /* Capped like the event path, so the stuck reports still run. */
         uint64_t span_ns = MIN2(remaining_ns, futex_cap_ns);
         uint64_t deadline = (uint64_t)now + span_ns;
         struct timespec ts = {
            .tv_sec = deadline / 1000000000ull,
            .tv_nsec = deadline % 1000000000ull,
         };
         futex_wait(&dev->sync_submit_gen, (int32_t)gen, &ts);
      }
   }

   if (pending)
      __atomic_sub_fetch(&dev->sync_pending_waiters, 1, __ATOMIC_SEQ_CST);
   sync_event_release(dev, evFd, hEvent);

   return result;
}

static VkResult
nvkmd_nvrm_sync_wait_many(struct vk_device *_device,
                         uint32_t wait_count,
                         const struct vk_sync_wait *waits,
                         enum vk_sync_wait_flags wait_flags,
                         uint64_t abs_timeout_ns)
{
   struct nvk_device *vkDev = container_of(_device, struct nvk_device, vk);
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(vkDev->nvkmd);

   return sync_wait_impl(dev, wait_count, waits, wait_flags, abs_timeout_ns);
}

static VkResult
nvkmd_nvrm_sync_import_opaque_fd(struct vk_device *device,
                                struct vk_sync *_sync,
                                int fd)
{
   struct nvk_device *vkDev = container_of(device, struct nvk_device, vk);
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(vkDev->nvkmd);
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);

   /* The opaque fd carries the semaphore-word backing memory. Import it and
    * map it for CPU access. */
   struct nvkmd_mem *mem = NULL;
   VkResult vkRes = nvkmd_dev_import_dma_buf(&dev->base, NULL, fd, &mem);
   if (vkRes != VK_SUCCESS)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   if (mem->map == NULL) {
      void *mapOut = NULL;
      vkRes = nvkmd_mem_map(mem, NULL, NVKMD_MEM_MAP_RDWR, NULL, &mapOut);
      if (vkRes != VK_SUCCESS) {
         nvkmd_mem_unref(mem);
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }
   }

   /* Swap in the imported mem, dropping the old backing. */
   sync_release_backing(sync);
   sync->mem = mem;
   sync->offset = 0;
   sync->dedicated = true;

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvrm_sync_export_opaque_fd(struct vk_device *device,
                                struct vk_sync *_sync,
                                int *fd)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);

   /* Only dedicated (shareable) syncs own their backing memory; a pooled slot
    * shares a page with other syncs and can't be handed out. */
   if (sync->mem == NULL || !sync->dedicated)
      return vk_errorf(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "sync is not exportable");

   return nvkmd_mem_export_dma_buf(sync->mem, NULL, fd);
}

static VkResult
nvkmd_nvrm_sync_move(struct vk_device *_device,
                    struct vk_sync *_dst,
                    struct vk_sync *_src)
{
   struct nvkmd_nvrm_sync *dst = to_nvkmd_nvrm_sync(_dst);
   struct nvkmd_nvrm_sync *src = to_nvkmd_nvrm_sync(_src);

   if (src->dedicated) {
      /* A dedicated (shareable/imported) sync's identity is its backing memory,
       * which it may share with an external semaphore -- so it must not be
       * relocated. Hand dst a *reference* to the same backing (so the moved
       * wait's GPU acquire reads the live payload) and leave src bound to it,
       * merely reset. Reset only raises reset_mark and never lowers value, so
       * dst's acquire still sees the signalled value, and because src keeps the
       * shared memory a later signal of the external semaphore is still
       * observed through src. */
      sync_release_backing(dst);
      dst->mem = nvkmd_mem_ref(src->mem);
      dst->offset = src->offset;
      dst->dedicated = true;
      /* The fence context stays with src, which keeps the memory too. */

      sync_reset_data(src);
      return VK_SUCCESS;
   }

   /* Pooled src: its slot is fungible, so swap backings. dst takes src's slot
    * (with any in-flight GPU signal targeting it) and src takes dst's old slot,
    * reset to unsignaled. Keeps both syncs valid without allocating. */
   struct nvkmd_mem *tmpMem = dst->mem;
   uint64_t tmpOffset = dst->offset;
   bool tmpDedicated = dst->dedicated;
   struct nvrm_fence_backing *tmpFence = dst->fence;

   dst->mem = src->mem;
   dst->offset = src->offset;
   dst->dedicated = src->dedicated;
   dst->fence = src->fence;

   src->mem = tmpMem;
   src->offset = tmpOffset;
   src->dedicated = tmpDedicated;
   src->fence = tmpFence;

   if (src->mem != NULL)
      sync_reset_data(src);

   return VK_SUCCESS;
}


void
nvkmd_nvrm_sync_cpu_signal(struct vk_sync *_sync, uint64_t value)
{
   struct nvkmd_nvrm_sync *sync = vk_sync_as_nvkmd_nvrm_sync(_sync);
   if (sync == NULL || sync->mem == NULL)
      return;

   sync_cpu_signal_data(sync, value);
   sync_trigger_fifo(sync->dev);
}

/* CPU view of the 64-bit payload a GPU acquire/release on this sync reads or
 * writes (diagnostics, see nvkmd_nvrm_channel_report). */
const volatile uint64_t *
nvkmd_nvrm_sync_cpu_word(struct vk_sync *_sync)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);
   return sync_value(sync);
}

uint64_t
nvkmd_nvrm_sync_gpu_addr(struct vk_sync *_sync)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);
   uint64_t addr = sync->mem->va->addr + sync->offset;
   if (sync->dedicated)
      addr += sync_dedicated_value_offset(nvkmd_nvrm_pdev(sync->dev->base.pdev));
   return addr;
}

/* Value a GPU release writes to signal this sync. For a binary sync this is a
 * fresh sequence number: the payload only ever increases, so a later reset
 * (which raises reset_mark, never lowers value) cannot retroactively break an
 * acquire that paired with this signal. Either way submit_seq is advanced now,
 * at emit time, so WAIT_PENDING sees the signal as submitted before the GPU
 * release executes and writes `value`. */
uint64_t
nvkmd_nvrm_sync_gpu_signal_value(struct vk_sync *_sync, uint64_t value)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);
   struct nvrm_sync_data *d = sync_data(sync);
   uint64_t v;
   if (sync_is_timeline(_sync)) {
      sync_record_submit(d, value);
      v = value;
   } else {
      v = __atomic_add_fetch(&d->submit_seq, 1, __ATOMIC_SEQ_CST);
   }
   sync_note_submit(sync->dev);
   return v;
}

/* Value a GPU acquire waits for to consume a signal of this sync. Binary
 * semaphore signal/wait operations are 1:1 and ordered, so the Nth wait pairs
 * the Nth signal; acquiring >= the wait's own sequence number therefore matches
 * exactly the value that signal writes, regardless of which is emitted first
 * (wait-before-signal just stalls the host until the signal lands). The
 * counters live in the (possibly shared) backing memory so an imported sync's
 * two ends stay in lockstep. */
uint64_t
nvkmd_nvrm_sync_gpu_wait_value(struct vk_sync *_sync, uint64_t value)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);
   if (sync_is_timeline(_sync))
      return value;
   return __atomic_add_fetch(&sync_data(sync)->wait_seq, 1, __ATOMIC_SEQ_CST);
}


/*
 * sync_file export and import (Quasar R-18, docs/gpu-fences.md)
 *
 * The kernel (nvidia-modeset's fence ops) watches a dedicated sync's payload
 * slot through an RM semaphore surface over its page and turns values into
 * Renga sync_file fences; or sets the slot when an imported sync_file
 * signals. NVIDIA's user space does the same through nvidia-drm on Linux.
 */

/* NVKMS-KAPI's semaphore-surface import parameters
 * (nvkms-kapi-private.h, struct NvKmsKapiPrivImportSemaphoreSurfaceParams),
 * passed through to the kernel. */
struct nvrm_kapi_semsurf_params {
   NvHandle hClient;
   NvHandle hSemaphoreSurface;
   NvU64 semaphoreSurfaceSize;
};
static_assert(sizeof(struct nvrm_kapi_semsurf_params) == 16,
              "NvKmsKapiPrivImportSemaphoreSurfaceParams layout");

struct nvrm_fence_backing {
   struct nvkmd_nvrm_dev *dev;
   struct NvRmSemSurf *semSurf;
   uint32_t ctx;  /* fence context on pdev->kmsFd, 0 if none */
};

static void
sync_fence_backing_destroy(void *_fb)
{
   struct nvrm_fence_backing *fb = _fb;
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(fb->dev->base.pdev);
   if (fb->ctx != 0) {
      nv_haiku_kms_fence_ctx_destroy params = { .handle = fb->ctx };
      if (ioctl(pdev->kmsFd, NV_HAIKU_KMS_FENCE_CTX_DESTROY, &params,
                sizeof(params)) < 0)
         fprintf(stderr, "nvk/nvrm: FENCE_CTX_DESTROY failed: %s\n",
                 strerror(errno));
   }
   if (fb->semSurf != NULL)
      nvRmSemSurfDestroy(fb->semSurf);
   free(fb);
}

/* The sync's fence context, made on first use. */
static VkResult
sync_fence_backing(struct vk_device *device, struct nvkmd_nvrm_sync *sync,
                   struct nvrm_fence_backing **fb_out)
{
   struct nvkmd_nvrm_dev *dev = sync->dev;
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);

   if (sync->fence != NULL) {
      *fb_out = sync->fence;
      return VK_SUCCESS;
   }
   assert(pdev->kmsFd >= 0 && sync->dedicated);

   struct nvrm_fence_backing *fb = calloc(1, sizeof(*fb));
   if (fb == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   fb->dev = dev;

   NV_STATUS nvRes = nvRmSemSurfCreateForMem(dev, sync->mem, &fb->semSurf);
   if (nvRes != NV_OK) {
      sync_fence_backing_destroy(fb);
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "semaphore surface for a sync: 0x%08x (%s)",
                       (unsigned)nvRes, nvkmd_nvrm_status_str(nvRes));
   }

   /* RM checks a surface's waiters from a GPU-wide non-stall event for the
    * notify index it is bound to; the channel only has to exist when
    * binding (sem_surf.c). Any channel of this device will do. */
   NvHandle hChannel = 0;
   simple_mtx_lock(&dev->sync_mutex);
   if (util_dynarray_num_elements(&dev->sync_channels,
                                  struct nvkmd_nvrm_channel *) > 0)
      hChannel = (*util_dynarray_element(&dev->sync_channels,
                                         struct nvkmd_nvrm_channel *, 0))->hChannel;
   simple_mtx_unlock(&dev->sync_mutex);
   NvU32 notify = NV2080_NOTIFIERS_FIFO_EVENT_MTHD;
   nvRes = hChannel != 0
         ? nvRmSemSurfBindChannel(fb->semSurf, hChannel, 1, &notify)
         : NV_ERR_INVALID_STATE;
   if (nvRes != NV_OK) {
      sync_fence_backing_destroy(fb);
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "binding a sync's semaphore surface: 0x%08x (%s)",
                       (unsigned)nvRes, nvkmd_nvrm_status_str(nvRes));
   }

   struct nvrm_kapi_semsurf_params kapi = {
      .hClient = pdev->hClient,
      .hSemaphoreSurface = fb->semSurf->hSemSurf,
      .semaphoreSurfaceSize = sync->mem->size_B,
   };
   nv_haiku_kms_fence_ctx_create params = {
      .gpuId = pdev->gpuId,
      .index = pdev->syncValueSlot,
      .nvkmsParams = (uint64_t)(uintptr_t)&kapi,
      .nvkmsParamsSize = sizeof(kapi),
   };
   if (ioctl(pdev->kmsFd, NV_HAIKU_KMS_FENCE_CTX_CREATE, &params,
             sizeof(params)) < 0) {
      int err = errno;
      sync_fence_backing_destroy(fb);
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "FENCE_CTX_CREATE failed: %s", strerror(err));
   }
   fb->ctx = params.handle;

   sync->fence = fb;
   *fb_out = fb;
   return VK_SUCCESS;
}

static VkResult
nvkmd_nvrm_sync_export_sync_file(struct vk_device *device,
                                 struct vk_sync *_sync,
                                 int *sync_file)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(sync->dev->base.pdev);
   assert(!sync_is_timeline(_sync));

   /* The runtime creates syncs it may export as shareable. */
   if (!sync->dedicated)
      return vk_errorf(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "sync is not exportable");

   struct nvrm_fence_backing *fb;
   VkResult result = sync_fence_backing(device, sync, &fb);
   if (result != VK_SUCCESS)
      return result;

   /* The current event is the last signal submitted. Exporting consumes it
    * as a wait would (the runtime resets the semaphore next), so wait_seq
    * moves past it: the Nth GPU wait must still pair with the Nth signal. */
   struct nvrm_sync_data *d = sync_data(sync);
   uint64_t point = __atomic_load_n(&d->submit_seq, __ATOMIC_ACQUIRE);
   uint64_t waited = __atomic_load_n(&d->wait_seq, __ATOMIC_ACQUIRE);
   while (point > waited &&
          !__atomic_compare_exchange_n(&d->wait_seq, &waited, point, true,
                                       __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE))
      ;

   nv_haiku_kms_fence_create params = {
      .context = fb->ctx,
      .waitValue = point,
   };
   if (ioctl(pdev->kmsFd, NV_HAIKU_KMS_FENCE_CREATE, &params,
             sizeof(params)) < 0)
      return vk_errorf(device, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "FENCE_CREATE failed: %s", strerror(errno));

   *sync_file = params.fd;
   return VK_SUCCESS;
}

static VkResult
nvkmd_nvrm_sync_import_sync_file(struct vk_device *device,
                                 struct vk_sync *_sync,
                                 int sync_file)
{
   struct nvkmd_nvrm_sync *sync = to_nvkmd_nvrm_sync(_sync);
   struct nvkmd_nvrm_dev *dev = sync->dev;
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);
   assert(!sync_is_timeline(_sync));

   if (sync_file < 0) {
      sync_cpu_signal_data(sync, 1);
      sync_trigger_fifo(dev);
      return VK_SUCCESS;
   }

   /* A fresh page whose one signal completes when the sync_file signals:
    * the kernel then sets the payload to 1 (any value is past the
    * pre-wait value 0). The runtime imports sync_files into temporary
    * syncs, so nothing else uses the old backing. */
   struct nvkmd_mem *mem;
   VkResult result = sync_alloc_dedicated(dev, &mem);
   if (result != VK_SUCCESS)
      return vk_error(device, result);
   sync_release_backing(sync);
   sync->mem = mem;
   sync->offset = 0;
   sync->dedicated = true;

   struct nvrm_fence_backing *fb;
   result = sync_fence_backing(device, sync, &fb);
   if (result != VK_SUCCESS)
      return result;

   __atomic_store_n(&sync_data(sync)->submit_seq, 1, __ATOMIC_SEQ_CST);
   nv_haiku_kms_fence_wait params = {
      .context = fb->ctx,
      .fd = sync_file,
      .preWaitValue = 0,
      .postWaitValue = 1,
   };
   if (ioctl(pdev->kmsFd, NV_HAIKU_KMS_FENCE_WAIT, &params,
             sizeof(params)) < 0)
      return vk_errorf(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "FENCE_WAIT failed: %s", strerror(errno));

   /* The runtime closes sync_file; the kernel holds its fence. */
   sync_note_submit(dev);
   return VK_SUCCESS;
}

void
nvkmd_nvrm_fences_probe(struct nvkmd_nvrm_pdev *pdev)
{
   const struct NV2080_CTRL_FB_GET_SEMAPHORE_SURFACE_LAYOUT_PARAMS *layout =
      &pdev->semSurfLayout;

   /* Where shareable syncs keep their payload, with or without fences. */
   uint64_t slot_size = layout->size != 0 ? layout->size : 32;
   pdev->syncValueSlot = DIV_ROUND_UP(sizeof(struct nvrm_sync_data), slot_size);
   if (layout->size == 0)
      pdev->semSurfLayout.size = slot_size;
   pdev->kmsFd = -1;

   const char *env = getenv("NVK_NVRM_SYNC_FILE");
   if (env != NULL && strcmp(env, "0") == 0)
      return;

   /* 32-bit semaphores would need the max-submitted word kept as well. */
   if (!(layout->caps &
         NV2080_CTRL_FB_GET_SEMAPHORE_SURFACE_LAYOUT_CAPS_64BIT_SEMAPHORES_SUPPORTED))
      return;

   int fd = open("/dev/" NVIDIA_MODESET_DEVICE_NAME, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return;
   nv_haiku_kms_fence_caps caps = { .gpuId = pdev->gpuId };
   if (ioctl(fd, NV_HAIKU_KMS_GET_FENCE_CAPS, &caps, sizeof(caps)) < 0 ||
       !caps.supported || caps.stride != slot_size) {
      /* An older kernel driver, no syncobj module, or a layout this code
       * does not expect: no sync_file support, as before. */
      if (getenv("NVK_NVRM_DEBUG") != NULL)
         fprintf(stderr, "nvk/nvrm: no kernel fences (supported %u, stride "
                 "%" PRIu64 "): sync_file export and import off\n",
                 caps.supported, (uint64_t)caps.stride);
      close(fd);
      return;
   }
   pdev->kmsFd = fd;
}

struct vk_sync_type
nvkmd_nvrm_sync_get_type(struct nvkmd_nvrm_pdev *pdev)
{
   struct vk_sync_type type = {
      .size = sizeof(struct nvkmd_nvrm_sync),
      .features = VK_SYNC_FEATURE_BINARY |
                  VK_SYNC_FEATURE_GPU_WAIT |
                  VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_CPU_SIGNAL |
                  VK_SYNC_FEATURE_WAIT_PENDING |
                  VK_SYNC_FEATURE_CPU_WAIT |
                  VK_SYNC_FEATURE_TIMELINE,
      .init = nvkmd_nvrm_sync_init,
      .finish = nvkmd_nvrm_sync_finish,
      .signal = nvkmd_nvrm_sync_signal,
      .get_value = nvkmd_nvrm_sync_get_value,
      .reset = nvkmd_nvrm_sync_reset,
      .move = nvkmd_nvrm_sync_move,
      .wait_many = nvkmd_nvrm_sync_wait_many,
      .import_opaque_fd = nvkmd_nvrm_sync_import_opaque_fd,
      .export_opaque_fd = nvkmd_nvrm_sync_export_opaque_fd,
   };
   if (pdev->kmsFd >= 0) {
      type.import_sync_file = nvkmd_nvrm_sync_import_sync_file;
      type.export_sync_file = nvkmd_nvrm_sync_export_sync_file;
   }
   return type;
}
