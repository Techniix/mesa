/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef NVKMD_NVRM_H
#define NVKMD_NVRM_H 1

#include "nvkmd/nvkmd.h"
#include "util/vma.h"
#include "util/u_dynarray.h"
#include "util/simple_mtx.h"
#include "vk_sync.h"
/* Mesa's drf.h (through nv_push.h) and NVIDIA's nvmisc.h (through the RM
 * headers) both define DRF_MASK, over the same "hi:lo" fields (64-bit and
 * 32-bit masks). Whichever comes second has always won; dropping the first
 * one's before the second keeps that and the redefinition warning away. */
#if defined(__NV_MISC_H) && !defined(__NVHW_DRF_H__)
#undef DRF_MASK		/* nvmisc.h came first: drf.h's will win */
#endif
#include "nv_push.h"
#ifndef __NV_MISC_H
#undef DRF_MASK		/* nvmisc.h comes below: its own will win */
#endif

#include <sys/types.h>

#include "nvRmApi.h"

#include "nvtypes.h"
#include "ctrl/ctrl2080/ctrl2080fb.h" // NV2080_CTRL_CMD_FB_GET_SEMAPHORE_SURFACE_LAYOUT

/* The part of the GPU's VA space NVK's buffers go in. It starts above 8 GiB
 * so nothing is ever mapped under the shader local and shared memory windows
 * NVK places at 0xff000000 and (Hopper and later) 4 GiB; see
 * nvkmd_nvrm_alloc_va(). It ends where the nouveau backend's does.
 */
#define NVKMD_NVRM_VA_START (1ull << 33)
#define NVKMD_NVRM_VA_END   (1ull << 39)

struct nvrm_ws_bo;
struct nvrm_ws_context;
struct nvrm_ws_device;

struct nvkmd_nvrm_pdev {
   struct nvkmd_pdev base;

   struct vk_sync_type syncobj_sync_type;
   const struct vk_sync_type *sync_types[2];

   char *devName;
   int ctlFd;
   int devFd;
   NvHandle hClient;
   NvHandle hDevice;
   NvHandle hSubdevice;
   NvHandle hUsermode;
   struct NvRmApiMapping usermodeMap;
   NvHandle hVaSpace;
   struct NV2080_CTRL_FB_GET_SEMAPHORE_SURFACE_LAYOUT_PARAMS semSurfLayout;
   uint32_t channelClass;
   /* Compressible PTE kinds are used (kmd_info.has_compression). */
   bool compression;
   uint32_t gpuId;

   /* Semaphore-surface fences (sync_file export/import, Quasar R-18): an
    * nvidia-modeset descriptor whose kernel has the fence ops, or -1. */
   int kmsFd;
   /* The semaphore-surface slot a shareable sync's payload lives in: the
    * first one past its nvrm_sync_data header, whose words RM owns in
    * slot 0 (see nvkmd_nvrm_sync.c). Byte offset = slot * layout size. */
   uint32_t syncValueSlot;

   uint32_t numClasses;
   uint32_t *classList;
};

NVKMD_DECL_SUBCLASS(pdev, nvrm);

VkResult nvkmd_nvrm_try_create_pdev(struct _drmDevice *drm_device,
                                       struct vk_object_base *log_obj,
                                       enum nvk_debug debug_flags,
                                       struct nvkmd_pdev **pdev_out);

/* Number of cmdBuf ring slots: how many submissions may be in flight before
 * flush() has to wait for the oldest to retire. */
#define NVRM_CTX_CMDBUF_SLOTS 32

struct nvkmd_nvrm_dev {
   struct nvkmd_dev base;
   struct hash_table *mappings;

   /* Pool of plain semaphore words backing non-shareable vk_syncs. Each page
    * is one GART allocation sliced into fixed-size slots handed out by index;
    * pages grow lazily and are freed only at device teardown. Shareable syncs
    * get their own dedicated mem instead so they can be exported. */
   simple_mtx_t sync_mutex;
   struct util_dynarray sync_pages;  /* struct nvkmd_nvrm_sync_page * */
   /* Idle (fd, hEvent) wake-event pairs kept for reuse across CPU waits, so a
    * wait need not open/alloc/free an OS event every time. Guarded by
    * sync_mutex. */
   struct util_dynarray sync_events;  /* struct nvkmd_nvrm_sync_event */
   /* Channels that can access pool slots (every exec and bind channel), and
    * freed slots waiting for those channels to retire the work that may still
    * use them (see nvkmd_nvrm_retire.h). Both guarded by sync_mutex. */
   struct util_dynarray sync_channels;  /* struct nvkmd_nvrm_channel * */
   struct util_dynarray sync_retiring;  /* struct nvrm_retire_entry * */
   bool sync_retire_reported;
   /* Futex word for VK_SYNC_WAIT_PENDING waits: bumped whenever a sync of
    * this device is signalled from the CPU or gets a GPU signal emitted, and
    * woken while sync_pending_waiters is non-zero. */
   uint32_t sync_submit_gen;
   uint32_t sync_pending_waiters;
   /* Hang detection (nvkmd_nvrm_dev_check_hang()): a device whose channels
    * have queued work and have all made no progress for hang_timeout_ns
    * (NVK_NVRM_HANG_TIMEOUT seconds, default 10, 0 = off) has its stalled
    * channels stopped. hang_progress is the sum of every channel's
    * completed fence, hang_progress_ns when it last changed or the device
    * was idle. Guarded by sync_mutex. */
   uint64_t hang_timeout_ns;
   uint64_t hang_progress;
   uint64_t hang_progress_ns;
};

NVKMD_DECL_SUBCLASS(dev, nvrm);

VkResult nvkmd_nvrm_create_dev(struct nvkmd_pdev *pdev,
                                  struct vk_object_base *log_obj,
                                  struct nvkmd_dev **dev_out);


VkResult
nvkmd_nvrm_enum_pdev(struct vk_object_base *log_obj,
                     enum nvk_debug debug_flags,
                     nvkmd_enum_pdev_visitor visitor,
                     void *arg);


struct nvkmd_nvrm_mem {
   struct nvkmd_mem base;
   NvHandle hMemoryPhys;
   bool isSystemMem;

   /* For VK_EXT_external_memory_host imports: the application-owned host
    * pointer backing this memory. When non-NULL, map() returns it directly
    * instead of asking RM for a CPU mapping. */
   void *userptr;
};

NVKMD_DECL_SUBCLASS(mem, nvrm);

VkResult nvkmd_nvrm_alloc_mem(struct nvkmd_dev *dev,
                                 struct vk_object_base *log_obj,
                                 uint64_t size_B, uint64_t align_B,
                                 enum nvkmd_mem_flags flags,
                                 struct nvkmd_mem **mem_out);

VkResult nvkmd_nvrm_alloc_tiled_mem(struct nvkmd_dev *dev,
                                       struct vk_object_base *log_obj,
                                       uint64_t size_B, uint64_t align_B,
                                       uint8_t pte_kind, uint16_t tile_mode,
                                       enum nvkmd_mem_flags flags,
                                       struct nvkmd_mem **mem_out);

VkResult nvkmd_nvrm_import_dma_buf(struct nvkmd_dev *dev,
                                      struct vk_object_base *log_obj,
                                      int fd, struct nvkmd_mem **mem_out);

VkResult nvkmd_nvrm_import_userptr(struct nvkmd_dev *dev,
                                      struct vk_object_base *log_obj,
                                      void *userptr, uint64_t size_B,
                                      enum nvkmd_mem_flags flags,
                                      struct nvkmd_mem **mem_out);

/* A byte range [start, end) tracked in nvkmd_nvrm_va::bound. */
struct nvkmd_nvrm_va_range {
   uint64_t start;
   uint64_t end;
};

struct nvkmd_nvrm_va {
   struct nvkmd_va base;
   NvHandle hMemoryPhys;
   NvHandle hMemoryVirt;
   /* Sorted, non-overlapping byte ranges currently mapped into this VA by the
    * sparse bind ctx (struct nvkmd_nvrm_va_range). NV_MEMORY_MAPPER's MAP
    * rejects an already-mapped range and UNMAP rejects an unmapped one, so the
    * bind ctx consults this to UNMAP exactly the live overlap before a MAP. */
   struct util_dynarray bound;
};

NVKMD_DECL_SUBCLASS(va, nvrm);

bool nvkmd_nvrm_user_setting_bool(const char *key, bool def);

/* What RM needs to give memory a PTE kind NIL chose (Turing and later):
 * the allocation type and NVOS32 attr bits, and the kind's uncompressed
 * equivalent (itself for an uncompressed kind). False for a kind this
 * back end does not know. */
struct nvkmd_nvrm_kind {
   uint32_t type;
   uint32_t attr;
   uint8_t uncompressed;
   bool compressible;
};
bool nvkmd_nvrm_kind_info(uint8_t pte_kind, struct nvkmd_nvrm_kind *out);

VkResult nvkmd_nvrm_alloc_va(struct nvkmd_dev *dev,
                                struct vk_object_base *log_obj,
                                enum nvkmd_va_flags flags, uint8_t pte_kind,
                                uint64_t size_B, uint64_t align_B,
                                uint64_t fixed_addr, struct nvkmd_va **va_out);

/* GPFIFO channel plumbing shared by the exec and bind contexts: a cmdBuf slot
 * ring written through `push`, the GPFIFO and doorbell userD, a fence sem for
 * non-blocking slot recycling, the RC-error notifier and an OS wake event.
 * Built by nvrm_channel_init(); both contexts emit host SEM acquire/release +
 * non-stall interrupt methods into it and submit via the same helpers. */
/* Diagnostics only: the most recent host semaphore methods emitted on a
 * channel, so a CPU wait that stalls can say what the GPU is parked on (see
 * nvkmd_nvrm_channel_report). Written and read under dev->sync_mutex. */
#define NVRM_CHAN_SEM_LOG 16

struct nvkmd_nvrm_sem_record {
   /* CPU view of the 64-bit payload, or NULL if there is none. Only read
    * while fence > the channel's completed fence: until then the backing
    * memory stays allocated (pool pages live until device teardown, and
    * freed sync memory is retired only past the channel's work). */
   const volatile uint64_t *word;
   uint64_t addr;   /* GPU VA of the payload */
   uint64_t value;  /* acquire: waits for payload >= value; release: writes it */
   uint64_t fence;  /* channel fence (wSeq) of the submit cycle carrying it */
};

struct nvkmd_nvrm_channel {
   struct nvkmd_nvrm_dev *dev;
   const char *kind;  /* "exec", "copy", "vdec" or "bind", for diagnostics */
   struct nvkmd_nvrm_sem_record acqLog[NVRM_CHAN_SEM_LOG];
   struct nvkmd_nvrm_sem_record relLog[NVRM_CHAN_SEM_LOG];
   uint32_t acqLogNext;
   uint32_t relLogNext;
   struct nvkmd_mem *notifier;
   struct nvkmd_mem *userD;
   struct nvkmd_mem *gpFifo;
   struct nvkmd_mem *cmdBuf;
   struct nvkmd_mem *sem;
   NvHandle hCtxDma;
   NvHandle hChannel;
   int osEvent;
   NvHandle hEvent;
   uint64_t wSeq;
   uint64_t gpGet;
   uint64_t gpPut;
   struct nv_push push;
   /* Dwords of the current cmdBuf slot already turned into GP entries this
    * submit cycle, so acquire methods (emitted before the execs) and
    * release/fence methods (after) become separate GP entries. */
   uint32_t cmdBufSubmittedDw;
   /* cmdBuf is a ring of NVRM_CTX_CMDBUF_SLOTS fixed-size slots so flush()
    * needn't block: each submit cycle uses one slot, tagged with the fence
    * (wSeq) that retires it, and a slot is reused only once that fence has
    * completed. */
   uint32_t cmdBufCurSlot;
   uint64_t cmdBufSlotFence[NVRM_CTX_CMDBUF_SLOTS];
   /* GPPut right after each slot's submit cycle. Once that slot's fence has
    * completed, the host has fetched every GP entry before this position, so
    * it bounds GPFIFO reuse without trusting USERD GPGet (see
    * chan_retired_gp_get). */
   uint32_t cmdBufSlotGpPut[NVRM_CTX_CMDBUF_SLOTS];
   /* Set (atomically) once nvkmd_nvrm_channel_stop() has stopped the
    * channel as hung: it never completes its work again, as after an RC
    * error, whether or not RM's error notifier shows one yet. */
   bool hung;
};

struct nvkmd_nvrm_exec_ctx {
   struct nvkmd_ctx base;
   struct nvkmd_nvrm_channel chan;
   struct {
	   NvHandle hCopy;
	   NvHandle hEng2d;
	   NvHandle hEng3d;
	   NvHandle hM2mf;
	   NvHandle hCompute;
	   NvHandle hVdec;	/* NVDEC object, on a video decode channel */
   } subchannels;
};

NVKMD_DECL_SUBCLASS(ctx, nvrm_exec);

struct NvRmSemSurf;

/* One queued semaphore acquire (wait) or release (signal) on the bind channel,
 * captured at wait()/signal() time and emitted in flush(). */
struct nvkmd_nvrm_bind_sem {
   const volatile uint64_t *word;  /* CPU view, for diagnostics */
   uint64_t addr;
   uint64_t value;
};

/* One queued NV_MEMORY_MAPPER paging op, captured at bind() time. */
struct nvkmd_nvrm_bind_op {
   bool unmap;
   NvHandle hVirtualMemory;
   uint64_t virtualOffset;
   NvHandle hPhysicalMemory;  /* 0 for unmap */
   uint64_t physicalOffset;
   uint64_t size;
   uint32_t dmaFlags;         /* NVOS46 map flags (page kind, cache snoop); 0 for unmap */
};

struct nvkmd_nvrm_bind_ctx {
   struct nvkmd_ctx base;
   struct nvkmd_nvrm_channel chan;

   /* NV_MEMORY_MAPPER performs the MAP/UNMAP off-channel; the channel and the
    * mapper rendezvous through two slots (GO, DONE) of this semaphore surface.
    * This is the one place the nvrm backend uses a semsurf -- the sync path is
    * event-object based. */
   struct NvRmSemSurf *semSurf;
   struct nvkmd_mem *notifyMem;   /* NV_MEMORY_MAPPER_NOTIFICATION */
   NvHandle hMemMapper;
   uint32_t mapperQueueSize;
   uint64_t rendezvousSeq;        /* monotonic GO/DONE value, one per chunk */

   /* Accumulated across wait()/bind()/signal() and emitted by flush(). */
   struct util_dynarray waits;    /* struct nvkmd_nvrm_bind_sem */
   struct util_dynarray signals;  /* struct nvkmd_nvrm_bind_sem */
   struct util_dynarray ops;      /* struct nvkmd_nvrm_bind_op */
};

NVKMD_DECL_SUBCLASS(ctx, nvrm_bind);

VkResult nvkmd_nvrm_create_ctx(struct nvkmd_dev *dev,
                                  struct vk_object_base *log_obj,
                                  enum nvkmd_engines engines,
                                  struct nvkmd_ctx **ctx_out);

struct nvrm_fence_backing;

struct nvkmd_nvrm_sync {
   struct vk_sync base;
   struct nvkmd_nvrm_dev *dev;
   /* The backing slot (nvrm_sync_data: payload word + binary coordination
    * header): `mem` plus a byte `offset`. For pooled (non-shareable) syncs
    * `mem` is a device pool page and `offset` selects the slot; for shareable
    * syncs `mem` is dedicated and offset 0. */
   struct nvkmd_mem *mem;
   uint64_t offset;
   bool dedicated;
   /* A dedicated sync's kernel fence context and RM semaphore surface,
    * made on its first sync_file export or import. */
   struct nvrm_fence_backing *fence;
};

/* Opens the nvidia-modeset descriptor and checks for the kernel's fence
 * ops; leaves pdev->kmsFd -1 when there are none. */
void nvkmd_nvrm_fences_probe(struct nvkmd_nvrm_pdev *pdev);

void
nvkmd_nvrm_sync_finish(struct vk_device *device,
                       struct vk_sync *sync);

/* Free every semaphore-word pool page. Called from device teardown. */
void
nvkmd_nvrm_sync_pool_finish(struct nvkmd_nvrm_dev *dev);

/* CPU-signal an nvkmd_nvrm vk_sync to `value` (timeline) or signaled (binary)
 * and wake any blocked CPU waiters via the FIFO trigger. Used as a bridge by
 * the bind ctx (no GPU release path); a no-op for syncs of another type. */
void
nvkmd_nvrm_sync_cpu_signal(struct vk_sync *sync, uint64_t value);

/* GPU-side accessors used by the submission path to emit in-channel SEM
 * acquire (wait) and release (signal) for a sync. The signal and wait values
 * are split: for a binary sync each hands out a fresh sequence number (see
 * nvkmd_nvrm_sync.c) so the payload is monotonic and a post-submit reset can
 * never lower it beneath an in-flight acquire. */
uint64_t nvkmd_nvrm_sync_gpu_addr(struct vk_sync *sync);

struct nvkmd_nvrm_channel;
/* Register/unregister a channel whose host SEM methods may name sync-pool
 * slots, so freed slots are not reused while it may still access them.
 * Registration fails only when out of memory. */
bool nvkmd_nvrm_sync_register_channel(struct nvkmd_nvrm_dev *dev,
                                      struct nvkmd_nvrm_channel *chan);
void nvkmd_nvrm_sync_unregister_channel(struct nvkmd_nvrm_dev *dev,
                                        struct nvkmd_nvrm_channel *chan);
/* The channel fence it has completed, and the fence by which it will have
 * executed everything emitted so far (submitted or still in its push). */
uint64_t nvkmd_nvrm_channel_completed(const struct nvkmd_nvrm_channel *chan);
uint32_t nvkmd_nvrm_channel_rc_status(const struct nvkmd_nvrm_channel *chan);
void nvkmd_nvrm_channel_report(const struct nvkmd_nvrm_channel *chan);
bool nvkmd_nvrm_channel_kick(struct nvkmd_nvrm_channel *chan);
bool nvkmd_nvrm_channel_lost(const struct nvkmd_nvrm_channel *chan);
void nvkmd_nvrm_channel_stop(struct nvkmd_nvrm_channel *chan);
bool nvkmd_nvrm_dev_check_hang(struct nvkmd_nvrm_dev *dev);
const volatile uint64_t *nvkmd_nvrm_sync_cpu_word(struct vk_sync *sync);
uint64_t nvkmd_nvrm_channel_retire_point(const struct nvkmd_nvrm_channel *chan);
uint64_t nvkmd_nvrm_sync_gpu_signal_value(struct vk_sync *sync, uint64_t value);
uint64_t nvkmd_nvrm_sync_gpu_wait_value(struct vk_sync *sync, uint64_t value);

static inline bool
vk_sync_type_is_nvkmd_nvrm_sync(const struct vk_sync_type *type)
{
   return type->finish == nvkmd_nvrm_sync_finish;
}

static inline struct nvkmd_nvrm_sync *
vk_sync_as_nvkmd_nvrm_sync(struct vk_sync *sync)
{
   if (!vk_sync_type_is_nvkmd_nvrm_sync(sync->type))
      return NULL;

   return container_of(sync, struct nvkmd_nvrm_sync, base);
}

struct vk_sync_type
nvkmd_nvrm_sync_get_type(struct nvkmd_nvrm_pdev *pdev);


static inline void
nvkmd_nvrm_dev_api_ctl(struct nvkmd_nvrm_pdev *pdev, struct NvRmApi *rm)
{
   rm->fd = pdev->ctlFd;
   rm->hClient = pdev->hClient;
   rm->nodeName = pdev->devName;
}

#endif /* NVKMD_DRM_H */
