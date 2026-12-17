#pragma once

#include <drivers/Drivers.h>
#include <OS.h>


#define NVIDIA_MODESET_DEVICE_NAME "nvidia-modeset"


enum {
	NV_HAIKU_KMS_BASE = B_DEVICE_OP_CODES_END + 1,

	// Haiku's own ops, far above the NVKMS ioctl numbers (below 0x100),
	// which are passed on to nvKmsIoctl() as base + NVKMS_IOCTL_*.

	// Kernel-only: return the NvHaikuKmsDeviceHandle behind a descriptor
	// (KmsDevice.cpp).
	NV_HAIKU_KMS_GET_HANDLE = NV_HAIKU_KMS_BASE + 0x10000,

	// On a descriptor used as an NVKMS "unicast event" (NOTIFY_VBLANK):
	// how many notifications arrived since the last call, and the time of
	// the newest, then mark the descriptor not readable until the next one.
	// Buffer: nv_haiku_kms_unicast_events. A repeating vblank request
	// (NvKmsNotifyVblankRequest::repeat) is read this way once per wakeup.
	NV_HAIKU_KMS_TAKE_UNICAST_EVENTS = NV_HAIKU_KMS_BASE + 0x10001,

	// Semaphore-surface fences (docs/gpu-fences.md, Renga R-18), as
	// nvidia-drm's DRM_IOCTL_NVIDIA_SEMSURF_* on Linux. A fence context
	// watches one slot of an RM semaphore surface (NV_SEMAPHORE_SURFACE)
	// that the caller allocated; its fences are Renga sync objects
	// (<drivers/syncobj_module.h>) that signal when the slot reaches a
	// value, or with B_TIMED_OUT after their timeout. Contexts belong to
	// the descriptor they were created on and are destroyed with it. The
	// descriptor also answers DRM_IOCTL_SYNCOBJ_* with its own handle
	// table, which FENCE_ATTACH and FENCE_WAIT name handles in.
	// All of them take user addresses only.

	// Buffer: nv_haiku_kms_fence_caps. Whether a GPU supports them.
	NV_HAIKU_KMS_GET_FENCE_CAPS = NV_HAIKU_KMS_BASE + 0x10010,
	// Buffer: nv_haiku_kms_fence_ctx_create.
	NV_HAIKU_KMS_FENCE_CTX_CREATE = NV_HAIKU_KMS_BASE + 0x10011,
	// Buffer: nv_haiku_kms_fence_ctx_destroy. Pending fences of the
	// context signal with B_CANCELED.
	NV_HAIKU_KMS_FENCE_CTX_DESTROY = NV_HAIKU_KMS_BASE + 0x10012,
	// Buffer: nv_haiku_kms_fence_create. A sync_file descriptor.
	NV_HAIKU_KMS_FENCE_CREATE = NV_HAIKU_KMS_BASE + 0x10013,
	// Buffer: nv_haiku_kms_fence_attach. The fence into a sync object.
	NV_HAIKU_KMS_FENCE_ATTACH = NV_HAIKU_KMS_BASE + 0x10014,
	// Buffer: nv_haiku_kms_fence_wait. When a sync_file or sync object
	// fence signals, the context's slot is set to a value (import).
	NV_HAIKU_KMS_FENCE_WAIT = NV_HAIKU_KMS_BASE + 0x10015,
};

// The longest fence timeout, and the one 0 asks for: nvidia-drm's
// NV_DRM_SEMAPHORE_SURFACE_FENCE_MAX_TIMEOUT_MS.
#define NV_HAIKU_KMS_FENCE_MAX_TIMEOUT_MS	5000

typedef struct {
	uint32		gpuId;			// in: RM GPU ID
	uint32		supported;		// out: 1 if the fence ops work on it
	uint64		stride;			// out: bytes between semaphore slots
	uint64		maxSubmittedOffset;	// out: of the max submitted word in a
								// slot (GPUs with 32-bit semaphores)
} nv_haiku_kms_fence_caps;

typedef struct {
	uint32		gpuId;			// in
	uint32		handle;			// out: the context, for this descriptor
	uint64		index;			// in: the slot in the surface
	uint64		nvkmsParams;	// in: user address of a
								// struct NvKmsKapiPrivImportSemaphoreSurfaceParams
	uint64		nvkmsParamsSize;	// in: its size
} nv_haiku_kms_fence_ctx_create;

typedef struct {
	uint32		handle;			// in
	uint32		reserved;
} nv_haiku_kms_fence_ctx_destroy;

typedef struct {
	uint32		context;		// in
	uint32		timeoutMs;		// in: 0 or above the maximum: the maximum
	uint64		waitValue;		// in: signals once the slot reaches it
	int32		fd;				// out: a sync_file descriptor (close on exec)
	uint32		reserved;
} nv_haiku_kms_fence_create;

typedef struct {
	uint32		context;		// in
	uint32		timeoutMs;		// in: as for FENCE_CREATE
	uint64		waitValue;		// in
	uint32		syncobj;		// in: a DRM sync object handle of this
								// descriptor
	uint32		reserved;
	uint64		point;			// in: timeline point, 0 for a binary one
} nv_haiku_kms_fence_attach;

typedef struct {
	uint32		context;		// in
	int32		fd;				// in: a sync_file descriptor, or -1 to use
								// syncobj and point
	uint32		syncobj;		// in
	uint32		reserved;
	uint64		point;			// in
	uint64		preWaitValue;	// in: once the fence signalled and the slot
								// reached this value...
	uint64		postWaitValue;	// in: ...the slot is set to this one (not 0)
} nv_haiku_kms_fence_wait;

typedef struct {
	uint32		count;		// notifications since the last call; more than one
							// means vblanks went by unread
	uint32		reserved;
	bigtime_t	time;		// system_time() when the newest one arrived
} nv_haiku_kms_unicast_events;
