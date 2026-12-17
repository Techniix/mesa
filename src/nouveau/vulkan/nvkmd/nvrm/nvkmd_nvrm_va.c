/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvrm.h"
#include "nvkmd_nvrm_log.h"

#include "util/bitscan.h"
#include "util/u_memory.h"
#include "vk_log.h"

#include <inttypes.h>

#include "class/cl50a0.h" // NV50_MEMORY_VIRTUAL


/* PTE kinds NIL picks on Turing and later (nil/image.rs,
 * tu102_choose_pte_kind() and gb202_choose_pte_kind(); values from
 * dev_mmu.h). For each, the allocation type and attributes from which RM
 * chooses that same kind (memmgrChooseKind_TU102() and
 * memmgrChooseKindCompressZ_TU102()); the caller checks RM's choice
 * (params.format). The uncompressed kinds keep the attributes this back
 * end always used. */
#define KIND_ZS(depth, format, ztype, packing)                     \
   (DRF_DEF(OS32, _ATTR, _DEPTH, depth) |                          \
    DRF_DEF(OS32, _ATTR, _FORMAT, format) |                        \
    DRF_DEF(OS32, _ATTR, _Z_TYPE, ztype) |                         \
    DRF_DEF(OS32, _ATTR, _ZS_PACKING, packing))

bool
nvkmd_nvrm_kind_info(uint8_t pte_kind, struct nvkmd_nvrm_kind *out)
{
   const uint32_t none = DRF_DEF(OS32, _ATTR, _COMPR, _NONE);
   const uint32_t required = DRF_DEF(OS32, _ATTR, _COMPR, _REQUIRED);
   const uint32_t z16 = KIND_ZS(_16, _PITCH, _FIXED, _Z16);
   const uint32_t s8 = KIND_ZS(_8, _PITCH, _FIXED, _S8);
   const uint32_t s8z24 = KIND_ZS(_32, _BLOCK_LINEAR, _FIXED, _S8Z24);
   const uint32_t zf32 = KIND_ZS(_64, _BLOCK_LINEAR, _FLOAT, _Z32_X24S8);
   const uint32_t z24s8 = KIND_ZS(_32, _BLOCK_LINEAR, _FIXED, _Z24S8);

   switch (pte_kind) {
   case 0x00: /* none: RM chooses (generic memory) */
   case 0x06: /* GENERIC_MEMORY */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_IMAGE, 0, pte_kind, false };
      return true;
   case 0x01: /* Z16 */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_DEPTH, z16 | none, 0x01, false };
      return true;
   case 0x02: /* S8 */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_STENCIL, s8 | none, 0x02, false };
      return true;
   case 0x03: /* S8Z24 */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_STENCIL, s8z24 | none, 0x03, false };
      return true;
   case 0x04: /* ZF32_X24S8 */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_DEPTH, zf32 | none, 0x04, false };
      return true;
   case 0x05: /* Z24S8 */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_STENCIL, z24s8 | none, 0x05, false };
      return true;
   case 0x08: /* GENERIC_MEMORY_COMPRESSIBLE */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_IMAGE, required, 0x06, true };
      return true;
   case 0x09: /* GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_IMAGE,
         DRF_DEF(OS32, _ATTR, _COMPR, _DISABLE_PLC_ANY), 0x06, true };
      return true;
   case 0x0a: /* S8_COMPRESSIBLE_DISABLE_PLC */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_STENCIL, s8 | required, 0x02, true };
      return true;
   case 0x0b: /* Z16_COMPRESSIBLE_DISABLE_PLC */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_DEPTH, z16 | required, 0x01, true };
      return true;
   case 0x0c: /* S8Z24_COMPRESSIBLE_DISABLE_PLC */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_STENCIL, s8z24 | required, 0x03, true };
      return true;
   case 0x0d: /* ZF32_X24S8_COMPRESSIBLE_DISABLE_PLC */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_DEPTH, zf32 | required, 0x04, true };
      return true;
   case 0x0e: /* Z24S8_COMPRESSIBLE_DISABLE_PLC */
      *out = (struct nvkmd_nvrm_kind) { NVOS32_TYPE_STENCIL, z24s8 | required, 0x05, true };
      return true;
   default:
      return false;
   }
}

VkResult
nvkmd_nvrm_alloc_va(struct nvkmd_dev *_dev,
                       struct vk_object_base *log_obj,
                       enum nvkmd_va_flags flags, uint8_t pte_kind,
                       uint64_t size_B, uint64_t align_B,
                       uint64_t fixed_addr, struct nvkmd_va **va_out)
{
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(_dev);
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);

   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   struct nvkmd_nvrm_va *va = CALLOC_STRUCT(nvkmd_nvrm_va);
   if (va == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   const uint32_t min_align_B = _dev->pdev->bind_align_B;
   size_B = align64(size_B, min_align_B);

   assert(util_is_power_of_two_or_zero64(align_B));
   align_B = MAX2(align_B, min_align_B);

   assert((fixed_addr == 0) == !(flags & NVKMD_VA_ALLOC_FIXED));

   va->base.ops = &nvkmd_nvrm_va_ops;
   va->base.dev = &dev->base;
   va->base.flags = flags;
   va->base.pte_kind = pte_kind;
   va->base.size_B = size_B;
   util_dynarray_init(&va->bound, NULL);

	/* Keep every allocation above the shader memory windows. NVK puts the
	 * compute local memory window at 0xff000000 and, on Hopper and later, the
	 * shared memory window at 4 GiB (nvk_cmd_dispatch.c, nvk_cmd_draw.c), and
	 * relies on nothing being mapped there. The nouveau backend allocates
	 * from the top of its heap, so it never gets near them; RM allocates
	 * from the bottom of the VA space, so once enough memory is in use a
	 * buffer lands inside a window. A shader that then reads or writes that
	 * buffer (NVK's own query copy shader, for one) dies with an SM warp
	 * exception, "Invalid Address Space", and the channel stops. */
	NvHandle hMemoryVirt = 0;
	NV_MEMORY_ALLOCATION_PARAMS params = {
		.owner = pdev->hClient,
		.type = NVOS32_TYPE_IMAGE,
		.flags =
			NVOS32_ALLOC_FLAGS_VIRTUAL |
			NVOS32_ALLOC_FLAGS_USE_BEGIN_END |
			((align_B != 0) ? NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE : 0) |
			/* Sparse residency: unmapped pages must be non-faulting (read as
			 * zero) rather than raising a GPU page fault, and UNMAP restores
			 * that sparse PTE instead of a faulting hole. */
			((flags & NVKMD_VA_SPARSE) ? NVOS32_ALLOC_FLAGS_SPARSE : 0),
		.rangeLo = NVKMD_NVRM_VA_START,
		.rangeHi = NVKMD_NVRM_VA_END - 1,
		.size = size_B,
		.alignment = align_B,
		.hVASpace = pdev->hVaSpace,
	};
	struct nvkmd_nvrm_kind kind;
	if (!nvkmd_nvrm_kind_info(pte_kind, &kind)) {
		nvkmd_va_free(&va->base);
		return vk_errorf(log_obj, VK_ERROR_UNKNOWN,
		                 "unsupported pte_kind(%#x)", pte_kind);
	}
	if (pte_kind != 0) {
		params.type = kind.type;
		params.attr |= kind.attr;
	}
	/* Compressible kinds need big (64 KiB) GPU pages on every GPU this
	 * back end drives (RM allows small-page compression only on GB10B). */
	if (kind.compressible)
		params.attr |= DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _BIG);

   NV_STATUS nvRes = nvRmApiAlloc(&rm, pdev->hDevice, &hMemoryVirt, NV50_MEMORY_VIRTUAL, &params);
   if (nvRes != NV_OK) {
      VkResult vkRes = nvkmd_nvrm_error(log_obj, nvRes,
                                        "nvRmApiAlloc(NV50_MEMORY_VIRTUAL)");
      nvkmd_va_free(&va->base);
      return vkRes;
   }
   if (pte_kind != 0 && params.format != pte_kind) {
      nvkmd_va_free(&va->base);
      return vk_errorf(log_obj, VK_ERROR_UNKNOWN,
                       "params.format(%#x) != pte_kind(%#x)",
                       params.format, pte_kind);
   }
   va->hMemoryVirt = hMemoryVirt;
   va->base.addr = params.offset;

   *va_out = &va->base;

   return VK_SUCCESS;
}

static void
nvkmd_nvrm_va_free(struct nvkmd_va *_va)
{
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(_va->dev);
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);
   struct nvkmd_nvrm_va *va = nvkmd_nvrm_va(_va);

   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   nvRmApiFree(&rm, va->hMemoryVirt);

   util_dynarray_fini(&va->bound);

   FREE(va);
}

static VkResult
nvkmd_nvrm_va_bind_mem(struct nvkmd_va *_va,
                          struct vk_object_base *log_obj,
                          uint64_t va_offset_B,
                          struct nvkmd_mem *_mem,
                          uint64_t mem_offset_B,
                          uint64_t range_B)
{
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(_va->dev);
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);
   struct nvkmd_nvrm_va *va = nvkmd_nvrm_va(_va);
   struct nvkmd_nvrm_mem *mem = nvkmd_nvrm_mem(_mem);

   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   NvU32 gpuMapFlags = 0;
   gpuMapFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_KIND, _VIRTUAL);
   if (mem->isSystemMem) {
      gpuMapFlags |= DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
   } else {
      gpuMapFlags |= DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _DISABLE);
   }
   NvU64 dmaOffset = va_offset_B;
   NV_STATUS nvRes = nvRmApiMapMemoryDma(&rm, pdev->hDevice, va->hMemoryVirt, mem->hMemoryPhys, mem_offset_B, range_B, gpuMapFlags, &dmaOffset);
   if (nvRes != NV_OK)
      return nvkmd_nvrm_error(log_obj, nvRes, "nvRmApiMapMemoryDma");

   va->hMemoryPhys = mem->hMemoryPhys;

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvrm_va_unbind(struct nvkmd_va *_va,
                        struct vk_object_base *log_obj,
                        uint64_t va_offset_B,
                        uint64_t range_B)
{
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(_va->dev);
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);
   struct nvkmd_nvrm_va *va = nvkmd_nvrm_va(_va);

   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   NV_STATUS nvRes = nvRmApiUnmapMemoryDma(&rm, pdev->hDevice, va->hMemoryVirt, va->hMemoryPhys, 0, va_offset_B);
   if (nvRes != NV_OK)
      return nvkmd_nvrm_error(log_obj, nvRes, "nvRmApiUnmapMemoryDma");

   va->hMemoryPhys = 0;

   return VK_SUCCESS;
}

const struct nvkmd_va_ops nvkmd_nvrm_va_ops = {
   .free = nvkmd_nvrm_va_free,
   .bind_mem = nvkmd_nvrm_va_bind_mem,
   .unbind = nvkmd_nvrm_va_unbind,
};
