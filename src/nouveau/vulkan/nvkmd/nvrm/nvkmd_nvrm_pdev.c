/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvrm.h"
#include "nvkmd_nvrm_log.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "util/cache_ops.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/u_memory.h"
#include "vk_log.h"

#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include "class/cl0080.h" // NV01_DEVICE_0
#include "class/cl2080.h" // NV20_SUBDEVICE_0
#include "class/cl90f1.h" // FERMI_VASPACE_A
#include "class/clc461.h" // TURING_USERMODE_A

// CHANNEL_GPFIFO
#include "class/cl506f.h"
#include "class/cl906f.h"
#include "class/cla06f.h"
#include "class/cla16f.h"
#include "class/cla26f.h"
#include "class/clb06f.h"
#include "class/clc06f.h"
#include "class/clc36f.h"
#include "class/clc46f.h"
#include "class/clc56f.h"
#include "class/clc86f.h"
#include "class/clc96f.h"
#include "class/clca6f.h"

// DMA_COPY
#include "class/clc4b0.h" // video decoder classes, Turing to Blackwell
#include "class/clc6b0.h"
#include "class/clc7b0.h"
#include "class/clc9b0.h"
#include "class/clcdb0.h"
#include "class/clcfb0.h"
#include "class/cla0b5.h"
#include "class/clb0b5.h"
#include "class/clc0b5.h"
#include "class/clc1b5.h"
#include "class/clc3b5.h"
#include "class/clc5b5.h"
#include "class/clc6b5.h"
#include "class/clc7b5.h"
#include "class/clc8b5.h"
#include "class/clc9b5.h"
#include "class/clcab5.h"

// FERMI_TWOD_A
#include "class/cl902d.h"

// 3D
#include "class/cl9097.h"
#include "class/cla097.h"
#include "class/cla197.h"
#include "class/clb097.h"
#include "class/clb197.h"
#include "class/clc097.h"
#include "class/clc197.h"
#include "class/clc397.h"
#include "class/clc597.h"
#include "class/clc697.h"
#include "class/clc797.h"
#include "class/clc997.h"
#include "class/clcb97.h"
#include "class/clcd97.h"
#include "class/clce97.h"

// INLINE_TO_MEMORY
#include "class/cla140.h"
#include "class/clcd40.h"

// COMPUTE
#include "class/cla0c0.h"
#include "class/cla1c0.h"
#include "class/clb0c0.h"
#include "class/clb1c0.h"
#include "class/clc0c0.h"
#include "class/clc1c0.h"
#include "class/clc3c0.h"
#include "class/clc4c0.h"
#include "class/clc5c0.h"
#include "class/clc6c0.h"
#include "class/clc7c0.h"
#include "class/clc9c0.h"
#include "class/clcbc0.h"
#include "class/clcdc0.h"
#include "class/clcec0.h"

// USERMODE
#include "class/clc361.h"
#include "class/clc461.h"
#include "class/clc661.h"

#include "ctrl/ctrl0000/ctrl0000gpu.h" // NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
#include "ctrl/ctrl0080/ctrl0080gr.h" // NV0080_CTRL_GR_GET_INFO_V2
#include "ctrl/ctrl0080/ctrl0080gpu.h" // NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2
#include "ctrl/ctrl2080/ctrl2080gr.h" // NV2080_CTRL_CMD_GR_GET_GPC_MASK
#include "ctrl/ctrl2080/ctrl2080mc.h" // NV2080_CTRL_CMD_MC_GET_ARCH_INFO
#include "ctrl/ctrl2080/ctrl2080gpu.h" // NV2080_CTRL_CMD_GPU_GET_NAME_STRING

#define NV_MAX_GPUS 32


static uint32_t sChannelClasses[] = {
	BLACKWELL_CHANNEL_GPFIFO_B,
	BLACKWELL_CHANNEL_GPFIFO_A,
	HOPPER_CHANNEL_GPFIFO_A,
	AMPERE_CHANNEL_GPFIFO_A,
	TURING_CHANNEL_GPFIFO_A,
	VOLTA_CHANNEL_GPFIFO_A,
	PASCAL_CHANNEL_GPFIFO_A,
	MAXWELL_CHANNEL_GPFIFO_A,
	KEPLER_CHANNEL_GPFIFO_C,
	KEPLER_CHANNEL_GPFIFO_B,
	KEPLER_CHANNEL_GPFIFO_A,
	GF100_CHANNEL_GPFIFO,
	NV50_CHANNEL_GPFIFO
};

static uint32_t sSubchannelCopyClasses[] = {
	BLACKWELL_DMA_COPY_B,
	BLACKWELL_DMA_COPY_A,
	HOPPER_DMA_COPY_A,
	AMPERE_DMA_COPY_B,
	AMPERE_DMA_COPY_A,
	TURING_DMA_COPY_A,
	VOLTA_DMA_COPY_A,
	PASCAL_DMA_COPY_B,
	PASCAL_DMA_COPY_A,
	MAXWELL_DMA_COPY_A,
	KEPLER_DMA_COPY_A
};

/* NVDEC, newest first. Only Turing and later: NVK's video decode needs GSP
 * (as the nouveau path does), which is the only way Quasar runs anyway. */
static uint32_t sVideoDecoderClasses[] = {
	NVCFB0_VIDEO_DECODER,	/* Blackwell GB20x */
	NVCDB0_VIDEO_DECODER,	/* Blackwell GB10x */
	NVC9B0_VIDEO_DECODER,	/* Ada */
	NVC7B0_VIDEO_DECODER,	/* Ampere GA10x */
	NVC6B0_VIDEO_DECODER,	/* Ampere GA100 */
	NVC4B0_VIDEO_DECODER,	/* Turing */
};

static uint32_t sSubchannelEng2dClasses[] = {
	FERMI_TWOD_A,
};

static uint32_t sSubchannelEng3dClasses[] = {
	BLACKWELL_B,
	BLACKWELL_A,
	HOPPER_A,
	ADA_A,
	AMPERE_B,
	AMPERE_A,
	TURING_A,
	VOLTA_A,
	PASCAL_B,
	PASCAL_A,
	MAXWELL_B,
	MAXWELL_A,
	KEPLER_B,
	KEPLER_A,
	FERMI_A,
};

static uint32_t sSubchannelM2mfClasses[] = {
	BLACKWELL_INLINE_TO_MEMORY_A,
	KEPLER_INLINE_TO_MEMORY_B,
};

static uint32_t sSubchannelComputeClasses[] = {
	BLACKWELL_COMPUTE_B,
	BLACKWELL_COMPUTE_A,
	HOPPER_COMPUTE_A,
	ADA_COMPUTE_A,
	AMPERE_COMPUTE_B,
	AMPERE_COMPUTE_A,
	TURING_COMPUTE_A,
	VOLTA_COMPUTE_B,
	VOLTA_COMPUTE_A,
	PASCAL_COMPUTE_B,
	PASCAL_COMPUTE_A,
	MAXWELL_COMPUTE_B,
	MAXWELL_COMPUTE_A,
	KEPLER_COMPUTE_B,
	KEPLER_COMPUTE_A,
};

static uint32_t sUsermodeClasses[] = {
//	HOPPER_USERMODE_A, // need NV_HOPPER_USERMODE_A_PARAMS
	TURING_USERMODE_A,
	VOLTA_USERMODE_A,
};


/*
 * Shader model for a chipset, mirroring sm_for_chipset() in
 * winsys/nouveau_device.c for the Turing+ chips NVIDIA RM supports.
 *
 * NAK's instruction encoding and latency tables, and the shared-memory
 * carveouts below, are keyed on this value, so it must agree with what the
 * nouveau path uses. RM's NV0080_CTRL_GR_INFO_INDEX_SM_VERSION is not
 * trusted on its own: the 570.x SDK defines no SM 12.0 value (it first
 * appears in 575.51.02), and on GB205 (RTX 5070) RM reports 0xa04, which
 * would be decoded as SM 104 and made NAK emit code that rendered garbage.
 * Returns 0 for chipsets this table doesn't know.
 */
static uint8_t
nvkmd_nvrm_sm_for_chipset(uint16_t chipset)
{
   if (chipset >= 0x1b0)
      return 120; /* GB20x */
   else if (chipset >= 0x1a0)
      return 100; /* GB10x */
   else if (chipset >= 0x190)
      return 89;  /* AD10x */
   else if (chipset >= 0x180)
      return 90;  /* GH100 */
   else if (chipset == 0x17b)
      return 87;
   else if (chipset >= 0x172)
      return 86;
   else if (chipset >= 0x170)
      return 80;
   else if (chipset >= 0x160)
      return 75;  /* TU10x */
   return 0;
}

/*
 * Mirrors max_warps_per_mp_for_sm() in winsys/nouveau_device.c for Turing+.
 * Returns 0 when unknown.
 */
static uint8_t
nvkmd_nvrm_max_warps_per_mp_for_sm(uint8_t sm)
{
   switch (sm) {
   case 75:
      return 32;
   case 86:
   case 87:
   case 89:
   case 120:
      return 48;
   case 80:
   case 90:
   case 100:
   case 104:
      return 64;
   default:
      return 0;
   }
}

/*
 * NVK sizes shader local memory (TLS) from warps-per-SM and SMs-per-TPC:
 * an under-estimate makes threads' scratch overlap, an over-estimate only
 * wastes memory. Take the larger of RM's value and nouveau's table.
 */
static uint32_t
nvkmd_nvrm_pick_max(const char *what, uint32_t rmValue, uint32_t tableValue)
{
   if (tableValue != 0 && tableValue != rmValue) {
      fprintf(stderr, "nvk/nvrm: RM reports %s %u, nouveau table says %u; "
              "using %u\n", what, rmValue, tableValue,
              MAX2(rmValue, tableValue));
   }
   return MAX2(rmValue, tableValue);
}

static int
compare_uint32(const void* a, const void* b)
{
	uint32_t int_a = *((uint32_t*)a);
	uint32_t int_b = *((uint32_t*)b);

	if (int_a == int_b)
		return 0;
	else if (int_a < int_b)
		return -1;
	return 1;
}


static bool
nvkmd_nvrm_pdev_is_class_supported(struct nvkmd_nvrm_pdev *pdev, uint32_t hClass)
{
	uint32_t *hClassPtr = (uint32_t*)bsearch(&hClass, pdev->classList, pdev->numClasses, sizeof(uint32_t), compare_uint32);
	return hClassPtr != NULL;
}

static uint32_t
nvkmd_nvrm_pdev_find_supported_class(struct nvkmd_nvrm_pdev *pdev, uint32_t numCandidates, uint32_t *candidates)
{
	for (uint32_t i = 0; i < numCandidates; i++) {
		uint32_t candidate = candidates[i];
		if (nvkmd_nvrm_pdev_is_class_supported(pdev, candidate))
			return candidate;
	}
	return 0;
}


/* Logs the failing call verbatim with its NV_STATUS, maps it to a VkResult and
 * unwinds to `error:`. See nvkmd_nvrm_log.h. */
#define NV_CHECK(call) NVRM_CHECK(call)


/* Populate the per-SM shared-memory configuration table from info->sm. The DRM
 * winsys does this in nouveau_device.c's init_shared_mem_sizes(), but that
 * winsys isn't linked here, so this is a faithful port. NAK indexes
 * sm_smem_sizes_kB[] when filling a compute QMD and reads max_smem_per_wg_kB;
 * leaving the table empty makes it panic on the first dispatch. */
/* Thread blocks resident per SM, for nv_device_info::max_blocks_per_mp
 * (Mesa 26.3). Same table as max_blocks_per_mp_for_sm() in the nouveau
 * winsys (nouveau_device.c), which isn't linked here; values from the CUDA
 * programming guide's "Compute Capabilities". */
static uint8_t
nvkmd_nvrm_max_blocks_per_mp(uint8_t sm)
{
   switch (sm) {
   case 10: case 11: case 12: case 13: case 20: case 21:
      return 8;
   case 30: case 32: case 35: case 37: case 75: case 86: case 87:
      return 16;
   case 89: case 110: case 120:
      return 24;
   case 50: case 52: case 53: case 60: case 61: case 62: case 70: case 72:
   case 80: case 90: case 100:
      return 32;
   default:
      /* The smallest known value, as the nouveau winsys does. */
      return 8;
   }
}

static void
nvkmd_nvrm_init_shared_mem_sizes(struct nv_device_info *info)
{
   if (info->sm >= 80) {
      const uint16_t ampere_shared_mem[10] =
         { 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 };

      if (info->sm >= 120) {
         info->sm_smem_size_count = 6;
      } else if (info->sm >= 90) {
         info->sm_smem_size_count = 10;
      } else if (info->sm == 80 || info->sm == 87) {
         info->sm_smem_size_count = 8;
      } else if (info->sm == 89 || info->sm == 86) {
         info->sm_smem_size_count = 6;
      } else {
         UNREACHABLE("Unknown shared memory support for SM.");
      }

      assert(info->sm_smem_size_count <= ARRAY_SIZE(ampere_shared_mem));
      typed_memcpy(info->sm_smem_sizes_kB, ampere_shared_mem,
                   info->sm_smem_size_count);
      STATIC_ASSERT(ARRAY_SIZE(ampere_shared_mem) <=
                    ARRAY_SIZE(info->sm_smem_sizes_kB));
   } else if (info->sm >= 75) {
      /* Turing: 32 KB or 64 KB shared memory carveouts. */
      info->sm_smem_sizes_kB[0] = 32;
      info->sm_smem_sizes_kB[1] = 64;
      info->sm_smem_size_count = 2;
   } else if (info->sm >= 70) {
      /* Volta: 0, 8, 16, 32, 64 or 96 KB. */
      const uint16_t volta_shared_mem[6] = { 0, 8, 16, 32, 64, 96 };
      info->sm_smem_size_count = ARRAY_SIZE(volta_shared_mem);
      typed_memcpy(info->sm_smem_sizes_kB, volta_shared_mem,
                   info->sm_smem_size_count);
      STATIC_ASSERT(ARRAY_SIZE(volta_shared_mem) <=
                    ARRAY_SIZE(info->sm_smem_sizes_kB));
   } else {
      UNREACHABLE("pre-Volta SM unsupported by this driver");
   }

   info->max_smem_per_wg_kB =
      info->sm_smem_sizes_kB[info->sm_smem_size_count - 1];
}


static VkResult
nvkmd_nvrm_create_pdev(struct vk_object_base *log_obj,
                       enum nvk_debug debug_flags,
                       nv_ioctl_card_info_t *ci,
                       struct nvkmd_pdev **pdev_out)
{
   VkResult vkRes;
   NV_STATUS nvRes;
   struct nvkmd_nvrm_pdev *pdev = CALLOC_STRUCT(nvkmd_nvrm_pdev);
   if (pdev == NULL) {
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pdev->base.ops = &nvkmd_nvrm_pdev_ops;
   pdev->base.debug_flags = debug_flags;

   pdev->ctlFd = -1;
   pdev->devFd = -1;
   pdev->kmsFd = -1;

   asprintf(&pdev->devName, NVRM_ACTUAL_NODE_NAME, ci->minor_number);
   if (pdev->devName == NULL) {
      vkRes = vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   	goto error;
   }

   pdev->ctlFd = open(NVRM_CTL_NODE_NAME, O_RDWR | O_CLOEXEC);
   if (pdev->ctlFd < 0) {
      vkRes = vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                        "open(%s) failed: %s", NVRM_CTL_NODE_NAME, strerror(errno));
      goto error;
   }
   pdev->devFd = open(pdev->devName, O_RDWR | O_CLOEXEC);
   if (pdev->devFd < 0) {
      vkRes = vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                        "open(%s) failed: %s", pdev->devName, strerror(errno));
      goto error;
   }

   struct NvRmApi rm;
   memset(&rm, 0, sizeof(rm));
   rm.fd = pdev->ctlFd;

   NV_CHECK(nvRmApiAlloc(&rm, 0, &pdev->hClient, NV01_ROOT_CLIENT, NULL));
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

   NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS idInfoParams = {
   	.gpuId = ci->gpu_id,
   };
   nvRes = nvRmApiControl(&rm, pdev->hClient, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &idInfoParams, sizeof(idInfoParams));
   if (nvRes == NV_ERR_INVALID_ARGUMENT) {
   	vkRes = vk_error(log_obj, VK_ERROR_INCOMPATIBLE_DRIVER);
   	goto error;
   }
   NV_CHECK(nvRes);

   NV0080_ALLOC_PARAMETERS ap0080 = {.deviceId = idInfoParams.deviceInstance, .hClientShare = pdev->hClient};
   NV2080_ALLOC_PARAMETERS ap2080 = {.subDeviceId = idInfoParams.subDeviceInstance};

   NV_CHECK(nvRmApiAlloc(&rm, pdev->hClient, &pdev->hDevice, NV01_DEVICE_0, &ap0080));
   NV_CHECK(nvRmApiAlloc(&rm, pdev->hDevice, &pdev->hSubdevice, NV20_SUBDEVICE_0, &ap2080));
   NV_CHECK(nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_FB_GET_SEMAPHORE_SURFACE_LAYOUT, &pdev->semSurfLayout, sizeof(pdev->semSurfLayout)));
   pdev->gpuId = ci->gpu_id;
   nvkmd_nvrm_fences_probe(pdev);


   NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS archInfoParams = {};
   NV_CHECK(nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_MC_GET_ARCH_INFO, &archInfoParams, sizeof(archInfoParams)));

   NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS getNameParams = {
      .gpuNameStringFlags = NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII,
   };
   NV_CHECK(nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_GPU_GET_NAME_STRING, &getNameParams, sizeof(getNameParams)));
   NV2080_CTRL_GPU_GET_SHORT_NAME_STRING_PARAMS getShortNameParams = {};
   NV_CHECK(nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING, &getShortNameParams, sizeof(getShortNameParams)));

   NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS classListParams = {};
   NV_CHECK(nvRmApiControl(&rm, pdev->hDevice, NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2, &classListParams, sizeof(classListParams)));

   pdev->numClasses = classListParams.numClasses;
   pdev->classList = calloc(classListParams.numClasses, sizeof(uint32_t));
   if (pdev->classList == NULL) {
      vkRes = vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto error;
   }
   memcpy(pdev->classList, &classListParams.classList, classListParams.numClasses * sizeof(uint32_t));
   qsort(pdev->classList, classListParams.numClasses, sizeof(uint32_t), compare_uint32);

	NV0080_CTRL_GR_GET_INFO_V2_PARAMS grGetInfoParams = {
		.grInfoListSize = 3,
		.grInfoList = {
			{.index = NV0080_CTRL_GR_INFO_INDEX_SM_VERSION},
			{.index = NV0080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM},
			{.index = NV0080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC},
		},
	};
   NV_CHECK(nvRmApiControl(&rm, pdev->hDevice, NV0080_CTRL_CMD_GR_GET_INFO_V2, &grGetInfoParams, sizeof(grGetInfoParams)));
   uint32_t smVersion = grGetInfoParams.grInfoList[0].data;
   uint32_t maxWarpsPerSm = grGetInfoParams.grInfoList[1].data;
   uint32_t litterNumSmPerTpc = grGetInfoParams.grInfoList[2].data;

   uint32_t gpcCount = 0;
   uint32_t tpcCount = 0;
   NV2080_CTRL_GR_GET_GPC_MASK_PARAMS gpcMaskParams = {};
   NV_CHECK(nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_GR_GET_GPC_MASK, &gpcMaskParams, sizeof(gpcMaskParams)));
	for (uint32_t gpcId = 0; gpcId < 32; gpcId++) {
		if ((1U << gpcId) & gpcMaskParams.gpcMask) {
			gpcCount++;
			NV2080_CTRL_GR_GET_TPC_MASK_PARAMS tpcMaskParams = {.gpcId = gpcId};
		   NV_CHECK(nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_GR_GET_TPC_MASK, &tpcMaskParams, sizeof(tpcMaskParams)));
			tpcCount += util_bitcount(tpcMaskParams.tpcMask);
		}
	}

	NV2080_CTRL_FB_GET_INFO_V2_PARAMS fbGetInfoParams = {
		.fbInfoListSize = 2,
		.fbInfoList = {
			{.index = NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE},
			{.index = NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE},
		},
	};
   NV_CHECK(nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, &fbGetInfoParams, sizeof(fbGetInfoParams)));
	uint64_t vramSize = fbGetInfoParams.fbInfoList[0].data * (uint64_t)1024;
	uint64_t bar1Size = fbGetInfoParams.fbInfoList[1].data * (uint64_t)1024;

   const uint16_t chipset = archInfoParams.architecture | archInfoParams.implementation;
   const uint8_t rmSm = (smVersion >> 8) * 10 + (smVersion & 0xf);
   const uint8_t tableSm = nvkmd_nvrm_sm_for_chipset(chipset);
   const uint8_t sm = tableSm != 0 ? tableSm : rmSm;
   /* Expected on every Blackwell card, on every device creation: only worth
    * a line when someone is debugging device setup. */
   if (tableSm != 0 && tableSm != rmSm && getenv("NVK_NVRM_DEBUG") != NULL) {
      fprintf(stderr, "nvk/nvrm: RM reports SM version %#x for chipset %#x; "
              "using SM %u to match the nouveau path\n",
              smVersion, chipset, sm);
   }
   const uint32_t warpsPerSm = nvkmd_nvrm_pick_max("max warps per SM",
      maxWarpsPerSm, nvkmd_nvrm_max_warps_per_mp_for_sm(sm));
   /* Volta and newer have two SMs per TPC. */
   const uint32_t smPerTpc = nvkmd_nvrm_pick_max("SMs per TPC",
      litterNumSmPerTpc, chipset >= 0x140 ? 2 : 0);
   if (getenv("NVK_NVRM_DEBUG") != NULL) {
      fprintf(stderr, "nvk/nvrm: device %04x chipset %#x sm %u (rm %#x) "
              "gpcs %u tpcs %u sm/tpc %u warps/sm %u vram %" PRIu64 " MiB "
              "bar1 %" PRIu64 " MiB\n",
              ci->pci_info.device_id, chipset, sm, smVersion, gpcCount,
              tpcCount, smPerTpc, warpsPerSm,
              vramSize >> 20, bar1Size >> 20);
   }

   pdev->base.dev_info = (struct nv_device_info) {
    .type = NV_DEVICE_TYPE_DIS,
    .device_id = ci->pci_info.device_id,
    .chipset = chipset,
    .pci = {
        .domain = ci->pci_info.domain,
        .bus = ci->pci_info.bus,
        .dev = ci->pci_info.slot,
        .func = 0,
        .revision_id = 255
    },
    .sm = sm,
    .gpc_count = gpcCount,
    .tpc_count = tpcCount,
    .mp_per_tpc = smPerTpc,
    .max_warps_per_mp = warpsPerSm,
    .max_blocks_per_mp = nvkmd_nvrm_max_blocks_per_mp(sm),
    .cls_copy    = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sSubchannelCopyClasses), sSubchannelCopyClasses),
    .cls_eng2d   = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sSubchannelEng2dClasses), sSubchannelEng2dClasses),
    .cls_eng3d   = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sSubchannelEng3dClasses), sSubchannelEng3dClasses),
    .cls_m2mf    = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sSubchannelM2mfClasses), sSubchannelM2mfClasses),
    .cls_compute = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sSubchannelComputeClasses), sSubchannelComputeClasses),
    /* RM lists a class only for engines the GPU has, so a decoder class
     * means the chip has NVDEC. NVK still offers video decode only with
     * NVK_EXPERIMENTAL=video (nvk_video_enabled()). */
    .cls_vdec    = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sVideoDecoderClasses), sVideoDecoderClasses),
    .vram_size_B = vramSize,
    .bar_size_B  = bar1Size,
    .nc_atom_size_B = util_cache_granularity()
   };

   nvkmd_nvrm_init_shared_mem_sizes(&pdev->base.dev_info);
   pdev->base.dev_info.has_video = pdev->base.dev_info.cls_vdec != 0;

   /* RM's strings are 64-byte buffers and need not be terminated; the
    * chipset name has 16 bytes. Copy at most what each side holds. */
   snprintf(pdev->base.dev_info.device_name,
            sizeof(pdev->base.dev_info.device_name), "%.*s",
            (int)sizeof(getNameParams.gpuNameString.ascii),
            (const char *)getNameParams.gpuNameString.ascii);
   snprintf(pdev->base.dev_info.chipset_name,
            sizeof(pdev->base.dev_info.chipset_name), "%.*s",
            (int)sizeof(getShortNameParams.gpuShortNameString),
            (const char *)getShortNameParams.gpuShortNameString);


   /* Image compression: NIL's compressible PTE kinds, with RM's
    * compression tags (nvkmd_nvrm_alloc_tiled_mem). Off by default until
    * it has run on the hardware; "Image compression" in Quasar's Graphics
    * preferences (image_compression in ~/config/settings/quasar/nvk) or
    * NVK_NVRM_COMPRESSION=1 turns it on, NVK_NVRM_COMPRESSION=0 off.
    * NVK_DEBUG=no_compression still wins. */
   const char *compression_env = getenv("NVK_NVRM_COMPRESSION");
   pdev->compression = pdev->base.dev_info.cls_eng3d >= TURING_A &&
      (compression_env != NULL ? atoi(compression_env) != 0 :
       nvkmd_nvrm_user_setting_bool("image_compression", false));

   pdev->base.kmd_info = (struct nvkmd_info) {
   	.has_dma_buf = true,
   	.has_compression = pdev->compression,
   	.has_get_vram_used = true,
   	.has_alloc_tiled = true,
   	/* VK_EXT_map_memory_placed: nvRmApiMapMemoryAt() and the reserving
   	 * unmap (nvkmd_nvrm_mem_overmap). On Haiku it needs the kernel
   	 * driver's B_EXACT_ADDRESS maps (Quasar 2026-12-17); an older one
   	 * fails placed maps instead of misplacing them. */
   	.has_map_fixed = true,
   	.has_overmap = true,
#ifdef __HAIKU__
   	/* Host-pointer import (VK_EXT_external_memory_host) goes through
   	 * ALLOC_OS_DESCRIPTOR, which needs os_lock_user_pages(). The Haiku
   	 * kernel driver refuses it until Renga can pin user pages for the
   	 * long term (Quasar's request R-5), so don't offer the extension. */
   	.has_userptr = false,
#else
   	.has_userptr = true,
#endif
   };

   pdev->channelClass = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sChannelClasses), sChannelClasses);
   uint32_t usermodeClass = nvkmd_nvrm_pdev_find_supported_class(pdev, ARRAY_SIZE(sUsermodeClasses), sUsermodeClasses);

   NV_CHECK(nvRmApiAlloc(&rm, pdev->hSubdevice, &pdev->hUsermode, usermodeClass, NULL));
   NV_CHECK(nvRmApiMapMemory(&rm, pdev->hSubdevice, pdev->hUsermode, 0, 4096, false, 0, &pdev->usermodeMap));
   NV_VASPACE_ALLOCATION_PARAMETERS vaSpaceParams = {
      .flags = NV_VASPACE_ALLOCATION_FLAGS_RETRY_PTE_ALLOC_IN_SYS,
   };
   NV_CHECK(nvRmApiAlloc(&rm, pdev->hDevice, &pdev->hVaSpace, FERMI_VASPACE_A, &vaSpaceParams));


   /* Nouveau uses the OS page size for all pages, regardless of whether they
    * come from VRAM or system RAM.
    */
   uint64_t os_page_size;
   os_get_page_size(&os_page_size);
   assert(os_page_size <= UINT32_MAX);
   pdev->base.bind_align_B = os_page_size;

   pdev->syncobj_sync_type = nvkmd_nvrm_sync_get_type(pdev);
   pdev->sync_types[0] = &pdev->syncobj_sync_type;
   pdev->sync_types[1] = NULL;
   pdev->base.sync_types = pdev->sync_types;

   *pdev_out = &pdev->base;

   return VK_SUCCESS;

error:
	nvkmd_pdev_destroy(&pdev->base);
	return vkRes;
}

VkResult
nvkmd_nvrm_enum_pdev(struct vk_object_base *log_obj,
                     enum nvk_debug debug_flags,
                     nvkmd_enum_pdev_visitor visitor,
                     void *arg)
{
   VkResult result = VK_SUCCESS;

   int ctlFd = open(NVRM_CTL_NODE_NAME, O_RDWR | O_CLOEXEC);
   if (ctlFd < 0)
   	return VK_SUCCESS; // No NVRM driver loaded, so no Nvidia devices.

   struct NvRmApi rm = {
   	.fd = ctlFd,
   };

#ifndef NVKMD_NVRM_VERSION
#error "NVKMD_NVRM_VERSION must be defined (see meson option nvk-nvrm-version)"
#endif
   char driverVersion[NV_RM_API_VERSION_STRING_LENGTH];
   NV_STATUS verRes = nvRmApiGetVersion(&rm, driverVersion, sizeof(driverVersion));
   if (verRes != NV_OK) {
      result = nvkmd_nvrm_error(log_obj, verRes, "nvRmApiGetVersion");
      goto done;
   }
   if (strcmp(driverVersion, NVKMD_NVRM_VERSION) != 0) {
      result = vk_errorf(log_obj, VK_ERROR_INCOMPATIBLE_DRIVER,
                         "NVRM kernel driver version \"%s\" does not match the "
                         "version this NVK build expects (\"%s\")",
                         driverVersion, NVKMD_NVRM_VERSION);
      goto done;
   }

   nv_ioctl_card_info_t cardInfos[NV_MAX_GPUS];
   NV_STATUS nvRes = nvRmApiCardInfo(&rm, cardInfos, sizeof(cardInfos));
   if (nvRes != NV_OK) {
      result = nvkmd_nvrm_error(log_obj, nvRes, "nvRmApiCardInfo");
   	goto done;
   }

   for (uint32_t i = 0; i < NV_MAX_GPUS; i++) {
   	if (!cardInfos[i].valid)
   		continue;

	   struct nvkmd_pdev *pdev = NULL;
	   result = nvkmd_nvrm_create_pdev(log_obj, debug_flags, &cardInfos[i], &pdev);
	   /* Incompatible device, skip. */
	   if (result == VK_ERROR_INCOMPATIBLE_DRIVER) {
	   	result = VK_SUCCESS;
	   	continue;
	   }

	   if (result != VK_SUCCESS)
	   	goto done;

	   result = visitor(pdev, arg);
	   if (result == VK_ERROR_INCOMPATIBLE_DRIVER) {
	   	result = VK_SUCCESS;
	   	continue;
	   }

	   if (result != VK_SUCCESS)
	   	goto done;
   }

done:
   close(ctlFd);
   return result;
}

static void
nvkmd_nvrm_pdev_destroy(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(_pdev);

   if (pdev->ctlFd >= 0 && pdev->hClient != 0) {
	   struct NvRmApi rm;
	   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

	   nvRmApiFree(&rm, pdev->hVaSpace);
	   nvRmApiUnmapMemory(&rm, pdev->hSubdevice, pdev->hUsermode, 0, &pdev->usermodeMap);
	   nvRmApiFree(&rm, pdev->hUsermode);
	   nvRmApiFree(&rm, pdev->hSubdevice);
	   nvRmApiFree(&rm, pdev->hDevice);
   }

   free(pdev->classList);

   if (pdev->kmsFd >= 0)
      close(pdev->kmsFd);
   close(pdev->devFd);
   close(pdev->ctlFd);
   free(pdev->devName);

   FREE(pdev);
}

static uint64_t
nvkmd_nvrm_pdev_get_vram_used(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(_pdev);

   struct NvRmApi rm;
   nvkmd_nvrm_dev_api_ctl(pdev, &rm);

	NV2080_CTRL_FB_GET_INFO_V2_PARAMS fbGetInfoParams = {
		.fbInfoListSize = 2,
		.fbInfoList = {
			{.index = NV2080_CTRL_FB_INFO_INDEX_TOTAL_RAM_SIZE},
			{.index = NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE},
		},
	};
   NV_STATUS nvRes = nvRmApiControl(&rm, pdev->hSubdevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, &fbGetInfoParams, sizeof(fbGetInfoParams));
   if (nvRes != NV_OK)
      return 0;  /* query failed: report 0 used rather than garbage from uninit data */
	uint64_t totalVramSize = fbGetInfoParams.fbInfoList[0].data * (uint64_t)1024;
	uint64_t heapFree = fbGetInfoParams.fbInfoList[1].data * (uint64_t)1024;

   return (totalVramSize >= heapFree) ? totalVramSize - heapFree : 0;
}

static int
nvkmd_nvrm_pdev_get_drm_primary_fd(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(_pdev);

   return -1;
}

const struct nvkmd_pdev_ops nvkmd_nvrm_pdev_ops = {
   .destroy = nvkmd_nvrm_pdev_destroy,
   .get_vram_used = nvkmd_nvrm_pdev_get_vram_used,
   .get_drm_primary_fd = nvkmd_nvrm_pdev_get_drm_primary_fd,
   .create_dev = nvkmd_nvrm_create_dev,
};
