/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_wsi.h"
#include "nvk_instance.h"
#include "nvkmd/nvkmd.h"
#include "wsi_common.h"

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
nvk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

VkResult
nvk_init_wsi(struct nvk_physical_device *pdev)
{
   VkResult result;

   int display_fd = -1;
   if (pdev->vk.instance->enabled_extensions.KHR_display)
      display_fd = nvkmd_pdev_get_drm_primary_fd(pdev->nvkmd);
   struct wsi_device_options wsi_options = {
      .sw_device = false
   };
   result = wsi_device_init(&pdev->wsi_device,
                            nvk_physical_device_to_handle(pdev),
                            nvk_wsi_proc_addr, &pdev->vk.instance->alloc,
                            display_fd,
                            &nvk_physical_device_instance(pdev)->drirc.options,
                            &wsi_options);
   if (result != VK_SUCCESS)
      return result;

   pdev->wsi_device.supports_scanout = false;
#ifdef __HAIKU__
   /* Mesa's explicit sync (wp_linux_drm_syncobj_v1, which Renga's compositor
    * offers) exports a timeline semaphore as OPAQUE_FD and treats the fd as a
    * DRM sync object on the device's DRM fd. NVK's RM back end exports
    * OPAQUE_FD as a dma-buf of the sync's page and has no DRM fd, so the
    * swapchain would fail to create. Present with implicit sync until syncs
    * can be backed by sync objects (Quasar docs/gpu-fences.md). Nothing else
    * in the WSI reads this mask. */
   pdev->wsi_device.timeline_semaphore_export_handle_types &=
      ~VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
   pdev->wsi_device.supports_modifiers =
      pdev->vk.supported_extensions.table.EXT_image_drm_format_modifier;

   pdev->vk.wsi_device = &pdev->wsi_device;

   return result;
}

void
nvk_finish_wsi(struct nvk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->vk.instance->alloc);
}
