/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvrm.h"

#include <stdlib.h>
#include <string.h>

#ifdef __HAIKU__
#include <FindDirectory.h>
#include <driver_settings.h>
#endif

#include "vk_log.h"

#include "util/u_memory.h"
#include "util/u_process.h"
#include "util/hash_table.h"

#include "nvRmApi.h"

#include "nvos.h"


#ifdef __HAIKU__
/* *out from a parameter's first value if it is a whole decimal number. */
static void
nvkmd_nvrm_parse_u64(const driver_parameter *param, uint64_t *out)
{
   if (param->value_count < 1)
      return;
   const char *value = param->values[0];
   char *end;
   unsigned long long v = strtoull(value, &end, 10);
   if (end != value && *end == '\0')
      *out = v;
}
#endif

/* A number from the user's NVK settings file, ~/config/settings/quasar/nvk
 * (driver_settings format: one "key value" per line), which Quasar's
 * Graphics preferences write. A block
 *    application "<executable name>" { key value }
 * for the running program wins over the top-level value. Leaves *out
 * unchanged without the file, the key, or a valid number. */
static void
nvkmd_nvrm_user_setting_u64(const char *key, uint64_t *out)
{
#ifdef __HAIKU__
   char path[B_PATH_NAME_LENGTH];
   if (find_directory(B_USER_SETTINGS_DIRECTORY, -1, false, path,
                      sizeof(path)) != B_OK)
      return;
   strlcat(path, "/quasar/nvk", sizeof(path));
   void *handle = load_driver_settings(path);
   if (handle == NULL)
      return;
   const driver_settings *settings = get_driver_settings(handle);
   const char *program = util_get_process_name();
   const driver_parameter *global = NULL, *own = NULL;
   for (int i = 0; settings != NULL && i < settings->parameter_count; i++) {
      const driver_parameter *param = &settings->parameters[i];
      if (strcmp(param->name, key) == 0 && global == NULL) {
         global = param;
      } else if (strcmp(param->name, "application") == 0
                 && param->value_count >= 1 && program != NULL
                 && strcmp(param->values[0], program) == 0) {
         for (int j = 0; j < param->parameter_count; j++) {
            if (strcmp(param->parameters[j].name, key) == 0) {
               own = &param->parameters[j];
               break;
            }
         }
      }
   }
   if (global != NULL)
      nvkmd_nvrm_parse_u64(global, out);
   if (own != NULL)
      nvkmd_nvrm_parse_u64(own, out);
   unload_driver_settings(handle);
#else
   (void)key;
   (void)out;
#endif
}

/* A true/false key in the same file; def without the file or the key. */
bool
nvkmd_nvrm_user_setting_bool(const char *key, bool def)
{
#ifdef __HAIKU__
   char path[B_PATH_NAME_LENGTH];
   if (find_directory(B_USER_SETTINGS_DIRECTORY, -1, false, path,
                      sizeof(path)) != B_OK)
      return def;
   strlcat(path, "/quasar/nvk", sizeof(path));
   void *settings = load_driver_settings(path);
   if (settings == NULL)
      return def;
   bool value = get_driver_boolean_parameter(settings, key, def, true);
   unload_driver_settings(settings);
   return value;
#else
   (void)key;
   return def;
#endif
}
VkResult
nvkmd_nvrm_create_dev(struct nvkmd_pdev *_pdev,
                         struct vk_object_base *log_obj,
                         struct nvkmd_dev **dev_out)
{
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(_pdev);

   struct nvkmd_nvrm_dev *dev = CALLOC_STRUCT(nvkmd_nvrm_dev);
   if (dev == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   dev->base.ops = &nvkmd_nvrm_dev_ops;
   dev->base.pdev = &pdev->base;
   dev->base.va_start = NVKMD_NVRM_VA_START;
   dev->base.va_end = NVKMD_NVRM_VA_END;

   list_inithead(&dev->base.mems);
   simple_mtx_init(&dev->base.mems_mutex, mtx_plain);
   simple_mtx_init(&dev->sync_mutex, mtx_plain);
   util_dynarray_init(&dev->sync_pages, NULL);
   util_dynarray_init(&dev->sync_events, NULL);
   util_dynarray_init(&dev->sync_channels, NULL);
   util_dynarray_init(&dev->sync_retiring, NULL);

   /* Hang timeout in seconds (nvkmd_nvrm_dev_check_hang()): 10 by default,
    * Linux nouveau's job timeout; 0 turns hang detection off. The
    * environment overrides the user's setting (Quasar's Graphics
    * preferences, "hang_timeout" in ~/config/settings/quasar/nvk, or in
    * the running program's own application block there). */
   uint64_t hang_s = 10;
   const char *hang = getenv("NVK_NVRM_HANG_TIMEOUT");
   if (hang != NULL)
      hang_s = strtoull(hang, NULL, 10);
   else
      nvkmd_nvrm_user_setting_u64("hang_timeout", &hang_s);
   if (hang_s > 3600)
      hang_s = 3600;
   dev->hang_timeout_ns = hang_s * 1000000000ull;

   dev->mappings = _mesa_hash_table_create(NULL, _mesa_hash_pointer, _mesa_key_pointer_equal);
   if (dev->mappings == NULL) {
   	  nvkmd_dev_destroy(&dev->base);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   *dev_out = &dev->base;

   return VK_SUCCESS;
}

static void
nvkmd_nvrm_dev_destroy(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(_dev);
   struct nvkmd_nvrm_pdev *pdev = nvkmd_nvrm_pdev(dev->base.pdev);

   nvkmd_nvrm_sync_pool_finish(dev);
   simple_mtx_destroy(&dev->sync_mutex);

   if (dev->mappings != NULL)
      _mesa_hash_table_destroy(dev->mappings, NULL);

   FREE(dev);
}

static inline uint64_t
nvkmd_nvrm_dev_get_gpu_timestamp(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(_dev);

   return 0;
}

static int
nvkmd_nvrm_dev_get_drm_fd(struct nvkmd_dev *_dev)
{
   struct nvkmd_nvrm_dev *dev = nvkmd_nvrm_dev(_dev);

   return -1;
}

const struct nvkmd_dev_ops nvkmd_nvrm_dev_ops = {
   .destroy = nvkmd_nvrm_dev_destroy,
   .get_gpu_timestamp = nvkmd_nvrm_dev_get_gpu_timestamp,
   .get_drm_fd = nvkmd_nvrm_dev_get_drm_fd,
   .alloc_mem = nvkmd_nvrm_alloc_mem,
   .alloc_tiled_mem = nvkmd_nvrm_alloc_tiled_mem,
   .import_dma_buf = nvkmd_nvrm_import_dma_buf,
   .import_userptr = nvkmd_nvrm_import_userptr,
   .alloc_va = nvkmd_nvrm_alloc_va,
   .create_ctx = nvkmd_nvrm_create_ctx,
};
