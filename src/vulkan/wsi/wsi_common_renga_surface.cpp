/*
 * Copyright © 2026 The Quasar authors
 * SPDX-License-Identifier: MIT
 *
 * Renga presentation through GpuSurface: app_server's GPU presentation path
 * (<add-ons/graphics/GpuSurface.h>, Renga's GPU item step 3; Renga's
 * docs/design/gpu-stack.md decision 2). See Quasar's docs/RENGA-WSI.md.
 *
 * The swapchain presents into a BView named by a
 * wsi_renga_swapchain_view struct chained to VkSwapchainCreateInfoKHR. It
 * is the platform the Renga surface extension will use; until that has its
 * name, the struct is how a program (or tests/renga-surface) asks for it.
 *
 * Buffers
 * -------
 * Step 3a takes linear B_RGB32 buffers in a cloneable area of this team
 * (B_GPU_BUFFER_AREA); app_server clones them read-only and composites them.
 * Swapchain images are optimal-tiling images with a linear blit buffer
 * (WSI_SWAPCHAIN_BUFFER_BLIT), into which Mesa's common present code copies
 * on the GPU in the application's own submission. Each image's buffer is
 * given to app_server once, as one of:
 *
 *   SHM     the blit buffer is host memory in an area of ours, imported with
 *           VK_EXT_external_memory_host (lavapipe; NVK after Quasar R-5).
 *           No CPU copy.
 *   DIRECT  the blit buffer's mapping is itself a cloneable area of this
 *           team, and app_server accepts it. No CPU copy. Images after the
 *           first one app_server refuses are COPY.
 *   COPY    otherwise: an area of ours per image, which the present thread
 *           fills from the mapping once the blit has finished. One CPU copy
 *           of system memory, until step 3b takes driver buffers
 *           (B_GPU_BUFFER_FD) through the accelerant's copy_buffer().
 *
 * Image states
 * ------------
 *   FREE       can be acquired
 *   ACQUIRED   owned by the application
 *   QUEUED     presented by the application; not yet sent to app_server
 *   PRESENTED  sent; app_server holds it until B_GPU_SURFACE_RELEASED
 *
 * Threads
 * -------
 * GpuSurface is not thread safe per surface; surface_lock serialises every
 * call on it. The present thread waits for the blit (never the application's
 * thread), copies in COPY mode, and presents. The event thread polls the
 * surface's event descriptor and applies PRESENTED, DISCARDED, RELEASED,
 * RESIZED and LOST. FIFO sends a present only once the one before it was
 * presented or discarded, so frames are shown in order, one per update;
 * MAILBOX and IMMEDIATE send at once and app_server replaces what it has not
 * shown yet (DISCARDED).
 *
 * vkWaitForPresentKHR waits for B_GPU_SURFACE_PRESENTED of that present id
 * or a later one, which is when the frame is on screen, not when the blit
 * finished.
 *
 * GpuSurface is resolved at run time, so this library still loads on Renga
 * images without it; the swapchain then fails with
 * VK_ERROR_INITIALIZATION_FAILED and the caller uses the bitmap hook.
 */

#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <new>
#include <thread>

#include <OS.h>

#include "util/u_debug.h"
#include "vk_util.h"
#include "wsi_common_renga.h"

#if __has_include(<add-ons/graphics/GpuSurface.h>)
#include <add-ons/graphics/GpuSurface.h>
#define RENGA_HAVE_GPU_SURFACE 1
#endif


const struct wsi_renga_swapchain_view *
wsi_renga_find_view(const VkSwapchainCreateInfoKHR *create_info)
{
   for (const VkBaseInStructure *s =
           (const VkBaseInStructure *)create_info->pNext;
        s != NULL; s = s->pNext) {
      if (s->sType == WSI_RENGA_STRUCTURE_TYPE_SWAPCHAIN_VIEW)
         return (const struct wsi_renga_swapchain_view *)s;
   }
   return NULL;
}


#ifndef RENGA_HAVE_GPU_SURFACE

/* Built against Renga headers without GpuSurface.h. */
VkResult
wsi_renga_create_view_swapchain(VkDevice, struct wsi_device *,
                                const VkSwapchainCreateInfoKHR *,
                                const VkAllocationCallbacks *, void *,
                                struct wsi_swapchain **)
{
   return VK_ERROR_INITIALIZATION_FAILED;
}

#else

namespace {

/* libbe's GpuSurface functions, looked up once. */
struct surface_api {
   decltype(&gpu_surface_create) create;
   decltype(&gpu_surface_delete) destroy;
   decltype(&gpu_surface_get_info) get_info;
   decltype(&gpu_surface_import_buffer) import_buffer;
   decltype(&gpu_surface_release_buffer) release_buffer;
   decltype(&gpu_surface_present) present;
   decltype(&gpu_surface_event_fd) event_fd;
   decltype(&gpu_surface_next_event) next_event;
};

const surface_api *
renga_surface_api()
{
   static surface_api api;
   static bool found = [] {
#define RENGA_SYM(field, name) \
      api.field = (decltype(api.field))dlsym(RTLD_DEFAULT, #name); \
      if (api.field == NULL) \
         return false;
      RENGA_SYM(create, gpu_surface_create)
      RENGA_SYM(destroy, gpu_surface_delete)
      RENGA_SYM(get_info, gpu_surface_get_info)
      RENGA_SYM(import_buffer, gpu_surface_import_buffer)
      RENGA_SYM(release_buffer, gpu_surface_release_buffer)
      RENGA_SYM(present, gpu_surface_present)
      RENGA_SYM(event_fd, gpu_surface_event_fd)
      RENGA_SYM(next_event, gpu_surface_next_event)
#undef RENGA_SYM
      return true;
   }();
   return found ? &api : NULL;
}


enum class BufferMode { SHM, DIRECT, COPY };
enum class ImageState { FREE, ACQUIRED, QUEUED, PRESENTED };

struct view_image {
   struct wsi_image base;
   ImageState state;
   area_id area;           /* ours (SHM, COPY), or -1 */
   bool copy;              /* the present thread fills area from cpu_map */
   void *area_address;
   size_t area_size;
   uint32_t buffer;        /* app_server's id; 0 = not imported */
   uint64_t present_id;    /* of the present that sent it, while PRESENTED */
};

struct queued_present {
   uint32_t index;
   uint64_t present_id;
};

struct view_swapchain {
   struct wsi_swapchain base;

   const surface_api *api;
   gpu_surface *surface;
   std::mutex surface_lock;      /* every call on surface */
   BufferMode mode;
   VkExtent2D extent;
   bool debug;

   std::mutex lock;              /* everything below */
   std::condition_variable changed;
   std::deque<queued_present> queued;
   uint32_t in_flight;           /* sent, not yet presented or discarded */
   uint64_t next_present_id;     /* ours, when the application gives none */
   uint64_t presented_id;        /* highest PRESENTED */
   VkExtent2D view_extent;       /* from RESIZED */
   VkResult lost;                /* VK_SUCCESS until LOST */
   bool quit;
   int wake[2];                  /* wakes the event thread on quit */
   std::thread present_thread;
   std::thread event_thread;

   struct view_image *images;    /* base.image_count entries */
};

/* Set by renga_alloc_shm's caller: the image being created. */
thread_local view_swapchain *tls_creating_chain;

} /* namespace */


static view_swapchain *
view_chain(struct wsi_swapchain *chain)
{
   return container_of(chain, view_swapchain, base);
}


static view_image *
view_image_of(struct wsi_image *image)
{
   return container_of(image, view_image, base);
}


static struct wsi_image *
view_get_wsi_image(struct wsi_swapchain *wsi_chain, uint32_t image_index)
{
   return &view_chain(wsi_chain)->images[image_index].base;
}


/* An area of ours for `size` bytes: cloneable, so app_server can map it. */
static area_id
view_create_area(size_t size, void **address, size_t *area_size)
{
   *area_size = (size + B_PAGE_SIZE - 1) & ~(size_t)(B_PAGE_SIZE - 1);
   return create_area("wsi renga surface", address, B_ANY_ADDRESS,
                      *area_size, B_NO_LOCK,
                      B_READ_AREA | B_WRITE_AREA | B_CLONEABLE_AREA);
}


/* wsi_cpu_image_params::alloc_shm for SHM mode: the blit buffer's memory. */
static uint8_t *
view_alloc_shm(struct wsi_image *image, unsigned size)
{
   view_swapchain *chain = tls_creating_chain;
   if (chain == NULL)
      return NULL;
   view_image *vimage = view_image_of(image);
   void *address = NULL;
   area_id area = view_create_area(size, &address, &vimage->area_size);
   if (area < 0)
      return NULL;
   vimage->area = area;
   vimage->area_address = address;
   return (uint8_t *)address;
}


static VkResult
view_result(view_swapchain *chain)
{
   /* Called with chain->lock held. */
   if (chain->lost != VK_SUCCESS)
      return chain->lost;
   if (chain->view_extent.width != 0 &&
       (chain->view_extent.width != chain->extent.width ||
        chain->view_extent.height != chain->extent.height))
      return VK_SUBOPTIMAL_KHR;
   return VK_SUCCESS;
}


static VkResult
view_acquire_next_image(struct wsi_swapchain *wsi_chain,
                        const VkAcquireNextImageInfoKHR *info,
                        uint32_t *image_index)
{
   view_swapchain *chain = view_chain(wsi_chain);
   std::unique_lock<std::mutex> lock(chain->lock);

   auto find_free = [chain]() -> int {
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         if (chain->images[i].state == ImageState::FREE)
            return (int)i;
      }
      return -1;
   };
   auto ready = [&](int &index) {
      return (index = find_free()) >= 0 || chain->quit ||
             chain->lost != VK_SUCCESS;
   };

   int index = -1;
   if (!ready(index)) {
      if (info->timeout == 0)
         return VK_NOT_READY;
      const uint64_t day_ns = 86400ull * 1000000000ull;
      if (info->timeout >= day_ns) {
         chain->changed.wait(lock, [&] { return ready(index); });
      } else if (!chain->changed.wait_for(lock,
                    std::chrono::nanoseconds(info->timeout),
                    [&] { return ready(index); })) {
         return VK_TIMEOUT;
      }
   }
   if (chain->lost != VK_SUCCESS)
      return chain->lost;
   if (index < 0)
      return VK_ERROR_OUT_OF_DATE_KHR;

   chain->images[index].state = ImageState::ACQUIRED;
   *image_index = (uint32_t)index;
   return view_result(chain);
}


static VkResult
view_release_images(struct wsi_swapchain *wsi_chain,
                    uint32_t count, const uint32_t *indices)
{
   view_swapchain *chain = view_chain(wsi_chain);
   std::lock_guard<std::mutex> lock(chain->lock);
   for (uint32_t i = 0; i < count; i++) {
      assert(indices[i] < chain->base.image_count);
      if (chain->images[indices[i]].state == ImageState::ACQUIRED)
         chain->images[indices[i]].state = ImageState::FREE;
   }
   chain->changed.notify_all();
   return VK_SUCCESS;
}


/* In the application's thread, after Mesa submitted the blit. */
static VkResult
view_queue_present(struct wsi_swapchain *wsi_chain, uint32_t image_index,
                   uint64_t present_id, const VkPresentRegionKHR *damage)
{
   view_swapchain *chain = view_chain(wsi_chain);
   (void)damage;   /* the whole buffer is copied anyway */

   std::lock_guard<std::mutex> lock(chain->lock);
   if (chain->lost != VK_SUCCESS)
      return chain->lost;
   assert(chain->images[image_index].state == ImageState::ACQUIRED);
   /* GpuSurface wants an increasing id > 0 for every present. */
   if (present_id == 0 || present_id < chain->next_present_id)
      present_id = chain->next_present_id;
   chain->next_present_id = present_id + 1;
   chain->images[image_index].state = ImageState::QUEUED;
   chain->queued.push_back({ image_index, present_id });
   chain->changed.notify_all();
   return view_result(chain);
}


static bool
view_fence_done(view_swapchain *chain, uint32_t index)
{
   VkFence fence = chain->base.fences[index];
   if (fence == VK_NULL_HANDLE)
      return true;
   const struct wsi_device *wsi = chain->base.wsi;
   return wsi->WaitForFences(chain->base.device, 1, &fence, VK_TRUE,
                             UINT64_MAX) == VK_SUCCESS;
}


static bool
view_fifo(view_swapchain *chain)
{
   return chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ||
          chain->base.present_mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
}


static uint32_t
view_flip_flags(view_swapchain *chain)
{
   switch (chain->base.present_mode) {
   case VK_PRESENT_MODE_IMMEDIATE_KHR:
      return B_GPU_FLIP_ASYNC;
   case VK_PRESENT_MODE_MAILBOX_KHR:
      return B_GPU_FLIP_VSYNC | B_GPU_FLIP_MAILBOX;
   default:
      return B_GPU_FLIP_VSYNC;
   }
}


static void
view_present_thread(view_swapchain *chain)
{
   std::unique_lock<std::mutex> lock(chain->lock);
   for (;;) {
      bool fifo = view_fifo(chain);
      chain->changed.wait(lock, [chain, fifo] {
         return chain->quit || chain->lost != VK_SUCCESS ||
                (!chain->queued.empty() && (!fifo || chain->in_flight == 0));
      });
      if (chain->quit || chain->lost != VK_SUCCESS)
         return;

      queued_present next = chain->queued.front();
      chain->queued.pop_front();
      view_image *image = &chain->images[next.index];

      lock.unlock();
      bool ok = view_fence_done(chain, next.index);
      if (ok && image->copy) {
         size_t bytes = (size_t)image->base.row_pitches[0] *
                        chain->extent.height;
         memcpy(image->area_address, image->base.cpu_map, bytes);
      }
      lock.lock();

      if (!ok) {
         /* Device lost or similar: never show a frame that may be
          * incomplete; the application sees the error on its queue. */
         image->state = ImageState::FREE;
         chain->changed.notify_all();
         continue;
      }

      image->state = ImageState::PRESENTED;
      image->present_id = next.present_id;
      chain->in_flight++;
      lock.unlock();

      gpu_surface_present_params params = {};
      params.size = sizeof(params);
      params.flags = view_flip_flags(chain);
      params.present_id = next.present_id;
      params.wait_fd = -1;
      params.acquire_syncobj = -1;
      params.release_syncobj = -1;
      status_t status;
      {
         std::lock_guard<std::mutex> surface(chain->surface_lock);
         status = chain->api->present(chain->surface, image->buffer, &params);
      }

      lock.lock();
      if (status != B_OK) {
         if (chain->debug) {
            fprintf(stderr, "wsi/renga: present %llu failed: %s\n",
                    (unsigned long long)next.present_id, strerror(status));
         }
         if (image->state == ImageState::PRESENTED)
            image->state = ImageState::FREE;
         /* The frame is dropped; a surface that went away also sends
          * B_GPU_SURFACE_LOST, which ends the swapchain. */
         chain->in_flight--;
      }
      chain->changed.notify_all();
   }
}


/* Applies one event. Called with chain->lock held. */
static void
view_apply_event(view_swapchain *chain, const gpu_surface_event &event)
{
   switch (event.type) {
   case B_GPU_SURFACE_PRESENTED:
   case B_GPU_SURFACE_DISCARDED:
      if (chain->in_flight > 0)
         chain->in_flight--;
      if (event.type == B_GPU_SURFACE_PRESENTED &&
          event.present_id > chain->presented_id)
         chain->presented_id = event.present_id;
      break;
   case B_GPU_SURFACE_RELEASED:
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         view_image *image = &chain->images[i];
         if (image->buffer == event.buffer &&
             image->state == ImageState::PRESENTED) {
            image->state = ImageState::FREE;
            break;
         }
      }
      break;
   case B_GPU_SURFACE_RESIZED:
      chain->view_extent = { event.width, event.height };
      break;
   case B_GPU_SURFACE_LOST:
      /* The view or window went away (the application should recreate the
       * surface) or the device was lost. Every buffer is released. */
      chain->lost = VK_ERROR_SURFACE_LOST_KHR;
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         if (chain->images[i].state == ImageState::PRESENTED)
            chain->images[i].state = ImageState::FREE;
      }
      chain->in_flight = 0;
      break;
   }
   if (chain->debug) {
      fprintf(stderr, "wsi/renga: event %u present %llu buffer %u mode %u\n",
              event.type, (unsigned long long)event.present_id,
              event.buffer, event.mode);
   }
}


static void
view_event_thread(view_swapchain *chain)
{
   int fd;
   {
      std::lock_guard<std::mutex> surface(chain->surface_lock);
      fd = chain->api->event_fd(chain->surface);
   }
   for (;;) {
      struct pollfd fds[2] = {
         { fd, POLLIN, 0 },
         { chain->wake[0], POLLIN, 0 },
      };
      int n = poll(fds, 2, -1);
      if (n < 0 && errno == EINTR)
         continue;
      if (n < 0 || (fds[1].revents & (POLLIN | POLLHUP)) != 0)
         return;
      if ((fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 &&
          (fds[0].revents & POLLIN) == 0) {
         std::lock_guard<std::mutex> lock(chain->lock);
         if (chain->lost == VK_SUCCESS)
            chain->lost = VK_ERROR_SURFACE_LOST_KHR;
         chain->changed.notify_all();
         return;
      }

      for (;;) {
         gpu_surface_event event = {};
         event.size = sizeof(event);
         status_t status;
         {
            std::lock_guard<std::mutex> surface(chain->surface_lock);
            status = chain->api->next_event(chain->surface, &event);
         }
         if (status != B_OK)
            break;
         std::lock_guard<std::mutex> lock(chain->lock);
         view_apply_event(chain, event);
         chain->changed.notify_all();
      }
   }
}


static VkResult
view_wait_for_present(struct wsi_swapchain *wsi_chain, uint64_t value,
                      uint64_t timeout)
{
   view_swapchain *chain = view_chain(wsi_chain);
   std::unique_lock<std::mutex> lock(chain->lock);
   auto done = [chain, value] {
      return chain->presented_id >= value || chain->lost != VK_SUCCESS ||
             chain->quit;
   };
   const uint64_t day_ns = 86400ull * 1000000000ull;
   if (timeout >= day_ns) {
      chain->changed.wait(lock, done);
   } else if (!chain->changed.wait_for(lock, std::chrono::nanoseconds(timeout),
                                       done)) {
      return VK_TIMEOUT;
   }
   if (chain->presented_id >= value)
      return VK_SUCCESS;
   return chain->lost != VK_SUCCESS ? chain->lost : VK_ERROR_OUT_OF_DATE_KHR;
}


/* Stops both threads. Safe to call when they never started. */
static void
view_stop_threads(view_swapchain *chain)
{
   {
      std::lock_guard<std::mutex> lock(chain->lock);
      chain->quit = true;
   }
   chain->changed.notify_all();
   if (chain->wake[1] >= 0) {
      char byte = 0;
      ssize_t written = write(chain->wake[1], &byte, 1);
      (void)written;
   }
   if (chain->present_thread.joinable())
      chain->present_thread.join();
   if (chain->event_thread.joinable())
      chain->event_thread.join();
}


/* Frees the images and the surface. The threads have stopped. */
static void
view_free(view_swapchain *chain, const VkAllocationCallbacks *allocator)
{
   if (chain->images != NULL) {
      /* Blits still in flight write the buffers. */
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         if (chain->images[i].base.image != VK_NULL_HANDLE)
            view_fence_done(chain, i);
      }
   }
   /* Deleting the surface releases every buffer app_server still holds
    * (and its clones of our areas), so the memory can go after it. */
   if (chain->surface != NULL)
      chain->api->destroy(chain->surface);
   if (chain->images != NULL) {
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         view_image *image = &chain->images[i];
         if (image->base.image != VK_NULL_HANDLE)
            wsi_destroy_image(&chain->base, &image->base);
         if (image->area >= 0)
            delete_area(image->area);
      }
      vk_free(allocator, chain->images);
   }
   for (int fd : chain->wake) {
      if (fd >= 0)
         close(fd);
   }
   wsi_swapchain_finish(&chain->base);
   chain->~view_swapchain();
   vk_free(allocator, chain);
}


static VkResult
view_destroy(struct wsi_swapchain *wsi_chain,
             const VkAllocationCallbacks *allocator)
{
   view_swapchain *chain = view_chain(wsi_chain);
   view_stop_threads(chain);
   view_free(chain, allocator);
   return VK_SUCCESS;
}


/* Gives image `i`'s buffer to app_server, choosing DIRECT or COPY for the
 * first image when not in SHM mode. */
static VkResult
view_import(view_swapchain *chain, view_image *image)
{
   gpu_buffer_desc desc = {};
   desc.handle_type = B_GPU_BUFFER_AREA;
   desc.width = chain->extent.width;
   desc.height = chain->extent.height;
   desc.bytes_per_row = image->base.row_pitches[0];
   desc.format = B_RGB32;

   if (chain->mode == BufferMode::DIRECT) {
      area_id area = area_for(image->base.cpu_map);
      area_info info;
      if (area >= 0 && get_area_info(area, &info) == B_OK &&
          (info.protection & B_CLONEABLE_AREA) != 0) {
         desc.handle = area;
         desc.offset = (uint8_t *)image->base.cpu_map - (uint8_t *)info.address;
         std::lock_guard<std::mutex> surface(chain->surface_lock);
         if (chain->api->import_buffer(chain->surface, &desc,
                                       &image->buffer) == B_OK)
            return VK_SUCCESS;
      }
      /* Not an area app_server takes: copy, for this image and the ones
       * after it (images already imported keep their mapping). */
      chain->mode = BufferMode::COPY;
   }

   if (chain->mode == BufferMode::COPY && image->area < 0) {
      image->copy = true;
      size_t bytes = (size_t)desc.bytes_per_row * desc.height;
      image->area = view_create_area(bytes, &image->area_address,
                                     &image->area_size);
      if (image->area < 0)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* SHM: the blit buffer starts at the area; COPY: our own area. */
   desc.handle = image->area;
   desc.offset = 0;
   std::lock_guard<std::mutex> surface(chain->surface_lock);
   status_t status = chain->api->import_buffer(chain->surface, &desc,
                                               &image->buffer);
   if (status != B_OK) {
      if (chain->debug) {
         fprintf(stderr, "wsi/renga: import failed: %s\n", strerror(status));
      }
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   return VK_SUCCESS;
}


VkResult
wsi_renga_create_view_swapchain(VkDevice device,
                                struct wsi_device *wsi_device,
                                const VkSwapchainCreateInfoKHR *create_info,
                                const VkAllocationCallbacks *allocator,
                                void *view,
                                struct wsi_swapchain **swapchain_out)
{
   /* B_RGB32 is BGRA in memory, as the GpuSurface path takes it. */
   if (create_info->imageFormat != VK_FORMAT_B8G8R8A8_UNORM &&
       create_info->imageFormat != VK_FORMAT_B8G8R8A8_SRGB)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const surface_api *api = renga_surface_api();
   if (api == NULL)
      return VK_ERROR_INITIALIZATION_FAILED;

   gpu_surface *surface = NULL;
   status_t status = api->create((BView *)view, 0, &surface);
   if (status != B_OK) {
      /* B_NOT_SUPPORTED: an app_server before Renga's GPU step 3a. */
      if (debug_get_bool_option("RENGA_WSI_DEBUG", false)) {
         fprintf(stderr, "wsi/renga: no GpuSurface: %s\n", strerror(status));
      }
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   void *memory = vk_zalloc(allocator, sizeof(view_swapchain), 8,
                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (memory == NULL) {
      api->destroy(surface);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   view_swapchain *chain = new (memory) view_swapchain();
   chain->api = api;
   chain->surface = surface;
   chain->extent = create_info->imageExtent;
   chain->debug = debug_get_bool_option("RENGA_WSI_DEBUG", false);
   chain->mode = wsi_device->has_import_memory_host
      ? BufferMode::SHM : BufferMode::DIRECT;
   chain->next_present_id = 1;
   chain->lost = VK_SUCCESS;
   chain->wake[0] = chain->wake[1] = -1;

   struct wsi_cpu_image_params cpu_params = {
      .base = { .image_type = WSI_IMAGE_TYPE_CPU },
      .alloc_shm = chain->mode == BufferMode::SHM ? view_alloc_shm : NULL,
   };

   VkResult result = wsi_swapchain_init(wsi_device, &chain->base, device,
                                        create_info, &cpu_params.base,
                                        allocator);
   if (result != VK_SUCCESS) {
      api->destroy(surface);
      chain->~view_swapchain();
      vk_free(allocator, chain);
      return result;
   }

   chain->base.destroy = view_destroy;
   chain->base.get_wsi_image = view_get_wsi_image;
   chain->base.acquire_next_image = view_acquire_next_image;
   chain->base.release_images = view_release_images;
   chain->base.queue_present = view_queue_present;
   chain->base.wait_for_present = view_wait_for_present;
   chain->base.present_mode =
      wsi_swapchain_get_present_mode(wsi_device, create_info);
   chain->base.image_count = create_info->minImageCount;

   chain->images = (view_image *)vk_zalloc(allocator,
      sizeof(view_image) * chain->base.image_count, 8,
      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (chain->images == NULL) {
      view_free(chain, allocator);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   for (uint32_t i = 0; i < chain->base.image_count; i++)
      chain->images[i].area = -1;

   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      view_image *image = &chain->images[i];
      tls_creating_chain = chain;
      result = wsi_create_image(&chain->base, &chain->base.image_info,
                                &image->base);
      tls_creating_chain = NULL;
      if (result == VK_SUCCESS && chain->mode == BufferMode::SHM &&
          image->area < 0)
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
      if (result == VK_SUCCESS)
         result = view_import(chain, image);
      if (result != VK_SUCCESS) {
         view_free(chain, allocator);
         return result;
      }
      image->state = ImageState::FREE;
   }

   if (pipe(chain->wake) != 0) {
      chain->wake[0] = chain->wake[1] = -1;
      view_free(chain, allocator);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   try {
      chain->present_thread = std::thread(view_present_thread, chain);
      chain->event_thread = std::thread(view_event_thread, chain);
   } catch (...) {
      view_stop_threads(chain);
      view_free(chain, allocator);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   if (chain->debug) {
      static const char *const modes[] = { "shm", "direct", "copy" };
      fprintf(stderr, "wsi/renga: GpuSurface swapchain %ux%u, %u images, "
              "present mode %d, buffers %s\n", chain->extent.width,
              chain->extent.height, chain->base.image_count,
              chain->base.present_mode, modes[(int)chain->mode]);
   }

   *swapchain_out = &chain->base;
   return VK_SUCCESS;
}

#endif /* RENGA_HAVE_GPU_SURFACE */
