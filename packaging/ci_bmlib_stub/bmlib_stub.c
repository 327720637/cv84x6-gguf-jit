/*
 * Link-only 24-symbol ABI stub for libbmlib.so.0 (CI / QEMU dlopen check only).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Every function returns a benign failure/zero result so that symbol linking
 * and dlopen() resolution succeed without real NPU hardware, while any runtime
 * probe gracefully reports hardware unavailable.
 */
#include "bmlib_runtime.h"

#include <stddef.h>

#define STUB_EXPORT __attribute__((visibility("default")))

STUB_EXPORT bm_status_t bm_dev_getcount(int *count) {
    if (count != NULL) {
        *count = 0;
    }
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_dev_request(bm_handle_t *handle, int devid) {
    (void)devid;
    if (handle != NULL) {
        *handle = NULL;
    }
    return BM_ERR_FAILURE;
}

STUB_EXPORT void bm_dev_free(bm_handle_t handle) {
    (void)handle;
}

STUB_EXPORT bm_status_t bm_get_misc_info(
    bm_handle_t handle, struct bm_misc_info *pmisc_info) {
    (void)handle;
    (void)pmisc_info;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_malloc_device_byte_u64(
    bm_handle_t handle, bm_device_mem_u64_t *pmem, unsigned long long size) {
    (void)handle;
    (void)pmem;
    (void)size;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_malloc_device_byte_heap_mask_u64(
    bm_handle_t handle, bm_device_mem_u64_t *pmem, int heap_id_mask, unsigned long long size) {
    (void)handle;
    (void)pmem;
    (void)heap_id_mask;
    (void)size;
    return BM_ERR_FAILURE;
}

STUB_EXPORT void bm_free_device_u64(bm_handle_t handle, bm_device_mem_u64_t mem) {
    (void)handle;
    (void)mem;
}

STUB_EXPORT bm_status_t bm_memcpy_s2d_partial_offset_u64(
    bm_handle_t handle, bm_device_mem_u64_t dst, void *src,
    unsigned long long size, unsigned long long offset) {
    (void)handle;
    (void)dst;
    (void)src;
    (void)size;
    (void)offset;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_memcpy_d2s_partial_offset_u64(
    bm_handle_t handle, void *dst, bm_device_mem_u64_t src,
    unsigned long long size, unsigned long long offset) {
    (void)handle;
    (void)dst;
    (void)src;
    (void)size;
    (void)offset;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_memcpy_d2d_byte_u64(
    bm_handle_t handle, bm_device_mem_u64_t dst, unsigned long long dst_offset,
    bm_device_mem_u64_t src, unsigned long long src_offset, unsigned long long size) {
    (void)handle;
    (void)dst;
    (void)dst_offset;
    (void)src;
    (void)src_offset;
    (void)size;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_memset_device(
    bm_handle_t handle, int value, bm_device_mem_t mem) {
    (void)handle;
    (void)value;
    (void)mem;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_mem_mmap_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t *dmem, unsigned long long *vmem) {
    (void)handle;
    (void)dmem;
    if (vmem != NULL) {
        *vmem = 0;
    }
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_mem_unmap_device_mem_u64(
    bm_handle_t handle, void *vmem, unsigned long long size) {
    (void)handle;
    (void)vmem;
    (void)size;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_mem_flush_partial_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t *dmem,
    unsigned long long offset, unsigned long long size) {
    (void)handle;
    (void)dmem;
    (void)offset;
    (void)size;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_mem_invalidate_partial_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t *dmem,
    unsigned long long offset, unsigned long long size) {
    (void)handle;
    (void)dmem;
    (void)offset;
    (void)size;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_device_mem_t bm_mem_from_device(
    unsigned long long device_addr, unsigned int len) {
    bm_device_mem_t mem = {{0, 0, 0}};
    (void)device_addr;
    (void)len;
    return mem;
}

STUB_EXPORT unsigned long long bm_mem_get_device_addr_u64(bm_device_mem_u64_t mem) {
    (void)mem;
    return 0ULL;
}

STUB_EXPORT bm_status_t bm_get_gmem_total_heap_num(
    bm_handle_t handle, unsigned int *heap_num) {
    (void)handle;
    if (heap_num != NULL) {
        *heap_num = 0;
    }
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_get_gmem_heap_stat_byte_by_id(
    bm_handle_t handle, bm_heap_stat_byte_t *pheap_byte, unsigned int heap_id) {
    (void)handle;
    (void)pheap_byte;
    (void)heap_id;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_set_core_affinity(
    bm_handle_t handle, int core_start, int core_num) {
    (void)handle;
    (void)core_start;
    (void)core_num;
    return BM_ERR_FAILURE;
}

STUB_EXPORT bm_status_t bm_thread_sync_from_core(bm_handle_t handle, int core_id) {
    (void)handle;
    (void)core_id;
    return BM_ERR_FAILURE;
}

STUB_EXPORT tpu_kernel_module_t tpu_kernel_load_module_file_key(
    bm_handle_t handle, const char *filename, const char *key, size_t size) {
    (void)handle;
    (void)filename;
    (void)key;
    (void)size;
    return NULL;
}

STUB_EXPORT bm_status_t tpu_kernel_free_module(
    bm_handle_t handle, tpu_kernel_module_t module) {
    (void)handle;
    (void)module;
    return BM_ERR_FAILURE;
}

STUB_EXPORT tpu_kernel_function_t tpu_kernel_get_function(
    bm_handle_t handle, tpu_kernel_module_t module, const char *function) {
    (void)handle;
    (void)module;
    (void)function;
    return -1;
}

STUB_EXPORT bm_status_t tpu_kernel_launch_from_multi_cores(
    bm_handle_t handle, tpu_kernel_function_t function, void *args, size_t size,
    int group_num, int block_num) {
    (void)handle;
    (void)function;
    (void)args;
    (void)size;
    (void)group_num;
    (void)block_num;
    return BM_ERR_FAILURE;
}
