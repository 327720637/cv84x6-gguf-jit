/*
 * Clean-room minimal C ABI declarations for CI link-only cross-compilation
 * and symbol-resolution checks against libbmlib.so.0 (24 unversioned symbols).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * NOTE: This header is strictly for hardware-free CI linking and QEMU dlopen
 * verification. Real CV84X6 devices provide libbmlib.so.0 via the system
 * sophon-soc-libsophon package at runtime. Do NOT bundle the stub library
 * into any release .deb archive.
 */
#ifndef CV84X6_CI_BMLIB_RUNTIME_H
#define CV84X6_CI_BMLIB_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    BM_SUCCESS = 0,
    BM_ERR_FAILURE = -1
} bm_status_t;

struct bm_context;
typedef struct bm_context *bm_handle_t;
typedef void *tpu_kernel_module_t;
typedef int tpu_kernel_function_t;

/*
 * Opaque ABI-sized descriptor types matching AArch64 AAPCS64 struct passing
 * conventions (sizeof > 16 bytes -> indirect pass/return via pointer/x8).
 */
typedef struct {
    uint64_t opaque[3];
} bm_device_mem_t;

typedef struct {
    uint64_t opaque[4];
} bm_device_mem_u64_t;

typedef struct {
    uint64_t heap_meta;
    uint64_t mem_total;
    uint64_t mem_avail;
    uint64_t reserved[2];
} bm_heap_stat_byte_t;

struct bm_misc_info {
    int pcie_soc_mode; /* 0: PCIe EP, 1: SoC */
    int ddr_ecc_enable;
    long long ddr0a_size;
    long long ddr0b_size;
    long long ddr1_size;
    long long ddr2_size;
    unsigned int chipid;
    int tpu_core_num;
    unsigned long chipid_bit_mask;
    unsigned int driver_version;
    int domain_bdf;
    int board_version;
    int a53_enable;
    int dyn_enable;
};

bm_status_t bm_dev_getcount(int *count);
bm_status_t bm_dev_request(bm_handle_t *handle, int devid);
void bm_dev_free(bm_handle_t handle);
bm_status_t bm_get_misc_info(bm_handle_t handle, struct bm_misc_info *pmisc_info);

bm_status_t bm_malloc_device_byte_u64(
    bm_handle_t handle, bm_device_mem_u64_t *pmem, unsigned long long size);
bm_status_t bm_malloc_device_byte_heap_mask_u64(
    bm_handle_t handle, bm_device_mem_u64_t *pmem, int heap_id_mask, unsigned long long size);
void bm_free_device_u64(bm_handle_t handle, bm_device_mem_u64_t mem);

bm_status_t bm_memcpy_s2d_partial_offset_u64(
    bm_handle_t handle, bm_device_mem_u64_t dst, void *src,
    unsigned long long size, unsigned long long offset);
bm_status_t bm_memcpy_d2s_partial_offset_u64(
    bm_handle_t handle, void *dst, bm_device_mem_u64_t src,
    unsigned long long size, unsigned long long offset);
bm_status_t bm_memcpy_d2d_byte_u64(
    bm_handle_t handle, bm_device_mem_u64_t dst, unsigned long long dst_offset,
    bm_device_mem_u64_t src, unsigned long long src_offset, unsigned long long size);
bm_status_t bm_memset_device(bm_handle_t handle, int value, bm_device_mem_t mem);

bm_status_t bm_mem_mmap_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t *dmem, unsigned long long *vmem);
bm_status_t bm_mem_unmap_device_mem_u64(
    bm_handle_t handle, void *vmem, unsigned long long size);
bm_status_t bm_mem_flush_partial_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t *dmem,
    unsigned long long offset, unsigned long long size);
bm_status_t bm_mem_invalidate_partial_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t *dmem,
    unsigned long long offset, unsigned long long size);

bm_device_mem_t bm_mem_from_device(unsigned long long device_addr, unsigned int len);
unsigned long long bm_mem_get_device_addr_u64(bm_device_mem_u64_t mem);

bm_status_t bm_get_gmem_total_heap_num(bm_handle_t handle, unsigned int *heap_num);
bm_status_t bm_get_gmem_heap_stat_byte_by_id(
    bm_handle_t handle, bm_heap_stat_byte_t *pheap_byte, unsigned int heap_id);

bm_status_t bm_set_core_affinity(bm_handle_t handle, int core_start, int core_num);
bm_status_t bm_thread_sync_from_core(bm_handle_t handle, int core_id);

tpu_kernel_module_t tpu_kernel_load_module_file_key(
    bm_handle_t handle, const char *filename, const char *key, size_t size);
bm_status_t tpu_kernel_free_module(bm_handle_t handle, tpu_kernel_module_t module);
tpu_kernel_function_t tpu_kernel_get_function(
    bm_handle_t handle, tpu_kernel_module_t module, const char *function);
bm_status_t tpu_kernel_launch_from_multi_cores(
    bm_handle_t handle, tpu_kernel_function_t function, void *args, size_t size,
    int group_num, int block_num);

#ifdef __cplusplus
}
#endif

#endif /* CV84X6_CI_BMLIB_RUNTIME_H */
