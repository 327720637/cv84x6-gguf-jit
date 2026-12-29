#pragma once

#include "sim_isa_decode.hpp"
#include "sim_profile.hpp"
#include "sim_topology.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace cv84x6::sim {

enum class SimPhaseKind : uint8_t {
    Prefill = 0,
    Decode = 1,
};

enum class SimHostXferKind : uint8_t {
    S2D = 0,
    D2S = 1,
    Flush = 2,
    Invalidate = 3,
};

struct LaunchTimingSample {
    int dev_id = 0;
    uint32_t num_cores = 4u;
    uint32_t chip_count = 1u;
    bool is_multi_chip = false;
    SimPhaseKind phase = SimPhaseKind::Decode;
    uint32_t inferred_tokens = 1u;
    uint32_t max_mm2_m = 0u;
    uint32_t min_mm2_m = 0u;

    double tiu_ms = 0.0;          // Active TIU compute time (core-averaged)
    double gdma_ms = 0.0;         // Active GDMA transfer time (core-averaged)
    double interconnect_ms = 0.0; // C2C / PCIe / Switch / Cascade transfer time
    double fw_ms = 0.0;           // Firmware launch/sync + MsgSync overhead
    double host_ms = 0.0;         // Non-overlapped ARM host scheduling overhead
    double total_ms = 0.0;        // End-to-end discrete-event wall time for this launch
    double bubble_ms = 0.0;       // Engine idle/stall bubble time inside launch

    // Causal multi-device timeline timestamps (ms) assigned at commit time
    double start_ms = 0.0;
    double end_ms = 0.0;

    uint64_t bdc_cmds = 0;
    uint64_t gdma_cmds = 0;
    uint64_t cdma_cmds = 0;
    uint64_t msg_sync_barriers = 0;
    uint64_t ddr_bytes = 0;
    uint64_t l2_bytes = 0;
    uint64_t tiu_flops = 0;
    uint64_t mm2_flops = 0;
    uint64_t lm_head_mm2_flops = 0;
    bool is_lm_head_like = false;

    // Exact ISA-level observables (zero model-name heuristics):
    //   - anchor_weight_tokens: M-row sum on Layer-0 first kTagLayerWeights tile on dev 0
    //   - writes_logits_tag / logits_write_bytes: GDMA writes to kTagLogitsOut (Tag 12)
    //   - dynamic_jit_bytes: dynamically recompiled BDC+GDMA bytes (stream cache re-write misses)
    uint32_t anchor_weight_tokens = 0u;
    bool touches_anchor_weight = false;
    bool writes_logits_tag = false;
    uint64_t logits_write_bytes = 0;
    std::array<uint64_t, 4> rank_logits_write_bytes{};
    uint64_t dynamic_jit_bytes = 0;
    bool valid = true; // False for malformed ranks or an unsatisfiable dependency graph.
};

struct SimTimingSummary {
    SimTopoKind topo = SimTopoKind::SingleSoc;
    SimExecMode exec_mode = SimExecMode::FullCuda;
    bool cuda_active = false;
    std::string cuda_gpu_name;
    std::string cuda_mem_mode;

    uint64_t total_launches = 0;
    uint64_t prefill_launches = 0;
    uint64_t decode_launches = 0;
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 0;

    double prefill_total_ms = 0.0;
    double decode_total_ms = 0.0;
    double predicted_prefill_tps = 0.0;
    double predicted_decode_tps = 0.0;

    double tiu_ms = 0.0;
    double gdma_ms = 0.0;
    double interconnect_ms = 0.0;
    double fw_ms = 0.0;
    double host_ms = 0.0;
    double total_ms = 0.0;
    double bubble_ms = 0.0;

    double core_utilization_pct = 0.0;
    double ddr_bw_utilization_pct = 0.0;
    double bubble_pct = 0.0;

    uint64_t total_bdc_cmds = 0;
    uint64_t total_gdma_cmds = 0;
    uint64_t total_cdma_cmds = 0;
    uint64_t total_ddr_bytes = 0;
    uint64_t total_interconnect_bytes = 0;
    uint64_t total_tiu_flops = 0;
    uint64_t cuda_kernels_launched = 0;
    double cuda_kernel_ms = 0.0;
    uint64_t peak_ion_bytes = 0;
};

// 9-Engine (4x TIU + 4x GDMA + 1x CDMA) discrete-event microarchitecture timing engine
// backed by silicon-calibrated sim/hw_profile.hpp, with shared LPDDR5X contention,
// multi-chip C2C/PCIe/Switch/Cascade congestion modeling, causal multi-device timeline
// overlap (TP/PP), and structured JSON / bilingual report generation.
class SimTimingEngine {
public:
    SimTimingEngine(const SimHwProfile& profile, const SimTopologyConfig& topo);

    // Evaluate a single-chip multi-core (1/2/4-core) launch using exact cmd_id_dep & MsgSync timelines.
    LaunchTimingSample simulate_single_chip_launch(
        int dev_id,
        uint32_t num_cores,
        const std::array<std::vector<SimDecodedBdc>, kCoreNum>& bdc_streams,
        const std::array<std::vector<SimDecodedGdma>, kCoreNum>& gdma_streams,
        uint32_t group_repeat = 1u);

    // Zero-copy pointer overload for fast TimingOnly simulation.
    LaunchTimingSample simulate_single_chip_launch_ptrs(
        int dev_id,
        uint32_t num_cores,
        const std::array<const std::vector<SimDecodedBdc>*, kCoreNum>& bdc_streams,
        const std::array<const std::vector<SimDecodedGdma>*, kCoreNum>& gdma_streams,
        uint32_t group_repeat = 1u,
        uint64_t dynamic_jit_bytes = 0ULL,
        uint64_t tag9_phys_base = 0ULL);

    // Evaluate a synchronized multi-chip (2-chip C2C or 4-chip switch/cascade) launch
    // across N chips including 9-engine overlap and CDMA interconnect rendezvous.
    LaunchTimingSample simulate_multi_chip_launch(
        uint32_t chip_num,
        uint32_t num_cores,
        const std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>>& rank_bdc,
        const std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>>& rank_gdma,
        const std::vector<std::vector<SimDecodedCdma>>& rank_cdma,
        uint64_t dynamic_jit_bytes = 0ULL,
        uint64_t r0_tag9_phys_base = 0ULL,
        uint32_t first_dev = 0u);

    // Record an explicit cross-chip interconnect transfer (e.g. DeviceLink d2s/s2d or DirectMmapDma
    // or multi-chip Switch/Cascade point-to-point / AllReduce flow) onto the congestion timeline.
    double record_interconnect_transfer(int src_dev, int dst_dev, uint64_t bytes,
                                        bool is_direct_mmap, bool is_allreduce = false,
                                        uint32_t concurrent_flows = 1u);

    // Observe host<->device transfers during active inference (after first launch) to track
    // PP handoffs, C2C=0 host AllReduce, host PLE/QSA/RoPE transfers, and logits readback causally.
    void observe_host_transfer(int dev_id, SimHostXferKind kind, uint64_t bytes,
                               bool is_repeated_buf = true, uint64_t alloc_id = 0);

    // Observe an intra-device D2D copy (bm_memcpy_d2d_byte_u64), modeling 1-core MCU GDMA latency
    // and marking exact PP stage chunk-end handoff timestamps on `dev_id`.
    void observe_device_d2d(int dev_id, uint64_t bytes);

    // Notify synchronously at tpu_kernel_launch enqueue time (before worker execution) so causal
    // async overlap detection (A/B TP C2C=0 and MoE SharedExp/JIT) is 100% race-free.
    void notify_device_launch(int dev_id);

    // Notify that the host explicitly synchronized (bm_thread_sync_from_core) on `dev_id`,
    // distinguishing synchronous full-RTT launches from pipelined back-to-back async launches.
    void notify_device_sync(int dev_id);

    // Record a completed launch sample into the running report accumulator.
    void commit_sample(const LaunchTimingSample& sample);

    // Update runtime metadata (CUDA status, peak ION, exec mode) for the final report.
    void set_runtime_meta(SimExecMode exec_mode, bool cuda_active,
                          const std::string& gpu_name, const std::string& cuda_mem_mode,
                          uint64_t cuda_kernels, double cuda_kernel_ms,
                          uint64_t peak_ion_bytes);

    void reset();
    SimTimingSummary summarize(uint64_t override_prefill_tokens = 0,
                               uint64_t override_decode_tokens = 0) const;

    const SimHwProfile& profile() const noexcept { return profile_; }
    const SimTopologyConfig& topology() const noexcept { return topo_; }

    // Serialization and human-readable formatting helpers
    static std::string to_json(const SimTimingSummary& s);
    static bool from_json(const std::string& json_text, SimTimingSummary& out, std::string* err = nullptr);
    static std::string format_report(const SimTimingSummary& s, const std::string& lang = "zh");

private:
    double bdc_op_duration_ns(const SimDecodedBdc& cmd, uint64_t& out_flops) const noexcept;
    double gdma_op_duration_ns(const SimDecodedGdma& cmd, uint32_t chip_rank,
                               uint32_t concurrent_ddr_cores,
                               uint64_t& out_ddr_bytes, uint64_t& out_l2_bytes,
                               bool& out_uses_ddr) const noexcept;
    double cdma_transfer_ns(uint64_t bytes, bool is_reduce, bool is_switch, bool is_cascade,
                            uint32_t hops = 1u) const noexcept;

    SimHwProfile profile_;
    SimTopologyConfig topo_;
    bool trace_enabled_ = false;
    bool force_host_xfer_env_ = false;
    mutable std::atomic<uint64_t> prefill_anchor_w_addr_{0ULL};

    mutable std::mutex mu_;
    std::vector<LaunchTimingSample> samples_;
    double extra_interconnect_ms_ = 0.0;
    uint64_t extra_interconnect_bytes_ = 0;

    // Multi-chip link congestion clocks (in ns) for Switch fabric and Cascade links 0..2
    std::array<double, 4> ep_link_clock_ns_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 3> cascade_link_clock_ns_ = {0.0, 0.0, 0.0};
    double switch_fabric_clock_ns_ = 0.0;

    // Causal per-device clocks (ms) and recent host transfer tracker for PP/TP overlap
    std::array<double, 4> dev_clock_ms_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> dev_synced_clock_ms_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> dev_input_ready_ms_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> dev_post_inflight_ready_ms_ = {0.0, 0.0, 0.0, 0.0};
    std::array<uint32_t, 4> dev_inflight_launches_ = {0, 0, 0, 0};
    std::array<uint64_t, 4> dev_enqueued_seq_ = {0, 0, 0, 0};
    std::array<std::deque<double>, 4> dev_pp_handoff_fifo_{};
    std::array<std::deque<double>, 4> dev_input_ready_fifo_{};
    std::array<uint64_t, 4> dev_launch_seq_ = {0, 0, 0, 0};
    std::array<double, 4> dev_last_start_ms_ = {0.0, 0.0, 0.0, 0.0};
    std::array<uint64_t, 4> dev_last_ddr_ = {0, 0, 0, 0};
    std::array<uint64_t, 4> dev_last_flops_ = {0, 0, 0, 0};
    std::array<bool, 4> dev_last_writes_logits_ = {false, false, false, false};
    std::array<bool, 4> dev_synced_since_launch_ = {true, true, true, true};
    std::array<uint64_t, 4> last_ar_launch_seq_ = {0, 0, 0, 0};
    uint64_t host_ar_bytes_ = 0;
    double last_ar_producer_ms_ = 0.0;
    bool last_ar_was_async_ = false;
    std::array<uint64_t, 4> last_s2d_bytes_ = {0, 0, 0, 0};
    double xfer_bus_clock_ms_ = 0.0;
    double host_cpu_clock_ms_ = 0.0;
    std::array<double, 4> dev_last_readback_ready_ms_ = {0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> dev_host_staged_ready_ms_ = {0.0, 0.0, 0.0, 0.0};
    std::array<bool, 4> dev_saw_host_d2s_ = {false, false, false, false};
    bool has_any_launch_ = false;
    bool saw_pp_handoff_ = false;
    bool saw_tp_ar_ = false;
    bool matched_tp_sibling_ever_ = false;
    SimPhaseKind last_phase_ = SimPhaseKind::Decode;

    struct PendingHostAr {
        uint64_t bytes = 0;
        uint32_t d2s_mask = 0;
        uint32_t s2d_mask = 0;
    };
    // Several equal-sized tiles may complete downloads before any upload.
    std::deque<PendingHostAr> pending_host_ar_;

    struct PendingPrelaunchXfer {
        SimHostXferKind kind = SimHostXferKind::Flush;
        uint64_t bytes = 0;
        double xfer_ms = 0.0;
        bool is_cpu_fallback_return = false;
    };
    std::array<std::vector<PendingPrelaunchXfer>, 4> pending_prelaunch_xfers_;

    struct PreFirstLaunchXfer {
        int dev_id = 0;
        SimHostXferKind kind = SimHostXferKind::Flush;
        uint64_t bytes = 0;
        double xfer_ms = 0.0;
        uint64_t alloc_id = 0;
    };
    std::vector<PreFirstLaunchXfer> pre_first_launch_xfers_;
    std::vector<std::pair<uint64_t, uint64_t>> seen_runtime_alloc_sizes_;

    std::vector<std::pair<double, double>> pp_xfer_intervals_;
    std::vector<std::pair<double, double>> tg_xfer_intervals_;

    struct HostXferEvent {
        int dev_id = 0;
        SimHostXferKind kind = SimHostXferKind::S2D;
        uint64_t bytes = 0;
        double ts_ms = 0.0;
    };
    std::vector<HostXferEvent> recent_xfers_;
    uint64_t observed_logits_bytes_ = 0;
    int observed_logits_dev_ = 0;
    std::array<double, 4> logits_read_us_{};
    std::array<uint64_t, 4> logits_read_bytes_{};
    uint32_t logits_read_mask_ = 0;
    double observed_sharded_read_us_ = 0;
    uint64_t observed_sharded_logits_bytes_ = 0;
    uint64_t observed_replicated_logits_bytes_ = 0;
    double observed_replicated_read_us_ = 0.0;
    uint64_t observed_isa_logits_bytes_ = 0;
    int observed_isa_logits_dev_ = 0;
    uint32_t isa_logits_n_writers_ = 0;
    std::array<uint64_t, 4> last_isa_rank_logits_bytes_{};
    std::array<uint64_t, 4> last_isa_rank_logits_seq_{};
    double prefill_host_xfer_ms_ = 0.0;
    double decode_host_xfer_ms_ = 0.0;
    double prefill_interconnect_ms_ = 0.0;
    double decode_interconnect_ms_ = 0.0;

    SimExecMode exec_mode_ = SimExecMode::FullCuda;
    bool cuda_active_ = false;
    std::string cuda_gpu_name_;
    std::string cuda_mem_mode_ = "cpu_fallback";
    uint64_t cuda_kernels_launched_ = 0;
    double cuda_kernel_ms_ = 0.0;
    uint64_t peak_ion_bytes_ = 0;
};

} // namespace cv84x6::sim
