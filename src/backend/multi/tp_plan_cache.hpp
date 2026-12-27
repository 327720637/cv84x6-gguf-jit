#pragma once

#include "backend/stats.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cv84x6::backend {

// Owned by one backend context. A hit does not change insertion order.
// The caller finishes using all rank plans before another lookup can evict them.
template<class RankPlan, size_t Capacity>
class TpPlanCache {
    static_assert(Capacity > 0);
    using Plans = std::vector<RankPlan>;

public:
    template<class Build>
    Plans* get_or_build(uint64_t key, BackendStats& stats, size_t ranks, Build&& build) {
        if (auto it = plans_.find(key); it != plans_.end()) {
            ++stats.plan_cache_hits;
            return &it->second;
        }
        ++stats.plan_cache_misses;
        // Release old ION allocations before constructing their replacement.
        if (plans_.size() == Capacity) {
            plans_.erase(order_[first_]);
            first_ = (first_ + 1) % Capacity;
        }
        Plans built(ranks);
        build(built);
        // Publishing the FIFO key after a successful insertion cannot allocate.
        const size_t tail = (first_ + plans_.size()) % Capacity;
        auto it = plans_.emplace(key, std::move(built)).first;
        order_[tail] = key;
        return &it->second;
    }

private:
    std::unordered_map<uint64_t, Plans> plans_;
    std::array<uint64_t, Capacity> order_{};
    size_t first_ = 0;
};

} // namespace cv84x6::backend
