#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace cv84x6::backend {

// One cache per weight buffer and executor. Variants share the model's plan
// budget, but each distinct weight layout publishes its own immutable bindings.
template<class Pack, class Plans>
class WeightPackCache {
public:
    using Handle = std::shared_ptr<const Pack>;

    explicit WeightPackCache(std::mutex& buffer_mu) : mu_(buffer_mu) {}

    Handle find(uint64_t hash) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (!state_) return {};
        auto it = state_->packs.find(hash);
        return it == state_->packs.end() ? nullptr : it->second;
    }

    // Build and upload outside the buffer lock. Concurrent builders always
    // use the winning pack, and release any redundant ION after unlocking.
    template<class Build>
    Handle get_or_build(uint64_t hash, Build&& build) {
        if (auto cached = find(hash)) return cached;
        std::shared_ptr<Pack> pack = build();
        if (!pack) return {};
        std::lock_guard<std::mutex> lock(mu_);
        if (!state_) state_ = std::make_unique<State>();
        pack->shared_plans = state_->plans;
        return state_->packs.try_emplace(hash, pack).first->second;
    }

    // The buffer owner has stopped accepting new work before teardown.
    void clear() {
        std::unique_ptr<State> retired;
        std::lock_guard<std::mutex> lock(mu_);
        retired.swap(state_);
    }

private:
    struct State {
        std::shared_ptr<Plans> plans = std::make_shared<Plans>();
        std::unordered_map<uint64_t, Handle> packs;
    };

    std::mutex& mu_;
    std::unique_ptr<State> state_;
};

} // namespace cv84x6::backend
