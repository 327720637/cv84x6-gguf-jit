#pragma once

#include "cv84x6/types.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace cv84x6::detail {

// The submitting thread owns the callback and runs slot zero. A failed slot
// still participates in the join before any captured buffers can unwind.
class WorkerPool {
public:
    using Task = std::function<void(uint32_t)>;

    static constexpr uint32_t kMaxWorkers = 8u;
    static_assert(kMaxWorkers >= kCoreNum, "kMaxWorkers must be >= kCoreNum");

    static uint32_t host_workers() noexcept {
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) return kCoreNum;
        return std::max<uint32_t>(kCoreNum, std::min<uint32_t>(kMaxWorkers, hw));
    }

    WorkerPool() = default;
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> guard(mu_);
            stop_ = true;
        }
        work_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }

    void run_ncore(uint32_t count, const Task& task) {
        if (!count || count > kMaxWorkers) throw std::invalid_argument("invalid worker count");
        if (count == 1) return task(0);
        std::lock_guard<std::mutex> serial(submit_);
        {
            std::lock_guard<std::mutex> guard(mu_);
            // A partially started pool is safe to retry after a thread creation failure.
            for (uint32_t i = 1; i < count; ++i) {
                auto& worker = workers_[i - 1];
                if (!worker.joinable()) worker = std::thread(&WorkerPool::loop, this, i, generation_);
            }
            count_ = count;
            pending_ = count - 1;
            task_ = &task;
            ++generation_;
        }
        work_.notify_all();
        invoke(0);
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [&] { return !pending_; });
        task_ = nullptr;
        std::exception_ptr failure;
        for (uint32_t i = 0; i < count; ++i) {
            if (!failure) failure = errors_[i];
            errors_[i] = nullptr;
        }
        lock.unlock();
        if (failure) std::rethrow_exception(failure);
    }

    void run_4core(const Task& task) { run_ncore(kCoreNum, task); }

    void parallel_for(size_t total, size_t grain, const std::function<void(size_t, size_t)>& fn,
                      uint32_t max_workers = kCoreNum) {
        if (!total) return;
        if (!grain) throw std::invalid_argument("invalid worker grain");
        const uint32_t limit = std::clamp<uint32_t>(max_workers, 1u, kMaxWorkers);
        const auto count = static_cast<uint32_t>(std::min<size_t>(limit, total / grain));
        if (count <= 1) return fn(0, total);
        const size_t width = total / count, extra = total % count;
        run_ncore(count, [&](uint32_t slot) {
            const auto first = slot * width + std::min<size_t>(slot, extra);
            fn(first, first + width + (slot < extra));
        });
    }

private:
    void invoke(uint32_t slot) noexcept {
        try {
            errors_[slot] = nullptr;
            (*task_)(slot);
        } catch (...) {
            errors_[slot] = std::current_exception();
        }
    }

    void loop(uint32_t slot, uint64_t seen) {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            work_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            if (slot >= count_) continue;
            lock.unlock();
            invoke(slot);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    std::mutex submit_, mu_;
    std::condition_variable work_, done_;
    std::array<std::thread, kMaxWorkers - 1> workers_;
    std::array<std::exception_ptr, kMaxWorkers> errors_{};
    const Task* task_ = nullptr;
    uint64_t generation_ = 0;
    uint32_t count_ = 0, pending_ = 0;
    bool stop_ = false;
};

} // namespace cv84x6::detail
