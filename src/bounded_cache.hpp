#pragma once

#include <cstddef>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace cv84x6::detail {

// Builds happen outside the lock. Eviction releases only the cache reference,
// so another thread can finish patching a template or executing an ION plan.
template<class Key, class Value, class Hash = std::hash<Key>>
class BoundedCache {
public:
    using Handle = std::shared_ptr<const Value>;

    BoundedCache(size_t max_entries, size_t max_bytes)
        : max_entries_(max_entries), max_bytes_(max_bytes) {}

    Handle find(const Key& key) {
        std::lock_guard<std::mutex> guard(mu_);
        const auto it = map_.find(key);
        return it == map_.end() ? nullptr : touch(it->second);
    }

    Handle insert(const Key& key, Handle value, size_t bytes) {
        if (!value || !max_entries_ || bytes > max_bytes_) return value;
        std::lock_guard<std::mutex> guard(mu_);
        const auto it = map_.find(key);
        if (it != map_.end()) return touch(it->second);
        while (map_.size() >= max_entries_ || bytes > max_bytes_ - used_) {
            const auto victim = map_.find(order_.back());
            used_ -= victim->second.bytes;
            map_.erase(victim);
            order_.pop_back();
        }
        order_.push_front(key);
        try {
            map_.emplace(key, Entry{value, bytes, order_.begin()});
        } catch (...) {
            order_.pop_front();
            throw;
        }
        used_ += bytes;
        return value;
    }

private:
    struct Entry {
        Handle value;
        size_t bytes;
        typename std::list<Key>::iterator pos;
    };

    Handle touch(Entry& entry) {
        order_.splice(order_.begin(), order_, entry.pos);
        return entry.value;
    }

    const size_t max_entries_, max_bytes_;
    size_t used_ = 0;
    std::mutex mu_;
    std::list<Key> order_;
    std::unordered_map<Key, Entry, Hash> map_;
};

} // namespace cv84x6::detail
