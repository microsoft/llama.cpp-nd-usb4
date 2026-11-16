#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>

// These limits and the admission rule are part of the ND graph-cache protocol.
static constexpr size_t RPC_GRAPH_CACHE_MAX = 1024;
static constexpr size_t RPC_GRAPH_CACHE_BYTES = 64 * 1024 * 1024;

template <typename T>
class rpc_graph_cache {
public:
    rpc_graph_cache() = default;
    rpc_graph_cache(const rpc_graph_cache &) = delete;
    rpc_graph_cache & operator=(const rpc_graph_cache &) = delete;
    rpc_graph_cache(rpc_graph_cache &&) = default;
    rpc_graph_cache & operator=(rpc_graph_cache &&) = default;

    static bool cacheable(uint64_t uid, size_t bytes) {
        return uid != 0 && bytes <= RPC_GRAPH_CACHE_BYTES;
    }

    T * find(uint64_t uid) {
        auto it = entries.find(uid);
        return it == entries.end() ? nullptr : &it->second;
    }

    T & insert(uint64_t uid, size_t bytes) {
        assert(cacheable(uid, bytes) && find(uid) == nullptr);
        if (entries.size() >= RPC_GRAPH_CACHE_MAX || bytes > RPC_GRAPH_CACHE_BYTES - used_bytes) {
            clear();
        }
        used_bytes += bytes;
        return entries[uid];
    }

    void clear() {
        entries.clear();
        used_bytes = 0;
    }

    // True when admitting `bytes` more would clear the cache first.
    bool admission_clears(size_t bytes) const {
        return entries.size() >= RPC_GRAPH_CACHE_MAX || bytes > RPC_GRAPH_CACHE_BYTES - used_bytes;
    }

    // Empties the cache like clear(), but hands the entries to the caller (who may still be
    // executing them) instead of destroying them.
    std::unordered_map<uint64_t, T> take_all() {
        std::unordered_map<uint64_t, T> taken = std::move(entries);
        entries.clear();
        used_bytes = 0;
        return taken;
    }

    size_t size() const { return entries.size(); }
    size_t bytes() const { return used_bytes; }

private:
    std::unordered_map<uint64_t, T> entries;
    size_t used_bytes = 0;
};