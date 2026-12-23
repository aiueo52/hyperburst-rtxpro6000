#pragma once
#include "checkpoint.hpp"
#include <algorithm>
#include <limits>

namespace hbm5::native {

// Single-writer host allocator. Each edge owns exactly 64 token IDs and the
// successor ID used by that block's last shifted MTP projection. Hashes only
// select buckets. Exact keys, including the parent, define prefix identity.
class Radix {
    struct Node;
    struct Key {
        Node* parent;
        std::array<int32_t,page+1> ids;
        bool operator==(const Key&) const = default;
    };
    struct Hash {
        size_t operator()(const Key&) const noexcept;
    };
    struct Node {
        const Key* edge{};
        int children=0, readers=0, entry=-1;
    };
    struct Entry {
        Node* node{};
        std::vector<int32_t> pages;
        uint64_t touched{};
        int pins=0;
        bool terminal=false;
    };
    Node root_;
    std::unordered_map<Key,Node,Hash> edges_;
    std::vector<Entry> entries_;
    std::vector<int> refs_;
    std::vector<int32_t> free_;
    int base_;
    uint64_t clock_=0, hits_=0, reused_=0, evicted_=0, published_=0;
    int slot_victim(bool allow_protected) const;
    int page_victim() const;
    void drop(int) noexcept;
    void unref(int) noexcept;
    Node* walk(Node*,std::span<const int32_t>,int,bool);
    void prune(Node*) noexcept;
    int lookup(std::span<const int32_t>,int& split_out);
public:
    struct Lease {
        std::vector<int32_t> pages;
        int consumed=0;               // prefill progress (may include a hit)
        int pin=-1, pending=-1;       // snapshot being read / written
        int boundary=0;               // next unpublished absolute boundary
        int split=0;                  // page-aligned prefix divergence in tree
        bool pending_terminal=false;
        bool share=false;
        Lease()=default;
        Lease(const Lease&)=delete;
        Lease& operator=(const Lease&)=delete;
    };
    Radix(int pages,int snapshots,int slot_base);
    Radix(const Radix&)=delete;
    Radix& operator=(const Radix&)=delete;
    void open(Lease&, std::span<const int32_t> prompt,int initial_extra,bool share);
    bool extend(Lease&, int total_pages);
    // The state is published only after the corresponding GPU work succeeds.
    // A full-page prefix may be used only when at least one more prompt ID is known.
    int prepare(Lease&,int end,int prompt_length);
    int read_slot(const Lease& l,int live) const {
        return l.pin>=0 ? base_+l.pin : (l.consumed ? live : -1);
    }
    void commit(Lease&,std::span<const int32_t> prompt,int end);
    void release(Lease&) noexcept;
    size_t available() const { return free_.size(); }
    size_t nodes() const { return edges_.size(); }
    uint64_t hits() const { return hits_; }
    uint64_t reused_tokens() const { return reused_; }
    uint64_t evictions() const { return evicted_; }
    uint64_t published() const { return published_; }
};
} // namespace hbm5::native
