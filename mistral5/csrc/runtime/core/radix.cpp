#include "radix.hpp"
#include <stdexcept>

namespace hbm5::native {
namespace {
constexpr int anchor_first = 1024;
constexpr int anchor_second = 2048;
constexpr int sparse_stride = 4096;

int next_milestone(int consumed,int split,int terminal) {
    int best=terminal;
    if (consumed<anchor_first) best=std::min(best,anchor_first);
    else if (consumed<anchor_second) best=std::min(best,anchor_second);
    else best=std::min(best,((consumed/sparse_stride)+1)*sparse_stride);
    if (split>consumed && split<best) best=split;
    return best;
}
} // namespace

size_t Radix::Hash::operator()(const Key& k) const noexcept {
    size_t value = reinterpret_cast<uintptr_t>(k.parent) ^ 14695981039346656037ull;
    for (auto id:k.ids) value=(value^uint32_t(id))*1099511628211ull;
    return value;
}

Radix::Radix(int pages,int snapshots,int slot_base):base_(slot_base) {
    if (pages<1 || pages>max_batch*(max_length/page) || snapshots<0 || snapshots>8192 ||
        slot_base<0 || slot_base>8192-snapshots)
        throw std::invalid_argument("invalid radix capacity");
    entries_.resize(snapshots);
    refs_.resize(pages);
    free_.reserve(pages);
    for (int i=pages;i>0;--i) free_.push_back(i-1);
}

Radix::Node* Radix::walk(Node* parent,std::span<const int32_t> ids,int begin,bool create) {
    Key k{parent,{}};
    std::copy_n(ids.data()+begin,page+1,k.ids.data());
    if (!create) {
        auto it=edges_.find(k);
        return it==edges_.end() ? nullptr : &it->second;
    }
    auto [it,inserted]=edges_.try_emplace(k);
    if (inserted) {
        ++parent->children;
        it->second.edge=&it->first;
    }
    return &it->second;
}

void Radix::prune(Node* n) noexcept {
    while (n!=&root_ && !n->children && !n->readers && n->entry<0) {
        Node* parent=n->edge->parent;
        --parent->children;
        auto it=edges_.find(*n->edge);
        edges_.erase(it);
        n=parent;
    }
}

int Radix::slot_victim(bool allow_protected) const {
    for (int i=0;i<int(entries_.size());++i) {
        const auto& entry=entries_[i];
        if (!entry.pins && !entry.node) return i;
    }
    int best=-1, best_tier=3;
    for (int i=0;i<int(entries_.size());++i) {
        const auto& entry=entries_[i];
        if (entry.pins || !entry.node) continue;
        // Tier 0: non-branching interior checkpoints and superseded prior turns.
        // Tier 1: active session leaf tips (terminal prompt boundary, children == 0).
        // Tier 2: live shared branch roots serving >= 2 cached subtrees.
        const int children=entry.node->children;
        const int tier=(children==1 || (!entry.terminal && children==0)) ? 0 :
                       (children==0 ? 1 : 2);
        if (!allow_protected && tier>0) continue;
        if (best<0 || tier<best_tier ||
            (tier==best_tier && entry.touched<entries_[best].touched)) {
            best=i;
            best_tier=tier;
        }
    }
    return best;
}

int Radix::page_victim() const {
    int best=-1, best_tier=4;
    for (int i=0;i<int(entries_.size());++i) {
        const auto& entry=entries_[i];
        if (entry.pins || !entry.node) continue;
        if (std::ranges::none_of(entry.pages,[&](int p){ return refs_[p]==1; })) continue;
        // Only entries owning exclusive tail KV pages (refs == 1) can reclaim memory.
        // a leaf peels back the branch gradually and self-demotes its parent.
        const int children=entry.node->children;
        const int tier=(!entry.terminal && children==0) ? 0 :
                       (children==0) ? 1 :
                       (children==1) ? 2 : 3;
        if (best<0 || tier<best_tier ||
            (tier==best_tier && entry.touched<entries_[best].touched)) {
            best=i;
            best_tier=tier;
        }
    }
    return best;
}

void Radix::unref(int p) noexcept {
    if (--refs_[p]==0) free_.push_back(p);
}

void Radix::drop(int id) noexcept {
    auto& e=entries_[id];
    if (!e.node) return;
    if (e.node->entry==id) e.node->entry=-1;
    prune(e.node);
    for (auto p:e.pages) unref(p);
    e.pages.clear();
    e.node=nullptr;
    e.terminal=false;
    ++evicted_;
}

int Radix::lookup(std::span<const int32_t> prompt,int& split_out) {
    Node* n=&root_;
    int best=-1, matched=0;
    for (int i=0;i+page<int(prompt.size());i+=page) {
        Node* next=walk(n,prompt,i,false);
        if (!next) break;
        n=next;
        matched=i+page;
        if (n->entry>=0) best=n->entry;
    }
    split_out=matched;
    return best;
}

bool Radix::extend(Lease& l,int total_pages) {
    if (total_pages<0 || total_pages>int(refs_.size())) return false;
    const size_t before=l.pages.size();
    if (int(before)>=total_pages) return true;
    l.pages.reserve(total_pages);
    while (int(l.pages.size())<total_pages) {
        if (free_.empty()) {
            int id=page_victim();
            if (id<0) {
                while (l.pages.size()>before) {
                    unref(l.pages.back());
                    l.pages.pop_back();
                }
                return false;
            }
            drop(id);
            continue;
        }
        int p=free_.back();
        free_.pop_back();
        l.pages.push_back(p);
        ++refs_[p];
    }
    return true;
}

void Radix::open(Lease& l,std::span<const int32_t> prompt,int initial_extra,bool share) {
    if (!l.pages.empty() || prompt.empty() || prompt.size()>=max_length ||
        initial_extra<=0 || initial_extra>max_length-int(prompt.size()))
        throw std::invalid_argument("invalid cache admission");
    int need=(int(prompt.size())+initial_extra+page-1)/page;
    if (need>int(refs_.size())) throw std::length_error("request exceeds physical page count");
    l.share=share && !entries_.empty();
    l.pages.reserve(need);
    l.split=0;
    l.pin=l.share ? lookup(prompt,l.split) : -1;
    if (l.pin>=0) {
        auto& e=entries_[l.pin];
        ++e.pins;
        const uint64_t now=++clock_;
        e.touched=now;
        for (Node* anc=e.node;anc && anc!=&root_;anc=anc->edge->parent) {
            if (anc->entry>=0 && anc->children>=2)
                entries_[anc->entry].touched=now;
        }
        for (auto id:e.pages) {
            ++refs_[id];
            l.pages.push_back(id);
        }
        l.consumed=int(e.pages.size())*page;
    }
    if (!extend(l,need)) {
        release(l);
        throw std::length_error("all KV pages are leased");
    }
    if (l.pin>=0) {
        ++hits_;
        reused_+=l.consumed;
    }
}

int Radix::prepare(Lease& l,int end,int length) {
    if (l.pages.empty() || end<=l.consumed || end>length || length>int(l.pages.size())*page ||
        l.pending>=0) throw std::invalid_argument("invalid prefill plan");
    const int terminal=(length-1)/page*page;
    if (!l.share || terminal<=l.consumed) return -1;
    const int target=next_milestone(l.consumed,l.split,terminal);
    const int upto=std::min(end,terminal)/page*page;
    if (upto<target) return -1;
    const bool is_terminal=(target==terminal);
    int slot=slot_victim(is_terminal);
    if (slot<0) return -1;
    drop(slot);
    l.boundary=target;
    l.pending=slot;
    l.pending_terminal=is_terminal;
    ++entries_[slot].pins;
    return base_+slot;
}

void Radix::commit(Lease& l,std::span<const int32_t> prompt,int end) {
    if (l.pages.empty() || end<=l.consumed || end>int(prompt.size()) ||
        end>int(l.pages.size())*page || (l.pending>=0 &&
            (l.boundary>end || l.boundary>=int(prompt.size()) || l.boundary<=l.consumed)))
        throw std::invalid_argument("invalid prefill commit");
    int next=-1;
    if (l.pending>=0) {
        auto& fresh=entries_[l.pending];
        Node* n=l.pin>=0 ? entries_[l.pin].node : &root_;
        const int start=l.pin>=0 ? l.consumed : 0;
        fresh.pages.reserve(l.boundary/page);
        try {
            for (int i=start;i<l.boundary;i+=page) n=walk(n,prompt,i,true);
        } catch (...) {
            prune(n);
            throw;
        }
        // Multiple sessions can finish the same prefix concurrently. Retain
        // the first completed node and its exact pages. Either state is valid.
        if (n->entry<0) {
            n->entry=l.pending;
            fresh.node=n;
            fresh.terminal=l.pending_terminal;
            for (int i=0;i<l.boundary/page;++i) {
                int p=l.pages[i];
                fresh.pages.push_back(p);
                ++refs_[p];
            }
            ++published_;
        } else if (l.pending_terminal) {
            entries_[n->entry].terminal=true;
        }
        entries_[n->entry].touched=++clock_;
        --fresh.pins;
        // A reused state must refer to our own pages. For duplicate insertions
        // at the cursor, pin the private state we just wrote until it is read.
        if (l.boundary==end) {
            next=l.pending;
            if (!fresh.node) {
                fresh.node=n;
                fresh.touched=++clock_;
                // This duplicate is kept as a transient reader, never indexed.
                ++n->readers;
            }
            ++fresh.pins;
        }
        l.pending=-1;
        l.boundary=0;
        l.pending_terminal=false;
    }
    if (l.pin>=0) {
        auto& old=entries_[l.pin];
        if (!--old.pins && old.node->entry!=l.pin) {
            --old.node->readers;
            prune(old.node);
            old.node=nullptr;
        }
    }
    l.pin=next;
    l.consumed=end;
}

void Radix::release(Lease& l) noexcept {
    if (l.pending>=0) --entries_[l.pending].pins;
    if (l.pin>=0) {
        auto& old=entries_[l.pin];
        if (!--old.pins && old.node->entry!=l.pin) {
            --old.node->readers;
            prune(old.node);
            old.node=nullptr;
        }
    }
    for (auto p:l.pages) unref(p);
    l.pages.clear();
    l.pin=l.pending=-1;
    l.boundary=l.consumed=l.split=0;
    l.pending_terminal=l.share=false;
}
} // namespace hbm5::native
