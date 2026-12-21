#include "radix.hpp"
#include <stdexcept>

namespace hbm5::native {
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
    while (n!=&root_ && !n->children && n->entry<0) {
        Node* parent=n->edge->parent;
        --parent->children;
        auto it=edges_.find(*n->edge);
        edges_.erase(it);
        n=parent;
    }
}

int Radix::victim(bool include_empty) const {
    int best=-1;
    for (int i=0;i<int(entries_.size());++i) {
        const auto& entry=entries_[i];
        if (entry.pins) continue;
        if (!entry.node) {
            if (include_empty) return i;
            continue;
        }
        if (best<0 || entry.touched<entries_[best].touched) best=i;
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
    ++evicted_;
}

int Radix::lookup(std::span<const int32_t> prompt) {
    Node* n=&root_;
    int best=-1;
    for (int i=0;i+page<int(prompt.size());i+=page) {
        n=walk(n,prompt,i,false);
        if (!n) break;
        if (n->entry>=0) best=n->entry;
    }
    return best;
}

void Radix::open(Lease& l,std::span<const int32_t> prompt,int generated,bool share) {
    if (!l.pages.empty() || prompt.empty() || prompt.size()>=max_length ||
        generated<=0 || generated>max_length-int(prompt.size()))
        throw std::invalid_argument("invalid cache admission");
    int need=(int(prompt.size())+generated+page-1)/page;
    if (need>int(refs_.size())) throw std::length_error("request exceeds physical page count");
    l.share=share && !entries_.empty();
    l.pages.reserve(need);
    l.pin=l.share ? lookup(prompt) : -1;
    if (l.pin>=0) {
        auto& e=entries_[l.pin];
        ++e.pins;
        e.touched=++clock_;
        for (auto id:e.pages) {
            ++refs_[id];
            l.pages.push_back(id);
        }
        l.consumed=int(e.pages.size())*page;
    }
    while (int(l.pages.size())<need) {
        if (free_.empty()) {
            int id=victim(false);
            if (id<0) {
                release(l);
                throw std::length_error("all KV pages are leased");
            }
            drop(id);
            continue;
        }
        int p=free_.back();
        free_.pop_back();
        l.pages.push_back(p);
        ++refs_[p];
    }
    if (l.pin>=0) {
        ++hits_;
        reused_+=l.consumed;
    }
}

int Radix::prepare(Lease& l,int end,int length) {
    if (l.pages.empty() || end<=l.consumed || end>length || length>int(l.pages.size())*page ||
        l.pending>=0) throw std::invalid_argument("invalid prefill plan");
    int upto=std::min(end,length-1)/page*page;
    if (!l.share || upto<=l.consumed) return -1;
    int slot=victim(true);
    if (slot<0) return -1; // all snapshots are being read
    drop(slot);
    l.boundary=upto;
    l.pending=slot;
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
            for (int i=0;i<l.boundary/page;++i) {
                int p=l.pages[i];
                fresh.pages.push_back(p);
                ++refs_[p];
            }
            ++published_;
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
                ++n->children;
            }
            ++fresh.pins;
        }
        l.pending=-1;
        l.boundary=0;
    }
    if (l.pin>=0) {
        auto& old=entries_[l.pin];
        if (!--old.pins && old.node->entry!=l.pin) {
            --old.node->children;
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
            --old.node->children;
            prune(old.node);
            old.node=nullptr;
        }
    }
    for (auto p:l.pages) unref(p);
    l.pages.clear();
    l.pin=l.pending=-1;
    l.boundary=l.consumed=0;
    l.share=false;
}
} // namespace hbm5::native
