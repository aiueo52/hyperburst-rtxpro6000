#include "backend.hpp"
#include "p8.hpp"
#include "graph.hpp"
#include "prefill.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace hbm5::native {
namespace {
int bucket(int length) {
    if (length<1 || length>max_length) throw std::invalid_argument("context length");
    return std::max(page,int(std::bit_ceil(unsigned(length))));
}
int max_context(const Options& o) {
    return bucket(std::min(max_length,o.page_count*page));
}
int decode_step_tokens(const Options& o) {
    return o.rounds*std::max(verify,tree_extent(o));
}
void copy_in(void* dst,const void* src,size_t n,cudaStream_t s) {
    check(cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,s),"upload batch");
}
void copy_device(void* dst,const void* src,size_t n,cudaStream_t s) {
    check(cudaMemcpyAsync(dst,src,n,cudaMemcpyDeviceToDevice,s),"gather prefill result");
}
struct Session {
    Radix::Lease lease;
    Request request;
    int emitted=0;
    int resume=0;
    int mapped_pages=0;
    bool wide=false,thinking=false,finished=false;
    // Short admissions keep all H2D sources alive through the prefill fence.
    Sequence seed{};
    int thinking_flag{};
    std::vector<int> history_index;
    bool uploading=false;
};
struct HostOutput {
    int errors;
    VocabStats vocabulary;
    int slots[max_batch];
    Report reports[max_batch];
    int verification[max_rounds*switch_fields];
    uint8_t wide[max_batch];
};

class NativeBackend final : public Backend {
    Options options_;
    Hardware hw_; // GPU admission check precedes every CUDA object constructor
    Stream stream_;
    Radix radix_;
    Cache pool_;
    Network network_;
    Persist persist_;
    LoopStorage loop_;
    Graphs graphs_;
    std::array<Session,max_batch> jobs_;
    Pinned input_,out_;
    DeviceBuffer pre_,hidden_;
    PrefillMap host_,dev_;
    size_t resident_;
    uint64_t prefilled_=0, prefill_batches_=0, generated_=0, rounds_=0;
    uint64_t physical_=0, valid_=0, accepted_=0, recovered_=0;
    uint64_t tree_rounds_=0, ngram_hits_=0, ngram_proposals_=0;
    uint64_t tree16_rounds_=0,linear6_rounds_=0,draft_stops_=0;
    uint64_t think_tokens_=0,think_rounds_=0,answer_tokens_=0,answer_rounds_=0,span_crossings_=0;
    uint64_t think_matches_=0,think_grafts_=0,answer_matches_=0,answer_grafts_=0;
    uint64_t think_plans_=0,answer_plans_=0;
    uint64_t hybrid_matches_=0,hybrid_no_slots_=0;
    HistoryCounts history_{};
    VocabStats vocabulary_{};
    int peak_=0;
    size_t prefill_cursor_=0;
    uint64_t prefill_joined_turns_=0, prefill_joined_segments_=0;
    uint64_t prefill_calls_=0, grouped_turns_=0, planned_segments_=0, deferred_chunks_=0;
    HostOutput* result() {return out_.data<HostOutput>();}

    void wait(const char* stage) {
        check(cudaMemcpyAsync(&result()->errors,pool_.device.errors,sizeof(int),
                              cudaMemcpyDeviceToHost,stream_),"transfer device guard");
        stream_.wait();
        if (result()->errors)
            throw std::runtime_error(std::string(stage)+" device error bits "+
                                     std::to_string(result()->errors));
    }

    void prefill(std::span<const int> active) {
        PrefillPlan plan;
        // Rotate only prompt packing. Decode slot order is stable while
        // one long context and many short requests share the scheduler.
        const size_t first=prefill_cursor_%active.size();
        for (size_t i=0;i<active.size() && plan.rows<options_.prefill_chunk;++i) {
            size_t index=(first+i)%active.size();
            int slot=active[index];
            auto& job=jobs_[slot];
            if (plan.defer(int(job.request.prompt.size())-job.lease.consumed,
                           options_.prefill_chunk)) {
                prefill_cursor_=index;
                ++deferred_chunks_;
                break;
            }
            const int before=plan.rows;
            plan.append(host_,slot,radix_,job.lease,live_slot(options_,slot),
                        job.request,options_.prefill_chunk);
            if (plan.rows!=before) prefill_cursor_=(index+1)%active.size();
        }
        if (!plan.rows) return;
        auto c=loop_.view;
        size_t bytes=PrefillMap::metadata(options_.prefill_chunk,options_.capacity)
                    +size_t(plan.images)*width*sizeof(BF);
        copy_in(pre_.data(),input_.data(),bytes,stream_);
        auto* h=hidden_.data<BF>();
        planned_segments_+=plan.batch;
        grouped_turns_+=plan.batch>1;
        int calls=network_.prefill(plan,host_,dev_,h,stream_);
        if (c.g4.ring) {
            // Snapshot the same last 32 fused rows as the GDP checkpoint.
            // Absolute positions index the ring, so a restored prompt with
            // a one-token tail still sees its complete, unshifted history.
            constexpr size_t elements=32*1024;
            const int base=snapshot_base(options_);
            for (int j=0;j<plan.batch;++j) {
                const int end=host_.offset[j+1],slot=plan.sessions[j];
                const int first=std::max(host_.offset[j],end-32);
                const int read=host_.read[j],write=host_.write[end-1];
                BF* live=c.g4.ring+elements*slot;
                if (read>=base && end-first<32)
                    copy_device(live,c.g4.ring+elements*read,elements*sizeof(BF),stream_);
                Images image{};
                if (plan.images) image={dev_.image+first,dev_.features,plan.images};
                network_.remember(dev_.ids+first,h+first*width,dev_.seq+first,
                                  dev_.position+first,c.g4.ring,end-first,stream_,image);
                if (write>=base)
                    copy_device(c.g4.ring+elements*write,live,elements*sizeof(BF),stream_);
            }
        }
        prefill_calls_+=calls;
        if (calls==1 && plan.batch>1) {
            ++prefill_joined_turns_;
            prefill_joined_segments_+=plan.batch;
        }
        if (plan.ready) {
            for (int i=0;i<plan.ready;++i) {
                BF* last=h+plan.last[i]*width;
                copy_device(c.target.hidden+i*width,last,width*sizeof(BF),stream_);
            }
            Sampling first{dev_.finished,c.seq,c.errors,plan.ready,1};
            first.greedy_only=true;
            for (int i=0;i<plan.ready;++i)
                first.greedy_only&=jobs_[host_.finished[i]].request.temperature==0.f;
            network_.target_logits(c.target.hidden,plan.ready,c.p.scores,first,1,stream_);
            check(sample_distributions(first,c.p,c.work,Purpose::First,0,{},stream_),
                  "first-token distribution");
            check(seed_draft(c,dev_.finished,plan.ready,stream_,c.target.hidden),"pending first token");
            if (options_.span_hybrid && (first.greedy_only || c.g4.dp)) {
                for (int i=0;i<plan.ready;++i) {
                    Batch seed{1,1,plan.context,c.draft.seq+i,c.draft.position+i,
                               nullptr,nullptr,nullptr,nullptr,false};
                    network_.mtp(seed,c.draft.ids+i,c.target.hidden+i*width,c.draft.hidden+i*width,
                                 stream_,{},nullptr,nullptr,0,c.g4.use_think_step+i);
                }
            } else {
                Batch seed{plan.ready,plan.ready,plan.context,c.draft.seq,c.draft.position,
                           nullptr,nullptr,nullptr,nullptr,false};
                network_.mtp(seed,c.draft.ids,c.target.hidden,c.draft.hidden,stream_);
            }
            check(save_draft(c,dev_.finished,plan.ready,stream_),"seed depth-zero MTP");
            if (c.tree.policy==HistoryPolicy::Switch8)
                check(cudaMemcpyAsync(result()->wide,c.tree.suffix,plan.ready,
                                      cudaMemcpyDeviceToHost,stream_),"seed width flags");
        }
        // A single complete text request needs no host result before decode.
        // Without a pending snapshot there is no cache entry to publish. Upload
        // sources stay live through the decode error fence on the same stream.
        const bool chain=active.size()==1 && plan.ready==1 && plan.rows<=64 &&
            !plan.images && jobs_[active[0]].lease.pending<0 && jobs_[active[0]].uploading &&
            c.tree.policy!=HistoryPolicy::Switch8;
        if(!chain) {
            wait("prefill");
            for(int slot:active)jobs_[slot].uploading=false;
        }
        if (c.tree.policy==HistoryPolicy::Switch8)
            for (int i=0;i<plan.ready;++i)
                jobs_[host_.finished[i]].wide=bool(result()->wide[i]);
        for (int i=0;i<plan.batch;++i) {
            auto& job=jobs_[plan.sessions[i]];
            radix_.commit(job.lease,job.request.prompt,plan.ending[i]);
            if (plan.ending[i]==int(job.request.prompt.size())) {
                std::vector<BF>().swap(job.request.image_bf16);
                std::vector<int32_t>().swap(job.request.image_positions);
            }
        }
        prefilled_+=plan.rows;
        ++prefill_batches_;
    }

    void decode(std::span<const int> active,std::span<const int> mapping,
                std::vector<Delta>& deltas) {
        auto c=loop_.view;
        c.batch=int(mapping.size());
        const bool mixed=c.tree.policy==HistoryPolicy::Switch8;
        const int fields=mixed ? switch_fields:c.tree.policy!=HistoryPolicy::Off ? placement_fields:verify_fields;
        c.tree_active=mixed ? c.batch==1 && jobs_[active[mapping[0]]].wide :
                      options_.spec_mode!="linear3" && c.batch<=tree_clients;
        c.greedy_only=true;
        int upper=1;
        const auto& head=jobs_[active[mapping[0]]];
        const int turn=delivery_turn(c.batch,head.emitted,c.rounds,head.resume);
        for (int i=0;i<c.batch;++i) {
            int slot=active[mapping[i]];
            result()->slots[i]=slot;
            const auto& job=jobs_[slot];
            c.greedy_only&=job.request.temperature==0.f;
            // For the second part of a split turn, keep the identical
            // attention context bucket used at the original group start.
            const int start=turn>0 ? 0:job.emitted;
            int final=std::min(job.request.max_new_tokens,start+c.nodes()*c.rounds);
            upper=std::max(upper,int(job.request.prompt.size())+final);
        }
        if (c.batch==1) result()->slots[1]=turn;
        copy_in(c.slots,result()->slots,std::max(2,c.batch)*sizeof(int),stream_);
        check(cudaMemsetAsync(c.reports,0,c.batch*sizeof(Report),stream_),"reset turn reports");
        if (c.verification)
            check(cudaMemsetAsync(c.verification,0,c.rounds*fields*sizeof(int),stream_),
                  "reset verification records");
        graphs_.run(network_,c,bucket(upper),persist_,stream_);
        check(cudaMemcpyAsync(result()->reports,c.reports,c.batch*sizeof(Report),
                              cudaMemcpyDeviceToHost,stream_),"download turn results");
        if (c.verification)
            check(cudaMemcpyAsync(result()->verification,c.verification,
                                  c.rounds*fields*sizeof(int),cudaMemcpyDeviceToHost,stream_),
                  "download diagnostic verification records");
        check(cudaMemcpyAsync(&result()->vocabulary,network_.vocab_counts(),sizeof(VocabStats),
                              cudaMemcpyDeviceToHost,stream_),"download target rescore counters");
        if (mixed)
            check(cudaMemcpyAsync(result()->wide,c.tree.suffix,c.batch,
                                  cudaMemcpyDeviceToHost,stream_),"next width flags");
        wait("decode");
        vocabulary_=result()->vocabulary;
        peak_=std::max(peak_,c.batch);
        int iterations=0;
        for (int i=0;i<c.batch;++i) {
            const auto& r=result()->reports[i];
            if (r.count<1 || r.count>turns_capacity || r.rounds<1 || r.rounds>options_.rounds ||
                r.accepted<0 || r.tree_hits<0 || r.valid_proposals>r.proposed ||
                r.proposed!=options_.tree_width*(c.nodes()-1)*r.rounds ||
                r.tree8_rounds!=(c.tree_active && options_.spec_mode=="tree8"?r.rounds:0) ||
                r.tree16_rounds!=(c.tree_active && options_.spec_mode=="tree16"?r.rounds:0) ||
                r.linear6_rounds!=(c.tree_active && options_.spec_mode=="linear6"?r.rounds:0) ||
                r.draft_stops<0 || r.draft_stops>r.rounds ||
                r.ngram_hits<0 || r.ngram_hits>r.ngram_proposals || r.ngram_hits>r.tree_hits ||
                r.ngram_proposals>r.valid_proposals ||
                r.accepted+r.tree_hits!=r.count-r.rounds ||
                r.accepted+r.tree_hits>r.valid_proposals)
                throw std::runtime_error("invalid MTP cycle accounting");
            if (options_.history_policy!=HistoryPolicy::Off && (r.source_rounds>r.rounds ||
                r.ngram_proposals>(c.nodes()-1)*r.source_rounds || r.ngram_proposals<r.source_rounds ||
                r.source_displaced>r.ngram_proposals || r.source_votes>r.ngram_proposals ||
                r.source_checked>r.ngram_proposals || r.source_offmap>r.source_displaced+4*r.tree8_rounds ||
                r.source_accepted+r.source_deferred+r.ngram_hits>r.source_checked ||
                r.source_accepted>r.accepted || r.source_deferred>r.source_rounds ||
                r.ngram_hits!=r.tree_hits || r.source_offmap_hits>r.ngram_hits ||
                r.ngram_hits+r.source_deferred>r.source_displaced+4*r.tree8_rounds))
                throw std::runtime_error("invalid source accounting");
            auto& d=deltas[mapping[i]];
            d.tokens.assign(r.tokens,r.tokens+r.count);
            d.finished=r.finished;
            d.rounds=r.rounds;
            d.proposed=r.proposed;
            d.accepted=r.accepted;
            d.tree_hits=r.tree_hits;
            d.ngram_hits=r.ngram_hits;
            d.ngram_proposals=r.ngram_proposals;
            d.tree8_rounds=r.tree8_rounds;
            d.tree16_rounds=r.tree16_rounds;
            d.linear6_rounds=r.linear6_rounds;
            d.draft_stops=r.draft_stops;
            if (c.verification)
                d.verification.assign(result()->verification,result()->verification+r.rounds*fields);
            auto& job=jobs_[result()->slots[i]];
            job.resume=delivery_remainder(turn,c.rounds,r);
            if (mixed) {
                if (result()->wide[i]>1) throw std::runtime_error("invalid continuation flag");
                job.wide=bool(result()->wide[i]);
                if (job.wide!=c.tree_active) job.resume=0;
            }
            if (options_.drafter_overlay==3) {
                // IDs 34 and 35 delimit the inclusive Tekken reasoning span.
                // Each span touched gets one round, including mixed rounds.
                int pos=0;
                for (int j=0;j<r.rounds;++j) {
                    const int n=r.round_sizes[j]&31;
                    if (n<1 || n>c.nodes() || pos+n>r.count)
                        throw std::runtime_error("invalid D8 round boundary");
                    if (options_.span_hybrid && c.tree_active && (c.greedy_only || c.g4.dp)) {
                        const bool expected=job.thinking || r.tokens[pos]==34;
                        if (expected!=bool((r.think_plan>>j)&1))
                            throw std::runtime_error("D8 span topology disagrees with committed IDs");
                        const bool match=r.round_sizes[j]&32, graft=r.round_sizes[j]&64;
                        if (graft && !match) throw std::runtime_error("unmatched span graft");
                        if (expected) {
                            ++think_plans_;
                            think_matches_+=match;
                            think_grafts_+=graft;
                        } else {
                            ++answer_plans_;
                            answer_matches_+=match;
                            answer_grafts_+=graft;
                        }
                    }
                    int reasoning=0;
                    for (int k=0;k<n;++k) {
                        const int id=r.tokens[pos++];
                        if (id==34) job.thinking=true;
                        reasoning+=job.thinking;
                        if (id==35) job.thinking=false;
                    }
                    think_tokens_+=reasoning;
                    answer_tokens_+=n-reasoning;
                    think_rounds_+=reasoning!=0;
                    answer_rounds_+=reasoning!=n;
                    span_crossings_+=reasoning!=0 && reasoning!=n;
                }
                if (pos!=r.count || r.hybrid_matches>r.rounds || r.hybrid_no_slots>r.hybrid_matches)
                    throw std::runtime_error("invalid D8 span accounting");
                hybrid_matches_+=r.hybrid_matches;
                hybrid_no_slots_+=r.hybrid_no_slots;
            }
            job.emitted+=r.count;
            job.finished=d.finished;
            generated_+=r.count;
            rounds_+=r.rounds;
            iterations=std::max(iterations,r.rounds);
            accepted_+=r.accepted;
            physical_+=r.proposed;
            valid_+=r.valid_proposals;
            recovered_+=r.tree_hits;
            tree_rounds_+=r.tree8_rounds;
            tree16_rounds_+=r.tree16_rounds;
            linear6_rounds_+=r.linear6_rounds;
            draft_stops_+=r.draft_stops;
            ngram_hits_+=r.ngram_hits;
            if (options_.history_policy!=HistoryPolicy::Off) {
                d.history_policy=options_.history_policy;
                d.history={uint64_t(r.valid_proposals),r.source_rounds,r.source_displaced,r.source_votes,
                           r.source_accepted,r.source_deferred,r.source_checked,r.source_offmap,
                           r.source_offmap_hits};
                history_+=d.history;
            }
            ngram_proposals_+=r.ngram_proposals;
        }
        // All live slots enter together. An EOS slot can only leave,
        // so the maximum completed round count equals WHILE iterations.
        network_.completed_gdp_graph(graphs_.last_split_nodes,c.nodes()*c.rows(),iterations);
    }
public:
    explicit NativeBackend(const Options& o):options_(o),hw_(),stream_(),
        radix_(o.page_count,o.prefix_snapshots,snapshot_base(o)),
        pool_(o.capacity,physical_pages(o),snapshot_base(o)+o.prefix_snapshots,stream_),
        network_(std::max(o.prefill_chunk,max_target_rows(o)),max_context(o),pool_.device,
                 o.precision!="normal",o.draft_shortlist=="model",o.drafter_overlay,o.drafter_path,cuda_decode_kernels(),o.draft_fp4,o),
        persist_(hw_,network_.weights().storage,network_.weights().hot_bytes,stream_,
                 network_.weights().overlay_offset,network_.weights().overlay.bytes,
                 network_.weights().overlay.mode==1 || network_.weights().overlay.mode==3,
                 o.precision=="hyper"?o.hyper_l2_mib:128),
        loop_(o,pool_.device,network_.weights().vocabulary_head.ids),
        input_(PrefillMap::bytes(o.prefill_chunk,o.capacity)),out_(sizeof(HostOutput)),
        pre_(input_.size()),hidden_(size_t(o.prefill_chunk)*width*sizeof(BF)),
        host_(PrefillMap::bind(input_.data(),o.prefill_chunk,o.capacity)),
        dev_(PrefillMap::bind(pre_.data(),o.prefill_chunk,o.capacity)) {
        stream_.wait();
        loop_.view.q.inverse=network_.weights().vocabulary_head.inverse;
        resident_=hw_.consumed();
        if (network_.weights().weight_bytes<48*GiB || resident_<48*GiB)
            throw std::runtime_error("insufficient native weight residency");
    }
    ~NativeBackend() override {cudaStreamSynchronize(stream_);}
    void admit(int slot,const Request& request) override {
        if (slot<0 || slot>=options_.capacity) throw std::out_of_range("invalid slot");
        auto& job=jobs_.at(slot);
        if (!job.lease.pages.empty()) throw std::logic_error("slot already admitted");
        const int horizon=std::min(max_length,options_.page_count*page);
        if (request.prompt.empty() || int(request.prompt.size())>=horizon || request.max_new_tokens<1)
            throw std::invalid_argument("request exceeds configured page budget");
        if (!std::isfinite(request.temperature) || request.temperature<0.f ||
            !std::isfinite(request.top_p) || request.top_p<=0.f || request.top_p>1.f ||
            !std::isfinite(request.min_p) || request.min_p<0.f || request.min_p>1.f ||
            request.top_k<0 || request.top_k>vocabulary)
            throw std::invalid_argument("invalid temperature, top_p, min_p or top_k");
        bool share=request.image_positions.empty();
        job.request=request;
        job.request.max_new_tokens=std::min(request.max_new_tokens,horizon-int(request.prompt.size()));
        const int initial_extra=std::min(job.request.max_new_tokens,decode_step_tokens(options_));
        radix_.open(job.lease,job.request.prompt,initial_extra,share);
        struct LeaseGuard {
            Radix& radix;
            Session& job;
            bool committed=false;
            ~LeaseGuard() {
                if (!committed) {
                    radix.release(job.lease);
                    job.request=Request{};
                    job.emitted=0;
                    job.resume=0;
                    job.wide=false;
                    job.thinking=false;
                    job.finished=false;
                    job.uploading=false;
                }
            }
        } lease_guard{radix_,job};
        job.emitted=0;
        job.resume=0;
        job.wide=false;
        job.thinking=false;
        job.finished=false;
        auto& pages=job.lease.pages;
        auto& v=pool_.device;
        auto& s=job.seed;
        s=Sequence{int(job.request.prompt.size()),job.request.max_new_tokens,job.request.eos_token,0,
                   live_slot(options_,slot),job.request.temperature,job.request.top_p,job.request.min_p,job.request.seed,
                   job.request.top_k,options_.draft_gamma};
        DrainOnError pending(stream_);
        int& thinking=job.thinking_flag;
        thinking=0;
        if (options_.span_hybrid) {
            for (int id:job.request.prompt)
                if (id==34 || id==35) thinking=id==34;
            job.thinking=thinking;
            copy_in(loop_.view.g4.thinking+slot,&thinking,sizeof(thinking),stream_);
        }
        auto& tree=loop_.view.tree;
        auto& ngrams=job.history_index;
        if (tree.history) {
            if (job.request.prompt.size()+job.request.max_new_tokens>size_t(tree.horizon))
                throw std::invalid_argument("tree history exceeds page budget");
            const int entries=tree.policy!=HistoryPolicy::Off ? placement::entries:ngram_entries;
            ngrams.assign(entries,0);
            if (tree.policy!=HistoryPolicy::Off) {
                for (int i=4;i<s.length;++i)
                    placement::append(job.request.prompt.data(),ngrams.data(),i);
            } else {
                for (int i=2;i<s.length;++i) index_token(job.request.prompt.data(),ngrams.data(),i);
            }
            copy_in(tree.history+slot*tree.horizon,job.request.prompt.data(),s.length*sizeof(int),stream_);
            copy_in(tree.index+slot*entries,ngrams.data(),ngrams.size()*sizeof(int),stream_);
        }
        copy_in(v.table+slot*page_columns,pages.data(),pages.size()*sizeof(int32_t),stream_);
        if (job.mapped_pages>int(pages.size()))
            check(cudaMemsetAsync(v.table+slot*page_columns+pages.size(),0xff,
                                  (job.mapped_pages-int(pages.size()))*sizeof(int32_t),stream_),
                  "clear stale page mappings");
        job.mapped_pages=int(pages.size());
        copy_in(loop_.view.seq+slot,&s,sizeof(s),stream_);
        job.uploading=options_.precision=="hyper" && s.length<=64 && share;
        if(!job.uploading)stream_.wait();
        lease_guard.committed=true;
    }
    std::vector<Delta> advance(std::span<const int> slots) override {
        if (slots.empty() || slots.size()>size_t(options_.capacity))
            throw std::logic_error("invalid active set");
        uint64_t seen=0;
        for (int slot:slots) {
            if (slot<0 || slot>=options_.capacity) throw std::out_of_range("invalid slot");
            const uint64_t bit=uint64_t{1}<<slot;
            if (seen&bit) throw std::invalid_argument("duplicate slot");
            seen|=bit;
            const auto& job=jobs_[slot];
            if (job.lease.pages.empty()) throw std::logic_error("slot is not active");
            if (job.finished || job.emitted>=job.request.max_new_tokens)
                throw std::logic_error("slot already finished");
        }
        DrainOnError pending(stream_);
        const uint64_t before_prefill=prefilled_;
        prefill(slots);
        const bool prefill_progressed=(prefilled_!=before_prefill);
        const int step_tokens=decode_step_tokens(options_);
        std::array<int,max_batch> ready{},blocked{};
        int n=0,n_blocked=0;
        for (size_t i=0;i<slots.size();++i) {
            const int slot=slots[i];
            auto& job=jobs_[slot];
            if (job.lease.consumed!=int(job.request.prompt.size())) continue;
            const int current_len=int(job.request.prompt.size())+job.emitted;
            const int target_len=std::min(int(job.request.prompt.size())+job.request.max_new_tokens,
                                          current_len+step_tokens);
            const int need_pages=(target_len+page-1)/page;
            const size_t old_pages=job.lease.pages.size();
            if (int(old_pages)<need_pages) {
                if (!radix_.extend(job.lease,need_pages)) {
                    blocked[n_blocked++]=int(i);
                    continue;
                }
                copy_in(pool_.device.table+slot*page_columns+old_pages,
                        job.lease.pages.data()+old_pages,
                        (job.lease.pages.size()-old_pages)*sizeof(int32_t),stream_);
                job.mapped_pages=std::max(job.mapped_pages,int(job.lease.pages.size()));
            }
            ready[n++]=int(i);
        }
        std::vector<Delta> out(slots.size());
        if (n_blocked && !n && !prefill_progressed)
            out[blocked[n_blocked-1]].out_of_pages=true;
        int limit=max_decoders(options_);
        for (int start=0;start<n;start+=limit)
            decode(slots,{ready.data()+start,size_t(std::min(n-start,limit))},out);
        for(int i=0;i<n;++i)jobs_[slots[ready[i]]].uploading=false;
        return out;
    }
    void release(int slot) noexcept override {
        if (slot<0 || slot>=options_.capacity) return;
        auto& job=jobs_[slot];
        if(job.uploading) {
            (void)cudaStreamSynchronize(stream_);
            job.uploading=false;
        }
        radix_.release(job.lease);
        job.request=Request{};
        job.emitted=0;
        job.resume=0;
        job.wide=false;
        job.thinking=false;
        job.finished=false;
    }
    int leased_pages(int slot) const noexcept override {
        if (slot<0 || slot>=options_.capacity) return -1;
        return int(jobs_[slot].lease.pages.size());
    }
    Stats stats() const override {
        const auto& w=network_.weights();
        unsigned planes=0,outputs=0,packets=0,guarded=0;
        for (const auto& b:w.blocks) {
            if (b.layer.mixer=='M') {
                planes+=unsigned(bool(b.gdp.qkv_fp8.data));
                outputs+=unsigned(bool(b.gdp.wo_fp8.data));
                packets+=unsigned(bool(b.gdp.packet));
            }
            if (b.layer.ffn=='E') guarded+=unsigned(bool(b.moe.packed_gate));
        }
        Stats result{{"fp8_gdp_matrices",double(planes+outputs)},{"bf16_gdp_packets",double(packets)},
                {"guarded_experts",double(guarded+unsigned(bool(w.draft.moe.packed_gate)))},
                {"direct_fp8_head",!w.vocabulary_head.norm},{"fast_dense",w.fast_dense},
                {"fast_dsa",w.fast_dsa},{"fast_moe",w.fast_moe},
                {"device_index",hw_.index},{"device_sms",hw_.gpu.multiProcessorCount},
                {"compute_capability",10*hw_.gpu.major+hw_.gpu.minor},
                {"vram_gib",double(resident_)/GiB},{"device_gib",double(hw_.total)/GiB},
                {"loop_weight_bytes",w.loop_storage.size()},{"weight_bytes",w.weight_bytes},{"load_s",w.load_s},{"hot_bytes",w.hot_bytes},
                {"l2_cache_bytes",hw_.gpu.l2CacheSize},{"l2_reserved_bytes",persist_.reserved()},
                {"l2_window_bytes",persist_.window.num_bytes},{"l2_hit_ratio",persist_.window.hitRatio},
                {"l2_window_offset",persist_.window_offset},{"l2_overlay_offset",w.overlay_offset},
                {"l2_overlay_covered",persist_.overlay_covered},
                {"l2_d8_hint_bytes",graphs_.draft_hint_bytes},{"l2_d8_hint_nodes",graphs_.draft_hint_nodes},
                {"l2_d8_non_head_ratio",graphs_.non_head_ratio},
                {"workspace_bytes",network_.workspace_bytes()+loop_.size()+pre_.size()+hidden_.size()},
                {"prefill_joined_turns",prefill_joined_turns_},{"prefill_joined_segments",prefill_joined_segments_},
                {"prefill_model_calls",prefill_calls_},{"prefill_multi_turns",grouped_turns_},
                {"prefill_planned_segments",planned_segments_},{"prefill_deferred_chunks",deferred_chunks_},
                {"tokens_prefilled",prefilled_},{"prefill_batches",prefill_batches_},
                {"kv_bytes_per_token",kv_bytes},{"snapshot_bytes",snapshot_bytes},
                {"cache_bytes",pool_.size()},{"free_pages",radix_.available()},
                {"prefix_nodes",radix_.nodes()},{"prefix_hits",radix_.hits()},
                {"prefix_restored_tokens",radix_.reused_tokens()},
                {"snapshots_evicted",radix_.evictions()},{"snapshots_published",radix_.published()},
                {"tree_width",options_.tree_width},{"generated_tokens",generated_},
                {"precision_turbo",options_.precision=="turbo"},{"precision_hyper",options_.precision=="hyper"},
                {"submoe_beta",options_.submoe_beta},{"submoe_early_layers",w.early_layers},
                {"submoe_early_root",10},{"submoe_early_spec",w.early_spec},{"draft_min_depth",options_.draft_min_depth},
                {"submoe_k_root",options_.submoe_k_root},{"submoe_k_spec",options_.submoe_k_spec},
                {"submoe_mass",options_.submoe_mass},{"submoe_tau_cold",options_.submoe_tau_cold},
                {"loop_steps",options_.loop_steps},{"loop_tail",options_.loop_tail},{"loop_active_rank",w.loop.rank},
                {"loop_gdp",w.repeat_gdp},{"loop_moe",w.tail_moe.size()},{"loop_l2_hint_bytes",graphs_.loop_hint_bytes},
                {"spec_tree8",options_.spec_mode=="tree8"},
                {"draft_model",bool(w.vocabulary_head.inverse)},
                {"drafter_overlay",w.overlay.mode},{"drafter_dp",options_.drafter_dp},
                {"overlay_bytes",double(w.overlay.bytes)},
                {"draft_vocab",w.vocabulary_head.columns},{"target_vocab",vocabulary},
                {"packed_weight_bytes",w.packed.size()},{"tree8_rounds",tree_rounds_},
                {"spec_tree16",options_.spec_mode=="tree16"},{"tree16_rounds",tree16_rounds_},
                {"linear6_rounds",linear6_rounds_},{"draft_stops",draft_stops_},
                {"draft_fp4",w.vocabulary_head.packed4},{"draft_gamma",options_.draft_gamma},{"draft_min_gap",options_.draft_min_gap},{"drafter_base_refined",w.overlay.refined},
                {"drafter_v2",w.overlay.v2},{"drafter_hybrid",options_.drafter_hybrid},
                {"think_tokens",think_tokens_},{"answer_tokens",answer_tokens_},
                {"think_rounds",think_rounds_},{"answer_rounds",answer_rounds_},
                {"think_matches",think_matches_},{"think_grafts",think_grafts_},
                {"answer_matches",answer_matches_},{"answer_grafts",answer_grafts_},
                {"dual_span",w.overlay.dual},{"think_sibling_gap",options_.span_hybrid && options_.spec_mode=="tree8" &&
                    options_.draft_min_depth!=4 && options_.draft_min_gap>0 ? options_.draft_think_gap:0.f},
                {"span_hybrid",options_.span_hybrid},{"think_plans",think_plans_},{"answer_plans",answer_plans_},
                {"span_crossings",span_crossings_},{"hybrid_matches",hybrid_matches_},
                {"hybrid_no_slots",hybrid_no_slots_},
                {"ngram_hits",ngram_hits_},{"ngram_proposals",ngram_proposals_},
                {"normal_target_rows",vocabulary_.rows},{"rescore_expanded_rows",vocabulary_.extra_rows},
                {"rescore_extra_tokens",vocabulary_.extra_tokens},{"rescore_full_rows",vocabulary_.full_rows},
                {"rounds",rounds_},{"accepted",accepted_},{"physical_proposals",physical_},
                {"valid_proposals",valid_},{"tree_recoveries",recovered_},{"peak_decode_batch",peak_},
                {"graph_launches",graphs_.launches},{"graph_captures",graphs_.captures},
                {"captured_nodes",graphs_.nodes},{"pdl_edges",graphs_.pdl_edges},
                {"l2_kernel_nodes",graphs_.window_nodes}};
        if (options_.history_policy!=HistoryPolicy::Off) {
            result.emplace("history_vote4",options_.history_policy==HistoryPolicy::Vote4);
            result.emplace("history_switch8",options_.history_policy==HistoryPolicy::Switch8);
            for (const auto& [name,value]:history_.values())
                result.emplace(name,value);
        }
        if (outputs!=(w.decode_planes>1 ? planes:0) || planes!=unsigned(w.decode_planes) || planes+packets!=gdp_layers ||
            graphs_.split_nodes!=(planes+std::min(w.decode_planes,w.repeat_gdp))*graphs_.captures)
            throw std::logic_error("inconsistent GDP storage or captured paths");
        network_.gdp_counts().report(w.turbo,graphs_.split_nodes,
            [&](const char* name,uint64_t value){result.emplace(name,double(value));});
        return result;
    }
};
} // namespace

std::unique_ptr<Backend> make_backend(const Options& o) {
    if (o.capacity<1 || o.capacity>max_batch || o.page_count<1 ||
        o.page_count>page_columns*max_batch-2*max_batch ||
        o.prefix_snapshots<0 || o.prefix_snapshots>8192 || o.prefill_chunk<page ||
        o.prefill_chunk>4096 || o.prefill_chunk%page ||
        !o.valid_execution() ||
        (o.draft_shortlist!="rank" && o.draft_shortlist!="model") ||
        !o.valid_drafter() ||
        !o.valid_verifier() ||
        !o.valid_history_policy() ||
        o.rounds<1 || o.rounds>max_rounds ||
        (o.tree_width!=1 && (o.tree_width<4 || o.tree_width>branch_limit)))
        throw std::invalid_argument("invalid SM120a runtime configuration");
    return std::make_unique<NativeBackend>(o);
}
} // namespace hbm5::native
