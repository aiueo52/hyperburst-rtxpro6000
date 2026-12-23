// Deterministic CPU radix-cache, prefill-plan, and lazy page-table harness.
// Compiles against production radix.cpp, prefill.cpp, scheduler.cpp, and bindings.cpp.
#ifndef HBM5_RADIX_CPU_TESTS
#error "Radix CPU harness is test-only"
#endif

#include "../csrc/runtime/core/backend.hpp"
#include "../csrc/runtime/core/prefill.hpp"
#include "../csrc/runtime/core/radix.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace hbm5::native {
namespace {

constexpr int table_columns = max_length / page;

uint64_t step_gdp_hash(uint64_t state, int32_t token, int pos) noexcept {
    uint64_t x = state ^ (uint64_t(uint32_t(token)) * 0x9e3779b97f4a7c15ull) ^
                 (uint64_t(uint32_t(pos + 1)) * 0xbf58476d1ce4e5b9ull);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct KvRow {
    int32_t token = -1;
    int32_t shift = -1;
    int32_t pos = -1;
};

struct CpuSession {
    Radix::Lease lease;
    Request request;
    std::vector<int32_t> sequence_ids;
    int emitted = 0;
    int mapped_pages = 0;
};

class RadixCpuBackend final : public Backend {
    Options options_;
    int base_;
    Radix radix_;
    std::vector<uint8_t> map_storage_;
    PrefillMap host_map_;
    std::vector<std::array<KvRow, page>> kv_pool_;
    std::vector<int32_t> device_table_;
    std::vector<uint64_t> gdp_slots_;
    std::vector<CpuSession> jobs_;
    size_t prefill_cursor_ = 0;
    uint64_t prefilled_ = 0, prefill_batches_ = 0, generated_ = 0;
    size_t peak_leased_pages_ = 0;
    int last_initial_pages_ = 0, last_terminal_width_ = 0;

    int decode_step_tokens() const noexcept {
        const int extent = options_.spec_mode == "tree16" ? 16 :
                           (options_.spec_mode == "linear3" ? 4 : 8);
        return options_.rounds * extent;
    }

    size_t leased_pages() const noexcept {
        return size_t(options_.page_count) - radix_.available();
    }

    void record_peak() noexcept {
        peak_leased_pages_ = std::max(peak_leased_pages_, leased_pages());
    }

    int32_t lookup_page(int slot, int pos) const {
        if (slot < 0 || slot >= options_.capacity || pos < 0 || pos >= max_length)
            throw std::runtime_error("invalid page-table lookup coordinates");
        int32_t phys = device_table_[size_t(slot) * table_columns + size_t(pos / page)];
        if (phys < 0 || phys >= options_.page_count)
            throw std::runtime_error("unmapped physical page in device page table");
        return phys;
    }

    void verify_complete_prefix(int slot, const CpuSession& job) const {
        const int len = int(job.request.prompt.size());
        uint64_t expected = 0;
        for (int pos = 0; pos < len; ++pos) {
            expected = step_gdp_hash(expected, job.request.prompt[pos], pos);
            int32_t phys = lookup_page(slot, pos);
            const auto& cell = kv_pool_[size_t(phys)][size_t(pos % page)];
            const int32_t expected_shift = (pos + 1 < len) ? job.request.prompt[pos + 1] : 0;
            if (cell.token != job.request.prompt[pos] || cell.pos != pos)
                throw std::runtime_error("corrupted target KV row after prefill/restore");
            // Cached prefix pages hold the successor token from their original commit,
            // which matches prompt[pos + 1] across every full cached 64-token edge.
            if (pos + 1 < len && cell.shift != expected_shift)
                throw std::runtime_error("corrupted shifted MTP lookahead row in KV page");
        }
        if (gdp_slots_.at(size_t(slot)) != expected)
            throw std::runtime_error("restored GDP recurrent state differs from cold prefix");
    }

    void prefill(std::span<const int> active) {
        PrefillPlan plan;
        const size_t first = prefill_cursor_ % active.size();
        for (size_t i = 0; i < active.size() && plan.rows < options_.prefill_chunk; ++i) {
            size_t index = (first + i) % active.size();
            int slot = active[index];
            auto& job = jobs_[size_t(slot)];
            if (plan.defer(int(job.request.prompt.size()) - job.lease.consumed,
                           options_.prefill_chunk)) {
                prefill_cursor_ = index;
                break;
            }
            const int before = plan.rows;
            plan.append(host_map_, slot, radix_, job.lease, slot,
                        job.request, options_.prefill_chunk);
            if (plan.rows != before) prefill_cursor_ = (index + 1) % active.size();
        }
        if (!plan.rows) return;

        for (int b = 0; b < plan.batch; ++b) {
            const auto span = plan.span(host_map_, b);
            const int slot = plan.sessions[b];
            const int read = host_map_.read[b];
            uint64_t state = 0;
            if (read >= 0) {
                if (read >= int(gdp_slots_.size()))
                    throw std::runtime_error("invalid GDP read slot");
                state = gdp_slots_[size_t(read)];
            }
            for (int r = span.first; r < span.first + span.rows; ++r) {
                if (host_map_.seq[r] != slot)
                    throw std::runtime_error("mismatched prefill row slot");
                const int pos = host_map_.position[r];
                const int32_t tok = host_map_.ids[r];
                const int32_t shift = host_map_.shift[r];
                const int32_t phys = lookup_page(slot, pos);
                kv_pool_[size_t(phys)][size_t(pos % page)] = KvRow{tok, shift, pos};
                state = step_gdp_hash(state, tok, pos);
                const int write = host_map_.write[r];
                if (write >= 0) {
                    if (write >= int(gdp_slots_.size()))
                        throw std::runtime_error("invalid GDP write slot");
                    gdp_slots_[size_t(write)] = state;
                }
            }
            // When the final row wrote directly to a persistent snapshot slot,
            // commit() keeps it pinned for the next chunk; when end == prompt.size(),
            // destination is -1 so live slot `slot` holds the complete prompt state.
            auto& job = jobs_[size_t(slot)];
            radix_.commit(job.lease, job.request.prompt, plan.ending[b]);
            if (plan.ending[b] == int(job.request.prompt.size())) {
                last_terminal_width_ = span.rows;
                verify_complete_prefix(slot, job);
            }
        }
        prefilled_ += uint64_t(plan.rows);
        ++prefill_batches_;
        record_peak();
    }

public:
    explicit RadixCpuBackend(const Options& o)
        : options_(o),
          base_(o.capacity),
          radix_(o.page_count, o.prefix_snapshots, base_),
          map_storage_(PrefillMap::bytes(o.prefill_chunk, o.capacity)),
          host_map_(PrefillMap::bind(map_storage_.data(), o.prefill_chunk, o.capacity)),
          kv_pool_(size_t(o.page_count)),
          device_table_(size_t(o.capacity) * table_columns, -1),
          gdp_slots_(size_t(base_ + o.prefix_snapshots), 0),
          jobs_(size_t(o.capacity)) {}

    void admit(int slot, const Request& request) override {
        auto& job = jobs_.at(size_t(slot));
        if (!job.lease.pages.empty()) throw std::logic_error("slot already admitted");
        const int horizon = int(std::min<int64_t>(max_length, int64_t(options_.page_count) * page));
        if (request.prompt.empty() || int(request.prompt.size()) >= horizon || request.max_new_tokens < 1)
            throw std::invalid_argument("request exceeds configured page budget");
        const bool share = request.image_positions.empty();
        job.request = request;
        job.request.max_new_tokens = std::min(request.max_new_tokens, horizon - int(request.prompt.size()));
        const int initial_extra = std::min(job.request.max_new_tokens, decode_step_tokens());
        radix_.open(job.lease, job.request.prompt, initial_extra, share);
        job.sequence_ids = job.request.prompt;
        job.emitted = 0;

        const auto& pages = job.lease.pages;
        for (size_t i = 0; i < pages.size(); ++i)
            device_table_[size_t(slot) * table_columns + i] = pages[i];
        for (int i = int(pages.size()); i < job.mapped_pages; ++i)
            device_table_[size_t(slot) * table_columns + size_t(i)] = -1;
        job.mapped_pages = int(pages.size());
        last_initial_pages_ = int(pages.size());
        record_peak();
    }

    std::vector<Delta> advance(std::span<const int> slots) override {
        if (slots.empty() || slots.size() > size_t(options_.capacity))
            throw std::logic_error("invalid active set");
        const uint64_t before_prefill = prefilled_;
        prefill(slots);
        const bool prefill_progressed = (prefilled_ != before_prefill);

        const int step_tokens = decode_step_tokens();
        std::vector<int> ready, blocked;
        ready.reserve(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            const int slot = slots[i];
            auto& job = jobs_[size_t(slot)];
            if (job.lease.consumed != int(job.request.prompt.size())) continue;
            const int current_len = int(job.request.prompt.size()) + job.emitted;
            const int target_len = std::min(int(job.request.prompt.size()) + job.request.max_new_tokens,
                                            current_len + step_tokens);
            const int need_pages = (target_len + page - 1) / page;
            const size_t old_pages = job.lease.pages.size();
            if (int(old_pages) < need_pages) {
                if (!radix_.extend(job.lease, need_pages)) {
                    blocked.push_back(int(i));
                    continue;
                }
                for (size_t p = old_pages; p < job.lease.pages.size(); ++p)
                    device_table_[size_t(slot) * table_columns + p] = job.lease.pages[p];
                job.mapped_pages = std::max(job.mapped_pages, int(job.lease.pages.size()));
                record_peak();
            }
            ready.push_back(int(i));
        }

        std::vector<Delta> out(slots.size());
        if (!blocked.empty() && ready.empty() && !prefill_progressed) {
            out[size_t(blocked.back())].out_of_pages = true;
            return out;
        }

        for (int idx : ready) {
            const int slot = slots[size_t(idx)];
            auto& job = jobs_[size_t(slot)];
            const int remaining = job.request.max_new_tokens - job.emitted;
            const int emit_count = std::min(remaining, std::max(1, step_tokens / 2));
            auto& d = out[size_t(idx)];
            d.rounds = 1;
            d.proposed = 3;
            d.accepted = std::min(3, emit_count - 1);
            for (int k = 0; k < emit_count; ++k) {
                const int pos = int(job.sequence_ids.size());
                uint64_t next_state = gdp_slots_[size_t(slot)];
                int32_t tok = int32_t((next_state % 250000ull) + 1000ull);
                if (tok == job.request.eos_token) tok += 1;
                // Write and verify through the device page table at every generated token.
                const int32_t phys = lookup_page(slot, pos);
                kv_pool_[size_t(phys)][size_t(pos % page)] = KvRow{tok, 0, pos};
                // Spot-check first and previous-page KV integrity across lazy page growth.
                const int32_t phys0 = lookup_page(slot, 0);
                if (kv_pool_[size_t(phys0)][0].token != job.sequence_ids[0])
                    throw std::runtime_error("initial KV page corrupted during decode");
                if (pos >= page) {
                    const int prev_pos = pos - page;
                    const int32_t phys_prev = lookup_page(slot, prev_pos);
                    if (kv_pool_[size_t(phys_prev)][size_t(prev_pos % page)].token != job.sequence_ids[size_t(prev_pos)])
                        throw std::runtime_error("prior KV page corrupted across page boundary");
                }
                gdp_slots_[size_t(slot)] = step_gdp_hash(next_state, tok, pos);
                job.sequence_ids.push_back(tok);
                d.tokens.push_back(tok);
                ++job.emitted;
                ++generated_;
            }
            d.finished = (job.emitted == job.request.max_new_tokens);
        }
        return out;
    }

    void release(int slot) noexcept override {
        auto& job = jobs_[size_t(slot)];
        radix_.release(job.lease);
        job.request = Request{};
        job.sequence_ids.clear();
        job.emitted = 0;
        gdp_slots_[size_t(slot)] = 0;
    }
    int leased_pages(int slot) const noexcept override {
        if (slot < 0 || slot >= options_.capacity) return -1;
        return int(jobs_[size_t(slot)].lease.pages.size());
    }

    Stats stats() const override {
        return {
            {"free_pages", double(radix_.available())},
            {"leased_pages", double(leased_pages())},
            {"peak_leased_pages", double(peak_leased_pages_)},
            {"last_initial_pages", double(last_initial_pages_)},
            {"last_terminal_width", double(last_terminal_width_)},
            {"prefix_nodes", double(radix_.nodes())},
            {"prefix_hits", double(radix_.hits())},
            {"prefix_restored_tokens", double(radix_.reused_tokens())},
            {"snapshots_evicted", double(radix_.evictions())},
            {"snapshots_published", double(radix_.published())},
            {"tokens_prefilled", double(prefilled_)},
            {"prefill_batches", double(prefill_batches_)},
            {"generated_tokens", double(generated_)},
        };
    }
};

} // namespace

std::unique_ptr<Backend> make_backend(const Options& o) {
    return std::make_unique<RadixCpuBackend>(o);
}

} // namespace hbm5::native
