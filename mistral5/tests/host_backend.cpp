// CPU scheduling protocol fixture. Never compiled into libhyperburst_mistral5_sm120.
#ifndef HBM5_SERVING_TESTS
#error "Host protocol fixture is test-only"
#endif
#include "../csrc/runtime/core/backend.hpp"
#ifndef HBM5_TEST_STANDALONE
#include <pybind11/pybind11.h>
namespace py = pybind11;
#endif

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

namespace hbm5::native {
namespace {
using namespace std::chrono_literals;
std::mutex control;
std::condition_variable cv;
bool paused = false, waiting = false;
#ifndef HBM5_TEST_STANDALONE
void pause() { std::lock_guard lock(control); paused = true; waiting = false; }
void resume() { std::lock_guard lock(control); paused = false; cv.notify_all(); }
void await_batch() {
    std::unique_lock lock(control);
    if (!cv.wait_for(lock, 8s, []{return waiting;})) throw std::runtime_error("missing batch");
}
#endif

class HostFixture final : public Backend {
    struct Slot { int first, prompt_len, length, step, pages; };
    std::map<int, Slot> slots;
    const std::thread::id owner = std::this_thread::get_id();
    const Options options;
    int live_pages = 0, peak_pages = 0, releases = 0;
    bool stats_failure = false;
    int step_tokens() const noexcept {
        const int extent = options.spec_mode == "tree16" ? 16 : (options.spec_mode == "linear3" ? 4 : 8);
        return options.rounds * extent;
    }
    void owned() const noexcept {
        if (std::this_thread::get_id() != owner) std::abort();
    }
public:
    explicit HostFixture(const Options& o) : options(o) {
        if (o.prefix_snapshots == 9999) throw std::runtime_error("initialization failure");
    }
    ~HostFixture() override {
        owned();
        if (!slots.empty() || live_pages) std::abort();
    }
    void admit(int slot, const Request& r) override {
        owned();
        if (slot < 0 || slot >= options.capacity || slots.contains(slot)) std::abort();
        if (r.prompt[0] == 999) throw std::invalid_argument("admission failure");
        const int budget = int(std::min<int64_t>(1 << 20, int64_t(options.page_count) * 64));
        if (int(r.prompt.size()) >= budget) throw std::invalid_argument("request exceeds configured page budget");
        const int clamped_new = std::min(r.max_new_tokens, budget - int(r.prompt.size()));
        const int initial_extra = std::min(clamped_new, step_tokens());
        int pages = (int(r.prompt.size()) + initial_extra + 63) / 64;
        slots.emplace(slot, Slot{r.prompt[0], int(r.prompt.size()), clamped_new, -1, pages});
        live_pages += pages;
        if (live_pages > options.page_count) std::abort();
        peak_pages = std::max(live_pages, peak_pages);
        if (!r.image_positions.empty() && r.image_bf16.back() != 0x3f80)
            throw std::invalid_argument("image bytes");
    }
    std::vector<Delta> advance(std::span<const int> input) override {
        owned();
        if (std::set<int>(input.begin(), input.end()).size() != input.size()) std::abort();
        {
            std::unique_lock lock(control);
            if (paused) {
                waiting = true;
                cv.notify_all();
                if (!cv.wait_for(lock, 8s, []{return !paused;}))
                    throw std::runtime_error("test fixture timed out on GIL or scheduler deadlock");
            }
        }
        std::vector<Delta> result(input.size());
        std::vector<size_t> blocked;
        bool progressed = false;
        const int lookahead = step_tokens();
        for (size_t idx = 0; idx < input.size(); ++idx) {
            auto i = input[idx];
            auto& x = slots.at(i);
            if (x.first == 998) throw std::runtime_error("step failure");
            if (x.first == 997) return {};
            if (x.first == 996) return {{{2, 8}, true, 1, 3, 1}};
            if (x.first == 995) return {{{262144}, false, 1, 3, 1}};
            if (x.first == 994) return {{{123}, true, 1, 3, 1}};
            if (x.first == 993) return {{{123}, false, 1, 2, 3}};
            if (x.step >= 0) {
                const int target = x.prompt_len + std::min(x.length, x.step + lookahead);
                const int need = (target + 63) / 64;
                if (need > x.pages) {
                    const int delta = need - x.pages;
                    if (live_pages + delta > options.page_count) {
                        blocked.push_back(idx);
                        continue;
                    }
                    live_pages += delta;
                    x.pages = need;
                    peak_pages = std::max(live_pages, peak_pages);
                }
            }
            progressed = true;
            if (++x.step == 0) result[idx] = Delta{};  // chunked prefill
            else if (x.first == 992 && x.step == 2) result[idx] = Delta{{2}, true, 1, 3, 0};
            else result[idx] = Delta{{x.first}, x.step == x.length, 1, 3, 0};
            if (x.step>0 && options.history_policy!=HistoryPolicy::Off) {
                auto& d=result[idx];
                d.history_policy=options.history_policy;
                d.history.valid_proposals=3;
                d.history.source_rounds=1;
                d.ngram_proposals=1;
            }
            if (x.first == 991 && x.step == x.length) stats_failure = true;
        }
        if (!blocked.empty() && !progressed) {
            result[blocked.back()].out_of_pages = true;
        }
        return result;
    }
    void release(int slot) noexcept override {
        owned();
        if (auto it = slots.find(slot); it != slots.end()) {
            live_pages -= it->second.pages;
            slots.erase(it);
            ++releases;
        }
    }
    int leased_pages(int slot) const noexcept override {
        owned();
        if (auto it = slots.find(slot); it != slots.end()) return it->second.pages;
        return -1;
    }
    Stats stats() const override {
        owned();
        if (stats_failure) throw std::runtime_error("stats failure");
        return {{"live_pages", live_pages}, {"peak_pages", peak_pages}, {"releases", releases},
                {"fixture_draft_model", options.draft_shortlist=="model"},
                {"fixture_turbo", options.precision=="turbo"}, {"fixture_tree8", options.spec_mode=="tree8"}};
    }
};
} // namespace

std::unique_ptr<Backend> make_backend(const Options& o) { return std::make_unique<HostFixture>(o); }
#ifndef HBM5_TEST_STANDALONE
void register_diagnostics(py::module_& module) {
    module.def("pause", &pause);
    module.def("resume", &resume);
    module.def("await_batch", &await_batch, py::call_guard<py::gil_scoped_release>());
}
#endif
} // namespace hbm5::native
