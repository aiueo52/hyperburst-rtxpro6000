#include "scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <poll.h>
#include <cerrno>
#include <ranges>
#include <utility>

namespace hbm5::native {
namespace {
constexpr int vocabulary = 262144;
constexpr int context = 1 << 20;
constexpr int page_size = 64;
constexpr int image_id = 10;
constexpr size_t image_width = 3072;
constexpr size_t max_queued_bytes = size_t{512} << 20;

bool valid_id(int value) { return value >= 0 && value < vocabulary; }

int step_lookahead(const Options& o) {
    const int extent = o.spec_mode == "tree16" ? 16 : (o.spec_mode == "linear3" ? 4 : 8);
    return o.rounds * extent;
}

int context_budget(const Options& o) {
    return int(std::min<int64_t>(context, int64_t(o.page_count) * page_size));
}

void validate(const Options& o) {
    if (o.capacity < 1 || o.capacity > 64 || o.page_count <= 0 ||
        o.prefix_snapshots < 0 || o.rounds < 1 || o.rounds > 16 ||
        o.prefill_chunk < 64 || o.prefill_chunk > 4096 || o.prefill_chunk % page_size ||
        (o.tree_width != 1 && (o.tree_width < 4 || o.tree_width > 12)) ||
        !o.valid_execution() ||
        (o.draft_shortlist!="rank" && o.draft_shortlist!="model") ||
        !o.valid_verifier() ||
        !o.valid_history_policy() || !o.valid_drafter() ||
        (o.trace_verification && (o.capacity!=1 || o.tree_width!=1 || (o.spec_mode!="linear3" && o.history_policy!=HistoryPolicy::Switch8))))
        throw std::invalid_argument("invalid scheduler options");
}

int validate(Request& r, const Options& o) {
    if (r.prompt.empty() || r.max_new_tokens < 1 || r.max_new_tokens >= context ||
        r.prompt.size() >= size_t(context))
        throw std::invalid_argument("prompt and generation must fit in 1,048,576 tokens");
    const int budget = context_budget(o);
    if (int(r.prompt.size()) >= budget)
        throw std::invalid_argument("request exceeds configured page budget");
    if (!valid_id(r.eos_token) || !std::ranges::all_of(r.prompt, valid_id))
        throw std::invalid_argument("invalid Tekken ID");
    if (!std::isfinite(r.temperature) || r.temperature < 0 ||
        !(r.top_p > 0 && r.top_p <= 1) || !(r.min_p >= 0 && r.min_p <= 1) ||
        r.top_k<0 || r.top_k>vocabulary)
        throw std::invalid_argument("invalid temperature, top_p, min_p or top_k");
    if (r.image_positions.size() > r.prompt.size() ||
        r.image_bf16.size() != r.image_positions.size() * image_width ||
        std::ranges::count(r.prompt, image_id) != ptrdiff_t(r.image_positions.size()))
        throw std::invalid_argument("image placeholder / BF16 matrix shape mismatch");
    int previous = -1;
    for (int p : r.image_positions) {
        if (p <= previous || size_t(p) >= r.prompt.size() || r.prompt[p] != image_id)
            throw std::invalid_argument("image positions must match ordered IMG tokens");
        previous = p;
    }
    if (std::ranges::any_of(r.image_bf16, [](uint16_t x){ return (x & 0x7f80) == 0x7f80; }))
        throw std::invalid_argument("non-finite image projection");
    r.max_new_tokens = std::min(r.max_new_tokens, budget - int(r.prompt.size()));
    const int initial_extra = std::min(r.max_new_tokens, step_lookahead(o));
    return (int(r.prompt.size()) + initial_extra + page_size - 1) / page_size;
}

void validate(const Delta& d, const Request& request, int generated) {
    const auto end = std::ranges::find(d.tokens, request.eos_token);
    const auto remaining = size_t(request.max_new_tokens - generated);
    if (d.rounds < 0 || d.proposed < 0 || d.accepted < 0 || d.accepted > d.proposed ||
        !std::ranges::all_of(d.tokens, valid_id) || d.tokens.size() > remaining ||
        (end != d.tokens.end() && std::next(end) != d.tokens.end()) ||
        d.finished != (end != d.tokens.end() || d.tokens.size() == remaining))
        throw std::runtime_error("backend emitted an invalid speculative delta");
}
} // namespace

struct Channel {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic_bool cancelled = false;
    std::exception_ptr error;
    Delta unread;
    bool drained = false, finalizing = false;

    bool cancel() {
        {
            std::lock_guard guard(mu);
            if (finalizing || unread.finished || drained || cancelled || error) return false;
            cancelled = true;
        }
        cv.notify_all();
        return true;
    }
    bool reject(std::exception_ptr e) {
        {
            std::lock_guard guard(mu);
            if (unread.finished || drained || cancelled || error) return false;
            error = e;
        }
        cv.notify_all();
        return true;
    }
    bool publish(const Delta& delta) {
        {
            std::lock_guard guard(mu);
            if (cancelled) return false;
            unread.tokens.insert(unread.tokens.end(), delta.tokens.begin(), delta.tokens.end());
            if (!delta.verification.empty())
                unread.verification.insert(unread.verification.end(),
                                           delta.verification.begin(),delta.verification.end());
            unread.rounds += delta.rounds;
            unread.proposed += delta.proposed;
            unread.accepted += delta.accepted;
            unread.tree_hits += delta.tree_hits;
            unread.tree8_rounds += delta.tree8_rounds;
            unread.tree16_rounds += delta.tree16_rounds;
            unread.linear6_rounds += delta.linear6_rounds;
            unread.draft_stops += delta.draft_stops;
            unread.ngram_hits += delta.ngram_hits;
            unread.ngram_proposals += delta.ngram_proposals;
            if (delta.history_policy!=HistoryPolicy::Off) {
                unread.history_policy=delta.history_policy;
                unread.history+=delta.history;
            }
            finalizing = delta.finished;
        }
        if (!delta.finished && !delta.tokens.empty()) cv.notify_all();
        return true;
    }
    // Make the terminal result visible only after the slot is released and
    // the native statistics for this batch can be observed by the client.
    void complete() {
        {
            std::lock_guard guard(mu);
            finalizing = false;
            unread.finished = true;
        }
        cv.notify_all();
    }
    std::optional<Delta> take(bool all, int timeout_ms, int disconnect_fd) {
        if (timeout_ms < -1) throw std::invalid_argument("timeout_ms must be >= -1");
        std::unique_lock lock(mu);
        auto ready = [&] {
            return cancelled || error || drained || unread.finished ||
                   (!finalizing && !all && !unread.tokens.empty());
        };
        if (disconnect_fd < 0) {
            if (timeout_ms < 0) cv.wait(lock, ready);
            else if (!cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready))
                return std::nullopt;
        } else {
            using namespace std::chrono;
            const auto end = steady_clock::now() + milliseconds(timeout_ms);
            // Handle disconnected clients during long prefill or a single blocking collect.
            // The HTTP handler owns the descriptor for the entire wait.
            while (!ready()) {
                pollfd fd{disconnect_fd, 0, 0};
                if (::poll(&fd, 1, 0) < 0 && errno != EINTR)
                    throw std::runtime_error("client descriptor poll failed");
                if (!finalizing && (fd.revents & (POLLHUP | POLLERR | POLLNVAL))) {
                    cancelled = true;
                    cv.notify_all();
                    break;
                }
                const auto now = steady_clock::now();
                if (timeout_ms >= 0 && now >= end) return std::nullopt;
                auto until = now + milliseconds(250);
                if (timeout_ms >= 0) until = std::min(until, end);
                cv.wait_until(lock, until, ready);
            }
        }
        if (cancelled) throw Cancelled("request cancelled");
        if (error) std::rethrow_exception(error);
        if (drained) return std::nullopt;
        drained = unread.finished;
        return std::exchange(unread, {});
    }
};

Ticket::~Ticket() { cancel(); }
bool Ticket::cancel() { return channel_->cancel(); }
std::optional<Delta> Ticket::next(int timeout_ms, int disconnect_fd) {
    return channel_->take(false, timeout_ms, disconnect_fd);
}
Delta Ticket::collect(int disconnect_fd) {
    auto result = channel_->take(true, -1, disconnect_fd);
    if (!result) throw std::logic_error("ticket already consumed");
    return std::move(*result);
}

size_t Scheduler::Job::host_bytes() const {
    return (request.prompt.size() + request.image_positions.size()) * sizeof(int32_t) +
           request.image_bf16.size() * sizeof(uint16_t);
}

Scheduler::Scheduler(const Options& options) : options_(options) {
    validate(options);
    std::promise<void> started;
    auto ready = started.get_future();
    worker_ = std::jthread([this, signal = std::move(started)]() mutable {
        bool initialized = false;
        try {
            auto backend = make_backend(options_);
            if (!backend) throw std::runtime_error("backend initialization failed");
            snapshot_ = backend->stats();
            initialized = true;
            signal.set_value();
            run(*backend);
        } catch (...) {
            if (!initialized) signal.set_exception(std::current_exception());
            else reject(std::current_exception());
        }
    });
    ready.get();
}
Scheduler::~Scheduler() { close(); }

void Scheduler::close() {
    std::lock_guard serial(join_mu_);
    {
        std::lock_guard guard(mu_);
        closed_ = true;
    }
    wakeup_.notify_one();
    if (worker_.joinable()) worker_.join();
}

int Scheduler::max_context_tokens() const {
    return context_budget(options_);
}

std::shared_ptr<Ticket> Scheduler::submit(Request request) {
    int pages = validate(request, options_);
    if (pages > options_.page_count)
        throw std::invalid_argument("request exceeds configured page budget");
    auto channel = std::make_shared<Channel>();
    auto ticket = std::shared_ptr<Ticket>(new Ticket(channel));
    const int prompt_len = int(request.prompt.size());
    Job job{std::move(request), std::move(channel), pages, prompt_len};
    {
        std::lock_guard guard(mu_);
        if (fatal_) std::rethrow_exception(fatal_);
        if (closed_) throw std::runtime_error("scheduler closed");
        const auto cost = job.host_bytes();
        auto full = [&] {
            return waiting_.size() >= size_t(64 + 4 * options_.capacity) ||
                   cost > max_queued_bytes - queued_bytes_;
        };
        if (full()) {
            // A disconnected waiter can release its queue allowance even while
            // all live slots are occupied by a long-running decode.
            std::erase_if(waiting_, [&](const Job& pending) {
                if (!pending.channel->cancelled) return false;
                queued_bytes_ -= pending.host_bytes();
                ++cancelled_waiting_;
                return true;
            });
            if (full()) throw Overloaded("scheduler admission queue full");
        }
        waiting_.push_back(std::move(job));
        queued_bytes_ += cost;
        ++submitted_;
    }
    wakeup_.notify_one();
    return ticket;
}

Stats Scheduler::stats() const {
    std::lock_guard guard(mu_);
    auto s = snapshot_;
    for (const char* key : {"scheduler_active", "scheduler_peak_batch", "scheduler_steps",
                            "scheduler_completed", "scheduler_admission_failures",
                            "scheduler_pages_reserved"})
        s.try_emplace(key, 0.);
    s["scheduler_submitted"] = double(submitted_);
    s["scheduler_cancelled"] += double(cancelled_waiting_);
    s["scheduler_waiting"] = double(waiting_.size());
    s["scheduler_queue_bytes"] = double(queued_bytes_);
    s["scheduler_closed"] = closed_;
    s["scheduler_fatal"] = bool(fatal_);
    s["scheduler_fatal_requests"] = fatal_ ? double(submitted_) - s["scheduler_completed"]
        - s["scheduler_cancelled"] - s["scheduler_admission_failures"] : 0.;
    return s;
}

void Scheduler::reject(std::exception_ptr error) {
    std::lock_guard guard(mu_);
    closed_ = true;
    fatal_ = error;
    for (auto& job : waiting_) {
        if (error) job.channel->reject(error);
        else job.channel->cancel();
        if (job.channel->cancelled) ++cancelled_waiting_;
    }
    waiting_.clear();
    queued_bytes_ = 0;
}

std::optional<Scheduler::Job> Scheduler::pop(int available_pages) {
    std::lock_guard guard(mu_);
    if (closed_) return std::nullopt;
    for (auto it = waiting_.begin(); it != waiting_.end();) {
        if (it->channel->cancelled) {
            ++cancelled_waiting_;
            queued_bytes_ -= it->host_bytes();
            it = waiting_.erase(it);
            continue;
        }
        if (it->pages <= available_pages) {
            // Prevent head-of-line blocking while bounding large-request starvation.
            for (auto older = waiting_.begin(); older != it; ++older) ++older->bypasses;
            queued_bytes_ -= it->host_bytes();
            Job next = std::move(*it);
            waiting_.erase(it);
            return next;
        }
        if (it->bypasses >= options_.capacity) break;
        ++it;
    }
    return std::nullopt;
}

void Scheduler::run(Backend& backend) {
    const int capacity = options_.capacity;
    const int lookahead = step_lookahead(options_);
    std::vector<std::optional<Job>> active(capacity);
    std::vector<int> batch;
    std::vector<std::shared_ptr<Channel>> finishing;
    batch.reserve(capacity);
    finishing.reserve(capacity);
    int available = options_.page_count;
    int peak = 0;
    uint64_t steps = 0, completed = 0, rejected = 0, cancelled = 0;
    auto release = [&](int i) {
        backend.release(i);
        if (active[i]->channel->cancelled) ++cancelled;
        available += active[i]->pages;
        active[i].reset();
    };
    auto snapshot = [&](Stats s) {
        s["scheduler_active"] = double(std::ranges::count_if(active, [](const auto& a) {
            return a.has_value();
        }));
        s["scheduler_peak_batch"] = peak;
        s["scheduler_steps"] = double(steps);
        s["scheduler_completed"] = double(completed);
        s["scheduler_cancelled"] = double(cancelled);
        s["scheduler_admission_failures"] = double(rejected);
        s["scheduler_pages_reserved"] = options_.page_count - available;
        std::lock_guard guard(mu_);
        snapshot_ = std::move(s);
    };
    auto update = [&]{ snapshot(backend.stats()); };
    try {
        for (;;) {
            {
                std::unique_lock lock(mu_);
                if (available == options_.page_count && waiting_.empty() && !closed_)
                    wakeup_.wait(lock, [&]{ return closed_ || !waiting_.empty(); });
                if (closed_) break;
            }
            for (int i = 0; i < capacity; ++i) {
                if (active[i] && active[i]->channel->cancelled) release(i);
            }
            batch.clear();
            for (int i = 0; i < capacity; ++i) {
                if (!active[i]) {
                    active[i] = pop(available);
                    if (!active[i]) continue;
                    available -= active[i]->pages;
                    try {
                        auto& request = active[i]->request;
                        backend.admit(i, request);
                        const int leased = backend.leased_pages(i);
                        if (leased >= 0 && leased != active[i]->pages) {
                            available -= (leased - active[i]->pages);
                            active[i]->pages = leased;
                        }
                        // NativeBackend owns the prefill inputs from this point.
                        // Keep only generation controls for validating future deltas.
                        std::vector<int32_t>().swap(request.prompt);
                        std::vector<int32_t>().swap(request.image_positions);
                        std::vector<uint16_t>().swap(request.image_bf16);
                    } catch (const std::length_error& e) {
                        if (active[i]->channel->reject(std::make_exception_ptr(Overloaded(e.what()))))
                            ++rejected;
                        release(i);
                        continue;
                    } catch (...) {
                        if (active[i]->channel->reject(std::current_exception())) ++rejected;
                        release(i);
                        continue;
                    }
                }
                if (active[i]->channel->cancelled) release(i);
                else batch.push_back(i);
            }
            if (batch.empty()) {
                update();
                continue;
            }
            peak = std::max(peak, int(batch.size()));
            const auto emitted = backend.advance(batch);
            ++steps;
            if (emitted.size() != batch.size())
                throw std::runtime_error("backend batch cardinality mismatch");
            for (size_t j = 0; j < batch.size(); ++j) {
                if (emitted[j].out_of_pages) continue;
                Job& job = *active[batch[j]];
                validate(emitted[j], job.request, job.generated);
            }
            for (size_t j = 0; j < batch.size(); ++j) {
                const int slot = batch[j];
                Job& job = *active[slot];
                const auto& d = emitted[j];
                if (d.out_of_pages) {
                    if (job.channel->reject(std::make_exception_ptr(
                            Overloaded("KV page pool exhausted during concurrent decode"))))
                        ++rejected;
                    release(slot);
                    continue;
                }
                job.generated += int(d.tokens.size());
                bool delivered = job.channel->publish(d);
                if (d.finished && delivered) {
                    finishing.push_back(job.channel);
                    ++completed;
                }
                if (!delivered || d.finished) {
                    release(slot);
                } else {
                    const int leased = backend.leased_pages(slot);
                    if (leased >= 0 && leased > job.pages) {
                        const int sync_grow = std::min(available, leased - job.pages);
                        job.pages += sync_grow;
                        available -= sync_grow;
                    }
                }
            }
            for (int slot : batch) {
                if (!active[slot]) continue;
                Job& job = *active[slot];
                const int target_tokens = job.prompt_len +
                    std::min(job.request.max_new_tokens, job.generated + lookahead);
                const int target_pages = (target_tokens + page_size - 1) / page_size;
                if (target_pages > job.pages) {
                    const int grow = std::min(available, target_pages - job.pages);
                    job.pages += grow;
                    available -= grow;
                }
            }
            update();
            for (const auto& channel : finishing) channel->complete();
            finishing.clear();
        }
    } catch (...) {
        auto error = std::current_exception();
        {
            std::lock_guard guard(mu_);
            closed_ = true;
        }
        completed -= finishing.size();
        for (const auto& channel : finishing) channel->reject(error);
        for (int i = 0; i < capacity; ++i) if (active[i]) {
            active[i]->channel->reject(error);
            release(i);
        }
        // A failing backend (including stats itself) must not be queried again.
        snapshot({{"scheduler_backend_stats_unavailable", 1.}});
        reject(error);
        return;
    }
    for (int i = 0; i < capacity; ++i) if (active[i]) {
        active[i]->channel->cancel();
        release(i);
    }
    reject(nullptr);
    update();
}
} // namespace hbm5::native
