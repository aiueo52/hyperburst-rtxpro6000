#pragma once

#include "../core/backend.hpp"

#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

namespace hbm5::native {

struct Overloaded : std::runtime_error { using std::runtime_error::runtime_error; };
struct Cancelled  : std::runtime_error { using std::runtime_error::runtime_error; };
struct Channel;

// One reader per ticket. Destruction abandons an outstanding request.
// A slow or disconnected reader never blocks another sequence in the batch.
class Ticket final {
    friend class Scheduler;
    explicit Ticket(std::shared_ptr<Channel> channel) : channel_(std::move(channel)) {}
    std::shared_ptr<Channel> channel_;
public:
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    ~Ticket();
    bool cancel();
    std::optional<Delta> next(int timeout_ms = -1, int disconnect_fd = -1);
    Delta collect(int disconnect_fd = -1);
};

class Scheduler final {
    struct Job {
        Request request;
        std::shared_ptr<Channel> channel;
        int pages = 0, prompt_len = 0, generated = 0, bypasses = 0;
        size_t host_bytes() const;
    };
    const Options options_;
    mutable std::mutex mu_;
    std::mutex join_mu_;
    std::condition_variable wakeup_;
    std::deque<Job> waiting_;
    size_t queued_bytes_ = 0;
    bool closed_ = false;
    std::exception_ptr fatal_;
    uint64_t submitted_ = 0, cancelled_waiting_ = 0;
    Stats snapshot_;
    std::jthread worker_;

    std::optional<Job> pop(int available_pages);
    void run(Backend&);
    void reject(std::exception_ptr error);

public:
    explicit Scheduler(const Options&);
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;
    ~Scheduler();
    std::shared_ptr<Ticket> submit(Request request);
    int max_context_tokens() const;
    Stats stats() const;
    void close();
};

} // namespace hbm5::native
