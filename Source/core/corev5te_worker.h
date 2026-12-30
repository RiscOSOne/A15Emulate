// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// A worker thread that parks until it is asked to run one pass of a job.
//
// Two of these exist: one drives display refresh, one drives sound. They used
// to be two hand-duplicated sets of free functions over raw pthread condition
// variables. This is one class used twice, and it fixes four defects that the
// duplicated version had in both copies:
//
//  1. WAKEUPS ARE COUNTED, NOT SIGNALLED. A condition variable signalled while
//     nobody is waiting delivers to nobody - the wakeup is simply lost. The old
//     code signalled without holding the mutex, so a nudge arriving in the
//     window between the worker finishing a pass and re-entering the wait was
//     dropped, and the frame or sound buffer it was asking for never happened.
//     `pending_` is incremented under the lock, so a nudge is never lost.
//
//  2. THE WAIT IS PREDICATE-BASED. `condition_variable::wait` may return
//     spuriously. The old code treated any return as "work arrived" and ran the
//     job, so the emulator could render a frame nobody asked for.
//
//  3. STOP ACTUALLY STOPS. The old video path never joined its thread at all
//     (its end function had an empty body), and the sound path nudged once then
//     joined - which hangs if the worker is mid-job, because it re-parks after
//     finishing and nothing signals it again. Here `quit_` is part of the wait
//     predicate, so a stop is seen whether the worker is parked or running.
//
//  4. THE THREAD NAMES ITSELF. On macOS `pthread_setname_np` names the CALLING
//     thread. The old code called it from the parent right after creating the
//     child, so it renamed the parent and left the child anonymous - which is
//     why the emulator, video and sound threads were mislabelled in a debugger.

#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include <pthread.h>

namespace corev5te {

class Worker {
public:
    Worker(std::string name, std::function<void()> job)
        : name_(std::move(name)), job_(std::move(job)) {}

    ~Worker() { stop(); }

    Worker(const Worker &) = delete;
    Worker &operator=(const Worker &) = delete;

    void start()
    {
        if (thread_.joinable()) {
            return;                     // already running; start is idempotent
        }
        quit_ = false;
        pending_ = 0;
        thread_ = std::thread([this] { run(); });
    }

    // Ask for one pass. Safe to call from any thread, including before start()
    // and after stop() - in the latter case it is simply ignored.
    void nudge()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (quit_) {
                return;
            }
            ++pending_;
        }
        cv_.notify_one();
    }

    void stop()
    {
        if (!thread_.joinable()) {
            return;                     // never started, or already stopped
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    // Interlock for a thread that must not run concurrently with the job.
    // Returns false immediately if a pass is in progress; the caller retries
    // later rather than blocking, so the emulator never stalls behind a frame.
    bool try_hold() { return job_lock_.try_lock(); }
    void release()  { job_lock_.unlock(); }

private:
    void run()
    {
        pthread_setname_np(name_.c_str());   // names THIS thread - see note 4

        for (;;) {
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [this] { return quit_ || pending_ > 0; });
                if (quit_) {
                    return;
                }
                --pending_;
            }
            // The job runs with m_ released, so a nudge during a long pass is
            // recorded rather than blocking the caller.
            std::lock_guard<std::mutex> busy(job_lock_);
            job_();
        }
    }

    std::string name_;
    std::function<void()> job_;
    std::thread thread_;

    std::mutex m_;
    std::condition_variable cv_;
    unsigned pending_ = 0;
    bool quit_ = false;

    std::mutex job_lock_;               // held while job_ runs; see try_hold()
};

} // namespace corev5te
