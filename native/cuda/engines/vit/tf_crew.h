// SPDX-License-Identifier: MIT
// A few threads that help the caller with short work on the host, such as copying the bytes of photos.
//
// They sleep between jobs. The caller works too and never waits for a thread that has not taken anything yet, so a thread that
// wakes late costs nothing. A job is a number of items, and every item is taken once: `next_` holds the number of the job
// next to the next item, so nobody takes an item of a job that he did not look at.
#pragma once
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace tfphoto {

class Crew {
public:
    using Work = void (*)(void* arg, int item);

    Crew() = default;
    Crew(const Crew&) = delete;
    Crew& operator=(const Crew&) = delete;
    ~Crew() { stop(); }

    // Offer `count` items to the threads. The caller goes on with `help` until it says false, and has to see every item finished
    // before `arg` goes away or the next job starts. Only one thread at a time may own the crew.
    void start(Work work, void* arg, int count, int threads) {
        work_ = work;
        arg_ = arg;
        count_ = count;
        if (threads > 0 && hire(threads)) {
            {
                std::lock_guard<std::mutex> lock(team_->m);
                team_->work = work;
                team_->arg = arg;
                team_->count = count;
                ++team_->job;
                team_->next.store((uint64_t)team_->job << 32, std::memory_order_release);
            }
            shared_ = true;
            team_->go.notify_all();
        } else {
            shared_ = false;
            alone_ = 0;
        }
    }

    // Does one item on this thread. False where all of them are taken.
    bool help() {
        const int item = shared_ ? take(*team_, team_->job, count_) : alone_ < count_ ? alone_++ : -1;
        if (item < 0) return false;
        work_(arg_, item);
        return true;
    }

    // The threads end. In a forked child there are none, and what they left is not touched.
    void stop() {
        if (!team_) return;
        if (team_->process != getpid()) {
            team_.release();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(team_->m);
            team_->over = true;
        }
        team_->go.notify_all();
        for (std::thread& t : team_->threads) t.join();
        team_.reset();
    }

    // How many threads can help here: none on one or two processors, and never more than `most`.
    static int spare(int most) {
        static const int cores = [] {
            cpu_set_t set;
            CPU_ZERO(&set);
            return sched_getaffinity(0, sizeof(set), &set) == 0 ? CPU_COUNT(&set) : (int)std::thread::hardware_concurrency();
        }();
        return cores <= 2 ? 0 : std::min(most, cores / 2 - (cores > 4 ? 1 : 0));
    }

private:
    struct Team {
        std::mutex m;
        std::condition_variable go;
        std::atomic<uint64_t> next{0};
        Work work = nullptr;
        void* arg = nullptr;
        int count = 0;
        uint32_t job = 0;
        bool over = false;
        pid_t process = getpid();
        std::vector<std::thread> threads;
    };

    static int take(Team& t, uint32_t job, int count) {
        uint64_t seen = t.next.load(std::memory_order_acquire);
        while ((uint32_t)(seen >> 32) == job && (int)(uint32_t)seen < count)
            if (t.next.compare_exchange_weak(seen, seen + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return (int)(uint32_t)seen;
        return -1;
    }

    static void live(Team* t) {
        uint32_t known = 0;
        for (;;) {
            Work work;
            void* arg;
            int count;
            {
                std::unique_lock<std::mutex> lock(t->m);
                t->go.wait(lock, [&] { return t->over || t->job != known; });
                if (t->over) return;
                known = t->job;
                work = t->work;
                arg = t->arg;
                count = t->count;
            }
            for (int item; (item = take(*t, known, count)) >= 0;) work(arg, item);
        }
    }

    bool hire(int threads) {
        if (team_ && team_->process != getpid()) return false;
        if (!team_) team_ = std::make_unique<Team>();
        if ((int)team_->threads.size() >= threads || refused_) return !team_->threads.empty();
        // Signals go to the threads of the program.
        sigset_t all, before;
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &before);
        try {
            while ((int)team_->threads.size() < threads) team_->threads.emplace_back(live, team_.get());
        } catch (const std::system_error&) {  // no more threads for this process
            refused_ = true;
        }
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
        return !team_->threads.empty();
    }

    std::unique_ptr<Team> team_;
    Work work_ = nullptr;
    void* arg_ = nullptr;
    int count_ = 0, alone_ = 0;
    bool shared_ = false, refused_ = false;
};

}  // namespace tfphoto
