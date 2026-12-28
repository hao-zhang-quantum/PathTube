// Runs independent tasks on several threads.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

template <class Work>
void in_parallel(std::size_t tasks, int threads, Work work) {
    const int workers = static_cast<int>(std::min<std::size_t>(tasks, std::max(1, threads)));
    if (workers <= 1) {
        for (std::size_t task = 0; task < tasks; ++task) work(task);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;          // the first exception of any thread, for example when the memory is used up
    std::mutex failure_mutex;
    auto fail = [&] {
        const std::lock_guard<std::mutex> lock(failure_mutex);
        if (!failure) failure = std::current_exception();
        next.store(tasks);
    };
    auto loop = [&] {
        try {
            for (std::size_t task; (task = next.fetch_add(1)) < tasks;) work(task);
        } catch (...) {
            fail();
        }
    };
    std::vector<std::thread> pool;
    try {
        pool.reserve(static_cast<std::size_t>(workers));
        for (int worker = 1; worker < workers; ++worker) pool.emplace_back(loop);
    } catch (...) {
        fail();
    }
    loop();
    for (auto& thread : pool) thread.join();
    if (failure) std::rethrow_exception(failure);
}
