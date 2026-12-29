// The configurations of a small number of qubits, and their places in a state vector.
//
// Qubit q is bit q of a configuration. A basis holds all configurations, or only those with a fixed number of ones if the evolution
// conserves it. A configuration is split into a low part, whose amplitudes lie next to each other in memory, and a high part, which numbers
// these blocks. Only the blocks that hold something are stored.
#pragma once

#include <algorithm>
#include <bitset>
#include <complex>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "parallel.h"

#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && !defined(__clang__)
#define PATHTUBE_VECTORIZED __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define PATHTUBE_VECTORIZED
#endif
#define PATHTUBE_RESTRICT __restrict                 // the same word for all compilers

namespace pathtube {

using Complex = std::complex<double>;

constexpr int LOW_BITS = 13;                         // a block of 2^13 amplitudes fits into the cache of one core
constexpr std::int64_t SMALLEST_PARALLEL_SIZE = 1 << 15;
constexpr std::size_t MOST_TASKS = 4096;

inline int ones_in(std::uint64_t bits) { return static_cast<int>(std::bitset<64>(bits).count()); }

inline Complex times(Complex a, Complex b) {         // without the checks for infinities of the standard library
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

// All numbers of `bits` bits with the given number of ones, in increasing order
inline std::vector<std::uint64_t> numbers_with(int bits, int ones) {
    std::vector<std::uint64_t> found;
    if (ones < 0 || ones > bits) return found;
    if (ones == 0) return {0};
    std::vector<int> places(ones);
    std::iota(places.begin(), places.end(), 0);
    while (true) {
        std::uint64_t number = 0;
        for (const int place : places) number |= std::uint64_t{1} << place;
        found.push_back(number);
        int moving = 0;                              // the lowest one that can move up; those below it start again
        while (moving + 1 < ones && places[moving] + 1 == places[moving + 1]) places[moving] = moving, ++moving;
        if (++places[moving] >= bits) return found;
    }
}

class Basis {
public:
    Basis(int qubits, int ones) : qubits_(qubits), ones_(ones), low_bits_(std::min(qubits, LOW_BITS)) {
        if (qubits < 2 || qubits > 64 || ones < -1 || ones > qubits || (ones < 0 && qubits > 40)) throw std::invalid_argument("no such basis");
        const std::uint32_t low_size = 1u << low_bits_;
        low_parts_.resize(conserving() ? low_bits_ + 1 : 1);
        rank_.resize(low_size);
        for (std::uint32_t low = 0; low < low_size; ++low) {
            auto& members = low_parts_[conserving() ? ones_in(low) : 0];
            rank_[low] = static_cast<std::uint32_t>(members.size());
            members.push_back(low);
        }
        const int high_bits = qubits - low_bits_;
        if (conserving()) {
            for (int high_ones = std::max(0, ones - low_bits_); high_ones <= std::min(ones, high_bits); ++high_ones) {
                const auto more = numbers_with(high_bits, high_ones);
                high_.insert(high_.end(), more.begin(), more.end());
            }
            std::sort(high_.begin(), high_.end());
        } else {
            high_.resize(std::size_t{1} << high_bits);
            std::iota(high_.begin(), high_.end(), std::uint64_t{0});
        }
        for (const std::uint64_t high : high_) {
            start_.push_back(size_);
            size_ += static_cast<std::int64_t>(low_parts_[kind_of(high)].size());
        }
        if (high_bits < 40 && (std::int64_t{1} << high_bits) <= std::max<std::int64_t>(size_, 1024)) {
            block_of_.assign(std::size_t{1} << high_bits, -1);
            for (std::size_t block = 0; block < high_.size(); ++block) block_of_[high_[block]] = static_cast<std::int64_t>(block);
        }
    }

    int qubits() const { return qubits_; }
    int ones() const { return ones_; }
    bool conserving() const { return ones_ >= 0; }
    std::int64_t size() const { return size_; }
    int threads_for_all(int threads) const { return size_ < SMALLEST_PARALLEL_SIZE ? 1 : threads; }

    // The place of a configuration, -1 if it is not in the basis
    std::int64_t index(std::uint64_t configuration) const {
        const std::uint64_t high = configuration >> low_bits_, low = low_part(configuration);
        const std::int64_t block = find_block(high);
        if (block < 0 || (conserving() && ones_in(low) != kind_of(high))) return -1;
        return start_[block] + rank_[low];
    }
    // The same for a configuration that is known to be in the basis
    std::int64_t index_of_member(std::uint64_t configuration) const {
        return start_[find_block(configuration >> low_bits_)] + rank_[low_part(configuration)];
    }

    int low_bits() const { return low_bits_; }
    std::uint64_t low_part(std::uint64_t configuration) const { return configuration & (rank_.size() - 1); }
    std::size_t blocks() const { return high_.size(); }
    std::uint64_t high(std::size_t block) const { return high_[block]; }
    std::int64_t start(std::size_t block) const { return start_[block]; }
    std::uint32_t rank(std::uint64_t low) const { return rank_[low]; }
    int kind_of(std::uint64_t high) const { return conserving() ? ones_ - ones_in(high) : 0; }      // the number of ones in the low part
    const std::vector<std::vector<std::uint32_t>>& low_parts() const { return low_parts_; }
    const std::vector<std::uint32_t>& members_of(std::size_t block) const { return low_parts_[kind_of(high_[block])]; }

    std::int64_t find_block(std::uint64_t high) const {
        if (!block_of_.empty()) return high < block_of_.size() ? block_of_[high] : -1;
        const auto found = std::lower_bound(high_.begin(), high_.end(), high);
        return found != high_.end() && *found == high ? found - high_.begin() : -1;
    }

    std::size_t blocks_per_task() const { return std::max<std::size_t>(16, (high_.size() + MOST_TASKS - 1) / MOST_TASKS); }
    std::size_t number_of_tasks() const { return (high_.size() + blocks_per_task() - 1) / blocks_per_task(); }

    // work(first block, last block + 1, task). The tasks do not depend on the number of threads, and neither do sums that are collected by task.
    template <class Work>
    void for_tasks(int threads, Work work) const {
        in_parallel(number_of_tasks(), threads_for_all(threads), [&](std::size_t task) {
            work(task * blocks_per_task(), std::min(high_.size(), (task + 1) * blocks_per_task()), task);
        });
    }

private:
    int qubits_, ones_, low_bits_;
    std::int64_t size_ = 0;
    std::vector<std::vector<std::uint32_t>> low_parts_;   // by the number of ones, or all of them in one list
    std::vector<std::uint32_t> rank_;                     // position of a low part in its list
    std::vector<std::uint64_t> high_;                     // the high part of every block, in increasing order
    std::vector<std::int64_t> start_;                     // where every block starts
    std::vector<std::int64_t> block_of_;                  // the block of a high part, -1 if there is none; empty if the table would be too large
};

}  // namespace pathtube
