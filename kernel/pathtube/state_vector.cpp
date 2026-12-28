// Complete quantum states of a small number of qubits: gates, expectation values and transition matrices.
//
// Qubit q is bit q of a configuration. A basis holds all configurations, or only those with a fixed number of ones if the evolution
// conserves it. A configuration is split into a low part, whose amplitudes lie next to each other in memory, and a high part, which numbers
// these blocks. Only the blocks that hold something are stored. Sums are collected task by task, and the tasks do not depend on the number
// of threads, so neither do the results.

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <complex>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "parallel.h"

namespace py = pybind11;
using Complex = std::complex<double>;
using Amplitudes = py::array_t<Complex, py::array::c_style>;
using Matrices = py::array_t<Complex, py::array::c_style | py::array::forcecast>;
using Matrix = std::array<Complex, 16>;

#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && !defined(__clang__)
#define PATHTUBE_VECTORIZED __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define PATHTUBE_VECTORIZED
#endif

namespace {

constexpr int LOW_BITS = 13;                         // a block of 2^13 amplitudes fits into the cache of one core
constexpr std::int64_t SMALLEST_PARALLEL_SIZE = 1 << 15;
constexpr std::size_t MOST_TASKS = 4096;

int ones_in(std::uint64_t bits) { return static_cast<int>(std::bitset<64>(bits).count()); }

Complex times(Complex a, Complex b) {                // without the checks for infinities of the standard library
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

// (a, b) <- matrix (a, b) for two runs of amplitudes that lie next to each other
PATHTUBE_VECTORIZED void rotate_runs(Complex* first, Complex* second, std::int64_t length, const Complex* matrix) {
    double* a = reinterpret_cast<double*>(first);
    double* b = reinterpret_cast<double*>(second);
    const double aar = matrix[0].real(), aai = matrix[0].imag(), abr = matrix[1].real(), abi = matrix[1].imag();
    const double bar = matrix[2].real(), bai = matrix[2].imag(), bbr = matrix[3].real(), bbi = matrix[3].imag();
    for (std::int64_t i = 0; i < 2 * length; i += 2) {
        const double ar = a[i], ai = a[i + 1], br = b[i], bi = b[i + 1];
        a[i] = aar * ar - aai * ai + abr * br - abi * bi;
        a[i + 1] = aar * ai + aai * ar + abr * bi + abi * br;
        b[i] = bar * ar - bai * ai + bbr * br - bbi * bi;
        b[i + 1] = bar * ai + bai * ar + bbr * bi + bbi * br;
    }
}

// The same for four runs and a 4 x 4 matrix
PATHTUBE_VECTORIZED void mix_runs(const std::array<Complex*, 4>& runs, std::int64_t length, const Matrix& matrix) {
    double real[16], imag[16];
    for (int i = 0; i < 16; ++i) {
        real[i] = matrix[i].real();
        imag[i] = matrix[i].imag();
    }
    double* a = reinterpret_cast<double*>(runs[0]);
    double* b = reinterpret_cast<double*>(runs[1]);
    double* c = reinterpret_cast<double*>(runs[2]);
    double* d = reinterpret_cast<double*>(runs[3]);
    for (std::int64_t i = 0; i < 2 * length; i += 2) {
        const double ar = a[i], ai = a[i + 1], br = b[i], bi = b[i + 1], cr = c[i], ci = c[i + 1], dr = d[i], di = d[i + 1];
        a[i] = real[0] * ar - imag[0] * ai + real[1] * br - imag[1] * bi + real[2] * cr - imag[2] * ci + real[3] * dr - imag[3] * di;
        a[i + 1] = real[0] * ai + imag[0] * ar + real[1] * bi + imag[1] * br + real[2] * ci + imag[2] * cr + real[3] * di + imag[3] * dr;
        b[i] = real[4] * ar - imag[4] * ai + real[5] * br - imag[5] * bi + real[6] * cr - imag[6] * ci + real[7] * dr - imag[7] * di;
        b[i + 1] = real[4] * ai + imag[4] * ar + real[5] * bi + imag[5] * br + real[6] * ci + imag[6] * cr + real[7] * di + imag[7] * dr;
        c[i] = real[8] * ar - imag[8] * ai + real[9] * br - imag[9] * bi + real[10] * cr - imag[10] * ci + real[11] * dr - imag[11] * di;
        c[i + 1] = real[8] * ai + imag[8] * ar + real[9] * bi + imag[9] * br + real[10] * ci + imag[10] * cr + real[11] * di + imag[11] * dr;
        d[i] = real[12] * ar - imag[12] * ai + real[13] * br - imag[13] * bi + real[14] * cr - imag[14] * ci + real[15] * dr - imag[15] * di;
        d[i + 1] = real[12] * ai + imag[12] * ar + real[13] * bi + imag[13] * br + real[14] * ci + imag[14] * cr + real[15] * di + imag[15] * dr;
    }
}

// A gate on two bits, high > low. The rows of the matrix are numbered by 2 * (value of the high bit) + (value of the low bit).
struct TwoBitGate {
    int high, low;
    Matrix matrix;
    std::array<Complex, 4> exchange;                 // the block between 01 and 10, for a gate that conserves the number of ones
    Complex both;                                    // the phase of 11 relative to 00
};

struct PauliString {
    std::uint64_t flip, sign;                        // bits that are flipped (X, Y), and bits that give a sign (Y, Z)
    Complex phase;                                   // i for every Y
};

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
            for (int high_ones = std::max(0, ones - low_bits_); high_ones <= std::min(ones, high_bits); ++high_ones) add_high_parts(high_bits, high_ones);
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

    std::int64_t size() const { return size_; }

    std::int64_t index(std::uint64_t configuration) const {
        const std::uint64_t high = configuration >> low_bits_, low = configuration & (rank_.size() - 1);
        const std::int64_t block = find_block(high);
        if (block < 0 || (conserving() && ones_in(low) != kind_of(high))) return -1;
        return start_[block] + rank_[low];
    }

    // psi <- gates psi. For qubits (first, second), the rows of a matrix are numbered by 2 * (value of first) + (value of second).
    void apply(Amplitudes& amplitudes, const std::vector<std::pair<int, int>>& pairs, const Matrices& matrices, int threads) const {
        Complex* psi = checked(amplitudes);
        const std::vector<TwoBitGate> gates = read_gates(pairs, matrices);
        py::gil_scoped_release release;
        if (size_ < SMALLEST_PARALLEL_SIZE) threads = 1;
        for (std::size_t start = 0, end; start < gates.size(); start = end) {
            end = start + 1;
            if (gates[start].high < low_bits_) {     // a run of gates inside the blocks: finish one block after the other
                while (end < gates.size() && gates[end].high < low_bits_) ++end;
                apply_inside_blocks(psi, gates, start, end, threads);
            } else if (gates[start].low < low_bits_) {
                apply_between_two_blocks(psi, gates[start], threads);
            } else {
                apply_to_whole_blocks(psi, gates[start], threads);
            }
        }
    }

    // <psi| string |psi> for every string
    std::vector<double> expectation_values(const Amplitudes& amplitudes, const std::vector<std::uint64_t>& flips,
                                           const std::vector<std::uint64_t>& signs, int threads) const {
        const Complex* psi = checked(amplitudes);
        const std::vector<PauliString> strings = read_strings(flips, signs);
        std::vector<double> total(strings.size(), 0.0);
        py::gil_scoped_release release;
        std::vector<double> partial(strings.size() * number_of_tasks(), 0.0);
        for_blocks(threads, [&](std::size_t block, std::size_t task) {
            for (std::size_t k = 0; k < strings.size(); ++k) {
                Complex sum = 0;
                for_partners(strings[k], block, [&](std::int64_t index, std::int64_t partner, double sign) {
                    sum += sign * times(std::conj(psi[index]), psi[partner]);
                });
                partial[task * strings.size() + k] += times(sum, strings[k].phase).real();
            }
        });
        for (std::size_t i = 0; i < partial.size(); ++i) total[i % strings.size()] += partial[i];
        return total;
    }

    // sum of coefficient * string |psi>
    Amplitudes apply_strings(const Amplitudes& amplitudes, const std::vector<std::uint64_t>& flips, const std::vector<std::uint64_t>& signs,
                             const std::vector<double>& coefficients, int threads) const {
        const Complex* psi = checked(amplitudes);
        const std::vector<PauliString> strings = read_strings(flips, signs);
        Amplitudes result(static_cast<py::ssize_t>(size_));
        Complex* out = result.mutable_data();
        py::gil_scoped_release release;
        for_blocks(threads, [&](std::size_t block, std::size_t) {
            std::fill_n(out + start_[block], members_of(block).size(), Complex(0));
            for (std::size_t k = 0; k < strings.size(); ++k)
                for_partners(strings[k], block, [&](std::int64_t index, std::int64_t partner, double sign) {
                    out[index] += times(sign * coefficients[k] * strings[k].phase, psi[partner]);
                });
        });
        return result;
    }

    // <bra| M |ket> = sum over a, b of M[a][b] T[a][b] for every matrix M on the pair of qubits; this is T
    Matrices transition_matrix(const Amplitudes& bra, const Amplitudes& ket, int first, int second, int threads) const {
        const Complex *left = checked(bra), *right = checked(ket);
        check_pair(first, second);
        Matrix total{};
        {
            py::gil_scoped_release release;
            std::vector<Matrix> partial(number_of_tasks(), Matrix{});
            const std::uint64_t bit[2] = {std::uint64_t{1} << second, std::uint64_t{1} << first};
            for_blocks(threads, [&](std::size_t block, std::size_t task) {
                const auto& members = members_of(block);
                for (std::size_t r = 0; r < members.size(); ++r) {
                    const std::uint64_t configuration = (high_[block] << low_bits_) | members[r];
                    const int b = ((configuration & bit[1]) ? 2 : 0) + ((configuration & bit[0]) ? 1 : 0);
                    const std::uint64_t environment = configuration & ~(bit[0] | bit[1]);
                    for (int a = 0; a < 4; ++a) {
                        const std::int64_t other = index(environment | ((a & 2) ? bit[1] : 0) | ((a & 1) ? bit[0] : 0));
                        if (other >= 0) partial[task][4 * a + b] += times(std::conj(left[other]), right[start_[block] + static_cast<std::int64_t>(r)]);
                    }
                }
            });
            for (const Matrix& part : partial)
                for (int i = 0; i < 16; ++i) total[i] += part[i];
        }
        Matrices result({4, 4});
        std::copy(total.begin(), total.end(), result.mutable_data());
        return result;
    }

private:
    int qubits_, ones_, low_bits_;
    std::int64_t size_ = 0;
    std::vector<std::vector<std::uint32_t>> low_parts_;   // by the number of ones, or all of them in one list
    std::vector<std::uint32_t> rank_;                     // position of a low part in its list
    std::vector<std::uint64_t> high_;                     // the high part of every block, in increasing order
    std::vector<std::int64_t> start_;                     // where every block starts
    std::vector<std::int64_t> block_of_;                  // the block of a high part, -1 if there is none; empty if the table would be too large

    std::int64_t find_block(std::uint64_t high) const {
        if (!block_of_.empty()) return high < block_of_.size() ? block_of_[high] : -1;
        const auto found = std::lower_bound(high_.begin(), high_.end(), high);
        return found != high_.end() && *found == high ? found - high_.begin() : -1;
    }

    // All numbers of `bits` bits with the given number of ones
    void add_high_parts(int bits, int ones) {
        if (ones == 0) {
            high_.push_back(0);
            return;
        }
        std::vector<int> places(ones);
        std::iota(places.begin(), places.end(), 0);
        while (true) {
            std::uint64_t high = 0;
            for (const int place : places) high |= std::uint64_t{1} << place;
            high_.push_back(high);
            int moving = 0;                          // the lowest one that can move up; those below it start again
            while (moving + 1 < ones && places[moving] + 1 == places[moving + 1]) places[moving] = moving, ++moving;
            if (++places[moving] >= bits) return;
        }
    }

    bool conserving() const { return ones_ >= 0; }
    const std::vector<std::uint32_t>& members_of(std::size_t block) const { return low_parts_[kind_of(high_[block])]; }
    int kind_of(std::uint64_t high) const { return conserving() ? ones_ - ones_in(high) : 0; }      // the number of ones in the low part

    template <class Array>
    auto checked(Array& amplitudes) const -> decltype(amplitudes.data()) {
        if (amplitudes.ndim() != 1 || amplitudes.shape(0) != size_) throw std::invalid_argument("the state does not belong to this basis");
        return amplitudes.data();
    }
    Complex* checked(Amplitudes& amplitudes) const {
        checked(static_cast<const Amplitudes&>(amplitudes));
        return amplitudes.mutable_data();
    }
    void check_pair(int first, int second) const {
        if (first == second || std::min(first, second) < 0 || std::max(first, second) >= qubits_) throw std::invalid_argument("no such pair of qubits");
    }

    std::vector<TwoBitGate> read_gates(const std::vector<std::pair<int, int>>& pairs, const Matrices& matrices) const {
        if (matrices.ndim() != 3 || matrices.shape(0) != static_cast<py::ssize_t>(pairs.size()) || matrices.shape(1) != 4 || matrices.shape(2) != 4)
            throw std::invalid_argument("one 4 x 4 matrix is needed for every pair of qubits");
        std::vector<TwoBitGate> gates(pairs.size());
        for (std::size_t g = 0; g < gates.size(); ++g) {
            const auto [first, second] = pairs[g];
            check_pair(first, second);
            const Complex* given = matrices.data() + 16 * g;
            static constexpr int EXCHANGED[4] = {0, 2, 1, 3};
            TwoBitGate& gate = gates[g];
            gate.high = std::max(first, second);
            gate.low = std::min(first, second);
            for (int row = 0; row < 4; ++row)
                for (int column = 0; column < 4; ++column)
                    gate.matrix[4 * row + column] = first > second ? given[4 * row + column] : given[4 * EXCHANGED[row] + EXCHANGED[column]];
            if (conserving()) {                      // the phase of 00 is taken out, because a common phase changes nothing
                const Complex phase = std::conj(gate.matrix[0]);
                gate.exchange = {times(phase, gate.matrix[5]), times(phase, gate.matrix[6]), times(phase, gate.matrix[9]), times(phase, gate.matrix[10])};
                gate.both = times(phase, gate.matrix[15]);
                if (std::abs(gate.both - 1.0) < 1e-15) gate.both = 1;
            }
        }
        return gates;
    }

    static std::vector<PauliString> read_strings(const std::vector<std::uint64_t>& flips, const std::vector<std::uint64_t>& signs) {
        static const Complex POWERS_OF_I[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
        if (flips.size() != signs.size()) throw std::invalid_argument("every string needs both masks");
        std::vector<PauliString> strings(flips.size());
        for (std::size_t k = 0; k < strings.size(); ++k) strings[k] = {flips[k], signs[k], POWERS_OF_I[ones_in(flips[k] & signs[k]) % 4]};
        return strings;
    }

    std::size_t blocks_per_task() const { return std::max<std::size_t>(16, (high_.size() + MOST_TASKS - 1) / MOST_TASKS); }
    std::size_t number_of_tasks() const { return (high_.size() + blocks_per_task() - 1) / blocks_per_task(); }

    // work(block, task) for every block
    template <class Work>
    void for_blocks(int threads, Work work) const {
        if (size_ < SMALLEST_PARALLEL_SIZE) threads = 1;
        in_parallel(number_of_tasks(), threads, [&](std::size_t task) {
            for (std::size_t block = task * blocks_per_task(); block < std::min(high_.size(), (task + 1) * blocks_per_task()); ++block) work(block, task);
        });
    }

    // work(index, partner, sign) for every configuration of a block and the one that the string turns into it
    template <class Work>
    void for_partners(const PauliString& string, std::size_t block, Work work) const {
        const std::uint64_t flip_low = string.flip & (rank_.size() - 1), partner_high = high_[block] ^ (string.flip >> low_bits_);
        const std::int64_t partner_block = find_block(partner_high);
        if (partner_block < 0) return;
        const int partner_kind = kind_of(partner_high);
        const std::uint64_t sign_low = string.sign & (rank_.size() - 1);
        const int parity = ones_in(partner_high & (string.sign >> low_bits_));
        const auto& members = members_of(block);
        for (std::size_t r = 0; r < members.size(); ++r) {
            const std::uint64_t partner_low = members[r] ^ flip_low;
            if (conserving() && ones_in(partner_low) != partner_kind) continue;
            work(start_[block] + static_cast<std::int64_t>(r), start_[partner_block] + rank_[partner_low],
                 (parity + ones_in(partner_low & sign_low)) % 2 ? -1.0 : 1.0);
        }
    }

    using Pairs = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

    // Positions inside a block of the (01, 10) partners and of 11, for every number of ones in the low part
    struct Lists {
        std::vector<Pairs> partners;
        std::vector<std::vector<std::uint32_t>> both;
    };

    Lists lists_inside_blocks(const TwoBitGate& gate) const {
        const std::uint32_t high = 1u << gate.high, low = 1u << gate.low;
        Lists lists{std::vector<Pairs>(low_parts_.size()), std::vector<std::vector<std::uint32_t>>(low_parts_.size())};
        for (std::size_t kind = 0; kind < low_parts_.size(); ++kind)
            for (const std::uint32_t part : low_parts_[kind]) {
                if ((part & low) && !(part & high)) lists.partners[kind].push_back({rank_[part], rank_[part ^ low ^ high]});
                if ((part & low) && (part & high)) lists.both[kind].push_back(rank_[part]);
            }
        return lists;
    }

    void apply_inside_blocks(Complex* psi, const std::vector<TwoBitGate>& gates, std::size_t start, std::size_t end, int threads) const {
        if (!conserving()) {
            for_blocks(threads, [&](std::size_t block, std::size_t) {
                for (std::size_t g = start; g < end; ++g) {
                    const std::int64_t high = std::int64_t{1} << gates[g].high, low = std::int64_t{1} << gates[g].low;
                    for (std::int64_t a = 0; a < (std::int64_t{1} << low_bits_); a += 2 * high)
                        for (std::int64_t b = a; b < a + high; b += 2 * low) {
                            Complex* p = psi + start_[block] + b;
                            mix_runs({p, p + low, p + high, p + high + low}, low, gates[g].matrix);
                        }
                }
            });
            return;
        }
        std::map<std::pair<int, int>, Lists> known;
        std::vector<const Lists*> lists(end - start);
        for (std::size_t g = start; g < end; ++g) {
            const auto found = known.find({gates[g].high, gates[g].low});
            lists[g - start] = found != known.end() ? &found->second
                                                    : &known.emplace(std::pair(gates[g].high, gates[g].low), lists_inside_blocks(gates[g])).first->second;
        }
        for_blocks(threads, [&](std::size_t block, std::size_t) {
            Complex* p = psi + start_[block];
            const int kind = kind_of(high_[block]);
            for (std::size_t g = start; g < end; ++g) {
                const auto& u = gates[g].exchange;
                for (const auto& [i, j] : lists[g - start]->partners[kind]) {
                    const Complex a = p[i], b = p[j];
                    p[i] = times(u[0], a) + times(u[1], b);
                    p[j] = times(u[2], a) + times(u[3], b);
                }
                if (gates[g].both != 1.0)
                    for (const std::uint32_t i : lists[g - start]->both[kind]) p[i] = times(gates[g].both, p[i]);
            }
        });
    }

    void apply_between_two_blocks(Complex* psi, const TwoBitGate& gate, int threads) const {
        const std::uint64_t high = std::uint64_t{1} << (gate.high - low_bits_);
        const std::uint32_t low = 1u << gate.low;
        if (!conserving()) {
            for_blocks(threads, [&](std::size_t block, std::size_t) {
                if (high_[block] & high) return;
                Complex *p = psi + start_[block], *q = psi + start_[find_block(high_[block] | high)];
                for (std::int64_t b = 0; b < (std::int64_t{1} << low_bits_); b += 2 * std::int64_t{low})
                    mix_runs({p + b, p + b + low, q + b, q + b + low}, low, gate.matrix);
            });
            return;
        }
        std::vector<Pairs> partners(low_parts_.size());                    // 01 in the block without the high bit, 10 in the one with it
        std::vector<std::vector<std::uint32_t>> both(low_parts_.size());   // 11, by the number of ones of the block with the high bit
        for (std::size_t kind = 0; kind < low_parts_.size(); ++kind)
            for (const std::uint32_t part : low_parts_[kind])
                if (part & low) {
                    partners[kind].push_back({rank_[part], rank_[part ^ low]});
                    if (gate.both != 1.0) both[kind].push_back(rank_[part]);
                }
        for_blocks(threads, [&](std::size_t block, std::size_t) {
            if (!(high_[block] & high)) return;
            Complex* q = psi + start_[block];
            const std::int64_t partner = find_block(high_[block] ^ high);
            if (partner >= 0) {
                Complex* p = psi + start_[partner];
                const auto& u = gate.exchange;
                for (const auto& [i, j] : partners[kind_of(high_[partner])]) {
                    const Complex a = p[i], b = q[j];
                    p[i] = times(u[0], a) + times(u[1], b);
                    q[j] = times(u[2], a) + times(u[3], b);
                }
            }
            for (const std::uint32_t i : both[kind_of(high_[block])]) q[i] = times(gate.both, q[i]);
        });
    }

    void apply_to_whole_blocks(Complex* psi, const TwoBitGate& gate, int threads) const {
        const std::uint64_t high = std::uint64_t{1} << (gate.high - low_bits_), low = std::uint64_t{1} << (gate.low - low_bits_);
        for_blocks(threads, [&](std::size_t block, std::size_t) {
            const std::uint64_t part = high_[block];
            Complex* p = psi + start_[block];
            if (!conserving()) {
                if (!(part & (high | low)))
                    mix_runs({p, psi + start_[find_block(part | low)], psi + start_[find_block(part | high)], psi + start_[find_block(part | high | low)]},
                             std::int64_t{1} << low_bits_, gate.matrix);
            } else if ((part & low) && (part & high)) {
                if (gate.both != 1.0)
                    for (std::size_t i = 0; i < members_of(block).size(); ++i) p[i] = times(gate.both, p[i]);
            } else if (part & low) {
                rotate_runs(p, psi + start_[find_block(part ^ low ^ high)], static_cast<std::int64_t>(members_of(block).size()), gate.exchange.data());
            }
        });
    }
};

}  // namespace

PYBIND11_MODULE(_state_vector, module) {
    module.doc() = "Complete quantum states of a small number of qubits";
    py::class_<Basis>(module, "Basis")
        .def(py::init<int, int>())
        .def_property_readonly("size", &Basis::size)
        .def("index", &Basis::index)
        .def("apply", &Basis::apply)
        .def("expectation_values", &Basis::expectation_values)
        .def("apply_strings", &Basis::apply_strings)
        .def("transition_matrix", &Basis::transition_matrix);
}
