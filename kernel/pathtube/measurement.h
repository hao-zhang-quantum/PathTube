// Expectation values of Pauli strings, and strings applied to a state.
#pragma once

#include <map>

#include "basis.h"

namespace pathtube {

struct PauliString {
    std::uint64_t flip, sign;                        // bits that are flipped (X, Y), and bits that give a sign (Y, Z)
    Complex phase;                                   // i for every Y
};

inline std::vector<PauliString> read_strings(const std::vector<std::uint64_t>& flips, const std::vector<std::uint64_t>& signs) {
    static const Complex POWERS_OF_I[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    if (flips.size() != signs.size()) throw std::invalid_argument("every string needs both masks");
    std::vector<PauliString> strings(flips.size());
    for (std::size_t k = 0; k < strings.size(); ++k) strings[k] = {flips[k], signs[k], POWERS_OF_I[ones_in(flips[k] & signs[k]) % 4]};
    return strings;
}

PATHTUBE_VECTORIZED static void add_probabilities(const double* psi, std::size_t size, double sign, double* PATHTUBE_RESTRICT total) {
    for (std::size_t i = 0; i < size; ++i) total[i] += sign * (psi[2 * i] * psi[2 * i] + psi[2 * i + 1] * psi[2 * i + 1]);
}

// total += sign * conj(bra) * ket for amplitudes that lie next to each other
PATHTUBE_VECTORIZED static void add_products(const double* bra, const double* ket, std::size_t size, double sign, double* PATHTUBE_RESTRICT real,
                                             double* PATHTUBE_RESTRICT imag) {
    for (std::size_t i = 0; i < size; ++i) {
        real[i] += sign * (bra[2 * i] * ket[2 * i] + bra[2 * i + 1] * ket[2 * i + 1]);
        imag[i] += sign * (bra[2 * i] * ket[2 * i + 1] - bra[2 * i + 1] * ket[2 * i]);
    }
}

// Adds the second half of the values to the first half, or subtracts it
PATHTUBE_VECTORIZED static void fold(const double* first, const double* second, std::size_t half, double sign, double* PATHTUBE_RESTRICT to) {
    for (std::size_t i = 0; i < half; ++i) to[i] = first[i] + sign * second[i];
}
PATHTUBE_VECTORIZED static void fold_in_place(double* PATHTUBE_RESTRICT first, const double* PATHTUBE_RESTRICT second, std::size_t half,
                                              double sign) {
    for (std::size_t i = 0; i < half; ++i) first[i] += sign * second[i];
}

// The sum of values[low] with a minus sign if `low` and `sign` have an odd number of ones in common
inline double signed_sum(const std::vector<double>& values, std::uint64_t sign, std::vector<double>& work) {
    std::size_t half = values.size() / 2;
    work.resize(half);
    fold(values.data(), values.data() + half, half, sign & half ? -1 : 1, work.data());
    while (half /= 2) fold_in_place(work.data(), work.data() + half, half, sign & half ? -1 : 1);
    return work[0];
}

// Strings that flip the same qubits share the products conj(psi[configuration]) psi[flipped configuration]. These are added up over the blocks,
// and the signs of the qubits in the low part are taken into account at the end. Every pair of configurations is visited once.
class FlippedPairs {
public:
    FlippedPairs(const Basis& basis, std::uint64_t flip, const std::vector<PauliString>& strings, const std::vector<std::size_t>& members)
        : basis_(basis), low_flip_(basis.low_part(flip)), high_flip_(flip >> basis.low_bits()), strings_(strings) {
        for (const std::size_t k : members) by_high_sign_[strings[k].sign >> basis.low_bits()].push_back(k);
        const std::uint64_t leading = high_flip_ ? high_flip_ : low_flip_;
        for (top_ = 1; leading >> 1 >= top_;) top_ <<= 1;
        first_.push_back(0);
        for (const auto& part : basis.low_parts()) first_.push_back(first_.back() + part.size());
        if (basis.conserving() && flip) {            // which low parts have a partner, by the number of their ones
            partners_.resize(basis.low_parts().size());
            const int gained = ones_in(high_flip_);
            for (std::size_t kind = 0; kind < partners_.size(); ++kind)
                for (const std::uint32_t low : basis.low_parts()[kind]) {
                    if (!high_flip_ && (low & top_)) continue;
                    const std::uint32_t other = low ^ static_cast<std::uint32_t>(low_flip_);
                    const int ones = ones_in(other);
                    if (std::abs(ones - static_cast<int>(kind)) <= gained) partners_[kind].push_back({basis.rank(low), basis.rank(other), ones});
                }
        }
    }

    // Adds what the blocks give to values[k] for every string k of this kind
    void measure(const Complex* psi, std::size_t begin, std::size_t end, double* values) const {
        const std::size_t size = first_.back();
        const bool flips = low_flip_ || high_flip_;
        std::vector<std::vector<double>> real(by_high_sign_.size(), std::vector<double>(size, 0.0)), imag;
        if (flips) imag = real;
        for (std::size_t block = begin; block < end; ++block) {
            const std::uint64_t high = basis_.high(block);
            if (high_flip_ && (high & top_)) continue;
            const std::int64_t partner = high_flip_ ? basis_.find_block(high ^ high_flip_) : static_cast<std::int64_t>(block);
            if (partner < 0) continue;
            const double* bra = reinterpret_cast<const double*>(psi + basis_.start(block));
            const double* ket = reinterpret_cast<const double*>(psi + basis_.start(partner));
            const int kind = basis_.kind_of(high), partner_kind = basis_.kind_of(high ^ high_flip_);
            std::size_t group = 0;
            for (const auto& [high_sign, members] : by_high_sign_) {
                const double sign = ones_in(high & high_sign) % 2 ? -1.0 : 1.0;
                double *re = real[group].data() + first_[kind], *im = flips ? imag[group].data() + first_[kind] : nullptr;
                if (!flips) add_probabilities(bra, basis_.members_of(block).size(), sign, re);
                else if (basis_.conserving()) add_listed(bra, ket, kind, partner_kind, sign, re, im);
                else add_runs(bra, ket, size, sign, re, im);
                ++group;
            }
        }
        std::vector<double> ordered(size), work;
        std::size_t group = 0;
        for (const auto& [high_sign, members] : by_high_sign_) {
            for (const bool imaginary : {false, true}) {
                if (imaginary && !flips) continue;
                const std::vector<double>& total = imaginary ? imag[group] : real[group];
                for (std::size_t kind = 0; kind < basis_.low_parts().size(); ++kind)
                    for (std::size_t r = 0; r < basis_.low_parts()[kind].size(); ++r) ordered[basis_.low_parts()[kind][r]] = total[first_[kind] + r];
                for (const std::size_t k : members) {
                    const PauliString& string = strings_[k];
                    const double sum = signed_sum(ordered, basis_.low_part(string.sign), work);
                    const double factor = imaginary ? -string.phase.imag() : string.phase.real();
                    values[k] += !flips ? sum : (ones_in(string.flip & string.sign) % 2 ? -2 : 2) * factor * sum;
                }
            }
            ++group;
        }
    }

private:
    struct Partner {
        std::uint32_t place, other;
        int ones;                                    // of the other low part
    };
    const Basis& basis_;
    std::uint64_t low_flip_, high_flip_, top_ = 1;   // of two partners, the one without the bit `top` is visited
    const std::vector<PauliString>& strings_;
    std::map<std::uint64_t, std::vector<std::size_t>> by_high_sign_;
    std::vector<std::size_t> first_;                 // where the low parts with a given number of ones start in the sums
    std::vector<std::vector<Partner>> partners_;

    void add_listed(const double* bra, const double* ket, int kind, int partner_kind, double sign, double* real, double* imag) const {
        for (const Partner& p : partners_[kind]) {
            if (p.ones != partner_kind) continue;
            const double a = bra[2 * p.place], b = bra[2 * p.place + 1], c = ket[2 * p.other], d = ket[2 * p.other + 1];
            real[p.place] += sign * (a * c + b * d);
            imag[p.place] += sign * (a * d - b * c);
        }
    }

    void add_runs(const double* bra, const double* ket, std::size_t size, double sign, double* real, double* imag) const {
        const std::size_t run = low_flip_ ? static_cast<std::size_t>(low_flip_ & (~low_flip_ + 1)) : size;
        for (std::size_t low = 0; low < size; low += run)
            if (high_flip_ || !(low & top_)) add_products(bra + 2 * low, ket + 2 * (low ^ low_flip_), run, sign, real + low, imag + low);
    }
};

// <psi| string |psi> for every string
class Measurement {
public:
    Measurement(const Basis& basis, std::vector<PauliString> strings) : basis_(basis), strings_(std::move(strings)) {
        std::map<std::uint64_t, std::vector<std::size_t>> by_flip;
        for (std::size_t k = 0; k < strings_.size(); ++k)
            if (!basis.conserving() || ones_in(strings_[k].flip) % 2 == 0) by_flip[strings_[k].flip].push_back(k);     // the others give zero
        for (const auto& [flip, members] : by_flip) groups_.emplace_back(basis, flip, strings_, members);
    }

    void operator()(const Complex* psi, int threads, double* values) const {
        // The signs of the low parts are added up once for every task, so a task needs many amplitudes.
        const std::size_t blocks = basis_.blocks(), most = static_cast<std::size_t>(basis_.size()) / AMPLITUDES_PER_TASK;
        const std::size_t tasks = std::max<std::size_t>(1, std::min(basis_.number_of_tasks(), most));
        std::vector<double> partial(strings_.size() * tasks, 0.0);
        in_parallel(tasks, basis_.threads_for_all(threads), [&](std::size_t task) {
            for (const FlippedPairs& group : groups_)
                group.measure(psi, blocks * task / tasks, blocks * (task + 1) / tasks, partial.data() + task * strings_.size());
        });
        std::fill_n(values, strings_.size(), 0.0);
        for (std::size_t i = 0; i < partial.size(); ++i) values[i % strings_.size()] += partial[i];
    }

    std::size_t size() const { return strings_.size(); }

private:
    static constexpr std::size_t AMPLITUDES_PER_TASK = std::size_t{1} << 16;
    const Basis& basis_;
    std::vector<PauliString> strings_;
    std::vector<FlippedPairs> groups_;
};

}  // namespace pathtube
