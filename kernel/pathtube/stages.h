// The division of an evolution into stages, and what a stage does.
//
// One gate after the other would load the state from the memory again and again. So the gates are collected into stages. A stage changes only a
// few qubits, the active ones. The state is cut into chunks that fit into the cache: tables with all settings of the active qubits as rows, and
// settings of other qubits as columns. A chunk is copied into the cache, goes through all gates of the stage, and is copied back. Every gate
// then acts on whole runs of numbers. Diagonal gates that follow each other become one phase for every row.
#pragma once

#include <iterator>
#include <utility>

#include "gates.h"

namespace pathtube {

constexpr int MOST_ACTIVE = 10, MOST_ACTIVE_CONSERVING = 12, WINDOW = 5;       // chosen so that a chunk fits into the second cache
constexpr std::size_t MOST_GATES = 256;              // in a stage, because its diagonal gates may need a phase for every row each

// ---- the inner loops: real and imaginary parts are stored apart, and rows are runs of numbers -----------------------------------------------

// (a, b) <- matrix (a, b)
PATHTUBE_VECTORIZED static void mix_two(double* PATHTUBE_RESTRICT ar, double* PATHTUBE_RESTRICT ai, double* PATHTUBE_RESTRICT br,
                                        double* PATHTUBE_RESTRICT bi, std::size_t length, const Complex* matrix) {
    const double aar = matrix[0].real(), aai = matrix[0].imag(), abr = matrix[1].real(), abi = matrix[1].imag();
    const double bar = matrix[2].real(), bai = matrix[2].imag(), bbr = matrix[3].real(), bbi = matrix[3].imag();
    for (std::size_t i = 0; i < length; ++i) {
        const double a = ar[i], b = ai[i], c = br[i], d = bi[i];
        ar[i] = aar * a - aai * b + abr * c - abi * d;
        ai[i] = aar * b + aai * a + abr * d + abi * c;
        br[i] = bar * a - bai * b + bbr * c - bbi * d;
        bi[i] = bar * b + bai * a + bbr * d + bbi * c;
    }
}

PATHTUBE_VECTORIZED static void mix_four(double* PATHTUBE_RESTRICT ar, double* PATHTUBE_RESTRICT ai, double* PATHTUBE_RESTRICT br,
                                         double* PATHTUBE_RESTRICT bi, double* PATHTUBE_RESTRICT cr, double* PATHTUBE_RESTRICT ci,
                                         double* PATHTUBE_RESTRICT dr, double* PATHTUBE_RESTRICT di, std::size_t length, const Matrix& matrix) {
    double r[16], m[16];
    for (int k = 0; k < 16; ++k) {
        r[k] = matrix[k].real();
        m[k] = matrix[k].imag();
    }
    for (std::size_t i = 0; i < length; ++i) {
        const double a = ar[i], b = ai[i], c = br[i], d = bi[i], e = cr[i], f = ci[i], g = dr[i], h = di[i];
        ar[i] = r[0] * a - m[0] * b + r[1] * c - m[1] * d + r[2] * e - m[2] * f + r[3] * g - m[3] * h;
        ai[i] = r[0] * b + m[0] * a + r[1] * d + m[1] * c + r[2] * f + m[2] * e + r[3] * h + m[3] * g;
        br[i] = r[4] * a - m[4] * b + r[5] * c - m[5] * d + r[6] * e - m[6] * f + r[7] * g - m[7] * h;
        bi[i] = r[4] * b + m[4] * a + r[5] * d + m[5] * c + r[6] * f + m[6] * e + r[7] * h + m[7] * g;
        cr[i] = r[8] * a - m[8] * b + r[9] * c - m[9] * d + r[10] * e - m[10] * f + r[11] * g - m[11] * h;
        ci[i] = r[8] * b + m[8] * a + r[9] * d + m[9] * c + r[10] * f + m[10] * e + r[11] * h + m[11] * g;
        dr[i] = r[12] * a - m[12] * b + r[13] * c - m[13] * d + r[14] * e - m[14] * f + r[15] * g - m[15] * h;
        di[i] = r[12] * b + m[12] * a + r[13] * d + m[13] * c + r[14] * f + m[14] * e + r[15] * h + m[15] * g;
    }
}

PATHTUBE_VECTORIZED static void turn(double* PATHTUBE_RESTRICT real, double* PATHTUBE_RESTRICT imag, std::size_t length, double re, double im) {
    for (std::size_t i = 0; i < length; ++i) {
        const double a = real[i], b = imag[i];
        real[i] = re * a - im * b;
        imag[i] = re * b + im * a;
    }
}

PATHTUBE_VECTORIZED static void separate(const double* PATHTUBE_RESTRICT from, std::size_t length, double* PATHTUBE_RESTRICT real,
                                         double* PATHTUBE_RESTRICT imag) {
    for (std::size_t i = 0; i < length; ++i) real[i] = from[2 * i], imag[i] = from[2 * i + 1];
}

PATHTUBE_VECTORIZED static void join(const double* PATHTUBE_RESTRICT real, const double* PATHTUBE_RESTRICT imag, std::size_t length,
                                     double* PATHTUBE_RESTRICT to) {
    for (std::size_t i = 0; i < length; ++i) to[2 * i] = real[i], to[2 * i + 1] = imag[i];
}

// ---- which gates belong to which stage ------------------------------------------------------------------------------------------------------

struct Step {                                        // what a stage does with the rows of a chunk; the bits are those of the row
    Gate::Kind kind;
    int high, low;
    Matrix matrix;
    std::vector<Complex> phases;                     // for diagonal gates: one for every setting of the active qubits
};

struct Stage {
    std::uint64_t active;
    std::vector<Step> steps;
};

struct Part {                                        // the gates of a stage, by their numbers
    std::uint64_t active;
    std::vector<std::uint32_t> gates;
};

// The gates that can be brought forward if only the active qubits may change. A gate that has to wait makes all later gates on its qubits wait,
// unless both are diagonal.
inline std::vector<std::uint32_t> gates_on(std::uint64_t active, const std::vector<Gate>& gates, const std::vector<std::uint32_t>& remaining) {
    std::vector<std::uint32_t> taken;
    std::uint64_t closed = 0, closed_unless_diagonal = 0;
    for (const std::uint32_t g : remaining) {
        const std::uint64_t mask = gates[g].mask();
        const bool diagonal = gates[g].kind == Gate::DIAGONAL;
        if ((mask & ~active) || (mask & closed) || (!diagonal && (mask & closed_unless_diagonal))) {
            (diagonal ? closed_unless_diagonal : closed) |= mask;
            if (!(active & ~closed)) break;
        } else {
            taken.push_back(g);
        }
    }
    return taken;
}

// Sets of qubits that are linked by many gates, one that grows from every qubit
inline std::vector<std::uint64_t> linked_sets(int qubits, int size, const std::vector<Gate>& gates) {
    std::vector<std::vector<int>> links(qubits, std::vector<int>(qubits, 0));
    for (const Gate& gate : gates)
        if (gate.low >= 0) links[gate.high][gate.low] = links[gate.low][gate.high] = 1;
    std::vector<std::uint64_t> sets;
    for (int first = 0; first < qubits; ++first) {
        std::uint64_t set = std::uint64_t{1} << first;
        std::vector<int> count = links[first];
        for (int members = 1; members < size; ++members) {
            int best = -1;
            for (int q = 0; q < qubits; ++q)
                if (!(set >> q & 1) && (best < 0 || count[q] > count[best])) best = q;
            set |= std::uint64_t{1} << best;
            for (int q = 0; q < qubits; ++q) count[q] += links[best][q];
        }
        if (std::find(sets.begin(), sets.end(), set) == sets.end()) sets.push_back(set);
    }
    return sets;
}

inline std::vector<Part> divide(int qubits, int size, const std::vector<Gate>& gates) {
    static constexpr double WORK[] = {0.5, 1, 2, 2, 4};              // of a gate, by its kind
    std::vector<std::uint32_t> remaining(gates.size());
    std::iota(remaining.begin(), remaining.end(), 0u);
    std::vector<Part> parts;
    if (gates.empty()) return parts;
    if (size == qubits) {
        for (std::size_t begin = 0; begin < remaining.size(); begin += MOST_GATES)
            parts.push_back({(std::uint64_t{1} << (qubits - 1) << 1) - 1,
                             {remaining.begin() + begin, remaining.begin() + std::min(begin + MOST_GATES, remaining.size())}});
        return parts;
    }
    const std::vector<std::uint64_t> sets = linked_sets(qubits, size, gates);
    while (!remaining.empty()) {
        // One more set grows along the gates that come next, so that there is always a set that holds the first gate.
        std::uint64_t next = 0, closed = 0;
        for (const std::uint32_t g : remaining) {
            const std::uint64_t mask = gates[g].mask();
            if ((mask & closed) || ones_in(next | mask) > size) closed |= mask;
            else next |= mask;
            if (ones_in(next) == size || ones_in(closed) == qubits) break;
        }
        for (int q = qubits - 1; ones_in(next) < size; --q) next |= std::uint64_t{1} << q;
        Part best{next, gates_on(next, gates, remaining)};
        const auto work = [&](const std::vector<std::uint32_t>& taken) {
            double sum = 0;
            for (const std::uint32_t g : taken) sum += WORK[gates[g].kind];
            return sum;
        };
        double most = work(best.gates);
        for (const std::uint64_t set : sets) {
            std::vector<std::uint32_t> taken = gates_on(set, gates, remaining);
            if (const double sum = work(taken); sum > most) most = sum, best = {set, std::move(taken)};
        }
        best.gates.resize(std::min(best.gates.size(), MOST_GATES));
        std::vector<std::uint32_t> left;
        std::set_difference(remaining.begin(), remaining.end(), best.gates.begin(), best.gates.end(), std::back_inserter(left));
        remaining.swap(left);
        parts.push_back(std::move(best));
    }
    return parts;
}

// The bit of an active qubit in the number of a row
inline int bit_of(std::uint64_t active, int qubit) { return qubit < 0 ? -1 : ones_in(active & ((std::uint64_t{1} << qubit) - 1)); }

inline Stage stage_of(const Part& part, const std::vector<Gate>& gates) {
    Stage stage{part.active, {}};
    const std::size_t settings = std::size_t{1} << ones_in(part.active);
    std::vector<Complex> waiting;                    // phases that have not been applied yet, and the bits that they depend on
    std::uint64_t depends = 0;
    const auto apply_phases = [&] {
        if (depends) stage.steps.push_back({Gate::DIAGONAL, 0, 0, {}, std::move(waiting)});
        waiting = {};
        depends = 0;
    };
    for (const std::uint32_t g : part.gates) {
        const Gate& gate = gates[g];
        const int high = bit_of(part.active, gate.high), low = bit_of(part.active, gate.low);
        const std::uint64_t bits = std::uint64_t{1} << high | (low < 0 ? 0 : std::uint64_t{1} << low);
        if (gate.kind != Gate::DIAGONAL) {
            if (depends & bits) apply_phases();
            Step step{gate.kind, high, low, gate.matrix, {}};
            if (gate.kind == Gate::EXCHANGE) step.matrix = {gate.matrix[5], gate.matrix[6], gate.matrix[9], gate.matrix[10]};
            if (gate.kind == Gate::PARITY)
                step.matrix = {gate.matrix[5], gate.matrix[6], gate.matrix[9], gate.matrix[10],          // 01 and 10, then 00 and 11
                               gate.matrix[0], gate.matrix[3], gate.matrix[12], gate.matrix[15]};
            stage.steps.push_back(std::move(step));
            if (gate.kind != Gate::EXCHANGE || std::abs(gate.matrix[15] - 1.0) < NEGLIGIBLE) continue;
        }
        if (waiting.empty()) waiting.assign(settings, Complex(1));
        for (std::size_t setting = 0; setting < settings; ++setting) {
            const int first = static_cast<int>(setting >> high & 1), second = low < 0 ? 0 : static_cast<int>(setting >> low & 1);
            if (gate.kind == Gate::DIAGONAL || first + second == 2)
                waiting[setting] = times(waiting[setting], gate.matrix[low < 0 ? 3 * first : 5 * (2 * first + second)]);
        }
        depends |= bits;
    }
    apply_phases();
    return stage;
}

// Spreads the bits of a number over the places of a mask
class Deposit {
public:
    explicit Deposit(std::uint64_t mask) {
        std::vector<std::uint64_t> places;
        for (; mask; mask &= mask - 1) places.push_back(mask & (~mask + 1));
        for (std::size_t start = 0; start < places.size(); start += 8) {
            table_.emplace_back();
            table_.back()[0] = 0;
            for (std::size_t value = 1; value < 256; ++value) {
                std::size_t lowest = 0;
                while (!(value >> lowest & 1)) ++lowest;
                table_.back()[value] = table_.back()[value & (value - 1)] | (start + lowest < places.size() ? places[start + lowest] : 0);
            }
        }
    }
    std::uint64_t operator()(std::uint64_t number) const {
        std::uint64_t spread = 0;
        for (std::size_t byte = 0; byte < table_.size(); ++byte) spread |= table_[byte][number >> 8 * byte & 255];
        return spread;
    }

private:
    std::vector<std::array<std::uint64_t, 256>> table_;
};

}  // namespace pathtube
