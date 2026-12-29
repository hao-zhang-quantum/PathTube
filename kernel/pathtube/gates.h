// Gates on one or two qubits of a basis, and the products of gates that follow each other.
#pragma once

#include <array>

#include "basis.h"

namespace pathtube {

using Matrix = std::array<Complex, 16>;

constexpr double NEGLIGIBLE = 1e-15;                 // entries of a matrix that are only rounding errors
constexpr int EXCHANGED[4] = {0, 2, 1, 3};           // the number 2 * first + second if the two qubits are exchanged

// A gate on two qubits, high > low, or on the qubit `high` alone, if low = -1. The rows of the matrix are numbered by 2 * (value of the high
// qubit) + (value of the low qubit); a gate on one qubit has the matrix {m[0], m[1], m[2], m[3]}.
struct Gate {
    enum Kind { DIAGONAL, EXCHANGE, PARITY, SINGLE, GENERAL };       // EXCHANGE mixes 01 and 10 only, PARITY also 00 and 11
    Kind kind;
    int high, low;
    Matrix matrix;

    std::uint64_t mask() const { return std::uint64_t{1} << high | (low < 0 ? 0 : std::uint64_t{1} << low); }
};

// Finds the kind of a gate. In a basis with a fixed number of ones, the phase of 0 or 00 is taken out, because a common phase changes nothing.
inline Gate classified(const Basis& basis, Gate gate) {
    const int size = gate.low < 0 ? 2 : 4;
    if (basis.conserving()) {
        // The phase has the size 1, or rounding errors would double with every product.
        const double modulus = std::abs(gate.matrix[0]);
        const Complex phase = modulus > 0 ? std::conj(gate.matrix[0]) / modulus : 1;
        for (int k = 0; k < size * size; ++k) gate.matrix[k] = times(phase, gate.matrix[k]);
    }
    double outside_pairs = 0, off_diagonal = 0;
    for (int row = 0; row < size; ++row)
        for (int column = 0; column < size; ++column)
            if (row != column) (row + column == 3 ? off_diagonal : outside_pairs) += std::abs(gate.matrix[size * row + column]);
    if (off_diagonal + (basis.conserving() ? 0 : outside_pairs) < NEGLIGIBLE) gate.kind = Gate::DIAGONAL;
    else if (gate.low < 0) gate.kind = Gate::SINGLE;
    else if (basis.conserving()) gate.kind = Gate::EXCHANGE;
    else gate.kind = outside_pairs < NEGLIGIBLE ? Gate::PARITY : Gate::GENERAL;
    return gate;
}

// given[row][column] of the qubits (first, second), numbered by 2 * (value of first) + (value of second); first = second: a gate on one qubit,
// in the upper left corner
inline Gate read_gate(const Basis& basis, std::int64_t first, std::int64_t second, const Complex* given) {
    if (std::min(first, second) < 0 || std::max(first, second) >= basis.qubits()) throw std::invalid_argument("no such pair of qubits");
    Gate gate{Gate::GENERAL, static_cast<int>(std::max(first, second)), first == second ? -1 : static_cast<int>(std::min(first, second)), {}};
    double changing = 0;                             // the number of ones
    for (int row = 0; row < (first == second ? 2 : 4); ++row)
        for (int column = 0; column < (first == second ? 2 : 4); ++column)
            if (ones_in(row) != ones_in(column)) changing += std::abs(given[4 * row + column]);
    if (basis.conserving() && changing > 1e-10) throw std::invalid_argument("this gate changes the number of ones");
    if (first == second) {
        gate.matrix = {given[0], given[1], given[4], given[5]};
    } else {
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 4; ++column)
                gate.matrix[4 * row + column] = first > second ? given[4 * row + column] : given[4 * EXCHANGED[row] + EXCHANGED[column]];
    }
    return classified(basis, gate);
}

// The matrix of a gate as one on the qubits of `pair`
inline Matrix widened(const Gate& gate, const Gate& pair) {
    if (gate.low >= 0) return gate.matrix;
    Matrix wide{};
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column) {
            const bool on_high = gate.high == pair.high;
            if (on_high ? (row & 1) == (column & 1) : row >> 1 == column >> 1)
                wide[4 * row + column] = on_high ? gate.matrix[2 * (row >> 1) + (column >> 1)] : gate.matrix[2 * (row & 1) + (column & 1)];
        }
    return wide;
}

// Both gates as one. They act on the same qubits, or one of them acts on one qubit of the other.
inline Gate product(const Basis& basis, const Gate& later, const Gate& earlier) {
    const bool single = later.low < 0 && earlier.low < 0;
    const int size = single ? 2 : 4;
    Gate both = later.low < 0 ? earlier : later;
    const Matrix a = single ? later.matrix : widened(later, both), b = single ? earlier.matrix : widened(earlier, both);
    for (int row = 0; row < size; ++row)
        for (int column = 0; column < size; ++column) {
            Complex sum = 0;
            for (int k = 0; k < size; ++k) sum += times(a[size * row + k], b[size * k + column]);
            both.matrix[size * row + column] = sum;
        }
    return classified(basis, both);
}

// Fewer gates with the same effect. Gates on the same pair of qubits that follow each other are multiplied. A gate on one qubit joins its
// neighbour before or after it, unless it would spoil a diagonal gate, which costs much less than any other.
inline std::vector<Gate> joined(const Basis& basis, const Gate* begin, const Gate* end) {
    std::vector<Gate> gates;
    std::vector<char> used;                          // whether a gate has become part of a later one
    std::vector<std::ptrdiff_t> latest(basis.qubits(), -1);
    for (const Gate* given = begin; given != end; ++given) {
        Gate gate = *given;
        const std::ptrdiff_t last = latest[gate.high];
        const bool single = gate.low < 0, diagonal = gate.kind == Gate::DIAGONAL;
        const bool spoils = !diagonal && last >= 0 && gates[last].kind == Gate::DIAGONAL && gates[last].low >= 0;
        if (last >= 0 && (single ? !spoils : latest[gate.low] == last)) {           // the second case: both act on the same pair
            gates[last] = product(basis, gate, gates[last]);
            continue;
        }
        if (!single)
            for (const int qubit : {gate.high, gate.low}) {
                const std::ptrdiff_t before = latest[qubit];
                if (before < 0 || gates[before].low >= 0 || (diagonal && gates[before].kind != Gate::DIAGONAL)) continue;
                gate = product(basis, gate, gates[before]);
                used[before] = 1;
            }
        latest[gate.high] = static_cast<std::ptrdiff_t>(gates.size());
        if (!single) latest[gate.low] = latest[gate.high];
        gates.push_back(gate);
        used.push_back(0);
    }
    std::vector<Gate> left;
    for (std::size_t g = 0; g < gates.size(); ++g)
        if (!used[g]) left.push_back(gates[g]);
    return left;
}

}  // namespace pathtube
