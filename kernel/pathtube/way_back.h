// The way back through an evolution, which gives the derivatives with respect to all gates at once.
#pragma once

#include "chunks.h"

namespace pathtube {

// sum of conj(a) b
PATHTUBE_VECTORIZED static Complex overlap(const double* ar, const double* ai, const double* br, const double* bi, std::size_t length) {
    constexpr std::size_t LANES = 8;
    double real[LANES] = {}, imag[LANES] = {};
    std::size_t i = 0;
    for (; i + LANES <= length; i += LANES)
        for (std::size_t k = 0; k < LANES; ++k) {
            real[k] += ar[i + k] * br[i + k] + ai[i + k] * bi[i + k];
            imag[k] += ar[i + k] * bi[i + k] - ai[i + k] * br[i + k];
        }
    for (; i < length; ++i) {
        real[0] += ar[i] * br[i] + ai[i] * bi[i];
        imag[0] += ar[i] * bi[i] - ai[i] * br[i];
    }
    for (std::size_t k = 1; k < LANES; ++k) real[0] += real[k], imag[0] += imag[k];
    return {real[0], imag[0]};
}

// Before every gate on two qubits, <bra| M |ket> = sum of M[a][b] T[a][b] for any matrix M on these qubits. This adds T to totals[number_of[g]],
// with a and b numbered by 2 * (value of the high qubit) + (value of the low qubit). Then the gate is applied to both states.
class WayBack {
public:
    explicit WayBack(const Basis& basis) : basis_(basis), chunks_(basis, (basis.conserving() ? MOST_ACTIVE_CONSERVING : MOST_ACTIVE) - 1) {}

    void operator()(Complex* bra, Complex* ket, const std::vector<Gate>& gates, const std::int64_t* number_of, std::vector<Matrix>& totals,
                    int threads) {
        std::vector<Gate> in_order = gates;          // diagonal gates must not pass each other, because T is measured between them
        for (Gate& gate : in_order) gate.kind = Gate::GENERAL;
        for (const Part& part : divide(basis_.qubits(), chunks_.active_qubits(), in_order)) {
            std::vector<Stage> stages;               // one for every gate
            for (const std::uint32_t g : part.gates) {
                stages.push_back(stage_of({part.active, {g}}, gates));
                chunks_.prepare(stages.back());
                chunks_.find_exchanges(bit_of(part.active, gates[g].high), bit_of(part.active, gates[g].low));
            }
            const Chunks::Layout& layout = chunks_.layout_of(part.active);
            const std::size_t tasks = std::min(chunks_.count(), MOST_SUMS), count = part.gates.size();
            std::vector<Matrix> sums(tasks * count, Matrix{});       // one for every task, so that the threads change nothing
            in_parallel(tasks, basis_.threads_for_all(threads), [&](std::size_t task) {
                for (std::size_t chunk = chunks_.count() * task / tasks; chunk < chunks_.count() * (task + 1) / tasks; ++chunk)
                    run(bra, ket, part, gates, stages, chunk, layout, sums.data() + task * count);
            });
            for (std::size_t k = 0; k < sums.size(); ++k)
                for (int i = 0; i < 16; ++i) totals[number_of[part.gates[k % count]]][i] += sums[k][i];
        }
    }

private:
    static constexpr std::size_t MOST_SUMS = 256;
    const Basis& basis_;
    Chunks chunks_;

    struct Pointers {
        double *bra_real, *bra_imag, *ket_real, *ket_imag;
    };

    void run(Complex* bra, Complex* ket, const Part& part, const std::vector<Gate>& gates, const std::vector<Stage>& stages, std::size_t chunk,
             const Chunks::Layout& layout, Matrix* sums) const {
        const Chunks::Contents& contents = chunks_.contents(layout, chunk);
        const std::size_t size = contents.position.size();
        thread_local std::vector<double> numbers;
        if (numbers.size() < 4 * size) numbers.resize(4 * size);
        const Pointers all{numbers.data(), numbers.data() + size, numbers.data() + 2 * size, numbers.data() + 3 * size};
        chunks_.load(bra, layout, chunk, all.bra_real, all.bra_imag);
        chunks_.load(ket, layout, chunk, all.ket_real, all.ket_imag);
        for (std::size_t k = 0; k < stages.size(); ++k) {
            const int high = bit_of(part.active, gates[part.gates[k]].high), low = bit_of(part.active, gates[part.gates[k]].low);
            for (const Chunks::Table& table : contents.tables) {
                const Pointers at{all.bra_real + table.first, all.bra_imag + table.first, all.ket_real + table.first, all.ket_imag + table.first};
                if (basis_.conserving()) measure_conserving(at, table, high, low, sums[k]);
                else measure(at, table, high, low, sums[k]);
                for (const Step& step : stages[k].steps) {
                    chunks_.apply(step, table, at.bra_real, at.bra_imag);
                    chunks_.apply(step, table, at.ket_real, at.ket_imag);
                }
            }
        }
        chunks_.store(bra, layout, chunk, all.bra_real, all.bra_imag);
        chunks_.store(ket, layout, chunk, all.ket_real, all.ket_imag);
    }

    static void add(const Pointers& at, std::size_t bra, std::size_t ket, std::size_t length, Complex& total) {
        total += overlap(at.bra_real + bra, at.bra_imag + bra, at.ket_real + ket, at.ket_imag + ket, length);
    }

    static void measure(const Pointers& at, const Chunks::Table& table, int high_bit, int low_bit, Matrix& total) {
        const std::size_t high = table.columns << high_bit, low = table.columns << low_bit, size = table.rows * table.columns;
        const std::size_t place[4] = {0, low, high, high + low};
        for (std::size_t a = 0; a < size; a += 2 * high)
            for (std::size_t none = a; none < a + high; none += 2 * low)
                for (int row = 0; row < 4; ++row)
                    for (int column = 0; column < 4; ++column) add(at, none + place[row], none + place[column], low, total[4 * row + column]);
    }

    // Here only configurations with the same number of ones meet.
    void measure_conserving(const Pointers& at, const Chunks::Table& table, int high_bit, int low_bit, Matrix& total) const {
        const std::uint32_t high = 1u << high_bit, low = 1u << low_bit;
        for (std::size_t row = 0; row < table.rows; ++row) {
            const std::uint32_t found = chunks_.setting_of_row(table.kind, row) & (high | low);
            if (found == 0 || found == (high | low)) add(at, row * table.columns, row * table.columns, table.columns, total[found ? 15 : 0]);
        }
        for (const Chunks::Run& run : chunks_.exchanges(high_bit, low_bit, table.kind)) {
            const std::size_t place[2] = {run.first * table.columns, run.second * table.columns};      // 01 and 10
            for (int row = 0; row < 2; ++row)
                for (int column = 0; column < 2; ++column)
                    add(at, place[row], place[column], run.rows * table.columns, total[4 * (row + 1) + column + 1]);
        }
    }
};

}  // namespace pathtube
