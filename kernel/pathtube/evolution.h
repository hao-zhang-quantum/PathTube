// The evolution of complete states, stage by stage (see stages.h).
#pragma once

#include "chunks.h"

namespace pathtube {

class Evolver {
public:
    explicit Evolver(const Basis& basis) : basis_(basis), chunks_(basis, basis.conserving() ? MOST_ACTIVE_CONSERVING : MOST_ACTIVE) {}

    // psi <- gates psi, the first gate first
    void operator()(Complex* psi, const std::vector<Gate>& gates, int threads) {
        std::vector<std::uint64_t> pattern;          // evolutions repeat themselves, and so does the division into stages
        for (const Gate& gate : gates) pattern.push_back(gate.mask()), pattern.push_back(gate.kind);
        auto known = parts_.find(pattern);
        if (known == parts_.end()) known = parts_.emplace(std::move(pattern), divide(basis_.qubits(), chunks_.active_qubits(), gates)).first;
        for (const Part& part : known->second) {
            const Stage stage = stage_of(part, gates);
            chunks_.prepare(stage);
            const Chunks::Layout& layout = chunks_.layout_of(stage.active);
            in_parallel(chunks_.count(), basis_.threads_for_all(threads), [&](std::size_t chunk) { run(psi, stage, chunk, layout); });
        }
    }

private:
    const Basis& basis_;
    Chunks chunks_;
    std::map<std::vector<std::uint64_t>, std::vector<Part>> parts_;

    void run(Complex* psi, const Stage& stage, std::size_t chunk, const Chunks::Layout& layout) const {
        const Chunks::Contents& contents = chunks_.contents(layout, chunk);
        const std::size_t size = contents.position.size();
        thread_local std::vector<double> numbers;
        if (numbers.size() < 2 * size) numbers.resize(2 * size);
        double *real = numbers.data(), *imag = real + size;
        chunks_.load(psi, layout, chunk, real, imag);
        for (const Step& step : stage.steps)
            for (const Chunks::Table& table : contents.tables) chunks_.apply(step, table, real + table.first, imag + table.first);
        chunks_.store(psi, layout, chunk, real, imag);
    }
};

}  // namespace pathtube
