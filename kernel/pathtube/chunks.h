// How a state is cut into chunks that fit into the cache, for a stage that changes only some qubits.
//
// These are the active qubits. The other ones are a window, which has the lowest of them, and the rest. A chunk has one setting of the rest, and
// all settings of the active qubits (rows) and of the window (columns). So it consists of long pieces of memory. If the number of ones is
// conserved, a chunk has a fixed number of ones, and it falls apart into tables, one for every number of ones among the active qubits.
#pragma once

#include <map>

#include "stages.h"

namespace pathtube {

class Chunks {
public:
    struct Table {
        std::size_t first, rows, columns, kind;      // kind: the number of ones among the active qubits
    };
    struct Settings {                                // of some qubits
        std::vector<std::vector<std::uint32_t>> lists;                            // by the number of ones, or all of them in one list
        std::vector<std::uint32_t> rank;             // the place in the list
        std::vector<std::uint8_t> kind;              // the number of the list

        Settings() = default;
        Settings(const Basis& basis, int bits) : lists(basis.conserving() ? bits + 1 : 1), rank(std::size_t{1} << bits), kind(rank.size()) {
            const int others = basis.qubits() - bits;
            for (std::uint32_t setting = 0; setting < rank.size(); ++setting) {
                const int ones = basis.conserving() ? ones_in(setting) : 0;
                if (basis.conserving() && (ones > basis.ones() || basis.ones() - ones > others)) continue;       // the others cannot have the rest
                kind[setting] = static_cast<std::uint8_t>(ones);
                rank[setting] = static_cast<std::uint32_t>(lists[ones].size());
                lists[ones].push_back(setting);
            }
        }
    };
    struct Piece {                                   // of the memory: its first configuration, without the rest, and its length
        std::uint64_t configuration;
        std::size_t length;
    };
    struct Contents {                                // of all chunks with the same number of ones
        std::vector<Table> tables;
        std::vector<Piece> pieces;
        std::vector<std::uint32_t> position;         // in the tables, for every amplitude of the pieces
        bool in_order = true;                        // whether these are 0, 1, 2, ...
    };
    struct Layout {
        Deposit rest;
        std::vector<Contents> contents;
    };
    struct Run {                                     // rows that lie next to each other, and their partners
        std::uint32_t first, second, rows;
    };

    Chunks(const Basis& basis, int most_active)
        : basis_(basis), active_(std::min(basis.qubits(), most_active)), window_(std::min(basis.qubits() - active_, WINDOW)) {
        const int others = basis.qubits() - active_ - window_;
        rows_ = Settings(basis, active_);
        columns_ = Settings(basis, window_);
        others_.resize(basis.conserving() ? active_ + window_ + 1 : 1);
        for (int ones = 0; ones < static_cast<int>(others_.size()); ++ones) {
            if (basis.conserving()) others_[ones] = numbers_with(others, basis.ones() - ones);
            const std::uint64_t count = basis.conserving() ? others_[ones].size() : std::uint64_t{1} << others;
            for (std::uint64_t number = 0; number < count; ++number) chunks_.push_back({ones, number});
            members_.push_back(!basis.conserving() ? std::vector<std::uint64_t>{} : numbers_with(count ? active_ + window_ : 0, count ? ones : 1));
        }
        if (!basis.conserving()) {
            members_[0].resize(std::size_t{1} << (active_ + window_));
            std::iota(members_[0].begin(), members_[0].end(), std::uint64_t{0});
        }
    }

    int active_qubits() const { return active_; }
    std::size_t count() const { return chunks_.size(); }
    const Contents& contents(const Layout& layout, std::size_t chunk) const { return layout.contents[chunks_[chunk].ones]; }

    // Valid until the next call
    const Layout& layout_of(std::uint64_t active) {
        const auto known = layouts_.find(active);
        if (known != layouts_.end()) return known->second;
        const std::uint64_t all = (std::uint64_t{1} << (basis_.qubits() - 1) << 1) - 1;
        std::uint64_t window = 0, rest = all & ~active;
        for (int i = 0; i < window_; ++i, rest &= rest - 1) window |= rest & (~rest + 1);
        int together = 0;                            // the lowest qubits up to the first one of the rest
        while (together < basis_.low_bits() && !(rest >> together & 1)) ++together;
        // Where the active qubits and the window are among the qubits of a chunk, and the bits that a part of its setting gives to both
        const Deposit chunk_bits(active | window);
        const int bits = active_ + window_, half = bits / 2;
        std::vector<std::uint32_t> row_low(std::size_t{1} << half), row_high(std::size_t{1} << (bits - half));
        std::vector<std::uint32_t> column_low(row_low), column_high(row_high);
        for (int bit = 0, row = 0, column = 0; bit < bits; ++bit) {
            const bool is_active = (chunk_bits(std::uint64_t{1} << bit) & active) != 0;
            auto& part = is_active ? (bit < half ? row_low : row_high) : (bit < half ? column_low : column_high);
            const std::uint32_t value = 1u << (is_active ? row++ : column++);
            for (std::size_t setting = 0; setting < part.size(); ++setting)
                if (setting >> (bit < half ? bit : bit - half) & 1) part[setting] |= value;
        }
        Layout layout{Deposit(rest), {}};
        for (std::size_t ones = 0; ones < others_.size(); ++ones) {
            Contents contents;
            std::vector<std::size_t> first(rows_.lists.size(), 0);
            std::size_t size = 0;
            for (std::size_t kind = 0; kind < rows_.lists.size() && kind <= ones && !members_[ones].empty(); ++kind) {
                if (ones - kind >= columns_.lists.size()) continue;
                first[kind] = size;
                contents.tables.push_back({size, rows_.lists[kind].size(), columns_.lists[ones - kind].size(), kind});
                size += contents.tables.back().rows * contents.tables.back().columns;
            }
            std::uint64_t above = ~std::uint64_t{0};
            for (const std::uint64_t member : members_[ones]) {
                const std::uint64_t low = member & (row_low.size() - 1), high = member >> half;
                const std::uint32_t row = row_low[low] | row_high[high], column = column_low[low] | column_high[high];
                const std::size_t kind = rows_.kind[row];
                const std::size_t position = first[kind] + rows_.rank[row] * columns_.lists[ones - kind].size() + columns_.rank[column];
                if (member >> together != above) {
                    above = member >> together;
                    contents.pieces.push_back({chunk_bits(member), 0});
                }
                ++contents.pieces.back().length;
                contents.in_order = contents.in_order && position == contents.position.size();
                contents.position.push_back(static_cast<std::uint32_t>(position));
            }
            layout.contents.push_back(std::move(contents));
        }
        std::size_t bytes = 0;
        for (const Contents& contents : layout.contents)
            bytes += contents.position.size() * sizeof(std::uint32_t) + contents.pieces.size() * sizeof(Piece);
        if ((layout_bytes_ += bytes) > MOST_BYTES) layouts_.clear(), layout_bytes_ = bytes;       // gates between random pairs never repeat
        return layouts_.emplace(active, std::move(layout)).first->second;
    }

    // Has to be called before apply() for the steps of a stage.
    void prepare(const Stage& stage) {
        for (const Step& step : stage.steps)
            if (basis_.conserving() && step.kind != Gate::DIAGONAL) find_exchanges(step.high, step.low);
    }
    void find_exchanges(int high, int low) {
        auto& lists = exchanges_[{high, low}];
        if (!lists.empty()) return;
        lists.resize(rows_.lists.size());
        const std::uint32_t both = 1u << high | 1u << low;
        for (std::size_t kind = 0; kind < lists.size(); ++kind)
            for (std::uint32_t row = 0; row < rows_.lists[kind].size(); ++row) {
                const std::uint32_t setting = rows_.lists[kind][row], other = rows_.rank[setting ^ both];
                if ((setting & both) != 1u << low) continue;
                auto& runs = lists[kind];
                const std::uint32_t rows = runs.empty() ? 0 : runs.back().rows;
                if (rows && runs.back().first + rows == row && runs.back().second + rows == other) ++runs.back().rows;
                else runs.push_back({row, other, 1});
            }
    }

    const std::vector<Run>& exchanges(int high, int low, std::size_t kind) const { return exchanges_.at({high, low})[kind]; }
    std::uint32_t setting_of_row(std::size_t kind, std::size_t row) const { return rows_.lists[kind][row]; }

    // Copies a chunk out of the state, and back.
    void load(const Complex* psi, const Layout& layout, std::size_t chunk, double* real, double* imag) const {
        const Contents& found = contents(layout, chunk);
        const std::uint32_t* position = found.position.data();
        for (const Piece& piece : found.pieces) {
            const Complex* from = psi + place(layout, chunk, piece);
            if (found.in_order) {
                separate(reinterpret_cast<const double*>(from), piece.length, real + *position, imag + *position);
            } else {
                for (std::size_t i = 0; i < piece.length; ++i) real[position[i]] = from[i].real(), imag[position[i]] = from[i].imag();
            }
            position += piece.length;
        }
    }
    void store(Complex* psi, const Layout& layout, std::size_t chunk, const double* real, const double* imag) const {
        const Contents& found = contents(layout, chunk);
        const std::uint32_t* position = found.position.data();
        for (const Piece& piece : found.pieces) {
            Complex* to = psi + place(layout, chunk, piece);
            if (found.in_order) {
                join(real + *position, imag + *position, piece.length, reinterpret_cast<double*>(to));
            } else {
                for (std::size_t i = 0; i < piece.length; ++i) to[i] = {real[position[i]], imag[position[i]]};
            }
            position += piece.length;
        }
    }

    // One step of a stage for a table that starts at `real` and `imag`
    void apply(const Step& step, const Table& table, double* real, double* imag) const {
        const std::size_t columns = table.columns;
        if (step.kind == Gate::DIAGONAL) {
            for (std::size_t row = 0; row < table.rows; ++row) {
                const Complex phase = step.phases[rows_.lists[table.kind][row]];
                if (phase != 1.0) turn(real + row * columns, imag + row * columns, columns, phase.real(), phase.imag());
            }
        } else if (basis_.conserving()) {
            for (const Run& r : exchanges_.at({step.high, step.low})[table.kind])
                mix_two(real + r.first * columns, imag + r.first * columns, real + r.second * columns, imag + r.second * columns,
                        r.rows * columns, step.matrix.data());
        } else {
            mix_rows(real, imag, step, table.rows * columns, columns);
        }
    }

private:
    struct Chunk {
        int ones;                                    // of the active qubits and the window
        std::uint64_t number;                        // of the setting of the rest
    };

    const Basis& basis_;
    int active_, window_;
    Settings rows_, columns_;                                                     // of the active qubits and of the window
    std::vector<std::vector<std::uint64_t>> members_;                             // of a chunk, by its ones: settings of its qubits, in order
    std::vector<std::vector<std::uint64_t>> others_;                              // settings of the rest, by the ones of the chunk
    std::vector<Chunk> chunks_;
    static constexpr std::size_t MOST_BYTES = std::size_t{1} << 25;               // of the layouts that are kept
    std::map<std::uint64_t, Layout> layouts_;                                     // by the active qubits
    std::size_t layout_bytes_ = 0;
    std::map<std::pair<int, int>, std::vector<std::vector<Run>>> exchanges_;      // of two active qubits, by the number of ones

    std::int64_t place(const Layout& layout, std::size_t chunk, const Piece& piece) const {
        const auto [ones, number] = chunks_[chunk];
        return basis_.index_of_member(layout.rest(basis_.conserving() ? others_[ones][number] : number) | piece.configuration);
    }

    // A step of the complete basis, in which the rows are all settings of the active qubits
    static void mix_rows(double* real, double* imag, const Step& step, std::size_t size, std::size_t columns) {
        const std::size_t high = columns << step.high;
        if (step.kind == Gate::SINGLE) {
            for (std::size_t a = 0; a < size; a += 2 * high)
                mix_two(real + a, imag + a, real + a + high, imag + a + high, high, step.matrix.data());
            return;
        }
        const std::size_t low = columns << step.low;
        for (std::size_t a = 0; a < size; a += 2 * high)
            for (std::size_t none = a; none < a + high; none += 2 * low) {
                const std::size_t first = none + low, second = none + high, both = none + high + low;
                if (step.kind == Gate::GENERAL) {
                    mix_four(real + none, imag + none, real + first, imag + first, real + second, imag + second, real + both, imag + both, low,
                             step.matrix);
                } else {
                    mix_two(real + first, imag + first, real + second, imag + second, low, step.matrix.data());
                    mix_two(real + none, imag + none, real + both, imag + both, low, step.matrix.data() + 4);
                }
            }
    }
};

}  // namespace pathtube
