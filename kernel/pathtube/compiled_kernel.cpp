// The two inner loops of the evolution kernel. They do the same as the NumPy functions in sparse_state.py, which are the reference.
//
// The state is a sorted list of configurations. One step acts on one or two groups of qubits, so configurations that agree everywhere else
// (their "environment") form a dense block. The work is divided into partitions by a hash of the environment. The partitions do not depend
// on the number of threads, and neither do the results, bit by bit.

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "parallel.h"

namespace py = pybind11;
using Complex = std::complex<double>;
using Configurations = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Amplitudes = py::array_t<Complex, py::array::c_style | py::array::forcecast>;

#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && !defined(__clang__)
#define PATHTUBE_VECTORIZED __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define PATHTUBE_VECTORIZED
#endif

namespace {

constexpr double SMALLEST_AMPLITUDE = 1e-14;
constexpr std::size_t CONFIGURATIONS_PER_PARTITION = 1024;
constexpr std::size_t CONFIGURATIONS_PER_CHUNK = 65536;
constexpr std::size_t ENTRIES_KEPT_IN_MEMORY = std::size_t{1} << 22;   // dense blocks up to this size are computed once instead of twice

std::uint64_t hash(std::uint64_t key) {
    key ^= key >> 31;
    key *= 0x9E3779B97F4A7C15ull;
    return key ^ (key >> 29);
}

// The configuration bits of every joint label of the groups, and the way back.
struct Groups {
    std::vector<std::int64_t> bits;
    std::vector<int> shifts, widths;
    std::int64_t mask = 0;
    std::size_t dimension;

    Groups(const std::vector<int>& shifts_, const std::vector<int>& widths_) : shifts(shifts_), widths(widths_) {
        int total = 0;
        for (int width : widths) total += width;
        dimension = std::size_t{1} << total;
        bits.assign(dimension, 0);
        for (std::size_t label = 0; label < dimension; ++label) {
            std::size_t rest = label;
            for (std::size_t group = shifts.size(); group-- > 0;) {
                bits[label] |= static_cast<std::int64_t>(rest & ((std::size_t{1} << widths[group]) - 1)) << shifts[group];
                rest >>= widths[group];
            }
        }
        for (std::int64_t value : bits) mask |= value;
    }

    std::size_t label(std::int64_t configuration) const {
        std::size_t joint = 0;
        for (std::size_t group = 0; group < shifts.size(); ++group)
            joint = (joint << widths[group]) | ((configuration >> shifts[group]) & ((std::int64_t{1} << widths[group]) - 1));
        return joint;
    }
};

// Positions of the configurations, ordered by partition.
struct Partitions {
    std::vector<std::size_t> start;
    std::vector<std::uint32_t> member;

    Partitions(const std::int64_t* configurations, std::size_t size, std::int64_t mask, int log2_count, int threads) {
        const std::size_t count = std::size_t{1} << log2_count, chunks = size / CONFIGURATIONS_PER_CHUNK + 1;
        const auto partition_of = [&](std::size_t i) -> std::size_t {
            return log2_count ? hash(configurations[i] & ~mask) >> (64 - log2_count) : 0;
        };
        std::vector<std::size_t> next(chunks * count, 0);            // first the sizes, then the places where a chunk writes
        in_parallel(chunks, threads, [&](std::size_t chunk) {
            for (std::size_t i = size * chunk / chunks; i < size * (chunk + 1) / chunks; ++i) ++next[chunk * count + partition_of(i)];
        });
        start.assign(count + 1, 0);
        std::size_t position = 0;
        for (std::size_t p = 0; p < count; ++p) {
            start[p] = position;
            for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
                const std::size_t inside = next[chunk * count + p];
                next[chunk * count + p] = position;
                position += inside;
            }
        }
        start[count] = size;
        member.resize(size);
        in_parallel(chunks, threads, [&](std::size_t chunk) {
            for (std::size_t i = size * chunk / chunks; i < size * (chunk + 1) / chunks; ++i)
                member[next[chunk * count + partition_of(i)]++] = static_cast<std::uint32_t>(i);
        });
    }
};

int log2_partitions(std::size_t size) {
    int result = 0;
    while ((size >> result) > CONFIGURATIONS_PER_PARTITION && result < 12) ++result;
    return result;
}

// Environment -> row of the dense block, by open addressing.
class RowOfEnvironment {
public:
    explicit RowOfEnvironment(std::size_t capacity) {
        std::size_t size = 16;
        while (size < 2 * capacity) size *= 2;
        row_.assign(size, -1);
        key_.resize(size);
    }
    std::int32_t find_or_add(std::int64_t environment) {
        const std::size_t slot = find_slot(environment);
        if (row_[slot] < 0) {
            key_[slot] = environment;
            row_[slot] = static_cast<std::int32_t>(environments.size());
            environments.push_back(environment);
        }
        return row_[slot];
    }
    std::int32_t find(std::int64_t environment) const { return row_[find_slot(environment)]; }
    std::vector<std::int64_t> environments;

private:
    std::size_t find_slot(std::int64_t environment) const {
        std::size_t slot = hash(environment) & (row_.size() - 1);
        while (row_[slot] >= 0 && key_[slot] != environment) slot = (slot + 1) & (row_.size() - 1);
        return slot;
    }
    std::vector<std::int32_t> row_;
    std::vector<std::int64_t> key_;
};

PATHTUBE_VECTORIZED
void add_scaled(double real, double imaginary, const double* column, double* target, std::size_t dimension) {
    for (std::size_t k = 0; k < dimension; ++k) {
        target[2 * k] += real * column[2 * k] - imaginary * column[2 * k + 1];
        target[2 * k + 1] += real * column[2 * k + 1] + imaginary * column[2 * k];
    }
}

// The matrix of a step, stored by columns. If the evolution conserves something, the matrix falls into blocks. The rows are put in an order in
// which every block is contiguous, so that the zeros outside cost nothing.
struct Columns {
    std::vector<Complex> values;
    std::vector<std::uint32_t> label, place;                       // the label of a row at a place, and the place of a label
    std::vector<std::pair<std::uint32_t, std::uint32_t>> range;    // first and last + 1 nonzero place of every column

    Columns(const Amplitudes& matrix, std::size_t dimension) : values(dimension * dimension), label(dimension), place(dimension), range(dimension) {
        if (matrix.ndim() != 2 || matrix.shape(0) != static_cast<py::ssize_t>(dimension) || matrix.shape(1) != matrix.shape(0))
            throw py::value_error("the matrix does not fit the groups");
        const Complex* entries = matrix.data();
        double largest = 0;
        for (std::size_t i = 0; i < dimension * dimension; ++i) largest = std::max(largest, std::norm(entries[i]));
        const double negligible = 1e-28 * largest;
        // Rows (0 ... dimension - 1) and columns (dimension ...) that share a nonzero entry belong to the same block.
        std::vector<std::uint32_t> parent(2 * dimension);
        std::iota(parent.begin(), parent.end(), 0u);
        const auto root = [&](std::uint32_t node) {
            while (parent[node] != node) node = parent[node] = parent[parent[node]];
            return node;
        };
        for (std::size_t row = 0; row < dimension; ++row)
            for (std::size_t column = 0; column < dimension; ++column)
                if (std::norm(entries[row * dimension + column]) > negligible) {
                    const std::uint32_t first = root(static_cast<std::uint32_t>(row)), second = root(static_cast<std::uint32_t>(dimension + column));
                    parent[std::max(first, second)] = std::min(first, second);
                }
        std::iota(label.begin(), label.end(), 0u);
        std::stable_sort(label.begin(), label.end(), [&](std::uint32_t a, std::uint32_t b) { return root(a) < root(b); });
        std::vector<std::pair<std::uint32_t, std::uint32_t>> range_of_block(2 * dimension, {0, 0});
        for (std::uint32_t at = 0; at < dimension; ++at) {
            place[label[at]] = at;
            auto& block = range_of_block[root(label[at])];
            if (block.second == 0) block.first = at;
            block.second = at + 1;
        }
        for (std::size_t column = 0; column < dimension; ++column) {
            range[column] = range_of_block[root(static_cast<std::uint32_t>(dimension + column))];
            for (std::size_t at = 0; at < dimension; ++at) values[column * dimension + at] = entries[label[at] * dimension + column];
        }
    }
};

// The amplitudes of one partition after the step: one row for every environment, which holds the places that can be nonzero.
struct Block {
    RowOfEnvironment rows;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> range;    // first and last + 1 place of every row
    std::vector<std::size_t> start;                                // where the row starts in the vectors below
    std::vector<Complex> forward, backward;

    template <class Work>
    void for_entries(Work work) const {
        for (std::size_t row = 0; row < range.size(); ++row)
            for (std::size_t entry = start[row], place = range[row].first; place < range[row].second; ++entry, ++place) work(entry, row, place);
    }
};

// Applies the matrix to the configurations of one partition.
Block rotated_block(const Groups& groups, const Partitions& partitions, std::size_t p, const std::int64_t* configurations,
                    const Complex* amplitudes, const Columns& columns) {
    const std::size_t begin = partitions.start[p], size = partitions.start[p + 1] - begin;
    Block block{RowOfEnvironment(size), {}, {}, {}, {}};
    std::vector<std::pair<std::int32_t, std::uint32_t>> row_and_column(size);
    for (std::size_t i = 0; i < size; ++i) {
        const std::int64_t configuration = configurations[partitions.member[begin + i]];
        const auto row = block.rows.find_or_add(configuration & ~groups.mask);
        const auto column = static_cast<std::uint32_t>(groups.label(configuration));
        row_and_column[i] = {row, column};
        const auto [first, end] = columns.range[column];
        if (static_cast<std::size_t>(row) == block.range.size()) block.range.push_back({first, end});
        auto& range = block.range[row];
        range = {std::min(range.first, first), std::max(range.second, end)};
    }
    block.start.resize(block.range.size() + 1, 0);
    for (std::size_t row = 0; row < block.range.size(); ++row)
        block.start[row + 1] = block.start[row] + block.range[row].second - block.range[row].first;
    block.forward.assign(block.start.back(), 0);
    for (std::size_t i = 0; i < size; ++i) {
        const auto [row, column] = row_and_column[i];
        const auto [first, end] = columns.range[column];
        const Complex amplitude = amplitudes[partitions.member[begin + i]];
        add_scaled(amplitude.real(), amplitude.imag(), reinterpret_cast<const double*>(columns.values.data() + column * groups.dimension + first),
                   reinterpret_cast<double*>(block.forward.data() + block.start[row] + (first - block.range[row].first)), end - first);
    }
    return block;
}

std::size_t checked_size(const Configurations& configurations, const Amplitudes& amplitudes) {
    if (configurations.ndim() != 1 || amplitudes.ndim() != 1 || configurations.size() != amplitudes.size())
        throw py::value_error("configurations and amplitudes must be vectors of the same length");
    if (configurations.size() > 0xFFFFFFFFll) throw py::value_error("too many configurations");
    return static_cast<std::size_t>(configurations.size());
}

struct Candidate {
    std::int64_t configuration;
    Complex amplitude, product;      // product = conj(backward amplitude) * amplitude
    double score;
};

// A score with about six significant digits. Configurations that are equally important by symmetry have scores that differ in the last digits
// because of rounding errors; now they are equal, and the choice between them is always the same.
double settled(double score) {
    constexpr int DROPPED = 33;       // of the 52 bits after the leading one
    std::uint64_t pattern;
    std::memcpy(&pattern, &score, sizeof(pattern));
    pattern = (pattern + (std::uint64_t{1} << (DROPPED - 1))) >> DROPPED << DROPPED;
    std::memcpy(&score, &pattern, sizeof(pattern));
    return score;
}

// Counts of positive numbers in bins that follow the leading bits of the floating-point format, 4 bins per factor of two.
struct Histogram {
    static constexpr int SHIFT = 50;
    static constexpr std::size_t BINS = std::size_t{1} << (63 - SHIFT);
    std::vector<std::size_t> count = std::vector<std::size_t>(BINS, 0);

    static std::size_t bin_of(double value) {
        std::uint64_t pattern;
        std::memcpy(&pattern, &value, sizeof pattern);
        return static_cast<std::size_t>(pattern >> SHIFT);
    }
    static double lower_edge(std::size_t bin) {
        const std::uint64_t pattern = static_cast<std::uint64_t>(bin) << SHIFT;
        double value;
        std::memcpy(&value, &pattern, sizeof value);
        return value;
    }
    // The bin that holds the number of the given rank (1 = largest); `above` is how many numbers lie in higher bins.
    std::size_t bin_of_rank(std::size_t rank, std::size_t& above) const {
        above = 0;
        std::size_t bin = BINS - 1;
        for (; bin > 0 && above + count[bin] < rank; --bin) above += count[bin];
        return bin;
    }
};

struct Partial {
    double norm = 0, products = 0;
    Complex overlap = 0;
    std::size_t candidates = 0;
};

void sort_by_configuration(std::vector<Candidate>& list, int threads) {
    const auto before = [](const Candidate& a, const Candidate& b) { return a.configuration < b.configuration; };
    std::size_t chunks = 1;
    while (chunks < 16 && list.size() / chunks > CONFIGURATIONS_PER_PARTITION) chunks *= 2;
    const auto edge = [&](std::size_t chunk) { return list.begin() + static_cast<std::ptrdiff_t>(list.size() * chunk / chunks); };
    in_parallel(chunks, threads, [&](std::size_t chunk) { std::sort(edge(chunk), edge(chunk + 1), before); });
    for (std::size_t width = 1; width < chunks; width *= 2)
        in_parallel(chunks / (2 * width), threads, [&](std::size_t pair) {
            std::inplace_merge(edge(2 * width * pair), edge(2 * width * pair + width), edge(2 * width * (pair + 1)), before);
        });
}

py::tuple apply_and_select(const Configurations& configurations, const Amplitudes& amplitudes, const std::vector<int>& shifts,
                           const std::vector<int>& widths, const Amplitudes& matrix, std::size_t count,
                           const Configurations& backward_configurations, const Amplitudes& backward_amplitudes, double observable_weight,
                           int threads) {
    if (count == 0) throw std::invalid_argument("at least one configuration has to be kept");
    const Groups groups(shifts, widths);
    const std::size_t dimension = groups.dimension;
    const Columns columns(matrix, dimension);
    const std::size_t size = checked_size(configurations, amplitudes);
    const std::size_t backward_size = checked_size(backward_configurations, backward_amplitudes);
    const std::int64_t *forward_data = configurations.data(), *backward_data = backward_configurations.data();
    const Complex *forward_values = amplitudes.data(), *backward_values = backward_amplitudes.data();

    std::vector<Candidate> kept;
    Partial total;
    Complex kept_overlap = 0;
    double kept_norm = 0;
    {
        py::gil_scoped_release release;
        threads = std::min<int>(threads, 1 + static_cast<int>((size + backward_size) * dimension / 100000));
        const int log2_count = log2_partitions(size);
        const Partitions partitions(forward_data, size, groups.mask, log2_count, threads);
        const Partitions backward_partitions(backward_data, backward_size, groups.mask, log2_count, threads);
        const std::size_t number_of_partitions = partitions.start.size() - 1;

        const auto compute = [&](std::size_t p) {
            Block block = rotated_block(groups, partitions, p, forward_data, forward_values, columns);
            if (backward_size > 0) block.backward.assign(block.forward.size(), 0);
            for (std::size_t i = backward_partitions.start[p]; i < backward_partitions.start[p + 1]; ++i) {
                const std::size_t position = backward_partitions.member[i];
                const std::int32_t row = block.rows.find(backward_data[position] & ~groups.mask);
                if (row < 0) continue;
                const std::uint32_t place = columns.place[groups.label(backward_data[position])];
                const auto [first, end] = block.range[row];
                if (place >= first && place < end) block.backward[block.start[row] + (place - first)] = backward_values[position];
            }
            return block;
        };
        const auto is_candidate = [](Complex amplitude) { return std::norm(amplitude) > SMALLEST_AMPLITUDE * SMALLEST_AMPLITUDE; };

        // First sweep: the totals, and the distribution of the probabilities.
        const bool keep_blocks = size * dimension <= ENTRIES_KEPT_IN_MEMORY;
        std::vector<std::unique_ptr<Block>> blocks(number_of_partitions);
        std::vector<Partial> partial(number_of_partitions);
        std::vector<std::vector<std::uint32_t>> probabilities(number_of_partitions);
        in_parallel(number_of_partitions, threads, [&](std::size_t p) {
            Block block = compute(p);
            probabilities[p].assign(Histogram::BINS, 0);
            block.for_entries([&](std::size_t entry, std::size_t, std::size_t) {
                if (!is_candidate(block.forward[entry])) return;
                const double probability = std::norm(block.forward[entry]);
                ++partial[p].candidates;
                ++probabilities[p][Histogram::bin_of(probability)];
                partial[p].norm += probability;
                if (backward_size > 0) {
                    const Complex product = std::conj(block.backward[entry]) * block.forward[entry];
                    partial[p].overlap += product;
                    partial[p].products += std::sqrt(std::norm(product));
                }
            });
            if (keep_blocks) blocks[p] = std::make_unique<Block>(std::move(block));
        });
        Histogram histogram;
        for (std::size_t p = 0; p < number_of_partitions; ++p) {
            total.norm += partial[p].norm;
            total.products += partial[p].products;
            total.overlap += partial[p].overlap;
            total.candidates += partial[p].candidates;
            for (std::size_t bin = 0; bin < Histogram::BINS; ++bin) histogram.count[bin] += probabilities[p][bin];
        }

        // Second sweep: collect everything that may be kept. A score is never below the probability, so neither is the score of a rank.
        const bool keep_all = total.candidates <= count, use_products = observable_weight > 0 && total.products > 0;
        std::size_t above = 0;
        const double smallest_probability = keep_all ? 0.0 : Histogram::lower_edge(histogram.bin_of_rank(count, above));
        const double probability_scale = use_products ? 1 / total.norm : 1.0;
        const double product_scale = use_products ? observable_weight / total.products : 0.0;
        const double smallest_score = smallest_probability * probability_scale * (1 - 1e-5);
        std::vector<std::vector<Candidate>> candidates(number_of_partitions);
        in_parallel(number_of_partitions, threads, [&](std::size_t p) {
            const std::unique_ptr<Block> block = keep_blocks ? std::move(blocks[p]) : std::make_unique<Block>(compute(p));
            block->for_entries([&](std::size_t entry, std::size_t row, std::size_t place) {
                const Complex amplitude = block->forward[entry];
                if (!is_candidate(amplitude)) return;
                const Complex product = backward_size > 0 ? std::conj(block->backward[entry]) * amplitude : Complex(0);
                const double score = settled(std::norm(amplitude) * probability_scale + std::sqrt(std::norm(product)) * product_scale);
                if (score >= smallest_score)
                    candidates[p].push_back({block->rows.environments[row] | groups.bits[columns.label[place]], amplitude, product, score});
            });
        });

        // Exact selection. Among equal scores the smaller configurations are kept.
        double threshold = -1;
        if (!keep_all) {
            Histogram scores;
            for (const auto& part : candidates)
                for (const Candidate& candidate : part) ++scores.count[Histogram::bin_of(candidate.score)];
            const std::size_t bin = scores.bin_of_rank(count, above);
            std::vector<double> inside;
            for (const auto& part : candidates)
                for (const Candidate& candidate : part)
                    if (Histogram::bin_of(candidate.score) == bin) inside.push_back(candidate.score);
            std::nth_element(inside.begin(), inside.begin() + static_cast<std::ptrdiff_t>(count - above - 1), inside.end(),
                             std::greater<double>());
            threshold = inside[count - above - 1];
        }
        std::vector<Candidate> ties;
        kept.reserve(std::min(count, total.candidates));
        for (const auto& part : candidates)
            for (const Candidate& candidate : part) {
                if (candidate.score > threshold) kept.push_back(candidate);
                if (candidate.score == threshold) ties.push_back(candidate);
            }
        sort_by_configuration(ties, 1);
        if (!keep_all) kept.insert(kept.end(), ties.begin(), ties.begin() + static_cast<std::ptrdiff_t>(count - kept.size()));
        sort_by_configuration(kept, threads);
        for (const Candidate& candidate : kept) {
            kept_norm += std::norm(candidate.amplitude);
            kept_overlap += candidate.product;
        }
        if (keep_all) {
            kept_norm = total.norm;
            kept_overlap = total.overlap;
        }
    }
    Configurations new_configurations(static_cast<py::ssize_t>(kept.size()));
    Amplitudes new_amplitudes(static_cast<py::ssize_t>(kept.size()));
    std::int64_t* configuration = new_configurations.mutable_data();
    Complex* amplitude = new_amplitudes.mutable_data();
    for (std::size_t i = 0; i < kept.size(); ++i) {
        configuration[i] = kept[i].configuration;
        amplitude[i] = kept[i].amplitude;
    }
    return py::make_tuple(new_configurations, new_amplitudes, total.norm, kept_norm, total.overlap, kept_overlap);
}

Amplitudes density_matrix(const Configurations& configurations, const Amplitudes& amplitudes, const std::vector<int>& shifts,
                          const std::vector<int>& widths, int threads) {
    const Groups groups(shifts, widths);
    const std::size_t size = checked_size(configurations, amplitudes), dimension = groups.dimension;
    const std::int64_t* data = configurations.data();
    const Complex* values = amplitudes.data();
    std::vector<Complex> total(dimension * dimension);
    {
        py::gil_scoped_release release;
        threads = std::min<int>(threads, 1 + static_cast<int>(size / 10000));
        const Partitions partitions(data, size, groups.mask, log2_partitions(size), threads);
        std::vector<std::vector<Complex>> partial(partitions.start.size() - 1);
        in_parallel(partial.size(), threads, [&](std::size_t p) {
            // chain the configurations of every environment, then sum over the pairs in each chain
            const std::size_t begin = partitions.start[p], members = partitions.start[p + 1] - begin;
            RowOfEnvironment rows(members);
            std::vector<std::int64_t> last, previous(members);
            partial[p].assign(total.size(), 0);
            for (std::size_t i = 0; i < members; ++i) {
                const std::size_t position = partitions.member[begin + i];
                const std::size_t row = rows.find_or_add(data[position] & ~groups.mask), label = groups.label(data[position]);
                if (row == last.size()) last.push_back(-1);
                previous[i] = last[row];
                last[row] = static_cast<std::int64_t>(i);
                partial[p][label * dimension + label] += std::norm(values[position]);
                for (std::int64_t j = previous[i]; j >= 0; j = previous[j]) {
                    const std::size_t other = partitions.member[begin + j], other_label = groups.label(data[other]);
                    const Complex value = values[position] * std::conj(values[other]);
                    partial[p][label * dimension + other_label] += value;
                    partial[p][other_label * dimension + label] += std::conj(value);
                }
            }
        });
        for (const auto& part : partial)
            for (std::size_t i = 0; i < total.size(); ++i) total[i] += part[i];
    }
    const auto side = static_cast<py::ssize_t>(dimension);
    Amplitudes result({side, side});
    std::copy(total.begin(), total.end(), result.mutable_data());
    return result;
}

}  // namespace

PYBIND11_MODULE(_compiled_kernel, module) {
    module.doc() = "Inner loops of the evolution kernel";
    module.def("apply_and_select", &apply_and_select);
    module.def("density_matrix", &density_matrix);
}
