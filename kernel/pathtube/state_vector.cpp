// Complete quantum states of a small number of qubits, for Python: evolution, expectation values and derivatives.
//
// The configurations are numbered in basis.h, the gates are read in gates.h and applied in stages.h, chunks.h
// and evolution.h, and Pauli strings are measured in measurement.h. The results do not depend on the number of threads.

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "evolution.h"
#include "measurement.h"
#include "way_back.h"

namespace py = pybind11;
using namespace pathtube;
using Amplitudes = py::array_t<Complex, py::array::c_style>;
using Matrices = py::array_t<Complex, py::array::c_style | py::array::forcecast>;
using Integers = py::array_t<std::int64_t, py::array::c_style>;
using Pairs = std::vector<std::pair<int, int>>;
using Masks = std::vector<std::uint64_t>;

namespace {

const Complex* checked(const Basis& basis, const Amplitudes& amplitudes) {
    if (amplitudes.ndim() != 1 || amplitudes.shape(0) != basis.size()) throw std::invalid_argument("the state does not belong to this basis");
    return amplitudes.data();
}

void check_matrices(const Matrices& matrices) {
    if (matrices.ndim() != 3 || matrices.shape(1) != 4 || matrices.shape(2) != 4) throw std::invalid_argument("the matrices must be 4 x 4");
}

// psi <- gates psi. For qubits (first, second), the rows of a matrix are numbered by 2 * (value of first) + (value of second). The matrix of a
// gate on one qubit, (qubit, qubit), is in the upper left corner.
void apply(const Basis& basis, Amplitudes& amplitudes, const Pairs& pairs, const Matrices& matrices, int threads) {
    checked(basis, amplitudes);
    check_matrices(matrices);
    if (matrices.shape(0) != static_cast<py::ssize_t>(pairs.size())) throw std::invalid_argument("one matrix is needed for every pair of qubits");
    Complex* psi = amplitudes.mutable_data();
    std::vector<Gate> gates;
    for (std::size_t g = 0; g < pairs.size(); ++g) gates.push_back(read_gate(basis, pairs[g].first, pairs[g].second, matrices.data() + 16 * g));
    py::gil_scoped_release release;
    Evolver{basis}(psi, joined(basis, gates.data(), gates.data() + gates.size()), threads);
}

// Gates on the qubits pairs[g] with the matrices matrices[matrix_of[g]], and strings that are measured after the first ends[0], ends[1], ...
// of them
struct Schedule {
    static constexpr std::size_t GATES_AT_ONCE = 8192;       // they take 0.3 kB each when they are read
    std::vector<std::int64_t> pairs, matrix_of;
    std::vector<std::size_t> ends;
    std::vector<PauliString> strings;

    Schedule(const Integers& pairs_, const Integers& matrix_of_, const std::vector<std::size_t>& ends_, const Masks& flips, const Masks& signs,
             const Matrices& matrices)
        : pairs(pairs_.data(), pairs_.data() + pairs_.size()), matrix_of(matrix_of_.data(), matrix_of_.data() + matrix_of_.size()), ends(ends_),
          strings(read_strings(flips, signs)) {
        check_matrices(matrices);
        if (pairs_.ndim() != 2 || pairs_.shape(1) != 2 || matrix_of_.ndim() != 1 || pairs.size() != 2 * matrix_of.size() ||
            std::any_of(matrix_of.begin(), matrix_of.end(), [&](std::int64_t number) { return number < 0 || number >= matrices.shape(0); }) ||
            (!ends.empty() && ends.back() > matrix_of.size()))
            throw std::invalid_argument("no such gates");
        if (!std::is_sorted(ends.begin(), ends.end())) throw std::invalid_argument("the times must not decrease");
    }

    py::array_t<double> room_for_values() const {
        return py::array_t<double>({static_cast<py::ssize_t>(ends.size()), static_cast<py::ssize_t>(strings.size())});
    }

    std::vector<Gate> gates(const Basis& basis, const Complex* matrices, std::size_t begin, std::size_t end) const {
        std::vector<Gate> found;
        for (std::size_t g = begin; g < end; ++g)
            found.push_back(read_gate(basis, pairs[2 * g], pairs[2 * g + 1], matrices + 16 * matrix_of[g]));
        return found;
    }

    // Applies the gates, and writes the values of all strings (columns) after every end (rows).
    void run(const Basis& basis, Complex* psi, const Complex* matrices, int threads, double* row) const {
        Evolver evolver(basis);
        const Measurement measure(basis, strings);
        std::size_t start = 0;
        for (const std::size_t end : ends) {
            for (; start < end; start = std::min(start + GATES_AT_ONCE, end)) {
                const std::vector<Gate> next = gates(basis, matrices, start, std::min(start + GATES_AT_ONCE, end));
                evolver(psi, joined(basis, next.data(), next.data() + next.size()), threads);
            }
            measure(psi, threads, row);
            row += strings.size();
        }
    }
};

py::array_t<double> evolve(const Basis& basis, Amplitudes& amplitudes, const Integers& pairs, const Integers& matrix_of, const Matrices& matrices,
                           const std::vector<std::size_t>& ends, const Masks& flips, const Masks& signs, int threads) {
    checked(basis, amplitudes);
    const Schedule schedule(pairs, matrix_of, ends, flips, signs, matrices);
    py::array_t<double> values = schedule.room_for_values();
    Complex* psi = amplitudes.mutable_data();
    double* rows = values.mutable_data();
    const Complex* entries = matrices.data();
    py::gil_scoped_release release;
    schedule.run(basis, psi, entries, threads, rows);
    return values;
}

// The product of states[qubit][value]. With a fixed number of ones, every qubit has a definite value.
std::vector<Complex> product_state(const Basis& basis, const std::vector<Complex>& states) {
    std::vector<Complex> psi(static_cast<std::size_t>(basis.size()));
    if (basis.conserving()) {
        std::uint64_t configuration = 0;
        for (int qubit = 0; qubit < basis.qubits(); ++qubit)
            if (std::norm(states[2 * qubit + 1]) > 0.25) configuration |= std::uint64_t{1} << qubit;
        if (basis.index(configuration) < 0) throw std::invalid_argument("the state does not have the right number of ones");
        psi[basis.index(configuration)] = 1;
        return psi;
    }
    psi[0] = 1;
    for (int qubit = 0; qubit < basis.qubits(); ++qubit)
        for (std::size_t low = 0, size = std::size_t{1} << qubit; low < size; ++low) {
            psi[low + size] = times(psi[low], states[2 * qubit + 1]);
            psi[low] = times(psi[low], states[2 * qubit]);
        }
    return psi;
}

// Many problems at once, each one with its number of ones (-1: any), the states of the qubits, and the arguments of evolve(). The threads work
// on different problems, or together if there is only one.
std::vector<py::array_t<double>> evolve_products(const py::list& problems, const Matrices& matrices, int threads) {
    struct Problem {
        int ones;
        std::vector<Complex> states;
        Schedule schedule;
        double* values;
    };
    std::vector<Problem> found;
    std::vector<py::array_t<double>> values;
    for (const py::handle& item : problems) {
        const auto [ones, states, pairs, matrix_of, ends, flips, signs] =
            item.cast<std::tuple<int, Matrices, Integers, Integers, std::vector<std::size_t>, Masks, Masks>>();
        if (states.ndim() != 2 || states.shape(1) != 2) throw std::invalid_argument("every qubit needs a state with two amplitudes");
        Schedule schedule(pairs, matrix_of, ends, flips, signs, matrices);
        values.push_back(schedule.room_for_values());
        found.push_back({ones, {states.data(), states.data() + states.size()}, std::move(schedule), values.back().mutable_data()});
    }
    const Complex* entries = matrices.data();
    py::gil_scoped_release release;
    in_parallel(found.size(), threads, [&](std::size_t k) {
        const Problem& problem = found[k];
        const Basis basis(static_cast<int>(problem.states.size() / 2), problem.ones);
        std::vector<Complex> psi = product_state(basis, problem.states);
        problem.schedule.run(basis, psi.data(), entries, found.size() == 1 ? threads : 1, problem.values);
    });
    return values;
}

std::vector<double> expectation_values(const Basis& basis, const Amplitudes& amplitudes, const Masks& flips, const Masks& signs, int threads) {
    const Complex* psi = checked(basis, amplitudes);
    std::vector<double> values(flips.size());
    py::gil_scoped_release release;
    Measurement(basis, read_strings(flips, signs))(psi, threads, values.data());
    return values;
}

// sum of coefficient * string |psi>
Amplitudes apply_strings(const Basis& basis, const Amplitudes& amplitudes, const Masks& flips, const Masks& signs,
                         const std::vector<double>& coefficients, int threads) {
    const Complex* psi = checked(basis, amplitudes);
    const std::vector<PauliString> strings = read_strings(flips, signs);
    if (coefficients.size() != strings.size()) throw std::invalid_argument("every string needs a coefficient");
    Amplitudes result(static_cast<py::ssize_t>(basis.size()));
    Complex* out = result.mutable_data();
    py::gil_scoped_release release;
    basis.for_tasks(threads, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t block = begin; block < end; ++block) {
            Complex* target = out + basis.start(block);
            const auto& members = basis.members_of(block);
            std::fill_n(target, members.size(), Complex(0));
            for (std::size_t k = 0; k < strings.size(); ++k) {
                const PauliString& string = strings[k];
                const std::uint64_t flip_low = basis.low_part(string.flip), partner_high = basis.high(block) ^ (string.flip >> basis.low_bits());
                const std::int64_t partner_block = basis.find_block(partner_high);
                if (partner_block < 0) continue;
                const int partner_kind = basis.kind_of(partner_high), parity = ones_in(partner_high & (string.sign >> basis.low_bits()));
                const Complex factor = coefficients[k] * string.phase, *from = psi + basis.start(partner_block);
                for (std::size_t r = 0; r < members.size(); ++r) {
                    const std::uint64_t partner_low = members[r] ^ flip_low;
                    if (basis.conserving() && ones_in(partner_low) != partner_kind) continue;
                    const Complex added = times(factor, from[basis.rank(partner_low)]);
                    target[r] += (parity + ones_in(partner_low & string.sign)) % 2 ? -added : added;
                }
            }
        }
    });
    return result;
}

// Applies gates on two qubits to both states. Before each of them, <bra| M |ket> = sum of M[a][b] T[a][b] for any matrix M on its qubits (first,
// second). Returns the sum of the T of all gates with the same number matrix_of[g]; these gates act on the same qubits.
Matrices carry_back(const Basis& basis, Amplitudes& bra, Amplitudes& ket, const Integers& pairs, const Integers& matrix_of, const Matrices& matrices,
                    int threads) {
    checked(basis, bra);
    checked(basis, ket);
    const Schedule schedule(pairs, matrix_of, {}, {}, {}, matrices);
    std::vector<std::pair<std::int64_t, std::int64_t>> qubits(static_cast<std::size_t>(matrices.shape(0)), {-1, -1});     // of every matrix
    for (std::size_t g = 0; g < schedule.matrix_of.size(); ++g) {
        const std::pair<std::int64_t, std::int64_t> pair{schedule.pairs[2 * g], schedule.pairs[2 * g + 1]};
        auto& known = qubits[schedule.matrix_of[g]];
        if (pair.first == pair.second) throw std::invalid_argument("the gates must act on two qubits");
        if (known.first >= 0 && known != pair) throw std::invalid_argument("gates with the same number must act on the same qubits");
        known = pair;
    }
    Complex *left = bra.mutable_data(), *right = ket.mutable_data();
    const Complex* entries = matrices.data();
    std::vector<Matrix> totals(static_cast<std::size_t>(matrices.shape(0)), Matrix{});
    {
        py::gil_scoped_release release;
        WayBack back(basis);
        for (std::size_t start = 0; start < schedule.matrix_of.size(); start += Schedule::GATES_AT_ONCE) {
            const std::size_t end = std::min(start + Schedule::GATES_AT_ONCE, schedule.matrix_of.size());
            back(left, right, schedule.gates(basis, entries, start, end), schedule.matrix_of.data() + start, totals, threads);
        }
    }
    Matrices result({static_cast<py::ssize_t>(totals.size()), py::ssize_t{4}, py::ssize_t{4}});
    Complex* out = result.mutable_data();
    for (std::size_t k = 0; k < totals.size(); ++k)
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 4; ++column)
                *out++ = totals[k][qubits[k].first < qubits[k].second ? 4 * EXCHANGED[row] + EXCHANGED[column] : 4 * row + column];
    return result;
}

}  // namespace

PYBIND11_MODULE(_state_vector, module) {
    module.doc() = "Complete quantum states of a small number of qubits";
    py::class_<Basis>(module, "Basis")
        .def(py::init<int, int>())
        .def_property_readonly("size", &Basis::size)
        .def("index", &Basis::index)
        .def("apply", &apply)
        .def("evolve", &evolve)
        .def("expectation_values", &expectation_values)
        .def("apply_strings", &apply_strings)
        .def("carry_back", &carry_back);
    module.def("evolve_products", &evolve_products);
}
