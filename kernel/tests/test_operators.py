import numpy as np
import pytest

import pathtube as pt


def random_operator(qubits, generator, number_of_terms=6):
    families = [qubits.pauli_x, qubits.pauli_y, qubits.pauli_z]
    total = 0
    for _ in range(number_of_terms):
        term = generator.normal()
        for qubit in range(len(qubits)):
            letter = generator.integers(4)
            if letter:
                term = term * families[letter - 1][qubit]
        total = total + term
    return total


def test_products_and_sums_agree_with_matrices():
    qubits, generator = pt.Qubits(3), np.random.default_rng(1)
    first, second = random_operator(qubits, generator), random_operator(qubits, generator)
    everything = range(3)
    assert np.allclose((first * second).matrix(everything), first.matrix(everything) @ second.matrix(everything))
    assert np.allclose((first - 2 * second + 1).matrix(everything),
                       first.matrix(everything) - 2 * second.matrix(everything) + np.eye(8))
    assert np.allclose((1 - first).matrix(everything), np.eye(8) - first.matrix(everything))


def test_first_qubit_is_most_significant():
    qubits = pt.Qubits(2)
    assert np.allclose(np.diag(qubits.pauli_z[0].matrix((0, 1))), [1, 1, -1, -1])


def test_families_can_be_summed():
    qubits = pt.Qubits(4)
    assert len(sum(qubits.pauli_x).terms) == 4
    with pytest.raises(IndexError):
        qubits.pauli_x[4]


def test_wrong_input_is_reported():
    qubits = pt.Qubits(2)
    with pytest.raises(ValueError, match="Hermitian"):
        pt.expectation(1j * qubits.pauli_x[0], qubits.all_zeros())
    with pytest.raises(ValueError, match="Hermitian"):
        pt.time_evolution(1j * qubits.pauli_x[0], duration=1.0)
    with pytest.raises(ValueError, match="unitary"):
        pt.gates.unitary([[1, 0], [0, 2]], 0)
    with pytest.raises(ValueError, match="qubit 5"):
        pt.expectation(pt.Qubits(6).pauli_x[5], qubits.all_zeros())


def test_slices_of_a_family():
    z = pt.Qubits(5).pauli_z
    assert sum(z[1:3]).terms == (z[1] + z[2]).terms and len(z[:]) == 5


def test_units_do_not_matter():
    """What cancels is dropped, and what is small because of the units is not."""
    qubits = pt.Qubits(4)
    x, z = qubits.pauli_x, qubits.pauli_z
    assert not (0.1 * x[0] + 0.2 * x[0] - 0.3 * x[0]).terms and not (x[0] * z[0] + z[0] * x[0]).terms
    hamiltonian = 2.0 * sum(x) + 0.9 * sum(z[i] * z[i + 1] for i in range(3))
    values = [pt.expectation(z[1], qubits.all_zeros(), pt.time_evolution(unit * hamiltonian, 0.7 / unit)).compute().value
              for unit in (1, 1e-20, 1e20)]
    assert np.allclose(values, values[0], atol=1e-9)
    assert not (1e-20 * hamiltonian + 1e-21j * x[0]).is_hermitian()
