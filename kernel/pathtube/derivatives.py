"""How a product of gates changes when a term is added to the Hamiltonian they were made from."""
import numpy as np

from .compiler import SWAP, is_diagonal, multiply_by_gate


def derivative_of_product(gates, places, dimension, perturbation_matrices):
    """d(product of the gates)/d(strength) when `strength * perturbation` is added to the Hamiltonian; None if no gate depends on it.
    places(qubits) are the positions of the qubits in the register of the given dimension, perturbation_matrices is {qubits: matrix}."""
    product, change, touched = np.eye(dimension, dtype=complex), 0, False
    for gate in gates:
        positions = places(gate.qubits)
        change = multiply_by_gate(gate.matrix, positions, change) if touched else 0
        perturbation = matching(perturbation_matrices, gate)
        if perturbation is not None:
            derivative = derivative_of_exponential(gate.generator.hamiltonian, perturbation, gate.generator.duration)
            change = change + multiply_by_gate(derivative, positions, product)
            touched = True
        product = multiply_by_gate(gate.matrix, positions, product)
    return change if touched else None


def matching(perturbation_matrices, gate):
    """The part of the perturbation that acts on exactly the qubits of the gate, in the gate's order of qubits."""
    if gate.generator is None:
        return None
    if gate.qubits in perturbation_matrices:
        return perturbation_matrices[gate.qubits]
    if gate.qubits[::-1] in perturbation_matrices:
        return SWAP @ perturbation_matrices[gate.qubits[::-1]] @ SWAP
    return None


def derivative_of_exponential(hamiltonian, perturbation, duration):
    """d/ds exp(-i duration (hamiltonian + s perturbation)) at s = 0."""
    energies, vectors = np.linalg.eigh(hamiltonian)
    phases = np.exp(-0.5j * duration * energies)
    ratios = -1j * duration * phases[:, None] * phases[None, :] * np.sinc(duration * (energies[:, None] - energies[None, :]) / (2 * np.pi))
    return vectors @ ((vectors.conj().T @ perturbation @ vectors) * ratios) @ vectors.conj().T


def diagonal_terms_that_change(perturbation_matrices, gates):
    """The qubits (in ascending order) of the diagonal gates that would no longer be diagonal with the perturbation. In a time step such gates
    follow each other in an order that makes no difference only as long as all of them are diagonal. The derivative is then the mean of
    those for the order and for its reverse, and as accurate as the value."""
    changing = {tuple(sorted(qubits)) for qubits, matrix in perturbation_matrices.items() if not is_diagonal(matrix)}
    known = {(id(gate.matrix), tuple(sorted(gate.qubits))): gate.matrix for gate in gates if gate.generator is not None}
    return frozenset(qubits for (_, qubits), matrix in known.items() if qubits in changing and is_diagonal(matrix))
