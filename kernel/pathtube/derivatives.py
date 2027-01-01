"""How a product of gates changes when a term is added to the Hamiltonian they were made from."""
import numpy as np

from .compiler import SWAP, conserved_axes, multiply_by_gate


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
    if gate.generator is None or gate.generator.is_a_field:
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


def commuting_terms_that_change(perturbation_matrices, gates):
    """The qubits (in ascending order) of the gates that commute with a Pauli matrix on one of their qubits, but would not with the perturbation.
    For the value, such a gate may not matter (see compiler.keep_causal_cone), although its change does. If the gate is diagonal, it is also one
    of several that follow each other within a time step in an order that makes no difference only as long as all of them are diagonal. The
    derivative is then the mean of those for the order and for its reverse, and as accurate as the value. At special angles a gate commutes with a
    Pauli matrix although its Hamiltonian does not; then its change does not commute either."""
    known = {(id(gate.matrix), gate.qubits): gate for gate in gates if gate.generator is not None}
    changing = set()
    for gate in known.values():
        perturbation = matching(perturbation_matrices, gate)
        if perturbation is not None:
            of_gate, of_hamiltonian, of_change = map(conserved_axes, (gate.matrix, gate.generator.hamiltonian, perturbation))
            if not all(axes <= given & added for axes, given, added in zip(of_gate, of_hamiltonian, of_change)):
                changing.add(tuple(sorted(gate.qubits)))
    return frozenset(changing)
