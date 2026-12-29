# /// script
# dependencies = ["pathtube"]
# ///
"""The nodes of a graph are to be coloured with two colours so that as many edges as possible join different colours. This problem, MaxCut, is hard for
large graphs. In 2014 Farhi, Goldstone and Gutmann proposed a circuit that finds good solutions with few gates, and its idea is behind most quantum optimization
today. This program computes the fraction of edges that one and two layers of the circuit cut on a graph with three edges at each node."""
import numpy as np
import pathtube as pt

NODES = 30
JUMPS = [-13, -9, 7, -7, 9, 13]               # each node has one edge across the ring
EDGES = [(node, (node + 1) % NODES) for node in range(NODES)]
EDGES += [(node, (node + JUMPS[node % 6]) % NODES)
          for node in range(NODES) if node < (node + JUMPS[node % 6]) % NODES]

# The best angles gamma and beta for every number of layers, and the fraction in the paper
ANGLES = {1: ([0.6155], [0.3927]), 2: ([0.4878, 0.8979], [0.5550, 0.2924])}
PUBLISHED = {1: 0.6924, 2: 0.7559}

qubits = pt.Qubits(NODES)
x, z = qubits.pauli_x, qubits.pauli_z


def fraction(gammas, betas, edge=EDGES[0]):
    """The probability that the ends of an edge have different values."""
    gates = []
    for gamma, beta in zip(gammas, betas):
        gates += [pt.gates.rotation_zz(i, j, -gamma) for i, j in EDGES]
        gates += [pt.gates.rotation_x(node, 2 * beta) for node in range(NODES)]
    plus = qubits.product_state([[1, 1]] * NODES)
    cut = (1 - z[edge[0]] * z[edge[1]]) / 2
    return pt.expectation(cut, plus, pt.Circuit(gates))


if __name__ == "__main__":
    print(f"{len(EDGES)} edges")
    print("layers   qubits that matter   fraction   published")
    for layers, angles in ANGLES.items():
        problem = fraction(*angles)
        needed = problem.simulation_plan().active_qubits
        cut = problem.compute().value
        print(f"{layers}        {needed:<20} {cut:.6f}   {PUBLISHED[layers]}")
