"""Quantum optimization (QAOA) of MaxCut on a random graph of 48 nodes with three edges each. No lattice is needed: every edge depends only on
the qubits in its causal cone, and PathTube finds them."""
import random

import pathtube as pt

NODES = 48
ANGLES = {1: ([0.6155], [0.3927]), 2: ([0.4878, 0.8979], [0.5550, 0.2924])}       # phase and mixing angles of every layer


def random_graph(seed=3):
    """Join 3 stubs per node at random until no edge is a loop or occurs twice."""
    generator = random.Random(seed)
    while True:
        stubs = [node for node in range(NODES) for _ in range(3)]
        generator.shuffle(stubs)
        edges = {tuple(sorted(pair)) for pair in zip(stubs[::2], stubs[1::2])}
        if len(edges) == 3 * NODES // 2 and all(i != j for i, j in edges):
            return sorted(edges)


def cut(edges, edge, layers):
    """The probability that the two ends of the edge are on different sides."""
    qubits = pt.Qubits(NODES)
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = None
    for phase, mixing in zip(*ANGLES[layers]):
        layer = pt.time_evolution(-sum(z[i] * z[j] for i, j in edges) / 2, phase).then(pt.time_evolution(sum(x), mixing))
        evolution = evolution.then(layer) if evolution else layer
    return pt.expectation((1 - z[edge[0]] * z[edge[1]]) / 2, qubits.product_state([[1, 1]] * NODES), evolution)


if __name__ == "__main__":
    edges = random_graph()
    for layers in (1, 2):
        problems = [cut(edges, edge, layers) for edge in edges]
        total = sum(problem.compute(target_error=0.001).value for problem in problems)
        print(f"{layers} layer(s): {total:.2f} of {len(edges)} edges are cut on average ({total / len(edges):.4f} of them), "
              f"at most {max(problem.simulation_plan().active_qubits for problem in problems)} of {NODES} qubits matter for an edge")
