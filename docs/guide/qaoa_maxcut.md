# Quantum approximate optimization

The nodes of a graph are to be coloured with two colours so that as many edges as possible join different colours. This problem, MaxCut, is hard for large graphs. In 2014 Farhi, Goldstone and Gutmann proposed a circuit that finds good solutions with few gates, and its idea is behind most quantum optimization today. This program computes the fraction of edges that one and two layers of the circuit cut on a graph with three edges at each node.

- System: qubits of a processor
- Lattice: graph
- Evolution: circuit
- Observable: correlation
- Size: 30 qubits
- Compared with: published values
- Paper: [E. Farhi, J. Goldstone, S. Gutmann, A Quantum Approximate Optimization Algorithm, arXiv:1411.4028 (2014)](https://arxiv.org/abs/1411.4028)

## Model

Every node is a qubit, and the number of edges that join different values is

$$
C = \sum_{\langle ij \rangle} \frac{1 - Z_i Z_j}{2}
$$

The circuit starts with all qubits in $|+\rangle$ and applies $p$ layers with two angles each:

$$
|\gamma, \beta\rangle = e^{-i \beta_p \sum_i X_i} \, e^{-i \gamma_p C} \cdots e^{-i \beta_1 \sum_i X_i} \, e^{-i \gamma_1 C} \, |{+}{+}\cdots{+}\rangle
$$

Whether an edge is cut depends only on the qubits up to $p$ edges away from it. The graph here is the one of Tutte and Coxeter, with 30 nodes and no cycle shorter than eight. The surroundings of each edge are therefore a tree, for which the paper gives the best possible fractions.

## Observable

The measured value is the fraction of the 45 edges that are cut. All edges of this graph are equivalent, so a single edge has the same value:

$$
\frac{\langle C \rangle}{45} = \frac{1 - \langle Z_i Z_j \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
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
```

## Output

Printed by this program in less than 1 s on a CPU.

```text
45 edges
layers   qubits that matter   fraction   published
1        6                    0.692450   0.6924
2        14                   0.755906   0.7559
```

## Why the result is right

The two fractions are those of the paper, which obtained them for $p = 1$ and $p = 2$ from the smallest circuits around one edge. The first is reached on every graph with three edges at each node and no triangles, and the second on graphs with few short cycles. With triangles one layer can cut fewer edges, and the paper then guarantees 0.6924 of the largest possible cut. For one layer there also is a formula for a graph without triangles:

$$
\frac{\langle C \rangle}{\text{edges}} = \frac{1}{2} + \frac{1}{2} \sin 4\beta \, \sin\gamma \, \cos^2\gamma
$$

Its largest value is $1/2 + 1/(3\sqrt 3) = 0.692450$. PathTube follows the complete state of the qubits that matter, so its estimated error is 0. The two calculations share the circuit and nothing else.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### A random graph

Most graphs have a few short cycles, and their edges are not all alike. This change joins 48 nodes at random, with three edges each, and averages over all edges. With two layers the average differs from the published value because of the edges on short cycles.

```diff
-NODES = 30
-JUMPS = [-13, -9, 7, -7, 9, 13]               # each node has one edge across the ring
-EDGES = [(node, (node + 1) % NODES) for node in range(NODES)]
-EDGES += [(node, (node + JUMPS[node % 6]) % NODES)
-          for node in range(NODES) if node < (node + JUMPS[node % 6]) % NODES]
+NODES, EDGES = 48, []
+generator = np.random.default_rng(3)
+while len({tuple(sorted(edge)) for edge in EDGES if edge[0] != edge[1]}) < 3 * NODES // 2:
+    ends = generator.permutation(np.repeat(np.arange(NODES), 3))        # until no edge occurs twice
+    EDGES = [(int(i), int(j)) for i, j in zip(ends[::2], ends[1::2])]

-        problem = fraction(*angles)
-        needed = problem.simulation_plan().active_qubits
-        cut = problem.compute().value
+        problems = [fraction(*angles, edge) for edge in EDGES]
+        needed = max(problem.simulation_plan().active_qubits for problem in problems)
+        cut = np.mean([problem.compute().value for problem in problems])
```

Output (1 s):

```text
72 edges
layers   qubits that matter   fraction   published
1        6                    0.692450   0.6924
2        14                   0.757341   0.7559
```

### Other angles

Angles away from the best ones cut fewer edges. With $\gamma = 0$ the first part of a layer does nothing, and one half of the edges is cut, as for a random colouring.

```diff
-ANGLES = {1: ([0.6155], [0.3927]), 2: ([0.4878, 0.8979], [0.5550, 0.2924])}
+ANGLES = {1: ([0.0], [0.3927]), 2: ([0.4878, 0.8979], [0.2924, 0.5550])}
```

Output (less than 1 s):

```text
45 edges
layers   qubits that matter   fraction   published
1        2                    0.500000   0.6924
2        14                   0.588835   0.7559
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
