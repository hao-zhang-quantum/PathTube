# Edge states of the SSH chain

The simplest topological insulator is a chain whose bonds are alternately weak and strong. If it ends with a weak bond, there is a state at the end whose energy lies in the middle of the gap, and a particle that is placed there remains. If it ends with a strong bond, the state is missing and the particle leaves. This program computes the probability that the particle is still at the end.

- System: one particle on a lattice
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 40 sites
- Compared with: matrix diagonalization

## Model

In the model of Su, Schrieffer and Heeger, a particle hops with amplitude $v$ inside a cell of two sites and with amplitude $w$ from one cell to the next:

$$
H = -v \sum_{c} \left( |c, A\rangle\langle c, B| + \mathrm{h.c.} \right) - w \sum_{c} \left( |c, B\rangle\langle c + 1, A| + \mathrm{h.c.} \right)
$$

The chain begins with the bond $v$. For $v < w$ there is an edge state. It lives on the sites $A$ only, and its amplitude changes by the factor $-v/w$ from cell to cell. Every site is one qubit, $|1\rangle$ with the particle and $|0\rangle$ without.

## Observable

The particle starts on the first site of the chain. The measured value is the probability that it is still there at the time $t$:

$$
P(t) = \frac{1 - \langle Z_{\mathrm{first}} \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, END = 40, 0

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
at_the_end = qubits.computational_basis_state([int(site == END) for site in range(SITES)])


def bonds(v, w):
    """The strength of every bond, from the end on."""
    return [v if site % 2 == 0 else w for site in range(SITES - 1)]


def remains(v, w, time):
    """The probability that the particle is still at the end."""
    hamiltonian = -sum(strength / 2 * (x[i] * x[i + 1] + y[i] * y[i + 1])
                       for i, strength in enumerate(bonds(v, w)))
    evolution = pt.time_evolution(hamiltonian, time)
    return pt.expectation((1 - z[END]) / 2, at_the_end, evolution).compute(target_error=1e-3)


def exact(v, w, time):
    """The same from a matrix with one row for every site."""
    matrix = -np.diag(bonds(v, w), 1) - np.diag(bonds(v, w), -1)
    energies, states = np.linalg.eigh(matrix)
    return abs(np.sum(states[END] ** 2 * np.exp(-1j * energies * time))) ** 2


if __name__ == "__main__":
    print("v     w     time   remains   estimated error   exact")
    for v, w in ((0.5, 1.0), (1.0, 1.0), (1.0, 0.5)):
        for time in (2.0, 10.0, 20.0):
            result = remains(v, w, time)
            print(f"{v:.1f}   {w:.1f}   {time:4.0f}   {result.value:.5f}   "
                  f"{result.estimated_error:.0e}             {exact(v, w, time):.5f}")
```

## Output

Printed by this program in less than 1 s on a CPU.

```text
v     w     time   remains   estimated error   exact
0.5   1.0      2   0.45217   3e-04             0.45201
0.5   1.0     10   0.60951   9e-04             0.60908
0.5   1.0     20   0.56910   7e-04             0.56861
1.0   1.0      2   0.00102   5e-04             0.00109
1.0   1.0     10   0.00004   4e-05             0.00004
1.0   1.0     20   0.00004   5e-06             0.00004
1.0   0.5      2   0.09634   3e-04             0.09656
1.0   0.5     10   0.01481   3e-04             0.01482
1.0   0.5     20   0.00027   4e-05             0.00026
```

## Why the result is right

One particle on 40 sites is a matrix with 40 rows. NumPy diagonalizes it, and all values agree to within the estimated error. The two calculations share the list of bonds and nothing else.

The late values also follow from the edge state alone. Its weight on the site at the end is $1 - (v/w)^2$, the rest of the wave leaves, and the probability approaches the square of this weight. For $v = w/2$ that is $0.5625$. The values at $t = 10$ and 20 still oscillate about it, because the rest leaves slowly.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Random bonds

Disorder in the bonds does not remove the edge state, as long as the bonds between the cells remain the stronger ones. Its energy stays at zero, since the bonds connect only sites $A$ with sites $B$. In the other two cases the random bonds reflect the particle, so that it can come back: for $v = 1$ and $w = 0.5$ the probability is 0.003 at $t = 10$ and 0.37 at $t = 20$.

```diff
-    return [v if site % 2 == 0 else w for site in range(SITES - 1)]
+    noise = np.random.default_rng(1).uniform(-0.2, 0.2, SITES - 1)
+    return [(v if site % 2 == 0 else w) + noise[site] for site in range(SITES - 1)]
```

Output (1 s):

```text
v     w     time   remains   estimated error   exact
0.5   1.0      2   0.50861   9e-04             0.50800
0.5   1.0     10   0.73770   9e-04             0.73742
0.5   1.0     20   0.57353   3e-04             0.57341
1.0   1.0      2   0.01117   6e-04             0.01097
1.0   1.0     10   0.00068   4e-04             0.00081
1.0   1.0     20   0.01463   6e-04             0.01442
1.0   0.5      2   0.05093   3e-04             0.05113
1.0   0.5     10   0.00291   3e-04             0.00284
1.0   0.5     20   0.37143   4e-04             0.37148
```

### Start next to the end

The edge state has no weight on the second site. A particle that starts there leaves in all three cases.

```diff
-SITES, END = 40, 0
+SITES, END = 40, 1
```

Output (less than 1 s):

```text
v     w     time   remains   estimated error   exact
0.5   1.0      2   0.27016   1e-05             0.27015
0.5   1.0     10   0.01668   5e-06             0.01668
0.5   1.0     20   0.00099   9e-07             0.00099
1.0   1.0      2   0.46007   4e-05             0.46006
1.0   1.0     10   0.00132   8e-06             0.00132
1.0   1.0     20   0.00064   1e-06             0.00064
1.0   0.5      2   0.27016   1e-05             0.27015
1.0   0.5     10   0.01668   5e-06             0.01668
1.0   0.5     20   0.00099   9e-07             0.00099
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
