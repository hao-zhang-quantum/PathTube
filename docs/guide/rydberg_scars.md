# Quantum many-body scars

A chain of atoms in optical tweezers, excited by a laser to Rydberg states, was expected to reach thermal equilibrium after a short time. In 2017 an experiment with 51 atoms found lasting oscillations when every second atom was excited at the beginning, and none for most other states. The effect was named a quantum many-body scar. This program follows the chain through two returns.

- System: Rydberg atoms
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: average over all sites
- Size: 11 atoms
- Compared with: matrix diagonalization
- Paper: [H. Bernien et al., Probing many-body dynamics on a 51-atom quantum simulator, Nature 551, 579 (2017)](https://doi.org/10.1038/nature24622)

## Model

The laser drives every atom between the ground state $|0\rangle$ and the Rydberg state $|1\rangle$ with the Rabi frequency $\Omega$, and atoms in the Rydberg state repel each other:

$$
H = \frac{\Omega}{2} \sum_i X_i + \sum_{i<j} \frac{V}{|i-j|^6} \, n_i n_j, \qquad n_i = \frac{1 - Z_i}{2}
$$

In the experiment $V = 2\pi \times 24$ MHz between neighbours and $\Omega = 2\pi \times 2$ MHz, so that $V = 12\,\Omega$. The program keeps the couplings up to the third neighbour, and the next one is only $0.003\,\Omega$. Two neighbours can then hardly be excited together, which is called the blockade.

The time is given in Rabi periods $2\pi/\Omega$.

## Observable

The measured value is the share of neighbours in the same state among the $N = 11$ atoms. It is 0 if every second atom is excited:

$$
S = \frac{1}{N - 1} \sum_i \frac{1 + \langle Z_i Z_{i+1} \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

ATOMS, REPULSION, REACH = 11, 12.0, 3                   # energies in units of the Rabi frequency
PERIOD = 2 * np.pi
TIMES = (0.375, 0.75, 1.125, 1.5, 2.25, 3.0)            # in Rabi periods

qubits = pt.Qubits(pt.Chain(ATOMS))
x, z = qubits.pauli_x, qubits.pauli_z
excited = [(1 - z[atom]) / 2 for atom in range(ATOMS)]
pairs = [(i, j) for i in range(ATOMS) for j in range(i + 1, min(i + REACH + 1, ATOMS))]
hamiltonian = sum(x) / 2 + sum(REPULSION / (j - i) ** 6 * excited[i] * excited[j] for i, j in pairs)

first_state = [(atom + 1) % 2 for atom in range(ATOMS)]                        # 1, 0, 1, 0, ...
same = sum((1 + z[atom] * z[atom + 1]) / 2 for atom in range(ATOMS - 1)) / (ATOMS - 1)


def share_of_equal_neighbours(time):
    evolution = pt.time_evolution(hamiltonian, time * PERIOD, time_step=0.01)
    problem = pt.expectation(same, qubits.computational_basis_state(first_state), evolution)
    return problem.compute(target_error=0.01)


def exact(times):
    """The same from a matrix for all 2048 states of the atoms."""
    states = np.arange(2 ** ATOMS)
    occupied = (states[:, None] >> np.arange(ATOMS)) & 1
    energies = sum(REPULSION / (j - i) ** 6 * occupied[:, i] * occupied[:, j] for i, j in pairs)
    matrix = np.diag(energies.astype(float))
    for atom in range(ATOMS):
        matrix[states, states ^ (1 << atom)] = 1 / 2
    levels, waves = np.linalg.eigh(matrix)
    start = waves[sum(state << atom for atom, state in enumerate(first_state))]
    equal = np.mean(occupied[:, 1:] == occupied[:, :-1], axis=1)
    return [np.abs(waves @ (np.exp(-1j * levels * time * PERIOD) * start)) ** 2 @ equal
            for time in times]


if __name__ == "__main__":
    print("Rabi periods   equal neighbours   estimated error   exact")
    for time, reference in zip(TIMES, exact(TIMES)):
        result = share_of_equal_neighbours(time)
        print(f"{time:.3f}          {result.value:.4f}"
              f"             {result.estimated_error:.4f}            {reference:.4f}")
```

## Output

Printed by this program in 6 s on a CPU.

```text
Rabi periods   equal neighbours   estimated error   exact
0.375          0.6584             0.0005            0.6584
0.750          0.1083             0.0011            0.1082
1.125          0.5603             0.0012            0.5601
1.500          0.2103             0.0016            0.2104
2.250          0.2691             0.0016            0.2696
3.000          0.3171             0.0017            0.3176
```

## Why the result is right

The exact column diagonalizes the Hamiltonian as a matrix with 2048 rows. It shares the Hamiltonian and the first state with the program, and has no time step.

The share of equal neighbours is small after 0.75 and 1.5 Rabi periods. At 0.75 the excited and the other atoms have exchanged their places, and at 1.5 the first state has returned in part. C. Turner et al., Nature Physics 14, 745 (2018), found the same time in the limit of a perfect blockade: 2.35 for $\Omega = 2$, which is 0.75 Rabi periods. The experiment itself reports a return after 1.38 Rabi periods.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### All atoms in the ground state

The same chain from a state without excited atoms. The share of equal neighbours oscillates here too, but less with every period: between 0.27 and 0.55 from one to two Rabi periods, and between 0.36 and 0.50 from two to three. The program prints more times to show it.

```diff
-first_state = [(atom + 1) % 2 for atom in range(ATOMS)]                        # 1, 0, 1, 0, ...
+first_state = [0] * ATOMS

-TIMES = (0.375, 0.75, 1.125, 1.5, 2.25, 3.0)            # in Rabi periods
+TIMES = (0.6875, 1.0, 1.375, 1.6875, 2.0, 2.375, 2.6875, 3.0)
```

Output (9 s):

```text
Rabi periods   equal neighbours   estimated error   exact
0.688          0.6719             0.0009            0.6718
1.000          0.2697             0.0013            0.2697
1.375          0.5465             0.0013            0.5462
1.688          0.3335             0.0013            0.3337
2.000          0.5037             0.0013            0.5037
2.375          0.3607             0.0013            0.3611
2.688          0.4882             0.0013            0.4883
3.000          0.3904             0.0013            0.3902
```

### 51 atoms

The length of the chain in the experiment. A pair in the middle is measured here, up to the time at which the atoms have exchanged their places. The program does not need the whole chain for it, because a pair depends only on the atoms around it. The exact column is not possible for this size.

```diff
-ATOMS, REPULSION, REACH = 11, 12.0, 3                   # energies in units of the Rabi frequency
+ATOMS, REPULSION, REACH = 51, 12.0, 3

-TIMES = (0.375, 0.75, 1.125, 1.5, 2.25, 3.0)            # in Rabi periods
+TIMES = (0.25, 0.5, 0.75)

-same = sum((1 + z[atom] * z[atom + 1]) / 2 for atom in range(ATOMS - 1)) / (ATOMS - 1)
+same = (1 + z[25] * z[26]) / 2

-    for time, reference in zip(TIMES, exact(TIMES)):
+    for time, reference in zip(TIMES, [np.nan] * 3):
```

Output (17 s):

```text
Rabi periods   equal neighbours   estimated error   exact
0.250          0.4618             0.0005            nan
0.500          0.5241             0.0090            nan
0.750          0.1178             0.0054            nan
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
