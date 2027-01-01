# Quench of the Ising model

In a quench, a system in a simple state suddenly gets a new Hamiltonian. This program starts with a chain of spins that all point up and switches on a transverse field. Pairs of domain walls appear and move apart, and the magnetization decays, even though the dynamics is reversible and has no friction.

- System: interacting spins
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 40 spins
- Compared with: free fermions

## Model

The spins form an Ising chain in a transverse field $h$:

$$
H = -J \sum_i Z_i Z_{i+1} - h \sum_i X_i
$$

At $t = 0$ all spins point up, which is a ground state for $h = 0$. A domain wall moves with a velocity of at most $2h$ if $h \le J$, and the ends of the chain have no influence before walls from there arrive in the middle.

## Observable

The order parameter is the magnetization. It is measured on the spin $m$ in the middle of the chain:

$$
M(t) = \langle Z_m(t) \rangle, \qquad Z_m(t) = e^{iHt} \, Z_m \, e^{-iHt}
$$

The Jordan-Wigner transformation turns this chain into free fermions. The magnetization remains a difficult observable, because it becomes a product of two fermion operators for each site up to the middle.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SPINS, COUPLING = 40, 1.0
MIDDLE = SPINS // 2

qubits = pt.Qubits(pt.Chain(SPINS))
x, z = qubits.pauli_x, qubits.pauli_z


def hamiltonian(field):
    return -COUPLING * sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - field * sum(x)


def magnetization(field, time):
    evolution = pt.time_evolution(hamiltonian(field), time)
    return pt.expectation(z[MIDDLE], qubits.all_zeros(), evolution).compute(target_error=0.003)


def exact(field, time):
    """The absolute value of <Z> from free fermions, with two Majorana operators for each spin."""
    size = 2 * (SPINS + 1)                              # one more spin, which never moves
    rates, start = np.zeros((size, size)), np.zeros((size, size))
    for spin in range(1, SPINS + 1):
        rates[2 * spin, 2 * spin + 1] = 2 * field
    for spin in range(1, SPINS):
        rates[2 * spin + 1, 2 * spin + 2] = -2 * COUPLING
    for spin in range(SPINS):
        start[2 * spin + 1, 2 * spin + 2] = 1
    levels, waves = np.linalg.eigh(1j * (rates - rates.T))
    rotation = (waves @ (np.exp(-1j * levels * time)[:, None] * waves.conj().T)).real
    pairs = rotation @ (start - start.T) @ rotation.T
    string = slice(1, 2 * MIDDLE + 3)                   # from the additional spin to the middle
    return np.sqrt(abs(np.linalg.det(pairs[string, string])))


if __name__ == "__main__":
    print("field     time    <Z>       estimated error   exact")
    for field in (0.5, 1.0):
        for time in (1.0, 2.0, 4.0):
            result = magnetization(field, time)
            print(f"{field:.1f} J   {time:3.0f}/J    {result.value:.4f}    "
                  f"{result.estimated_error:.4f}            {exact(field, time):.4f}")
```

## Output

Printed by this program in 3 s on a CPU.

```text
field     time    <Z>       estimated error   exact
0.5 J     1/J    0.8682    0.0005            0.8681
0.5 J     2/J    0.8655    0.0028            0.8653
0.5 J     4/J    0.7576    0.0013            0.7573
1.0 J     1/J    0.3435    0.0020            0.3433
1.0 J     2/J    0.0966    0.0020            0.0965
1.0 J     4/J    0.0074    0.0014            0.0075
```

## Why the result is right

The exact column uses the free fermions. Each spin becomes two Majorana operators, and their products in pairs rotate with a matrix of 82 rows. The square of the magnetization is the determinant of a part of the result. This shares the Hamiltonian and the initial state with the program, and has no windows, no time step and no wave function of the spins. The formula gives the absolute value, which is enough here because $\langle Z \rangle$ stays positive. All values agree to within the estimated error.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Confinement of domain walls

A small field $g$ along z makes a flipped domain cost an energy that grows with its length. The two walls at its ends are then bound to each other like quarks in a meson. The magnetization no longer decays but oscillates, and correlations hardly spread. This field destroys the free fermions, so the exact column still shows $g = 0$.

```diff
-    return -COUPLING * sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - field * sum(x)
+    chain = -COUPLING * sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - field * sum(x)
+    return chain - 0.2 * COUPLING * sum(z)
```

Output (55 s):

```text
field     time    <Z>       estimated error   exact
0.5 J     1/J    0.9040    0.0007            0.8681
0.5 J     2/J    0.8997    0.0018            0.8653
0.5 J     4/J    0.8633    0.0009            0.7573
1.0 J     1/J    0.4551    0.0012            0.3433
1.0 J     2/J    0.3944    0.0010            0.0965
1.0 J     4/J    0.4337    0.0008            0.0075
```

### A square lattice

In two dimensions a flipped spin has four neighbours and costs twice the energy, and the order is more stable against the field. No exact solution is known there. The exact column is for the chain and does not apply.

```diff
-SPINS, COUPLING = 40, 1.0
-MIDDLE = SPINS // 2
+SPINS, COUPLING = 36, 1.0
+MIDDLE = 2 * 6 + 2

-qubits = pt.Qubits(pt.Chain(SPINS))
+qubits = pt.Qubits(pt.SquareLattice(6, 6))

-        for time in (1.0, 2.0, 4.0):
+        for time in (0.25, 0.5, 0.75):

-            print(f"{field:.1f} J   {time:3.0f}/J    {result.value:.4f}    "
+            print(f"{field:.1f} J  {time:4.2f}/J    {result.value:.4f}    "
```

Output (3 s):

```text
field     time    <Z>       estimated error   exact
0.5 J  0.25/J    0.9779    0.0004            0.9714
0.5 J  0.50/J    0.9723    0.0023            0.9121
0.5 J  0.75/J    0.9953    0.0005            0.8711
1.0 J  0.25/J    0.9119    0.0008            0.8871
1.0 J  0.50/J    0.8677    0.0004            0.6575
1.0 J  0.75/J    0.9280    0.0011            0.4677
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
