# Response to a local field

Real devices never have exactly the parameters that one asks for. How much a small error matters is the derivative of the measured value with respect to the parameter, and there is one for every field and every bond. In a system with local interactions a distant parameter has no influence until a signal from there has arrived. This program computes the derivatives of one value with respect to the fields on many spins.

- System: interacting spins
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: derivative
- Size: 24 spins
- Compared with: free fermions

## Model

The system is an Ising chain in a transverse field that may be different on every spin:

$$
H = -J \sum_i Z_i Z_{i+1} - \sum_i h_i X_i
$$

All spins start up.

## Observable

The measured value is $\langle X_m \rangle$ of the spin $m$ in the middle at the time $t$. Its derivative with respect to the field $h_j$ is the linear response to a weak field that acts on the spin $j$ from the beginning:

$$
\frac{\partial \langle X_m(t) \rangle}{\partial h_j} = i \int_0^t ds \, \langle [X_m(t), X_j(s)] \rangle
$$

PathTube computes the derivatives backwards from the observable, so that one calculation serves all parameters.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SPINS, COUPLING, FIELD, FARTHEST = 24, 1.0, 0.7, 5
MIDDLE = SPINS // 2

qubits = pt.Qubits(pt.Chain(SPINS))
x, z = qubits.pauli_x, qubits.pauli_z
hamiltonian = -COUPLING * sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - FIELD * sum(x)


def responses(time):
    """The derivatives of <X> in the middle with respect to the fields at growing distance."""
    evolution = pt.time_evolution(hamiltonian, time, time_step=0.02)
    problem = pt.expectation(x[MIDDLE], qubits.all_zeros(), evolution)
    result = problem.compute(target_error=1e-3)
    # The field on spin j multiplies the term -X_j
    return [result.derivative(with_respect_to=-x[MIDDLE + distance])
            for distance in range(FARTHEST + 1)]


def magnetization(fields, time):
    """<X> in the middle from free fermions, for any list of fields."""
    size = 2 * SPINS                                    # two Majorana operators for each spin
    rates, start = np.zeros((size, size)), np.zeros((size, size))
    rates[range(0, size, 2), range(1, size, 2)] = -2 * np.array(fields)
    rates[range(1, size - 1, 2), range(2, size, 2)] = 2 * COUPLING
    start[range(1, size - 1, 2), range(2, size, 2)] = 1
    levels, waves = np.linalg.eigh(1j * (rates - rates.T))
    rotation = (waves @ (np.exp(-1j * levels * time)[:, None] * waves.conj().T)).real
    return (rotation @ (start - start.T) @ rotation.T)[2 * MIDDLE + 1, 2 * MIDDLE]


def exact(distance, time, change=1e-4):
    """The difference between two values with slightly different fields."""
    fields = np.full(SPINS, FIELD)
    bump = change * (np.arange(SPINS) == MIDDLE + distance)
    difference = magnetization(fields + bump, time) - magnetization(fields - bump, time)
    return difference / (2 * change)


if __name__ == "__main__":
    for time in (1.0, 3.0):
        print(f"J t = {COUPLING * time:g}")
        print("distance   derivative   estimated error   exact")
        for distance, response in enumerate(responses(time)):
            print(f"{distance}          {response.value:+.5f}     {response.estimated_error:.4f}"
                  f"            {exact(distance, time):+.5f}")
```

## Output

Printed by this program in 18 s on a CPU.

```text
J t = 1
distance   derivative   estimated error   exact
0          +0.44381     0.0007            +0.44379
1          -0.05491     0.0006            -0.05501
2          -0.02642     0.0004            -0.02645
3          -0.00036     0.0004            -0.00037
4          -0.00000     0.0004            -0.00000
5          -0.00000     0.0001            -0.00000
J t = 3
distance   derivative   estimated error   exact
0          +0.42644     0.0006            +0.42660
1          +0.00583     0.0005            +0.00578
2          -0.07906     0.0004            -0.07911
3          +0.09620     0.0006            +0.09609
4          +0.05751     0.0005            +0.05759
5          -0.01325     0.0004            -0.01326
```

## Why the result is right

The transverse magnetization is a product of two free fermion operators, and NumPy computes it from a matrix with 48 rows for any fields. The exact column changes the field on one spin by a small amount in both directions and divides the difference, once for every spin. It shares the Hamiltonian with the program, and not the way in which the derivative is taken.

At $Jt = 1$ the fields beyond the second neighbour have practically no influence. At $Jt = 3$ the largest response apart from that of the spin itself comes from the third neighbour.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Bonds in place of fields

Any term of the Hamiltonian can be varied. The derivative with respect to the strength of a bond belongs to the operator $-Z_i Z_{i+1}$. The exact column is for the fields and does not apply.

```diff
-    # The field on spin j multiplies the term -X_j
-    return [result.derivative(with_respect_to=-x[MIDDLE + distance])
-            for distance in range(FARTHEST + 1)]
+    return [result.derivative(with_respect_to=-z[MIDDLE + distance] * z[MIDDLE + distance + 1])
+            for distance in range(FARTHEST - 1)]
```

Output (17 s):

```text
J t = 1
distance   derivative   estimated error   exact
0          -0.35818     0.0005            +0.44379
1          +0.05267     0.0003            -0.05501
2          +0.00314     0.0002            -0.02645
3          +0.00002     0.0002            -0.00037
J t = 3
distance   derivative   estimated error   exact
0          -0.07743     0.0005            +0.42660
1          -0.06036     0.0007            +0.00578
2          +0.02233     0.0004            -0.07911
3          -0.14874     0.0003            +0.09609
```

### A square lattice

Nothing else is needed for a lattice in two dimensions. The distances are along a row, and the many neighbours need a shorter time step. The exact column is for the chain and does not apply.

```diff
-SPINS, COUPLING, FIELD, FARTHEST = 24, 1.0, 0.7, 5
-MIDDLE = SPINS // 2
+SPINS, COUPLING, FIELD, FARTHEST = 25, 1.0, 0.7, 2
+MIDDLE = 2 * 5 + 2

-qubits = pt.Qubits(pt.Chain(SPINS))
+qubits = pt.Qubits(pt.SquareLattice(5, 5))

-    evolution = pt.time_evolution(hamiltonian, time, time_step=0.02)
+    evolution = pt.time_evolution(hamiltonian, time, time_step=0.01)

-    for time in (1.0, 3.0):
+    for time in (0.2, 0.4):
```

Output (7 s):

```text
J t = 0.2
distance   derivative   estimated error   exact
0          +0.24821     0.0003            +0.14583
1          -0.00190     0.0001            -0.00287
2          -0.00000     0.0001            -0.00000
J t = 0.4
distance   derivative   estimated error   exact
0          +0.45401     0.0004            +0.44059
1          -0.00065     0.0001            -0.03475
2          -0.00005     0.0001            -0.00006
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
