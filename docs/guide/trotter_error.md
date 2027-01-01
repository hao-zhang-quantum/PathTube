# Trotter error

The terms of a Hamiltonian do not commute, and a quantum computer cannot apply them at the same time. A Trotter formula applies them one after the other in many short steps, and the result differs from the true evolution by an error that shrinks with the step. This program measures the error of the first-order and of the second-order formula for a chain of spins.

- System: interacting spins
- Lattice: chain
- Evolution: circuit
- Observable: single site
- Size: 10 spins
- Compared with: matrix diagonalization

## Model

The spins form an Ising chain in a transverse field, and all of them point up at the beginning:

$$
H = A + B, \qquad A = -J \sum_i Z_i Z_{i+1}, \qquad B = -h \sum_i X_i
$$

The two simplest formulas for a step of length $\delta$ are

$$
S_1(\delta) = e^{-iB\delta} \, e^{-iA\delta}, \qquad S_2(\delta) = e^{-iB\delta/2} \, e^{-iA\delta} \, e^{-iB\delta/2}
$$

Their errors per step are proportional to $\delta^2$ and $\delta^3$. A fixed time $t$ needs $t/\delta$ steps, so the errors at the end are proportional to $\delta$ and $\delta^2$.

## Observable

The measured value is $\langle Y_m \rangle$ of the spin $m$ in the middle. It gives the speed at which the magnetization of this spin changes:

$$
\frac{d}{dt} \langle Z_m \rangle = -2h \, \langle Y_m \rangle
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SPINS, COUPLING, FIELD, TIME = 10, 1.0, 0.7, 2.0
MIDDLE = SPINS // 2

qubits = pt.Qubits(SPINS)
bonds = [(i, i + 1) for i in range(SPINS - 1)]


def trotter(steps, order):
    """<Y> in the middle after a circuit of so many steps."""
    step = TIME / steps
    couplings = [pt.gates.rotation_zz(i, j, -2 * COUPLING * step) for i, j in bonds]
    fields = [pt.gates.rotation_x(i, -2 * FIELD * step) for i in range(SPINS)]
    half_fields = [pt.gates.rotation_x(i, -FIELD * step) for i in range(SPINS)]
    one_step = couplings + fields if order == 1 else half_fields + couplings + half_fields
    circuit = pt.Circuit(steps * one_step)
    return pt.expectation(qubits.pauli_y[MIDDLE], qubits.all_zeros(), circuit).compute().value


def exact():
    """The evolution without steps, from the matrix of the Hamiltonian."""
    def product(*factors):                       # of (Pauli matrix, spin)
        matrices = [np.eye(2)] * SPINS
        for matrix, spin in factors:
            matrices[spin] = matrix
        result = np.eye(1)
        for matrix in matrices:
            result = np.kron(result, matrix)
        return result

    x, y, z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
    matrix = -COUPLING * sum(product((z, i), (z, j)) for i, j in bonds)
    matrix = matrix - FIELD * sum(product((x, i)) for i in range(SPINS))
    energies, vectors = np.linalg.eigh(matrix)
    state = vectors @ (np.exp(-1j * energies * TIME) * vectors[0])
    return (state.conj() @ product((y, MIDDLE)) @ state).real


if __name__ == "__main__":
    without_steps = exact()
    print(f"without steps: {without_steps:+.6f}")
    print("steps   first order   error        second order   error")
    for steps in (4, 8, 16, 32, 64):
        first, second = trotter(steps, 1), trotter(steps, 2)
        print(f"{steps:<7} {first:+.6f}     {first - without_steps:+.6f}    "
              f"{second:+.6f}      {second - without_steps:+.6f}")
```

## Output

Printed by this program in less than 1 s on a CPU.

```text
without steps: +0.048896
steps   first order   error        second order   error
4       +0.277252     +0.228356    +0.017024      -0.031871
8       +0.160988     +0.112092    +0.040617      -0.008278
16      +0.103515     +0.054620    +0.046831      -0.002064
32      +0.075779     +0.026883    +0.048380      -0.000516
64      +0.062222     +0.013327    +0.048767      -0.000129
```

## Why the result is right

The reference comes from the eigenvectors of a matrix with 1024 rows, built with NumPy from the same Hamiltonian and without a time step.

The errors also follow the theory. With twice the number of steps, the error of the first order becomes half as large, and that of the second order becomes four times smaller. This holds as soon as the steps are short compared with $1/J$, here from about eight steps on.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### The Heisenberg model

With three kinds of couplings, the gates of neighbouring bonds do not commute either. The even bonds act first, then the odd ones, and the formula of second order applies half of the even bonds at the beginning and half at the end. The spins start in the Néel state, and the observable is $Z$ in the middle. For these the first order does much better than before: its error depends on the state and on the observable.

```diff
-bonds = [(i, i + 1) for i in range(SPINS - 1)]
+bonds = [(i, i + 1) for i in range(SPINS - 1)]
+neel = [spin % 2 for spin in range(SPINS)]
+
+
+def exchange(first, step):
+    """exp(-i step J S_i S_j) on every second bond."""
+    return [gate(i, j, COUPLING * step / 2) for i, j in bonds[first::2]
+            for gate in (pt.gates.rotation_xx, pt.gates.rotation_yy, pt.gates.rotation_zz)]

-    couplings = [pt.gates.rotation_zz(i, j, -2 * COUPLING * step) for i, j in bonds]
-    fields = [pt.gates.rotation_x(i, -2 * FIELD * step) for i in range(SPINS)]
-    half_fields = [pt.gates.rotation_x(i, -FIELD * step) for i in range(SPINS)]
-    one_step = couplings + fields if order == 1 else half_fields + couplings + half_fields
+    one_step = exchange(0, step) + exchange(1, step)
+    if order == 2:
+        one_step = exchange(0, step / 2) + exchange(1, step) + exchange(0, step / 2)

-    return pt.expectation(qubits.pauli_y[MIDDLE], qubits.all_zeros(), circuit).compute().value
+    state = qubits.computational_basis_state(neel)
+    return pt.expectation(qubits.pauli_z[MIDDLE], state, circuit).compute().value

-    matrix = -COUPLING * sum(product((z, i), (z, j)) for i, j in bonds)
-    matrix = matrix - FIELD * sum(product((x, i)) for i in range(SPINS))
+    matrix = COUPLING / 4 * sum(product((s, i), (s, j)).real for s in (x, y, z) for i, j in bonds)

-    state = vectors @ (np.exp(-1j * energies * TIME) * vectors[0])
-    return (state.conj() @ product((y, MIDDLE)) @ state).real
+    start = int("".join(map(str, neel)), 2)
+    state = vectors @ (np.exp(-1j * energies * TIME) * vectors[start])
+    return (state.conj() @ product((z, MIDDLE)) @ state).real
```

Output (less than 1 s):

```text
without steps: +0.181982
steps   first order   error        second order   error
4       +0.172574     -0.009408    +0.177416      -0.004566
8       +0.179481     -0.002501    +0.180813      -0.001169
16      +0.181240     -0.000742    +0.181688      -0.000294
32      +0.181737     -0.000245    +0.181908      -0.000074
64      +0.181891     -0.000091    +0.181963      -0.000018
```

### Without a matrix

For 20 spins the matrix would have a million rows. PathTube can evolve with the Hamiltonian itself, and chooses its own steps for a given target error, so it can serve as the reference for the circuits.

```diff
-SPINS, COUPLING, FIELD, TIME = 10, 1.0, 0.7, 2.0
+SPINS, COUPLING, FIELD, TIME = 20, 1.0, 0.7, 2.0

-    without_steps = exact()
+    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
+    hamiltonian = -COUPLING * sum(z[i] * z[j] for i, j in bonds) - FIELD * sum(x)
+    evolution = pt.time_evolution(hamiltonian, TIME)
+    problem = pt.expectation(y[MIDDLE], qubits.all_zeros(), evolution)
+    without_steps = problem.compute(target_error=1e-5, method="state_vector").value
```

Output (2 s):

```text
without steps: +0.048246
steps   first order   error        second order   error
4       +0.277252     +0.229005    +0.017024      -0.031222
8       +0.160904     +0.112657    +0.040233      -0.008014
16      +0.103192     +0.054946    +0.046260      -0.001987
32      +0.075294     +0.027048    +0.047755      -0.000492
64      +0.061656     +0.013410    +0.048127      -0.000119
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
