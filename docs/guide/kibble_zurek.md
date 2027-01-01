# Kibble-Zurek mechanism

Near a phase transition a system reacts so slowly that no ramp is slow enough to follow. Distant parts choose their order independently, and defects remain where the choices do not fit together. Kibble proposed this for the early universe and Zurek for helium. In a chain of spins the defects are kinks between domains, and their number falls with the square root of the duration. This program performs the ramp and counts them.

- System: interacting spins
- Lattice: chain
- Evolution: time-dependent Hamiltonian
- Observable: correlation
- Size: 40 spins
- Compared with: free fermions

## Model

The ramp starts with a field along x and ends with an Ising chain, as in a quantum annealer:

$$
H(t) = -\left( 1 - \frac{t}{T} \right) \sum_i X_i - \frac{t}{T} \sum_i Z_i Z_{i+1}, \qquad 0 \le t \le T
$$

All spins start along x, which is the ground state at $t = 0$. The critical point is passed at $t = T/2$, where the two terms are equally strong. The strength of the terms is the unit of energy.

## Observable

At the end of the ramp, every bond with opposite spins is a kink. The density of kinks is measured on the bond in the middle of the chain:

$$
n_{\mathrm{kink}} = \frac{1 - \langle Z_m Z_{m+1} \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SPINS = 40
MIDDLE = SPINS // 2

qubits = pt.Qubits(pt.Chain(SPINS))
x, z = qubits.pauli_x, qubits.pauli_z
field = -sum(x)
coupling = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds)


def kinks(duration):
    """The density of kinks at the end of the ramp."""
    ramp = pt.time_evolution(
        lambda t: (1 - t / duration) * field + t / duration * coupling, duration, time_step=0.05)
    along_x = qubits.product_state([[1, 1]] * SPINS)
    observable = (1 - z[MIDDLE] * z[MIDDLE + 1]) / 2
    return pt.expectation(observable, along_x, ramp).compute(target_error=0.005)


def exact(duration, momenta=400, step=0.01):
    """The average over all momenta, each of which is a Landau-Zener problem with two states."""
    k = (np.arange(momenta) + 0.5) * np.pi / momenta
    lower, upper = np.ones(momenta, complex), np.zeros(momenta, complex)
    times = np.arange(step / 2, duration, step)
    for share in times / duration:
        difference = (1 - share) - share * np.cos(k)
        mixing = share * np.sin(k)
        energy = np.hypot(difference, mixing)
        cosine, sine = np.cos(2 * energy * step), -1j * np.sin(2 * energy * step) / energy
        lower, upper = (cosine * lower + sine * (mixing * upper - difference * lower),
                        cosine * upper + sine * (mixing * lower + difference * upper))
    excited = np.cos(k / 2) * lower + np.sin(k / 2) * upper          # the upper state for t = T
    return np.mean(abs(excited) ** 2)


if __name__ == "__main__":
    print("duration   kinks per bond   estimated error   exact     1/(π √T)")
    for duration in (1.0, 4.0, 16.0):
        result = kinks(duration)
        print(f"{duration:4.1f}       {result.value:.5f}          {result.estimated_error:.4f}"
              f"            {exact(duration):.5f}   {1 / (np.pi * np.sqrt(duration)):.5f}")
```

## Output

Printed by this program in 21 s on a CPU.

```text
duration   kinks per bond   estimated error   exact     1/(π √T)
 1.0       0.37270          0.0005            0.37298   0.31831
 4.0       0.15161          0.0032            0.15153   0.15915
16.0       0.07907          0.0038            0.07903   0.07958
```

## Why the result is right

The Jordan-Wigner transformation turns the chain into free fermions. Every momentum $k$ is then a separate system with two states that passes through an avoided crossing, as in [Landau-Zener transition](https://hao-zhang-quantum.github.io/PathTube/guide/landau_zener.md). The density of kinks is the average of the probabilities to end up in the upper state. The exact column solves these small problems for an infinite chain. It shares only the ramp with the program.

The last column is the law of Kibble and Zurek for this ramp. Momenta near $k = 0$ have a small gap, and the Landau-Zener formula for them gives

$$
n = \frac{1}{\pi} \int_0^\pi e^{-\pi k^2 T / 4} \, dk \approx \frac{1}{\pi \sqrt T}
$$

A ramp that takes four times as long leaves half as many kinks.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### A pause at the critical point

The ramp can have any shape. Here it stops at the critical point for half of the time and is faster before and after. At $T = 4$ and 16 this leaves more kinks than the linear ramp, whose formulas stay in the two columns on the right.

```diff
-        lambda t: (1 - t / duration) * field + t / duration * coupling, duration, time_step=0.05)
+        lambda t: (1 - share(t / duration)) * field + share(t / duration) * coupling,
+        duration, time_step=0.05)

-def kinks(duration):
+def share(s):
+    """The strength of the coupling. It stands still while s runs from 1/4 to 3/4."""
+    return min(2 * s, max(0.5, 2 * s - 1))
+
+
+def kinks(duration):
```

Output (85 s):

```text
duration   kinks per bond   estimated error   exact     1/(π √T)
 1.0       0.30365          0.0002            0.37298   0.31831
 4.0       0.18012          0.0042            0.15153   0.15915
16.0       0.08475          0.0017            0.07903   0.07958
```

### A square lattice

On a square lattice the ramp reaches the critical point earlier, at $t/T \approx 0.25$, and the defects are the lines between domains. Correlations spread in all directions there, and only short ramps have a small error. The two columns on the right are for the chain.

```diff
-SPINS = 40
-MIDDLE = SPINS // 2
+SPINS = 36
+MIDDLE = 2 * 6 + 2

-qubits = pt.Qubits(pt.Chain(SPINS))
+qubits = pt.Qubits(pt.SquareLattice(6, 6))

-    for duration in (1.0, 4.0, 16.0):
+    for duration in (0.5, 1.0, 1.5):
```

Output (5 s):

```text
duration   kinks per bond   estimated error   exact     1/(π √T)
 0.5       0.46254          0.0008            0.46115   0.45016
 1.0       0.39112          0.0016            0.37298   0.31831
 1.5       0.33212          0.0002            0.28792   0.25990
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
