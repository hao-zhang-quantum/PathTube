# Spin precession and Rabi oscillation

A spin in a magnetic field precesses about the field at a fixed frequency. A second, weak field that rotates with the spin can turn it over, however weak it is. This is how magnetic resonance and most single-qubit gates work. This program computes the probability that the spin is flipped, on resonance and next to it.

- System: a single spin
- Lattice: none
- Evolution: time-dependent Hamiltonian
- Observable: single site
- Size: 1 qubit
- Compared with: exact formula

## Model

The static field points along z and makes the spin precess with the frequency $\omega_0$. The drive has the strength $\Omega$ and rotates in the xy plane with the frequency $\omega$:

$$
H(t) = \frac{\omega_0}{2} Z + \frac{\Omega}{2} \left( X \cos \omega t + Y \sin \omega t \right)
$$

The spin starts in $|0\rangle$, which is up. A Hamiltonian that depends on time is a Python function of the time, and needs a time step that is short compared with the period of the drive.

## Observable

The measured value is the probability of finding the spin down at the time $t$:

$$
P_\downarrow(t) = \frac{1 - \langle Z \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

PRECESSION, STRENGTH = 1.0, 0.2               # ω0 and Ω
PULSE = np.pi / STRENGTH                      # the time of a complete flip on resonance

qubits = pt.Qubits(1)
x, y, z = qubits.pauli_x[0], qubits.pauli_y[0], qubits.pauli_z[0]


def flipped(frequency, time):
    """The probability that the spin points down."""
    def hamiltonian(t):
        drive = np.cos(frequency * t) * x + np.sin(frequency * t) * y
        return PRECESSION / 2 * z + STRENGTH / 2 * drive

    evolution = pt.time_evolution(hamiltonian, time, time_step=0.02)
    return pt.expectation((1 - z) / 2, qubits.all_zeros(), evolution).compute(target_error=1e-3)


def exact(frequency, time):
    """Rabi's formula."""
    rate = np.hypot(STRENGTH, frequency - PRECESSION)
    return (STRENGTH / rate * np.sin(rate * time / 2)) ** 2


if __name__ == "__main__":
    print("frequency   time          PathTube   estimated error   exact")
    for frequency in (1.0, 0.9, 0.6):
        for fraction in (0.5, 1.0):
            result = flipped(frequency, fraction * PULSE)
            print(f"{frequency:.1f} ω0      {fraction:.1f} π/Ω       {result.value:.5f}    "
                  f"{result.estimated_error:.0e}"
                  f"             {exact(frequency, fraction * PULSE):.5f}")
```

## Output

Printed by this program in 5 s on a CPU.

```text
frequency   time          PathTube   estimated error   exact
1.0 ω0      0.5 π/Ω       0.49997    5e-05             0.50000
1.0 ω0      1.0 π/Ω       1.00000    5e-05             1.00000
0.9 ω0      0.5 π/Ω       0.47372    4e-05             0.47374
0.9 ω0      1.0 π/Ω       0.77281    4e-05             0.77281
0.6 ω0      0.5 π/Ω       0.19320    1e-05             0.19320
0.6 ω0      1.0 π/Ω       0.02626    4e-06             0.02626
```

## Why the result is right

The last column is Rabi's formula. It follows in a frame that rotates with the drive, where the field stands still:

$$
P(t) = \frac{\Omega^2}{\Omega^2 + (\omega - \omega_0)^2} \, \sin^2 \left( \frac{t}{2} \sqrt{\Omega^2 + (\omega - \omega_0)^2} \right)
$$

It shares the Hamiltonian with the program, which stays in the laboratory frame and follows the field in small steps. All six values agree with it to within the estimated error, which comes from the time step. A step that is half as long makes the error four times smaller.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Precession without a drive

A spin that starts along x and is not driven precesses in the xy plane. The component along x is $\cos \omega_0 t$, so that $(1 - \langle X \rangle)/2$ is $\sin^2(\omega_0 t / 2)$, which is now in the exact column.

```diff
-PRECESSION, STRENGTH = 1.0, 0.2               # ω0 and Ω
-PULSE = np.pi / STRENGTH                      # the time of a complete flip on resonance
+PRECESSION, STRENGTH = 1.0, 0.0               # ω0 and Ω
+PULSE = np.pi / PRECESSION                    # half a turn

-    return pt.expectation((1 - z) / 2, qubits.all_zeros(), evolution).compute(target_error=1e-3)
+    along_x = qubits.product_state([[1, 1]])
+    return pt.expectation((1 - x) / 2, along_x, evolution).compute(target_error=1e-3)

-    """Rabi's formula."""
-    rate = np.hypot(STRENGTH, frequency - PRECESSION)
-    return (STRENGTH / rate * np.sin(rate * time / 2)) ** 2
+    """Half a turn in the time π/ω0."""
+    return np.sin(PRECESSION * time / 2) ** 2

-    for frequency in (1.0, 0.9, 0.6):
+    for frequency in (0.0,):

-            print(f"{frequency:.1f} ω0      {fraction:.1f} π/Ω       {result.value:.5f}    "
+            print(f"{frequency:.1f} ω0      {fraction:.1f} π/ω0      {result.value:.5f}    "
```

Output (less than 1 s):

```text
frequency   time          PathTube   estimated error   exact
0.0 ω0      0.5 π/ω0      0.50000    1e-15             0.50000
0.0 ω0      1.0 π/ω0      1.00000    2e-14             1.00000
```

### A field that oscillates along one axis

In most experiments the drive oscillates along x and does not rotate. It is the sum of two fields that rotate in opposite directions, and only one of them is near resonance. Rabi's formula ignores the other one, which is the rotating-wave approximation. The differences from the exact column show what that costs for a drive as strong as this one.

```diff
-        drive = np.cos(frequency * t) * x + np.sin(frequency * t) * y
+        drive = 2 * np.cos(frequency * t) * x
```

Output (4 s):

```text
frequency   time          PathTube   estimated error   exact
1.0 ω0      0.5 π/Ω       0.50279    5e-05             0.50000
1.0 ω0      1.0 π/Ω       0.99744    6e-05             1.00000
0.9 ω0      0.5 π/Ω       0.54036    4e-05             0.47374
0.9 ω0      1.0 π/Ω       0.72913    4e-05             0.77281
0.6 ω0      0.5 π/Ω       0.18012    1e-05             0.19320
0.6 ω0      1.0 π/Ω       0.05785    6e-06             0.02626
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
