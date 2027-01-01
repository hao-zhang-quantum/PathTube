# Spin echo

Spins that precess in slightly different fields soon point in all directions, and their common signal is gone. It can be recovered: after a pulse that turns every spin by half a turn, the fast ones are behind the slow ones, and all of them meet again after the same time. The echo is the basis of magnetic resonance imaging and of most coherence times that are quoted for qubits. This program computes the signal before, at and after the echo.

- System: interacting spins
- Lattice: chain
- Evolution: Hamiltonian and pulses
- Observable: average over all sites
- Size: 20 spins
- Compared with: exact formula

## Model

Every spin has its own precession frequency $h_i$, drawn from a normal distribution, and neighbours may be coupled with a strength $J$:

$$
H = \frac{1}{2} \sum_i h_i Z_i + \frac{J}{4} \sum_i Z_i Z_{i+1}
$$

All spins start along x. At the time $\tau$ a pulse $e^{-i \pi X / 2}$ on every spin reverses the angle that it has turned so far. Without couplings the angles of all spins have returned to zero at $2\tau$, whatever their frequencies are.

## Observable

The signal is the average of $X$ over all $N$ spins:

$$
S(t) = \frac{1}{N} \sum_i \langle X_i(t) \rangle
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SPINS, COUPLING, PULSE_TIME = 20, 0.0, 6.0
FREQUENCIES = 1 + 0.5 * np.random.default_rng(2).normal(size=SPINS)

qubits = pt.Qubits(SPINS)
x, z = qubits.pauli_x, qubits.pauli_z

hamiltonian = sum(FREQUENCIES[i] / 2 * z[i] for i in range(SPINS))
hamiltonian += COUPLING / 4 * sum(z[i] * z[i + 1] for i in range(SPINS - 1))
pulse = pt.Circuit([pt.gates.rotation_x(i, np.pi) for i in range(SPINS)])


def signal(time):
    """The average of X over all spins. The pulse is applied if the time has come."""
    evolution = pt.time_evolution(hamiltonian, min(time, PULSE_TIME))
    if time > PULSE_TIME:
        evolution = evolution.then(pulse).then(
            pt.time_evolution(hamiltonian, time - PULSE_TIME))
    along_x = qubits.product_state([[1, 1]] * SPINS)
    return pt.expectation(sum(x) / SPINS, along_x, evolution).compute()


def exact(time):
    """Every spin turns with its own frequency, and its neighbours shrink the signal."""
    turned = time if time <= PULSE_TIME else time - 2 * PULSE_TIME
    neighbours = np.array([1] + [2] * (SPINS - 2) + [1])
    return np.mean(np.cos(FREQUENCIES * turned) * np.cos(COUPLING * time / 2) ** neighbours)


if __name__ == "__main__":
    print("time   PathTube    exact")
    for time in (0.5, 3.0, 6.0, 9.0, 11.5, 12.0, 12.5):
        print(f"{time:4.1f}   {signal(time).value:+.6f}   {exact(time):+.6f}")
```

## Output

Printed by this program in 1 s on a CPU.

```text
time   PathTube    exact
 0.5   +0.862106   +0.862106
 3.0   -0.491686   -0.491686
 6.0   +0.030412   +0.030412
 9.0   -0.491686   -0.491686
11.5   +0.862106   +0.862106
12.0   +1.000000   +1.000000
12.5   +0.862106   +0.862106
```

## Why the result is right

Without coupling, the angle of spin $i$ is $h_i t$ before the pulse and $h_i (t - 2\tau)$ after it, and the signal is the average of the cosines. All terms with $Z$ commute, so a coupling can be included as well. Each neighbour multiplies the signal of a spin by $\cos(Jt/2)$:

$$
\langle X_i(t) \rangle = \cos\left( h_i (t - 2\tau) \right) \prod_{j \text{ next to } i} \cos \frac{Jt}{2} \qquad (t > \tau)
$$

The formula shares the frequencies and the pulse with the program. No time step enters, because PathTube applies commuting terms exactly, and all values agree to six digits.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Interacting spins

The pulse turns both spins of a pair, so that $Z_i Z_{i+1}$ stays the same and its effect is not undone. The echo at $t = 12$ becomes smaller, and its size measures the interaction. This is how a decay by random fields is told apart from a decay by couplings.

```diff
-SPINS, COUPLING, PULSE_TIME = 20, 0.0, 6.0
+SPINS, COUPLING, PULSE_TIME = 20, 0.1, 6.0
```

Output (22 s):

```text
time   PathTube    exact
 0.5   +0.861596   +0.861596
 3.0   -0.481305   -0.481305
 6.0   +0.027705   +0.027705
 9.0   -0.403504   -0.403504
11.5   +0.619385   +0.619385
12.0   +0.695595   +0.695595
12.5   +0.580892   +0.580892
```

### No pulse

Without the pulse the signal does not come back.

```diff
-pulse = pt.Circuit([pt.gates.rotation_x(i, np.pi) for i in range(SPINS)])
+pulse = pt.Circuit([pt.gates.rotation_x(i, 0.0) for i in range(SPINS)])

-    turned = time if time <= PULSE_TIME else time - 2 * PULSE_TIME
+    turned = time
```

Output (1 s):

```text
time   PathTube    exact
 0.5   +0.862106   +0.862106
 3.0   -0.491686   -0.491686
 6.0   +0.030412   +0.030412
 9.0   +0.187047   +0.187047
11.5   -0.161932   -0.161932
12.0   -0.168328   -0.168328
12.5   -0.149049   -0.149049
```

### An imperfect pulse

A pulse that turns the spins by $0.9\pi$ leaves a part of every spin behind. For this case the exact column still shows the perfect pulse, and the difference is the error of the pulse.

```diff
-pulse = pt.Circuit([pt.gates.rotation_x(i, np.pi) for i in range(SPINS)])
+pulse = pt.Circuit([pt.gates.rotation_x(i, 0.9 * np.pi) for i in range(SPINS)])
```

Output (1 s):

```text
time   PathTube    exact
 0.5   +0.862106   +0.862106
 3.0   -0.491686   -0.491686
 6.0   +0.030412   +0.030412
 9.0   -0.475076   -0.491686
11.5   +0.837046   +0.862106
12.0   +0.971409   +1.000000
12.5   +0.837361   +0.862106
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
