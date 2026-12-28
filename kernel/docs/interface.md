# Interface

[Introduction](../README.md) | **Interface** | [Methods](methods.md) | [Accuracy](accuracy.md)

A calculation consists of three objects: an initial state, an evolution and an observable. Together they define an expectation value. Writing
it down costs nothing, and the calculation starts with `compute()`.

## Qubits and lattices

```python
import pathtube as pt

qubits  = pt.Qubits(12)                       # 12 qubits, numbered from 0
chain   = pt.Qubits(pt.Chain(40))             # an open chain
square  = pt.Qubits(pt.SquareLattice(6, 6))   # 6 rows and 6 columns with open edges
square.pauli_z[3, 3]                          # the same operator as square.pauli_z[21]
square.lattice.bonds                          # all pairs of neighbours
```

A lattice tells PathTube where the qubits are, which allows calculations on windows. The Hamiltonian may couple any two qubits, with or without
a lattice.

## Observables and Hamiltonians

Both are built from `pauli_x`, `pauli_y` and `pauli_z` with `+`, `-`, `*` and numbers. `sum(qubits.pauli_x)` adds up a whole family. Terms of a
Hamiltonian act on one or two qubits. Observables may contain longer products.

```python
x, y, z = square.pauli_x, square.pauli_y, square.pauli_z

heisenberg  = sum(0.25 * (x[i] * x[j] + y[i] * y[j] + z[i] * z[j]) for i, j in square.lattice.bonds)
correlation = z[2, 2] * z[2, 3]
```

## Initial states

| | |
|---|---|
| `qubits.all_zeros()` | every qubit in \|0>, which is spin up |
| `qubits.neel_state()` | neighbours opposite |
| `qubits.computational_basis_state("010111000111")` | one character for every qubit, starting with qubit 0 |
| `qubits.product_state([[1, 1], [1, 1j], ...])` | two amplitudes for every qubit, which are normalized |

## Evolutions

**Time evolution.** `pt.time_evolution(hamiltonian, duration)` stands for exp(-i H t) with ħ = 1. It is split into time steps by a Trotter formula
of second order, or of fourth order with `order=4`. Without a `time_step`, `compute()` chooses one that suits the target error.

**A Hamiltonian that changes in time.** Pass a function of time instead of an operator, and a `time_step` that is short enough to follow it. The
Hamiltonian may jump. A pulse shorter than a quarter of a step can be missed, so write such a pulse as an evolution of its own.

```python
ramp = pt.time_evolution(lambda t: -sum(z[i] * z[j] for i, j in square.lattice.bonds) - 2 * t * sum(x), duration=0.5, time_step=0.05)
```

**Circuits.** A circuit is a list of gates.

```python
circuit = pt.Circuit([pt.gates.hadamard(0), pt.gates.controlled_not(0, 1), pt.gates.rotation_z(1, 0.3)])
```

`pt.gates` has `pauli_x`, `pauli_y`, `pauli_z`, `hadamard`, `rotation`, `rotation_x`, `rotation_y`, `rotation_z`, `controlled_not`,
`controlled_z`, `iswap` and `fermionic_simulation`. `pt.gates.unitary(matrix, first, second)` turns any other 2 x 2 or 4 x 4 matrix into a gate.

**Combinations.** `first.then(second)` joins two evolutions, and `evolution.adjoint()` undoes one. A gate or a product of Pauli operators can
follow as well. For echoes there is a shortcut:

```python
echo = pt.otoc(circuit, butterfly_operator=qubits.pauli_x[1], measured_operator=qubits.pauli_z[0], initial_state=qubits.all_zeros())
```

It runs the circuit, applies the butterfly operator, undoes the circuit and measures. With `order=2` the echo runs twice.

## The calculation

```python
quench = pt.expectation(z[3, 3], square.neel_state(), pt.time_evolution(heisenberg, duration=0.5))
result = quench.compute(target_error=0.01)
```

| option of `compute()` | meaning |
|---|---|
| `target_error` | the calculation grows until the estimated error is below this value, by default 0.01 |
| `memory_limit` | the calculation does not grow beyond this, by default `"4GB"` |
| `method` | `"state_vector"`, `"linked_clusters"`, `"path_tube"` or `"averaging"`. By default PathTube chooses, see [Methods](methods.md) |
| `largest_window` | the number of sites in the largest windows, by default 25 |
| `max_configurations` | how many configurations the path tube keeps |
| `kept_worldlines` | how many worldlines the averaging engine keeps, or a list of the qubits in which they start |
| `random_draws` | how often the averaging engine draws the signs |

A calculation uses as many threads as there are cores, at most 8. The environment variable `PATHTUBE_THREADS` sets another number.

## The result

| | |
|---|---|
| `result.value` | the expectation value |
| `result.estimated_error` | the sum of `time_step_error`, `window_error` and `truncation_error`, see [Accuracy](accuracy.md) |
| `result.converged` | whether the target error was reached |
| `result.convergence` | how the value changed while the calculation grew |
| `print(result)` | all of this in one line, with the method that was used |

**Time series.** One calculation gives the whole curve.

```python
series = quench.time_series()
series.times, series.values, series.estimated_errors
```

**Derivatives.** They show how the value changes when a term of the Hamiltonian grows. The Hamiltonian must already have a term on the same qubits.

```python
derivative = result.derivative(with_respect_to=z[3, 3] * z[3, 4])
derivative.value, derivative.estimated_error
```

**The path tube.** After `compute(method="path_tube")`, one can look at the configurations that carry the value at any time.

```python
tube = quench.compute(method="path_tube", max_configurations=1024).path_tube(time=0.25)
tube.contributions[:5]              # the largest shares in the value
```

**Worldlines.** `echo.worldlines()` shows how quantum states move through a circuit: `paths` has the path of each one, and `order` starts with
those that matter most for the observable.
