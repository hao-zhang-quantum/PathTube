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

A lattice helps with writing down a Hamiltonian. PathTube itself only looks at which qubits are coupled, and how strongly.

| lattice | its sites |
|---|---|
| `pt.Chain(sites)` | the numbers 0, 1, 2, ... |
| `pt.SquareLattice(rows, columns)` | (row, column) |
| `pt.TriangularLattice(rows, columns)` | (row, column), every second row shifted by half a site |
| `pt.HoneycombLattice(rows, columns)` | (line, place) on the zigzag lines around rows x columns hexagons |
| `pt.HeavyHexLattice(rows, columns)` | (line, place), with one more qubit on every edge of the hexagons |
| `pt.KagomeLattice(rows, columns)` | (row, column, corner) of rows x columns triangles |
| `pt.Lattice(bonds)` | the numbers 0, 1, 2, ... of any graph, given as pairs of them |

All of them have `bonds` and `bonds_by_direction` (one list for each direction), `coordinates` for pictures and `center`, a site in the middle.
A graph of your own has these two if you give the positions: `pt.Lattice(bonds, coordinates=[(x, y), ...])`. `lattice.site(2, 3)` is the number of
a site, and `lattice.position(number)` its name.

```python
kagome     = pt.KagomeLattice(6, 6)
qubits     = pt.Qubits(kagome)
exchange   = sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in kagome.bonds)
observable = qubits.pauli_z[kagome.center]
```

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
| `qubits.neel_state()` | neighbours opposite, on lattices without triangles or other odd loops |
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

`pt.gates` has `pauli_x`, `pauli_y`, `pauli_z`, `hadamard`, `rotation`, `rotation_x`, `rotation_y`, `rotation_z`, `rotation_xx`, `rotation_yy`,
`rotation_zz`, `controlled_not`, `controlled_z`, `iswap` and `fermionic_simulation`. `pt.gates.unitary(matrix, first, second)` turns any other
2 x 2 or 4 x 4 matrix into a gate.

**Circuits from other packages.** Most of them can write a circuit as a text in the language OpenQASM, which PathTube reads in versions 2 and 3.

```python
text    = qiskit.qasm2.dumps(qiskit_circuit)        # or qiskit.qasm3.dumps(...), or cirq_circuit.to_qasm(), or open("circuit.qasm").read()
circuit = pt.Circuit.from_openqasm(text)
qubits  = pt.Qubits(circuit.number_of_qubits)
```

Registers, all gates of the standard libraries and gate definitions are read. Measurements at the end are left out, because the observable is
chosen in PathTube. Everything else is refused with the number of its line, for example loops, conditions, `reset`, measurements in the middle, and
modifiers such as `ctrl @`.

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
| `memory_limit` | the calculation does not grow beyond this, see [Size and memory](#size-and-memory) |
| `method` | `"state_vector"`, `"linked_clusters"`, `"windowed_path_tube"`, `"path_tube"` or `"averaging"`. By default PathTube chooses, see [Methods](methods.md) |
| `largest_window` | the number of qubits in the largest windows. By default 25, or up to 30 where they are [cheap enough](methods.md) |
| `max_configurations` | how many configurations the path tube keeps |
| `kept_worldlines` | how many worldlines the averaging engine keeps, or a list of the qubits in which they start |
| `random_draws` | how often the averaging engine draws the signs |
| `selection` | `"path_tube"` keeps the configurations that matter for the state and for the observable, `"amplitude"` those of the state only |
| `qubits_per_group` | how many qubits share a moving frame in the path tube, by default 4 |

A calculation uses as many threads as there are cores, at most 8. The environment variable `PATHTUBE_THREADS` sets another number.

### Size and memory

By default a calculation uses up to 4 GB, and on a machine with less than 8 GB up to half of its memory. If the target is not reached, a warning
says whether a larger limit may help. The program itself needs about 0.6 GB on top.

```python
quench.compute(memory_limit="24GB")
print(quench.simulation_plan())     # among other things, the memory for a million configurations
```

Every method has its own measure of size. It can be set, and read from the result:

| method | size | set with | read from |
|---|---|---|---|
| `"state_vector"` | amplitudes | | `result.number_of_amplitudes` |
| `"linked_clusters"` | qubits in the largest windows | `largest_window` | `result.window_size` |
| `"windowed_path_tube"` | configurations kept in the large window, and its qubits | `max_configurations` | `result.max_configurations`, `result.window_size` |
| `"path_tube"` | configurations kept at every step | `max_configurations` | `result.max_configurations` |
| `"averaging"` | worldlines kept, and draws of the signs | `kept_worldlines`, `random_draws` | `result.kept_worldlines`, `result.random_draws` |

```python
result = quench.compute(method="path_tube", max_configurations=2000)
result.convergence                  # (size, value, change or error) at every stage of the calculation
```

`largest_window` is an upper limit. `max_configurations` and `kept_worldlines` fix the size, unless a `target_error` is given as well. Then they
are upper limits, too.

## The result

`compute()` returns the result, and `quench.result` is the last one.

| | |
|---|---|
| `result.value` | the expectation value |
| `result.estimated_error` | the sum of `time_step_error`, `window_error` and `truncation_error`, see [Accuracy](accuracy.md) |
| `result.converged` | whether the target error was reached |
| `result.convergence` | how the value changed while the calculation grew |
| `result.settings` | the method, the time step and the size that were used, also those that were chosen automatically |
| `print(result)` | all of this in one line, with the method that was used |

**Settings.** They have the names of the arguments of `time_evolution()` and `compute()`.

```python
result.settings      # for example {'method': 'linked_clusters', 'time_step': 0.05, 'order': 2, 'largest_window': 16, 'memory_limit': 4e9}
```

Here `largest_window` is the number of qubits in the largest window that was used. For a circuit, `time_step` and `order` are `None`. For an evolution
that was joined from several parts, `time_step` is the longest one and `order` the lowest. To use the settings in another calculation, pass them on:

```python
settings = result.settings
evolution = pt.time_evolution(heisenberg, duration=0.5, time_step=settings.pop("time_step"), order=settings.pop("order"))
again = pt.expectation(z[3, 3], square.neel_state(), evolution).compute(target_error=0.01, **settings)
```

**Time series.** One calculation gives the whole curve.

```python
series = quench.time_series()
series.times, series.values, series.estimated_errors
```

**Derivatives.** They show how the value changes when a term of the Hamiltonian grows. The Hamiltonian must already have a term on the same qubits.
A derivative can need larger windows than the value. They grow until its error reaches the target as well, as long as this takes no more than a few
seconds. It takes two states at once. If the largest windows do not fit into `memory_limit` twice, the derivative is computed from the smaller ones.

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

## Problems in files

```python
quench.save("magnet.json")
same_quench = pt.load_problem("magnet.json")
same_quench.compute(target_error=0.01)
```

The file is a text with the observable, the initial state, and the Hamiltonian with its duration, or the gates of a circuit. It can be read on another
machine and by other programs. Only numbers and names are read from it, and no code is run. A Hamiltonian that changes in time is a Python function and
cannot be saved.

If the problem has been solved, the file also has the last result and the last time series, and `same_quench.result` is there without a calculation.
It is left out if the problem in the file is changed later.

**States.** A derivative or a path tube needs the states of the calculation, which can take gigabytes. The result keeps them as long as a variable of
the program refers to it, and the problem keeps only the numbers. Without the states, `quench.result.derivative(...)` repeats the calculation first,
and the states then stay until the next `compute()`. They can be saved as well:

```python
result = quench.compute(method="path_tube", max_configurations=1000)
quench.save("quench.pathtube", states=True)
same_quench = pt.load_problem("quench.pathtube")
same_quench.result.path_tube(time=0.3)               # without another calculation
```

Keep the result in a variable until it is saved, as in this example. This file is a zip archive with the same text and with arrays that `numpy.load()` can read. `load_problem()` reads the text, and the arrays when they are
needed for the first time. Another version of PathTube uses the text alone. With windows the states take only a few kilobytes, and most of the time
of a derivative is its own calculation.
