# Interface

What a program needs, on one page. All code here was run, including the mistakes. The remaining options are in the
[interface document](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/docs/interface.md) of the package.

## Shape of a program

```python
import numpy as np
import pathtube as pt

qubits      = pt.Qubits(pt.SquareLattice(4, 5))             # 1. the qubits
x, y, z     = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - 2 * sum(x)
evolution   = pt.time_evolution(hamiltonian, duration=0.5)  # 2. exp(-i H t), or a pt.Circuit
problem     = pt.expectation(z[2, 2], qubits.all_zeros(), evolution)
result      = problem.compute(target_error=0.01)            # 3. nothing is computed before this line
print(result.value, result.estimated_error, result.converged)
```

## Conventions

| | |
|---|---|
| Units | $\hbar = 1$. `time_evolution(H, t)` is $e^{-iHt}$. |
| Operators | `pauli_x`, `pauli_y` and `pauli_z` are Pauli matrices with eigenvalues ±1. A spin is half of one, so $S_i \cdot S_j = (X_i X_j + Y_i Y_j + Z_i Z_j)/4$. |
| States | $\vert 0 \rangle$ has $Z = +1$ and is spin up. In `computational_basis_state("0110")` the first character belongs to qubit 0. |
| Rotations | `rotation_x(qubit, angle)` is $e^{-i\,\mathrm{angle}\,X/2}$, and `rotation_zz(first, second, angle)` is $e^{-i\,\mathrm{angle}\,ZZ/2}$. Qubits come first, the angle last. |
| Gates | They act on one or two qubits. `unitary(matrix, first, second)` uses the order $\vert \mathrm{first}\;\mathrm{second} \rangle$ = 00, 01, 10, 11, which is `np.kron(on_first, on_second)`. |
| Order in time | The first gate of a list acts first, and in `a.then(b)` the evolution `a` acts first. |
| Time of a circuit | Every layer of gates takes one unit of time. |
| Target | `target_error` is an absolute error of the whole observable, also if it is a sum. It is 0.01 if it is not given. |

## Operators

An operator is built from Pauli matrices with `+`, `-`, `*` and numbers, on any qubits and not only on the bonds of the lattice. The same kind of object
serves as Hamiltonian and as observable, so a sum such as the magnetization is computed in one calculation.

```python
magnetization = sum(z) / 20
filled        = (1 - z[0, 0]) / 2                               # numbers can be added
far_apart     = 0.3 * x[0, 0] * y[3, 4]                         # different matrices, any two qubits
```

## Particles

A filled site is the state $\vert 1 \rangle$, and its density is $(1 - Z)/2$. The table shows how the hopping
$c^\dagger_i c_j + c^\dagger_j c_i$ is written.

| particles | hopping |
|---|---|
| one particle, on any lattice or ring | $(X_i X_j + Y_i Y_j)/2$ |
| bosons that cannot share a site, on any lattice | $(X_i X_j + Y_i Y_j)/2$ |
| fermions on an open chain, hopping between neighbours | $(X_i X_j + Y_i Y_j)/2$ |
| fermions with spin on an open chain | the same, if the qubits first list all sites for spin up and then all sites for spin down |

With a phase, for example from a magnetic flux, $e^{i\varphi} c^\dagger_i c_j + \mathrm{h.c.}$ is
$[\cos\varphi\,(X_i X_j + Y_i Y_j) - \sin\varphi\,(X_i Y_j - Y_i X_j)]/2$. The number of particles is the number of ones in the initial state. If the
Hamiltonian conserves it, PathTube only follows the configurations with this number, and one particle on 40 sites takes seconds.

```python
SITES, PHASE = 6, 0.3
bonds  = [(site, (site + 1) % SITES) for site in range(SITES)]    # all in one direction
ring   = pt.Qubits(pt.Lattice(bonds))
rx, ry = ring.pauli_x, ring.pauli_y
flux   = -sum(np.cos(PHASE) / 2 * (rx[i] * rx[j] + ry[i] * ry[j])
              - np.sin(PHASE) / 2 * (rx[i] * ry[j] - ry[i] * rx[j]) for j, i in bonds)
one    = ring.computational_basis_state([1] + [0] * (SITES - 1))
```

## Lattices

All lattices have open edges. A site can be written with its name or with its number, and `qubits.lattice.bonds` is a list of pairs of numbers.

| lattice | size | name of a site |
|---|---|---|
| `Chain(sites)` | number of sites | number |
| `SquareLattice(rows, columns)` | rows × columns sites | (row, column), with the number row × columns + column |
| `TriangularLattice(rows, columns)` | rows × columns sites | (row, column), every second row shifted by half a site |
| `HoneycombLattice(rows, columns)` | rows × columns hexagons | (line, place) on the zigzag lines around the hexagons |
| `HeavyHexLattice(rows, columns)` | rows × columns hexagons | (line, place), with one more qubit on every edge of the hexagons |
| `KagomeLattice(rows, columns)` | rows × columns triangles | (row, column, corner) |
| `Lattice(bonds)` | any graph, for example a ring or a torus | number |

```python
honeycomb = pt.Qubits(pt.HoneycombLattice(3, 4))                  # 12 hexagons, 38 qubits
middle    = honeycomb.pauli_z[honeycomb.lattice.center]           # a site in the middle
processor = pt.Qubits(pt.HeavyHexLattice(3, 6))                   # with a qubit on every edge
ring      = pt.Qubits(pt.Lattice([(site, (site + 1) % 12) for site in range(12)]))
```

## Initial states

```python
up        = qubits.all_zeros()                                 # every qubit in |0>
neel      = qubits.neel_state()                                # neighbours opposite, qubit 0 in |0>
pattern   = qubits.computational_basis_state([0, 1] * 10)      # or a string of 0 and 1
plus      = qubits.product_state([[1, 1]] * 20)                # two amplitudes per qubit, normalized
pair      = pt.Circuit([pt.gates.hadamard(0), pt.gates.controlled_not(0, 1)])
entangled = pair.then(evolution)                               # a circuit in front of the evolution
```

A circuit in front of an evolution comes first in time as well. In `entangled.time_series()` the Hamiltonian starts at `pair.duration`, which is 2 here,
and not at 0.

## Evolutions in several parts

`then` joins any two evolutions or circuits on the same qubits. The gates that `pt.gates` does not have, such as a swap or a controlled phase, are
matrices for `unitary`, and may act on any two qubits.

```python
quench    = pt.time_evolution(hamiltonian, 0.3).then(pt.time_evolution(-0.5 * sum(x), 0.2))
SWAP      = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
phase     = np.diag([1, 1, 1, np.exp(0.25j * np.pi)])
two_gates = pt.Circuit([pt.gates.unitary(phase, 0, 3), pt.gates.unitary(SWAP, 1, 4)])
```

## Methods

`compute()` chooses the method. `print(result)` says which one it was, and `method=` sets it.

| `method` | what it does |
|---|---|
| `"state_vector"` | exact for a circuit, with all configurations of the qubits that influence the observable. A time evolution still has the error of its time step, and `target_error` limits it. |
| `"linked_clusters"` | exact calculations on growing windows around the observable, for time evolutions |
| `"windowed_path_tube"` | exact calculations on small windows, and one large window in which a path tube keeps the configurations that matter |
| `"path_tube"` | keeps the configurations that matter, in a basis that moves with the dynamics |
| `"averaging"` | keeps some qubits as quantum states and replaces the others by random signs, for circuits that scramble |
| `"auto"` | the default: small calculations first, then larger ones, until one of them reaches the target |

Qubits that cannot influence the observable are left out before the calculation starts. The path tube works with up to 62 qubits that remain. If there
are more, `"auto"` uses windows for a time evolution and averages for a circuit.

`result.settings` has the method, the time step and the size that were used, also those that were chosen automatically. They have the names of the
arguments of `time_evolution()` and `compute()`.

A problem can be saved to a file together with its last result, which is also available as `problem.result`. The file is a short text. With
`states=True` it also holds the states of the calculation, which can take gigabytes, and a derivative or a path tube does not repeat the calculation
after loading. A Hamiltonian that is a function of time cannot be saved.

```python
result.settings["method"], result.settings["time_step"]
problem.save("magnet.json")
same_problem = pt.load_problem("magnet.json")
same_problem.result.value
problem.save("magnet.pathtube", states=True)
```

## Classes

These objects come from the functions above, and a program rarely has to name them.

| class | where it comes from | what it offers |
|---|---|---|
| `pt.Operator` | sums and products of `pauli_x`, `pauli_y`, `pauli_z` | `+`, `-`, `*` and division by a number |
| `pt.ProductState` | `all_zeros()`, `neel_state()`, `product_state(...)` | the state for `expectation` |
| `pt.Gate` | the functions in `pt.gates` | an entry in the list of a `Circuit` |
| `pt.Evolution` | `time_evolution(...)`, `Circuit(...)` | `duration`, `then(b)`, and `adjoint()`, which runs it backwards |
| `pt.ExpectationValue` | `expectation(...)`, `otoc(...)` | `compute()`, `result`, `time_series()`, `save(file)`, `simulation_plan()` |
| `pt.Result` | `compute()` | `value`, `estimated_error`, `converged`, `settings`, `elapsed_seconds`, `derivative()` |
| `pt.PathTube` | `path_tube(time)` of a result with `method="path_tube"` | `contributions`, the shares of the kept configurations in the value |

```python
there_and_back = evolution.then(evolution.adjoint())             # ends in the initial state again
tube = problem.compute(method="path_tube", max_configurations=1024).path_tube(time=0.25)
tube.contributions[:5]                                           # the largest shares, at this time
```

## Derivatives and echoes

`derivative()` answers how the value changes when a term of the Hamiltonian grows. The Hamiltonian must already have a term on the same qubits. `otoc()`
computes $\langle (B(t)\,M)^2 \rangle$ from an echo: the circuit, the operator $B$, and the circuit backwards. The initial state has to be an eigenstate
of $M$ with eigenvalue 1.

```python
derivative = result.derivative(with_respect_to=z[2, 2] * z[2, 3])
derivative.value, derivative.estimated_error

scramble = pt.Circuit([pt.gates.hadamard(0), pt.gates.controlled_z(0, 1), pt.gates.hadamard(1)])
echo = pt.otoc(scramble, butterfly_operator=x[1], measured_operator=z[0],
               initial_state=qubits.all_zeros())
echo.compute().value
```

## Common mistakes

### A spin model written with Pauli matrices and no factor of 1/4

Nothing fails, and the evolution is four times too fast.

```python
J = 1.0
heisenberg = J / 4 * sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in qubits.lattice.bonds)
```

### The angle before the qubit

`rotation_x(0.3, 0)` does not fail, and turns qubit 0 by the angle 0. The right order is `rotation_x(qubit, angle)`.

```python
circuit = pt.Circuit([pt.gates.hadamard(0), pt.gates.rotation_x(0, 0.3),
                      pt.gates.rotation_zz(0, 1, 0.7)])
```

### Names of other packages

There is no `cnot`, `rx`, `cx` or `h`. The names are `controlled_not`, `rotation_x` and `hadamard`.

```python fails
pt.gates.cnot(0, 1)
# AttributeError: module 'pathtube.gates' has no attribute 'cnot'
```

### A Hamiltonian that depends on time, without a time step

Pass a function of time and a step that is short enough to follow it. A pulse that is shorter than a quarter of a step can be missed.

```python fails
pt.time_evolution(lambda t: 2 * t * z[0, 0] - sum(x), duration=1.0)
# ValueError: a time-dependent Hamiltonian needs a time_step, short enough to follow its changes
```
```python
sweep = pt.time_evolution(lambda t: 2 * t * z[0, 0] - sum(x), duration=1.0, time_step=0.01)
```

### A term on three or more qubits in the Hamiltonian

Terms act on one or two qubits. Observables may be products of any length.

```python fails
pt.time_evolution(z[0, 0] * z[0, 1] * z[0, 2], duration=1.0)
# NotImplementedError: Hamiltonian terms on more than two qubits are not supported in this version
```

### A list of gates in place of a circuit

Wrap it in `pt.Circuit`.

```python fails
pt.expectation(z[0, 0], qubits.all_zeros(), [pt.gates.hadamard(0)])
# TypeError: the evolution must be made by time_evolution() or be a Circuit, for example Circuit([gate, gate])
```

### A result used as a number

The number is `result.value`.

```python fails
float(problem.compute())
# TypeError: float() argument must be a string or a number, not 'StateVectorResult'
```

### A loop over times with one calculation for each

`time_series()` returns the whole curve. A given `time_step` puts several curves on the same times.

```python
steps  = pt.time_evolution(hamiltonian, 0.5, time_step=0.02)
series = pt.expectation(z[2, 2], qubits.all_zeros(), steps).time_series(target_error=0.01)
series.times, series.values, series.estimated_errors
```

### Commuting couplings along x in a circuit

A layer of `rotation_zz` gates commutes, and PathTube uses this to leave out all gates that cannot influence the observable. It does not look for the same
in a layer of `rotation_xx` gates, where a chain of overlapping gates seems to connect all qubits. The same model with x and z exchanged gives the same
physics and is faster to compute. `quantum_battery` is written in this way.

### Several fermions on a ring

The bond that closes the ring needs a sign that depends on the number of fermions. For two or more of them, $(XX + YY)/2$ is right on an open chain only.

## Reliable results

- Look at `result.converged`. If it is `False`, a warning was printed and the value has the error `result.estimated_error`. A larger `memory_limit`, a larger
  `largest_window` or a shorter time may help. Exact windows have up to 25 qubits if `largest_window` is not given, and up to 28 or 30 where this is cheap
  enough. Where the state stays close to a few patterns, as in a magnet with strong Ising couplings, a path tube continues in a larger window, and
  `method="windowed_path_tube"` with a larger `max_configurations` takes it further. Without a `memory_limit`, a calculation uses up to 4 GB, or
  half of the memory of a machine with less than 8 GB.
- The estimated error is not a strict bound. Compare with an independent value first: an exact formula, a small system that NumPy solves with matrices, or a
  published number. Every example shows one.
- Without a `time_step`, a constant Hamiltonian gets one that suits the target. A step that you give is not made shorter, and its error is part of
  `estimated_error`.
- `print(problem.simulation_plan())` shows how many qubits influence the observable. Up to 27 of them can be solved exactly in 4 GB, with
  `method="state_vector"`.
- Errors of products and differences are not added up for you. `fermion_light_cone` shows how to do it for a connected correlation.

## Outside of this version

Several fermions in two dimensions or on a ring, noise, measurements in the middle of a circuit, ground states and thermal states, sites with more than two levels,
and Hamiltonian terms on more than two qubits.

## Signatures

### `pt`

```python
Qubits(number_of_qubits_or_lattice)
Chain(number_of_sites)
SquareLattice(rows, columns)
TriangularLattice(rows, columns)
HoneycombLattice(rows, columns)
HeavyHexLattice(rows, columns)
KagomeLattice(rows, columns)
Lattice(bonds, number_of_sites=None, coordinates=None)
time_evolution(hamiltonian, duration, time_step=None, order=2)
Circuit(gates, number_of_qubits=None)
Circuit.from_openqasm(text)
expectation(observable, initial_state, evolution=None)
otoc(circuit, butterfly_operator, measured_operator, initial_state, order=1)
```

### `pt.gates`

```python
pauli_x(qubit)
pauli_y(qubit)
pauli_z(qubit)
hadamard(qubit)
rotation(letter, qubit, angle)
rotation_x(qubit, angle)
rotation_y(qubit, angle)
rotation_z(qubit, angle)
rotation_xx(first, second, angle)
rotation_yy(first, second, angle)
rotation_zz(first, second, angle)
controlled_not(control, target)
controlled_z(first, second)
iswap(first, second)
fermionic_simulation(first, second, swap_angle, phase_angle)
unitary(matrix, *qubits)
```

### `qubits`

```python
all_zeros()
neel_state()
computational_basis_state(bits)
product_state(single_qubit_states)
```

### `evolution`

```python
then(following)
adjoint()
```

### `problem`

```python
compute(target_error=None, max_configurations=None, memory_limit=None, method='auto',
    largest_window=None, selection='path_tube', qubits_per_group=4, kept_worldlines=None,
    random_draws=None)
time_series(target_error=None, max_configurations=None, memory_limit=None, method='auto',
    largest_window=None, qubits_per_group=4)
simulation_plan(qubits_per_group=4, perturbed=())
worldlines()
```

### `result`

```python
derivative(with_respect_to)
path_tube(time)
```
