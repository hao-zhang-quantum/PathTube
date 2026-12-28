# PathTube

**PathTube is a classical algorithm for quantum dynamics, based on Feynman paths.** You write down a quantum circuit or a Hamiltonian, an initial
state and an observable. PathTube computes what a quantum processor would measure, the expectation value of the observable after the evolution,
and estimates the error of the result.

```bash
pip install pathtube
```

[Home page](https://hao-zhang-quantum.github.io/PathTube/) |
[Tutorial](https://hao-zhang-quantum.github.io/PathTube/tutorial/) |
[Examples](https://hao-zhang-quantum.github.io/PathTube/examples/) |
[Source code](https://github.com/hao-zhang-quantum/PathTube)

## The idea

The state of 50 qubits has 2<sup>50</sup> amplitudes, one for each configuration of zeros and ones. Storing them takes 18 petabytes. For the
value of a single observable, however, many of them hardly matter.

Feynman paths show which ones do. A quantum system goes from configuration to configuration along all possible paths at once, and every path
contributes an amplitude. A measured value depends on the paths that start in the initial state and also lead to the observable. They form a
bundle, the **path tube**.

<p align="center"><img src="https://raw.githubusercontent.com/hao-zhang-quantum/PathTube/main/docs/images/path_tube.png" alt="Three pictures of a particle on a chain: a cone that opens from the start, a cone that closes at the detector, and the lens where both overlap." width="100%"></p>

*A particle on a chain, computed exactly. Time runs from left to right. Left: the sites that the particle reaches from its starting point. Middle:
the sites from which it can reach the detector. Right: the sites that contribute to the signal in the detector.*

PathTube follows the path tube and approximates everything outside it.

## Two engines

How wide the path tube is depends on the dynamics. PathTube has one engine for each of the two extremes.

<p align="center"><img src="https://raw.githubusercontent.com/hao-zhang-quantum/PathTube/main/docs/images/algorithm.png" alt="Where the paths concentrate, a frame that moves with the dynamics keeps them on few configurations. Where they scramble, the worldlines that the path tube passes through stay quantum and the others become random signs." width="100%"></p>

- **The tracking engine, where paths concentrate.** Interacting spins often stay close to a few configurations, provided that the basis moves
  along with them. The engine updates this basis at every step. It keeps the configurations that matter for both the state and the observable.
- **The averaging engine, where paths scramble.** A random circuit spreads over exponentially many configurations in any basis. The engine
  therefore looks at worldlines, the paths along which the states of single qubits move through the circuit. The worldlines that matter for the
  observable remain quantum states. Random signs replace the others, and the result is averaged over several draws of these signs.

Many problems need neither. Small ones are solved exactly, and in a large system the value can often be put together from exact solutions on
small windows, which follow the couplings of the Hamiltonian on any lattice or graph. `compute()` chooses the method. [More about the methods](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/docs/methods.md)

## A first calculation

On a lattice of 6 x 6 spins, all spins point up and a magnetic field is switched on. We compute the magnetization near the center at time 0.5.

```python
import pathtube as pt

qubits      = pt.Qubits(pt.SquareLattice(6, 6))
hamiltonian = (-sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds)
               - sum(qubits.pauli_x))

magnetization = pt.expectation(
    observable    = qubits.pauli_z[3, 3],
    initial_state = qubits.all_zeros(),
    evolution     = pt.time_evolution(hamiltonian, duration=0.5),
)
print(magnetization.compute(target_error=0.01))
```

```text
0.868089, estimated error 0.002 (windows 0.0008, time step 0.0008); exact windows of up to 15 qubits, 4.4 s
```

The complete state of these 36 spins would fill a terabyte of memory. PathTube found that windows of 15 sites are enough, and chose the time
step itself. `magnetization.time_series()` returns the whole curve up to this time.

## What it can compute

| | examples |
|---|---|
| Quenches | [a magnet in a field](https://hao-zhang-quantum.github.io/PathTube/examples/ising_quench.html), [two magnons that bind](https://hao-zhang-quantum.github.io/PathTube/examples/two_magnons.html), [the Kitaev honeycomb](https://hao-zhang-quantum.github.io/PathTube/examples/kitaev_honeycomb.html), [a kagome lattice](https://hao-zhang-quantum.github.io/PathTube/examples/kagome_quench.html), [long-range interactions between ions](https://hao-zhang-quantum.github.io/PathTube/examples/long_range_ions.html) |
| Driven systems | [a time crystal](https://hao-zhang-quantum.github.io/PathTube/examples/time_crystal.html) |
| Circuits | [127 qubits, read from OpenQASM](https://hao-zhang-quantum.github.io/PathTube/examples/kicked_ising_127.html) |
| Quantum echoes | [how a disturbance spreads](https://hao-zhang-quantum.github.io/PathTube/examples/quantum_echo.html), [an echo on 36 qubits](https://hao-zhang-quantum.github.io/PathTube/examples/worldlines.html) |
| Quantum algorithms | [optimization on a graph of 48 nodes](https://hao-zhang-quantum.github.io/PathTube/examples/maxcut_qaoa.html) |
| Derivatives | [how much every bond and every field matters](https://hao-zhang-quantum.github.io/PathTube/examples/sensitivity_map.html) |

PathTube takes any circuit of one- and two-qubit gates, and any Hamiltonian with terms on one or two qubits, constant or changing in time. This
version does not cover fermions, noise, ground states, or terms on more than two qubits. The GPU programs for electrons on a lattice and for
Google's 65-qubit echoes are in the [GitHub repository](https://github.com/hao-zhang-quantum/PathTube).

## Accuracy

Every result has an `estimated_error`, and the calculation grows until this estimate is below `target_error`. If that is not possible, `compute()`
returns the best value it has and says so in a warning. The estimate is not a strict bound. In a comparison with an independent program on
17 600 random problems, 15 000 values were reported as converged, and none of them missed its target error. Problems with very many weak couplings
can still mislead it.
[How the error is estimated and tested](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/docs/accuracy.md)

## Documentation

| | |
|---|---|
| [Interface](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/docs/interface.md) | how to write down a problem, and all options of `compute()` |
| [Methods](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/docs/methods.md) | what the four methods do, and how one of them is chosen |
| [Accuracy](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/docs/accuracy.md) | how the error is estimated, and how the package is tested |
| [Example scripts](https://github.com/hao-zhang-quantum/PathTube/tree/main/kernel/examples) | fourteen short programs that can be run as they are |

Ready-made packages with compiled C++ kernels exist for Linux, macOS and Windows and for Python 3.9 to 3.14. On other systems pip compiles the
kernels itself, with the C++17 compiler that it finds.

The algorithm is described in Hao Zhang and Matthew Otten, *Simulating quantum processors at both extremes of Feynman path spreading* (2026).
MIT license.
