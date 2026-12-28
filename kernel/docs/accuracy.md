# Accuracy

[Introduction](../README.md) | [Interface](interface.md) | [Methods](methods.md) | **Accuracy**

The estimated error is not a strict bound. This page explains where it comes from, how it was tested, and what it does not cover.

## The parts of the error

`estimated_error` is the sum of three parts, which the result also lists one by one.

| | |
|---|---|
| `time_step_error` | from splitting the evolution into time steps, measured by repeating a calculation with shorter time steps. Without a `time_step`, `time_evolution` leaves the choice to `compute()`, which makes the steps as long as the target allows |
| `window_error` | from the correlations that do not fit into the windows, measured by the changes of the value as the windows grow |
| `truncation_error` | from the configurations that the path tube left out, measured by the changes of the value as their number grows; or from the worldlines that were replaced and the scatter between the draws |

## Values that settle too early

A value that has stopped changing with the window size is not always right, so `compute()` looks further in three ways:

- Around the observable nothing may happen until something arrives from far away. The windows are therefore also computed for a second initial
  state, in which neighbouring qubits point in different directions, and the larger error counts. In windows of more than
  20 sites the second state is followed only if the target is within reach. Otherwise its error is assumed to fall no faster than it did before.
- If the couplings reach over several sites, windows of different sizes can hold the same partners of a qubit. The windows that are compared
  differ at least by the range of the couplings.
- The values have to settle at earlier times as well. In an echo, the qubits lose their entanglement again, and then the windows agree with each
  other although all of them are wrong. What they missed stays missing afterwards. The estimated error is therefore divided by the smallest
  fraction of the entanglement that was left at any time.

## The averaging engine

The influence of what is not kept is measured directly, in three ways of which the largest counts:

- The other worldlines are added on trial, one by one and in coupled pairs. Their influences are combined as the root of the sum of the squares.
  Once more than 12 worldlines are kept, the trial is made with the most important 12 of them. It is left out if these 12 do not connect the
  observable with the operators inside the echo.
- Before a value is accepted, other worldlines are added until 20 are kept, all at once, because in circuits with strong entanglement several of
  them can matter together although none of them does alone.
- Seen from the observable, the value is a sum over Pauli strings. The 4096 strings with the largest coefficients are followed back to the
  initial state, on all worldlines. Close to Clifford circuits they carry nearly the whole value, and a different result shows that the
  worldlines that are kept miss a signal that is spread over many qubits. In circuits that scramble, the 4096 strings soon hold less than half
  of the observable, and then nothing is concluded from them.

The estimated error is the sum of this influence, the change since fewer worldlines were kept, the difference between signs with and without
their mean, and twice the standard error of the average. A signal that needs many more than 20 worldlines at once, in a circuit that is neither
close to a Clifford circuit nor scrambles completely, can still go unnoticed.

## Tests against complete calculations

The estimate was compared with the complete state vector for thousands of random problems on 4 to 21 sites:

- Ising and XXZ models with couplings to nearest neighbours and over two or three sites
- uniform, staggered, random and domain-wall initial states
- sudden and slow changes of the Hamiltonian, and echoes
- for the averaging engine, random circuits with one or two inserted operators, some of them rewritten in ways that leave the result unchanged

The last row has problems on 20 to 60 sites that can be solved exactly in another way, namely chains of free fermions and square lattices with a
few flipped spins.

| calculation | cases | true error above the estimate | reported as converged | of these, true error above the target |
|---|---|---|---|---|
| state vector | 5752 | 0.5 % | 5631 | 1 |
| linked clusters | 994 | 0.1 % | 576 | 0 |
| path tube, 256 to 4096 configurations | 2991 | 0.7 % | 1336 | 0 |
| time-dependent Hamiltonians, state vector | 232 | 0 | 119 | 0 |
| echoes, state vector and path tube | 1154 | 1.5 % | 1154 | 0 |
| echoes made with pulses, linked clusters | 566 | 0.2 % | 15 | 0 |
| random circuits, averaging engine | 5130 | 0 | 3036 | 0 |
| random circuits, method chosen by `auto` | 4881 | 0.3 % | 2861 | 0 |
| points of time series, linked clusters and state vector | 4371 | 0 | 2822 | 0 |
| points of time series with echoes made with pulses, linked clusters | 7295 | 0.1 % | 1663 | 0 |
| points of time series, path tube | 17135 | 0.1 % | 5273 | 1 |
| derivatives, linked clusters | 539 | 0.7 % | | |
| derivatives, path tube | 3600 | 0.1 % | | |
| exactly solvable problems on large lattices | 568 | 0.9 % | 212 | 0 |

In the two cases in which a converged result missed its target, the true error was 1.1 and 1.5 times the target.
With only a few dozen configurations the estimate of the path tube is too small more often, in one case out of five.

## An independent program

The results are also compared with an independent program,
[`reference.py`](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/tests/reference.py), which uses NumPy and textbook definitions
only. It solves small problems with matrix exponentials, and problems on up to 60 qubits as free fermions, as a few flipped spins, or as Clifford
circuits. In 120 000 random problems, the methods that keep everything agreed with it to within 1e-11. Of the 248 000 values that were reported as
converged, one missed its target error, by 19 %.

To repeat this with 1000 problems of every kind on 8 processes, and to run the tests of the package:

```bash
git clone https://github.com/hao-zhang-quantum/PathTube && cd PathTube
pip install ".[test]" && pytest
python kernel/tests/random_problems.py 8 1000
```

## Limits

- **Unknown errors.** If the error of the time step cannot be measured, which happens for circuits with an echo on many qubits, it is `nan` and the
  result does not count as converged. The same happens for a path tube if a given `time_step` is too coarse for strong couplings far away from the
  observable. The truncation error is infinite if the path tube has discarded so much that hardly anything of the state is left.
- **Derivatives.** They come with their own estimated error, which does not contain the time step. It is infinite if the windows are too small to
  show how accurate the derivative is.
- **Short pulses.** A pulse in a time-dependent Hamiltonian that is shorter than a quarter of `time_step` can be missed. Write such a pulse as an
  evolution of its own and join the parts with `then`.
- **Long times.** The number of configurations and the size of the windows that are needed grow quickly at long times and in circuits that scramble
  strongly.
