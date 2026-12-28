# Accuracy

[Introduction](../README.md) | [Interface](interface.md) | [Methods](methods.md) | **Accuracy**

The estimated error is not a strict bound. This page explains where it comes from, how it was tested, and what it does not cover.

## The parts of the error

`estimated_error` is the sum of three parts, which the result also lists one by one.

| | |
|---|---|
| `time_step_error` | from splitting the evolution into time steps, measured by repeating a calculation with shorter time steps. Without a `time_step`, `time_evolution` leaves the choice to `compute()`, which makes the steps as long as the target allows |
| `window_error` | from the correlations that do not fit into the windows, measured by the changes of the value while the windows grow by at least five qubits, or by two on chains and rings if no term of the observable acts on more than two |
| `truncation_error` | from the configurations that the path tube left out, measured by the changes of the value as their number grows; or from the worldlines that were replaced and the scatter between the draws |

## Values that settle too early

A value that has stopped changing with the window size is not always right, so `compute()` looks further in four ways:

- Around the observable nothing may happen until something arrives from far away. The windows are therefore also computed for a second initial
  state, in which neighbouring qubits point in different directions, and the larger error counts. In windows of more than 16 qubits the second state
  is followed only if it decides whether the target is reached. Otherwise its error is assumed to fall no faster than it did before. If the
  observable is a product of three or more Pauli matrices, the qubits point closer to their axes, because the value would otherwise be almost
  zero. Once such a product has decayed, its changes are measured relative to what is left of it, for each product by itself.
- Larger windows can hold the same surroundings of the observable as smaller ones, for example if only their far ends have grown. The windows that
  are compared differ in the distance up to which every qubit shares a window with the observable, by at least one step along the strongest
  couplings.
- The values have to settle at earlier times as well. In an echo, the qubits lose their entanglement again, and then the windows agree with each
  other although all of them are wrong. What they missed stays missing afterwards. The estimated error is therefore divided by the smallest
  fraction of the entanglement that was left at any time.
- Couplings that fall off slowly with the distance enter the windows little by little, and so do the partners of a qubit that has very many of
  them. The value then changes little from one size to the next although much is still missing. The change is therefore multiplied by the ratio of
  the influence that is still left out to the influence that was added. Both follow from the strengths of the couplings: for every qubit of the
  observable, for the observable together with its strongest partners, and for qubits near it that have many partners. With couplings to near
  neighbours of similar strength only, nothing is left out.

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

## Tests with random problems

The results are compared with an independent program,
[`reference.py`](https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/tests/reference.py), which uses NumPy and textbook definitions
only. It solves small problems with matrix exponentials, and problems on up to 60 qubits as free fermions, as a few flipped spins, as Clifford
circuits, or as pure *ZZ* couplings. This is the result for version 0.1.2 and 17 600 random problems:

| random problems | comparisons | true error above the estimate | reported as converged | of these, true error above the target |
|---|---|---|---|---|
| spin models on small lattices and graphs | 2000 | 0 | 2000 | 0 |
| the same with windows only | 1987 | 0 | 555 | 0 |
| couplings between all qubits that fall off with the distance, up to 60 qubits, windows only | 2000 | 1 | 651 | 0 |
| a few qubits coupled to up to 45 others at rest, windows only | 1000 | 17 | 321 | 0 |
| products of up to 12 Pauli matrices on chains of 16 to 60 sites, windows only | 1000 | 0 | 290 | 0 |
| chains of free fermions, 16 to 60 sites | 1000 | 1 | 987 | 0 |
| square lattices with one or two flipped spins, 16 to 49 sites | 1000 | 2 | 1000 | 0 |
| Clifford circuits, 20 to 60 qubits | 1000 | 0 | 991 | 0 |
| time series | 6302 | 0 | 6002 | 0 |
| Hamiltonians that change in time | 1000 | 1 | 915 | 0 |
| evolutions with two Hamiltonians, one after the other | 1000 | 0 | 943 | 0 |
| echoes | 1493 | 3 | 507 | 0 |
| random circuits | 2885 | 0 | | |
| path tube with few configurations | 1000 | 3 | | |
| averaging engine with few worldlines | 949 | 0 | | |
| derivatives | 3300 | 1 | | |

The 6700 values for which nothing was left out agree with the independent program to within 1e-13. In the rows with windows only, the windows are
kept small, with no more than 17 qubits, and `compute()` does not change to another method. Without these restrictions, it reaches the target far
more often.

Among 400 further problems with qubits at rest, two of the 141 values that were reported as converged missed the target, with errors of 0.13 and
0.04 instead of 0.03. In both, the value was passing a turning point while the windows grew, so that it changed little although much was missing.

With only a few dozen configurations the estimate of the path tube is too small more often, in one case out of five. The same holds for problems
that are difficult for the path tube: among 89 long chains of free fermions, the true error was above the estimate seven times, by a factor of up
to five. `compute()` uses the windows for most such chains.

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
- **Influences that cancel.** If the partners on both sides of a qubit act on it with opposite signs, for example at a domain wall with couplings
  that fall off with the square of the distance, the value can stay at zero while the windows grow, and the estimated error is too small.
- **Derivatives.** They come with their own estimated error, which does not contain the time step. It is infinite if the windows are too small to
  show how accurate the derivative is.
- **Short pulses.** A pulse in a time-dependent Hamiltonian that is shorter than a quarter of `time_step` can be missed. Write such a pulse as an
  evolution of its own and join the parts with `then`.
- **Long times.** The number of configurations and the size of the windows that are needed grow quickly at long times and in circuits that scramble
  strongly.
