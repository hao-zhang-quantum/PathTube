# Accuracy

[Introduction](../README.md) | [Interface](interface.md) | [Methods](methods.md) | **Accuracy**

The estimated error is not a strict bound. This page explains where it comes from, how it was tested, and what it does not cover.

## The parts of the error

`estimated_error` is the sum of three parts, which the result also lists one by one.

| | |
|---|---|
| `time_step_error` | from splitting the evolution into time steps, measured by repeating a calculation with shorter time steps. Without a `time_step`, `time_evolution` leaves the choice to `compute()`, which makes the steps as long as the target allows |
| `window_error` | from the correlations that do not fit into the windows, measured by the changes of the value while the windows grow by at least five qubits, or by two on chains and rings if no term of the observable acts on more than two |
| `truncation_error` | from the configurations that the path tube left out, measured by the changes of the value as their number grows, before and after they are taken into account; or from the worldlines that were replaced and the scatter between the draws |

## Values that settle too early

A value that has stopped changing with the window size is not always right, so `compute()` looks further in five ways:

- Around the observable nothing may happen until something arrives from far away. The windows are therefore also computed for a second initial
  state, in which neighbouring qubits point in different directions, and the larger error counts. In windows of more than 16 qubits the second state
  is followed only if it decides whether the target is reached, or if this takes less than half of the work done so far. Otherwise its error is
  assumed to fall no faster than it did before. If nothing at all happens in the given state, the second one is the only witness, and a quarter of
  its change one step before counts as well. If the observable is a product of three or more Pauli matrices, the qubits point closer to their
  axes, because the value would otherwise be almost zero. Once such a product has decayed, its changes are measured relative to what is left of
  it, for each product by itself.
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
- The configurations in a path tube can agree with each other while the ones that were left out would change the value. If `compute()` has a value
  from windows as well, the two are compared. Windows and path tubes leave out different things, so if the values differ by more than the error of
  the windows, the excess counts as an error of the path tube.

## Magnets with Ising couplings

If every qubit takes part in all of its couplings with the same Pauli matrix, as in the Ising model with any fields, the windows are not cut out of
an empty surrounding. Every qubit outside acts on them with its average polarization, which is found in small windows of nine qubits around it. In
333 random evolutions of 16 to 18 qubits, this brought the median error down to between a third and a sixth.

If the couplings are also stronger than the fields, a second measure shows how much can arrive from outside. The polarization of the qubits outside
is turned by 45 degrees, to four sides, and twice the largest change of the value is taken as the influence of the edge. It replaces the second
initial state where it is smaller. In a magnet in a weak field little gets from the edge to the observable, and the target is reached at much later
times.

For couplings through which qubits exchange their states, as in the Heisenberg model, none of this is done, because a flipped spin can enter a window
although the average polarization outside does not show it. In a strong field, or under a series of pulses, Ising couplings pass on flipped spins in
the same way. The second measure is therefore not used if the fields on any qubit exceed the sum of its couplings for more than a short time. In this
sum a coupling counts as no stronger than the weakest link that is needed to connect the qubits, because strong couplings within a small group do not
stop what is passed on from group to group.

## Extrapolation of the path tube

What is left out of a path tube changes the value, and the largest part of this change is known: at every step, the amplitudes that were carried
back from the observable tell how much the discarded configurations would have contributed. This part is taken out of the value. What remains
falls in proportion to the discarded weight, so two calculations with different numbers of configurations give the value without any omission.
The change is limited. The observable is taken to be no larger in the discarded part than in the part that is kept, and a quantity without
fluctuations, such as a conserved number of particles, is not changed at all.

The truncation error is one and a half times the largest difference between the values that should agree: before and after each of the two steps,
and with fewer configurations. It is at least three quarters of the discarded weight times the size of the observable or of its fluctuations,
because the kept part can be one in which the observable happens to vanish. Once more than a hundredth of the state has been discarded, a third
of the previous estimate is added.

A time series has no backward pass, and its values are those of the configurations that are kept.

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
circuits, or as pure *ZZ* couplings. This is the result for version 0.1.4 and 18 000 random problems:

| random problems | comparisons | true error above the estimate | reported as converged | of these, true error above the target |
|---|---|---|---|---|
| spin models on small lattices and graphs | 2000 | 0 | 2000 | 0 |
| the same with windows only | 990 | 0 | 329 | 0 |
| couplings between all qubits that fall off with the distance, up to 60 qubits, windows only | 1000 | 0 | 319 | 0 |
| a few qubits coupled to up to 45 others at rest, windows only | 1000 | 14 | 317 | 2 |
| products of up to 12 Pauli matrices on chains of 16 to 60 sites, windows only | 1000 | 0 | 303 | 0 |
| chains of free fermions, 16 to 60 sites | 1000 | 0 | 989 | 0 |
| square lattices with one or two flipped spins, 16 to 49 sites | 1000 | 1 | 1000 | 0 |
| Clifford circuits, 20 to 60 qubits | 1000 | 0 | 971 | 0 |
| time series | 21511 | 0 | 20511 | 0 |
| Hamiltonians that change in time | 1000 | 0 | 895 | 0 |
| evolutions with two Hamiltonians, one after the other | 1000 | 0 | 945 | 0 |
| echoes | 1490 | 1 | 510 | 0 |
| random circuits | 2895 | 0 | | |
| products and sums of operators | 2000 | 0 | | |
| path tube with few configurations | 1000 | 1 | | |
| averaging engine with few worldlines | 956 | 0 | | |
| derivatives | 4000 | 1 | | |

The 10 800 expectation values for which nothing was left out agree with the independent program to within 1e-12. In the rows with windows only,
the windows are kept small, with no more than 17 qubits, and `compute()` does not change to another method. Without these restrictions, it reaches
the target far more often.

A further 27 000 problems with other random numbers gave 43 000 converged results. One of them missed the target, with an error of 0.07 instead
of 0.05.

Windows of up to 26 qubits were tested on 150 Ising chains of 60 sites, again against free fermions. The target was reached for 128 chains, in all
of them correctly, and the true error was never more than half of the estimate.

The two failures in the table have errors of 0.14 instead of 0.05 and of 0.08 instead of 0.03. Many qubits at rest around a few others are the
hardest case for the windows: the value can pass a turning point while they grow, so that it changes little although much is missing.

Weakly coupled parts can also deceive the windows if these are smaller than one of the parts. For two rings of ten qubits with a coupling of 0.1
between them, windows of up to 14 qubits gave an error of 0.042 and an estimate of 0.022.

Path tubes that are too small for their problem were tested separately: 1000 small problems with only 16 to 48 configurations, and 150 long chains
of free fermions on which a path tube of 8192 configurations never reached the target. The true error was below the estimate in all of them.
`compute()` uses the windows for most such chains.

To repeat this with 1000 problems of every kind on 8 processes, and to run the tests of the package:

```bash
git clone https://github.com/hao-zhang-quantum/PathTube && cd PathTube
pip install ".[test]" && pytest          # pytest -m slow runs the slow tests, which take another 15 minutes
python kernel/tests/random_problems.py 8 1000
```

## Limits

- **Unknown errors.** If the error of the time step cannot be measured, which happens for circuits with an echo on many qubits, it is `nan` and the
  result does not count as converged. The same happens for a path tube if a given `time_step` is too coarse for strong couplings far away from the
  observable. The truncation error is infinite if the path tube has discarded so much that hardly anything of the state is left.
- **Influences that cancel.** If the partners on both sides of a qubit act on it with opposite signs, for example at a domain wall with couplings
  that fall off with the square of the distance, the value can stay at zero while the windows grow, and the estimated error is too small.
- **States at rest.** If all spins around the observable are at rest and flipped ones arrive from far away, windows that are too small rarely reach
  the target, but the estimated error can still be several times too small.
- **Derivatives.** They come with their own estimated error, which contains the time step and is at least as large as the error of the value in the
  same windows, multiplied by the duration. It is infinite if the windows are too small to show how accurate the derivative is, or if there is
  not enough memory to compare time steps.
- **Short pulses.** A pulse in a time-dependent Hamiltonian that is shorter than a quarter of `time_step` can be missed. Write such a pulse as an
  evolution of its own and join the parts with `then`.
- **Long times.** The number of configurations and the size of the windows that are needed grow quickly at long times and in circuits that scramble
  strongly.
