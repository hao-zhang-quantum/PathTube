# Methods

[Introduction](../README.md) | [Interface](interface.md) | **Methods** | [Accuracy](accuracy.md)

`compute()` first removes every gate that cannot influence the observable. These are the gates outside its light cone, and those inside that
commute with it, such as a *ZZ* coupling next to a measurement of *Z*, or an *XX* coupling next to one of *X*. It then chooses between five
methods. `method="state_vector"` and so on ask for one of them.

| method | what it does | what it is for |
|---|---|---|
| `state_vector` | keeps every configuration of the qubits that matter | whatever fits into `memory_limit`: about 27 qubits in the default 4 GB, and more if the evolution conserves the number of ones, possibly after 0 and 1 are exchanged on some qubits |
| `linked_clusters` | puts the value together from exact calculations on windows, small sets of qubits around the observable | time evolutions of systems of any size, with couplings between any qubits |
| `windowed_path_tube` | adds one larger window, which is solved by a path tube | later times than exact windows reach, above all in ordered magnets |
| `path_tube` | keeps the configurations that matter for the observable | states that stay close to a few patterns, up to 62 qubits that matter |
| `averaging` | keeps the worldlines that matter for the observable, and puts random signs in place of the others | circuits that scramble, such as quantum echoes, on any number of qubits |

The path tube is the tracking engine, and `averaging` is the averaging engine.

## The choice

`compute()` starts with small calculations: a state vector that takes a few seconds, windows of up to 16 qubits, and a path tube of 1024
configurations. If the target asks for more, it goes on to

1. one large window with a path tube next to the exact ones, if a path tube of 1024 configurations discards little there; larger exact windows come
   first if they take less time,
2. larger exact windows,
3. the complete state vector,
4. for circuits, the averaging engine with up to 24 worldlines,
5. a path tube as large as `memory_limit` allows.

The first result that reaches the target is returned. If none does, `compute()` returns the one with the smallest estimated error and says so in a
warning.

## Linked clusters

Information spreads at a finite speed, so for a while a local observable does not notice how large the system is. Its value is put together from
exact calculations on windows, small sets of qubits around the observable. Overlaps of windows are subtracted, so that everything that fits into a
window counts exactly once.

**No lattice is needed.** The windows follow the couplings of the Hamiltonian. Each one starts from a qubit, a pair, or a shortest loop near the
observable, and takes in next the qubit that influences the start most: through a strong coupling, or in several ways. On a square lattice this
gives squares and diamonds, on a kagome lattice stars, and in a disordered system windows that stretch along the strong bonds.
Couplings at all distances, as in chains of ions, are allowed as well. If every qubit is coupled equally strongly to all others, no windows exist,
and `compute()` uses the other methods.

**The windows grow until the value settles**, by default up to 25 qubits. They reach up to 28, or 30 if the evolution conserves the number of
ones, if the memory is large enough and the additional step takes no more than about a minute, or a few minutes if the last step has changed the
value by less than the target. In models with Ising couplings, the qubits outside act on a window with their average polarization, see
[Accuracy](accuracy.md#magnets-with-ising-couplings). Copies of a window that are
translated, rotated, mirrored or numbered differently are computed once, so that a large uniform system costs little more than a small one.
`largest_window=30` and a larger `memory_limit` reach later times.

Echoes are left to the other methods, because inside a small window an echo can cancel although it does not in the whole system.

## Windows with a path tube

An exact window ends at about 25 to 30 qubits. A path tube can hold more, up to 62, if the state stays close to a few patterns. So one large window
around the observable joins the exact ones, and a path tube takes the place of the state vector there. By the rule for overlaps the large window
counts exactly once, and everything outside of it lies in small windows that are solved exactly.

In a window of up to 25 qubits the exact value is known as well. PathTube measures there by how much a path tube is wrong that discards as much
of the state, and corrects the value in the large window by it. The path tubes take time steps that are up to 16 times longer than those of the
exact windows. Most of the error of these steps is removed by the correction as well. What remains, for example for a signal that comes from
outside of the smaller window, is measured by repeating the calculation in the large window with other time steps. The steps are shortened if
necessary. The large window grows until the target is reached, or until the path tube is no longer accurate enough.

By default `compute()` keeps up to 65 536 configurations there, and tries no larger window once the path tubes have taken more than about ten minutes
on eight processors. At late times, a calculation that misses the target can still take an hour. With `method="windowed_path_tube"` it goes on to
262 144 configurations and to all sizes of the window, which reaches later times but can take hours, and with `max_configurations` as far as you like.

How much the edge of the large window matters is measured as for exact windows, see [Accuracy](accuracy.md#magnets-with-ising-couplings), with one
more path tube for each of the four sides.

## Path tube

Qubits are described in groups of up to four, which on a square lattice are the 2 x 2 plaquettes. Each group has its own basis, which moves with
the state, so that few configurations are enough. A backward pass finds out how much each configuration matters for the observable. The kernel
keeps those that matter, takes the first-order effect of the others out of the value, and extrapolates what remains to all configurations, see
[Accuracy](accuracy.md#extrapolation-of-the-path-tube).

This works best where the groups are coupled more weakly to each other than inside, and there it reaches later times than the windows.

## Averaging

**Worldlines.** Every two-qubit gate is written as single-qubit gates, a coupling of the form exp(i (a XX + b YY + c ZZ)), and possibly a SWAP. A
SWAP only moves the states of the two qubits. The state that starts in a qubit therefore has a path through the circuit, its worldline.

**Random signs.** Some worldlines are kept as quantum states. In their couplings to all others, X, Y and Z of the other qubit are replaced by random
signs, whose mean is the value that they have while the qubits are not entangled. A gate and its inverse in an echo get the same signs. What
remains is a circuit on the kept worldlines. It is simulated exactly, and the value is the average over several draws of the signs.

**Selection.** The engine starts with the worldlines that connect the observable with the operators inside the echo, and adds those that change the
value most. `kept_worldlines=12` fixes their number, and `kept_worldlines=[3, 4, 9]` selects them by the qubits in which they start.

**More worldlines than fit into memory.** If the complete state of the kept worldlines does not fit into `memory_limit`, the circuit is divided into
two or three pieces that fit. Between the pieces, configurations are selected at random in two independent copies. This does not change the mean
and adds to the scatter.

In a time evolution with short time steps, new signs at every step have little effect. There `compute()` uses this method only if it is asked for
with `method="averaging"`.
