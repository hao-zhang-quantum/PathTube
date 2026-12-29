# Methods

[Introduction](../README.md) | [Interface](interface.md) | **Methods** | [Accuracy](accuracy.md)

`compute()` first removes every gate that cannot influence the observable. It then chooses between four methods. `method="state_vector"` and so on
ask for one of them.

| method | what it does | what it is for |
|---|---|---|
| `state_vector` | keeps every configuration of the qubits that matter | whatever fits into `memory_limit`: about 27 qubits in the default 4 GB, and more if the evolution conserves the number of ones |
| `linked_clusters` | puts the value together from exact calculations on windows, small sets of qubits around the observable | time evolutions of systems of any size, with couplings between any qubits |
| `path_tube` | keeps the configurations that matter for the observable | states that stay close to a few patterns, up to 62 qubits that matter |
| `averaging` | keeps the worldlines that matter for the observable, and puts random signs in place of the others | circuits that scramble, such as quantum echoes, on any number of qubits |

The path tube is the tracking engine, and `averaging` is the averaging engine.

## The choice

`compute()` starts with small calculations: a state vector that takes a few seconds, windows of up to 16 qubits, and a path tube of 1024
configurations. If the target asks for more, it goes on to

1. larger windows,
2. the complete state vector,
3. for circuits, the averaging engine with up to 24 worldlines,
4. a path tube as large as `memory_limit` allows.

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

**The windows grow until the value settles**, by default up to 25 qubits. They reach up to 28 if the last step has changed the
value by less than the target, the memory is large enough, and the additional step takes no more than a few minutes. Copies of a window that are
translated, rotated, mirrored or numbered differently are computed once, so that a large uniform system costs little more than a small one.
`largest_window=30` and a larger `memory_limit` reach later times.

Echoes are left to the other methods, because inside a small window an echo can cancel although it does not in the whole system.

## Path tube

Qubits are described in groups of up to four, which on a square lattice are the 2 x 2 plaquettes. Each group has its own basis, which moves with
the state, so that few configurations are enough. A backward pass finds out how much each configuration matters for the observable. The kernel
keeps those that matter, and reads off the error made by leaving out the others.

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
