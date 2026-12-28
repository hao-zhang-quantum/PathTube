# Reproducing the magnetization of the 72-qubit Hubbard quench

A Néel state with a hole at the center evolves for 1.2/J on open lattices of 5 × 5 and 6 × 6 sites (50 and 72 qubits), at U = 4J and 8J.
Fig. 3 of the paper compares two curves of the staggered magnetization, both assembled from windows of the lattice:

| | windows | how they are evolved |
|---|---|---|
| exact | sides of up to four sites, at U = 4J also 4 × 5 | the full state vector, `lc/exact/exact_window.cpp` |
| PathTube | sides of up to four sites | up to 12 sites with every configuration kept, 4 × 4 with a fixed number of them |

`lc/expansion.py` adds the windows up. Only one window of each symmetry class is evolved.

## The curves from the stored windows

```bash
python curves.py --out curves          # seconds, needs numpy and scipy
```

This writes the four pairs of curves and compares them with the values stated in the paper:

| largest difference up to t = 1.2/J, per site | 5 × 5 | 6 × 6 |
|---|---|---|
| PathTube and exact, U = 8J | 0.0017 | 0.0019 |
| PathTube and exact, U = 4J | 0.021 | 0.029 |
| exact with and without its largest windows, U = 8J | 0.0013 | 0.0047 |
| exact with and without its largest windows, U = 4J | 0.0007 | 0.0035 |

The last two rows show how far the sum over windows has converged. `reference/` holds the magnetization of every window at 61 times.

## The windows

Build the two engines with `examples/hubbard_orbital.sh` and `examples/hubbard_plaquette.sh`, then

```bash
export GPU=0 OUT=$PWD/windows
bash run_windows.sh lists              # windows of up to 12 sites, both values of U
bash run_windows.sh orbital            # 4 x 4 at U = 4J, 8.4 million determinants
bash run_windows.sh plaquette          # 4 x 4 at U = 8J, 3 million configurations
bash run_windows.sh curves             # the curves from these runs
```

| run | cost |
|---|---|
| `orbital` | 3 windows, about 1.6 hours each on one A100 (80 GB) |
| `plaquette` | 3 windows, about 24 hours each on one GPU with 96 GB |
| `exact 4`, `exact 8` | up to 4 × 4: a few minutes per window on 12 cores, 4 GB of memory |
| `BIG=1` with `exact 4` | four windows of 4 × 5: 5 to 8 hours each on 40 cores, 744 GB of memory |

- `K=1e4 M=1e4` in front of the commands gives a quick trial at a lower accuracy.
- Finished windows are skipped, so the same line continues an interrupted run. A single window cannot be continued.
- `bash run_windows.sh exact 4` and `exact 8` evolve the exact windows again, on CPUs only.

`lc/tests/run_gates.sh` compares the exact program with free fermions and with windows from other programs, and repeats `curves.py`.
