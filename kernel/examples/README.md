# Examples

Every script can be run as it is, and has a page with an interactive picture in the
[example library](https://hao-zhang-quantum.github.io/PathTube/examples/).

| script | what it calculates |
|---|---|
| [`ising_quench.py`](ising_quench.py) | 36 spins after a magnetic field is switched on |
| [`triangular_lattice.py`](triangular_lattice.py) | a Heisenberg antiferromagnet between the square and the triangular lattice |
| [`kagome_quench.py`](kagome_quench.py) | how fast spins at 120 degrees lose their order on a kagome and on a triangular lattice |
| [`kitaev_honeycomb.py`](kitaev_honeycomb.py) | the energy that moves between the three kinds of bonds of the Kitaev model |
| [`two_magnons.py`](two_magnons.py) | two flipped spins in a ferromagnet of 64 spins, free or bound |
| [`long_range_ions.py`](long_range_ions.py) | correlations in a chain with interactions over any distance |
| [`time_crystal.py`](time_crystal.py) | a magnet that is kicked periodically |
| [`kicked_ising_127.py`](kicked_ising_127.py) | a circuit on the 127 qubits of an IBM processor, read from OpenQASM |
| [`quantum_echo.py`](quantum_echo.py) | the out-of-time-order correlator of a random circuit |
| [`worldlines.py`](worldlines.py) | an echo on 36 qubits with the averaging engine, for a growing number of worldlines |
| [`maxcut_qaoa.py`](maxcut_qaoa.py) | a quantum optimization circuit on a random graph of 48 nodes |
| [`sensitivity_map.py`](sensitivity_map.py) | derivatives with respect to every bond and field |
| [`weak_plaquettes.py`](weak_plaquettes.py) | weakly coupled blocks at late times, with the path tube |
| [`growing_windows.py`](growing_windows.py) | how accurate windows of different sizes are |

```bash
pip install pathtube
git clone https://github.com/hao-zhang-quantum/PathTube && cd PathTube
python kernel/examples/ising_quench.py
```
