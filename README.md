<p align="center"><a href="https://hao-zhang-quantum.github.io/PathTube/"><img src="docs/images/banner.png" alt="PathTube home page" width="100%"></a></p>

<p align="center">
<a href="https://hao-zhang-quantum.github.io/PathTube/"><img src="docs/images/button_home.png" alt="Home page" width="148"></a>&nbsp;
<a href="https://hao-zhang-quantum.github.io/PathTube/tutorial/"><img src="docs/images/button_tutorial.png" alt="Tutorial" width="148"></a>&nbsp;
<a href="https://hao-zhang-quantum.github.io/PathTube/examples/"><img src="docs/images/button_examples.png" alt="Examples" width="148"></a>&nbsp;
<a href="https://hao-zhang-quantum.github.io/PathTube/guide/"><img src="docs/images/button_documentation.png" alt="Documentation" width="148"></a>
</p>

<p align="center">Latest version: <a href="CHANGELOG.md"><b>0.1.3</b></a> &nbsp;|&nbsp; C++ backend with a Python interface &nbsp;|&nbsp; <code>pip install pathtube</code></p>

<p align="center">Hao Zhang and Matthew Otten, <b>Simulating quantum processors at both extremes of Feynman path spreading</b>,<br>
<a href="https://arxiv.org/abs/2612.44801">arXiv:2612.44801</a> [quant-ph] (2026)</p>

## The algorithm

**PathTube is a classical algorithm for quantum dynamics, based on Feynman paths.** It simulates quantum circuits and interacting electrons, and
computes what a quantum processor measures: the expectation value of an observable after the time evolution. This value comes mainly from a thin
bundle of Feynman paths, the **path tube**. By focusing on these paths and approximating the others, PathTube gets accurate results efficiently.

<p align="center"><img src="docs/images/algorithm.png" alt="Where the paths concentrate, a frame that moves with the dynamics keeps them on few configurations. Where they scramble, the worldlines that the path tube passes through stay quantum and the others become random signs." width="100%"></p>

An **evolution kernel** evolves the state in a basis that moves with the dynamics. One of two **compression engines** limits what is kept:

| | Tracking engine | Averaging engine |
|:--|:--|:--|
| **where paths** | concentrate | scramble |
| **it keeps** | the configurations that matter for the observable | the worldlines that matter for the observable, and random signs replace the others |
| **largest calculation** | Hubbard model, 72 qubits | quantum echoes, 65 qubits |

<p align="center"><a href="https://hao-zhang-quantum.github.io/PathTube/examples/worldlines.html"><img src="docs/images/worldlines.gif" alt="Colored tiles move through a lattice of 36 qubits and return, among plus and minus signs" width="440"></a></p>

<p align="center"><sub><b>The averaging engine at work</b> on a quantum echo of 36 qubits. The 8 colored tiles are quantum states that move along<br>
their worldlines and return to where they started. The other 28 are random signs.</sub></p>

## Example 1: Google's 65-qubit quantum echoes

To our knowledge, PathTube is the **first open-source algorithm that reproduces [Google's 65-qubit OTOC<sup>(2)</sup> results](https://arxiv.org/abs/2506.10191)**,
and we are the **first to report a higher signal-to-noise ratio (SNR) than that of the processor: 3.7 or higher**, given Google's estimate of 2 to 3
for the processor. The 50 circuits take **2.8 A100 GPU-hours in total**.

<p align="center"><img src="docs/images/snr_65q.png" alt="Estimated SNR of PathTube against its correlation with the processor" width="540"></p>

### How we estimate the SNR

No exact values exist at 65 qubits, so the SNR is inferred from two correlations.

<p align="center"><img src="docs/images/snr_howto.png" alt="The measured correlation between PathTube and the processor is the product of their correlations with the exact values; dividing by that of the processor gives that of PathTube." width="88%"></p>

- When the errors of PathTube and of the processor are independent, &rho;<sub>obs</sub> = &rho;<sub>PathTube</sub> &times; &rho;<sub>dev</sub>, here 0.91 = 0.963 &times; 0.944.
- Google estimates the SNR of the processor at 2 to 3. We take 3, which gives the lowest SNR for PathTube.

### Reproduce it

This takes 45 minutes on four A100 GPUs with 80 GB. [Details, and a check with 35 worldlines](repro/65q_worldlines/README.md).

```bash
git clone https://github.com/hao-zhang-quantum/PathTube && cd PathTube/repro/65q_worldlines
pip install -r requirements.txt && export PY=$(which python)
bash fetch_data.sh ~/pathtube_data > pt_env.sh && . ./pt_env.sh    # Google's circuits, 42 MB
NGPU=4 OUT=$PWD/out_fast bash run_fast.sh                          # 50 circuits, 600 values
$PY readout.py out_fast --expect 0.9096 --tol 0.002
$PY plot_snr.py out_fast --out snr.png                             # the figure above
```

**No GPU?** Replace `out_fast` by `reference/w33_fast_values.tsv` in the last two lines.

**All 600 computed values** are in the citable [release v0.1.0](https://github.com/hao-zhang-quantum/PathTube/releases/tag/v0.1.0), DOI [10.5281/zenodo.25620929](https://doi.org/10.5281/zenodo.25620929).

## Example 2: Your own quantum dynamics, in Python

```bash
pip install pathtube
```

This installs a ready-made package on Linux, macOS and Windows. Write down the lattice, the Hamiltonian or circuit, and the observable:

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
result = magnetization.compute(target_error=0.01)
result.value, result.estimated_error
```

`compute()` selects a suitable engine and estimates the error. [What it computes and how](kernel/README.md).

The [documentation](https://hao-zhang-quantum.github.io/PathTube/guide/) has 27 complete programs to start from, from a single spin to recent
experiments. AI assistants can read all of it in [one text file](https://hao-zhang-quantum.github.io/PathTube/llms-full.txt).

## Run it yourself

| calculation | hardware | start with |
|:--|:--|:--|
| your own circuit or spin Hamiltonian | CPU | [documentation with 27 examples](https://hao-zhang-quantum.github.io/PathTube/guide/), [Python interface](kernel/README.md) |
| Google's quantum echoes, 65 qubits | GPUs with 80 GB | [repro/65q_worldlines](repro/65q_worldlines/README.md) |
| Hubbard quench, 72 qubits | GPU with 96 GB | [repro/72q_magnetization](repro/72q_magnetization/README.md) |
| Hubbard quench, 32 qubits | GPU | [hubbard_orbital.sh](examples/hubbard_orbital.sh), [hubbard_plaquette.sh](examples/hubbard_plaquette.sh) |

**Requirements:** Python 3.9+ and NumPy. On GPUs also SciPy and CuPy, and for the Hubbard model the CUDA toolkit 13, a C++ compiler and Eigen 3.4.

## Acknowledgement

We developed PathTube between May and November 2026, and reached a correlation of 0.91 with the 65-qubit processor.
While preparing our manuscript, we became aware of two concurrent works on the same circuits, by
[Cárdenes Wuttig et al.](https://arxiv.org/abs/2612.25068) and by [Bermejo and Cerezo](https://arxiv.org/abs/2612.17283).

As of 25 December 2026, we have found no public code for either work, and neither reports an SNR relative to the exact values at 65 qubits.

MIT license.
