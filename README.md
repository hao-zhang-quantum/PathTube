<p align="center"><img src="docs/images/banner.png" alt="PathTube" width="100%"></p>

<p align="center">Hao Zhang and Matthew Otten, <b>Simulating quantum processors at both extremes of Feynman path spreading</b>,<br>
arXiv:<i>coming very soon</i> [quant-ph] (2026)</p>

<p align="center"><b><a href="https://hao-zhang-quantum.github.io/PathTube/tutorial/">Play the tutorial</a></b>: how PathTube works, in six short interactive levels</p>

## The algorithm

**PathTube is a classical algorithm that simulates quantum dynamics**, of quantum circuits and of interacting electrons. It computes what a
quantum processor measures: the expectation value of an observable after the time evolution.

Such a value is carried by a thin bundle of Feynman paths, the **path tube**, and PathTube keeps its errors off this tube.

<p align="center"><img src="docs/images/algorithm.png" alt="Where the paths concentrate, a frame that moves with the dynamics keeps them on few configurations. Where they scramble, the worldlines that the path tube passes through stay quantum and the others become random signs." width="100%"></p>

## Example 1: Google's 65-qubit quantum echoes, OTOC<sup>(2)</sup>

To our knowledge, the **first open-source algorithm that reproduces [Google's 65-qubit OTOC<sup>(2)</sup> results](https://arxiv.org/abs/2506.10191)**,
with a **higher signal-to-noise ratio: 3.7, assuming that of Google's processor is 3**.
The 50 circuits take **2.8 A100 GPU-hours in total**.

<p align="center"><img src="docs/images/snr_65q.png" alt="Estimated SNR of PathTube against its correlation with the processor" width="560"></p>

<p align="center"><sub>The errors of PathTube and of the processor are taken as independent; <a href="#how-we-estimate-the-snr-at-65-qubits">how we estimate the SNR</a>.</sub></p>

<p align="center"><b><a href="https://github.com/hao-zhang-quantum/PathTube/releases/tag/v0.1.0">Release v0.1.0</a></b>: all 600 computed values, the figure, and the code behind them, in a citable, time-stamped release<br>
DOI: <a href="https://doi.org/10.5281/zenodo.25620929">10.5281/zenodo.25620929</a></p>

**Reproduce it** (NVIDIA GPUs with 80 GB; 45 minutes on four A100s):

```bash
cd repro/65q_worldlines
pip install -r requirements.txt && export PY=$(which python)
bash fetch_data.sh ~/pathtube_data > pt_env.sh && . ./pt_env.sh    # Google's circuits, 42 MB
NGPU=4 OUT=$PWD/out_fast bash run_fast.sh                          # 50 circuits, 600 values
$PY readout.py out_fast --expect 0.9096 --tol 0.002
$PY plot_snr.py out_fast --out snr.png                             # the figure above
```

No GPU? Replace `out_fast` by `reference/w33_fast_values.tsv` in the last two lines. [Details, and a check with 35 worldlines](repro/65q_worldlines/README.md).

## How we estimate the SNR at 65 qubits

No exact values exist at 65 qubits, so the SNR is inferred from two correlations.

<p align="center"><img src="docs/images/snr_howto.png" alt="The measured correlation between PathTube and the processor is the product of their correlations with the exact values; dividing by that of the processor gives that of PathTube." width="100%"></p>

- When the errors of PathTube and of the processor are independent, &rho;<sub>obs</sub> = &rho;<sub>PathTube</sub> &times; &rho;<sub>dev</sub>, here 0.91 = 0.963 &times; 0.944.
- Google estimates the SNR of the processor at 2 to 3. We take 3, which gives the lowest SNR for PathTube.

## Engines

An **evolution kernel** evolves the state in a basis that moves with the dynamics, and one of two **compression engines** limits the number of configurations.
Supported in the current version:

**Averaging engine** (`rc/`), where the paths scramble: quantum circuits
- Off-diagonal OTOC<sup>(2)</sup> of Google's quantum-echo circuits, at 18 to 40 qubits and at 65 qubits

**Tracking engine** (`core/`, `mp/`, `lc/`), where the paths concentrate: real-time dynamics of the 2D Fermi-Hubbard model
- Open lattices of up to 6 × 6 sites (72 qubits)
- Hole-doped Néel and singlet-product initial states
- Staggered magnetization, doublon density and hole-doublon Wilson lines
- To get started, run `examples/hubbard_orbital.sh` or `examples/hubbard_plaquette.sh`

**Requirements:** Python 3.9+, NumPy, SciPy and CuPy. The tracking engine also needs the CUDA toolkit and Eigen 3.4.

## Acknowledgement

We developed PathTube between May and November 2026, and reached a correlation of 0.91 with the 65-qubit processor.
While preparing our manuscript, we became aware of two concurrent works on the same circuits, by
[Cárdenes Wuttig et al.](https://arxiv.org/abs/2612.25068) and by [Bermejo and Cerezo](https://arxiv.org/abs/2612.17283).

As of 25 December 2026, we have found no public code for either work, and neither reports an SNR relative to the exact values at 65 qubits.

MIT license.
