# Reproducing the 65-qubit echo correlators

PathTube-Worldline keeps W of the 65 worldlines of Google's quantum-echo circuits quantum and replaces the others by random signs. The
off-diagonal correlators C4_off of the 50 circuits are then compared with the processor's. Two runs are provided:

| | main run | two-copy check |
|---|---|---|
| kept worldlines W | 33 | 35 |
| sign tables per circuit | 4 | 8 |
| engine | one direct state vector per value (`rc/trunc/wl_fast.py`) | two random copies, compressed at one cut (`rc/waist/`) |
| GPUs per value | 1 (80 GB) | 4 (80 GB each) |
| values | 600 | 1200 |
| cost on A100 | **2.8 GPU-hours** | 150 GPU-hours |
| rho_obs (Pearson, 50 circuits) | 0.9096, 68% 0.895 to 0.930 | 0.9096, 68% 0.896 to 0.931 |
| start with | `run_fast.sh` | `run_node.sh` |

The main run gives the 65-qubit result of the paper; the two-copy run checks it with more worldlines, and the two agree in rho_obs. For the main run, other choices of the four sign tables give 0.89 to 0.91 (mean 0.90), so the third digit is not
significant.

## The main run (W = 33)

```bash
pip install -r requirements.txt; export PY=$(which python)
bash fetch_data.sh ~/pathtube_data > pt_env.sh && . ./pt_env.sh
NGPU=4 OUT=$PWD/out_fast bash run_fast.sh                          # rerun the same line to resume
$PY readout.py out_fast --expect 0.9096 --tol 0.002 --compare reference/w33_fast_values.tsv
$PY plot_snr.py out_fast --out snr.png                             # Fig. 5(a) of the paper, from your values
```

The state vector of W = 33 takes 69 GB in single precision, so each GPU needs 80 GB. Several nodes: start `run_fast.sh` on each with the same
`OUT` and with `NODE_ID` and `NNODES` set. There is no sampling in this run, so two GPUs agree to single-precision rounding, about 1e-7 per
value. A quick look at one circuit takes about 3 minutes on one GPU: `NGPU=1 CIRC=0:1 OUT=$PWD/out_one bash run_fast.sh`, then
`$PY readout.py out_one --compare reference/w33_fast_values.tsv`.

`rc/trunc/wl_fast.py` explains how the run is made fast. With a smaller `KEPT` list it fits smaller GPUs, at a lower rho_obs.

## The two-copy check (W = 35)

The kept part is evolved with the two-copy (waist) engine. Published values:

| quantity | published value |
|---|---|
| rho_obs (Pearson, 50 circuits) | **0.9096** |
| 68% bootstrap interval over circuits | 0.896 to 0.931 |
| classical SNR for a processor of SNR 3 / 2.5 (independent errors) | 3.68 / 6.66 |
| processor SNR at which both are equally close to the exact values | 3.29 |

W is a knob: any W >= 32 can be run with the same rule, and the cut layer is lowered automatically when the larger kept set no longer fits
in GPU memory (`plan_cut.py`).

### What you need

- **GPUs**: NVIDIA A100 80 GB, 4 per node (the published run used 4 GPUs per value and 4 nodes at a time). Other cards with at least
  80 GB should work; the memory model of `plan_cut.py` is calibrated on this setting, and on smaller cards it would pick a lower cut
  layer that has not been tested.
- **Time** (measured by running this folder as written on a Slurm cluster with 4 x A100 80 GB per node): 1200 values (50 circuits x
  8 sign tables x 3 branches) at a median 112 s per value per node (5th to 95th percentile 110 to 115 s), **37.4 node-hours** of
  computation. Run as two chains of 4 nodes (circuits 0-24 and 25-49) in 4-hour windows, each chain needed two windows, 5.8 hours of
  wall time and 23 allocated node-hours (the nodes of a chain finish their circuits at different times). The quick check below is
  96 values, **about 3 node-hours**.
- **Scratch disk** (`WORKROOT`): the waist samples are written to disk; plan on a few hundred GB per node at W = 35 (the kept amplitudes
  per waist are F 2^W = 2.1e9 per copy) and on several TB per node from W = 40 on. A parallel or local NVMe file system; on file systems
  without `O_DIRECT` set `HG_DIRECT=0`.
- **Software**: Python 3.9+, numpy 2, scipy, cupy for CUDA 12 (`requirements.txt` names the versions of the published run).
- **Data**: Google's circuits and processor values (Zenodo 15640503, CC BY 4.0), fetched and checked by `fetch_data.sh`; not shipped here.

### Steps

```bash
cd repro/65q_worldlines
pip install -r requirements.txt                       # in the environment you will run with
export PY=$(which python)
bash fetch_data.sh ~/pathtube_data > pt_env.sh && . ./pt_env.sh   # downloads 42 MB, checks the md5, sets GCACHE
```

**1. Read the published values (no GPU, seconds).** `reference/m35_published_values.tsv` holds the 1200 values of the published run.

```bash
$PY readout.py reference/m35_published_values.tsv --expect 0.9096
```
prints rho_obs = 0.9096, 68% 0.896 to 0.931, and `expected 0.9096: OK`.

**2. Quick check (8 circuits x 4 sign tables, 96 values, about 3 node-hours on one 4 x A100 80 GB node).**

```bash
export OUT=$PWD/out_quick WORKROOT=/fast/disk/pt_quick
CIRC=0:8 SIGNS=4 bash run_node.sh                    # one node, 4 GPUs; rerun the same line to resume
$PY readout.py out_quick --compare reference/quick_check_values.tsv
```
The published values of these 96 entries give rho_obs = 0.9914 on the 8 circuits (68% 0.979 to 0.997). On A100 GPUs with the software
versions of `requirements.txt` the values come out bit for bit as published (the reproduction run matched all 1200). On other GPUs or
library versions the waist draws can change (they depend on floating-point sums near the selection threshold): expect per-value
differences of the order of the per-value noise, about 1e-3, a correlation with the published values above 0.99, and rho_obs on the
8 circuits within a few hundredths of 0.991.

**3. The full W = 35 run (1200 values).** On a Slurm cluster, edit the account and constraint lines of `slurm_example.sh` and submit
it (resubmit to continue); inside `srun` each node finds its share from Slurm, while a plain shell counts as one node. A rerun on other
GPUs need not be bit-identical, so the readout is checked with `--tol 0.02` (the 68% interval is 0.896 to 0.931); on A100 with the
listed versions it gives rho_obs = 0.9096 and `rms difference 0.00e+00` against the published values. On machines without Slurm, start one `run_node.sh` per node with `NODE_ID` and `NNODES` set:

```bash
export OUT=$PWD/out_w35 WORKROOT=/fast/disk/pt_w35
NODE_ID=0 NNODES=4 bash run_node.sh                  # on node 0; NODE_ID=1, 2, 3 on the others (same OUT, shared or merged later)
$PY readout.py out_w35 --expect 0.9096 --tol 0.02 --compare reference/m35_published_values.tsv
```

## Other W

```bash
$PY plan_cut.py --W 37 --mem 80
```
prints the kept set, the block sizes 2^kL / 2^kH for each cut layer T, the layer chosen for the memory budget, and the kept fraction F
for equal noise. Then run with `W=37 TCUT=auto F=auto bash run_node.sh` (or give `TCUT`, `F` or an explicit `KEPT` yourself).

- **Kept set** (the rule of the paper): start from B32, the 32 worldlines that spend the most layers inside the light cones of the
  measured and butterfly operators (after the screening described in the paper), and add one worldline at a time, the one whose
  starting qubit leaves the fewest two-qubit gates across the boundary of the starting qubits of the set. From B32: W33 +18, W34 +40,
  W35 +8 (the published set), W36 +58, W37 +63, W38 +62, ...
- **Cut layer**: the planner takes the largest even layer T <= `TCUT_MAX` (26) whose largest block fits; at 80 GB this gives T = 26 for
  W35, 24 for W36 and 22 for W37 (blocks 2^31, 2^31, 2^30). The cut layer changes how the estimator is assembled, not its expectation
  value: W35 at T = 26 and at T = 22 agree within the noise.
- **Kept fraction**: the per-value noise of the two-copy estimator follows sigma = 0.82 (0.785/F)^2 / sqrt(2^W) on these circuits.
  `F=auto` keeps sigma = 0.002 per value (F = 0.0369, 0.0310, 0.0261 for W = 35, 36, 37); the published W35 uses F = 0.062
  (sigma about 7e-4). Time and disk grow with F 2^W.
- In the paper rho_obs stays near 0.91 from W = 33 to 37; going to larger W is a test of that plateau, not a route to a different
  number.

## Files

| file | what it does |
|---|---|
| `config.env` | the published settings (every value can be overridden from the environment) |
| `plan_cut.py` | kept set for a given W, cut layer for a memory budget, equal-noise F |
| `fetch_data.sh` | download and check Google's archive, build the JSON cache (`rc/units/google_pickle.py`, executes nothing from the file) |
| `run_node.sh`, `rank.sh` | one node: NGPU ranks on one value at a time, resumable; failed ranks restart together (at most 3 times) |
| `slurm_example.sh` | a batch script template |
| `readout.py` | rho_obs, bootstrap interval, implied SNR, per-value comparison with a reference |
| `run_fast.sh` | the main run (W = 33), one process per GPU, resumable |
| `plot_snr.py` | the SNR figure from value files |
| `reference/` | the 600 values of the main run, the 1200 values of the two-copy check, and their 96-value quick-check subset |

Output: `OUT/n<node>/values_U.tsv`, one row per value (n W k seed branch F R U se X pairs seconds neg signs kept), headed by every
setting; a resumed run refuses a file written with other settings. The engine itself is `rc/waist/tw_dist_k.py` with `hgt_dist.py`;
this folder adds no physics.
