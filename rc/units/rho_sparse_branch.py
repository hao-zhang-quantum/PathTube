#!/usr/bin/env python3
"""Driver of the sparse engine (rho_unit_sparse.py): every (circuit k, branch b, unit shape, m) is one run spread over all ranks. Rank 0 appends the
values to OUT/values.tsv (circuit, branch, unit, m, C4, discarded weight, seconds, over), flushed at once; a rerun skips finished rows.
over > 0 means that a rank buffer lost entries of the global top m (raise SLACK). Same Pauli strings as rho_unit_branch.py (seed 4242 + k),
NSAMP of them. The first line is a stamp with the settings and the md5 of the engine sources (comments included) and of the unit plans;
a rerun with another stamp stops.
One node (default): one process per entry of GPUS (a GPU may appear twice), ShmComm. PT_COMM=mpi: one MPI task per GPU over any number of
nodes (srun --gpus-per-task=1), MpiComm; GPUS is not read, each task takes the GPU it sees (SLURM_LOCALID modulo the visible count).
usage: python rho_sparse_branch.py nq
env:   GZIP / GCACHE, UNITS (3x3; ";"-separated, shapes in unit_plan.py), PT_M (comma list), CIRC (a:b, default 0:50), NSAMP (2), GPUS, OUT,
       PT_PLANS (directory of the plans of shapes rK, pK, nK), PT_COMM, and the engine's DTYPE, SLACK, BUF, SINK, SPARSE_BLOCK, GPU_EIGH"""
import os, re, sys, glob, time, shutil, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "8")                         # before numpy: unbounded BLAS threads per rank fight over the host in eigh
import numpy as np
from multiprocessing import Process, Barrier
HERE = os.path.dirname(os.path.abspath(__file__))
def stamp(nq):
    md5 = hashlib.md5(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("rho_unit_sparse.py", "unit_plan.py", "sparse_comm.py", "rho_unit.py", "rho_google.py", "google_circ.py"))).hexdigest()
    plans = sorted(f for sh in os.environ.get("UNITS", "3x3").split(";") if re.fullmatch(r"[rpn]\d+", sh) for f in glob.glob(os.path.join(os.environ["PT_PLANS"], f"{nq}_*_{sh.replace('p', 'r')}.json")))   # a shape name is one plan: a rerun on a regenerated plan stops here
    pmd5 = hashlib.md5(b"".join(open(f, "rb").read() for f in plans)).hexdigest()
    ge = f" GPU_EIGH={os.environ['GPU_EIGH']}" if int(os.environ.get("GPU_EIGH", "0")) else ""     # absent when off: the host path's stamp keeps its form
    ge += f" SINK={os.environ['SINK']}" if float(os.environ.get("SINK", "2")) != 2 else ""
    return f"# rho_sparse_branch nq={nq} DTYPE={os.environ.get('DTYPE', 'c128')} BUF={os.environ.get('BUF', '1')} SLACK={os.environ.get('SLACK', '3')} SPARSE_BLOCK={os.environ.get('SPARSE_BLOCK', '')}{ge} engine_md5={md5} plans_md5={pmd5}"
def prepare(nq):
    """check the stamp, drop a partial last row, write the stamp on a new file; the finished rows"""
    OUT = os.environ["OUT"]; os.makedirs(OUT, exist_ok=True); fn = os.path.join(OUT, "values.tsv"); st = stamp(nq); done = set()
    if os.path.exists(fn):
        good = 0; raw = open(fn, "rb").read()
        for l in raw.decode().splitlines(True):
            if not l.endswith("\n"): break
            if l.startswith("#"):
                if l.rstrip("\n") != st: sys.exit(f"{fn} was written by another setting: {l.strip()} (now {st})")
            else:
                r = l.split("\t")
                if len(r) != 8: break
                done.add((int(r[0]), int(r[1]), r[2], int(r[3])))
            good += len(l.encode())
        if good < len(raw): os.truncate(fn, good); print(f"# dropped a partial last row of {fn}", flush=True)
    else: open(fn, "w").write(st + "\n")
    return done
def task_list():
    a, b = (int(x) for x in os.environ.get("CIRC", "0:50").split(":")); NS = int(os.environ.get("NSAMP", "2"))
    units = os.environ.get("UNITS", "3x3").split(";"); ms = [int(float(x)) for x in os.environ["PT_M"].split(",")]
    return [(k, br, sh, m) for k in range(a, b) for br in range(NS + 1) for sh in units for m in ms]
def worker(rank, gpu, P, bar, nq, tag, done, tasks):
    try:
        from sparse_comm import ShmComm
        work(rank, gpu, ShmComm(rank, P, bar, tag) if P > 1 else None, nq, done, tasks)
    except BaseException: bar.abort(); raise                          # the other ranks leave their barrier with an error
def work(rank, gpu, comm, nq, done, tasks):
    import rho_unit_sparse as E
    from google_circ import load
    import cupy as xp; xp.cuda.Device(gpu).use()
    f = open(os.path.join(os.environ["OUT"], "values.tsv"), "a") if rank == 0 else None
    NS = int(os.environ.get("NSAMP", "2")); key = None
    for k, b, sh, m in tasks:
        if (k, b, sh, m) in done: continue
        if key != k:
            C = load(nq, k); rng = np.random.default_rng(4242 + k); key = k
            strings = [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(NS)]
        t0 = time.time(); v = E.run_unit(xp, C, [strings[b]], m, sh, comm)[0]; st = E.LAST_STATS[0]
        over, efb = (int(x) for x in comm.allreduce(np.array([st["over"], st["efb"]], dtype=np.int64))) if comm else (0, st["efb"])
        iv = np.zeros(comm.size if comm else 1); iv[rank if comm else 0] = st.get("imb", 0.0); imb = float((comm.allreduce(iv) if comm else iv).max())   # largest rank load after a cut / (m / P)
        if st.get("overlog"): print(f"  circuit {k} branch {b} rank {rank} over steps (pair, ua, ub, kind, kept, buffer m, sink thr, cut thr): {st['overlog']}", flush=True)
        if rank == 0:
            f.write(f"{k}\t{b}\t{sh}\t{m}\t{v:.15e}\t{E.LAST_DISCARD[0]:.15e}\t{time.time() - t0:.0f}\t{over}\n"); f.flush()
            if over: print(f"@@OVER@@ circuit {k} branch {b} {sh} m {m}: {over} pair steps lost entries of the global top m (the row is kept, column 8; raise SLACK)", flush=True)
            if st.get("diag"):                                        # FRAME_DIAG: labels used per unit after each pair step, a side file
                with open(os.path.join(os.environ["OUT"], "frame_diag.tsv"), "a") as g: g.writelines(f"{k}\t{b}\t{sh}\t{m}\t" + "\t".join(map(str, r)) + "\n" for r in st["diag"])
            print(f"  circuit {k} branch {b} {sh} m {m}: {v:+.6f} w {E.LAST_DISCARD[0]:.4f} {time.time() - t0:.0f} s peak {st['peak']} moved {st['moved']} over {over} eigh {st['t'].get('eigh', 0):.0f} s host redo {efb} imb {imb:.3f} mem {' '.join(f'{k} {v:.1f}' for k, v in st.get('mem', {}).items())}{' live ' + ' '.join(f'{k} {v:.2f}' for k, v in st['live'].items()) if st.get('live') else ''}{' host ' + ' '.join(f'{k} {v:.2f}' for k, v in st['hlive'].items()) if st.get('hlive') and max(st['hlive'].values()) > 0 else ''} pool {E.devpool(xp).total_bytes() / 2**30:.1f} GB", flush=True)
def mpi_main(nq):
    from sparse_comm import MpiComm
    comm = MpiComm(); W = comm.c
    try:
        done = prepare(nq) if comm.rank == 0 else None; done = W.bcast(done, root=0)      # rank 0 alone touches the file before anyone appends
        import cupy as xp; gpu = int(os.environ.get("SLURM_LOCALID", "0")) % xp.cuda.runtime.getDeviceCount()
        work(comm.rank, gpu, comm if comm.size > 1 else None, nq, done, task_list()); W.Barrier()
    except BaseException as e:
        print(f"@@FAILED@@ rank {comm.rank}: {e!r}", flush=True); import traceback; traceback.print_exc(); sys.stdout.flush(); W.Abort(1)   # a dead rank stops the others, not leaves them in a collective
    if comm.rank == 0: print("@@DONE@@", flush=True)
if __name__ == "__main__":
    nq = int(sys.argv[1])
    if os.environ.get("PT_COMM") == "mpi": mpi_main(nq); sys.exit(0)
    done = prepare(nq); tasks = task_list(); gpus = [int(x) for x in os.environ["GPUS"].split(",")]
    bar = Barrier(len(gpus)); tag = f"{os.getpid()}"
    ps = [Process(target=worker, args=(r, g, len(gpus), bar, nq, tag, done, tasks)) for r, g in enumerate(gpus)]
    for p in ps: p.start()
    shm = f"{os.environ.get('SPARSE_SHM', '/dev/shm')}/ptsp_{tag}"
    while any(p.is_alive() for p in ps) and not any(p.exitcode for p in ps): time.sleep(5)
    if any(p.exitcode for p in ps):
        for p in ps: p.terminate()
        shutil.rmtree(shm, ignore_errors=True); print("@@FAILED@@ exit codes", [p.exitcode for p in ps], flush=True); sys.exit(1)
    for p in ps: p.join()
    shutil.rmtree(shm, ignore_errors=True)
    print("@@DONE@@", flush=True)
