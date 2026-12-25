#!/usr/bin/env python3
"""GPU eigh gate of the sparse engine, on one card: rho_unit_sparse.eig_desc with dev = True against the host.
Test rdms are rank deficient (rho = A A^H / tr, A of d x d/8), the case where cusolver can return bad vectors:
the d/8 nonzero eigenvalues are distinct, the rest one degenerate zero block, so only the top d/8 columns are compared.
E1 d = 4096 against host LAPACK: eigenvalues, top-subspace overlap, and the device result twice digit by digit. E2 d = 16384 (a 14-qubit
unit) on the device only, host LAPACK takes ~20 min there: residual |rho W_k - W_k L_k| and orthonormality. E3 mutants: cusolver
returning a non-orthonormal or a non-finite W must be redone on the host (counted, and equal to the host result). Times are printed. env GPU."""
import os, time, numpy as np
from gu_common import check, amax, done
import cupy as xp; xp.cuda.Device(int(os.environ.get("GPU", "0"))).use()
import rho_unit_sparse as E
class Cnt: efb = 0
def test_rdm(d, seed):
    g = xp.random.default_rng(seed); k = d // 8; A = g.standard_normal((d, k)) + 1j * g.standard_normal((d, k)); rho = A @ A.conj().T; rho /= xp.trace(rho).real
    del A; r = rho.get(); del rho; xp.get_default_memory_pool().free_all_blocks(); return r, k
def timed(f):
    xp.cuda.Device().synchronize(); t = time.time(); r = f(); xp.cuda.Device().synchronize(); return r, time.time() - t
# E1
rho, k = test_rdm(4096, 1); S = Cnt()
Wd, td = timed(lambda: E.eig_desc(xp, rho, True, S)); Wd2 = E.eig_desc(xp, rho, True, S); Wh, th = timed(lambda: E.eig_desc(xp, rho, False, S))
print(f"  E1 d 4096: device {td:.2f} s, host {th:.2f} s", flush=True)
lam_h = np.linalg.eigvalsh(rho)[::-1][:k]; lam_d = (Wd[:, :k].conj() * (rho @ Wd[:, :k])).sum(0).real
check("E1 d 4096: top eigenvalues, device against host (relative to the largest)", amax(abs(lam_d - lam_h)) / lam_h[0], 1e-12)
check("E1 d 4096: top-subspace overlap, 1 - smallest singular value", 1 - float(np.linalg.svd(Wh[:, :k].conj().T @ Wd[:, :k], compute_uv=False).min()), 1e-10)
check("E1 d 4096: device result twice, digit by digit", amax(abs(Wd - Wd2)), 0.0); check("E1 host redos", S.efb, 0)
del rho, Wd, Wd2, Wh
# E2
rho, k = test_rdm(16384, 2); S = Cnt(); Wd, td = timed(lambda: E.eig_desc(xp, rho, True, S)); print(f"  E2 d 16384: device {td:.1f} s", flush=True)
R = xp.asarray(rho); Wk = xp.asarray(Wd[:, :k]); RW = R @ Wk; lam = (Wk.conj() * RW).sum(0).real
check("E2 d 16384: residual |rho W_k - W_k L_k| / |rho|", float(xp.linalg.norm(RW - Wk * lam) / xp.linalg.norm(R)), 1e-10)
del R, Wk, RW; W = xp.asarray(Wd); check("E2 d 16384: |W^H W - 1| (largest entry)", float(xp.abs(W.conj().T @ W - xp.eye(W.shape[0])).max()), 1e-10)
check("E2 host redos", S.efb, 0); del W, rho, Wd; xp.get_default_memory_pool().free_all_blocks()
# E3
rho, k = test_rdm(1024, 3); good = xp.linalg.eigh; Wh = E.eig_desc(xp, rho, False, Cnt())
for name, bad in (("a column scaled by 1 + 1e-6", lambda W: W * xp.r_[xp.ones(W.shape[1] - 1), 1 + 1e-6]), ("a NaN entry", lambda W: xp.where(xp.arange(W.size).reshape(W.shape) == 7, xp.nan, W))):
    S = Cnt(); xp.linalg.eigh = lambda a, _b=bad: (lambda w, W: (w, _b(W)))(*good(a))
    try: W = E.eig_desc(xp, rho, True, S)
    finally: xp.linalg.eigh = good
    check(f"E3 mutant ({name}): redone on the host (counted, missing)", abs(S.efb - 1), 0); check(f"E3 mutant ({name}): equal to the host result", amax(abs(W - Wh)), 0.0)
done()
