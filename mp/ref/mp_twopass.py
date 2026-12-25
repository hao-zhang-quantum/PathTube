"""Two-pass, observable-aware selection (the "family B" rule of the orbital engine, core/cpp/gpu/select_bfam.cuh) on configurations in
fixed node bases. Used by run_mp.py when SEL_W > 0; the CUDA plaquette engine is single-pass.
 pass 1   amplitude top-m; keep psi1_k after every step k = 1..N and the candidate keys of that step before its trim
 backward chi_N = src_N; chi_k = S_{k+1}^dag chi_{k+1} (exact adjoint of the untruncated step = step with -dt, amplitude top
          chim*m, no renormalization) + src_k  (a source at every step; src_every > 1 thins the sources)
 pass 2   from psi0 again; at step k keep the m largest s = |v|^2/sum|v|^2 + w |v||chi_k|/sum|v||chi_k|
Source (mode "engine", default): src_k = (f_M - V_k g_M) psi1_k evaluated on the step's pre-trim candidates, V_k = <f>/<g> of psi1_k (the
orbital engine uses the latest measured ratio, which moves slowly). f and g are diagonal in the dense bare sector basis; the product is
gathered back onto node-basis keys. Mode "plain" = f_M psi1_k on the kept keys, without the ratio term."""
import numpy as np
from mp_evolve import step, merge

def source(nb, bm, Fdiag, Gdiag, keys, amps, cand, mode="engine"):
    dense = bm.to_dense(nb, keys, amps)
    if mode == "plain": return keys, bm.gather_on_keys(nb, dense * Fdiag, keys)
    p = np.abs(dense) ** 2; pg = float(p @ Gdiag); V = float(p @ Fdiag) / pg if pg > 0 else 0.0
    return cand, bm.gather_on_keys(nb, dense * (Fdiag - V * Gdiag), cand)

def two_pass(nb, bm, Fdiag, Gdiag, k0, a0, dt, nsteps, m, order, midcap, w, chim=1.0, src_every=1, mode="engine", log=print):
    traj = []; k, a = k0, a0
    for s in range(1, nsteps + 1):
        k, a, _, cand = step(nb, k, a, dt, m, order, midcap, return_cand=True); traj.append((k, a, cand))
    log(f"two-pass: pass 1 done ({nsteps} steps)")
    chis = [None] * (nsteps + 1); ck, ca = source(nb, bm, Fdiag, Gdiag, *traj[-1], mode=mode); chis[nsteps] = (ck, ca)
    cm = None if m is None else max(m, int(round(chim * m)))      # chim >= 1; the backward midcap is not scaled by chim
    for s in range(nsteps - 1, 0, -1):
        ck, ca, _ = step(nb, ck, ca, -dt, cm, order, midcap, normalize=False)
        if s % src_every == 0:
            sk, sa = source(nb, bm, Fdiag, Gdiag, *traj[s - 1], mode=mode); ck, ca = merge(np.concatenate([ck, sk]), np.concatenate([ca, sa]))
        chis[s] = (ck, ca)
    log("two-pass: backward sweep done")
    return chis
