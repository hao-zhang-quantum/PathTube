// Energy restoration after truncation (ECONS=1, experimental, off by default) and the energy adjoint of the selection rule (SEL_WE).
// Truncation heats: with amplitude truncation at 4x4, U=8, m=8192 the energy per site drifts from 0 to +0.12 by t=0.74 (exact:
// conserved), and the doublon excess that follows biases every doublon-conditioned observable (Wilson lines). Renormalization restores
// <1> by the smallest change of the kept state (a rescaling along psi); this restores <H> = E0 by the smallest-norm change inside the
// kept support K: psi' = psi - lam r, r = P_K (H - E) psi (the energy gradient on K), lam from E(psi') = E0 (quadratic in lam):
//   with a = <r|r>, b = <r|H|r>:  N(lam) = 1 + lam^2 a,  <H>(lam) N(lam) = E - 2 lam a + lam^2 b   (psi normalized, <psi|r> = 0)
//   => lam^2 (b - E0 a) - 2 a lam + (E - E0) = 0, smallest |lam| root. Applies to any observable; costs two H applications per step.
#pragma once

// s: normalized, det-sorted. applyH: H on a det list (any support, det-sorted output). Returns lam; E_before = <H> before the fix.
static double energy_restore(DState &s, const std::function<DState(const DState &)> &applyH, double E0, double &E_before) {
    // H acts with the forward step's generation filter (g_droptol, set for unit-norm states); r is applied at unit norm so the
    // filter means the same thing (an unfiltered H runs out of GPU memory already at m = 131k).
    DState Hs = applyH(s); double E = overlap_gpu(s, Hs).real(); E_before = E;
    DState r = restrict_to(Hs, s);
    thrust::transform(r.a.begin(), r.a.end(), s.a.begin(), r.a.begin(), [E] __device__ (cdev x, cdev p) -> cdev { return x - (areal)E * p; });
    double a = gpu_norm2(r); double lam = 0;
    if (a > 0) {
        DState rn = r; gpu_scale(rn, 1.0 / std::sqrt(a)); DState Hr = applyH(rn); double b = a * overlap_gpu(rn, Hr).real();
        double A = b - E0 * a, B = -2 * a, Cc = E - E0, disc = B * B - 4 * A * Cc;
        if (std::abs(A) < 1e-300) lam = -Cc / B;
        else if (disc >= 0) { double q = -0.5 * (B + (B > 0 ? 1 : -1) * std::sqrt(disc)); double l1 = q / A, l2 = Cc / q;
                              lam = std::abs(l1) < std::abs(l2) ? l1 : l2; }
        else lam = -B / (2 * A);                                       // E0 out of reach along r: go to the closest point
        const double l = lam;
        thrust::transform(s.a.begin(), s.a.end(), r.a.begin(), s.a.begin(), [l] __device__ (cdev p, cdev x) -> cdev { return p - (areal)l * x; });
        double n2 = gpu_norm2(s); if (n2 > 0) gpu_scale(s, 1.0 / std::sqrt(n2));
    }
    return lam;
}

// adjoint of the energy on a candidate list v (any norm): chi^H = (H - E) v, E = <v|H|v>/<v|v> (energy channel of select_bfam.cuh)
static DState energy_adjoint(const DState &v, const std::function<DState(const DState &)> &applyH) {
    DState Hv = applyH(v); double n2 = gpu_norm2(v); double E = n2 > 0 ? overlap_gpu(v, Hv).real() / n2 : 0.0;
    DState t = v; gpu_scale(t, -E); dappend(Hv, t); gpu_sort_reduce(Hv); return Hv;
}
