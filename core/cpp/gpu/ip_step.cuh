// Interaction-picture step (IPSTEP=1), the production time step of the orbital engine; included by pathtube_gpu.cu after the list
// primitives. The host part (frame algebra) is in frame_host.cpp.
//  - kinetic part moves the frame only:  exp(-i H_hop tau)|D[C]> = |D[exp(-i h tau) C]>   (host, exact)
//  - U part acts on determinants as an exact product of commuting projectors:
//        exp(-i tau sum g n_a n_b) = prod_pairs [1 + (e^{-i g tau} - 1) n_a n_b],  n_x = b+_x b_x,  b_x = sum_q C(x,q) a_q
//  - Strang S2(tau) = free(tau/2) U(tau) free(tau/2); Yoshida 4th order = S2(w1) S2(w0) S2(w1)
//  - frame realignment: NO + Procrustes continuity + localization (host), state update exp(sum G a+a) by Taylor.
#pragma once
#include <complex>

void fh_free_frame(int L, const std::complex<double> *tsite, double tau, std::complex<double> *C);
void fh_frame_update(int L, int Ls, const std::complex<double> *C, const std::complex<double> *g, double n2,
                     const int *occtype, int loc_iters, std::complex<double> *Cn_out, std::complex<double> *G_out);
void fh_partial_frame(int L, const std::complex<double> *C, std::complex<double> *G, double f, std::complex<double> *Cn_out);

// IP profile accumulators (ms): free frame, U product, trims, rdm1, host frame algebra, exp(G); + sizes
static double g_ip_free=0, g_ip_U=0, g_ip_trim=0, g_ip_rdm=0, g_ip_host=0, g_ip_expG=0; static size_t g_ip_nU=0, g_ip_nG=0;
static long g_ip_rejected = 0;   // realignments rejected by the norm guard (ip_step)
static long g_ip_gcapped = 0;    // realignments rate-limited by GCAP (ip_step)
static double g_gcap = -1;       // GCAP: largest |G_pq| applied per step (0 = off)
static double g_rtol = -1;       // RALIGN_TOL: realign only when max|G| reaches it (0 = every step)
static long g_ip_skipped = 0;    // realignments skipped by RALIGN_TOL

static void gpu_scale_c(DState &s, cdev f) {
    thrust::transform(s.a.begin(), s.a.end(), s.a.begin(), [f] __device__ (const cdev &v) { return f * v; });
}

// profile of exp_U_gpu (PROFILE): rank-1 generation, merge sort, cap trim; largest y = n_a n_b x; mean nonzeros per C row used.
static double g_u_rk=0, g_u_merge=0, g_u_trim=0; static size_t g_u_maxy=0; static double g_u_rowfill=0; static long g_u_rows=0;
static double g_urowtol = -1;   // UROWTOL: skip |C(x,q)| <= tol in the rank-1 row (default 1e-14)
static DState exp_U_gpu(const HMat &C, const std::vector<IPair> &ipairs, int L, double tau, const DState &s0, size_t cap) {
    if (g_urowtol < 0) g_urowtol = getenv("UROWTOL") ? atof(getenv("UROWTOL")) : 1e-14;
    std::vector<thrust::device_vector<cdev>> crow(L);
    for (int i = 0; i < L; ++i) { thrust::host_vector<cdev> r(L); int nz = 0;
        for (int j = 0; j < L; ++j) { chost c = AT(C, L, i, j); r[j] = cdev(c.real(), c.imag()); nz += std::abs(c) > g_urowtol; }
        crow[i] = r; g_u_rowfill += nz; ++g_u_rows; }
    DState x; dappend(x, s0);
    for (const auto &pr : ipairs) {
        double t0 = g_profile ? prof_ms() : 0;
        DState y = apply_rank1_gpu(false, crow[pr.b], L, x, g_urowtol);
        y = apply_rank1_gpu(true, crow[pr.b], L, y, g_urowtol);
        y = apply_rank1_gpu(false, crow[pr.a], L, y, g_urowtol);
        y = apply_rank1_gpu(true, crow[pr.a], L, y, g_urowtol);
        g_u_maxy = std::max(g_u_maxy, y.size());
        chost f = std::exp(chost(0, -pr.g * tau)) - 1.0;
        gpu_scale_c(y, cdev(f.real(), f.imag()));
        double t1 = g_profile ? prof_ms() : 0;
        dappend(x, y); gpu_sort_reduce(x);
        double t2 = g_profile ? prof_ms() : 0;
        if (cap && x.size() > cap) trim_amp_gpu(x, cap);
        if (g_profile) { g_u_rk += t1 - t0; g_u_merge += t2 - t1; g_u_trim += prof_ms() - t2; }
    }
    return x;
}

// s -> exp(sum G a+a) s by its Taylor series. Without bounds the intermediate list grows far beyond the state (4x4, m = 512k:
// 1.27e8 determinants, 240 times the state). EXPGTOL = absolute drop on each Taylor term (the state has unit norm at every step);
// EXPGCAP = cap on each term and on the running sum, as a multiple of midcap. Both 0 = off (default); the recipes use EXPGCAP=1.
static double g_expg_tol = -1, g_expg_capf = -1;
static DState exp_onebody_gpu(const HMat &G, int L, const DState &s, double tol, size_t cap = 0) {
    std::vector<NZ> nz;
    for (int p = 0; p < L; ++p) for (int q = 0; q < L; ++q) { chost v = AT(G, L, p, q);
        if (std::abs(v) > 1e-14) nz.push_back({p, q, cdev(v.real(), v.imag())}); }
    if (nz.empty()) { DState c; dappend(c, s); return c; }
    thrust::device_vector<NZ> dnz(nz.begin(), nz.end());
    DState acc; dappend(acc, s); DState term; dappend(term, s); double ref = std::sqrt(gpu_norm2(s));
    for (int k = 1; k <= 40; ++k) {
        term = apply_onebody_gpu(dnz, term); gpu_scale(term, 1.0 / k);
        if (g_expg_tol > 0) gpu_sort_reduce(term, g_expg_tol);
        if (cap && term.size() > cap) trim_amp_gpu(term, cap);
        dappend(acc, term); gpu_sort_reduce(acc);
        if (cap && acc.size() > cap) trim_amp_gpu(acc, cap);
        if (std::sqrt(gpu_norm2(term)) < tol * ref) break;
    }
    return acc;
}

// What one step did to the frame, so that it can be replayed (second pass) and inverted (backward sweep).
// G = generator of the realignment s -> exp(sum G a+a) s, Cn = frame after the step. Cbs, taus: for every Strang substep (one for
// Strang, three for Yoshida) the frame in which its U product acted and its signed duration, so that ip_step_adjoint can undo the
// step substep by substep. Cb = the last entry of Cbs (the only one for Strang).
struct IPRec { HMat Cb, G, Cn; std::vector<HMat> Cbs; std::vector<double> taus; };

// One interaction-picture step = three pieces, so that several branches can share one frame (protocol_run.cuh):
//   ip_propagate  free(dt/2) U(dt) free(dt/2) on the determinants (Strang; Yoshida = three of them), midcap trims; advances C
//   ip_frame      natural-orbital frame of a one-body density (Procrustes continuity + localization): generator G, new frame Cn
//   ip_realign    s -> exp(sum G a+a) s, the state expressed in the new frame
// ip_step = propagate, frame from this state's own density (or a recorded one), realign. A step with dt < 0 runs backward.
static void ip_propagate(DState &s, HMat &C, const HMat &tsite, const std::vector<IPair> &ipairs, int L, double dt, bool yoshida,
                         size_t midcap, IPRec *rec = nullptr) {
    auto tic = [] { return prof_ms(); };
    if (rec) { rec->Cbs.clear(); rec->taus.clear(); }
    auto S2 = [&](double tau) {
        double a = tic(); fh_free_frame(L, tsite.data(), tau / 2, C.data()); double b = tic(); g_ip_free += b - a;
        if (rec) { rec->Cb = C; rec->Cbs.push_back(C); rec->taus.push_back(tau); }
        s = exp_U_gpu(C, ipairs, L, tau, s, midcap); double c = tic(); g_ip_U += c - b; g_ip_nU = std::max(g_ip_nU, s.size());
        fh_free_frame(L, tsite.data(), tau / 2, C.data()); g_ip_free += tic() - c;
    };
    auto trim = [&](size_t cap) { double a = tic(); if (cap) trim_amp_gpu(s, cap); g_ip_trim += tic() - a; };
    if (yoshida) { double w1 = 1.0 / (2.0 - std::cbrt(2.0)), w0 = 1.0 - 2.0 * w1;
        S2(w1 * dt); trim(midcap); S2(w0 * dt); trim(midcap); S2(w1 * dt); }
    else S2(dt);
    trim(midcap);
}
static void ip_frame(const std::vector<chost> &g, double n2, const HMat &C, int L, int Ls, const std::vector<int> &occtype,
                     int loc_iters, HMat &G, HMat &Cn) {
    double b = prof_ms(); G.assign((size_t)L * L, chost(0, 0)); Cn.assign((size_t)L * L, chost(0, 0));
    fh_frame_update(L, Ls, C.data(), g.data(), n2, occtype.data(), loc_iters, Cn.data(), G.data()); g_ip_host += prof_ms() - b;
}
static void ip_realign(DState &s, const HMat &G, int L, size_t midcap) {
    double c = prof_ms();
    if (g_expg_tol < 0) { g_expg_tol = getenv("EXPGTOL") ? atof(getenv("EXPGTOL")) : 0.0;
                          g_expg_capf = getenv("EXPGCAP") ? atof(getenv("EXPGCAP")) : 0.0; }
    s = exp_onebody_gpu(G, L, s, 1e-12, (size_t)(g_expg_capf * (double)midcap)); g_ip_expG += prof_ms() - c; g_ip_nG = std::max(g_ip_nG, s.size());
}

// One interaction-picture step of length dt; the frame is updated at every call. midcap bounds intermediate sizes.
// rec != null: record the frame change. replay != null: reuse the recorded realignment instead of recomputing natural orbitals.
static void ip_step(DState &s, HMat &C, const HMat &tsite, const std::vector<IPair> &ipairs, int L, int Ls,
                    const std::vector<int> &occtype, double dt, bool yoshida, size_t midcap, int loc_iters,
                    IPRec *rec = nullptr, const IPRec *replay = nullptr) {
    ip_propagate(s, C, tsite, ipairs, L, dt, yoshida, midcap, rec);
    HMat Cn, G;
    if (replay) { Cn = replay->Cn; G = replay->G; }
    else { double a = prof_ms(); std::vector<chost> g = rdm1_gpu(s, L); double n2 = gpu_norm2(s); g_ip_rdm += prof_ms() - a;
           ip_frame(g, n2, C, L, Ls, occtype, loc_iters, G, Cn);
           // Rate limit (GCAP): when the occupation order at the occupied/virtual boundary crosses, the occupied natural-orbital
           // subspace swaps an orbital and the frame jumps (4x4 U=8, t~0.69: max|G| 0.55 against ~0.01 in other steps); the
           // realignment itself is exact, but the state spreads in the new frame and the next truncation loses 2-5% of the norm in
           // one step. With GCAP > 0 a step rotates at most max|G| = GCAP (G scaled by GCAP/max|G|); the rest follows in later
           // steps, so truncation can follow the frame. Still an exact change of representation.
           if (g_gcap < 0) g_gcap = getenv("GCAP") ? atof(getenv("GCAP")) : 0.0;
           if (g_gcap > 0) { double gm = 0; for (auto &x : G) gm = std::max(gm, std::abs(x));
               if (gm > g_gcap) { fh_partial_frame(L, C.data(), G.data(), g_gcap / gm, Cn.data()); ++g_ip_gcapped; } }
           // Lazy realignment (RALIGN_TOL): exp(G) on the list is 68-80% of the step time at m = 2e6-8e6. If the rotation to the
           // new natural orbitals is small, keep the current frame (exact: only the representation is not updated); the rotation
           // accumulates and is applied once max|G| reaches the tolerance.
           if (g_rtol < 0) g_rtol = getenv("RALIGN_TOL") ? atof(getenv("RALIGN_TOL")) : 0.0;
           if (g_rtol > 0) { double gm = 0; for (auto &x : G) gm = std::max(gm, std::abs(x));
               if (gm < g_rtol) { Cn = C; std::fill(G.begin(), G.end(), chost(0, 0)); ++g_ip_skipped; } } }
    // Realignment guard: exp(G) on a capped list is not exactly unitary; in normal runs a step changes the norm by at most
    // ~2.5e-3 (4x4, U = 4, 8, m up to 2.1e6), and that change is part of the truncation error. A realignment that changes the
    // squared norm by more than 5% (fixed) is a jump of the frame (singlet initial state at U = 0: degenerate occupations let the
    // localization rotate by ~1.4 rad per step, and the norm grew by 1e2 per step): it is rejected, i.e. the step keeps its frame,
    // which is exact (the realignment is only a change of representation). Counted in g_ip_rejected.
    if (rec) { rec->G = G; rec->Cn = Cn; }                     // recorded for replay and the backward sweep (overwritten if rejected)
    {   double nb = gpu_norm2(s); DState keep; if (!replay) { keep.d = s.d; keep.a = s.a; }
        bool gz = g_rtol > 0; if (gz) for (auto &x : G) if (x != chost(0, 0)) { gz = false; break; }
        if (!gz) ip_realign(s, G, L, midcap);
        double na = gpu_norm2(s);
        if (getenv("FRAMEDBG")) { double gmax = 0; for (auto &x : G) gmax = std::max(gmax, std::abs(x));
            fprintf(stderr, "  framedbg max|G|=%.3e norm2 %.6f -> %.6f size %zu\n", gmax, nb, na, s.size()); }
        if (!replay && std::abs(na - nb) > 0.05 * nb) {
            s = keep; Cn = C; std::fill(G.begin(), G.end(), chost(0, 0)); ++g_ip_rejected;
            if (rec) { rec->G = G; rec->Cn = Cn; }
        }
    }
    C = Cn;
    if (g_profile) fprintf(stderr, "  prof cum(ms): free %.0f U %.0f trim %.0f rdm1 %.0f host %.0f expG %.0f | nU %zu nG %zu\n",
                           g_ip_free, g_ip_U, g_ip_trim, g_ip_rdm, g_ip_host, g_ip_expG, g_ip_nU, g_ip_nG);
}

// Adjoint of one recorded step: chi (frame Cn) -> exp(-G) chi -> U product with -dt in frame Cb (= frame before the step; the free
// half steps only relabel orbitals); a Yoshida step undoes its three substeps in reverse. midcap bounds intermediates, as forward.
static void ip_step_adjoint(DState &chi, const IPRec &rec, const std::vector<IPair> &ipairs, int L, double dt, size_t midcap) {
    HMat Gm(rec.G.size()); for (size_t i = 0; i < Gm.size(); ++i) Gm[i] = -rec.G[i];
    if (g_expg_tol < 0) { g_expg_tol = getenv("EXPGTOL") ? atof(getenv("EXPGTOL")) : 0.0;
                          g_expg_capf = getenv("EXPGCAP") ? atof(getenv("EXPGCAP")) : 0.0; }
    chi = exp_onebody_gpu(Gm, L, chi, 1e-12, (size_t)(g_expg_capf * (double)midcap));
    if (rec.Cbs.size() > 1) {                                       // Yoshida: undo the substeps in reverse, each with its own frame,
        for (int i = (int)rec.Cbs.size() - 1; i >= 0; --i) {       // with the forward's midcap trim after each (as ip_propagate)
            chi = exp_U_gpu(rec.Cbs[i], ipairs, L, -rec.taus[i], chi, midcap); if (midcap) trim_amp_gpu(chi, midcap); }
        return; }
    chi = exp_U_gpu(rec.Cb, ipairs, L, -dt, chi, midcap);
    if (midcap) trim_amp_gpu(chi, midcap);
}

static void ip_profile_report(int nstep) {
    double tot = g_ip_free + g_ip_U + g_ip_trim + g_ip_rdm + g_ip_host + g_ip_expG;
    fprintf(stderr, "PROFILE IPSTEP over %d steps (ms): free %.0f | U %.0f (max n %zu) | trim %.0f | rdm1 %.0f | host frame %.0f | expG %.0f (max n %zu) | total %.0f\n",
            nstep, g_ip_free, g_ip_U, g_ip_nU, g_ip_trim, g_ip_rdm, g_ip_host, g_ip_expG, g_ip_nG, tot);
    fprintf(stderr, "PROFILE exp_U inside (ms): rank1 %.0f | merge-sort %.0f | cap-trim %.0f | max|y| %zu | mean row nonzeros %.2f (UROWTOL %.1e)\n",
            g_u_rk, g_u_merge, g_u_trim, g_u_maxy, g_u_rows ? g_u_rowfill / g_u_rows : 0.0, g_urowtol);
}
