// Selection rule of the two-pass runs: keep the determinants that matter both for probability conservation (the identity, whose
// contribution is |psi_a|^2) and for the measured observable O (|psi_a chi_a|).
//   pass 1   amplitude selection; record each step's frame change (IPRec) and the sources O psi
//   backward chi = adjoint of O along the recorded steps (exact adjoint of each step, then amplitude truncation)
//   pass 2   replay the recorded frames; keep the M largest s_a = |v_a|^2/sum|v|^2 + w |v_a||chi_a|/sum|v||chi|
// (Passes are counted from 1 here and in the lattice output, from 0 in protocol_run.cuh.)
// Environment: SEL_W = w (> 0 turns it on; the recipes use 3, and 0 = a single amplitude pass for M_s), SEL_TARGET = final (O at the
// last step) | sum (O at every step: adjoint of the trajectory-summed observable), SEL_CHECK = print Re<chi_k|psi1_k> during the
// sweep (equals <O> at every k when nothing is truncated).
// SEL_ITER = number of selection passes (default 1): pass p >= 2 takes chi from the backward sweep of pass p-1's trajectory
// (forward-backward iteration; the frames stay those of pass 1). SEL_CHIM: chi keeps SEL_CHIM x M amplitudes (default 1).
// SEL_DIAG = k: every k steps print the selection diagnostics of trim_bfam_gpu.
// Several observables (e.g. WTARGET=3,4,5,6 for the Wilson lines): one adjoint chi_c per observable, each contribution channel
// normalized on its own, s_a = |v_a|^2/sum|v|^2 + (w/n_c) sum_c |v_a||chi_c,a|/sum|v||chi_c| (one observable = the rule above).
// Energy channel (SEL_WE = w_E > 0, experimental): + w_E |v_a||chi^H_a|/sum|v||chi^H| with chi^H = (H - E) v on the candidates.
// Conserved quantities need no backward sweep: the adjoint of the identity is psi (the first term), the adjoint of H is (H - E) psi(t)
// at every t. Every pass uses it (w = 0, w_E > 0 is a single-pass rule).
#pragma once
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
#include <thrust/sequence.h>
#include <thrust/gather.h>

// ---- score terms: v2 = |v_a|^2, vc = |v_a||chi_a| (chi has the same labels, because pass 2 replays the pass-1 frames) ------------
__global__ void k_bfam_terms(const Det *d, const cdev *a, long n, const Det *dc, const cdev *ac, long nc, double *v2, double *vc) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    Det key = d[i]; long j = dlower(dc, nc, key);
    double c = (j < nc && dc[j] == key) ? thrust::abs(ac[j]) : 0.0, v = thrust::abs(a[i]);
    v2[i] = v * v; vc[i] = v * c;
}
// diag (optional, out[7]): candidates n, chi hits (channel 0), kept weight W = sum_kept |v|^2/sum |v|^2 and contribution
// C = mean_c sum_kept |v||chi_c|/sum, each for this rule and for plain amplitude top-M, and the fraction of kept dets that amplitude
// top-M would also keep. Diagnostics use the M-th score / |v|^2 as thresholds (ties counted in).
static double masked_sum(const thrust::device_vector<double> &x, const thrust::device_vector<double> &key, double thr) {
    const double *px = thrust::raw_pointer_cast(x.data()), *pk = thrust::raw_pointer_cast(key.data());
    return thrust::transform_reduce(thrust::counting_iterator<long>(0), thrust::counting_iterator<long>((long)x.size()),
                                    [px, pk, thr] __device__ (long i) -> double { return pk[i] >= thr ? px[i] : 0.0; }, 0.0, thrust::plus<double>());
}
static double kth_largest(const thrust::device_vector<double> &x, size_t M) {
    thrust::device_vector<double> t = x; thrust::sort(t.begin(), t.end(), thrust::greater<double>()); return t[M - 1];
}
static void trim_bfam_gpu(DState &s, const std::vector<DState> &chis, const std::vector<double> &wch, size_t M, double *diag = nullptr) {
    // chis det-sorted; channel c enters with weight wch[c] on its own normalized contribution
    size_t n = s.size(); if (n <= M) return;
    const int nch = (int)chis.size(); int tpb = 128; long bl = ((long)n + tpb - 1) / tpb;
    thrust::device_vector<double> v2(n), score(n); std::vector<thrust::device_vector<double>> vc(nch, thrust::device_vector<double>(n));
    std::vector<double> S2(nch); double S1 = 0, f1 = 0;
    for (int c = 0; c < nch; ++c) {
        k_bfam_terms<<<bl, tpb>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), (long)n,
                                  thrust::raw_pointer_cast(chis[c].d.data()), thrust::raw_pointer_cast(chis[c].a.data()), (long)chis[c].size(),
                                  thrust::raw_pointer_cast(v2.data()), thrust::raw_pointer_cast(vc[c].data()));
        CUCHK(cudaGetLastError());
        if (c == 0) { S1 = thrust::reduce(v2.begin(), v2.end(), 0.0); f1 = S1 > 0 ? 1.0 / S1 : 0.0;
                      thrust::transform(v2.begin(), v2.end(), score.begin(), [f1] __device__ (double x) { return f1 * x; }); }
        S2[c] = thrust::reduce(vc[c].begin(), vc[c].end(), 0.0); double f2 = S2[c] > 0 ? wch[c] / S2[c] : 0.0;
        thrust::transform(score.begin(), score.end(), vc[c].begin(), score.begin(), [f2] __device__ (double x, double y) { return x + f2 * y; });
    }
    if (diag) {
        double thS = kth_largest(score, M), thA = kth_largest(v2, M), cB = 0, cA = 0;
        for (int c = 0; c < nch; ++c) if (S2[c] > 0) { cB += masked_sum(vc[c], score, thS) / S2[c]; cA += masked_sum(vc[c], v2, thA) / S2[c]; }
        const double *pv = thrust::raw_pointer_cast(v2.data()), *ps = thrust::raw_pointer_cast(score.data());
        long both = thrust::count_if(thrust::counting_iterator<long>(0), thrust::counting_iterator<long>((long)n),
                                     [pv, ps, thS, thA] __device__ (long i) -> bool { return ps[i] >= thS && pv[i] >= thA; });
        diag[0] = (double)n; diag[1] = (double)thrust::count_if(vc[0].begin(), vc[0].end(), [] __device__ (double x) { return x > 0; });
        diag[2] = masked_sum(v2, score, thS) * f1; diag[3] = cB / nch; diag[4] = masked_sum(v2, v2, thA) * f1; diag[5] = cA / nch;
        diag[6] = (double)both / M;
    }
    auto vals = thrust::make_zip_iterator(thrust::make_tuple(s.d.begin(), s.a.begin()));
    thrust::sort_by_key(score.begin(), score.end(), vals, thrust::greater<double>());
    s.d.resize(M); s.a.resize(M);
    thrust::sort_by_key(s.d.begin(), s.d.end(), s.a.begin());
}
__global__ void k_overlap(const Det *d, const cdev *a, long n, const Det *db, const cdev *ab, long nb, cdev *out) {   // <b|a> terms
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    Det key = d[i]; long j = dlower(db, nb, key);
    out[i] = (j < nb && db[j] == key) ? thrust::conj(ab[j]) * a[i] : cdev(0, 0);
}
static cdev overlap_gpu(const DState &b, const DState &a) {                     // <b|a>, both det-sorted
    long n = (long)a.size(); if (!n || !b.size()) return cdev(0, 0);
    thrust::device_vector<cdev> t(n); int tpb = 128; long bl = (n + tpb - 1) / tpb;
    k_overlap<<<bl, tpb>>>(thrust::raw_pointer_cast(a.d.data()), thrust::raw_pointer_cast(a.a.data()), n,
                           thrust::raw_pointer_cast(b.d.data()), thrust::raw_pointer_cast(b.a.data()), (long)b.size(),
                           thrust::raw_pointer_cast(t.data()));
    CUCHK(cudaGetLastError());
    return thrust::reduce(t.begin(), t.end(), cdev(0, 0));
}
__global__ void k_restrict(const Det *d, long n, const Det *dx, const cdev *ax, long nx, cdev *out) {   // x on the labels d
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    Det key = d[i]; long j = dlower(dx, nx, key);
    out[i] = (j < nx && dx[j] == key) ? ax[j] : cdev(0, 0);
}
static DState restrict_to(const DState &x, const DState &s) {   // P_s x, aligned with s (both det-sorted)
    DState out; out.d = s.d; out.a.resize(s.size()); long n = (long)s.size(); if (!n) return out;
    k_restrict<<<(n + 127) / 128, 128>>>(thrust::raw_pointer_cast(s.d.data()), n, thrust::raw_pointer_cast(x.d.data()),
                                         thrust::raw_pointer_cast(x.a.data()), (long)x.size(), thrust::raw_pointer_cast(out.a.data()));
    CUCHK(cudaGetLastError()); return out;
}

// Shared kept set for branches propagated in lockstep (protocol_run.cuh). On the union of the branch labels:
//   probability channel P_a = sum_b |A_b,a|^2, observable channel Q_a = sum_b |A_b,a| |chi_b,a|,  s_a = P_a/sum P + w Q_a/sum Q
// (the rule above with several kets). chi = null or empty entries: probability channel only; one branch with w = 0 keeps the
// M largest |A_a| (amplitude selection). Branches come back det-sorted on the kept labels (their own zeros removed).
static void trim_common_gpu(std::vector<DState> &br, const std::vector<DState> *chi, double w, size_t M) {
    DState un; for (auto &b : br) { DState t; t.d = b.d; t.a.assign(b.size(), cdev(1, 0)); dappend(un, t); }
    gpu_sort_reduce(un); const size_t n = un.size(); if (n <= M) return;
    const int nb = (int)br.size(); int tpb = 128; long bl = ((long)n + tpb - 1) / tpb;
    thrust::device_vector<double> P(n, 0.0), Q(n, 0.0), v2(n), vc(n); std::vector<DState> R(nb); DState none;
    for (int b = 0; b < nb; ++b) {
        R[b] = restrict_to(br[b], un); const DState &c = (chi && b < (int)chi->size()) ? (*chi)[b] : none;
        k_bfam_terms<<<bl, tpb>>>(thrust::raw_pointer_cast(R[b].d.data()), thrust::raw_pointer_cast(R[b].a.data()), (long)n,
                                  thrust::raw_pointer_cast(c.d.data()), thrust::raw_pointer_cast(c.a.data()), (long)c.size(),
                                  thrust::raw_pointer_cast(v2.data()), thrust::raw_pointer_cast(vc.data()));
        CUCHK(cudaGetLastError());
        thrust::transform(P.begin(), P.end(), v2.begin(), P.begin(), thrust::plus<double>());
        thrust::transform(Q.begin(), Q.end(), vc.begin(), Q.begin(), thrust::plus<double>());
    }
    double S1 = thrust::reduce(P.begin(), P.end(), 0.0), S2 = thrust::reduce(Q.begin(), Q.end(), 0.0);
    double f1 = S1 > 0 ? 1.0 / S1 : 0.0, f2 = S2 > 0 ? w / S2 : 0.0;
    thrust::device_vector<double> score(n);
    thrust::transform(P.begin(), P.end(), Q.begin(), score.begin(), [f1, f2] __device__ (double x, double y) -> double { return f1 * x + f2 * y; });
    thrust::device_vector<long> idx(n); thrust::sequence(idx.begin(), idx.end());
    thrust::sort_by_key(score.begin(), score.end(), idx.begin(), thrust::greater<double>());
    idx.resize(M); thrust::sort(idx.begin(), idx.end());
    for (int b = 0; b < nb; ++b) {
        DState k; k.d.resize(M); k.a.resize(M);
        thrust::gather(idx.begin(), idx.end(), R[b].d.begin(), k.d.begin()); thrust::gather(idx.begin(), idx.end(), R[b].a.begin(), k.a.begin());
        gpu_sort_reduce(k); br[b] = k;
    }
}
struct HState { thrust::host_vector<Det> d; thrust::host_vector<cdev> a; };   // host copy of a det list (pass-1 / backward storage)
static HState to_host(const DState &s) { HState h; h.d = s.d; h.a = s.a; return h; }
static DState to_dev(const HState &h) { DState s; s.d = h.d; s.a = h.a; return s; }


struct BFamSelect {
    double w = 0.0, wE = 0.0, chim = 1.0; bool sum = false, check = false; int nstep = 0, iter = 1, diag = 0, nch = 1;
    std::vector<IPRec> recs;                      // per step: frame change, recorded in pass 1, replayed and inverted later
    std::vector<std::vector<HState>> srcs, chis;  // [channel][step]: sources O_c psi (previous pass), adjoint chi_c (backward sweep)
    std::vector<HState> psi1;                     // previous-pass states (check only)
    std::vector<char> hassrc;
    int win_lo = 0, win_hi = 1 << 30;             // CKPT: sources are stored only for steps in [win_lo, win_hi)
    bool on() const { return w > 0; }
    static BFamSelect from_env(int nstep, int nch) {
        BFamSelect b; b.nstep = nstep; b.nch = std::max(1, nch);
        b.w = getenv("SEL_W") ? atof(getenv("SEL_W")) : 0.0;
        b.wE = getenv("SEL_WE") ? atof(getenv("SEL_WE")) : 0.0;
        b.sum = getenv("SEL_TARGET") && std::string(getenv("SEL_TARGET")) == "sum";
        b.check = getenv("SEL_CHECK") != nullptr;
        b.iter = getenv("SEL_ITER") ? std::max(1, atoi(getenv("SEL_ITER"))) : 1;
        b.chim = getenv("SEL_CHIM") ? std::max(1.0, atof(getenv("SEL_CHIM"))) : 1.0;
        b.diag = getenv("SEL_DIAG") ? atoi(getenv("SEL_DIAG")) : 0;
        if (b.on()) {
            b.recs.resize(nstep); b.srcs.assign(b.nch, std::vector<HState>(nstep)); b.chis.assign(b.nch, std::vector<HState>(nstep));
            b.hassrc.assign(nstep, 0);
            if (b.check) b.psi1.resize(nstep);
            fprintf(stderr, "[two-pass selection: family B, w=%g, target=%s, %d observable(s), passes 1+%d, chi cap %gM]\n",
                    b.w, b.sum ? "sum" : "final", b.nch, b.iter, b.chim);
        }
        if (b.wE > 0) fprintf(stderr, "[energy channel: w_E=%g, chi^H = (H - E) v, every pass]\n", b.wE);
        return b;
    }
    int npass() const { return on() ? 1 + iter : 1; }
    bool wants_source(int step) const { return sum || check || step == nstep - 1; }
    void record(int step, const DState &psi, std::vector<DState> src) {   // after trim + renormalization of step `step`; src[c] = O_c psi
        if (check) psi1[step] = to_host(psi);
        if ((sum || step == nstep - 1) && step >= win_lo && step < win_hi) {
            for (int c = 0; c < nch; ++c) { gpu_sort_reduce(src[c]); srcs[c][step] = to_host(src[c]); } hassrc[step] = 1; }
    }
    bool scored() const { return on() || wE > 0; }
    // useO: observable channels (passes after the first); chiE: energy adjoint on this step's candidates (null: no energy channel)
    void trim(DState &s, int step, size_t M, int pass, bool useO, const DState *chiE) const {
        std::vector<DState> c; std::vector<double> wc;
        if (useO) for (int q = 0; q < nch; ++q) { c.push_back(to_dev(chis[q][step])); wc.push_back(w / nch); }
        if (chiE) { c.push_back(*chiE); wc.push_back(wE); }
        if (c.empty()) { trim_amp_gpu(s, M); return; }
        double d[7] = {0, 0, 0, 0, 0, 0, 0}; bool dg = diag > 0 && (step % diag == 0 || step == nstep - 1) && s.size() > M;
        trim_bfam_gpu(s, c, wc, M, dg ? d : nullptr);
        if (dg) printf("  seldiag pass %d step %2d n=%.0f chihit=%.0f | W %.4f (amp %.4f) C %.4f (amp %.4f) | in amp top-M %.3f\n",
                       pass, step, d[0], d[1], d[2], d[4], d[3], d[5], d[6]);
    }
};

// backward sweep (each observable channel c): chi_{nstep-1} = O_c psi(T); chi_{k-1} = trunc( step_k^dagger chi_k ) (+ O_c psi(t_{k-1})
// for target sum). chi_k shares labels and frame with the state after step k, so the next pass can look it up directly.
static void bfam_backward(BFamSelect &sel, const std::vector<IPair> &ipairs, int L, double dt, size_t midcap, size_t M) {
  for (int c = 0; c < sel.nch; ++c) {
    DState chi = to_dev(sel.srcs[c][sel.nstep - 1]);
    for (int k = sel.nstep - 1; k >= 0; --k) {
        sel.chis[c][k] = to_host(chi);
        if (sel.check) { DState p1 = to_dev(sel.psi1[k]);
            printf("  selcheck obs %d step %2d Re<chi|psi1>=%.8f |chi|=%zu\n", c, k, overlap_gpu(chi, p1).real(), chi.size()); fflush(stdout); }
        if (k == 0) break;
        ip_step_adjoint(chi, sel.recs[k], ipairs, L, dt, midcap);
        double n2b = sel.diag ? gpu_norm2(chi) : 0; size_t nb = chi.size();
        trim_amp_gpu(chi, (size_t)(sel.chim * (double)M));
        if (sel.diag && (k % sel.diag == 0)) { printf("  chidiag obs %d step %2d n=%zu kept |chi|^2 fraction %.4f |chi|^2=%.4e\n",
                                                      c, k - 1, nb, n2b > 0 ? gpu_norm2(chi) / n2b : 0.0, gpu_norm2(chi)); fflush(stdout); }
        if (sel.sum && sel.hassrc[k - 1]) { DState sk = to_dev(sel.srcs[c][k - 1]); dappend(chi, sk); gpu_sort_reduce(chi); }
    }
  }
}

// ---- checkpointed two-pass (CKPT=K). The backward sweep of bfam_backward, run one segment [a, b) at a time:
// chi_b -> chi_{b-1} -> ... -> chi_a with the same operations as bfam_backward (adjoint step of recs[k], amplitude trim to
// chim M, + source of step k-1 in sum mode); chis[c][k] stored for k in [a, b). b == nstep starts from the last source.
// Needs recs[a+1 .. b-1] (always stored, L x L) and srcs[c][a .. b-1] (regenerated by replaying pass 1 from a checkpoint).
static DState bfam_backward_seg(BFamSelect &sel, int c, DState chi, int a, int b, const std::vector<IPair> &ipairs, int L, double dt,
                                size_t midcap, size_t M) {
    int k = b;
    if (b == sel.nstep) { chi = to_dev(sel.srcs[c][sel.nstep - 1]); k = sel.nstep - 1; sel.chis[c][k] = to_host(chi); }
    while (k > a) {
        ip_step_adjoint(chi, sel.recs[k], ipairs, L, dt, midcap);
        trim_amp_gpu(chi, (size_t)(sel.chim * (double)M));
        if (sel.sum && sel.hassrc[k - 1]) { DState sk = to_dev(sel.srcs[c][k - 1]); dappend(chi, sk); gpu_sort_reduce(chi); }
        --k; sel.chis[c][k] = to_host(chi);
    }
    return chi;
}
static void bfam_free(BFamSelect &sel, int a, int b, bool srcs, bool chis) {   // release host storage of steps [a, b)
    for (int c = 0; c < sel.nch; ++c) for (int k = a; k < b && k < sel.nstep; ++k) {
        if (srcs) { sel.srcs[c][k] = HState(); }
        if (chis) { sel.chis[c][k] = HState(); } }
    if (srcs) for (int k = a; k < b && k < sel.nstep; ++k) sel.hassrc[k] = 0;
}
