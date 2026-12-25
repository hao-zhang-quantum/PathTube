// Wilson line between holes and doublons (arXiv 2510.26845 v3, Eq. B20) by dense projection of the moving-frame determinant list
// onto the site basis. Included by pathtube_gpu.cu after the list primitives.
//
// The frame is spin-block diagonal, so a frame det D = (alpha, beta) has site amplitudes that factorize:
//     <x_a, x_b | D> = det C_up[x_a, alpha] * det C_dn[x_b, beta],    C(x, q): frame orbital q in site orbital x
// hence psi_site = A S B^T  with  A[x_a, a] = det C_up[x_a, U_a[a]],  B[x_b, b] = det C_dn[x_b, U_b[b]],
// S[a, b] = c_d at the det's (alpha, beta) indices (U_a, U_b = unique alpha/beta strings of the det list).
// Wilson line per site configuration: pairs (i hole, j doublon) at Manhattan distance M, each with the path-averaged sum of
// nearest-neighbour Sz Sz along shortest i->j paths; F_lin = sum over pairs, G_lin = number of pairs, f = F_lin/G_lin = mean over
// pairs (0 if none), g = 1[any pair]. Reported: V = <f>/<g> (mean over configurations with a pair), Ppair = <g>, Vf = <f> = V Ppair
// (V_hd(M) of the paper), Vlin = <F_lin>/<G_lin>.
// Operator that drives the selection: O = f - V g (diagonal in the site basis),
// (O psi_core)_d = <D_d| O psi_core> = (A^H Phi conj(B))[a_d, b_d],  Phi = O o (A S_core B^T).
// Scope: lattices whose per-spin string count is small enough for dense matrix products (4x4: C(16,7) = 11440); init() stops with
// exit 2 above 24 sites or 12 electrons per spin. For 5x5 and larger dump the state (statedump.cuh) and sample it with wsample.cu.
#pragma once
#include <cublas_v2.h>
#include <cuComplex.h>
#include <unordered_map>
#include <algorithm>
#include "wilson_tables.h"

#define CBCHK(x) do { cublasStatus_t s_=(x); if(s_!=CUBLAS_STATUS_SUCCESS){ fprintf(stderr,"cuBLAS %s:%d status %d\n",__FILE__,__LINE__,(int)s_); exit(1);} } while(0)
using zc = cuDoubleComplex;

// det of the N x N matrix C[rows of xm, cols of um] (C row-major Ls x Ls), complex Gaussian elimination with partial pivoting
__global__ void k_detblock(const zc *Cb, int Ls, int N, const unsigned *xs, long nx, const unsigned *us, long nu, zc *out) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t >= nx * nu) return;
    long ix = t % nx, iu = t / nx; unsigned xm = xs[ix], um = us[iu];
    int r[16], c[16], nr = 0, nc = 0;
    for (int q = 0; q < Ls; ++q) { if ((xm >> q) & 1) r[nr++] = q; if ((um >> q) & 1) c[nc++] = q; }
    double re[12 * 12], im[12 * 12];
    for (int a = 0; a < N; ++a) for (int b = 0; b < N; ++b) { zc v = Cb[r[a] * Ls + c[b]]; re[a * N + b] = v.x; im[a * N + b] = v.y; }
    double dr = 1, di = 0;
    for (int k = 0; k < N; ++k) {
        int p = k; double best = re[k * N + k] * re[k * N + k] + im[k * N + k] * im[k * N + k];
        for (int a = k + 1; a < N; ++a) { double m = re[a * N + k] * re[a * N + k] + im[a * N + k] * im[a * N + k]; if (m > best) { best = m; p = a; } }
        if (best == 0) { dr = 0; di = 0; break; }
        if (p != k) { for (int b = 0; b < N; ++b) { double tr = re[k * N + b], ti = im[k * N + b]; re[k * N + b] = re[p * N + b]; im[k * N + b] = im[p * N + b]; re[p * N + b] = tr; im[p * N + b] = ti; } dr = -dr; di = -di; }
        double pr = re[k * N + k], pi = im[k * N + k];
        double nr2 = dr * pr - di * pi, ni2 = dr * pi + di * pr; dr = nr2; di = ni2;
        double den = pr * pr + pi * pi, ir = pr / den, ii = -pi / den;            // 1/pivot
        for (int a = k + 1; a < N; ++a) {
            double fr = re[a * N + k] * ir - im[a * N + k] * ii, fi = re[a * N + k] * ii + im[a * N + k] * ir;
            for (int b = k; b < N; ++b) { re[a * N + b] -= fr * re[k * N + b] - fi * im[k * N + b]; im[a * N + b] -= fr * im[k * N + b] + fi * re[k * N + b]; }
        }
    }
    out[ix + nx * iu] = make_cuDoubleComplex(dr, di);
}
__global__ void k_scatter_S(const long *pos, const zc *val, long n, zc *S) { long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t < n) S[pos[t]] = val[t]; }
__global__ void k_gather_R(const long *pos, const zc *R, long n, cdev *out) { long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t < n) { zc v = R[pos[t]]; out[t] = cdev((areal)v.x, (areal)v.y); } }
__global__ void k_conj(const zc *in, zc *out, long n) { long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t < n) out[t] = cuConj(in[t]); }

// per-site-configuration Wilson quantities on a col-major (nxa x nxb) site wavefunction
__device__ __forceinline__ void wilson_cfg(unsigned a, unsigned b, unsigned full, int np, const int *pi, const int *pj, const int *po,
                                           const int *pc, const int *ea, const int *eb, const double *ew, double &num, double &cnt) {
    unsigned hol = (~(a | b)) & full, dou = a & b; num = 0; cnt = 0;
    for (int k = 0; k < np; ++k) { if (!((hol >> pi[k]) & 1) || !((dou >> pj[k]) & 1)) continue;
        cnt += 1; double s = 0;
        for (int e = po[k]; e < po[k] + pc[k]; ++e) { int m = ea[e], n = eb[e];
            double zm = 0.5 * ((double)((a >> m) & 1) - (double)((b >> m) & 1)), zn = 0.5 * ((double)((a >> n) & 1) - (double)((b >> n) & 1));
            s += ew[e] * zm * zn; }
        num += s; }
}
__global__ void k_wilson_meas(const zc *psi, const unsigned *xa, const unsigned *xb, long nxa, long nxb, unsigned full, int np,
                              const int *pi, const int *pj, const int *po, const int *pc, const int *ea, const int *eb, const double *ew, double *out) {
    __shared__ double s0[256], s1[256], s2[256], s3[256], s4[256];
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x; int tid = threadIdx.x; double f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0;
    if (t < nxa * nxb) { zc v = psi[t]; double p = v.x * v.x + v.y * v.y; double num, cnt;
        wilson_cfg(xa[t % nxa], xb[t / nxa], full, np, pi, pj, po, pc, ea, eb, ew, num, cnt);
        if (cnt > 0) { f0 = p * num / cnt; f1 = p; } f2 = p * num; f3 = p * cnt; f4 = p; }
    s0[tid] = f0; s1[tid] = f1; s2[tid] = f2; s3[tid] = f3; s4[tid] = f4; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) { s0[tid] += s0[tid + s]; s1[tid] += s1[tid + s]; s2[tid] += s2[tid + s]; s3[tid] += s3[tid + s]; s4[tid] += s4[tid + s]; } __syncthreads(); }
    // per-block partials, summed on the host in block order: deterministic
    if (tid == 0) { double *o = out + 5 * (long)blockIdx.x; o[0] = s0[0]; o[1] = s1[0]; o[2] = s2[0]; o[3] = s3[0]; o[4] = s4[0]; }
}
__global__ void k_wilson_apply(zc *psi, const unsigned *xa, const unsigned *xb, long nxa, long nxb, unsigned full, int np, const int *pi,
                               const int *pj, const int *po, const int *pc, const int *ea, const int *eb, const double *ew, double V) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t >= nxa * nxb) return; double num, cnt;
    wilson_cfg(xa[t % nxa], xb[t / nxa], full, np, pi, pj, po, pc, ea, eb, ew, num, cnt);
    double o = cnt > 0 ? num / cnt - V : 0.0; psi[t].x *= o; psi[t].y *= o;              // (f - V g) psi
}

struct WTab { int M = 0, np = 0; thrust::device_vector<int> pi, pj, po, pc, ea, eb; thrust::device_vector<double> ew; };

struct SiteProj {
    int Lx = 0, Ly = 0, Ls = 0, Nup = 0, Ndn = 0; unsigned full = 0; long nxa = 0, nxb = 0, na = 0, nb = 0;
    thrust::device_vector<unsigned> xa, xb, ua, ub;
    std::vector<WTab> W; cublasHandle_t h{};
    zc *A = nullptr, *B = nullptr, *Bc = nullptr, *S = nullptr, *T = nullptr, *Psi = nullptr, *X = nullptr, *R = nullptr; size_t cap = 0;
    std::unordered_map<unsigned, int> mapA, mapB;       // alpha / beta string -> column index (current det list)
    thrust::device_vector<long> pos_s;                  // per det of the reference list s: a + na*b
    thrust::device_vector<double> dout;
    static long nblk(long n) { return (n + 255) / 256; }

    void init(int Lx_, int Ly_, int Nup_, int Ndn_, const std::vector<int> &Ms) {
        Lx = Lx_; Ly = Ly_; Ls = Lx * Ly; Nup = Nup_; Ndn = Ndn_; full = (Ls >= 32) ? 0xffffffffu : ((1u << Ls) - 1);
        if (Ls > 24 || Nup > 12 || Ndn > 12) { fprintf(stderr, "SiteProj: lattice too large for dense projection (Ls=%d)\n", Ls); exit(2); }
        std::vector<unsigned> A_, B_;
        for (unsigned m = 0; m < (1u << Ls); ++m) { int pc = __builtin_popcount(m); if (pc == Nup) A_.push_back(m); if (pc == Ndn) B_.push_back(m); }
        xa = A_; xb = B_; nxa = (long)A_.size(); nxb = (long)B_.size();
        CBCHK(cublasCreate(&h)); dout.resize(5);
        for (int M : Ms) {                                   // tables shared with wsample.cu (wilson_tables.h)
            WilsonTableHost h = build_wilson_table(Lx, Ly, M);
            WTab t; t.M = M; t.np = h.np; t.pi = h.pi; t.pj = h.pj; t.po = h.po; t.pc = h.pc; t.ea = h.ea; t.eb = h.eb; t.ew = h.ew; W.push_back(t);
            const std::vector<int> &EA = h.ea;
            fprintf(stderr, "[wilson] M=%d: %d ordered pairs, %zu path edges\n", M, t.np, EA.size());
        }
    }
    void ensure() {                                          // per-shape sizes: A up to nxa*nxa, B/Bc up to nxb*nxb (na<=nxa, nb<=nxb),
        if (cap) return;                                     // S, T, Psi, X, R up to nxa*nxb. (One common size would overflow
        size_t sa = (size_t)nxa * nxa, sb = (size_t)nxb * nxb, sx = (size_t)nxa * nxb;   //  B when Nup != Ndn.)
        CUCHK(cudaMalloc(&A, sa * sizeof(zc))); CUCHK(cudaMalloc(&B, sb * sizeof(zc))); CUCHK(cudaMalloc(&Bc, sb * sizeof(zc)));
        for (zc **p : {&S, &T, &Psi, &X, &R}) CUCHK(cudaMalloc(p, sx * sizeof(zc)));
        cap = 1;
    }
    // frame tables for the det list s (and the frame C): unique strings, A, B, conj(B), positions of s in S
    void build(const DState &s, const HMat &C, int L) {
        size_t n = s.size(); thrust::host_vector<Det> hd = s.d; mapA.clear(); mapB.clear();
        std::vector<unsigned> UA, UB; std::vector<long> pos(n); unsigned lo = full;
        for (size_t i = 0; i < n; ++i) { unsigned a = (unsigned)(uint64_t)(hd[i] & (Det)lo), b = (unsigned)(uint64_t)((hd[i] >> Ls) & (Det)lo);
            if (!mapA.count(a)) { mapA[a] = (int)UA.size(); UA.push_back(a); } if (!mapB.count(b)) { mapB[b] = (int)UB.size(); UB.push_back(b); } }
        na = (long)UA.size(); nb = (long)UB.size();
        for (size_t i = 0; i < n; ++i) { unsigned a = (unsigned)(uint64_t)(hd[i] & (Det)lo), b = (unsigned)(uint64_t)((hd[i] >> Ls) & (Det)lo); pos[i] = mapA[a] + na * (long)mapB[b]; }
        pos_s = pos; ua = UA; ub = UB;
        ensure();
        std::vector<zc> cu((size_t)Ls * Ls), cd((size_t)Ls * Ls); double off = 0;
        for (int x = 0; x < Ls; ++x) for (int q = 0; q < Ls; ++q) { chost u = AT(C, L, x, q), d = AT(C, L, Ls + x, Ls + q);
            cu[(size_t)x * Ls + q] = make_cuDoubleComplex(u.real(), u.imag()); cd[(size_t)x * Ls + q] = make_cuDoubleComplex(d.real(), d.imag());
            off = std::max(off, std::abs(AT(C, L, x, Ls + q))); off = std::max(off, std::abs(AT(C, L, Ls + x, q))); }
        if (off > 1e-10) { fprintf(stderr, "SiteProj: frame mixes spins (|C_off|=%.2e); projection assumes spin-block frame\n", off); exit(3); }
        thrust::device_vector<zc> dcu(cu.begin(), cu.end()), dcd(cd.begin(), cd.end());
        k_detblock<<<nblk(nxa * na), 256>>>(thrust::raw_pointer_cast(dcu.data()), Ls, Nup, thrust::raw_pointer_cast(xa.data()), nxa, thrust::raw_pointer_cast(ua.data()), na, A);
        k_detblock<<<nblk(nxb * nb), 256>>>(thrust::raw_pointer_cast(dcd.data()), Ls, Ndn, thrust::raw_pointer_cast(xb.data()), nxb, thrust::raw_pointer_cast(ub.data()), nb, B);
        k_conj<<<nblk(nxb * nb), 256>>>(B, Bc, nxb * nb); CUCHK(cudaGetLastError());
    }
    // psi_site = A S B^T for a sub-list x of the reference list (x's dets must all be in the list given to build)
    void psi_from(const DState &x) {
        size_t n = x.size(); thrust::host_vector<Det> hd = x.d; thrust::host_vector<cdev> ha = x.a; unsigned lo = full;
        std::vector<long> pos(n); std::vector<zc> val(n);
        for (size_t i = 0; i < n; ++i) { unsigned a = (unsigned)(uint64_t)(hd[i] & (Det)lo), b = (unsigned)(uint64_t)((hd[i] >> Ls) & (Det)lo);
            auto ia = mapA.find(a), ib = mapB.find(b); if (ia == mapA.end() || ib == mapB.end()) { fprintf(stderr, "SiteProj: det outside reference list\n"); exit(4); }
            pos[i] = ia->second + na * (long)ib->second; val[i] = make_cuDoubleComplex((double)ha[i].real(), (double)ha[i].imag()); }
        thrust::device_vector<long> dp(pos.begin(), pos.end()); thrust::device_vector<zc> dv(val.begin(), val.end());
        CUCHK(cudaMemset(S, 0, (size_t)na * nb * sizeof(zc)));
        k_scatter_S<<<nblk((long)n), 256>>>(thrust::raw_pointer_cast(dp.data()), thrust::raw_pointer_cast(dv.data()), (long)n, S);
        zc one = make_cuDoubleComplex(1, 0), zero = make_cuDoubleComplex(0, 0);
        CBCHK(cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, nxa, nb, na, &one, A, nxa, S, na, &zero, T, nxa));        // T = A S      (nxa x nb)
        CBCHK(cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, nxa, nxb, nb, &one, T, nxa, B, nxb, &zero, Psi, nxa));    // Psi = T B^T  (nxa x nxb)
    }
    // r = {sum p f, sum p g, sum p F_lin, sum p G_lin, sum p} on the current Psi for table k
    void wilson(int k, double r[5]) {
        WTab &w = W[k]; const long nbk = nblk(nxa * nxb); if ((long)dout.size() < 5 * nbk) dout.resize(5 * nbk);
        k_wilson_meas<<<nbk, 256>>>(Psi, thrust::raw_pointer_cast(xa.data()), thrust::raw_pointer_cast(xb.data()), nxa, nxb, full, w.np,
            thrust::raw_pointer_cast(w.pi.data()), thrust::raw_pointer_cast(w.pj.data()), thrust::raw_pointer_cast(w.po.data()), thrust::raw_pointer_cast(w.pc.data()),
            thrust::raw_pointer_cast(w.ea.data()), thrust::raw_pointer_cast(w.eb.data()), thrust::raw_pointer_cast(w.ew.data()), thrust::raw_pointer_cast(dout.data()));
        CUCHK(cudaGetLastError()); thrust::host_vector<double> o(dout.begin(), dout.begin() + 5 * nbk);
        for (int i = 0; i < 5; ++i) { r[i] = 0; for (long b = 0; b < nbk; ++b) r[i] += o[5 * b + i]; }
    }
    // (O psi_core) evaluated on every det of the reference list s, O = f_M - V g_M ; returns a DState aligned with s
    DState apply_on_ref(const DState &s, const DState &core, int k, double V) {
        psi_from(core); WTab &w = W[k];
        k_wilson_apply<<<nblk(nxa * nxb), 256>>>(Psi, thrust::raw_pointer_cast(xa.data()), thrust::raw_pointer_cast(xb.data()), nxa, nxb, full, w.np,
            thrust::raw_pointer_cast(w.pi.data()), thrust::raw_pointer_cast(w.pj.data()), thrust::raw_pointer_cast(w.po.data()), thrust::raw_pointer_cast(w.pc.data()),
            thrust::raw_pointer_cast(w.ea.data()), thrust::raw_pointer_cast(w.eb.data()), thrust::raw_pointer_cast(w.ew.data()), V);
        zc one = make_cuDoubleComplex(1, 0), zero = make_cuDoubleComplex(0, 0);
        CBCHK(cublasZgemm(h, CUBLAS_OP_C, CUBLAS_OP_N, na, nxb, nxa, &one, A, nxa, Psi, nxa, &zero, X, na));     // X = A^H Phi   (na x nxb)
        CBCHK(cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, na, nb, nxb, &one, X, na, Bc, nxb, &zero, R, na));        // R = X conj(B) (na x nb)
        DState out; out.d = s.d; out.a.resize(s.size());
        k_gather_R<<<nblk((long)s.size()), 256>>>(thrust::raw_pointer_cast(pos_s.data()), R, (long)s.size(), thrust::raw_pointer_cast(out.a.data()));
        CUCHK(cudaGetLastError()); return out;
    }
};
