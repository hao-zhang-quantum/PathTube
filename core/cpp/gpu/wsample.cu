// wsample: Metropolis sampling of a PathTube state dump (statedump.cuh) in the site basis, and the hole-doublon Wilson line on the
// samples (arXiv 2510.26845 v3, Eq. B20; tables wilson_tables.h, the same as the dense projection wilson_proj.cuh).
// Needed where the dense projection cannot go (5x5: C(25,12) x C(25,11) ~ 2e13 site amplitudes).
//
// Amplitude of a site configuration (x_up, x_dn) (occupied-site masks):
//   psi(x) = sum_d c_d det C_up[x_up, alpha_d] det C_dn[x_dn, beta_d]
// (rows = occupied sites in ascending order, columns = occupied frame orbitals in ascending order; spin-block frame, as in
// wilson_proj.cuh). Per chain the determinants of every unique up string (A) and down string (B) at the current configuration
// are kept; a move relocates one electron of one spin, recomputes that spin's determinants and psi', and is accepted with
// probability min(1, |psi'|^2 / |psi|^2) (the move is symmetric: occupied and empty sites of the moved spin are drawn uniformly).
// Chains are independent (Philox stream per chain, seeded) and the sums run in a fixed order, so a rerun gives the same numbers.
// After BURN rounds, every THIN rounds each chain records f_M, g_M, F_lin = sum over present pairs, N_pairs for all M. Estimates:
//   V(M) = sum f / sum g,  Vlin(M) = sum F_lin / sum N_pairs,  Ppair(M) = <g>,  Vf(M) = <f> = sum f / samples = V * Ppair (V_hd(M) of
//   the paper; f = 0 on samples without a pair);  errors = jackknife over chains (leave one chain out).
// Build: nvcc -O3 -std=c++17 -arch=$ARCH wsample.cu -o wsample
// usage: wsample <dump.ptst> [M list, e.g. 3,4,5,6; default 1..8]
// env: CHAINS (512), BURN (2000), ROUNDS (20000), THIN (4), SEED (1), RESULTS (full-precision results file, %.17g)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_map>
#include <complex>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include "wilson_tables.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
struct cplx { double x, y; };
__host__ __device__ inline cplx cmul(cplx a, cplx b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
static const int NMAX = 20;                                        // electrons per spin (6x6 at half filling needs 18)

// ---- determinant of C[rows of xmask, cols of umask] (C row-major Ls x Ls), Gaussian elimination with partial pivoting ----
__device__ cplx detsub(const cplx *C, int Ls, int N, uint64_t xm, uint64_t um) {
    int r[NMAX], c[NMAX], nr = 0, nc = 0;
    for (int q = 0; q < Ls; ++q) { if ((xm >> q) & 1) r[nr++] = q; if ((um >> q) & 1) c[nc++] = q; }
    double re[NMAX * NMAX], im[NMAX * NMAX];
    for (int a = 0; a < N; ++a) for (int b = 0; b < N; ++b) { cplx v = C[r[a] * Ls + c[b]]; re[a * N + b] = v.x; im[a * N + b] = v.y; }
    double dr = 1, di = 0;
    for (int k = 0; k < N; ++k) {
        int p = k; double best = re[k * N + k] * re[k * N + k] + im[k * N + k] * im[k * N + k];
        for (int a = k + 1; a < N; ++a) { double m = re[a * N + k] * re[a * N + k] + im[a * N + k] * im[a * N + k]; if (m > best) { best = m; p = a; } }
        if (best == 0) return {0, 0};
        if (p != k) { for (int b = 0; b < N; ++b) { double tr = re[k * N + b], ti = im[k * N + b]; re[k * N + b] = re[p * N + b]; im[k * N + b] = im[p * N + b]; re[p * N + b] = tr; im[p * N + b] = ti; } dr = -dr; di = -di; }
        double pr = re[k * N + k], pi = im[k * N + k]; double nr2 = dr * pr - di * pi, ni2 = dr * pi + di * pr; dr = nr2; di = ni2;
        double den = pr * pr + pi * pi, ir = pr / den, ii = -pi / den;
        for (int a = k + 1; a < N; ++a) {
            double fr = re[a * N + k] * ir - im[a * N + k] * ii, fi = re[a * N + k] * ii + im[a * N + k] * ir;
            for (int b = k; b < N; ++b) { re[a * N + b] -= fr * re[k * N + b] - fi * im[k * N + b]; im[a * N + b] -= fr * im[k * N + b] + fi * re[k * N + b]; }
        }
    }
    return {dr, di};
}
// dets of every string of the spin each chain asks for: out[k * ustride + u]
__global__ void k_dets(const uint64_t *xmask, const int *spin, int K, const uint64_t *Uup, int nup_s, const uint64_t *Udn, int ndn_s,
                       const cplx *Cup, const cplx *Cdn, int Ls, int Nup, int Ndn, int ustride, cplx *out) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t >= (long)K * ustride) return;
    int k = (int)(t / ustride), u = (int)(t % ustride); int s = spin[k];
    if (s == 0) { if (u < nup_s) out[t] = detsub(Cup, Ls, Nup, xmask[k], Uup[u]); }
    else        { if (u < ndn_s) out[t] = detsub(Cdn, Ls, Ndn, xmask[k], Udn[u]); }
}
// psi per chain: one block per chain, fixed-order block reduction (deterministic). spin[k] = 0: A from P, B from Bcur; 1: B from P.
__global__ void k_psi(int n, const int *ia, const int *ib, const cplx *c, const cplx *Acur, const cplx *Bcur, const cplx *P,
                      const int *spin, int ust, int sa, int sb, int mode, cplx *psi) {
    __shared__ double sx[256], sy[256]; int k = blockIdx.x, tid = threadIdx.x; double ax = 0, ay = 0;
    const cplx *A = Acur + (long)k * sa, *B = Bcur + (long)k * sb, *Pk = P + (long)k * ust; int s = spin[k];
    for (int d = tid; d < n; d += blockDim.x) {
        cplx a = (mode == 1 && s == 0) ? Pk[ia[d]] : A[ia[d]], b = (mode == 1 && s == 1) ? Pk[ib[d]] : B[ib[d]];
        cplx v = cmul(c[d], cmul(a, b)); ax += v.x; ay += v.y; }
    sx[tid] = ax; sy[tid] = ay; __syncthreads();
    for (int h = 128; h > 0; h >>= 1) { if (tid < h) { sx[tid] += sx[tid + h]; sy[tid] += sy[tid + h]; } __syncthreads(); }
    if (tid == 0) psi[k] = {sx[0], sy[0]};
}
__global__ void k_init_rng(curandStatePhilox4_32_10_t *st, int K, unsigned long long seed) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < K) curand_init(seed, (unsigned long long)k, 0, &st[k]); }
__device__ int pick_bit(uint64_t m, int which) { for (int q = 0; q < 64; ++q) if ((m >> q) & 1) { if (which == 0) return q; --which; } return -1; }
// random configuration with Nup / Ndn electrons
__global__ void k_random_conf(curandStatePhilox4_32_10_t *st, int K, int Ls, int Nup, int Ndn, uint64_t *xu, uint64_t *xd) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= K) return; curandStatePhilox4_32_10_t r = st[k];
    for (int s = 0; s < 2; ++s) { int N = s ? Ndn : Nup; uint64_t m = 0; int n = 0;
        while (n < N) { int q = (int)(curand(&r) % (unsigned)Ls); if (!((m >> q) & 1)) { m |= 1ULL << q; ++n; } }
        if (s) xd[k] = m; else xu[k] = m; }
    st[k] = r;
}
// propose: spin uniformly, one occupied and one empty site of that spin uniformly
__global__ void k_propose(curandStatePhilox4_32_10_t *st, int K, int Ls, int Nup, int Ndn, const uint64_t *xu, const uint64_t *xd,
                          int *spin, uint64_t *xprop) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= K) return; curandStatePhilox4_32_10_t r = st[k];
    int s = (int)(curand(&r) & 1); int N = s ? Ndn : Nup; uint64_t m = s ? xd[k] : xu[k]; uint64_t full = Ls >= 64 ? ~0ULL : ((1ULL << Ls) - 1);
    int i = pick_bit(m, (int)(curand(&r) % (unsigned)N)), j = pick_bit((~m) & full, (int)(curand(&r) % (unsigned)(Ls - N)));
    spin[k] = s; xprop[k] = (m & ~(1ULL << i)) | (1ULL << j); st[k] = r;
}
__global__ void k_accept(curandStatePhilox4_32_10_t *st, int K, const int *spin, const uint64_t *xprop, uint64_t *xu, uint64_t *xd,
                         cplx *psi, const cplx *psip, int *acc, unsigned long long *nacc) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= K) return; curandStatePhilox4_32_10_t r = st[k];
    double p0 = psi[k].x * psi[k].x + psi[k].y * psi[k].y, p1 = psip[k].x * psip[k].x + psip[k].y * psip[k].y;
    double u = curand_uniform_double(&r); int a = (p0 <= 0) ? (p1 > 0) : (u * p0 < p1);
    acc[k] = a; if (a) { if (spin[k]) xd[k] = xprop[k]; else xu[k] = xprop[k]; psi[k] = psip[k]; nacc[k] += 1; } st[k] = r;
}
__global__ void k_copy_acc(int K, const int *acc, const int *spin, const cplx *P, int ust, cplx *Acur, int sa, cplx *Bcur, int sb, int na, int nb) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t >= (long)K * ust) return; int k = (int)(t / ust), u = (int)(t % ust);
    if (!acc[k]) return; if (spin[k] == 0) { if (u < na) Acur[(long)k * sa + u] = P[t]; } else { if (u < nb) Bcur[(long)k * sb + u] = P[t]; }
}
// measurement: per chain, all M; sums [k][m][4] = (f, g, F_lin, N_pairs)
__global__ void k_measure(int K, int Ls, const uint64_t *xu, const uint64_t *xd, int nM, const int *mpo, const int *pi, const int *pj,
                          const int *po, const int *pc, const int *ea, const int *eb, const double *ew, double *sums) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= K) return; uint64_t a = xu[k], b = xd[k], full = Ls >= 64 ? ~0ULL : ((1ULL << Ls) - 1);
    uint64_t hol = (~(a | b)) & full, dou = a & b;
    for (int mi = 0; mi < nM; ++mi) { double num = 0, cnt = 0;
        for (int p = mpo[mi]; p < mpo[mi + 1]; ++p) { if (!((hol >> pi[p]) & 1) || !((dou >> pj[p]) & 1)) continue; cnt += 1; double s = 0;
            for (int e = po[p]; e < po[p] + pc[p]; ++e) { int m = ea[e], n = eb[e];
                double zm = 0.5 * ((double)((a >> m) & 1) - (double)((b >> m) & 1)), zn = 0.5 * ((double)((a >> n) & 1) - (double)((b >> n) & 1));
                s += ew[e] * zm * zn; }
            num += s; }
        double *o = sums + ((long)k * nM + mi) * 4; if (cnt > 0) { o[0] += num / cnt; o[1] += 1; } o[2] += num; o[3] += cnt; }
}

static long nblk(long n, int t = 256) { return (n + t - 1) / t; }
static int env_i(const char *k, int d) { return getenv(k) ? atoi(getenv(k)) : d; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: wsample <dump.ptst> [M list]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    char mg[4]; int32_t h[9]; double t, Z2; long long n;
    if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "PTST", 4) || fread(h, 4, 9, f) != 9 || fread(&t, 8, 1, f) != 1 || fread(&Z2, 8, 1, f) != 1 || fread(&n, 8, 1, f) != 1) {
        fprintf(stderr, "%s: not a PTST v1 dump\n", argv[1]); return 2; }
    const int Lx = h[1], Ly = h[2], Ls = h[3], L = h[4], step = h[5], Nup = h[6], Ndn = h[7], db = h[8];
    if (h[0] != 1 || L != 2 * Ls || Ls > 64 || Nup > NMAX || Ndn > NMAX || (db != 8 && db != 16)) { fprintf(stderr, "unsupported dump (Ls=%d N=%d,%d)\n", Ls, Nup, Ndn); return 2; }
    std::vector<double> Cr((size_t)2 * L * L); if (fread(Cr.data(), 8, Cr.size(), f) != Cr.size()) { fprintf(stderr, "short read C\n"); return 2; }
    std::vector<uint64_t> dlo(n), dhi(n, 0); std::vector<double> amp(2 * n);
    for (long long i = 0; i < n; ++i) { uint64_t w[2] = {0, 0}; if (fread(w, db, 1, f) != 1) { fprintf(stderr, "short read dets\n"); return 2; } dlo[i] = w[0]; dhi[i] = db == 16 ? w[1] : 0; }
    if (fread(amp.data(), 8, amp.size(), f) != amp.size()) { fprintf(stderr, "short read amps\n"); return 2; }
    fclose(f);
    // spin-block frame check and the per-spin blocks
    std::vector<cplx> Cup((size_t)Ls * Ls), Cdn((size_t)Ls * Ls); double off = 0;
    auto Cat = [&](int x, int q) { size_t i = (size_t)x * L + q; return cplx{Cr[2 * i], Cr[2 * i + 1]}; };
    for (int x = 0; x < Ls; ++x) for (int q = 0; q < Ls; ++q) { Cup[(size_t)x * Ls + q] = Cat(x, q); Cdn[(size_t)x * Ls + q] = Cat(Ls + x, Ls + q);
        cplx a = Cat(x, Ls + q), b = Cat(Ls + x, q); off = std::max(off, std::max(std::hypot(a.x, a.y), std::hypot(b.x, b.y))); }
    if (off > 1e-10) { fprintf(stderr, "frame mixes spins (|C_off|=%.2e)\n", off); return 3; }
    // unique strings
    auto upm = [&](long long i) { return Ls == 64 ? dlo[i] : (dlo[i] & ((1ULL << Ls) - 1)); };
    auto dnm = [&](long long i) {                                   // bits Ls .. 2Ls-1 of the (hi:lo) det
        uint64_t v = Ls == 64 ? dhi[i] : ((dlo[i] >> Ls) | (dhi[i] << (64 - Ls)));
        return Ls == 64 ? v : (v & ((1ULL << Ls) - 1)); };
    std::unordered_map<uint64_t, int> mA, mB; std::vector<uint64_t> UA, UB; std::vector<int> ia(n), ib(n); std::vector<cplx> cc(n); double nrm = 0;
    for (long long i = 0; i < n; ++i) { uint64_t a = upm(i), b = dnm(i);
        auto ita = mA.find(a); if (ita == mA.end()) { ita = mA.emplace(a, (int)UA.size()).first; UA.push_back(a); }
        auto itb = mB.find(b); if (itb == mB.end()) { itb = mB.emplace(b, (int)UB.size()).first; UB.push_back(b); }
        ia[i] = ita->second; ib[i] = itb->second; cc[i] = {amp[2 * i], amp[2 * i + 1]}; nrm += amp[2 * i] * amp[2 * i] + amp[2 * i + 1] * amp[2 * i + 1]; }
    const int na = (int)UA.size(), nb = (int)UB.size(), ust = std::max(na, nb);
    // M list and tables
    std::vector<int> Ms; if (argc > 2) { std::stringstream ss(argv[2]); std::string tok; while (std::getline(ss, tok, ',')) Ms.push_back(atoi(tok.c_str())); }
    else for (int M = 1; M <= 8; ++M) Ms.push_back(M);
    std::vector<int> mpo{0}, PI, PJ, PO, PC, EA, EB; std::vector<double> EW;
    for (int M : Ms) { WilsonTableHost w = build_wilson_table(Lx, Ly, M); int e0 = (int)EA.size();
        for (int p = 0; p < w.np; ++p) { PI.push_back(w.pi[p]); PJ.push_back(w.pj[p]); PO.push_back(w.po[p] + e0); PC.push_back(w.pc[p]); }
        EA.insert(EA.end(), w.ea.begin(), w.ea.end()); EB.insert(EB.end(), w.eb.begin(), w.eb.end()); EW.insert(EW.end(), w.ew.begin(), w.ew.end());
        mpo.push_back((int)PI.size()); }
    const int nM = (int)Ms.size();
    const int K = env_i("CHAINS", 512), BURN = env_i("BURN", 2000), ROUNDS = env_i("ROUNDS", 20000), THIN = env_i("THIN", 4), SEED = env_i("SEED", 1);
    fprintf(stderr, "[wsample] %s: %dx%d step %d t=%.4f n=%lld (norm2 %.12f) Nup=%d Ndn=%d na=%d nb=%d | chains %d burn %d rounds %d thin %d seed %d\n",
            argv[1], Lx, Ly, step, t, n, nrm, Nup, Ndn, na, nb, K, BURN, ROUNDS, THIN, SEED);
    // device data
    thrust::device_vector<uint64_t> dUA(UA.begin(), UA.end()), dUB(UB.begin(), UB.end());
    thrust::device_vector<cplx> dCup(Cup.begin(), Cup.end()), dCdn(Cdn.begin(), Cdn.end()), dc(cc.begin(), cc.end());
    thrust::device_vector<int> dia(ia.begin(), ia.end()), dib(ib.begin(), ib.end());
    thrust::device_vector<int> dmpo(mpo.begin(), mpo.end()), dPI(PI.begin(), PI.end()), dPJ(PJ.begin(), PJ.end()), dPO(PO.begin(), PO.end()), dPC(PC.begin(), PC.end()),
                               dEA(EA.begin(), EA.end()), dEB(EB.begin(), EB.end());
    thrust::device_vector<double> dEW(EW.begin(), EW.end()), sums((size_t)K * nM * 4, 0.0);
    thrust::device_vector<curandStatePhilox4_32_10_t> rng(K); thrust::device_vector<uint64_t> xu(K), xd(K), xp(K);
    thrust::device_vector<int> spin(K), acc(K); thrust::device_vector<unsigned long long> nacc(K, 0ULL);
    thrust::device_vector<cplx> Acur((size_t)K * na), Bcur((size_t)K * nb), P((size_t)K * ust), psi(K), psip(K);
    auto R = [](auto &v) { return thrust::raw_pointer_cast(v.data()); };
    k_init_rng<<<nblk(K), 256>>>(R(rng), K, (unsigned long long)SEED); CK(cudaGetLastError());
    // initial configurations with psi != 0 (redraw the chains that land on psi = 0, at most 100 times)
    k_random_conf<<<nblk(K), 256>>>(R(rng), K, Ls, Nup, Ndn, R(xu), R(xd));
    auto full_dets = [&]() {                                         // A and B of every chain at its current configuration
        thrust::fill(acc.begin(), acc.end(), 1);
        thrust::fill(spin.begin(), spin.end(), 0);
        k_dets<<<nblk((long)K * ust), 256>>>(R(xu), R(spin), K, R(dUA), na, R(dUB), nb, R(dCup), R(dCdn), Ls, Nup, Ndn, ust, R(P));
        k_copy_acc<<<nblk((long)K * ust), 256>>>(K, R(acc), R(spin), R(P), ust, R(Acur), na, R(Bcur), nb, na, nb);
        thrust::fill(spin.begin(), spin.end(), 1);
        k_dets<<<nblk((long)K * ust), 256>>>(R(xd), R(spin), K, R(dUA), na, R(dUB), nb, R(dCup), R(dCdn), Ls, Nup, Ndn, ust, R(P));
        k_copy_acc<<<nblk((long)K * ust), 256>>>(K, R(acc), R(spin), R(P), ust, R(Acur), na, R(Bcur), nb, na, nb);
        k_psi<<<K, 256>>>((int)n, R(dia), R(dib), R(dc), R(Acur), R(Bcur), R(P), R(spin), ust, na, nb, 0, R(psi)); CK(cudaGetLastError()); };
    for (int tries = 0; ; ++tries) {
        full_dets();
        thrust::host_vector<cplx> hp = psi; int bad = 0; for (int k = 0; k < K; ++k) if (hp[k].x == 0 && hp[k].y == 0) ++bad;
        if (!bad) break;
        if (tries >= 100) { fprintf(stderr, "[wsample] %d chains still at psi = 0 after 100 redraws\n", bad); return 4; }
        k_random_conf<<<nblk(K), 256>>>(R(rng), K, Ls, Nup, Ndn, R(xu), R(xd));     // redraw all (deterministic sequence)
    }
    // Metropolis rounds
    for (int r = 0; r < BURN + ROUNDS; ++r) {
        k_propose<<<nblk(K), 256>>>(R(rng), K, Ls, Nup, Ndn, R(xu), R(xd), R(spin), R(xp));
        k_dets<<<nblk((long)K * ust), 256>>>(R(xp), R(spin), K, R(dUA), na, R(dUB), nb, R(dCup), R(dCdn), Ls, Nup, Ndn, ust, R(P));
        k_psi<<<K, 256>>>((int)n, R(dia), R(dib), R(dc), R(Acur), R(Bcur), R(P), R(spin), ust, na, nb, 1, R(psip));
        k_accept<<<nblk(K), 256>>>(R(rng), K, R(spin), R(xp), R(xu), R(xd), R(psi), R(psip), R(acc), R(nacc));
        k_copy_acc<<<nblk((long)K * ust), 256>>>(K, R(acc), R(spin), R(P), ust, R(Acur), na, R(Bcur), nb, na, nb);
        if (r >= BURN && (r - BURN) % THIN == 0)
            k_measure<<<nblk(K), 256>>>(K, Ls, R(xu), R(xd), nM, R(dmpo), R(dPI), R(dPJ), R(dPO), R(dPC), R(dEA), R(dEB), R(dEW), R(sums));
        if (r % 1000 == 0) CK(cudaDeviceSynchronize());
    }
    CK(cudaDeviceSynchronize());
    // estimates: ratio estimators with leave-one-chain-out jackknife
    thrust::host_vector<double> S = sums; thrust::host_vector<unsigned long long> NA = nacc;
    double accr = 0; for (int k = 0; k < K; ++k) accr += (double)NA[k]; accr /= (double)K * (BURN + ROUNDS);
    const long nsamp = (long)K * ((ROUNDS + THIN - 1) / THIN);
    FILE *rf = getenv("RESULTS") ? fopen(getenv("RESULTS"), "w") : nullptr;
    if (rf) { fprintf(rf, "# wsample 0.1.0\n# dump %s\n# argv:", argv[1]); for (int i = 0; i < argc; ++i) fprintf(rf, " %s", argv[i]);
              fprintf(rf, "\n# chains %d burn %d rounds %d thin %d seed %d acceptance %.17g samples %ld\n", K, BURN, ROUNDS, THIN, SEED, accr, nsamp); }
    printf("# wsample %dx%d step %d t=%.4f n=%lld na=%d nb=%d chains %d samples %ld acceptance %.3f\n", Lx, Ly, step, t, n, na, nb, K, nsamp, accr);
    for (int mi = 0; mi < nM; ++mi) {
        double T[4] = {0, 0, 0, 0}; for (int k = 0; k < K; ++k) for (int c = 0; c < 4; ++c) T[c] += S[((size_t)k * nM + mi) * 4 + c];
        double V = T[1] > 0 ? T[0] / T[1] : 0, Vl = T[3] > 0 ? T[2] / T[3] : 0, Pp = T[1] / (double)nsamp;
        double Vf = T[0] / (double)nsamp, sVf = 0;
        double sV = 0, sVl = 0, sP = 0;                              // jackknife over chains
        for (int k = 0; k < K; ++k) { const double *o = &S[((size_t)k * nM + mi) * 4]; double ns = (double)nsamp * (K - 1) / K;
            double v = (T[1] - o[1]) > 0 ? (T[0] - o[0]) / (T[1] - o[1]) : 0, vl = (T[3] - o[3]) > 0 ? (T[2] - o[2]) / (T[3] - o[3]) : 0, p = (T[1] - o[1]) / ns;
            double vf = (T[0] - o[0]) / ns; sVf += (vf - Vf) * (vf - Vf);
            sV += (v - V) * (v - V); sVl += (vl - Vl) * (vl - Vl); sP += (p - Pp) * (p - Pp); }
        double fj = (double)(K - 1) / K; sV = std::sqrt(fj * sV); sVl = std::sqrt(fj * sVl); sP = std::sqrt(fj * sP); sVf = std::sqrt(fj * sVf);
        printf("  wsample step %d M=%d V=%.8f +- %.8f  Vlin=%.8f +- %.8f  Ppair=%.6f +- %.6f  Vf=%.8f +- %.8f\n", step, Ms[mi], V, sV, Vl, sVl, Pp, sP, Vf, sVf);
        if (rf) fprintf(rf, "wilson\tstep=%d\tM=%d\tt=%.17g\tV=%.17g\tV_err=%.17g\tVlin=%.17g\tVlin_err=%.17g\tPpair=%.17g\tPpair_err=%.17g\tVf=%.17g\tVf_err=%.17g\n",
                        step, Ms[mi], t, V, sV, Vl, sVl, Pp, sP, Vf, sVf);
    }
    if (rf) fclose(rf);
    return 0;
}
