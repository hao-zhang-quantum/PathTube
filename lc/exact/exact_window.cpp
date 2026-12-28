// Exact time evolution of one Fermi-Hubbard window on CPUs, for windows too large for one GPU (4 x 5 with one hole: 3.1e10 amplitudes).
//
// Lattice a x b, open boundaries, site index i = y * a + x, hopping -1 (energies in units of J), interaction U.
// Initial state: Neel (x + y even -> up); HOLE=i removes the electron of site i (no hole if unset or -1).
// Output after each of the nout intervals: ms = (1/Ls) sum_i (-1)^(x+y) <n_iu - n_id>, nd = (1/Ls) sum_i <n_iu n_id>, and |1 - norm^2|.
//
// Method: the state is one array psi[iu * Nd + id] over the up and down occupation strings. Each interval applies exp(-i tau H) as a
// Chebyshev series of the whole Hamiltonian, summed until the coefficients fall below the tolerance, so there is no time-step error.
// The orbitals are ordered up block, down block, so the fermion sign of a hop depends on one string only.
// The bounds of the spectrum are the sums of the lowest and highest one-body energies, plus U * min(Nu, Nd).
//
// Memory: three state vectors. 4 x 5 with one hole takes 744 GB in single and 1.49 TB in double precision; the paper uses single.
// The program refuses to start if the free memory does not cover this, and stops if less than MEMFLOOR GiB (default 16) remain free (Linux).
//
// Build:  g++ -O3 -march=native -ffast-math -fopenmp -std=c++17 [-DSINGLE] -o exact_window exact_window.cpp
// Run:    HOLE=9 OMP_NUM_THREADS=40 ./exact_window a b U T nout          (the paper's windows: T = 1.2, nout = 60)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <complex>
#include <vector>
#include <chrono>
#include <algorithm>
#include <thread>
#include <omp.h>
#include <unistd.h>
using cd = std::complex<double>;
#ifdef SINGLE
using rl = float;  static const double CHEB_TOL = 1e-9;
#else
using rl = double; static const double CHEB_TOL = 1e-15;
#endif
using cs = std::complex<rl>;

// The hops of one spin, grouped by the string they lead to: out[row] += -sign * in[col].
struct Hops { std::vector<long> off; std::vector<int> col; std::vector<signed char> sign; };
static int below(unsigned m, int q) { return __builtin_popcount(m & ((1u << q) - 1)); }
static Hops build_hops(const std::vector<unsigned> &S, const std::vector<int> &index, const std::vector<std::vector<int>> &neighbors, int Ls) {
    std::vector<std::vector<std::pair<int, signed char>>> rows(S.size());
    for (size_t i = 0; i < S.size(); ++i) for (int q = 0; q < Ls; ++q) {
        if (!((S[i] >> q) & 1)) continue;
        for (int p : neighbors[q]) {
            if ((S[i] >> p) & 1) continue;
            unsigned removed = S[i] ^ (1u << q);
            int sign = ((below(S[i], q) + below(removed, p)) & 1) ? -1 : 1;
            rows[index[removed | (1u << p)]].push_back({(int)i, (signed char)sign});
        }
    }
    Hops h; h.off.push_back(0);
    for (auto &r : rows) {
        std::sort(r.begin(), r.end());
        for (auto &e : r) { h.col.push_back(e.first); h.sign.push_back(e.second); }
        h.off.push_back((long)h.col.size());
    }
    return h;
}

static double bessel_j(int k, double x) {       // ascending series, accurate to about 1e-13 up to MAX_X
    double s = 0, term = 1;
    for (int i = 1; i <= k; ++i) term *= 0.5 * x / i;
    for (int m = 0; m < 60; ++m) { s += term; term *= -(0.25 * x * x) / ((m + 1.0) * (m + 1.0 + k)); if (std::abs(term) < 1e-30) break; }
    return s;
}
// exp(-i tau H) = sum_k a_k T_k((H - c) / r) for a spectrum inside [Emin, Emax]
static const double MAX_X = 10;                 // largest tau * r; the paper's intervals have about 1
struct Chebyshev { double c, r; std::vector<cd> a; bool converged = false; };
static Chebyshev chebyshev(double tau, double Emin, double Emax) {
    Chebyshev C; C.c = 0.5 * (Emax + Emin); C.r = 0.5 * (Emax - Emin) * (1 + 1e-9) + 1e-12;
    const double x = tau * C.r; const cd phase = std::exp(cd(0, -tau * C.c));
    for (int k = 0; k < 80 && x <= MAX_X; ++k) {
        const double J = bessel_j(k, x);
        C.a.push_back(phase * (k == 0 ? 1.0 : 2.0) * std::pow(cd(0, -1), k) * J);
        if (k > 2 && k > x && std::abs(J) < CHEB_TOL) { C.converged = true; break; }
    }
    return C;
}

static double free_gib() {                      // -1 where /proc/meminfo does not exist
    FILE *f = fopen("/proc/meminfo", "r"); if (!f) return -1;
    char key[64], unit[16]; long v; double r = -1;
    while (fscanf(f, "%63s %ld %15s", key, &v, unit) >= 2) if (!strcmp(key, "MemAvailable:")) { r = v / 1048576.0; break; }
    fclose(f); return r;
}

int main(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "usage: [HOLE=i] %s a b U T nout\n", argv[0]); return 2; }
    const int Lx = atoi(argv[1]), Ly = atoi(argv[2]), nout = atoi(argv[5]), Ls = Lx * Ly;
    const double U = atof(argv[3]), T = atof(argv[4]);
    const int hole = getenv("HOLE") ? atoi(getenv("HOLE")) : -1;
    if (Lx < 1 || Ly < 1 || Ls > 30 || nout < 1 || T <= 0 || U < 0 || hole < -1 || hole >= Ls) {
        fprintf(stderr, "arguments out of range\n"); return 2;
    }

    // strings of each spin and the initial state
    unsigned up0 = 0, dn0 = 0; std::vector<int> stagger(Ls);
    for (int i = 0; i < Ls; ++i) {
        stagger[i] = ((i % Lx + i / Lx) & 1) ? -1 : 1;
        if (i != hole) (stagger[i] > 0 ? up0 : dn0) |= 1u << i;
    }
    const int Nup = __builtin_popcount(up0), Ndn = __builtin_popcount(dn0), Nmin = std::min(Nup, Ndn);
    std::vector<unsigned> A, B; std::vector<int> iA(1u << Ls, -1), iB(1u << Ls, -1);
    for (unsigned m = 0; m < (1u << Ls); ++m) {
        const int n = __builtin_popcount(m);
        if (n == Nup) { iA[m] = (int)A.size(); A.push_back(m); }
        if (n == Ndn) { iB[m] = (int)B.size(); B.push_back(m); }
    }
    const long Na = (long)A.size(), Nb = (long)B.size(), N = Na * Nb, start = (long)iA[up0] * Nb + iB[dn0];
    std::vector<std::vector<int>> neighbors(Ls);
    for (int i = 0; i < Ls; ++i) {
        if (i % Lx + 1 < Lx) { neighbors[i].push_back(i + 1); neighbors[i + 1].push_back(i); }
        if (i / Lx + 1 < Ly) { neighbors[i].push_back(i + Lx); neighbors[i + Lx].push_back(i); }
    }
    const Hops HA = build_hops(A, iA, neighbors, Ls), HB = build_hops(B, iB, neighbors, Ls);
    std::vector<int>().swap(iA); std::vector<int>().swap(iB);

    // bounds of the spectrum
    std::vector<double> e;
    for (int kx = 1; kx <= Lx; ++kx) for (int ky = 1; ky <= Ly; ++ky)
        e.push_back(-2 * std::cos(M_PI * kx / (Lx + 1)) - 2 * std::cos(M_PI * ky / (Ly + 1)));
    std::sort(e.begin(), e.end());
    double Emin = 0, Emax = U * Nmin;
    for (int n : {Nup, Ndn}) for (int k = 0; k < n; ++k) { Emin += e[k]; Emax += e[Ls - 1 - k]; }
    const double tau = T / nout; const Chebyshev C = chebyshev(tau, Emin, Emax); const size_t K = C.a.size();
    if (!C.converged) { fprintf(stderr, "the output interval is too long for the Chebyshev series: increase nout\n"); return 2; }

    // memory
    const double need = 3.0 * N * sizeof(cs) / 1073741824.0, have = free_gib();
    printf("window %dx%d U=%g T=%g nout=%d hole=%d electrons %d up %d down, %ld x %ld = %ld amplitudes, %s precision, %d threads\n",
           Lx, Ly, U, T, nout, hole, Nup, Ndn, Na, Nb, N, sizeof(rl) == 4 ? "single" : "double", omp_get_max_threads());
    printf("memory: %.1f GiB needed, %.1f GiB free; %zu Chebyshev terms per interval\n", need, have, K); fflush(stdout);
    if (have >= 0 && have < 1.08 * need + 4) { fprintf(stderr, "not enough free memory\n"); return 3; }
    if (have >= 0) {
        const double floor_gib = getenv("MEMFLOOR") ? atof(getenv("MEMFLOOR")) : 16.0;
        std::thread([floor_gib] { for (;;) { sleep(5); const double f = free_gib();
            if (f >= 0 && f < floor_gib) { fprintf(stderr, "stopped: only %.1f GiB of memory left free\n", f); _exit(4); } } }).detach();
    }
    cs *V[3];
    for (auto &v : V) { v = (cs *)malloc(N * sizeof(cs)); if (!v) { fprintf(stderr, "allocation failed\n"); return 3; } }
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; ++i) V[0][i] = V[1][i] = V[2][i] = 0;
    V[0][start] = 1;

    std::vector<double> mA(Na, 0.0), mB(Nb, 0.0);  // staggered occupation of each string
    for (long i = 0; i < Na; ++i) for (int q = 0; q < Ls; ++q) if ((A[i] >> q) & 1) mA[i] += stagger[q];
    for (long i = 0; i < Nb; ++i) for (int q = 0; q < Ls; ++q) if ((B[i] >> q) & 1) mB[i] += stagger[q];

    const auto t0 = std::chrono::steady_clock::now(); int now = 0;
    const rl inv_r = (rl)(1.0 / C.r), center = (rl)C.c;
    for (int s = 0; s < nout; ++s) {
        cs *cur = V[now], *prev = V[(now + 1) % 3], *sum = V[(now + 2) % 3];   // cur = T_(k-1) psi, prev = T_(k-2) psi, overwritten by T_k psi
        for (size_t k = 1; k < K; ++k) {
            const cs ak = (cs)C.a[k], a0 = (cs)C.a[0]; const bool first = (k == 1);
            #pragma omp parallel
            { std::vector<cs> tmp(Nb);
              #pragma omp for schedule(dynamic, 8)
              for (long ia = 0; ia < Na; ++ia) {
                  std::fill(tmp.begin(), tmp.end(), cs(0));
                  for (long j = HA.off[ia]; j < HA.off[ia + 1]; ++j) {
                      const cs *r = cur + (long)HA.col[j] * Nb; const rl g = -(rl)HA.sign[j];
                      for (long ib = 0; ib < Nb; ++ib) tmp[ib] += g * r[ib];
                  }
                  const cs *x = cur + ia * Nb; cs *out = prev + ia * Nb, *acc = sum + ia * Nb; const unsigned a = A[ia];
                  for (long ib = 0; ib < Nb; ++ib) {
                      cs h = tmp[ib];
                      for (long j = HB.off[ib]; j < HB.off[ib + 1]; ++j) h -= (rl)HB.sign[j] * x[HB.col[j]];
                      h = (h + ((rl)U * (rl)__builtin_popcount(a & B[ib]) - center) * x[ib]) * inv_r;
                      if (first) { out[ib] = h; acc[ib] = a0 * x[ib] + ak * h; }
                      else { const cs next = (rl)2 * h - out[ib]; out[ib] = next; acc[ib] += ak * next; }
                  }
              } }
            std::swap(cur, prev);
        }
        now = (now + 2) % 3;                    // the sum is the state after this interval
        double n2 = 0, m = 0, d = 0; const cs *psi = V[now];
        #pragma omp parallel for reduction(+ : n2, m, d) schedule(static)
        for (long ia = 0; ia < Na; ++ia) {
            const cs *r = psi + ia * Nb; double rn = 0, rm = 0, rd = 0;
            for (long ib = 0; ib < Nb; ++ib) {
                const double p = (double)std::norm(r[ib]);
                rn += p; rm += p * (mA[ia] - mB[ib]); rd += p * __builtin_popcount(A[ia] & B[ib]);
            }
            n2 += rn; m += rm; d += rd;
        }
        printf("  step %2d ms=%.10f nd=%.10f |1-norm|=%.2e t=%.4f wall=%.0fs\n", s, m / n2 / Ls, d / n2 / Ls, std::abs(1.0 - n2), (s + 1) * tau,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); fflush(stdout);
    }
    return 0;
}
