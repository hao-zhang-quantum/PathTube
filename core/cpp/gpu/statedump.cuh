// State dump: DUMPSTATE="k1,k2,..." writes the determinant list and the frame at the listed steps (output pass only) to
// DUMPPREFIX_step<k>.ptst (prefix default "state"); the stand-alone sampler wsample.cu reads it to measure site-basis observables that
// the dense projection cannot reach (Wilson line on 5x5 and larger). Binary, little endian:
//   char magic[4] = "PTST"; int32 version = 1; int32 Lx, Ly, Ls, L, step, Nup, Ndn, det_bytes; double t, Z2; int64 n;
//   L*L x (double re, double im)   frame C, row-major C[x][q] = AT(C, L, x, q) (site orbital x = spin*Ls + site, frame orbital q)
//   n x det_bytes                  dets (bit q = frame orbital q occupied; q < Ls up, q >= Ls down)
//   n x (double re, double im)     amplitudes (the normalized state of that step; the run's Z2 is in the header)
#pragma once
#include <set>

struct StateDump {
    std::set<int> steps; std::string prefix = "state";
    void init() {
        if (const char *e = getenv("DUMPSTATE")) { std::stringstream ss(e); std::string tok; while (std::getline(ss, tok, ',')) if (!tok.empty()) steps.insert(atoi(tok.c_str())); }
        if (const char *p = getenv("DUMPPREFIX")) prefix = p;
    }
    bool wants(int step) const { return steps.count(step) > 0; }
    void write(const DState &s, const HMat &C, int Lx, int Ly, int L, int step, double t, double Z2) const {
        const int Ls = Lx * Ly; thrust::host_vector<Det> hd = s.d; thrust::host_vector<cdev> ha = s.a; const long long n = (long long)hd.size();
        int Nup = 0, Ndn = 0; if (n) { Det d = hd[0]; for (int q = 0; q < Ls; ++q) { Nup += (int)((d >> q) & 1); Ndn += (int)((d >> (Ls + q)) & 1); } }
        char fn[1024]; snprintf(fn, sizeof(fn), "%s_step%d.ptst", prefix.c_str(), step);
        FILE *f = fopen(fn, "wb"); if (!f) { fprintf(stderr, "DUMPSTATE: cannot open %s\n", fn); exit(2); }
        const int32_t ver = 1, db = (int32_t)sizeof(Det); int32_t hdr[9] = {ver, Lx, Ly, Ls, L, step, Nup, Ndn, db};
        fwrite("PTST", 1, 4, f); fwrite(hdr, sizeof(int32_t), 9, f); fwrite(&t, sizeof(double), 1, f); fwrite(&Z2, sizeof(double), 1, f); fwrite(&n, sizeof(n), 1, f);
        for (int i = 0; i < L * L; ++i) { double re = C[i].real(), im = C[i].imag(); fwrite(&re, 8, 1, f); fwrite(&im, 8, 1, f); }
        for (long long i = 0; i < n; ++i) { Det d = hd[i]; fwrite(&d, sizeof(Det), 1, f); }
        for (long long i = 0; i < n; ++i) { double re = (double)ha[i].real(), im = (double)ha[i].imag(); fwrite(&re, 8, 1, f); fwrite(&im, 8, 1, f); }
        fclose(f); fprintf(stderr, "[dump] %s: step %d t=%.4f n=%lld Nup=%d Ndn=%d\n", fn, step, t, n, Nup, Ndn);
        g_res.row("dump", {{"t", t}, {"Z2", Z2}}, {{"step", step}, {"n", n}});
    }
};
