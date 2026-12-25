// Driver of the CUDA plaquette engine: 2D Fermi-Hubbard quench (hopping 1, open edges) with configurations that are products of node
// states in co-moving node bases. Build with build.sh; example: examples/hubbard_plaquette.sh.
// usage: mpgpu Lx Ly U K MIDCAP_FACTOR T dt     K = kept configurations; every Taylor term is cut to MIDCAP_FACTOR * K (0 = no cut)
// env  PART   = node partition "a,b,c;d,e;..." (lattice index y*Lx+x; every node must hold whole initial dimers)
//      INIT   = vbs (default): product of singlets DIMERS="a-b,..." and single electrons VBS_UP="s,...", VBS_DN="s,..."; other sites empty
//               | file:PATH (int64 n, n uint64 keys, n complex128 amplitudes, in the identity node bases)
//               | dump:PATH (resume from a DUMP_PREFIX_sNNNN.bin of this engine, state and node bases; needs START_STEP = NNNN and
//                 START_1MZ2 = the 1-Z2 printed at that step, so step numbers, t and the 1-Z2 column continue; use a new DUMP_PREFIX: a
//                 resume whose first dump file exists is refused. The dump records only the node and block layout, which is checked;
//                 PART (the site lists), U, K, MIDCAP_FACTOR, dt, ROT_TAU and MERGE_PARTS must be passed as in the original run, the
//                 program cannot tell. The 1-Z2 column then differs from the uninterrupted run by the rounding of the 6-digit seed,
//                 the dumps not at all)
//      DUMP_EVERY (steps, default 5), DUMP_PREFIX (default "mp"), CHUNK, CAND_CAP (candidate batching); more in mp_engine.cuh
// Output: one line per step on stdout (step, t, kept, lost = weight dropped by the ROT_TAU and K cuts, cumulative 1 - Z2, wall seconds and
// timers); at step 0, every DUMP_EVERY steps and at the last step DUMP_PREFIX_sNNNN.bin with the normalized state and the node bases
// (format and reader: mp/ref/mpgpu_read.py).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sstream>
#include <fstream>
#include <chrono>
#include "mp_engine.cuh"

static std::vector<int> ints(const char *s, char sep) { std::vector<int> v; if (!s) return v; std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, sep)) if (!tok.empty()) v.push_back(atoi(tok.c_str())); return v; }

static void dump(const MPEngine &E, const DS &s, const std::string &fn) {
    std::ofstream f(fn, std::ios::binary); thrust::host_vector<uint64_t> hk = s.k; thrust::host_vector<cd> ha = s.a; int64_t n = (int64_t)hk.size();
    f.write("MPS1", 4); f.write((char *)&n, 8); f.write((char *)hk.data(), 8 * n);
    for (int64_t i = 0; i < n; ++i) { double re = ha[i].real(), im = ha[i].imag(); f.write((char *)&re, 8); f.write((char *)&im, 8); }
    int32_t nn = (int32_t)E.lat.nodes.size(); f.write((char *)&nn, 4);
    for (size_t c = 0; c < E.lat.nodes.size(); ++c) { const Node &nd = E.lat.nodes[c]; int32_t nq = (int32_t)nd.qkeys.size(); f.write((char *)&nq, 4);
        for (size_t q = 0; q < nd.qkeys.size(); ++q) { int32_t qu = nd.qkeys[q].first, qd = nd.qkeys[q].second, m = (int32_t)E.W[c][q].rows();
            f.write((char *)&qu, 4); f.write((char *)&qd, 4); f.write((char *)&m, 4);
            for (int cc = 0; cc < m; ++cc) for (int r = 0; r < m; ++r) { double re = E.W[c][q](r, cc).real(), im = E.W[c][q](r, cc).imag(); f.write((char *)&re, 8); f.write((char *)&im, 8); } } }
}

// The inverse of dump(). The state is restored entry by entry in its stored order and the bases exactly, so the next step is
// the step the uninterrupted run takes (the engine carries nothing else between steps: W, and `started`, which the caller sets).
// Refuses a file whose node and block layout differs from this lattice and partition.
static bool read_dump(MPEngine &E, DS &s, const std::string &fn) {
    std::ifstream f(fn, std::ios::binary | std::ios::ate); int64_t size = f ? (int64_t)f.tellg() : -1; f.seekg(0); char mg[4] = {0}; int64_t n = -1;
    if (!f.read(mg, 4) || std::string(mg, 4) != "MPS1" || !f.read((char *)&n, 8) || n < 0 || n > (size - 16) / 24) {
        fprintf(stderr, "%s: not an MPS1 dump (or truncated)\n", fn.c_str()); return false; }
    thrust::host_vector<uint64_t> hk(n); thrust::host_vector<cd> ha(n); f.read((char *)hk.data(), 8 * n);
    for (int64_t i = 0; i < n; ++i) { double re, im; f.read((char *)&re, 8); f.read((char *)&im, 8); ha[i] = cd(re, im); }
    int32_t nn = -1; f.read((char *)&nn, 4);
    if (!f || nn != (int32_t)E.lat.nodes.size()) { fprintf(stderr, "%s: %d nodes in the file, %zu in this partition\n", fn.c_str(), nn, E.lat.nodes.size()); return false; }
    for (size_t c = 0; c < E.lat.nodes.size(); ++c) { const Node &nd = E.lat.nodes[c]; int32_t nq = -1; f.read((char *)&nq, 4);
        if (!f || nq != (int32_t)nd.qkeys.size()) { fprintf(stderr, "%s: node %zu has %d blocks in the file, %zu here\n", fn.c_str(), c, nq, nd.qkeys.size()); return false; }
        for (size_t q = 0; q < nd.qkeys.size(); ++q) { int32_t qu, qd, m; f.read((char *)&qu, 4); f.read((char *)&qd, 4); f.read((char *)&m, 4);
            if (!f || qu != nd.qkeys[q].first || qd != nd.qkeys[q].second || m != (int32_t)E.W[c][q].rows()) {
                fprintf(stderr, "%s: node %zu block %zu is (%d,%d) size %d in the file\n", fn.c_str(), c, q, qu, qd, m); return false; }
            for (int cc = 0; cc < m; ++cc) for (int r = 0; r < m; ++r) { double re, im; f.read((char *)&re, 8); f.read((char *)&im, 8); E.W[c][q](r, cc) = cplx(re, im); } } }
    if (!f || f.peek() != std::ifstream::traits_type::eof()) { fprintf(stderr, "%s: truncated or trailing bytes\n", fn.c_str()); return false; }
    double u = E.unitarity(); if (u > 1e-10) { fprintf(stderr, "%s: node bases not unitary (%.2e)\n", fn.c_str(), u); return false; }
    s.k = hk; s.a = ha; return true;
}

int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "usage: mpgpu Lx Ly U K MIDCAP_FACTOR T dt\n"); return 2; }
    int Lx = atoi(argv[1]), Ly = atoi(argv[2]); double U = atof(argv[3]); size_t K = (size_t)atof(argv[4]); double mcf = atof(argv[5]), T = atof(argv[6]), dt = atof(argv[7]);
    size_t midcap = mcf > 0 ? (size_t)(mcf * K) : 0;
    std::vector<std::vector<int>> part; { std::stringstream ss(getenv("PART") ? getenv("PART") : ""); std::string tok; while (std::getline(ss, tok, ';')) if (!tok.empty()) part.push_back(ints(tok.c_str(), ',')); }
    if (part.empty()) { fprintf(stderr, "PART is required\n"); return 2; }
    Lattice lat(Lx, Ly, part); MPEngine E(lat, U);
    if (getenv("CHUNK")) E.chunk = atol(getenv("CHUNK")); if (getenv("CAND_CAP")) E.cand_cap = (size_t)atof(getenv("CAND_CAP"));
    DS s; std::string init = getenv("INIT") ? getenv("INIT") : "vbs"; int start = 0; double z2 = 1.0;
    if (init.rfind("dump:", 0) == 0) {
        const char *ss = getenv("START_STEP"), *sz = getenv("START_1MZ2"); char *e1 = nullptr, *e2 = nullptr;
        long st0 = ss ? strtol(ss, &e1, 10) : -1; double mz = sz ? strtod(sz, &e2) : -1;
        if (!ss || !sz || e1 == ss || *e1 || e2 == sz || *e2 || st0 < 0 || !(mz >= 0 && mz < 1)) {
            fprintf(stderr, "INIT=dump: needs START_STEP (integer >= 0) and START_1MZ2 (number in [0, 1)), got '%s' and '%s'\n", ss ? ss : "", sz ? sz : ""); return 2; }
        start = (int)st0; z2 = 1.0 - mz;
        if (!read_dump(E, s, init.substr(5))) return 2;
        E.started = start > 0;                                // a step-0 dump is the initial state, before the first B1 rotation
    } else if (init.rfind("file:", 0) == 0) {
        std::ifstream f(init.substr(5), std::ios::binary); int64_t n; f.read((char *)&n, 8); thrust::host_vector<uint64_t> hk(n); thrust::host_vector<cd> ha(n);
        f.read((char *)hk.data(), 8 * n); for (int64_t i = 0; i < n; ++i) { double re, im; f.read((char *)&re, 8); f.read((char *)&im, 8); ha[i] = cd(re, im); }
        s.k = hk; s.a = ha; merge(s);
    } else {                                              // per node: single electrons, then the singlets of the dimers inside it
        std::vector<int> ups = ints(getenv("VBS_UP"), ','), dns = ints(getenv("VBS_DN"), ',');
        std::vector<std::pair<int, int>> dim; { std::stringstream ss(getenv("DIMERS") ? getenv("DIMERS") : ""); std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) { auto p = tok.find('-'); dim.push_back({atoi(tok.substr(0, p).c_str()), atoi(tok.substr(p + 1).c_str())}); } }
        thrust::host_vector<uint64_t> hk(1, 0); thrust::host_vector<cd> ha(1, cd(1, 0));
        for (size_t c = 0; c < lat.nodes.size(); ++c) {
            const Node &nd = lat.nodes[c]; Eigen::VectorXd v = Eigen::VectorXd::Zero(nd.d); v[0] = 1.0;
            for (int sx : nd.sites) { if (std::find(ups.begin(), ups.end(), sx) != ups.end()) v = local_create(nd, lat.k_of((int)c, sx), 0) * v;
                                      if (std::find(dns.begin(), dns.end(), sx) != dns.end()) v = local_create(nd, lat.k_of((int)c, sx), 1) * v; }
            for (auto &dm : dim) { bool ia = lat.node_of[dm.first] == (int)c, ib = lat.node_of[dm.second] == (int)c;
                if (ia != ib) { fprintf(stderr, "dimer %d-%d crosses a node boundary\n", dm.first, dm.second); return 2; }
                if (!ia) continue; int ka = lat.k_of((int)c, dm.first), kb = lat.k_of((int)c, dm.second);
                v = (local_create(nd, ka, 0) * local_create(nd, kb, 1) - local_create(nd, ka, 1) * local_create(nd, kb, 0)) * v / std::sqrt(2.0); }
            thrust::host_vector<uint64_t> nk; thrust::host_vector<cd> na;
            for (size_t i = 0; i < hk.size(); ++i) for (int b = 0; b < nd.d; ++b) if (v[b] != 0.0) { nk.push_back(hk[i] | ((uint64_t)b << nd.shift)); na.push_back(ha[i] * v[b]); }
            hk = nk; ha = na;
        }
        s.k = hk; s.a = ha; merge(s); scale(s, cd(1.0 / std::sqrt(norm2(s)), 0));
    }
    int every = getenv("DUMP_EVERY") ? atoi(getenv("DUMP_EVERY")) : 5; std::string pre = getenv("DUMP_PREFIX") ? getenv("DUMP_PREFIX") : "mp";
    int nsteps = (int)std::lround(T / dt); auto t0 = std::chrono::steady_clock::now();
    if (start < 0 || start >= nsteps) { fprintf(stderr, "START_STEP %d outside [0, %d)\n", start, nsteps); return 2; }
    printf("# mpgpu %dx%d U=%g K=%zu midcap=%zu T=%g dt=%g nodes=%zu init=%s n0=%zu\n", Lx, Ly, U, K, midcap, T, dt, lat.nodes.size(), init.c_str(), s.size());
    if (start > 0) printf("# resume at step %d, 1-Z2 %.6e\n", start, 1 - z2);
    fflush(stdout);
    char fn[512]; snprintf(fn, sizeof fn, "%s_s%04d.bin", pre.c_str(), start);
    if (start > 0 && std::ifstream(fn).good()) { fprintf(stderr, "%s exists; resume with a new DUMP_PREFIX (dumps are never overwritten)\n", fn); return 2; }
    dump(E, s, fn);                                         // on resume: equal to the dump read (gate M5)
    for (int st = start + 1; st <= nsteps; ++st) {
        double lost = E.step(s, dt, K, midcap); z2 *= 1.0 - lost;
        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("step %d t %.4f kept %zu lost %.6e 1-Z2 %.6e wall %.1f | applyH calls %.0f raw %.3g merged-per-chunk %.3g out %.3g | t_H %.1f (chunk %.1f acc %.1f) t_rdm %.1f t_rot %.1f\n",
               st, st * dt, s.size(), lost, 1 - z2, wall, E.prof.calls, E.prof.raw, E.prof.merged, E.prof.out, E.prof.t_H, E.prof.t_chunk, E.prof.t_acc, E.prof.t_rdm, E.prof.t_rot); if (E.rot_tau > 0) printf("  rot_dropped %.3e\n", E.rot_dropped);
        fflush(stdout); E.prof = Prof(); E.rot_dropped = 0;
        if (st % every == 0 || st == nsteps) { snprintf(fn, sizeof fn, "%s_s%04d.bin", pre.c_str(), st); dump(E, s, fn); }
    }
    return 0;
}
