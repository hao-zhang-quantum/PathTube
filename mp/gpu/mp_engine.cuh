// CUDA plaquette engine, the time step: MPEngine::step, the GPU version of MPEngine.step in mp/ref/mp2_engine.py. Called by mp_main.cu.
//  1. B1 = the previous step's B2 (first step: rdm bases of the initial state; B1_RECOMPUTE=1 recomputes every step), rebuild tables.
//  2. Taylor series of exp(-i H dt): each term = H(previous term) * (-i dt / k), cut to midcap (select_q); stop when |term| < tol |psi|.
//  3. B2 = rdm bases of the propagated state, rotate (dropping small entries if ROT_TAU > 0); keep the K largest (select_q); renormalize.
// Environment read here: MERGE_PARTS, ROT_TAU, B1_RECOMPUTE, and the diagnostics TABLE_DIAG, ONEMERGE, PROF_MEM, PROF_CALLS.
#pragma once
#include "mp_gpu.cuh"

#include <chrono>
static inline std::chrono::steady_clock::time_point clk() { cudaDeviceSynchronize(); return std::chrono::steady_clock::now(); }
static inline double sec(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
// MERGE_PARTS: hash partition of the key space for one Taylor term (splitmix64 mixes all bits; raw key bits would give uneven parts)
__host__ __device__ __forceinline__ unsigned part_of(uint64_t k, unsigned P) { k += 0x9E3779B97F4A7C15ull; k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBull; k ^= k >> 31; return (unsigned)(k % P); }
struct OutOfPartOrZero { unsigned P, p; __host__ __device__ bool operator()(const thrust::tuple<uint64_t, cd> &t) const {
    cd v = thrust::get<1>(t); return (v.real() == 0.0 && v.imag() == 0.0) || part_of(thrust::get<0>(t), P) != p; } };
struct Prof { double raw = 0, merged = 0, out = 0, calls = 0, t_chunk = 0, t_acc = 0, t_gen = 0, t_rdm = 0, t_rot = 0, t_H = 0; };
struct MPEngine {
    Prof prof;
    Lattice lat; double U, t; std::vector<std::vector<MatC>> W;       // W[c][q]
    std::vector<MatR> h0; std::vector<Lattice::Hop> hops;
    std::vector<DTable> one; struct Two { int ca, cb; DTable A, B; std::vector<int> bet; }; std::vector<Two> two;
    std::vector<thrust::device_vector<double>> par; std::vector<std::vector<double>> occ; std::vector<std::vector<MatC>> Vnew;
    cublasHandle_t cb; long chunk = 1 << 16; size_t cand_cap = (size_t)1 << 28; bool started = false, reuse_b1 = !getenv("B1_RECOMPUTE");
    MPEngine(const Lattice &L, double U_, double t_ = 1.0) : lat(L), U(U_), t(t_) {
        for (size_t c = 0; c < lat.nodes.size(); ++c) {
            const Node &nd = lat.nodes[c]; std::vector<MatC> w; for (auto &q : nd.qkeys) { int n = (int)nd.blocks.at(q).size(); w.push_back(MatC::Identity(n, n)); }
            W.push_back(w); h0.push_back(lat.local_h((int)c, U, t));
            thrust::host_vector<double> p(nd.d); for (int b = 0; b < nd.d; ++b) p[b] = (popc(b) & 1) ? -1.0 : 1.0; par.push_back(p);
        }
        hops = lat.hops(); cublasCreate(&cb);
    }
    void build_terms() {
        one.clear(); two.clear();
        for (size_t c = 0; c < lat.nodes.size(); ++c) one.push_back(upload(make_table(to_basis(lat.nodes[c], W[c], h0[c]))));
        for (auto &h : hops) { Two w; w.ca = h.ca; w.cb = h.cb; w.bet = h.between;
            w.A = upload(make_table(to_basis(lat.nodes[h.ca], W[h.ca], h.Ma))); w.B = upload(make_table(to_basis(lat.nodes[h.cb], W[h.cb], h.Mb))); two.push_back(std::move(w)); }
        if (getenv("TABLE_DIAG")) { fprintf(stderr, "[tables] one kmax:"); for (auto &o : one) fprintf(stderr, " %d", o.kmax);
            fprintf(stderr, " | two kA x kB:"); for (auto &w : two) fprintf(stderr, " %dx%d", w.A.kmax, w.B.kmax); fprintf(stderr, "\n"); }
    }
    // H |s>, chunked over input configurations; per chunk: all terms -> drop zeros -> merge; accumulated with a final merge
    DS applyH(const DS &s, unsigned P = 1, unsigned p = 0) {
        DS acc; size_t per = 0; std::vector<DS> parts; auto g0 = clk();
        for (auto &o : one) per += o.kmax; for (auto &w : two) per += (size_t)w.A.kmax * w.B.kmax;
        long ch = std::max(1L, std::min(chunk, (long)(cand_cap / std::max<size_t>(per, 1))));
        for (long s0 = 0; s0 < (long)s.size(); s0 += ch) {
            long n = std::min(ch, (long)s.size() - s0); DS out; out.k.resize((size_t)n * per); out.a.resize((size_t)n * per); size_t off = 0;
            const uint64_t *pk = thrust::raw_pointer_cast(s.k.data()) + s0; const cd *pa = thrust::raw_pointer_cast(s.a.data()) + s0;
            for (size_t c = 0; c < one.size(); ++c) { const Node &nd = lat.nodes[c]; long m = n * one[c].kmax;
                k_one<<<nblk(m), 256>>>(pk, pa, n, nd.shift, nd.bits, thrust::raw_pointer_cast(one[c].rows.data()), thrust::raw_pointer_cast(one[c].vals.data()),
                                         one[c].kmax, thrust::raw_pointer_cast(out.k.data()) + off, thrust::raw_pointer_cast(out.a.data()) + off); off += m; }
            for (auto &w : two) { TwoArgs g; const Node &na = lat.nodes[w.ca], &nb = lat.nodes[w.cb];
                g.sha = na.shift; g.ba = na.bits; g.shb = nb.shift; g.bb = nb.bits; g.ka = w.A.kmax; g.kb = w.B.kmax; g.t = t;
                g.ra = thrust::raw_pointer_cast(w.A.rows.data()); g.va = thrust::raw_pointer_cast(w.A.vals.data());
                g.rb = thrust::raw_pointer_cast(w.B.rows.data()); g.vb = thrust::raw_pointer_cast(w.B.vals.data()); g.nbet = (int)w.bet.size();
                if (g.nbet > 16) { fprintf(stderr, "more than 16 nodes between\n"); exit(6); }
                for (int j = 0; j < g.nbet; ++j) { g.shbet[j] = lat.nodes[w.bet[j]].shift; g.bbet[j] = lat.nodes[w.bet[j]].bits; g.pbet[j] = thrust::raw_pointer_cast(par[w.bet[j]].data()); }
                long m = n * (long)g.ka * g.kb;
                k_two<<<nblk(m), 256>>>(pk, pa, n, g, thrust::raw_pointer_cast(out.k.data()) + off, thrust::raw_pointer_cast(out.a.data()) + off); off += m; }
            CUCHK(cudaGetLastError()); size_t raw = out.size(); auto c0 = clk();
            if (P > 1) { auto b_ = thrust::make_zip_iterator(thrust::make_tuple(out.k.begin(), out.a.begin()));
                size_t n2 = thrust::remove_if(b_, b_ + out.size(), OutOfPartOrZero{P, p}) - b_; out.k.resize(n2); out.a.resize(n2); }
            else drop_zeros(out);
            merge(out); auto c1 = clk();
            prof.raw += raw; prof.merged += out.size(); prof.t_chunk += sec(c0, c1);
            if (getenv("ONEMERGE")) parts.push_back(std::move(out)); else { append(acc, out); merge(acc); prof.t_acc += sec(c1, clk()); }
            if (getenv("PROF_MEM")) { size_t fr_, tot_; cudaMemGetInfo(&fr_, &tot_); fprintf(stderr, "[mem] part %u/%u chunk %ld/%zu raw %zu merged %zu acc %zu free %.1f/%.1f GB\n",
                                       p, P, s0 / ch, (s.size() + ch - 1) / ch, raw, out.size(), acc.size(), fr_ / 1e9, tot_ / 1e9); }
        }
        if (!parts.empty()) { auto c1 = clk(); for (auto &p : parts) append(acc, p); merge(acc); prof.t_acc += sec(c1, clk()); }
        prof.out += acc.size(); prof.calls += 1;
        if (getenv("PROF_CALLS")) fprintf(stderr, "[applyH] n_in %zu per %zu chunk %ld out %zu\n", s.size(), per, ch, acc.size());
        return acc;
    }
    // One Taylor term: f * H|s>, cut to midcap (select_q). MERGE_PARTS = P > 1 splits the key space into P hash parts, sweeps all chunks once
    // per part, keeps each part's midcap + slack largest, and selects midcap from their union: the same set as the unpartitioned cut, since
    // every globally kept entry ranks within its part's midcap up to quantization near-ties (select_q quantizes relative to the set's max);
    // the slack covers those, and the run stops if a part's slack is used up. The accumulator (1.4e9 entries for 5x5 K = 3e5, out of GPU
    // memory) shrinks by P, and so does its per-chunk re-merge, the dominant cost; candidate generation is repeated P times.
    unsigned merge_parts = getenv("MERGE_PARTS") ? (unsigned)std::max(1, atoi(getenv("MERGE_PARTS"))) : 1u;
    DS term_cut(const DS &s, cd f, size_t midcap) {
        if (merge_parts <= 1 || midcap == 0) { DS t = applyH(s); scale(t, f); if (midcap) select_q(t, midcap); return t; }
        const unsigned P = merge_parts; const size_t keep = midcap + midcap / 100 + 4096; DS uni; std::vector<double> amin(P, -1.0);
        for (unsigned p = 0; p < P; ++p) { DS t = applyH(s, P, p); scale(t, f); size_t full = t.size(); select_q(t, keep);
            if (t.size() < full) amin[p] = thrust::transform_reduce(t.a.begin(), t.a.end(), AbsOp(), 1e300, thrust::minimum<double>());   // truncated part
            append(uni, t); }
        merge(uni); select_q(uni, midcap);                         // parts are disjoint: merge only sorts by key (select_q breaks ties by key order)
        // slack check: every entry a truncated part dropped is <= its smallest kept |a|; that must quantize, on the
        // global scale (uni holds the global max), strictly below the global cut, else a dropped entry could share the cut's bucket
        if (uni.size() > 0) { double M = thrust::transform_reduce(uni.a.begin(), uni.a.end(), AbsOp(), 0.0, thrust::maximum<double>());
            double acut = thrust::transform_reduce(uni.a.begin(), uni.a.end(), AbsOp(), 1e300, thrust::minimum<double>()); double inv = M > 0 ? 1e12 / M : 0.0;
            // acut = 0: the cut runs through exact zeros (cancelled candidates), which do not change the state; which zeros are kept is moot
            for (unsigned p = 0; p < P; ++p) if (acut > 0 && amin[p] >= 0 && !(rint(amin[p] * inv) < rint(acut * inv))) {
                fprintf(stderr, "MERGE_PARTS: slack of part %u used up (kept min %.17g, global cut %.17g)\n", p, amin[p], acut); exit(10); } }
        return uni;
    }
    // node rdms (per block, in current-basis coordinates) -> rotations R = W^dag V_bare (descending), V_bare from canonical_eigh of W rho W^dag
    std::vector<std::vector<MatC>> rdm_rotations(const DS &s) {
        std::vector<std::vector<MatC>> Rs; occ.assign(lat.nodes.size(), {}); Vnew = W;     // empty blocks keep their basis
        thrust::host_vector<uint64_t> hk = s.k; thrust::host_vector<cd> ha = s.a;    // host pass
        for (size_t c = 0; c < lat.nodes.size(); ++c) {
            const Node &nd = lat.nodes[c]; uint64_t m = ((1ull << nd.bits) - 1) << nd.shift; std::vector<MatC> Rc; std::vector<double> oc;
            std::vector<std::vector<std::pair<uint64_t, std::pair<int, cd>>>> byq(nd.qkeys.size());
            for (size_t i = 0; i < hk.size(); ++i) { int l = (int)((hk[i] >> nd.shift) & ((1ull << nd.bits) - 1)); byq[nd.qid[l]].push_back({hk[i] & ~m, {nd.pos[l], cplx(ha[i].real(), ha[i].imag())}}); }
            for (size_t q = 0; q < nd.qkeys.size(); ++q) {
                int nq = (int)nd.blocks.at(nd.qkeys[q]).size(); auto &v = byq[q];
                if (v.empty()) { Rc.push_back(MatC::Identity(nq, nq)); for (int j = 0; j < nq; ++j) oc.push_back(0.0); continue; }
                std::stable_sort(v.begin(), v.end(), [](auto &x, auto &y) { return x.first < y.first; });
                MatC rho = MatC::Zero(nq, nq); size_t i = 0;
                while (i < v.size()) { size_t j = i; Eigen::VectorXcd x = Eigen::VectorXcd::Zero(nq);
                    while (j < v.size() && v[j].first == v[i].first) { x[v[j].second.first] = v[j].second.second; ++j; }
                    rho += x * x.adjoint(); i = j; }                         // rho[j, j'] = sum_rest x_j conj(x_j')  (= X^T conj(X))
                MatC rb = W[c][q] * rho * W[c][q].adjoint(); Eigen::VectorXd e; MatC Vb; canonical_eigh(rb, e, Vb);
                MatC Vd = Vb.rowwise().reverse(); Rc.push_back(W[c][q].adjoint() * Vd); Vnew[c][q] = Vd; for (int j = nq - 1; j >= 0; --j) oc.push_back(e[j]);
            }
            Rs.push_back(Rc); occ[c] = oc;
        }
        return Rs;
    }
    // ROT_TAU: after each node's rotation drop entries with |a| < eta, eta = ROT_TAU x (K-th largest |a| before the rotation).
    // A dense block rotation spreads every configuration over <= 36 labels per plaquette, multiplicatively over the nodes (K = 1e5:
    // ~3e9 entries after the second node, out of GPU memory). Default 0 = exact rotation (the regression gates).
    double rot_tau = getenv("ROT_TAU") ? atof(getenv("ROT_TAU")) : 0.0; double rot_dropped = 0;
    static double kth_abs(const DS &s, size_t K) {
        if (s.size() == 0) return 0; thrust::device_vector<double> m(s.size()); thrust::transform(s.a.begin(), s.a.end(), m.begin(), AbsOp());
        thrust::sort(m.begin(), m.end(), thrust::greater<double>()); return m[std::min(K, s.size()) - 1];
    }
    struct Below { double e; __host__ __device__ bool operator()(const thrust::tuple<uint64_t, cd> &t) const { return thrust::abs(thrust::get<1>(t)) < e; } };
    void rotate(DS &s, const std::vector<std::vector<MatC>> &Rs, double eta = 0) {     // new coefficients R^dag c per node; W <- W R
        for (size_t c = 0; c < lat.nodes.size(); ++c) {
            const Node &nd = lat.nodes[c]; MatC Rf = MatC::Zero(nd.d, nd.d);
            for (size_t q = 0; q < nd.qkeys.size(); ++q) { auto &idx = nd.blocks.at(nd.qkeys[q]);
                for (size_t r = 0; r < idx.size(); ++r) for (size_t cc = 0; cc < idx.size(); ++cc) Rf(idx[r], idx[cc]) = std::conj(Rs[c][q](cc, r)); }   // (R^dag)
            DTable T = upload(make_table(Rf)); long n = (long)s.size(), m = n * T.kmax; DS o; o.k.resize(m); o.a.resize(m);
            k_one<<<nblk(m), 256>>>(thrust::raw_pointer_cast(s.k.data()), thrust::raw_pointer_cast(s.a.data()), n, nd.shift, nd.bits,
                                     thrust::raw_pointer_cast(T.rows.data()), thrust::raw_pointer_cast(T.vals.data()), T.kmax,
                                     thrust::raw_pointer_cast(o.k.data()), thrust::raw_pointer_cast(o.a.data()));
            CUCHK(cudaGetLastError()); drop_zeros(o); merge(o);
            if (eta > 0) { double before = norm2(o); auto b_ = thrust::make_zip_iterator(thrust::make_tuple(o.k.begin(), o.a.begin()));
                size_t n2 = thrust::remove_if(b_, b_ + o.size(), Below{eta}) - b_; o.k.resize(n2); o.a.resize(n2); rot_dropped += before - norm2(o); }
            s.k.swap(o.k); s.a.swap(o.a);
            // set the new basis to the eigensolver's (exactly unitary) V, not W R: accumulating W <- W R lets rounding make W
            // non-unitary, R = W^dag V then amplifies the norm and the run diverges exponentially (4x4 K = 2e4 from t ~ 0.8).
            for (size_t q = 0; q < nd.qkeys.size(); ++q) W[c][q] = Vnew[c][q];
        }
    }
    double unitarity() const {                                  // max |W^dag W - 1| over nodes and blocks (runtime check)
        double m = 0; for (auto &wc : W) for (auto &w : wc) m = std::max(m, (w.adjoint() * w - MatC::Identity(w.cols(), w.cols())).cwiseAbs().maxCoeff()); return m;
    }
    double step(DS &s, double dt, size_t K, size_t midcap, double tol = 1e-13) {
        // B1: on the first step the rdm basis of the initial state; afterwards the previous step's B2, the frame in which the state was
        // cut (re-diagonalizing at the step start rotates a K-sparse state into ~K x 36^nodes configurations -- 1900x at K = 2000)
        if (!started || !reuse_b1) { auto r0 = clk(); auto R1 = rdm_rotations(s); auto r1 = clk(); rotate(s, R1); prof.t_rdm += sec(r0, r1); prof.t_rot += sec(r1, clk()); }
        started = true; build_terms();
        double nin = norm2(s); DS acc = s, term = s;
        for (int k = 1; k < 80; ++k) {
            auto h0_ = clk(); term = term_cut(term, cd(0, -dt / k), midcap); prof.t_H += sec(h0_, clk());
            append(acc, term);
            if (std::sqrt(norm2(term)) < tol * std::sqrt(nin)) break;
            if (k == 79) { fprintf(stderr, "Taylor did not converge\n"); exit(7); }
        }
        merge(acc); double n0 = norm2(acc);
        auto r3 = clk(); auto R2 = rdm_rotations(acc); auto r4 = clk(); rotate(acc, R2, rot_tau > 0 ? rot_tau * kth_abs(acc, K) : 0.0);
        prof.t_rdm += sec(r3, r4); prof.t_rot += sec(r4, clk());   // B2
        select_q(acc, K); double n1 = norm2(acc); scale(acc, cd(1.0 / std::sqrt(n1), 0)); s.k.swap(acc.k); s.a.swap(acc.a);
        double u = unitarity(); if (u > 1e-10) { fprintf(stderr, "node basis not unitary: max|W^dag W - 1| = %.2e\n", u); exit(8); }
        if (n1 > n0 * (1 + 1e-10)) { fprintf(stderr, "norm grew in the cut: n1/n0 = %.15f\n", n1 / n0); exit(9); }
        return 1.0 - n1 / n0;
    }
};
