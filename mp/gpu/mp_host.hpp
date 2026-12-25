// CUDA plaquette engine, host side: nodes, node-local fermion operators, canonical eigensolver, operator tables in the
// co-moving node bases. A line-by-line port of the Python reference (mp/ref/mp_nodes.py, mp2_engine.py):
//  - node c: sites (lattice index y*Lx+x), local bare index b with site k of the node -> bits 2k (up), 2k+1 (dn), d = 4^n, key field of
//    2n bits at shift[c]; global fermion order = node-contiguous (node 0's local modes, then node 1's, ...).
//  - local creation operator carries the local Jordan-Wigner string over lower local bits; hop c+_a c_b between nodes ca, cb:
//    ca < cb: node ca gets C+_a P_ca, between nodes P_k, node cb gets C_b;  ca > cb: node cb gets P_cb C_b, node ca gets C+_a.
//  - basis of node c: per local block q (fixed n_up, n_dn) a |q| x |q| unitary W[c][q] (columns on the block's ascending local indices);
//    basis column j of block q carries the label bl[q][j] (the j-th local index) -- same label space as the bare local index.
#pragma once
#include <vector>
#include <map>
#include <complex>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <Eigen/Dense>
using cplx = std::complex<double>;
using MatC = Eigen::Matrix<cplx, Eigen::Dynamic, Eigen::Dynamic>;
using MatR = Eigen::MatrixXd;

static inline int popc(uint64_t v) { return __builtin_popcountll(v); }

struct Node {
    std::vector<int> sites; int n = 0, d = 0, bits = 0, shift = 0;
    std::map<std::pair<int, int>, std::vector<int>> blocks;     // (n_up, n_dn) -> ascending local indices
    std::vector<int> qid, pos;                                  // local index -> block number, position in block
    std::vector<std::pair<int, int>> qkeys;                     // block number -> (n_up, n_dn)
};

static MatR local_create(const Node &nd, int k, int spin) {
    MatR C = MatR::Zero(nd.d, nd.d); int mu = 2 * k + spin;
    for (int b = 0; b < nd.d; ++b) if (!((b >> mu) & 1)) C(b | (1 << mu), b) = (popc(b & ((1u << mu) - 1)) & 1) ? -1.0 : 1.0;
    return C;
}
static MatR local_parity(const Node &nd) { MatR P = MatR::Zero(nd.d, nd.d); for (int b = 0; b < nd.d; ++b) P(b, b) = (popc(b) & 1) ? -1.0 : 1.0; return P; }

struct Lattice {
    int Lx, Ly, Ls; std::vector<std::pair<int, int>> bonds; std::vector<Node> nodes; std::vector<int> node_of;
    Lattice(int lx, int ly, const std::vector<std::vector<int>> &part) : Lx(lx), Ly(ly), Ls(lx * ly) {
        auto id = [&](int x, int y) { return y * Lx + x; };
        for (int y = 0; y < Ly; ++y) for (int x = 0; x + 1 < Lx; ++x) bonds.push_back({id(x, y), id(x + 1, y)});
        for (int y = 0; y + 1 < Ly; ++y) for (int x = 0; x < Lx; ++x) bonds.push_back({id(x, y), id(x, y + 1)});
        node_of.assign(Ls, -1); int sh = 0;
        for (size_t c = 0; c < part.size(); ++c) {
            Node nd; nd.sites = part[c]; nd.n = (int)nd.sites.size(); nd.d = 1 << (2 * nd.n); nd.bits = 2 * nd.n; nd.shift = sh; sh += nd.bits;
            nd.qid.assign(nd.d, -1); nd.pos.assign(nd.d, -1);
            for (int b = 0; b < nd.d; ++b) { int nu = 0, ndn = 0; for (int k = 0; k < nd.n; ++k) { nu += (b >> (2 * k)) & 1; ndn += (b >> (2 * k + 1)) & 1; }
                                              nd.blocks[{nu, ndn}].push_back(b); }
            int q = 0; for (auto &kv : nd.blocks) { nd.qkeys.push_back(kv.first); for (size_t j = 0; j < kv.second.size(); ++j) { nd.qid[kv.second[j]] = q; nd.pos[kv.second[j]] = (int)j; } ++q; }
            for (int s : nd.sites) { if (node_of[s] >= 0) throw std::runtime_error("site in two nodes"); node_of[s] = (int)c; }
            nodes.push_back(nd);
        }
        for (int s = 0; s < Ls; ++s) if (node_of[s] < 0) throw std::runtime_error("nodes must partition the lattice");
        if (sh > 64) throw std::runtime_error("configuration key exceeds 64 bits");
    }
    int k_of(int c, int s) const { const auto &v = nodes[c].sites; return (int)(std::find(v.begin(), v.end(), s) - v.begin()); }
    MatR local_h(int c, double U, double t) const {          // intra-node hops + U n_up n_dn
        const Node &nd = nodes[c]; MatR h = MatR::Zero(nd.d, nd.d);
        for (auto &bd : bonds) if (node_of[bd.first] == c && node_of[bd.second] == c)
            for (int sp = 0; sp < 2; ++sp) { MatR ca = local_create(nd, k_of(c, bd.first), sp), cb = local_create(nd, k_of(c, bd.second), sp);
                                              h += -t * (ca * cb.transpose() + cb * ca.transpose()); }
        for (int b = 0; b < nd.d; ++b) { int dbl = 0; for (int k = 0; k < nd.n; ++k) dbl += ((b >> (2 * k)) & 1) & ((b >> (2 * k + 1)) & 1); h(b, b) += U * dbl; }
        return h;
    }
    struct Hop { int ca, cb; MatR Ma, Mb; std::vector<int> between; };
    std::vector<Hop> hops() const {                          // every inter-node c+_p c_q (both directions, both spins)
        std::vector<Hop> out;
        for (auto &bd : bonds) {
            int a = bd.first, b = bd.second; if (node_of[a] == node_of[b]) continue;
            for (auto pq : {std::make_pair(a, b), std::make_pair(b, a)}) for (int sp = 0; sp < 2; ++sp) {
                int p = pq.first, q = pq.second, ca = node_of[p], cb = node_of[q]; Hop h; h.ca = ca; h.cb = cb;
                MatR Cp = local_create(nodes[ca], k_of(ca, p), sp), Cq = local_create(nodes[cb], k_of(cb, q), sp).transpose();
                if (ca < cb) { h.Ma = Cp * local_parity(nodes[ca]); h.Mb = Cq; } else { h.Ma = Cp; h.Mb = local_parity(nodes[cb]) * Cq; }
                for (int k = std::min(ca, cb) + 1; k < std::max(ca, cb); ++k) h.between.push_back(k);
                out.push_back(h);
            }
        }
        return out;
    }
};

// eigh with a reproducible basis (mp_nodes.canonical_eigh): degenerate clusters rotated to diagonalize diag(sqrt(2..n+1)), then every
// column's largest component (first index within 1e-9 of the max) made real positive. Ascending eigenvalues.
static void canonical_eigh(const MatC &A, Eigen::VectorXd &e, MatC &V, double tol = 1e-9) {
    Eigen::SelfAdjointEigenSolver<MatC> es(A); e = es.eigenvalues(); V = es.eigenvectors(); int n = (int)e.size();
    double scale = 1.0; for (int i = 0; i < n; ++i) scale = std::max(scale, std::abs(e[i]));
    MatC gen = MatC::Zero(n, n); for (int i = 0; i < n; ++i) gen(i, i) = std::sqrt(double(i + 2));
    for (int i = 0; i < n;) {
        int j = i + 1; while (j < n && e[j] - e[j - 1] < tol * scale) ++j;
        if (j - i > 1) { MatC Vc = V.middleCols(i, j - i); Eigen::SelfAdjointEigenSolver<MatC> es2(Vc.adjoint() * gen * Vc); V.middleCols(i, j - i) = Vc * es2.eigenvectors(); }
        i = j;
    }
    for (int c = 0; c < n; ++c) {
        double mx = V.col(c).cwiseAbs().maxCoeff(); int k = 0; while (std::abs(V(k, c)) <= mx * (1 - 1e-9)) ++k;
        V.col(c) *= std::exp(cplx(0, -std::arg(V(k, c))));
    }
}

// column-sparse table of a d x d node operator in the node basis: column l (input label) -> up to kmax (output label, value)
struct Table { int d = 0, kmax = 1; std::vector<int64_t> rows; std::vector<cplx> vals; };
static Table make_table(const MatC &M, double tol = 1e-14) {
    Table t; t.d = (int)M.cols(); std::vector<std::vector<int>> nz(t.d);
    for (int l = 0; l < t.d; ++l) for (int r = 0; r < M.rows(); ++r) if (std::abs(M(r, l)) > tol) nz[l].push_back(r);
    for (auto &z : nz) t.kmax = std::max(t.kmax, (int)z.size());
    t.rows.assign((size_t)t.d * t.kmax, 0); t.vals.assign((size_t)t.d * t.kmax, cplx(0, 0));
    for (int l = 0; l < t.d; ++l) for (size_t i = 0; i < nz[l].size(); ++i) { t.rows[(size_t)l * t.kmax + i] = nz[l][i]; t.vals[(size_t)l * t.kmax + i] = M(nz[l][i], l); }
    return t;
}
// a bare-local operator of node c expressed in the node basis W (labels = local indices of the blocks)
static MatC to_basis(const Node &nd, const std::vector<MatC> &W, const MatR &M) {
    MatC out = MatC::Zero(nd.d, nd.d); int nq = (int)nd.qkeys.size();
    for (int qo = 0; qo < nq; ++qo) for (int qi = 0; qi < nq; ++qi) {
        const auto &io = nd.blocks.at(nd.qkeys[qo]), &ii = nd.blocks.at(nd.qkeys[qi]); MatC blk((int)io.size(), (int)ii.size()); bool any = false;
        for (size_t r = 0; r < io.size(); ++r) for (size_t c = 0; c < ii.size(); ++c) { blk(r, c) = M(io[r], ii[c]); any |= M(io[r], ii[c]) != 0.0; }
        if (!any) continue;
        MatC R = W[qo].adjoint() * blk * W[qi];
        for (size_t r = 0; r < io.size(); ++r) for (size_t c = 0; c < ii.size(); ++c) out(io[r], ii[c]) = R(r, c);
    }
    return out;
}
