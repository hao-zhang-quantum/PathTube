// Wilson-line tables (arXiv 2510.26845 v3, Eq. B20), shared by the dense projection (wilson_proj.cuh) and the site-basis sampler
// (wsample.cu) so that both measure exactly the same quantity. Host only.
// For distance M: every ordered site pair (i hole, j doublon) at Manhattan distance M on the open Lx x Ly grid; for each pair the
// nearest-neighbour edges of all shortest i -> j paths, each edge weighted by (number of shortest paths through it) / (number of
// shortest paths). Per site configuration: f = (1/N_pairs) sum_pairs [hole_i doublon_j] sum_edges w Sz_m Sz_n (0 if no pair),
// g = 1[N_pairs > 0]. exact_sector.cu builds the same tables with its own code, so the gates that compare the two test them.
// Arrays: pair k = (pi[k], pj[k]) owns the edges po[k] .. po[k]+pc[k]-1; edge e = (ea[e], eb[e]) with weight ew[e].
#pragma once
#include <vector>
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

struct WilsonTableHost { int M = 0, np = 0; std::vector<int> pi, pj, po, pc, ea, eb; std::vector<double> ew; };

static WilsonTableHost build_wilson_table(int Lx, int Ly, int M) {
    const int Ls = Lx * Ly; auto idx = [&](int x, int y) { return y * Lx + x; };
    WilsonTableHost t; t.M = M;
    for (int i = 0; i < Ls; ++i) for (int j = 0; j < Ls; ++j) {
        int xi = i % Lx, yi = i / Lx, xj = j % Lx, yj = j / Lx, nx = std::abs(xj - xi), ny = std::abs(yj - yi);
        if (nx + ny != M) continue; int sx = (xj > xi) - (xj < xi), sy = (yj > yi) - (yj < yi);
        std::vector<std::pair<int, int>> ek; std::vector<double> ewt; long npath = 0;
        for (unsigned mk = 0; mk < (1u << (nx + ny)); ++mk) if (__builtin_popcount(mk) == nx) ++npath;
        for (unsigned mk = 0; mk < (1u << (nx + ny)); ++mk) { if (__builtin_popcount(mk) != nx) continue; int x = xi, y = yi;
            for (int st = 0; st < nx + ny; ++st) { int u = idx(x, y); if ((mk >> st) & 1) x += sx; else y += sy; int w = idx(x, y);
                std::pair<int, int> key = {std::min(u, w), std::max(u, w)}; size_t q = 0; for (; q < ek.size(); ++q) if (ek[q] == key) break;
                if (q == ek.size()) { ek.push_back(key); ewt.push_back(0); } ewt[q] += 1.0 / npath; } }
        t.pi.push_back(i); t.pj.push_back(j); t.po.push_back((int)t.ea.size()); t.pc.push_back((int)ek.size());
        for (size_t q = 0; q < ek.size(); ++q) { t.ea.push_back(ek[q].first); t.eb.push_back(ek[q].second); t.ew.push_back(ewt[q]); } }
    t.np = (int)t.pi.size();
    return t;
}
