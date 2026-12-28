// Run a protocol (protocol.cuh): lockstep branches, one shared frame, one shared kept set, the selection rule of select_bfam.cuh.
//   pass 0   probability channel only (w = 0): keep the M largest sum_b |A_b,a|^2 after every time step; record each step's frame
//            change (IPRec, shared by the branches) and the frame at every operator stage
//   backward chi_b(end) = d R / d A_b* = conj(c_b) O Psi (O = 1 for the norm readout), carried back along branch b's own string:
//            operator stages by op^dagger in the recorded frame, time steps by ip_step_adjoint, amplitude-truncated to SEL_CHIM x M
//   pass 1   replay the recorded frames, keep the M largest s_a = P_a/sum P + w Q_a/sum Q (trim_common_gpu), w = SEL_W
// The backward sweep and pass 1 run only with SEL_W > 0. The shared frame is the natural-orbital frame of the summed one-body density
// of the branches. The steps are always interaction-picture steps; DROPTOL_AUTO, RALIGN_TOL, GCAP and CKPT do not act on this path.
// Readouts: R_amp (pass 0) and R_sel (pass 1) are norms or expectation values of the truncated branches with their raw amplitudes.
// In the renormalized readouts R_amp_n, R_sel_n every branch b is divided by z_b^(1/2), z_b = product over the time steps of
// (squared norm after the step's truncations / before the step), i.e. the weight that truncation alone removed; the local operators
// are not unitary and their norm change is physics, kept. Without truncation z_b = 1 and R_n = R.
// YOSHIDA=1: 4th-order splitting (three Strang substeps per step, midcap trims between them, one selection per step; the backward
// sweep undoes the substeps with their recorded frames).
// Output per scan time: "proto k t R_amp R_sel" and "renorm k t R_amp_n R_sel_n" (R_sel, R_sel_n are nan without SEL_W); the results
// file has all four in one "proto" row.
#pragma once

struct ProtoCtx {
    int L = 0, Ls = 0, loc_iters = 200; const HMat *tsite = nullptr; const std::vector<IPair> *ipairs = nullptr;
    std::vector<int> occtype; size_t midcap = 0, M = 0; double dt = 0, w = 0, chim = 1; DState psi0; HMat C0;
    bool gate_nochi = false;                                       // SEL_GATE=nochi: pass 1 without chi (replay gate)
};

// Diagnostic switches: FRAME_FREEZE=1 skips the natural-orbital realignment (G = 0, the frame only follows the one-body
// propagation); PROTO_NORMDBG=1 prints every step's norm before / after realignment and trim; PROTO_KONLY=k runs the scan point k
// only. PROTO_ADJCHECK=1 (gates G21, G32): at every stage boundary print sum_b Re<chi_b|A_b>, which equals the readout R of pass 0
// when nothing is truncated (M above the sector dimension).
static bool frame_freeze() { static int v = getenv("FRAME_FREEZE") ? atoi(getenv("FRAME_FREEZE")) : 0; return v != 0; }
static bool adjcheck() { static int v = getenv("PROTO_ADJCHECK") ? atoi(getenv("PROTO_ADJCHECK")) : 0; return v != 0; }
static bool proto_yoshida() { static int v = getenv("YOSHIDA") ? atoi(getenv("YOSHIDA")) : 0; return v != 0; }
static bool normdbg() { static int v = getenv("PROTO_NORMDBG") ? atoi(getenv("PROTO_NORMDBG")) : 0; return v != 0; }

struct ProtoRun {
    const Protocol &P; const ProtoCtx &X; int k;
    std::vector<IPRec> recs; std::vector<HMat> Cops; std::vector<std::vector<HState>> chis; std::vector<DState> chi_end;
    std::vector<std::vector<HState>> stageA; double R0 = 0;      // PROTO_ADJCHECK: pass-0 branch states at each stage boundary
    double Rn = NAN;                                               // readout of the renormalized branches of the last pass
    ProtoRun(const Protocol &P_, const ProtoCtx &X_, int k_) : P(P_), X(X_), k(k_) {}

    std::pair<int, int> steps(int s) const {                       // (sign, number of dt steps) of evolution s at scan step k
        double dur = P.evo[s].first * k * X.dt + P.evo[s].second; int n = (int)std::lround(std::abs(dur) / X.dt);
        if (std::abs(std::abs(dur) / X.dt - n) > 1e-6) {                // no silent rounding of a duration to whole steps
            fprintf(stderr, "protocol: evolution %d lasts %.10g, not a whole number of dt = %g steps\n", s, dur, X.dt); exit(2); }
        return {dur < 0 ? -1 : 1, n};
    }
    int total_steps() const { int g = 0; for (size_t s = 0; s < P.evo.size(); ++s) g += steps((int)s).second; return g; }

    double forward(int pass) {
        const int nb = (int)P.br.size(), L = X.L; const bool sel = pass > 0;
        if (pass == 0) { recs.assign(total_steps(), IPRec()); Cops.assign(P.evo.size() + 1, HMat()); }
        std::vector<DState> A(nb); for (auto &a : A) dappend(a, X.psi0);
        HMat C = X.C0; int g = 0; std::vector<double> zb(nb, 1.0); StepGuard guard(false, nb);     // per branch: product over steps of norm2 after / before
        for (size_t s = 0; s <= P.evo.size(); ++s) {
            if (pass == 0) Cops[s] = C;
            if (pass == 0 && adjcheck()) { if (stageA.empty()) stageA.assign(P.evo.size() + 1, std::vector<HState>(nb));
                                           for (int b = 0; b < nb; ++b) stageA[s][b] = to_host(A[b]); }
            for (int b = 0; b < nb; ++b) for (const LocalOp &op : P.ops_before[s][b]) A[b] = apply_local(op, A[b], C, L);
            if (s == P.evo.size()) break;
            auto [sg, n] = steps((int)s);
            for (int j = 0; j < n; ++j, ++g) {
                IPRec *rec = sel ? nullptr : &recs[g]; HMat Cprop;
                std::vector<double> nbef(nb); for (int b = 0; b < nb; ++b) nbef[b] = gpu_norm2(A[b]);
                for (int b = 0; b < nb; ++b) { HMat Cb = C; ip_propagate(A[b], Cb, *X.tsite, *X.ipairs, L, sg * X.dt, proto_yoshida(), X.midcap,
                                                                         b == 0 ? rec : nullptr); Cprop = Cb; }
                HMat G, Cn;
                if (sel) { G = recs[g].G; Cn = recs[g].Cn; }
                else if (frame_freeze()) { G.assign((size_t)L * L, chost(0, 0)); Cn = Cprop; rec->G = G; rec->Cn = Cn; }   // diagnostic
                else { std::vector<chost> gs((size_t)L * L, chost(0, 0)); double n2 = 0;
                       for (int b = 0; b < nb; ++b) { std::vector<chost> gb = rdm1_gpu(A[b], L); for (size_t i = 0; i < gs.size(); ++i) gs[i] += gb[i];
                                                      n2 += gpu_norm2(A[b]); }
                       ip_frame(gs, n2, Cprop, L, X.Ls, X.occtype, X.loc_iters, G, Cn); rec->G = G; rec->Cn = Cn; }
                // Realignment guard (the rule of ip_step on the protocol path): the realignment only changes the
                // representation, so a change of the summed branch norm by more than 5% is a frame jump; pass 0 then keeps the
                // frame (G = 0, Cn = Cprop), records that, and pass 1 / the backward sweep replay it. Counted in g_ip_rejected.
                double nb0 = 0, nb1 = 0, nb2 = 0; const bool dbg = normdbg(); std::vector<DState> keep;
                if (!sel) { keep.resize(nb); for (int b = 0; b < nb; ++b) { keep[b].d = A[b].d; keep[b].a = A[b].a; } }
                if (!sel || dbg) for (int b = 0; b < nb; ++b) nb0 += gpu_norm2(A[b]);
                for (int b = 0; b < nb; ++b) ip_realign(A[b], G, L, X.midcap);
                if (!sel || dbg) for (int b = 0; b < nb; ++b) nb1 += gpu_norm2(A[b]);
                if (!sel && std::abs(nb1 - nb0) > 0.05 * nb0) {
                    for (int b = 0; b < nb; ++b) { A[b].d = keep[b].d; A[b].a = keep[b].a; }
                    G.assign((size_t)L * L, chost(0, 0)); Cn = Cprop; rec->G = G; rec->Cn = Cn; ++g_ip_rejected; nb1 = nb0; }
                C = Cn;
                if (!sel) trim_common_gpu(A, nullptr, 0.0, X.M);
                else if (X.gate_nochi) trim_common_gpu(A, nullptr, X.w, X.M);   // gate: replay + same score as pass 0 -> bit-identical
                else { std::vector<DState> cv(nb); for (int b = 0; b < nb; ++b) cv[b] = to_dev(chis[b][g]); trim_common_gpu(A, &cv, X.w, X.M); }
                for (int b = 0; b < nb; ++b) if (nbef[b] > 0) { zb[b] *= gpu_norm2(A[b]) / nbef[b]; guard.norm(g, zb[b], b); }
                if (dbg) { for (int b = 0; b < nb; ++b) nb2 += gpu_norm2(A[b]);
                           double gmax = 0; for (auto &x : G) gmax = std::max(gmax, std::abs(x));
                           fprintf(stderr, "  normdbg pass %d stage %zu step %d: norm2 %.10f -realign-> %.10f -trim-> %.10f  max|G| %.3e\n",
                                   pass, s, j, nb0, nb1, nb2, gmax); }
            }
        }
        DState Psi; for (int b = 0; b < nb; ++b) { DState t; dappend(t, A[b]); gpu_scale_c(t, cdev(P.br[b].coef.real(), P.br[b].coef.imag())); dappend(Psi, t); }
        gpu_sort_reduce(Psi);
        DState OPsi; double R;
        if (P.expect) { OPsi = apply_local(P.O, Psi, C, L); R = overlap_gpu(Psi, OPsi).real(); } else R = gpu_norm2(Psi);
        if (pass == 0) R0 = R;
        { DState Pn; for (int b = 0; b < nb; ++b) { DState t; dappend(t, A[b]); chost cb = P.br[b].coef / std::sqrt(zb[b]);
                                                     gpu_scale_c(t, cdev(cb.real(), cb.imag())); dappend(Pn, t); }
          gpu_sort_reduce(Pn); if (P.expect) { DState OPn = apply_local(P.O, Pn, C, L); Rn = overlap_gpu(Pn, OPn).real(); } else Rn = gpu_norm2(Pn); }
        if (pass == 0) { chi_end.assign(nb, DState());
            for (int b = 0; b < nb; ++b) { dappend(chi_end[b], P.expect ? OPsi : Psi); chost c = std::conj(P.br[b].coef); gpu_scale_c(chi_end[b], cdev(c.real(), c.imag())); } }
        return R;
    }

    std::vector<double> adjsum;
    void backward() {
        const int nb = (int)P.br.size(), L = X.L; const int G = total_steps(); chis.assign(nb, std::vector<HState>(G));
        for (int b = 0; b < nb; ++b) {
            DState chi; dappend(chi, chi_end[b]); int g = G;
            for (int s = (int)P.evo.size(); s >= 0; --s) {
                const auto &ops = P.ops_before[s][b];
                for (int i = (int)ops.size() - 1; i >= 0; --i) chi = apply_local(ops[i], chi, Cops[s], L, true);
                if (adjcheck()) { if (adjsum.empty()) adjsum.assign(P.evo.size() + 1, 0.0);
                                  adjsum[s] += overlap_gpu(chi, to_dev(stageA[s][b])).real(); }
                if (s == 0) break;
                auto [sg, n] = steps(s - 1);
                for (int j = n - 1; j >= 0; --j) { --g; chis[b][g] = to_host(chi);
                    ip_step_adjoint(chi, recs[g], *X.ipairs, L, sg * X.dt, X.midcap); trim_amp_gpu(chi, (size_t)(X.chim * (double)X.M)); }
            }
        }
        if (adjcheck()) for (size_t s = 0; s < adjsum.size(); ++s)
            fprintf(stderr, "  adjcheck k=%d stage %zu: sum_b Re<chi_b|A_b> = %.15f  R = %.15f  diff %.2e\n", k, s, adjsum[s], R0, adjsum[s] - R0);
    }
};

// scan: k = stride, 2 stride, ..., nstep (and nstep), one protocol run per k (each E(t) item = k steps of dt)
static int run_protocol(const Protocol &P, const ProtoCtx &X, int nstep, int stride) {
    printf("# protocol: %s\n# branches %zu, readout %s, M=%zu midcap=%zu dt=%g, selection w=%g (SEL_W; 0 = probability channel only)\n",
           P.spec.c_str(), P.br.size(), P.expect ? ("expect " + P.O.text).c_str() : "norm", X.M, X.midcap, X.dt, X.w);
    g_res.comment("protocol " + P.spec);                           // the full operator string (preset sites included)
    std::vector<int> grid; for (int k = stride; k <= nstep; k += stride) grid.push_back(k);
    if (grid.empty() || grid.back() != nstep) grid.push_back(nstep);
    if (const char *ko = getenv("PROTO_KONLY")) grid = {atoi(ko)};
    if (X.w > 0) { ProtoRun R(P, X, grid.back());                 // the backward sweep stores chi of every step on the host
        host_mem_check("protocol two-pass", (double)P.br.size() * R.total_steps() * X.chim * (double)X.M); }
    for (int k : grid) {
        ProtoRun R(P, X, k); double ra = R.forward(0), rs = NAN, ran = R.Rn, rsn = NAN;
        if (X.w > 0) { R.backward(); rs = R.forward(1); rsn = R.Rn; }
        printf("  proto k=%4d t=%.4f R_amp=%.10f R_sel=%.10f\n", k, k * X.dt, ra, rs);
        printf("  renorm k=%4d t=%.4f R_amp_n=%.10f R_sel_n=%.10f\n", k, k * X.dt, ran, rsn); fflush(stdout);
        g_res.row("proto", {{"t", k * X.dt}, {"R_amp", ra}, {"R_sel", rs}, {"R_amp_n", ran}, {"R_sel_n", rsn}}, {{"k", k}, {"rejected_cum", g_ip_rejected}});
    }
    fprintf(stderr, "[frame] realignments rejected by the norm guard: %ld\n", g_ip_rejected);
    return 0;
}
