// Per-step guard. Z2 = product over steps of the squared norm that survives the step, the state being rescaled to 1 in between: trims only
// remove weight, so Z2 can rise only by rounding and by what the capped expansions fail to conserve. The run stops (exit 4, "guard" row in
// the results file) when Z2 > 1 + tol, when Z2 > (1 + rise) x its running minimum, or when a measured double occupancy leaves [0, 1].
//   IPSTEP=1:   tol 1e-5 (98 production runs: Z2 - 1 <= 2.4e-7; a corrupted trim gave 1.4e-4 at its first step), 1e-3 with AMP32 amplitudes;
//               rise 3e-3 (the same runs: <= 1.0e-4; ip_step.cuh quotes up to 2.5e-3 per step for a capped realignment)
//   otherwise:  tol and rise 1e-2 (a truncated Taylor step is not unitary: Z2 - 1 up to 3e-3 in healthy runs); same for the protocol branches
// Z2_TOL and Z2_RISE override both; STEPGUARD=0 prints the first violation of each kind and continues.
#pragma once
struct StepGuard {
    int mode = 1; double tol, rise; std::vector<double> zmin; bool said[3] = {false, false, false};
    StepGuard(bool strict, int nb = 1) : tol(!strict ? 1e-2 : sizeof(areal) == 4 ? 1e-3 : 1e-5), rise(strict ? 3e-3 : 1e-2), zmin(nb, 1.0) {
        if (getenv("STEPGUARD")) mode = atoi(getenv("STEPGUARD")); if (getenv("Z2_TOL")) tol = atof(getenv("Z2_TOL")); if (getenv("Z2_RISE")) rise = atof(getenv("Z2_RISE")); }
    void reset() { std::fill(zmin.begin(), zmin.end(), 1.0); }
    void fail(int kind, long step, const char *what, double v, double lim) {
        if (!mode && said[kind]) return; said[kind] = true;
        fprintf(stderr, "[guard] step %ld: %s = %.12g beyond %.12g%s\n", step, what, v, lim, mode ? ", stopping (exit 4)" : " (STEPGUARD=0: continuing)");
        g_res.row("guard", {{"value", v}, {"limit", lim}}, {{"kind", kind}, {"step", step}});
        if (mode) { g_res.close(); fflush(stdout); exit(4); } }
    void norm(long step, double Z2, int b = 0) {
        if (!(Z2 <= 1.0 + tol)) fail(0, step, "Z2 (cumulative surviving norm)", Z2, 1.0 + tol);
        else if (!(Z2 <= zmin[b] * (1.0 + rise))) fail(1, step, "Z2 above its running minimum", Z2, zmin[b] * (1.0 + rise));
        zmin[b] = std::min(zmin[b], Z2); }
    void density(long step, double nd) { if (!(nd >= -1e-6 && nd <= 1.0 + 1e-6)) fail(2, step, "double occupancy per site", nd, nd < 0 ? 0.0 : 1.0); }
};
