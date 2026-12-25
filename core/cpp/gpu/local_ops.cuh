// Local operators for protocol strings (protocol.cuh): parser and application to a determinant list in a moving frame.
// An operator token is  [coef]Name@site  and a product is tokens joined by '*' (rightmost acts first, as in the written product).
// Each factor is one of
//   one-body   O = sum_{xy} O_xy b+_x b_y in the site spin-orbital basis (x = spin*Ls + site); in the frame C it acts as the
//              orbital-basis matrix C^dagger O C (conj_T_C), applied exactly by apply_onebody_gpu
//   two-body   on-site pair n_{i up} n_{i dn} (doublon), applied by the rank-1 chain of applyObs_2body_gpu
// Supported names (number conserving, spin-block diagonal; the moving frame stays spin-block diagonal): Sz, N, Nup, Ndn, D, Id.
// Adding a name = one entry in make_factor (one-body: fill the site matrix; anything else: a new Kind and its apply branch).
#pragma once
#include <string>

struct LocalFactor {
    enum Kind { ONEBODY, DOUBLON, IDENTITY } kind = IDENTITY;
    int site = -1; HMat O;                                         // ONEBODY: L x L site-basis matrix
    std::string name;
};
struct LocalOp {                                                   // coef * f[0] * f[1] * ... (f.back() acts first)
    chost coef = chost(1, 0); std::vector<LocalFactor> f; std::string text;
};

static LocalFactor make_factor(const std::string &name, int site, int Ls) {
    const int L = 2 * Ls; LocalFactor F; F.name = name; F.site = site;
    if (name == "Id") { F.kind = LocalFactor::IDENTITY; return F; }
    if (site < 0 || site >= Ls) { fprintf(stderr, "local op %s@%d: site out of range (Ls=%d)\n", name.c_str(), site, Ls); exit(2); }
    auto one = [&](double up, double dn) { F.kind = LocalFactor::ONEBODY; F.O.assign((size_t)L * L, chost(0, 0));
        F.O[(size_t)site * L + site] = up; F.O[(size_t)(Ls + site) * L + Ls + site] = dn; };
    if (name == "Sz") one(0.5, -0.5);
    else if (name == "N") one(1, 1);
    else if (name == "Nup") one(1, 0);
    else if (name == "Ndn") one(0, 1);
    else if (name == "D") F.kind = LocalFactor::DOUBLON;
    else { fprintf(stderr, "local op '%s' not supported yet (gated: Sz N Nup Ndn D Id)\n", name.c_str()); exit(2); }
    return F;
}

// "[coef]Name@site[*[coef]Name@site...]", coef a real number (e.g. 2Sz@0, -0.5N@3*Sz@1)
// Strict number parsing: the whole token must be consumed, else the run stops.
// num_strict accepts a decimal (strtod) or a ratio p/q; int_strict a decimal integer.
static double num_strict(const std::string &s, const std::string &ctx) {
    size_t sl = s.find('/');
    if (sl != std::string::npos) return num_strict(s.substr(0, sl), ctx) / num_strict(s.substr(sl + 1), ctx);
    char *e = nullptr; double v = s.empty() ? 0 : strtod(s.c_str(), &e);
    if (s.empty() || *e != 0) { fprintf(stderr, "cannot parse number '%s' in '%s'\n", s.c_str(), ctx.c_str()); exit(2); }
    return v;
}
static int int_strict(const std::string &s, const std::string &ctx) {
    char *e = nullptr; long v = s.empty() ? 0 : strtol(s.c_str(), &e, 10);
    if (s.empty() || *e != 0) { fprintf(stderr, "cannot parse integer '%s' in '%s'\n", s.c_str(), ctx.c_str()); exit(2); }
    return (int)v;
}

static LocalOp parse_local_op(const std::string &text, int Ls) {
    LocalOp op; op.text = text; size_t p = 0;
    while (p <= text.size()) {
        size_t q = text.find('*', p); std::string tok = text.substr(p, q == std::string::npos ? std::string::npos : q - p);
        size_t k = 0; while (k < tok.size() && (isdigit(tok[k]) || tok[k] == '.' || tok[k] == '-' || tok[k] == '+' || tok[k] == 'e')) {
            if (tok[k] == 'e' && (k == 0 || !isdigit(tok[k - 1]))) break; ++k; }
        if (k > 0) { std::string c = tok.substr(0, k); op.coef *= (c == "-" ? -1.0 : c == "+" ? 1.0 : num_strict(c, text)); }
        std::string rest = tok.substr(k); size_t at = rest.find('@');
        std::string name = at == std::string::npos ? rest : rest.substr(0, at);
        int site = at == std::string::npos ? -1 : int_strict(rest.substr(at + 1), text);
        if (name.empty()) { fprintf(stderr, "cannot parse local op '%s'\n", text.c_str()); exit(2); }
        op.f.push_back(make_factor(name, site, Ls));
        if (q == std::string::npos) break; p = q + 1;
    }
    return op;
}

// rows of C as device vectors (the rank-1 chain of the two-body factors needs them)
static std::vector<thrust::device_vector<cdev>> frame_rows(const HMat &C, int L) {
    std::vector<thrust::device_vector<cdev>> cr(L);
    for (int i = 0; i < L; ++i) { thrust::host_vector<cdev> r(L);
        for (int j = 0; j < L; ++j) { chost c = AT(C, L, i, j); r[j] = cdev(c.real(), c.imag()); } cr[i] = r; }
    return cr;
}
// op |x> (adjoint: op^dagger |x>) with x expressed in the frame C. Exact: the generation filter is lifted while applying.
static DState apply_local(const LocalOp &op, const DState &x, const HMat &C, int L, bool adjoint = false) {
    const int Ls = L / 2; double keep = g_droptol; g_droptol = 1e-14;
    DState y; dappend(y, x);
    for (int i = (int)op.f.size() - 1; i >= 0; --i) {              // op^dagger = f[n-1]^dagger ... f[0]^dagger: same factors,
        const LocalFactor &F = op.f[adjoint ? op.f.size() - 1 - i : i];   // reversed order, each factor adjointed
        if (F.kind == LocalFactor::IDENTITY) continue;
        if (F.kind == LocalFactor::DOUBLON) {
            std::vector<IPair> pr{{F.site, Ls + F.site, 1.0}}; y = applyObs_2body_gpu(y, pr, frame_rows(C, L), L); continue; }
        HMat Os = F.O; if (adjoint) for (int a = 0; a < L; ++a) for (int b = 0; b < L; ++b) Os[(size_t)a * L + b] = std::conj(F.O[(size_t)b * L + a]);
        HMat Of = conj_T_C(C, Os, L); std::vector<NZ> nz;
        for (int p = 0; p < L; ++p) for (int q = 0; q < L; ++q) { chost v = Of[(size_t)p * L + q]; if (std::abs(v) > 1e-14) nz.push_back({p, q, cdev(v.real(), v.imag())}); }
        thrust::device_vector<NZ> dnz(nz.begin(), nz.end()); y = apply_onebody_gpu(dnz, y);
    }
    chost c = adjoint ? std::conj(op.coef) : op.coef; gpu_scale_c(y, cdev(c.real(), c.imag()));
    g_droptol = keep; gpu_sort_reduce(y); return y;
}
