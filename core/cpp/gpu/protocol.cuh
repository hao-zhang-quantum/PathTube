// Protocols = operator strings on the initial state: parser and presets.
//   Psi = sum_b c_b S_b psi0,  readout  norm: <Psi|Psi>   or   expect O: <Psi|O|Psi>
// Spec string (PROTO_SPEC), items in TIME ORDER (left acts first), separated by '>':
//   "<branch> | <branch> ... ; <readout>",   branch = "[coef:] item > item > ...",   item = E(<a>*t) | E(t) | E(-t) | E(<number>) | <op>
//   op = local operator product (local_ops.cuh), readout = "norm" | "expect <op>". The symbol t is the scan time.
//   Numbers are parsed strictly (num_strict: decimal or p/q; the run stops on anything else); every duration must be a whole
//   number of dt steps (checked in ProtoRun::steps).
// Presets (PROTO=otoc | otoc2) for the two echo observables; the sites are set by environment variables, defaults for 2x4:
//   otoc : C(t) = ||[W(t),V] psi0||^2,  W = Sz@WSITE (0), V = Sz@VSITE (2)
//          "+1: Sz@V > E(t) > Sz@W > E(-t) | -1: E(t) > Sz@W > E(-t) > Sz@V ; norm"
//   otoc2: <psi0|M C^4|psi0>, C = U^dag B U M, M = 2Sz@MSITE (0), B = 2Sz@BSITE (7)
//          "2Sz@M > E(t) > 2Sz@B > E(-t) > 2Sz@M > E(t) > 2Sz@B > E(-t) ; expect 2Sz@M"
//          (= <C^4> when M psi0 = psi0, i.e. MSITE holds a single up electron, as site 0 of the Neel state)
// Lockstep: all branches must have the same sequence of evolution items; they are then propagated with one shared frame and one
// shared kept set (protocol_run.cuh). Local operators may sit at different places between evolutions.
#pragma once

struct ProtoItem { bool evolve = false; double tmul = 0, tabs = 0; LocalOp op; };   // evolve: duration tmul*t + tabs
struct ProtoBranch { chost coef = chost(1, 0); std::vector<ProtoItem> items; };
struct Protocol {
    std::vector<ProtoBranch> br; bool expect = false; LocalOp O; std::string spec;
    // stage s: per-branch operator lists (applied in order), then (if s < nevolve) evolution number s
    std::vector<std::vector<std::vector<LocalOp>>> ops_before;     // [stage][branch] -> ops
    std::vector<std::pair<double, double>> evo;                    // [stage] -> (tmul, tabs)
};

static std::string trim_ws(const std::string &s) { size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1); }
static std::vector<std::string> split_on(const std::string &s, char c) { std::vector<std::string> out; std::string cur;
    for (char x : s) { if (x == c) { out.push_back(trim_ws(cur)); cur.clear(); } else cur += x; } out.push_back(trim_ws(cur)); return out; }

static std::string proto_preset(const std::string &name) {
    auto env = [](const char *k, const char *d) { return std::string(getenv(k) ? getenv(k) : d); };
    if (name == "otoc") { std::string W = env("WSITE", "0"), V = env("VSITE", "2");
        return "+1: Sz@" + V + " > E(t) > Sz@" + W + " > E(-t) | -1: E(t) > Sz@" + W + " > E(-t) > Sz@" + V + " ; norm"; }
    if (name == "otoc2") { std::string Ms = env("MSITE", "0"), B = env("BSITE", "7");
        std::string cyc = "2Sz@" + Ms + " > E(t) > 2Sz@" + B + " > E(-t)";
        return cyc + " > " + cyc + " ; expect 2Sz@" + Ms; }
    fprintf(stderr, "unknown PROTO preset '%s' (otoc | otoc2; or give PROTO_SPEC)\n", name.c_str()); exit(2);
}

static Protocol parse_protocol(const std::string &spec, int Ls) {
    Protocol P; P.spec = spec;
    std::vector<std::string> top = split_on(spec, ';');
    if (top.size() != 2) { fprintf(stderr, "protocol needs '<branches> ; <readout>': %s\n", spec.c_str()); exit(2); }
    for (const std::string &bs : split_on(top[0], '|')) {
        ProtoBranch B; std::string body = bs; size_t col = bs.find(':');
        if (col != std::string::npos) { B.coef = chost(num_strict(trim_ws(bs.substr(0, col)), bs), 0); body = bs.substr(col + 1); }
        for (const std::string &it : split_on(body, '>')) {
            ProtoItem I;
            if (it.rfind("E(", 0) == 0 && it.back() == ')') { I.evolve = true; std::string a = trim_ws(it.substr(2, it.size() - 3));
                if (!a.empty() && a.back() == 't') { std::string m = trim_ws(a.substr(0, a.size() - 1));   // <a>*t, t, -t
                    if (!m.empty() && m.back() == '*') m = trim_ws(m.substr(0, m.size() - 1));
                    I.tmul = m.empty() || m == "+" ? 1.0 : m == "-" ? -1.0 : num_strict(m, it); }
                else I.tabs = num_strict(a, it); }
            else I.op = parse_local_op(it, Ls);
            B.items.push_back(I);
        }
        P.br.push_back(B);
    }
    std::string ro = top[1];
    if (ro == "norm") P.expect = false;
    else if (ro.rfind("expect", 0) == 0) { P.expect = true; P.O = parse_local_op(trim_ws(ro.substr(6)), Ls); }
    else { fprintf(stderr, "readout must be 'norm' or 'expect <op>': %s\n", ro.c_str()); exit(2); }
    // lockstep stages: every branch must show the same evolution sequence
    const int nb = (int)P.br.size(); std::vector<std::vector<std::pair<double, double>>> ev(nb);
    for (int b = 0; b < nb; ++b) for (auto &I : P.br[b].items) if (I.evolve) ev[b].push_back({I.tmul, I.tabs});
    for (int b = 1; b < nb; ++b) if (ev[b] != ev[0]) { fprintf(stderr, "protocol branches must share their evolution sequence (lockstep)\n"); exit(2); }
    P.evo = ev[0]; P.ops_before.assign(P.evo.size() + 1, std::vector<std::vector<LocalOp>>(nb));
    for (int b = 0; b < nb; ++b) { int stage = 0;
        for (auto &I : P.br[b].items) { if (I.evolve) ++stage; else P.ops_before[stage][b].push_back(I.op); } }
    return P;
}
