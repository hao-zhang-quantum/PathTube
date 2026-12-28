// Full-precision results file; parsers should read this file, the fixed-width lines on stdout are for people.
// RESULTS=<path> opens it (an existing file is overwritten). Header lines start with "#": engine version, source md5, command line,
// the engine environment variables that are set (print and debug switches such as VERB, PROFILE, SEL_DIAG are not listed), executable
// path / size / mtime, start time. Records: one per line, "kind<TAB>key=value<TAB>key=value...", every double written with %.17g
// (round-trips the binary value exactly), integers as integers. Kinds: step, wilson, dens (site densities), proto, memory, dump, final.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

struct ResultsFile {
    FILE *f = nullptr;
    void open(int argc, char **argv, const char *version) {
        const char *p = getenv("RESULTS"); if (!p || !*p) return;
        f = fopen(p, "w"); if (!f) { fprintf(stderr, "RESULTS: cannot open %s\n", p); exit(2); }
        fprintf(f, "# PathTube GPU engine %s\n# argv:", version);
        for (int i = 0; i < argc; ++i) fprintf(f, " %s", argv[i]);
        fprintf(f, "\n");
        static const char *ENV[] = {"CANDCAP", "CKPT", "DIMERS", "DIST", "DROPTOL", "DROPTOL_AUTO", "ECONS", "EXPGCAP", "EXPGTOL", "FINALTRIM", "FRAME_FREEZE", "GCAP",
            "FRAC", "FUSED", "FUSED1B", "FUSEDR1", "GROWH", "HASH_REDUCE", "HCAPF", "HOLES", "ICAP", "INIT", "IPSTEP", "LISTCHECK", "LOC", "MEAS_DROPTOL", "MEMCHECK", "MEMFRAC", "MEM_SRCF", "WSITE", "VSITE", "MSITE", "BSITE", "SITEDENS", "EPRINT",
            "PROTO_NORMDBG", "RALIGN_TOL", "PROTO_ADJCHECK", "DUMPSTATE", "DUMPPREFIX", "NDEVERY",
            "NSWEEPS", "OBS", "ORDER", "PHI", "PROTO", "PROTO_SPEC", "PROTO_STRIDE", "PROTO_KONLY", "ROTHR", "ROTK", "SEL_CHIM", "SEL_GATE", "SEL_W",
            "SEL_WE", "SEL_TARGET", "SEL_ITER", "SEL_CHECK", "STEPGUARD", "TAYLOR_TOL", "TPBUDGET", "TRIM", "TWOPASS", "UROWTOL", "VBS_DN", "VBS_UP",
            "WALIGN", "WEVERY", "WILSON", "WTARGET", "YOSHIDA", "Z2_RISE", "Z2_TOL", "CUDA_VISIBLE_DEVICES"};
        for (const char *e : ENV) if (const char *v = getenv(e)) fprintf(f, "# env %s=%s\n", e, v);
        char exe[4096]; ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (n > 0) { exe[n] = 0; struct stat st; if (stat(exe, &st) == 0)
            fprintf(f, "# exe %s size=%lld mtime=%lld\n", exe, (long long)st.st_size, (long long)st.st_mtime); }
        time_t now = time(nullptr); char buf[64]; strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S%z", localtime(&now));
        fprintf(f, "# start %s\n", buf); fflush(f);
    }
    // values: name -> double; ints: name -> long long (written without a decimal point)
    void row(const char *kind, std::vector<std::pair<const char *, double>> values, std::vector<std::pair<const char *, long long>> ints = {}) {
        if (!f) return;
        fprintf(f, "%s", kind);
        for (auto &kv : ints) fprintf(f, "\t%s=%lld", kv.first, kv.second);
        for (auto &kv : values) fprintf(f, "\t%s=%.17g", kv.first, kv.second);
        fprintf(f, "\n"); fflush(f);
    }
    // a row with one array value written as name=v0,v1,... (each %.17g)
    void row_array(const char *kind, std::vector<std::pair<const char *, long long>> ints, std::vector<std::pair<const char *, double>> values,
                   const char *name, const std::vector<double> &arr) {
        if (!f) return;
        fprintf(f, "%s", kind);
        for (auto &kv : ints) fprintf(f, "\t%s=%lld", kv.first, kv.second);
        for (auto &kv : values) fprintf(f, "\t%s=%.17g", kv.first, kv.second);
        fprintf(f, "\t%s=", name); for (size_t i = 0; i < arr.size(); ++i) fprintf(f, i ? ",%.17g" : "%.17g", arr[i]);
        fprintf(f, "\n"); fflush(f);
    }
    void comment(const std::string &text) { if (f) { fprintf(f, "# %s\n", text.c_str()); fflush(f); } }
    void close() { if (f) { time_t now = time(nullptr); char buf[64]; strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S%z", localtime(&now));
                            fprintf(f, "# end %s\n", buf); fclose(f); f = nullptr; } }
};
static ResultsFile g_res;
