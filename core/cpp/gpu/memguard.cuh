// Host-memory check before a two-pass run. The backward sweep keeps the adjoint chi of every step on the host: channels x steps x
// (SEL_CHIM x M) entries of sizeof(Det) + sizeof(amplitude) bytes (32 by default); the lattice rule also keeps the sources O_c psi
// (every step for SEL_TARGET=sum, else the last), counted as 2 x MEM_SRCF x M entries each (MEM_SRCF default 4 in sum mode,
// calibrated on a Wilson-line run, 1 otherwise; see pathtube_gpu.cu).
// The estimate is printed to stderr and written to the results file; above MEMFRAC (default 0.8) of MemAvailable the run stops
// before it starts (exit 3) unless MEMCHECK=0. The memory grows with the number of steps, i.e. as 1/dt.
#pragma once
#include <fstream>
#include <sstream>

static double mem_available_bytes() {
    std::ifstream f("/proc/meminfo"); std::string line;
    while (std::getline(f, line)) if (line.rfind("MemAvailable:", 0) == 0) { std::istringstream is(line.substr(13)); double kb = 0; is >> kb; return kb * 1024.0; }
    return 0;   // unknown (not Linux): no check
}
static void host_mem_check(const char *what, double entries) {
    const double bytes = entries * (double)(sizeof(Det) + sizeof(cdev)), avail = mem_available_bytes();
    const double frac = getenv("MEMFRAC") ? atof(getenv("MEMFRAC")) : 0.8;
    fprintf(stderr, "[memory] %s: host estimate %.2f GB, MemAvailable %.2f GB\n", what, bytes / 1e9, avail / 1e9);
    g_res.row("memory", {{"estimate_GB", bytes / 1e9}, {"available_GB", avail / 1e9}});
    if (avail > 0 && bytes > frac * avail && !(getenv("MEMCHECK") && atoi(getenv("MEMCHECK")) == 0)) {
        fprintf(stderr, "[memory] %s needs %.2f GB > %.2f x %.2f GB available: not started (MEMCHECK=0 overrides)\n", what, bytes / 1e9, frac, avail / 1e9);
        exit(3); }
}
