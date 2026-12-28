// Trims that keep more than 2^32 / sizeof(tuple<Det, cdev>) entries (list_limits.cuh; 2^27 in the default build). Includes the engine source
// and calls each trim on a list whose top-M norm is known from an independent sort of |a|^2.
// Usage: gate_list_limit CASE [M]   CASE = amp | grow | oclosed | bfam | common. Exit 0: correct list; 1: wrong list (repeated or lost entries).
// amp, grow, oclosed and bfam fail on the old code with CCCL 3.1.0 to 3.3.3. common (protocol branches) never sorted a zip: its own limit was
// 2^29 entries (thrust::plus<double>), which this length does not reach, so that case only checks that the list is right.
#define main ptgpu_main
#include "pathtube_gpu.cu"
#undef main
#include <thrust/inner_product.h>
#include <thrust/tabulate.h>
static __host__ __device__ __forceinline__ uint64_t mix(uint64_t x) { x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31); }
static __host__ __device__ __forceinline__ double u01(uint64_t x) { return (double)(mix(x) >> 11) * (1.0 / 9007199254740992.0); }
struct KeyGen { __host__ __device__ Det operator()(size_t i) const { return (Det)(((i + 1) * 0x9E3779B97F4A7C15ULL) & ((1ULL << 50) - 1)); } };   // injective, never 0
struct AmpGen { __host__ __device__ cdev operator()(size_t i) const { double r = exp(-12.0 * u01(2 * i + 1)), p = 6.283185307179586 * u01(2 * i + 2); return cdev((areal)(r * cos(p)), (areal)(r * sin(p))); } };
struct NotAsc { __host__ __device__ bool operator()(const Det &a, const Det &b) const { return !(a < b); } };
int main(int argc, char **argv) {
    const std::string c = argc > 1 ? argv[1] : "amp"; const size_t M = argc > 2 ? (size_t)atof(argv[2]) : (1ULL << 32) / sizeof(thrust::tuple<Det, cdev>) + 1000000, n = M + 1000000;
    g_det_fits64 = true; g_det_bits = 50; DState s; s.resize(n);
    thrust::tabulate(s.d.begin(), s.d.end(), KeyGen()); thrust::tabulate(s.a.begin(), s.a.end(), AmpGen()); thrust::sort_by_key(s.d.begin(), s.d.end(), s.a.begin());
    double ref; { thrust::device_vector<double> w(n); thrust::transform(s.a.begin(), s.a.end(), w.begin(), AmpNormSq()); thrust::sort(w.begin(), w.end(), thrust::greater<double>());
                  ref = thrust::reduce(w.begin(), w.begin() + M, 0.0); }
    if (c == "amp") trim_amp_gpu(s, M);
    else if (c == "grow") { DState none; trim_grow_gpu(s, none, M, 0.0); }
    else if (c == "oclosed") trim_oclosed_gpu(s, M, [](const DState &x) { DState y; y.d = x.d; y.a = x.a; return y; }, 1.0);
    else if (c == "bfam") { std::vector<DState> chi(1); trim_bfam_gpu(s, chi, {0.0}, M); }
    else if (c == "common") { std::vector<DState> br(1); br[0].d.swap(s.d); br[0].a.swap(s.a); trim_common_gpu(br, nullptr, 0.0, M); s.d.swap(br[0].d); s.a.swap(br[0].a); }
    else { fprintf(stderr, "unknown case %s\n", c.c_str()); return 3; }
    const size_t bad = thrust::inner_product(s.d.begin(), s.d.end() - 1, s.d.begin() + 1, (size_t)0, thrust::plus<size_t>(), NotAsc()); const double got = gpu_norm2(s);
    const bool ok = s.size() == M && bad == 0 && std::abs(got - ref) < 1e-9 * ref;
    printf("%s %-7s CUB %d kept %zu of %zu, repeated or out of order %zu, kept norm / expected - 1 = %.2e\n", ok ? "PASS" : "FAIL", c.c_str(), CUB_VERSION, s.size(), n, bad, got / ref - 1);
    return ok ? 0 : 1; }
