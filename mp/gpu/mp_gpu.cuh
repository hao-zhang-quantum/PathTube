// CUDA plaquette engine, device side: sparse state over node-label keys, merge, quantized selection, H application
// (one-node and two-node terms from column tables); k_one also applies the node-basis rotations. Mirrors mp/ref/mp2_engine.py
// and mp_evolve.merge / select_q, so that gate M2 can compare number by number:
//  - merge = stable sort by key + sum per key (exact zeros kept, as numpy unique/bincount);
//  - candidates with amplitude exactly 0 are dropped before merging (as the Python `na != 0` masks);
//  - select_q: |a| quantized to round-half-even(|a| / max * 1e12), keep the k largest, ties by ascending key (state is key-sorted).
#pragma once
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/gather.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/copy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/complex.h>
#include <cublas_v2.h>
#include "mp_host.hpp"
using cd = thrust::complex<double>;
#define CUCHK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(5); } } while (0)

struct DS { thrust::device_vector<uint64_t> k; thrust::device_vector<cd> a; size_t size() const { return k.size(); } };
struct DTable { int d = 0, kmax = 1; thrust::device_vector<int64_t> rows; thrust::device_vector<cd> vals; };
static DTable upload(const Table &t) {
    DTable o; o.d = t.d; o.kmax = t.kmax; o.rows = thrust::host_vector<int64_t>(t.rows.begin(), t.rows.end());
    thrust::host_vector<cd> hv(t.vals.size()); for (size_t i = 0; i < t.vals.size(); ++i) hv[i] = cd(t.vals[i].real(), t.vals[i].imag()); o.vals = hv; return o;
}

static void merge(DS &s) {                                   // sort by key (stable radix) + sum duplicates
    if (s.size() == 0) return;
    thrust::stable_sort_by_key(s.k.begin(), s.k.end(), s.a.begin());
    thrust::device_vector<uint64_t> k2(s.size()); thrust::device_vector<cd> a2(s.size());
    auto e = thrust::reduce_by_key(s.k.begin(), s.k.end(), s.a.begin(), k2.begin(), a2.begin());
    size_t n = e.first - k2.begin(); k2.resize(n); a2.resize(n); s.k.swap(k2); s.a.swap(a2);
}
static void append(DS &acc, const DS &x) {
    size_t n0 = acc.size(); acc.k.resize(n0 + x.size()); acc.a.resize(n0 + x.size());
    thrust::copy(x.k.begin(), x.k.end(), acc.k.begin() + n0); thrust::copy(x.a.begin(), x.a.end(), acc.a.begin() + n0);
}
struct IsZero { __host__ __device__ bool operator()(const thrust::tuple<uint64_t, cd> &t) const { cd v = thrust::get<1>(t); return v.real() == 0.0 && v.imag() == 0.0; } };
static void drop_zeros(DS &s) {
    auto b = thrust::make_zip_iterator(thrust::make_tuple(s.k.begin(), s.a.begin())), e = thrust::make_zip_iterator(thrust::make_tuple(s.k.end(), s.a.end()));
    size_t n = thrust::remove_if(b, e, IsZero()) - b; s.k.resize(n); s.a.resize(n);
}
struct AbsOp { __host__ __device__ double operator()(const cd &v) const { return thrust::abs(v); } };
struct QuantOp { double inv; __host__ __device__ long long operator()(const cd &v) const { return -(long long)rint(thrust::abs(v) * inv); } };   // negated: ascending sort = descending score
static void select_q(DS &s, size_t K) {                      // keep the K largest (quantized), ties by ascending key; result key-sorted
    if (K == 0 || s.size() <= K) return;
    double mx = thrust::transform_reduce(s.a.begin(), s.a.end(), AbsOp(), 0.0, thrust::maximum<double>());
    thrust::device_vector<long long> q(s.size()); thrust::transform(s.a.begin(), s.a.end(), q.begin(), QuantOp{mx > 0 ? 1e12 / mx : 0.0});
    thrust::device_vector<long long> idx(s.size()); thrust::sequence(idx.begin(), idx.end());
    thrust::stable_sort_by_key(q.begin(), q.end(), idx.begin());            // stable: equal scores keep key order
    idx.resize(K); thrust::sort(idx.begin(), idx.end());
    DS o; o.k.resize(K); o.a.resize(K);
    thrust::gather(idx.begin(), idx.end(), s.k.begin(), o.k.begin()); thrust::gather(idx.begin(), idx.end(), s.a.begin(), o.a.begin());
    s.k.swap(o.k); s.a.swap(o.a);
}
struct Norm2Op { __host__ __device__ double operator()(const cd &v) const { return thrust::norm(v); } };
struct ScaleOp { cd f; __host__ __device__ cd operator()(const cd &v) const { return v * f; } };
static double norm2(const DS &s) { return thrust::transform_reduce(s.a.begin(), s.a.end(), Norm2Op(), 0.0, thrust::plus<double>()); }
static void scale(DS &s, cd f) { thrust::transform(s.a.begin(), s.a.end(), s.a.begin(), ScaleOp{f}); }

// ---- kernels -----------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int64_t field(uint64_t k, int sh, int bits) { return (int64_t)((k >> sh) & ((1ull << bits) - 1)); }
// one-node term (node c): out[i*kmax + r] = (key with field c -> rows[l, r], a_i * vals[l, r])
__global__ void k_one(const uint64_t *k, const cd *a, long n, int sh, int bits, const int64_t *rows, const cd *vals, int kmax, uint64_t *ok, cd *oa) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t >= n * kmax) return; long i = t / kmax; int r = (int)(t % kmax);
    int64_t l = field(k[i], sh, bits); uint64_t base = k[i] & ~(((1ull << bits) - 1) << sh);
    ok[t] = base | ((uint64_t)rows[l * kmax + r] << sh); oa[t] = a[i] * vals[l * kmax + r];
}
// two-node hop term: -t * sign(parities between) * A[la -> ra] * B[lb -> rb] * a_i
struct TwoArgs { int sha, ba, shb, bb, ka, kb; const int64_t *ra; const cd *va; const int64_t *rb; const cd *vb; int nbet; int shbet[16], bbet[16]; const double *pbet[16]; double t; };
__global__ void k_two(const uint64_t *k, const cd *a, long n, TwoArgs g, uint64_t *ok, cd *oa) {
    long kk = (long)g.ka * g.kb; long t = blockIdx.x * (long)blockDim.x + threadIdx.x; if (t >= n * kk) return;
    long i = t / kk; int r = (int)(t % kk), r1 = r / g.kb, r2 = r % g.kb;
    int64_t la = field(k[i], g.sha, g.ba), lb = field(k[i], g.shb, g.bb); double sg = -g.t;
    for (int j = 0; j < g.nbet; ++j) sg *= g.pbet[j][field(k[i], g.shbet[j], g.bbet[j])];
    uint64_t base = k[i] & ~(((1ull << g.ba) - 1) << g.sha) & ~(((1ull << g.bb) - 1) << g.shb);
    ok[t] = base | ((uint64_t)g.ra[la * g.ka + r1] << g.sha) | ((uint64_t)g.rb[lb * g.kb + r2] << g.shb);
    oa[t] = a[i] * sg * g.va[la * g.ka + r1] * g.vb[lb * g.kb + r2];
}
static inline long nblk(long n) { return (n + 255) / 256; }
