// PathTube, orbital feature: real-time dynamics of the 2D Hubbard model on a sparse list of Slater determinants whose
// orbitals move with the state (host C++ for the L x L orbital algebra, CUDA for the determinant list).
//
// State: sorted list of (determinant, amplitude) plus a frame C (L x L unitary, L = 2 Ls spin orbitals, C(x,q) = coefficient of
// frame orbital q in site orbital x = spin*Ls + site, site = y*Lx + x). Bit q of a determinant = frame orbital q occupied.
// After every time step the list is truncated to M determinants. Units: hopping J = 1, times in 1/J. This file holds the list
// algebra (sort and reduce, one-body and rank-1 operators, one-body density matrix, truncation), the lattice time loop, the
// measurements and main(); the interaction-picture step, the selection rule, the operator-string protocols, the Wilson line and the
// file formats are in the .cuh files included below. Example run: examples/hubbard_orbital.sh.
//
// Build: g++ -O3 -std=c++17 -c frame_host.cpp -I$EIGEN -o frame_host.o
//        nvcc -O3 -std=c++17 -arch=$ARCH --extended-lambda pathtube_gpu.cu frame_host.o -o ptgpu -lcublas      (ARCH e.g. sm_120)
// Run:   [environment switches] ./ptgpu Lx Ly U T nstep moving M midcap
//        dt = T/nstep; M = determinants kept per step (0 = no truncation); midcap = cap on intermediate lists (0 = none; use 4 M);
//        moving = 1 rotates the frame to natural orbitals (read only without IPSTEP; IPSTEP=1, the production step, always does).
// Output: stdout, a final "HubGPU ..." line, one line per step with VERB set; RESULTS=<path> writes the full-precision file
//        (results.cuh). DBG_GPU=1 runs a self-test of the GPU primitives against CPU versions and prints SELFTEST_PASS / _FAIL.
//
// Main switches, environment variables [default]. IPSTEP, VERB, EPRINT, PROFILE and SEL_CHECK are on as soon as they are set, also to 0.
//   step       IPSTEP=1 the production step (always set it); YOSHIDA [0] fourth-order splitting; EXPGCAP [0] =1 cuts the terms of the frame
//              rotation to midcap; DROPTOL [1e-14] drops smaller generated amplitudes; DROPTOL_AUTO [0] = f > 0 makes that threshold f times
//              the smallest kept amplitude of the last step (0.01 is a good value)
//   start      Neel state, HOLES = center or a list of sites without an electron; or INIT=vbs DIMERS="a-b,c-d" a product of singlets, with
//              VBS_UP, VBS_DN = sites holding a single spin; PHI [0] magnetic flux per plaquette
//   observable OBS [Ms] = Ms | SzSz (DIST [1]) | wilson (WILSON [3] list of distances, WEVERY [1] steps); NDEVERY [1] doublon density every
//              that many steps, rows in between repeat the last value; SITEDENS site densities every that many steps
//   selection  SEL_W [0] = w > 0 keeps the determinants that matter for the state and, with weight w, for the observable (two passes);
//              SEL_TARGET [final] = final | sum; WTARGET the Wilson distance that drives it; CKPT [0] = K > 0 stores K checkpoints
//              instead of every step (less host memory, same numbers); MEMFRAC [0.8] stop if the memory estimate exceeds this fraction
//   protocols  PROTO = otoc (WSITE, VSITE) | otoc2 (MSITE, BSITE), or PROTO_SPEC = any operator string (protocol.cuh)
//   output     RESULTS file; VERB, EPRINT, PROFILE step lines, energies, timings; DUMPSTATE = steps to write for wsample, DUMPPREFIX
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <functional>
#include <sstream>
#include <chrono>
#include <complex>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/count.h>
#include <thrust/copy.h>
#include <thrust/gather.h>
#include <thrust/inner_product.h>
#include <thrust/sequence.h>
#include <thrust/complex.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/functional.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>

// DET64 build flag: for L <= 64 spin orbitals (up to 32 sites) the determinant fits in 64 bits, which halves its memory and
// sorts natively. Default (no flag): 128 bits, needed for 6x6 (72 spin orbitals).
#ifdef DET64
using Det = uint64_t;
#else
using Det = __uint128_t;
#endif
// AMP32 build flag: amplitudes in FP32 (complex<float>, 8 B) instead of FP64 (16 B); with DET64 a determinant then takes 16 B
// instead of 32 B. Reductions (norm2, overlaps) still accumulate in double. The real-time phase accumulates rounding errors, so
// check an exact case (2x4) before trusting an AMP32 run. The gates test the default build only.
#ifdef AMP32
using areal = float;
#else
using areal = double;
#endif
using cdev = thrust::complex<areal>;        // GPU device amplitudes (the big arrays) -> FP32 under AMP32
using chost = std::complex<double>;         // host-side stays FP64 (CPU twin / H construction; tiny, no memory win)

#include "list_limits.cuh"
#define CUCHK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); exit(1);} } while(0)

__host__ __device__ __forceinline__ int popcnt128(Det d) {
#ifdef DET64
    return __builtin_popcountll((unsigned long long)d);     // 64-bit det: high half does not exist
#else
    return __builtin_popcountll((unsigned long long)d) + __builtin_popcountll((unsigned long long)(d >> 64));
#endif
}
__host__ __device__ __forceinline__ Det dbit(int q) { return (Det)1 << q; }
__host__ __device__ __forceinline__ int pc_below(Det d, int q) { return popcnt128(d & (dbit(q) - 1)); }

struct DState {
    thrust::device_vector<Det> d;
    thrust::device_vector<cdev> a;
    size_t size() const { return d.size(); }
    void resize(size_t n) { d.resize(n); a.resize(n); }
    void clear() { d.clear(); a.clear(); }
};

// when L <= 64 the determinant lives in the low 64 bits and is sorted as a uint64 key (set in main).
static bool g_det_fits64 = false;
static int  g_det_bits = 64;          // # significant low bits of the det key (= n_orbitals); cub end_bit -> fewer radix passes
static double g_droptol = 1e-14;      // DROPTOL: every chunk of generated candidates drops |amplitude| <= g_droptol after merging its
                                      // duplicates. This bounds the expanded intermediate list, the real memory limit. Well below the
                                      // truncation scale (the M-th largest |c|) it only loses sums of small terms spread over chunks.
static size_t g_fused_cap = 0;        // FUSED: when the accumulated candidates exceed this number during generation, merge and trim to
                                      // it, so the peak memory does not grow with the candidate count. cap = FUSED x midcap; 0 = off.
                                      // Keeps the largest |amplitude|, hence close to exact only for a cap well above M.
static int    g_twopass = 0;          // TWOPASS=1: threshold-first expansion (histogram, threshold, compact emit, one sort)
static size_t g_tp_budget_mult = 8;   // default TPBUDGET = this multiple of the input list size, per operator application
static void trim_amp_gpu(DState &s, size_t M);   // fwd decl (defined below)
struct DetLo64 { __host__ __device__ uint64_t operator()(const Det &d) const { return (uint64_t)d; } };
struct U64ToDet { __host__ __device__ Det operator()(const uint64_t &u) const { return (Det)u; } };

// ---- profiling (PROFILE set): applyH (one-body / interaction chain / sort), rank-1 (alloc / kernel / sort) and sort_reduce internals ----
static bool g_profile = false;
static double g_t_onebody=0, g_t_vchain=0, g_t_sort=0;
static double g_t_rk_alloc=0, g_t_rk_kernel=0, g_t_rk_sort=0;
static double g_sr_alloc=0, g_sr_radix=0, g_sr_reduce=0, g_sr_fin=0;
static double prof_ms(){ cudaDeviceSynchronize();
    return std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); }

#ifdef DET64
// ---- hash-accumulation reduce (uint64 key): O(n) deduplication with a device hash table and atomicAdd instead of sorting the
//      duplicate-heavy candidate array; only the unique set is sorted at the end (the binary searches need determinant order).
//      Optional (HASH_REDUCE=1), not faster in our tests. EMPTY = all 64 bits set, which no state below full filling uses. ----
#define HASH_EMPTY (~(unsigned long long)0)
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x){
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x>>30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x>>27)) * 0x94d049bb133111ebULL;
    return x ^ (x>>31);
}
__global__ void k_hash_insert(const Det* din, const cdev* ain, size_t n,
        unsigned long long* hkey, double* hre, double* him, size_t cap){
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; if(i>=n) return;
    unsigned long long key = (unsigned long long)din[i];
    cdev v = ain[i];
    size_t slot = splitmix64(key) & (cap-1);
    for(;;){
        unsigned long long cur = hkey[slot];
        if(cur != key){
            if(cur != HASH_EMPTY){ slot=(slot+1)&(cap-1); continue; }   // occupied by other key -> probe
            cur = atomicCAS(&hkey[slot], HASH_EMPTY, key);              // try to claim empty slot
            if(cur != HASH_EMPTY && cur != key){ slot=(slot+1)&(cap-1); continue; } // lost race
        }
        atomicAdd(&hre[slot], (double)v.real());                        // FP64 accumulators (accuracy under AMP32)
        atomicAdd(&him[slot], (double)v.imag());
        return;
    }
}
struct KeyToDet { __host__ __device__ Det operator()(const unsigned long long&k)const{ return (Det)k; } };
struct MakeCdev { __host__ __device__ cdev operator()(const thrust::tuple<double,double>&t)const{
    return cdev((areal)thrust::get<0>(t),(areal)thrust::get<1>(t)); } };
struct SlotKeep { double t2;
    __host__ __device__ bool operator()(const thrust::tuple<unsigned long long,double,double>&e)const{
        if(thrust::get<0>(e)==HASH_EMPTY) return false;
        double re=thrust::get<1>(e), im=thrust::get<2>(e); return re*re+im*im > t2; } };
static void gpu_hash_reduce(DState &s, double tol=1e-14){
    size_t n=s.size(); if(!n) return;
    double t2=tol*tol;
    size_t cap=1; while(cap < 2*n) cap<<=1;                             // load factor <=0.5, power of two
    thrust::device_vector<unsigned long long> hkey(cap, HASH_EMPTY);
    thrust::device_vector<double> hre(cap,0.0), him(cap,0.0);
    int tpb=256; size_t bl=(n+tpb-1)/tpb;
    k_hash_insert<<<bl,tpb>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), n,
        thrust::raw_pointer_cast(hkey.data()), thrust::raw_pointer_cast(hre.data()),
        thrust::raw_pointer_cast(him.data()), cap);
    CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
    thrust::device_vector<unsigned long long> ck(n);                   // unique <= n
    thrust::device_vector<double> cre(n), cim(n);
    auto zin = thrust::make_zip_iterator(thrust::make_tuple(hkey.begin(), hre.begin(), him.begin()));
    auto zinE= thrust::make_zip_iterator(thrust::make_tuple(hkey.end(),   hre.end(),   him.end()));
    auto zout= thrust::make_zip_iterator(thrust::make_tuple(ck.begin(),   cre.begin(), cim.begin()));
    auto ze  = thrust::copy_if(zin, zinE, zout, SlotKeep{t2});
    size_t k = ze - zout;
    s.d.resize(k); s.a.resize(k);
    thrust::transform(ck.begin(), ck.begin()+k, s.d.begin(), KeyToDet());
    auto vb=thrust::make_zip_iterator(thrust::make_tuple(cre.begin(), cim.begin()));
    thrust::transform(vb, vb+k, s.a.begin(), MakeCdev());
    thrust::sort_by_key(s.d.begin(), s.d.end(), s.a.begin());          // sort only the small unique set
}
#endif

static void gpu_sort_reduce(DState &s, double tol = 1e-14) {
    size_t n = s.size();
    if (n == 0) return;
    {   // drop det == 0, the marker the apply kernels write for an invalid orbital action, before the sort (about half of the
        // candidates). The true vacuum appears only as the intermediate of n_a n_b on a one-electron state, where the result is 0.
        auto zb = thrust::make_zip_iterator(thrust::make_tuple(s.d.begin(), s.a.begin()));
        auto zn = thrust::remove_if(zb, thrust::make_zip_iterator(thrust::make_tuple(s.d.end(), s.a.end())),
                      [] __device__ (const thrust::tuple<Det,cdev>& e){ return thrust::get<0>(e)==(Det)0; });
        size_t nv = zn - zb;
        if (nv != n) { s.d.resize(nv); s.a.resize(nv); n = nv; }
        if (n == 0) return;
    }
#ifdef DET64
    { static int g_use_hash = getenv("HASH_REDUCE") ? atoi(getenv("HASH_REDUCE")) : 0;
      if (g_use_hash) { gpu_hash_reduce(s, tol); return; } }      // HASH_REDUCE=1
#endif
    double t2 = tol * tol;
    if (g_det_fits64) {                                    // FAST PATH: cub radix (persistent temp) + reduce (L<=64)
        double s0 = g_profile?prof_ms():0;
        // persistent device buffers (function-local static raw ptrs; grow-on-demand, never freed ->
        // released by CUDA context teardown at process exit, avoiding static device_vector dtor crashes).
        static uint64_t *p_kin=nullptr, *p_kout=nullptr, *p_ok=nullptr; static cdev *p_vout=nullptr, *p_oa=nullptr;
        static void *p_temp=nullptr; static size_t cap_n=0, cap_temp=0;
        if (n > cap_n) {                                       // grow all five buffers together
            if(p_kin) cudaFree(p_kin); if(p_kout) cudaFree(p_kout); if(p_vout) cudaFree(p_vout);
            if(p_ok) cudaFree(p_ok); if(p_oa) cudaFree(p_oa);
            CUCHK(cudaMalloc(&p_kin,  n*sizeof(uint64_t)));
            CUCHK(cudaMalloc(&p_kout, n*sizeof(uint64_t)));
            CUCHK(cudaMalloc(&p_vout, n*sizeof(cdev)));
            CUCHK(cudaMalloc(&p_ok,   n*sizeof(uint64_t)));
            CUCHK(cudaMalloc(&p_oa,   n*sizeof(cdev)));
            cap_n = n;
        }
        thrust::transform(s.d.begin(), s.d.end(), thrust::device_ptr<uint64_t>(p_kin), DetLo64());
        thrust::device_ptr<uint64_t> ok(p_ok); thrust::device_ptr<cdev> oa(p_oa);
        double s1 = g_profile?prof_ms():0; if(g_profile) g_sr_alloc += s1-s0;
        cdev* p_vin = thrust::raw_pointer_cast(s.a.data());
        if (n > 2147483647ULL) { fprintf(stderr,"gpu_sort_reduce: n=%zu exceeds INT_MAX (cub num_items)\n", n); exit(1); }
        size_t tb=0;                                         // cub radix: persistent temp, end_bit=g_det_bits (fewer passes)
        cub::DeviceRadixSort::SortPairs(nullptr, tb, p_kin, p_kout, p_vin, p_vout, (int)n, 0, g_det_bits);
        if (tb > cap_temp) { if(p_temp) cudaFree(p_temp); CUCHK(cudaMalloc(&p_temp, tb)); cap_temp=tb; }
        cub::DeviceRadixSort::SortPairs(p_temp, tb, p_kin, p_kout, p_vin, p_vout, (int)n, 0, g_det_bits);
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
        double s2 = g_profile?prof_ms():0; if(g_profile) g_sr_radix += s2-s1;
        auto end = thrust::reduce_by_key(thrust::device_ptr<uint64_t>(p_kout), thrust::device_ptr<uint64_t>(p_kout)+n,
                       thrust::device_ptr<cdev>(p_vout), ok, oa);
        size_t m = end.first - ok;
        double s3 = g_profile?prof_ms():0; if(g_profile) g_sr_reduce += s3-s2;
        auto zb = thrust::make_zip_iterator(thrust::make_tuple(ok, oa));
        auto ze = thrust::make_zip_iterator(thrust::make_tuple(ok + m, oa + m));
        auto znew = thrust::remove_if(zb, ze, [t2] __device__ (const thrust::tuple<uint64_t, cdev> &e) {
            cdev v = thrust::get<1>(e); return (v.real()*v.real() + v.imag()*v.imag()) <= t2; });
        size_t k = znew - zb;
        s.d.resize(k); s.a.resize(k);
        thrust::transform(ok, ok + k, s.d.begin(), U64ToDet());
        s.a.assign(oa, oa + k);
        if(g_profile) g_sr_fin += prof_ms()-s3;
        return;
    }
    thrust::sort_by_key(s.d.begin(), s.d.end(), s.a.begin());              // SLOW PATH: 128-bit compare sort
    thrust::device_vector<Det> ok(n);
    thrust::device_vector<cdev> oa(n);
    auto end = thrust::reduce_by_key(s.d.begin(), s.d.end(), s.a.begin(), ok.begin(), oa.begin());
    size_t m = end.first - ok.begin();
    auto zb = thrust::make_zip_iterator(thrust::make_tuple(ok.begin(), oa.begin()));
    auto ze = thrust::make_zip_iterator(thrust::make_tuple(ok.begin() + m, oa.begin() + m));
    auto znew = thrust::remove_if(zb, ze, [t2] __device__ (const thrust::tuple<Det, cdev> &e) {
        cdev v = thrust::get<1>(e); return (v.real()*v.real() + v.imag()*v.imag()) <= t2;
    });
    size_t k = znew - zb;
    s.d.assign(ok.begin(), ok.begin() + k);
    s.a.assign(oa.begin(), oa.begin() + k);
}

// append src onto dst (device->device)
static void dappend(DState &dst, const DState &src) {
    size_t o = dst.size(), n = src.size();
    dst.d.resize(o + n); dst.a.resize(o + n);
    thrust::copy(src.d.begin(), src.d.end(), dst.d.begin() + o);
    thrust::copy(src.a.begin(), src.a.end(), dst.a.begin() + o);
}

// ---- apply_onebody ------------------------------------------------------------------------------
struct NZ { int p, q; cdev mpq; };
static DState apply_onebody_twopass_gpu(const thrust::device_vector<NZ> &d_nz, const DState &s);  // TWOPASS=1 (defined below)
__global__ void k_onebody(const Det *din, const cdev *ain, size_t n, const NZ *nz, int nnz,
                          Det *out_d, cdev *out_a) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    Det d = din[i]; cdev c = ain[i]; size_t base = i * (size_t)nnz;
    for (int t = 0; t < nnz; ++t) {
        int p = nz[t].p, q = nz[t].q; cdev mpq = nz[t].mpq; Det od; cdev oa;
        if (!((d >> q) & 1)) { od = 0; oa = cdev(0,0); }
        else if (p == q)     { od = d; oa = mpq * c; }
        else if ((d >> p) & 1) { od = 0; oa = cdev(0,0); }
        else { int sgn = (pc_below(d,q)&1)?-1:1; Det d1 = d ^ dbit(q); sgn *= (pc_below(d1,p)&1)?-1:1;
               od = d1 | dbit(p); oa = (double)sgn * mpq * c; }
        out_d[base + t] = od; out_a[base + t] = oa;
    }
}
#ifdef DET64
// ---- fused one-body (FUSED1B=1, DET64 build): generate and hash-accumulate in one pass, without the n*nnz candidate buffer;
//      memory scales with the unique output determinants. Exact. ----
__device__ __forceinline__ void hash_accum(unsigned long long key, double re, double im,
        unsigned long long *hkey, double *hre, double *him, size_t cap, int *overflow) {
    size_t slot=splitmix64(key)&(cap-1); int probes=0;
    for(;;){
        unsigned long long cur=hkey[slot];
        if(cur!=key){
            if(cur!=HASH_EMPTY){ slot=(slot+1)&(cap-1); if(++probes>4096){*overflow=1;return;} continue; }  // cheap overflow (not O(cap))
            cur=atomicCAS(&hkey[slot],HASH_EMPTY,key);
            if(cur!=HASH_EMPTY&&cur!=key){ slot=(slot+1)&(cap-1); if(++probes>4096){*overflow=1;return;} continue; }
        }
        atomicAdd(&hre[slot],re); atomicAdd(&him[slot],im); return;
    }
}
__global__ void k_onebody_fused(const Det *din, const cdev *ain, size_t n, const NZ *nz, int nnz,
        unsigned long long *hkey, double *hre, double *him, size_t cap, int *overflow) {
    size_t i = blockIdx.x*(size_t)blockDim.x+threadIdx.x; if (i>=n) return;
    Det d=din[i]; cdev c=ain[i];
    for (int t=0;t<nnz;++t){
        int p=nz[t].p,q=nz[t].q; cdev mpq=nz[t].mpq; Det od; cdev oa;
        if (!((d>>q)&1)) continue;
        else if (p==q) { od=d; oa=mpq*c; }
        else if ((d>>p)&1) continue;
        else { int sgn=(pc_below(d,q)&1)?-1:1; Det d1=d^dbit(q); sgn*=(pc_below(d1,p)&1)?-1:1; od=d1|dbit(p); oa=(double)sgn*mpq*c; }
        hash_accum((unsigned long long)od,(double)oa.real(),(double)oa.imag(),hkey,hre,him,cap,overflow);
    }
}
// shared FILE-scope device hash table for ALL fused applies (onebody + rank1). grow-on-demand, never freed.
static unsigned long long *g_hkey=nullptr; static double *g_hre=nullptr,*g_him=nullptr; static size_t g_hcap=0; static int *g_hof=nullptr;
static void hash_alloc(size_t need){
    if(!g_hof) CUCHK(cudaMalloc(&g_hof,sizeof(int)));
    if(need>g_hcap){ if(g_hkey)cudaFree(g_hkey); if(g_hre)cudaFree(g_hre); if(g_him)cudaFree(g_him);
        CUCHK(cudaMalloc(&g_hkey,need*8)); CUCHK(cudaMalloc(&g_hre,need*8)); CUCHK(cudaMalloc(&g_him,need*8)); g_hcap=need; }
}
static void hash_clear(){
    thrust::fill(thrust::device_ptr<unsigned long long>(g_hkey),thrust::device_ptr<unsigned long long>(g_hkey)+g_hcap,HASH_EMPTY);
    thrust::fill(thrust::device_ptr<double>(g_hre),thrust::device_ptr<double>(g_hre)+g_hcap,0.0);
    thrust::fill(thrust::device_ptr<double>(g_him),thrust::device_ptr<double>(g_him)+g_hcap,0.0);
    CUCHK(cudaMemset(g_hof,0,sizeof(int)));
}
static int hash_overflowed(){ int of=0; CUCHK(cudaMemcpy(&of,g_hof,sizeof(int),cudaMemcpyDeviceToHost)); return of; }
static DState hash_compact(double tol){
    double t2=tol*tol; size_t cap=g_hcap; DState out;
    thrust::device_vector<unsigned long long> ck(cap); thrust::device_vector<double> cre(cap),cim(cap);
    auto zin =thrust::make_zip_iterator(thrust::make_tuple(thrust::device_ptr<unsigned long long>(g_hkey),  thrust::device_ptr<double>(g_hre),  thrust::device_ptr<double>(g_him)));
    auto zinE=thrust::make_zip_iterator(thrust::make_tuple(thrust::device_ptr<unsigned long long>(g_hkey)+cap,thrust::device_ptr<double>(g_hre)+cap,thrust::device_ptr<double>(g_him)+cap));
    auto zout=thrust::make_zip_iterator(thrust::make_tuple(ck.begin(),cre.begin(),cim.begin()));
    auto ze=thrust::copy_if(zin,zinE,zout,SlotKeep{t2}); size_t k=ze-zout;
    out.d.resize(k); out.a.resize(k);
    thrust::transform(ck.begin(),ck.begin()+k,out.d.begin(),KeyToDet());
    auto vb=thrust::make_zip_iterator(thrust::make_tuple(cre.begin(),cim.begin()));
    thrust::transform(vb,vb+k,out.a.begin(),MakeCdev());
    thrust::sort_by_key(out.d.begin(),out.d.end(),out.a.begin());
    return out;
}
static size_t fused_hcapf(){ static size_t f=getenv("HCAPF")?(size_t)atol(getenv("HCAPF")):32; return f; }
static DState apply_onebody_fused_gpu(const thrust::device_vector<NZ> &d_nz, const DState &s, double tol=1e-14){
    size_t n=s.size(); int nnz=(int)d_nz.size(); if(!n||!nnz) return DState();
    size_t need=1; while(need<fused_hcapf()*n)need<<=1;
    for(;;){ hash_alloc(need); hash_clear(); int tpb=128; size_t bl=(n+tpb-1)/tpb;
        k_onebody_fused<<<bl,tpb>>>(thrust::raw_pointer_cast(s.d.data()),thrust::raw_pointer_cast(s.a.data()),n,
            thrust::raw_pointer_cast(d_nz.data()),nnz,g_hkey,g_hre,g_him,g_hcap,g_hof);
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
        if(!hash_overflowed())break; need=g_hcap<<1; }
    return hash_compact(tol);
}
// rank-1 fused: annih sum_o v[o] c_o  /  create sum_o conj(v[o]) c_o^dag, hash-accumulated (no n*L buffer)
__global__ void k_rank1_fused(int create, const Det *din, const cdev *ain, size_t n, const cdev *v, int L, double tol,
        unsigned long long *hkey, double *hre, double *him, size_t cap, int *overflow){
    size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; if(i>=n) return;
    Det d=din[i]; cdev c=ain[i];
    for(int o=0;o<L;++o){ Det od; cdev oa;
        if(create){ if((d>>o)&1) continue; cdev vp=thrust::conj(v[o]); if(thrust::abs(vp)<=tol) continue;
            int sgn=(pc_below(d,o)&1)?-1:1; od=d|dbit(o); oa=(double)sgn*vp*c; }
        else { if(!((d>>o)&1)) continue; cdev vq=v[o]; if(thrust::abs(vq)<=tol) continue;
            int sgn=(pc_below(d,o)&1)?-1:1; od=d^dbit(o); oa=(double)sgn*vq*c; }
        hash_accum((unsigned long long)od,(double)oa.real(),(double)oa.imag(),hkey,hre,him,cap,overflow);
    }
}
static DState apply_rank1_fused_gpu(bool create, const thrust::device_vector<cdev> &v, int L, const DState &s, double tol=1e-14){
    size_t n=s.size(); if(!n) return DState();
    size_t need=1; while(need<fused_hcapf()*n)need<<=1;
    for(;;){ hash_alloc(need); hash_clear(); int tpb=128; size_t bl=(n+tpb-1)/tpb;
        k_rank1_fused<<<bl,tpb>>>(create?1:0,thrust::raw_pointer_cast(s.d.data()),thrust::raw_pointer_cast(s.a.data()),n,
            thrust::raw_pointer_cast(v.data()),L,tol,g_hkey,g_hre,g_him,g_hcap,g_hof);
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
        if(!hash_overflowed())break; need=g_hcap<<1; }
    return hash_compact(tol);
}
#endif

// Chunked candidate generation: the one-body matrix in the frame is dense (up to L^2 = 5184 nonzeros at 6x6), so generating all
// n*nnz candidates at once would need about 21 GB at n = 128k although the state itself is a few MB. The determinants are
// processed in chunks: the peak is chunk*nnz candidates; every chunk is reduced and appended, and a final reduce merges them.
static DState apply_onebody_gpu(const thrust::device_vector<NZ> &d_nz, const DState &s) {
#ifdef DET64
    { static int uf = getenv("FUSED1B") ? atoi(getenv("FUSED1B")) : 0;
      if (uf) return apply_onebody_fused_gpu(d_nz, s); }            // FUSED1B=1
#endif
    size_t n = s.size(); int nnz = (int)d_nz.size(); DState out;
    if (n == 0 || nnz == 0) return out;
    if (g_twopass) return apply_onebody_twopass_gpu(d_nz, s);       // TWOPASS=1
    // CANDCAP: candidate buffer per chunk, default 1e8 entries (3.2 GB at 32 B, about twice that with the sort's scratch)
    size_t CAND_CAP = getenv("CANDCAP") ? (size_t)atol(getenv("CANDCAP")) : 100000000UL;
    size_t CHUNK = std::max((size_t)1, CAND_CAP / (size_t)nnz);
    int tpb = 128;
    for (size_t off = 0; off < n; off += CHUNK) {
        size_t cn = std::min(CHUNK, n - off);
        static DState cand; cand.resize(cn * (size_t)nnz);   // persistent scratch: no allocation per chunk
        size_t blocks = (cn + tpb - 1) / tpb;
        k_onebody<<<blocks, tpb>>>(thrust::raw_pointer_cast(s.d.data()) + off,
            thrust::raw_pointer_cast(s.a.data()) + off, cn,
            thrust::raw_pointer_cast(d_nz.data()), nnz,
            thrust::raw_pointer_cast(cand.d.data()), thrust::raw_pointer_cast(cand.a.data()));
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
        gpu_sort_reduce(cand, g_droptol); // reduce + DROPTOL filter this chunk (bounds the expanded intermediate)
        dappend(out, cand);              // accumulate reduced chunk
        if (g_fused_cap) {                                    // FUSED: cap the accumulated candidates during generation
            if (out.size() > g_fused_cap) { gpu_sort_reduce(out); if (out.size() > g_fused_cap) trim_amp_gpu(out, g_fused_cap); }
        } else if (out.size() > 200000000UL) gpu_sort_reduce(out);   // bound accumulated size < INT_MAX (large untruncated runs)
    }
    gpu_sort_reduce(out);                // final merge across chunks
    return out;
}

// ---- threshold-first expansion (TWOPASS=1) -----------------------------------------------------
// Pass 1: histogram of the candidate |amp|^2 in 256 power-of-two bins; no candidate is stored.
// The host then picks the threshold thr2 = lower edge of the lowest bin taken when the bins are filled from the top up to
// TPBUDGET candidates (default 8 n per application). The emit buffer is sized from the histogram, so it cannot overflow;
// thr2 is never below droptol^2.
// Pass 2: regenerate, emit only |amp|^2 >= thr2 through an atomic counter, then one sort_reduce.
// Unlike the default path the threshold acts on single candidates, before duplicates are merged.
__global__ void k_rank1_hist(int create, const Det *din, const cdev *ain, size_t n, const cdev *v, int L,
                             double tol2, unsigned long long *hist){
    __shared__ unsigned long long sh[256];
    for (int b = threadIdx.x; b < 256; b += blockDim.x) sh[b] = 0;
    __syncthreads();
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        Det d = din[i]; cdev c = ain[i];
        double c2 = (double)c.real()*c.real() + (double)c.imag()*c.imag();
        for (int q = 0; q < L; ++q) {
            bool app = create ? !((d>>q)&1) : ((d>>q)&1); if (!app) continue;
            cdev vq = v[q]; double v2 = (double)vq.real()*vq.real() + (double)vq.imag()*vq.imag();
            double a2 = v2*c2; if (a2 <= tol2) continue;
            int e; frexp(a2, &e); int bin = e + 200; bin = bin < 0 ? 0 : (bin > 255 ? 255 : bin);
            atomicAdd(&sh[bin], 1ULL);
        }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += blockDim.x) if (sh[b]) atomicAdd(&hist[b], sh[b]);
}
__global__ void k_rank1_emit(int create, const Det *din, const cdev *ain, size_t n, const cdev *v, int L,
                             double thr2, double tol2, Det *od, cdev *oa, unsigned long long *ctr, size_t cap){
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    Det d = din[i]; cdev c = ain[i];
    double c2 = (double)c.real()*c.real() + (double)c.imag()*c.imag();
    for (int q = 0; q < L; ++q) {
        bool app = create ? !((d>>q)&1) : ((d>>q)&1); if (!app) continue;
        cdev vq = create ? thrust::conj(v[q]) : v[q];
        double v2 = (double)vq.real()*vq.real() + (double)vq.imag()*vq.imag();
        double a2 = v2*c2; if (a2 <= tol2 || a2 < thr2) continue;
        int sgn = (pc_below(d,q)&1) ? -1 : 1;
        unsigned long long pos = atomicAdd(ctr, 1ULL); if (pos >= cap) return;
        od[pos] = create ? (d | dbit(q)) : (d ^ dbit(q));
        oa[pos] = (double)sgn * vq * c;
    }
}
// pick thr2 from the histogram: take the highest bins until the next one would exceed the budget (at least one non-empty bin).
// Returns thr2 (lower edge of the last bin taken) and the exact number of candidates to emit.
static double tp_pick_threshold(thrust::device_vector<unsigned long long> &dh, size_t budget,
                                double droptol2, size_t &count_out){
    std::vector<unsigned long long> h(256);
    thrust::copy(dh.begin(), dh.end(), h.begin());
    unsigned long long cum = 0; int b = 255; int last = 256;
    for (; b >= 0; --b) {
        if (h[b] == 0) continue;
        if (cum > 0 && cum + h[b] > budget) break;
        cum += h[b]; last = b;
        if (cum > budget) break;                       // single huge bin: take it, stop
    }
    count_out = (size_t)cum;
    double thr2 = (last <= 0) ? 0.0 : ldexp(1.0, last - 1 - 200);  // lower edge of last included bin
    return thr2 > droptol2 ? thr2 : droptol2;
}
// onebody variants (same pattern; candidate rule of k_onebody)
__global__ void k_onebody_hist(const Det *din, const cdev *ain, size_t n, const NZ *nz, int nnz,
                               double tol2, unsigned long long *hist){
    __shared__ unsigned long long sh[256];
    for (int b = threadIdx.x; b < 256; b += blockDim.x) sh[b] = 0;
    __syncthreads();
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        Det d = din[i]; cdev c = ain[i];
        double c2 = (double)c.real()*c.real() + (double)c.imag()*c.imag();
        for (int t = 0; t < nnz; ++t) {
            int p = nz[t].p, q = nz[t].q;
            if (!((d>>q)&1)) continue;
            if (p != q && ((d>>p)&1)) continue;
            cdev m = nz[t].mpq; double m2 = (double)m.real()*m.real() + (double)m.imag()*m.imag();
            double a2 = m2*c2; if (a2 <= tol2) continue;
            int e; frexp(a2, &e); int bin = e + 200; bin = bin < 0 ? 0 : (bin > 255 ? 255 : bin);
            atomicAdd(&sh[bin], 1ULL);
        }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += blockDim.x) if (sh[b]) atomicAdd(&hist[b], sh[b]);
}
__global__ void k_onebody_emit(const Det *din, const cdev *ain, size_t n, const NZ *nz, int nnz,
                               double thr2, double tol2, Det *od, cdev *oa, unsigned long long *ctr, size_t cap){
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    Det d = din[i]; cdev c = ain[i];
    double c2 = (double)c.real()*c.real() + (double)c.imag()*c.imag();
    for (int t = 0; t < nnz; ++t) {
        int p = nz[t].p, q = nz[t].q;
        if (!((d>>q)&1)) continue;
        if (p != q && ((d>>p)&1)) continue;
        cdev m = nz[t].mpq; double m2 = (double)m.real()*m.real() + (double)m.imag()*m.imag();
        double a2 = m2*c2; if (a2 <= tol2 || a2 < thr2) continue;
        Det nd; cdev na;
        if (p == q) { nd = d; na = m * c; }
        else { int sgn = (pc_below(d,q)&1)?-1:1; Det d1 = d ^ dbit(q); sgn *= (pc_below(d1,p)&1)?-1:1;
               nd = d1 | dbit(p); na = (double)sgn * m * c; }
        unsigned long long pos = atomicAdd(ctr, 1ULL); if (pos >= cap) return;
        od[pos] = nd; oa[pos] = na;
    }
}
static DState apply_onebody_twopass_gpu(const thrust::device_vector<NZ> &d_nz, const DState &s){
    size_t n = s.size(); int nnz = (int)d_nz.size(); DState out;
    double t0 = g_profile?prof_ms():0;
    double tol2 = g_droptol*g_droptol;
    static thrust::device_vector<unsigned long long> dh(256);
    thrust::fill(dh.begin(), dh.end(), 0ULL);
    size_t bl = (n + 127)/128;
    k_onebody_hist<<<bl,128>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), n,
                               thrust::raw_pointer_cast(d_nz.data()), nnz, tol2, thrust::raw_pointer_cast(dh.data()));
    CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
    static size_t tpb_env = getenv("TPBUDGET") ? (size_t)atol(getenv("TPBUDGET")) : 0;
    size_t budget = tpb_env ? tpb_env : g_tp_budget_mult*n;
    size_t cnt; double thr2 = tp_pick_threshold(dh, budget, tol2, cnt);
    out.resize(cnt);
    static thrust::device_vector<unsigned long long> dctr(1);
    dctr[0] = 0ULL;
    if (cnt) {
        k_onebody_emit<<<bl,128>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), n,
                                   thrust::raw_pointer_cast(d_nz.data()), nnz, thr2, tol2,
                                   thrust::raw_pointer_cast(out.d.data()), thrust::raw_pointer_cast(out.a.data()),
                                   thrust::raw_pointer_cast(dctr.data()), cnt);
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
    }
    unsigned long long got = dctr[0]; if ((size_t)got < cnt) out.resize((size_t)got);
    double t1 = g_profile?prof_ms():0; if(g_profile) g_t_onebody += t1-t0;
    gpu_sort_reduce(out, g_droptol);
    if(g_profile) g_t_sort += prof_ms()-t1;
    return out;
}
// ---- rank-1 annih/create:  b_i = sum_q v[q] a_q  ;  b_i^d = sum_p conj(v[p]) a_p^d ---------------
__global__ void k_annih(const Det *din, const cdev *ain, size_t n, const cdev *v, int L, double tol,
                        Det *out_d, cdev *out_a) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    Det d = din[i]; cdev c = ain[i];
    for (int q = 0; q < L; ++q) {                 // transposed write q*n+i -> coalesced across the warp
        Det od; cdev oa;
        if (!((d >> q) & 1)) { od = 0; oa = cdev(0,0); }
        else { cdev vq = v[q]; if (thrust::abs(vq) <= tol) { od = 0; oa = cdev(0,0); }
            else { int sgn = (pc_below(d,q)&1)?-1:1; od = d ^ dbit(q); oa = (double)sgn * vq * c; } }
        out_d[(size_t)q*n + i] = od; out_a[(size_t)q*n + i] = oa;
    }
}
__global__ void k_create(const Det *din, const cdev *ain, size_t n, const cdev *v, int L, double tol,
                         Det *out_d, cdev *out_a) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    Det d = din[i]; cdev c = ain[i];
    for (int p = 0; p < L; ++p) {                 // transposed write p*n+i -> coalesced across the warp
        Det od; cdev oa;
        if ((d >> p) & 1) { od = 0; oa = cdev(0,0); }
        else { cdev vp = thrust::conj(v[p]); if (thrust::abs(vp) <= tol) { od = 0; oa = cdev(0,0); }
            else { int sgn = (pc_below(d,p)&1)?-1:1; od = d | dbit(p); oa = (double)sgn * vp * c; } }
        out_d[(size_t)p*n + i] = od; out_a[(size_t)p*n + i] = oa;
    }
}
static DState apply_rank1_gpu(bool create, const thrust::device_vector<cdev> &v, int L, const DState &s,
                              double tol = 1e-14) {
    size_t n = s.size(); DState out; if (n == 0) return out;
#ifdef DET64
    { static int uf = getenv("FUSEDR1") ? atoi(getenv("FUSEDR1")) : 0;
      if (uf) return apply_rank1_fused_gpu(create, v, L, s, tol); }   // FUSEDR1=1
#endif
    if (g_twopass) {                                   // TWOPASS=1: histogram, threshold, compact emit, one sort
        double ta = g_profile?prof_ms():0;
        double gd = std::max(tol, g_droptol), tol2 = gd*gd;
        static thrust::device_vector<unsigned long long> dh(256);
        thrust::fill(dh.begin(), dh.end(), 0ULL);
        size_t bl = (n + 127)/128;
        k_rank1_hist<<<bl,128>>>(create?1:0, thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()),
                                 n, thrust::raw_pointer_cast(v.data()), L, tol2, thrust::raw_pointer_cast(dh.data()));
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
        static size_t tpb_env = getenv("TPBUDGET") ? (size_t)atol(getenv("TPBUDGET")) : 0;
        size_t budget = tpb_env ? tpb_env : g_tp_budget_mult*n;
        size_t cnt; double thr2 = tp_pick_threshold(dh, budget, tol2, cnt);
        double tb = g_profile?prof_ms():0; if(g_profile) g_t_rk_kernel += tb-ta;
        out.resize(cnt);
        static thrust::device_vector<unsigned long long> dctr(1);
        dctr[0] = 0ULL;
        if (cnt) {
            k_rank1_emit<<<bl,128>>>(create?1:0, thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()),
                                     n, thrust::raw_pointer_cast(v.data()), L, thr2, tol2,
                                     thrust::raw_pointer_cast(out.d.data()), thrust::raw_pointer_cast(out.a.data()),
                                     thrust::raw_pointer_cast(dctr.data()), cnt);
            CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
        }
        unsigned long long got = dctr[0]; if ((size_t)got < cnt) out.resize((size_t)got);
        double tc = g_profile?prof_ms():0; if(g_profile) g_t_rk_kernel += tc-tb;
        gpu_sort_reduce(out, g_droptol);
        if(g_profile) g_t_rk_sort += prof_ms()-tc;
        return out;
    }
    // chunked like apply_onebody_gpu: the candidate buffer is bounded by CANDCAP, not n*L
    static size_t CAND_CAP = getenv("CANDCAP") ? (size_t)atol(getenv("CANDCAP")) : 100000000UL;
    size_t CHUNK = std::max((size_t)1, CAND_CAP / (size_t)L);
    int tpb = 128, nchunk = 0;
    for (size_t off = 0; off < n; off += CHUNK) {
        size_t cn = std::min(CHUNK, n - off); ++nchunk;
        double ta = g_profile?prof_ms():0;
        static DState cand; cand.resize(cn * (size_t)L);   // persistent scratch: thrust reallocates only on growth
        double tb = g_profile?prof_ms():0; if(g_profile) g_t_rk_alloc += tb-ta;  // (so this function is not reentrant)
        size_t blocks = (cn + tpb - 1) / tpb;
        if (create) k_create<<<blocks,tpb>>>(thrust::raw_pointer_cast(s.d.data())+off, thrust::raw_pointer_cast(s.a.data())+off,
            cn, thrust::raw_pointer_cast(v.data()), L, tol, thrust::raw_pointer_cast(cand.d.data()), thrust::raw_pointer_cast(cand.a.data()));
        else        k_annih <<<blocks,tpb>>>(thrust::raw_pointer_cast(s.d.data())+off, thrust::raw_pointer_cast(s.a.data())+off,
            cn, thrust::raw_pointer_cast(v.data()), L, tol, thrust::raw_pointer_cast(cand.d.data()), thrust::raw_pointer_cast(cand.a.data()));
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
        double tc = g_profile?prof_ms():0; if(g_profile) g_t_rk_kernel += tc-tb;
        gpu_sort_reduce(cand, g_droptol);  // reduce + DROPTOL filter (bounds the expanded intermediate)
        if(g_profile) g_t_rk_sort += prof_ms()-tc;
        dappend(out, cand);
        if (g_fused_cap) {                                    // FUSED: cap the accumulated candidates during generation
            if (out.size() > g_fused_cap) { gpu_sort_reduce(out); if (out.size() > g_fused_cap) trim_amp_gpu(out, g_fused_cap); }
        } else if (out.size() > 200000000UL) gpu_sort_reduce(out);   // bound accumulated size < INT_MAX (large untruncated runs)
    }
    if (nchunk > 1) { double tf=g_profile?prof_ms():0; gpu_sort_reduce(out); if(g_profile) g_t_rk_sort += prof_ms()-tf; }
    return out;
}

// scale all amps by scalar g (real)
__global__ void k_scale(cdev *a, size_t n, double g) {
    size_t i = blockIdx.x*(size_t)blockDim.x+threadIdx.x; if (i<n) a[i]*=(areal)g;
}
static void gpu_scale(DState &s, double g) {
    size_t n=s.size(); if(!n) return; int tpb=128; size_t bl=(n+tpb-1)/tpb;
    k_scale<<<bl,tpb>>>(thrust::raw_pointer_cast(s.a.data()), n, g); CUCHK(cudaDeviceSynchronize());
}
// gpu_normalize scales the state to <psi|psi> = 1 and returns the squared norm before
struct AmpNormSq { __host__ __device__ double operator()(const cdev &v) const { return v.real()*v.real()+v.imag()*v.imag(); } };
// <psi|psi> = sum |a|^2 (no scaling). Named functor: transform_reduce needs the return type on the host.
static double gpu_norm2(const DState &s) {
    if (!s.size()) return 0;
    return thrust::transform_reduce(thrust::device, s.a.begin(), s.a.end(), AmpNormSq(), 0.0, thrust::plus<double>());
}
static double gpu_normalize(DState &s) {
    double n2 = gpu_norm2(s);
    if (n2 > 0) gpu_scale(s, 1.0/std::sqrt(n2));
    return n2;
}

// keep the M entries with the largest score (ties keep the input order), then restore det order. A 4-byte index is sorted and the list
// gathered: sorting zip(det, amplitude) uses the copy described in list_limits.cuh, which kept the largest amplitudes twice for M > 2^27.
struct DetNotAscending { __host__ __device__ bool operator()(const Det &a, const Det &b) const { return !(a < b); } };
static void keep_top_gpu(DState &s, thrust::device_vector<double> &score, size_t M) {
    const size_t n = s.size(); if (n <= M) return;
    pt_check_len(n, PT_LIST_MAX, "list to trim");
    thrust::device_vector<uint32_t> idx(n); thrust::sequence(idx.begin(), idx.end());
    thrust::stable_sort_by_key(score.begin(), score.end(), idx.begin(), thrust::greater<double>());
    { DState t; t.resize(M);
      thrust::gather(idx.begin(), idx.begin() + M, s.d.begin(), t.d.begin()); thrust::gather(idx.begin(), idx.begin() + M, s.a.begin(), t.a.begin());
      s.d.swap(t.d); s.a.swap(t.a); }
    thrust::sort_by_key(s.d.begin(), s.d.end(), s.a.begin());                        // restore det order
    if (M < 2) return;                                                               // every det once, ascending (one pass over M)
    const size_t bad = thrust::inner_product(s.d.begin(), s.d.end() - 1, s.d.begin() + 1, (size_t)0, thrust::plus<size_t>(), DetNotAscending());
    if (bad) { fprintf(stderr, "[limits] trim of %zu to %zu entries: %zu out of order or repeated, stopping (exit 4)\n", n, M, bad); exit(4); }
}
// trim to top-M by |amp|, then restore det-sorted order.
static void trim_amp_gpu(DState &s, size_t M) {
    size_t n = s.size(); if (n <= M) return;
    thrust::device_vector<double> nrm(n);
    thrust::transform(s.a.begin(), s.a.end(), nrm.begin(),
        [] __device__ (const cdev &v){ return v.real()*v.real()+v.imag()*v.imag(); });
    keep_top_gpu(s, nrm, M);                                          // ties keep det order (deterministic)
}

// ---- rdm1_orbital: g(p,q) via device binary-search partner lookup ------------------------------
__device__ __forceinline__ long dlower(const Det *arr, long n, Det key) {
    long lo = 0, hi = n;
    while (lo < hi) { long mid = (lo + hi) >> 1; if (arr[mid] < key) lo = mid + 1; else hi = mid; }
    return lo;
}
// Deterministic accumulation: every contribution is rounded to a 64-bit fixed-point integer (scale 2^56 / s, s = smallest power of
// two >= max(1, norm^2)) and added with an integer atomic. |g| and every partial sum are at most norm^2 <= s, i.e. 2^56 units, which
// leaves a factor 2^7 below the int64 limit. Integer addition is associative, so g is bit-identical whatever the thread order; the
// rounding is at most 2^-57 s per term, the level of double rounding itself. With floating-point atomics the frame, and hence the
// kept set at a near-tied cut, would depend on the thread schedule.
__device__ __forceinline__ void fx_add(unsigned long long *g, double v, double scale) {
    atomicAdd(g, (unsigned long long)(long long)llrint(v * scale)); }
__global__ void k_rdm1(const Det *dd, const cdev *da, long n, int L, unsigned long long *g /*2*L*L*/, double scale) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    Det d = dd[i]; cdev c = da[i];
    for (int q = 0; q < L; ++q) {
        if (!((d >> q) & 1)) continue;
        fx_add(&g[2*(q*L+q)], c.real()*c.real() + c.imag()*c.imag(), scale);     // diagonal n_q (real)
        int sgn0 = (pc_below(d,q)&1)?-1:1; Det d1 = d ^ dbit(q);
        for (int p = 0; p < L; ++p) {
            if (p == q || ((d >> p) & 1)) continue;
            int sgn = sgn0 * ((pc_below(d1,p)&1)?-1:1);
            Det partner = d1 | dbit(p);
            long idx = dlower(dd, n, partner);
            if (idx < n && dd[idx] == partner) {
                cdev contrib = thrust::conj(da[idx]) * ((double)sgn * c);     // gloc(p,q) += conj(cp)*sgn*c
                fx_add(&g[2*(p*L+q)],   contrib.real(), scale);
                fx_add(&g[2*(p*L+q)+1], contrib.imag(), scale);
            }
        }
    }
}
// returns host LxL matrix (row-major) as vector<chost>. State must be det-sorted.
static std::vector<chost> rdm1_gpu(const DState &s, int L) {
    long n = (long)s.size();
    thrust::device_vector<unsigned long long> g(2*(size_t)L*L, 0ULL);
    double sc = 1; { double n2 = gpu_norm2(s); while (sc < n2) sc *= 2; }      // power of two >= norm^2
    const double scale = std::ldexp(1.0, 56) / sc;
    if (n) { int tpb = 128; long bl = (n + tpb - 1) / tpb;
        k_rdm1<<<bl,tpb>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), n, L,
                           thrust::raw_pointer_cast(g.data()), scale);
        CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize()); }
    thrust::host_vector<unsigned long long> hg = g;
    std::vector<chost> out((size_t)L*L);
    for (int i=0;i<L*L;++i) out[i] = chost((double)(long long)hg[2*i] / scale, (double)(long long)hg[2*i+1] / scale);
    return out;
}

// ---- TRIM=grow (experimental): keep the M configurations with the largest s_a = |c_a| + (h/dt) |c_a - c_a^start|, h = GROWH.
// c_a^start = amplitude of the same label at the start of the step (0 for a newborn). In the interaction picture the kinetic
// energy only rotates the orbitals, so labels persist across a step and (c_a - c_a^start)/dt is the growth rate of a.
// Ranking by amplitude alone freezes the kept set as dt -> 0 (a newborn has |c_a| ~ U dt); the growth term gives a newborn
// the amplitude it would reach over a fixed physical horizon h, independent of dt.
__global__ void k_growscore(const Det *d, const cdev *a, long n, const Det *d0, const cdev *a0, long n0, double hdt, double *score) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    Det key = d[i]; long j = dlower(d0, n0, key);
    cdev c0 = (j < n0 && d0[j] == key) ? a0[j] : cdev(0, 0);
    score[i] = thrust::abs(a[i]) + hdt * thrust::abs(a[i] - c0);
}
static void trim_grow_gpu(DState &s, const DState &s0, size_t M, double hdt) {   // s0 must be det-sorted
    size_t n = s.size(); if (n <= M) return;
    thrust::device_vector<double> score(n); int tpb = 128; long bl = ((long)n + tpb - 1) / tpb;
    k_growscore<<<bl, tpb>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), (long)n,
                             thrust::raw_pointer_cast(s0.d.data()), thrust::raw_pointer_cast(s0.a.data()), (long)s0.size(), hdt,
                             thrust::raw_pointer_cast(score.data()));
    CUCHK(cudaGetLastError());
    keep_top_gpu(s, score, M);
}

// ---- apply_2orbital: exact 2-orbital fermionic rotation by 2x2 unitary V2 on (p,q) --------------
__host__ __device__ __forceinline__ Det between_mask_d(int p, int q) {
    int lo = p<q?p:q, hi = p<q?q:p; return (dbit(hi)-1) ^ (dbit(lo+1)-1);
}
__global__ void k_2orb(const Det *dd, const cdev *da, long n, int p, int q, Det bmask,
                       cdev v00, cdev v01, cdev v10, cdev v11, cdev dphase, Det *od, cdev *oa) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    Det d = dd[i]; cdev c = da[i]; long b = 2*i;
    int bp = (d>>p)&1, bq = (d>>q)&1;
    if (!bp && !bq) { od[b]=d; oa[b]=c; od[b+1]=0; oa[b+1]=cdev(0,0); }
    else if (bp && bq) { od[b]=d; oa[b]=dphase*c; od[b+1]=0; oa[b+1]=cdev(0,0); }
    else { int sgn = (popcnt128(d&bmask)&1)?-1:1; Det dp = d ^ dbit(p) ^ dbit(q);
        if (bp && !bq) { od[b]=d; oa[b]=v00*c; od[b+1]=dp; oa[b+1]=(double)sgn*v01*c; }
        else           { od[b]=d; oa[b]=v11*c; od[b+1]=dp; oa[b+1]=(double)sgn*v10*c; } }
}
static DState apply_2orbital_gpu(const DState &s, int p, int q, const cdev V2[4]) {
    long n = (long)s.size(); DState out; if (!n) return out;
    cdev dphase = V2[0]*V2[3] - V2[1]*V2[2];
    out.resize(2*(size_t)n);
    int tpb = 128; long bl = (n + tpb - 1) / tpb;
    k_2orb<<<bl,tpb>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), n, p, q,
                       between_mask_d(p,q), V2[0],V2[1],V2[2],V2[3], dphase,
                       thrust::raw_pointer_cast(out.d.data()), thrust::raw_pointer_cast(out.a.data()));
    CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
    gpu_sort_reduce(out); return out;
}

// closed-form 2x2 Hermitian eigensolver: B=[[a,b],[conj(b),d]] (a,d real). Returns ascending eigvals
// and orthonormal eigenvectors as columns V2[0..3] (col-major: V2[0]=V(0,0),V2[1]=V(1,0),V2[2]=V(0,1),V2[3]=V(1,1)).
static void eigh2(chost a_, chost b, chost d_, chost V2[4]) {
    double a = a_.real(), d = d_.real();
    double tr = 0.5*(a+d), df = 0.5*(a-d), bb = std::abs(b);
    double r = std::sqrt(df*df + bb*bb);
    double l0 = tr - r;                                  // smaller eigenvalue (ascending)
    // eigenvector for l0:  (B - l0 I) v = 0 -> v ~ (b, l0 - a)  (or handle bb~0)
    chost v0a, v0b;
    if (bb > 1e-300) { v0a = b; v0b = chost(l0 - a, 0); }
    else { if (a <= d) { v0a = chost(1,0); v0b = chost(0,0); } else { v0a = chost(0,0); v0b = chost(1,0); } }
    double nrm = std::sqrt(std::norm(v0a) + std::norm(v0b)); v0a/=nrm; v0b/=nrm;
    // second eigenvector orthonormal: (-conj(v0b), conj(v0a))
    chost v1a = -std::conj(v0b), v1b = std::conj(v0a);
    V2[0]=v0a; V2[1]=v0b; V2[2]=v1a; V2[3]=v1b;          // columns = eigenvectors
}

// ---- TRIM=oclosed (experimental): amplitude core (FRAC*M, always kept) + partners that bridge the core through the observable.
// Aims at the pairs (a,b) of <O> = sum psi_a* O_ab psi_b: core = the FRAC*M largest |amp|; the others are ranked by
// |psi_d (O psi_core)_d|, so a determinant that connects core weight through O survives even if its own amplitude is small.
struct GeThr { double thr; __host__ __device__ bool operator()(double x) const { return x >= thr; } };
__global__ void k_oclosed_score(const Det *sd, const cdev *sa, const double *nrm, double thr, long n,
                                const Det *ocd, const cdev *oca, long no, double *score) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    double ai = thrust::abs(sa[i]);
    if (nrm[i] >= thr) { score[i] = 1e300; return; }                 // core det: always kept
    long idx = dlower(ocd, no, sd[i]); double br = 0.0;
    if (idx < no && ocd[idx] == sd[i]) br = ai * thrust::abs(oca[idx]);  // bridge weight |psi_d (O psi_core)_d|
    score[i] = br + 1e-308 * ai;                                     // amp tiebreak among zero-bridge dets
}
// applyO is a host closure (1-body or 2-body) that returns O|psi> on device (sorted/reduced).
static void trim_oclosed_gpu(DState &s, size_t M, const std::function<DState(const DState&)> &applyO, double frac) {
    size_t n = s.size(); if (M == 0 || n <= M) return;
    size_t coreN = (size_t)(frac * (double)M); if (coreN < 1) coreN = 1; if (coreN > n) coreN = n;
    thrust::device_vector<double> nrm(n);
    thrust::transform(s.a.begin(), s.a.end(), nrm.begin(), AmpNormSq());
    thrust::device_vector<double> snrm = nrm;                        // thr = coreN-th largest |amp|^2
    thrust::sort(snrm.begin(), snrm.end(), thrust::greater<double>());
    double thr; CUCHK(cudaMemcpy(&thr, thrust::raw_pointer_cast(snrm.data()) + (coreN - 1), sizeof(double), cudaMemcpyDeviceToHost));
    size_t cn = thrust::count_if(nrm.begin(), nrm.end(), GeThr{thr});   // amp core (|amp|^2 >= thr)
    DState core; core.d.resize(cn); core.a.resize(cn);
    auto zin  = thrust::make_zip_iterator(thrust::make_tuple(s.d.begin(), s.a.begin()));
    auto zout = thrust::make_zip_iterator(thrust::make_tuple(core.d.begin(), core.a.begin()));
    thrust::copy_if(zin, zin + n, nrm.begin(), zout, GeThr{thr});
    DState Ocore = applyO(core);                                     // O psi_core (1- or 2-body)
    thrust::device_vector<double> score(n);
    int tpb = 128; size_t bl = (n + tpb - 1) / tpb;
    k_oclosed_score<<<bl, tpb>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()),
        thrust::raw_pointer_cast(nrm.data()), thr, (long)n,
        thrust::raw_pointer_cast(Ocore.d.data()), thrust::raw_pointer_cast(Ocore.a.data()), (long)Ocore.size(),
        thrust::raw_pointer_cast(score.data()));
    CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
    keep_top_gpu(s, score, M);                                       // top-M by score
}

// <psi|phi> real part over matching dets (both sorted); used for 2-body <O>=Re<psi|O psi>.
__global__ void k_overlap(const Det *sd, const cdev *sa, long n, const Det *od, const cdev *oa, long no, double *out){
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
    long idx = dlower(od, no, sd[i]); double v = 0.0;
    if (idx < no && od[idx] == sd[i]) v = (thrust::conj(sa[i]) * oa[idx]).real();
    out[i] = v;
}
static double gpu_overlap_real(const DState &s, const DState &os){
    long n = s.size(); if (!n || !os.size()) return 0.0;
    thrust::device_vector<double> v(n); int tpb=128; long bl=(n+tpb-1)/tpb;
    k_overlap<<<bl,tpb>>>(thrust::raw_pointer_cast(s.d.data()), thrust::raw_pointer_cast(s.a.data()), n,
        thrust::raw_pointer_cast(os.d.data()), thrust::raw_pointer_cast(os.a.data()), (long)os.size(),
        thrust::raw_pointer_cast(v.data()));
    CUCHK(cudaGetLastError()); CUCHK(cudaDeviceSynchronize());
    return thrust::reduce(v.begin(), v.end(), 0.0);
}

// ---- applyH (Hubbard): kinetic onebody (h) + sum_pairs g * N_a N_b (paired rank-1) --------------
struct IPair { int a, b; double g; };
struct ModelG {
    int L; size_t icap;
    thrust::device_vector<NZ> d_nz;                       // h nonzeros
    std::vector<IPair> ipairs;
    std::vector<thrust::device_vector<cdev>> crow;        // C.row(i) on device
};
static DState applyH_gpu(const ModelG &H, const DState &s) {
    double t0 = g_profile?prof_ms():0;
    DState out = apply_onebody_gpu(H.d_nz, s);
    double t1 = g_profile?prof_ms():0; if(g_profile) g_t_onebody += t1-t0;
    for (auto &pr : H.ipairs) {
        DState x = apply_rank1_gpu(false, H.crow[pr.b], H.L, s);     // annih b
        x = apply_rank1_gpu(true,  H.crow[pr.b], H.L, x);            // create b
        if (H.icap) trim_amp_gpu(x, H.icap);
        x = apply_rank1_gpu(false, H.crow[pr.a], H.L, x);            // annih a
        x = apply_rank1_gpu(true,  H.crow[pr.a], H.L, x);            // create a
        gpu_scale(x, pr.g);
        dappend(out, x);
        if (g_fused_cap && out.size() > g_fused_cap) {              // FUSED: the interaction chain accumulates Ls
            gpu_sort_reduce(out);                                  // pair results into `out`; cap it inside the loop,
            if (out.size() > g_fused_cap) trim_amp_gpu(out, g_fused_cap);   // not only at the end
        }
    }
    double t2 = g_profile?prof_ms():0; if(g_profile) g_t_vchain += t2-t1;
    gpu_sort_reduce(out);
    if(g_profile) g_t_sort += prof_ms()-t2;
    return out;
}

// e^{-iH dt} by its Taylor series (step without IPSTEP). midcap bounds the spread of each term. `order` (ORDER, default 8) is the
// number of terms; with TAYLOR_TOL > 0 it is only the maximum, and the series stops once ||term_k|| < TAYLOR_TOL * ||s||, so the
// number of terms follows ||H|| dt.
static DState taylor_step_gpu(const ModelG &H, const DState &s, double dt, int order, size_t midcap = 0) {
    static double ttol = getenv("TAYLOR_TOL") ? atof(getenv("TAYLOR_TOL")) : 0.0;
    DState acc; dappend(acc, s);
    DState term; dappend(term, s);
    double ref2 = (ttol > 0) ? gpu_norm2(s) : 0.0;          // ||s||^2 (reference for the relative term threshold)
    for (int k = 1; k <= order; ++k) {
        DState Ht = applyH_gpu(H, term);
        cdev coef = cdev(0, (areal)(-dt)) / (areal)k;
        thrust::transform(Ht.a.begin(), Ht.a.end(), Ht.a.begin(),
            [coef] __device__ (const cdev &v){ return coef * v; });
        term.clear(); dappend(term, Ht);
        if (midcap) trim_amp_gpu(term, midcap);
        dappend(acc, term);
        if (ttol > 0 && gpu_norm2(term) < ttol * ttol * ref2) break;   // ||term_k|| < tol*||s|| -> converged
    }
    gpu_sort_reduce(acc);
    return acc;
}

// ================= CPU reference of the primitives (used by the DBG_GPU self-test) ================
using Entry = std::pair<Det, chost>;
using CState = std::vector<Entry>;
static void cpu_sort_reduce(CState &buf, double tol = 1e-14) {
    std::sort(buf.begin(), buf.end(), [](const Entry &a, const Entry &b){ return a.first < b.first; });
    size_t w = 0; for (size_t r = 0; r < buf.size();) { Det k = buf[r].first; chost acc = 0;
        while (r < buf.size() && buf[r].first == k) { acc += buf[r].second; ++r; }
        if (std::abs(acc) > tol) buf[w++] = {k, acc}; } buf.resize(w);
}
static CState cpu_onebody(const std::vector<NZ> &nz, const CState &s) {
    CState buf;
    for (auto &kv : s) { Det d = kv.first; chost c = kv.second;
        for (auto &t : nz) { int p=t.p,q=t.q; chost mpq(t.mpq.real(), t.mpq.imag());
            if (!((d>>q)&1)) continue;
            if (p==q) buf.push_back({d, mpq*c});
            else { if ((d>>p)&1) continue; int sgn=(pc_below(d,q)&1)?-1:1; Det d1=d^dbit(q); sgn*=(pc_below(d1,p)&1)?-1:1;
                buf.push_back({d1|dbit(p),(double)sgn*mpq*c}); } } }
    cpu_sort_reduce(buf); return buf;
}
static CState cpu_rank1(bool create, const std::vector<chost> &v, int L, const CState &s, double tol=1e-14) {
    CState buf;
    for (auto &kv : s) { Det d=kv.first; chost c=kv.second;
        if (create) { for (int p=0;p<L;++p){ if((d>>p)&1) continue; chost vp=std::conj(v[p]); if(std::abs(vp)<=tol)continue;
            int sgn=(pc_below(d,p)&1)?-1:1; buf.push_back({d|dbit(p),(double)sgn*vp*c}); } }
        else { for (int q=0;q<L;++q){ if(!((d>>q)&1)) continue; chost vq=v[q]; if(std::abs(vq)<=tol)continue;
            int sgn=(pc_below(d,q)&1)?-1:1; buf.push_back({d^dbit(q),(double)sgn*vq*c}); } } }
    cpu_sort_reduce(buf); return buf;
}
struct ModelC { int L; size_t icap; std::vector<NZ> nz; std::vector<IPair> ipairs; std::vector<std::vector<chost>> crow; };
static void cpu_trim(CState &s, size_t M) {
    if (s.size()<=M) return;
    std::nth_element(s.begin(), s.begin()+M, s.end(), [](const Entry&a,const Entry&b){return std::norm(a.second)>std::norm(b.second);});
    s.resize(M); std::sort(s.begin(),s.end(),[](const Entry&a,const Entry&b){return a.first<b.first;});
}
static CState cpu_applyH(const ModelC &H, const CState &s) {
    CState out = cpu_onebody(H.nz, s);
    for (auto &pr : H.ipairs) {
        CState x = cpu_rank1(false, H.crow[pr.b], H.L, s);
        x = cpu_rank1(true, H.crow[pr.b], H.L, x);
        if (H.icap) cpu_trim(x, H.icap);
        x = cpu_rank1(false, H.crow[pr.a], H.L, x);
        x = cpu_rank1(true, H.crow[pr.a], H.L, x);
        for (auto &kv:x) kv.second*=pr.g;
        for (auto &kv:x) out.push_back(kv);
    }
    cpu_sort_reduce(out); return out;
}

static const chost *cpu_find(const CState &s, Det d) {
    auto it = std::lower_bound(s.begin(), s.end(), d, [](const Entry &e, Det k){ return e.first < k; });
    return (it != s.end() && it->first == d) ? &it->second : nullptr;
}
static std::vector<chost> cpu_rdm1(const CState &s, int L) {
    std::vector<chost> g((size_t)L*L, chost(0,0));
    for (auto &kv : s) { Det d = kv.first; chost c = kv.second;
        for (int q=0;q<L;++q){ if(!((d>>q)&1)) continue;
            g[q*L+q] += std::conj(c)*c;
            int sgn0=(pc_below(d,q)&1)?-1:1; Det d1=d^dbit(q);
            for (int p=0;p<L;++p){ if(p==q||((d>>p)&1)) continue;
                int sgn=sgn0*((pc_below(d1,p)&1)?-1:1); const chost *cp=cpu_find(s, d1|dbit(p));
                if(cp) g[p*L+q] += std::conj(*cp)*((double)sgn*c); } } }
    return g;
}
static CState cpu_2orb(const CState &s, int p, int q, const chost V2[4]) {
    chost dphase = V2[0]*V2[3]-V2[1]*V2[2]; Det bmask = between_mask_d(p,q); CState buf;
    for (auto &kv : s) { Det d=kv.first; chost c=kv.second; int bp=(d>>p)&1, bq=(d>>q)&1;
        if(!bp&&!bq) buf.push_back({d,c});
        else if(bp&&bq) buf.push_back({d,dphase*c});
        else { int sgn=(popcnt128(d&bmask)&1)?-1:1; Det dp=d^dbit(p)^dbit(q);
            if(bp&&!bq){ buf.push_back({d,V2[0]*c}); buf.push_back({dp,(double)sgn*V2[1]*c}); }
            else       { buf.push_back({d,V2[3]*c}); buf.push_back({dp,(double)sgn*V2[2]*c}); } } }
    cpu_sort_reduce(buf); return buf;
}
static double gmaxdiff(const std::vector<chost>&a, const std::vector<chost>&b){ double mx=0;
    for(size_t i=0;i<a.size();++i) mx=std::max(mx,std::abs(a[i]-b[i])); return mx; }

static double compare(const DState &g, const CState &c) {
    thrust::host_vector<Det> hd = g.d; thrust::host_vector<cdev> ha = g.a;
    std::vector<Entry> gv(hd.size());
    for (size_t i=0;i<hd.size();++i) gv[i] = {hd[i], chost(ha[i].real(), ha[i].imag())};
    std::sort(gv.begin(), gv.end(), [](const Entry&a,const Entry&b){return a.first<b.first;});
    double mx = 0; size_t ng=0, nc=0;
    while (ng<gv.size() && nc<c.size()) {
        if (gv[ng].first==c[nc].first){ mx=std::max(mx,std::abs(gv[ng].second-c[nc].second)); ++ng; ++nc; }
        else if (gv[ng].first<c[nc].first){ mx=std::max(mx,std::abs(gv[ng].second)); ++ng; }
        else { mx=std::max(mx,std::abs(c[nc].second)); ++nc; }
    }
    for (;ng<gv.size();++ng) mx=std::max(mx,std::abs(gv[ng].second));
    for (;nc<c.size();++nc) mx=std::max(mx,std::abs(c[nc].second));
    return mx;
}

// ================= frame algebra on the host (C, one-body matrices) and the lattice driver =========
using HMat = std::vector<chost>;   // LxL row-major
static inline chost &AT(HMat &m, int L, int i, int j) { return m[(size_t)i*L+j]; }
static inline chost  AT(const HMat &m, int L, int i, int j) { return m[(size_t)i*L+j]; }

// h = C^dagger * tsite * C   (all LxL, host)
static HMat conj_T_C(const HMat &C, const HMat &tsite, int L) {
    HMat tmp((size_t)L*L, chost(0,0));         // tmp = tsite * C
    for (int i=0;i<L;++i) for (int k=0;k<L;++k){ chost t=AT(tsite,L,i,k); if(t==chost(0,0)) continue;
        for (int j=0;j<L;++j) tmp[(size_t)i*L+j]+= t*AT(C,L,k,j); }
    HMat h((size_t)L*L, chost(0,0));           // h = C^dagger * tmp
    for (int i=0;i<L;++i) for (int k=0;k<L;++k){ chost cc=std::conj(AT(C,L,k,i)); if(cc==chost(0,0)) continue;
        for (int j=0;j<L;++j) h[(size_t)i*L+j]+= cc*tmp[(size_t)k*L+j]; }
    return h;
}

// ============ model and observables ================================================================
// A model is a make_X(...) returning a ModelSpec (site-basis hopping matrix, density-density pairs, initial determinant); an
// observable is a make_O(...) returning an ObsSpec (site-basis one-body matrix O1site and / or density-density pairs). The time
// loop uses only these.
struct ModelSpec { int Lx,Ly,Ls,L; HMat tsite; std::vector<IPair> ipairs; Det init; std::vector<int> eps; };
struct ObsSpec   { std::string name; HMat O1site; std::vector<IPair> O2; bool has1=false, has2=false; };  // 1-body O1site and/or 2-body n_a n_b pairs

static ModelSpec make_hubbard(int Lx,int Ly,double U,double phi,double tk){
    ModelSpec m; m.Lx=Lx; m.Ly=Ly; m.Ls=Lx*Ly; m.L=2*m.Ls; int Ls=m.Ls, L=m.L;
    auto idx=[&](int x,int y){return y*Lx+x;}; auto so=[&](int site,int sp){return sp*Ls+site;};
    m.tsite.assign((size_t)L*L, chost(0,0));
    for(int y=0;y<Ly;++y) for(int x=0;x<Lx;++x){ int i=idx(x,y);
        if(x+1<Lx){int j=idx(x+1,y); chost ph=std::exp(chost(0.0,phi*y));   // x-bond Peierls phase e^{i phi y} (flux phi per plaquette, Landau gauge)
            for(int sp=0;sp<2;++sp){ AT(m.tsite,L,so(i,sp),so(j,sp))+=-tk*ph; AT(m.tsite,L,so(j,sp),so(i,sp))+=-tk*std::conj(ph);}}
        if(y+1<Ly){int j=idx(x,y+1); for(int sp=0;sp<2;++sp){ AT(m.tsite,L,so(i,sp),so(j,sp))+=-tk; AT(m.tsite,L,so(j,sp),so(i,sp))+=-tk;}} }
    for(int i=0;i<Ls;++i) m.ipairs.push_back({so(i,0),so(i,1),U});      // on-site U n_up n_dn
    m.init=0; m.eps.resize(Ls);
    for(int y=0;y<Ly;++y) for(int x=0;x<Lx;++x){ int i=idx(x,y); m.eps[i]=((x+y)&1)==0?1:-1;
        if(((x+y)&1)==0) m.init|=dbit(so(i,0)); else m.init|=dbit(so(i,1)); }   // Neel
    // HOLES="i,j,..." (site indices) or HOLES=center (site (Lx/2, Ly/2)): remove the electron of the Neel state at these sites.
    // Indices outside the lattice are ignored.
    if(const char* hs=getenv("HOLES")){ std::string s(hs); std::vector<int> sites;
        if(s=="center"){ sites.push_back(idx(Lx/2,Ly/2)); }
        else { std::stringstream ss(s); std::string tok; while(std::getline(ss,tok,',')) if(!tok.empty()) sites.push_back(atoi(tok.c_str())); }
        for(int h:sites){ if(h<0||h>=Ls) continue; int hx=h%Lx, hy=h/Lx; int sp=((hx+hy)&1)==0?0:1;
            m.init &= ~dbit(so(h,sp)); } }   // remove the occupied spin at each hole site
    return m;
}
static ObsSpec make_staggered_mag(const ModelSpec &m){                 // M_s = (1/Ls) sum_i eps_i (n_i,up - n_i,dn)
    ObsSpec o; o.name="Ms"; o.has1=true; o.O1site.assign((size_t)m.L*m.L, chost(0,0)); int Ls=m.Ls, L=m.L;
    auto so=[&](int site,int sp){return sp*Ls+site;};
    for(int i=0;i<Ls;++i){ AT(o.O1site,L,so(i,0),so(i,0))=chost((double)m.eps[i]/Ls,0);
                           AT(o.O1site,L,so(i,1),so(i,1))=chost(-(double)m.eps[i]/Ls,0); }
    return o;
}
// generic 1-body expectation in the current NO frame:  <O> = Re sum_pq g[p,q] (C^dag O1site C)[p,q]
static double expect_1body(const std::vector<chost> &g, const HMat &O_NO, int L){
    double m=0; for(int p=0;p<L;++p) for(int q=0;q<L;++q) m += (g[(size_t)p*L+q]*O_NO[(size_t)p*L+q]).real();
    return m;
}
// 2-body NN spin correlation:  (1/n_bonds) sum_<ij> Sz_i Sz_j,  Sz=(n_u-n_d)/2 -> 4 density-density pairs/bond.
static ObsSpec make_nn_szsz(const ModelSpec &m){
    ObsSpec o; o.name="SzSz"; o.has2=true; int Ls=m.Ls;
    auto idx=[&](int x,int y){return y*m.Lx+x;}; auto so=[&](int site,int sp){return sp*Ls+site;};
    std::vector<std::pair<int,int>> bonds;
    for(int y=0;y<m.Ly;++y) for(int x=0;x<m.Lx;++x){ int i=idx(x,y);
        if(x+1<m.Lx) bonds.push_back({i,idx(x+1,y)}); if(y+1<m.Ly) bonds.push_back({i,idx(x,y+1)}); }
    double w=0.25/std::max((size_t)1,bonds.size());
    for(auto&b:bonds){ int iu=so(b.first,0),id=so(b.first,1),ju=so(b.second,0),jd=so(b.second,1);
        o.O2.push_back({iu,ju, w}); o.O2.push_back({iu,jd,-w});
        o.O2.push_back({id,ju,-w}); o.O2.push_back({id,jd, w}); }
    return o;
}
// 2-body distance-d spin correlation: (1/n_pairs) sum over site pairs (i,j) at Manhattan distance EXACTLY d, Sz_i Sz_j.
// Same 4-term density-density pattern as make_nn_szsz (w=0.25/n_pairs; +,-,-,+). d=1 reproduces make_nn_szsz.
static ObsSpec make_szsz_dist(const ModelSpec &m, int d){
    ObsSpec o; o.name="SzSz"; o.has2=true; int Ls=m.Ls;
    auto idx=[&](int x,int y){return y*m.Lx+x;}; auto so=[&](int site,int sp){return sp*Ls+site;};
    std::vector<std::pair<int,int>> bonds;
    for(int y1=0;y1<m.Ly;++y1) for(int x1=0;x1<m.Lx;++x1)
        for(int y2=0;y2<m.Ly;++y2) for(int x2=0;x2<m.Lx;++x2){
            int i=idx(x1,y1), j=idx(x2,y2); if(i>=j) continue;   // unordered unique pairs
            if(std::abs(x1-x2)+std::abs(y1-y2)==d) bonds.push_back({i,j}); }
    double w=0.25/std::max((size_t)1,bonds.size());
    for(auto&b:bonds){ int iu=so(b.first,0),id=so(b.first,1),ju=so(b.second,0),jd=so(b.second,1);
        o.O2.push_back({iu,ju, w}); o.O2.push_back({iu,jd,-w});
        o.O2.push_back({id,ju,-w}); o.O2.push_back({id,jd, w}); }
    return o;
}
// average doublon density n_d = (1/Ls) sum_i n_{i,up} n_{i,down} (= <H_U> / (U Ls)), measured alongside the OBS observable; it never
// drives the selection.
static ObsSpec make_doublon(const ModelSpec &m){
    ObsSpec o; o.name="Nd"; o.has2=true; int Ls=m.Ls; auto so=[&](int site,int sp){return sp*Ls+site;};
    double w=1.0/std::max(1,Ls);
    for(int i=0;i<Ls;++i) o.O2.push_back({so(i,0),so(i,1), w});   // n_iu n_id, averaged over sites
    return o;
}
// O|s> for a 2-body density-density observable: sum_pairs g N_a N_b |s>  (same rank-1 chain as the Hubbard U term).
static DState applyObs_2body_gpu(const DState &s, const std::vector<IPair> &O2,
                                 const std::vector<thrust::device_vector<cdev>> &crow, int L){
    DState out;
    for (const auto &pr : O2){
        DState x = apply_rank1_gpu(false, crow[pr.b], L, s);   // annih b
        x = apply_rank1_gpu(true,  crow[pr.b], L, x);          // create b -> N_b s
        x = apply_rank1_gpu(false, crow[pr.a], L, x);          // annih a
        x = apply_rank1_gpu(true,  crow[pr.a], L, x);          // create a -> N_a N_b s
        gpu_scale(x, pr.g); dappend(out, x);
    }
    gpu_sort_reduce(out); return out;
}
// Scalar version: <s| sum_pairs g N_a N_b |s> computed pair by pair (overlap, then discard), so the peak memory is one pair's
// expansion instead of all pairs in one buffer. Same value as overlap(s, applyObs_2body_gpu(s)).
static double expect_2body_sum_gpu(const DState &s, const std::vector<IPair> &O2,
                                   const std::vector<thrust::device_vector<cdev>> &crow, int L){
    double tot=0;
    for (const auto &pr : O2){
        DState x = apply_rank1_gpu(false, crow[pr.b], L, s);
        x = apply_rank1_gpu(true,  crow[pr.b], L, x);
        x = apply_rank1_gpu(false, crow[pr.a], L, x);
        x = apply_rank1_gpu(true,  crow[pr.a], L, x);
        tot += pr.g * gpu_overlap_real(s, x);    // <s| N_a N_b |s>, scalar; x freed at loop end
    }
    return tot;
}

// rotate the determinant list to its natural orbitals by Jacobi sweeps of exact two-orbital rotations and update C (step without
// IPSTEP). Pairs with |g_pq| < othr * norm^2 are skipped; rcap bounds the list.
static void rotate_to_NO_gpu(DState &s, HMat &C, int L, int nsweeps, size_t rcap, double othr=1e-6) {
    for (int sweep=0; sweep<nsweeps; ++sweep) {
        std::vector<chost> g = rdm1_gpu(s, L);
        double nrm2 = gpu_norm2(s); if (nrm2 <= 0) nrm2 = 1;   // RELATIVE thresholds (g scales as nrm2) -> scale-invariant
        double offnorm=0; for(int p=0;p<L;++p) for(int q=0;q<L;++q) if(p!=q) offnorm+=std::norm(g[(size_t)p*L+q]);
        if (std::sqrt(offnorm) < 1e-7 * nrm2) break;
        for (int p=0;p<L;++p) for (int q=p+1;q<L;++q) {
            chost gpq = g[(size_t)p*L+q]; if (std::abs(gpq) < othr * nrm2) continue;
            chost V2[4]; eigh2(g[(size_t)p*L+p], gpq, g[(size_t)q*L+q], V2);   // V2 col-major: [0]=V00 [1]=V10 [2]=V01 [3]=V11
            // apply_2orbital_gpu wants ROW-major (v00,v01,v10,v11) -> swap the middle two
            cdev V2g[4] = { cdev(V2[0].real(),V2[0].imag()), cdev(V2[2].real(),V2[2].imag()),
                            cdev(V2[1].real(),V2[1].imag()), cdev(V2[3].real(),V2[3].imag()) };
            s = apply_2orbital_gpu(s, p, q, V2g);
            if (rcap && s.size() > 2*rcap) trim_amp_gpu(s, rcap);
            // C.col(p),C.col(q) <- columns * conj(V2)   (Vc = conj(V2))
            for (int i=0;i<L;++i){ chost cp=AT(C,L,i,p), cq=AT(C,L,i,q);
                AT(C,L,i,p)=cp*std::conj(V2[0])+cq*std::conj(V2[1]);
                AT(C,L,i,q)=cp*std::conj(V2[2])+cq*std::conj(V2[3]); }
            // analytic g <- R^dagger g R  (sparse 2-level: left-mult rows p,q then right-mult cols p,q)
            std::vector<chost> Mp(L), Mq(L);
            for (int k=0;k<L;++k){ chost gpk=g[(size_t)p*L+k], gqk=g[(size_t)q*L+k];
                Mp[k]=std::conj(V2[0])*gpk+std::conj(V2[1])*gqk; Mq[k]=std::conj(V2[2])*gpk+std::conj(V2[3])*gqk; }
            for (int k=0;k<L;++k){ g[(size_t)p*L+k]=Mp[k]; g[(size_t)q*L+k]=Mq[k]; }
            for (int k=0;k<L;++k){ chost gkp=g[(size_t)k*L+p], gkq=g[(size_t)k*L+q];
                g[(size_t)k*L+p]=gkp*V2[0]+gkq*V2[1]; g[(size_t)k*L+q]=gkp*V2[2]+gkq*V2[3]; }
        }
        if (rcap) trim_amp_gpu(s, rcap);
    }
}

#include "ip_step.cuh"
#include "wilson_proj.cuh"
#include "select_bfam.cuh"
#include "econs.cuh"
#include "local_ops.cuh"
#include "results.cuh"
#include "memguard.cuh"
#include "step_guard.cuh"
#include "statedump.cuh"
#include "protocol.cuh"
#include "protocol_run.cuh"

#ifndef PT_SRC_MD5
#define PT_SRC_MD5 "unknown"                       // tests/run_gates.sh passes the md5 of the concatenated sources
#endif
#define PT_VERSION "0.1.0"   // written into the output files
int main(int argc, char **argv) {
    fprintf(stderr, "[PathTube GPU engine %s, src md5 %s]\n", PT_VERSION, PT_SRC_MD5);
    g_res.open(argc, argv, (std::string(PT_VERSION) + "\n# src_md5 " + PT_SRC_MD5).c_str());
    if (getenv("DBG_GPU")) {
        // L adapts to Det width (DET64 cannot hold 72 orbitals -> use 60); tolerances adapt to AMP32 storage.
        int L = ((int)(8*sizeof(Det)) >= 72) ? 72 : 60, Npart = L/4; size_t Ndet = argc>1?atol(argv[1]):20000;
        const bool a32 = (sizeof(areal)==4);
        srand(12345);
        CState cs;
        for (size_t i=0;i<Ndet;++i){ Det d=0; int cnt=0;
            while(cnt<Npart){ int b=rand()%L; if(!((d>>b)&1)){ d|=dbit(b); ++cnt; } }
            double re=(rand()/(double)RAND_MAX)-0.5, im=(rand()/(double)RAND_MAX)-0.5; cs.push_back({d,chost(re,im)}); }
        cpu_sort_reduce(cs);
        DState gs; thrust::host_vector<Det> hd(cs.size()); thrust::host_vector<cdev> ha(cs.size());
        for (size_t i=0;i<cs.size();++i){ hd[i]=cs[i].first; ha[i]=cdev(cs[i].second.real(),cs[i].second.imag()); }
        gs.d=hd; gs.a=ha;
        printf("[self-test] L=%d Ndet=%zu (reduced=%zu)\n", L, Ndet, cs.size());
        bool ok = true;

        { DState t; t.d=gs.d; t.a=gs.a; gpu_sort_reduce(t); double mx=compare(t,cs);
          printf("  T1 sort_reduce idempotent: max|d|=%.3e\n", mx); ok &= (mx<(a32?1e-6:1e-12)); }

        std::vector<NZ> nz;
        for (int p=0;p<L;++p) for (int q=0;q<L;++q) if(((p*7+q*13)%5)==0){ double v=0.3*std::sin(0.3*p+0.7*q); nz.push_back({p,q,cdev(v,0.1*v)}); }
        { thrust::device_vector<NZ> dnz(nz.begin(),nz.end()); DState g1=apply_onebody_gpu(dnz,gs); CState c1=cpu_onebody(nz,cs);
          double mx=compare(g1,c1); printf("  T2 apply_onebody (nnz=%zu): gpu=%zu cpu=%zu max|d|=%.3e\n", nz.size(), g1.size(), c1.size(), mx); ok&=(mx<(a32?5e-5:1e-10)); }

        // T3 rank-1 with a random complex v
        std::vector<chost> v(L); for(int p=0;p<L;++p){ v[p]=chost(0.4*std::cos(0.5*p), 0.3*std::sin(0.2*p+1)); }
        thrust::host_vector<cdev> hv(L); for(int p=0;p<L;++p) hv[p]=cdev(v[p].real(),v[p].imag());
        thrust::device_vector<cdev> dv = hv;
        { DState ga=apply_rank1_gpu(false,dv,L,gs); CState ca=cpu_rank1(false,v,L,cs); double mxa=compare(ga,ca);
          DState gc=apply_rank1_gpu(true ,dv,L,gs); CState cc=cpu_rank1(true ,v,L,cs); double mxc=compare(gc,cc);
          printf("  T3 rank-1: annih max|d|=%.3e (gpu=%zu) | create max|d|=%.3e (gpu=%zu)\n", mxa, ga.size(), mxc, gc.size());
          ok &= (mxa<(a32?5e-5:1e-10) && mxc<(a32?5e-5:1e-10)); }

        // T4 full applyH: small Hubbard-like model (16 sites) with a dense C (dense crow) on a small state
        int L4 = 32, Ls4 = 16; double U = 8.0;
        // dense, not unitary: the comparison with the CPU version does not need a unitary C
        std::vector<std::vector<chost>> Crow(L4, std::vector<chost>(L4));
        for (int i=0;i<L4;++i) for(int j=0;j<L4;++j) Crow[i][j]=chost(0.2*std::sin(0.3*i+0.7*j+1), 0.15*std::cos(0.1*i+0.5*j));
        for (int i=0;i<L4;++i) Crow[i][i]+=1.0;       // diagonally dominant (keeps it nonsingular, dense)
        // h = random Hermitian-pattern small (kinetic-like)
        std::vector<NZ> nz4; for(int p=0;p<L4;++p) for(int q=0;q<L4;++q) if(((p+q)%3)==0){ double v2=0.5*std::sin(0.2*p+0.9*q); nz4.push_back({p,q,cdev(v2,0)});}
        std::vector<IPair> ip; for(int i=0;i<Ls4;++i) ip.push_back({i, i+Ls4, U});
        // small random state on 32 orbitals
        CState cs4; srand(999); for(size_t i=0;i<3000;++i){ Det d=0; int cnt=0; while(cnt<8){int b=rand()%L4; if(!((d>>b)&1)){d|=dbit(b);++cnt;}}
            cs4.push_back({d, chost((rand()/(double)RAND_MAX)-0.5,(rand()/(double)RAND_MAX)-0.5)}); } cpu_sort_reduce(cs4);
        DState gs4; { thrust::host_vector<Det> h(cs4.size()); thrust::host_vector<cdev> a(cs4.size());
            for(size_t i=0;i<cs4.size();++i){h[i]=cs4[i].first; a[i]=cdev(cs4[i].second.real(),cs4[i].second.imag());} gs4.d=h; gs4.a=a; }
        ModelC Hc; Hc.L=L4; Hc.icap=0; Hc.nz=nz4; Hc.ipairs=ip; Hc.crow=Crow;
        ModelG Hg; Hg.L=L4; Hg.icap=0; Hg.d_nz.assign(nz4.begin(),nz4.end()); Hg.ipairs=ip;
        Hg.crow.resize(L4); for(int i=0;i<L4;++i){ thrust::host_vector<cdev> r(L4); for(int j=0;j<L4;++j) r[j]=cdev(Crow[i][j].real(),Crow[i][j].imag()); Hg.crow[i]=r; }
        { DState gH=applyH_gpu(Hg,gs4); CState cH=cpu_applyH(Hc,cs4); double mx=compare(gH,cH);
          printf("  T4 applyH (Hubbard, dense C): gpu=%zu cpu=%zu max|d|=%.3e\n", gH.size(), cH.size(), mx); ok&=(mx<(a32?5e-4:1e-9)); }

        // T5 rdm1 vs CPU (on the random state of T1)
        { std::vector<chost> gg = rdm1_gpu(gs, L); std::vector<chost> gc = cpu_rdm1(cs, L);
          double mx = gmaxdiff(gg, gc); printf("  T5 rdm1 (device binary-search): max|d|=%.3e\n", mx); ok &= (mx<(a32?1e-3:1e-10)); }

        // T6 apply_2orbital vs CPU with a real rotation by theta
        { int p=10, q=47; double th=0.6; chost V2[4]={ chost(std::cos(th),0), chost(std::sin(th),0),
                                                       chost(-std::sin(th),0), chost(std::cos(th),0) };
          cdev V2g[4]={ cdev(std::cos(th),0), cdev(std::sin(th),0), cdev(-std::sin(th),0), cdev(std::cos(th),0) };
          DState g6=apply_2orbital_gpu(gs,p,q,V2g); CState c6=cpu_2orb(cs,p,q,V2); double mx=compare(g6,c6);
          printf("  T6 apply_2orbital: gpu=%zu cpu=%zu max|d|=%.3e\n", g6.size(), c6.size(), mx); ok &= (mx<(a32?1e-6:1e-10)); }

        printf("%s\n", ok ? "SELFTEST_PASS" : "SELFTEST_FAIL");
        return 0;
    }
    // ---- driver: Lx Ly U T nstep moving M midcap ----
    int Lx = argc>1?atoi(argv[1]):2, Ly = argc>2?atoi(argv[2]):2;
    double U = argc>3?atof(argv[3]):8.0, T = argc>4?atof(argv[4]):1.0;
    int nstep = argc>5?atoi(argv[5]):50, moving = argc>6?atoi(argv[6]):1;
    long Marg = argc>7?atol(argv[7]):0, midcap = argc>8?atol(argv[8]):0;
    int Ls = Lx*Ly, L = 2*Ls, order = getenv("ORDER")?atoi(getenv("ORDER")):8;
    long icap = getenv("ICAP")?atol(getenv("ICAP")):(long)midcap;
    if (L > 128) { fprintf(stderr,"L=%d>128\n",L); return 2; }
    double tk = 1.0, dt = T/nstep;
    double phi = getenv("PHI")?atof(getenv("PHI")):0.0;   // Peierls flux per plaquette, Landau gauge (same convention as exact_sector.cu)
    g_det_fits64 = (L <= 64);                              // radix-sort fast path when det fits in 64 bits (<=64 orbitals)
    g_det_bits = L;                                         // only the low L bits are used -> cub sorts end_bit=L (fewer passes)
    g_droptol = getenv("DROPTOL")?atof(getenv("DROPTOL")):1e-14;  // generation filter
    double dauto = getenv("DROPTOL_AUTO")?atof(getenv("DROPTOL_AUTO")):0.0;  // adaptive: next step's droptol = f x smallest kept |amp|
    const double meas_droptol = getenv("MEAS_DROPTOL") ? atof(getenv("MEAS_DROPTOL")) : 1e-14;   // filter of the measurements
    g_twopass = getenv("TWOPASS")?atoi(getenv("TWOPASS")):0;      // threshold-first expansion
    if (g_twopass) fprintf(stderr,"[W2 two-pass expansion on: TPBUDGET=%s]\n", getenv("TPBUDGET")?getenv("TPBUDGET"):"8n");
    if (getenv("FUSED")) {                                        // cap the candidates at FUSED * midcap during generation
        double fk = atof(getenv("FUSED"));                        // (M if midcap = 0)
        long base = midcap>0?midcap:Marg; if(base<=0) base=1000000;
        g_fused_cap = (size_t)(fk*base);
        fprintf(stderr,"[FUSED top-K on: cap=%zu (=%g x %ld)]\n", g_fused_cap, fk, base);
    }
    pt_check_settings(Marg, midcap, icap, g_fused_cap);           // list_limits.cuh
    int nsweeps = getenv("NSWEEPS")?atoi(getenv("NSWEEPS")):6;   // rotate_to_NO Jacobi sweeps (perf knob)
    int rotk    = getenv("ROTK")?atoi(getenv("ROTK")):1;        // rotate every ROTK steps (moving-NO lazily; perf knob)
    double rothr= getenv("ROTHR")?atof(getenv("ROTHR")):1e-6;   // skip off-diagonals below ROTHR*nrm2 (perf knob)
    g_profile = getenv("PROFILE") != nullptr;                    // time applyH sub-steps (onebody/vchain/sort)
    // ==== model and observable; the time loop below does not depend on the choice ====
    ModelSpec MDL = make_hubbard(Lx,Ly,U,phi,tk);
    const char *obsname = getenv("OBS") ? getenv("OBS") : "Ms";        // Ms (1-body) | SzSz (2-body) | wilson (site projection)
    int szsz_dist = getenv("DIST") ? atoi(getenv("DIST")) : 1;          // SzSz Manhattan distance d (default 1 = NN)
    ObsSpec   OBS = (std::string(obsname)=="SzSz")
                        ? (szsz_dist==1 ? make_nn_szsz(MDL) : make_szsz_dist(MDL, szsz_dist))
                        : make_staggered_mag(MDL);
    ObsSpec   DBL = make_doublon(MDL);   // doublon density, measured every step alongside OBS (every NDEVERY steps)
    std::vector<IPair> &ipairs = MDL.ipairs; HMat &tsite = MDL.tsite;
    const char *trimmode = getenv("TRIM") ? getenv("TRIM") : "amp";
    bool oclosed = std::string(trimmode) == "oclosed";
    bool grow = std::string(trimmode) == "grow";                       // experimental; GROWH = horizon h in 1/J
    const double growh = getenv("GROWH") ? atof(getenv("GROWH")) : 0.1;
    double frac = getenv("FRAC") ? atof(getenv("FRAC")) : 0.85;
    HMat C((size_t)L*L, chost(0,0)); for(int i=0;i<L;++i) AT(C,L,i,i)=chost(1,0);
    DState s; { thrust::host_vector<Det> hd(1); thrust::host_vector<cdev> ha(1); hd[0]=MDL.init; ha[0]=cdev(1,0); s.d=hd; s.a=ha; }
    // INIT=vbs DIMERS="a-b,...": product of singlets (c+_a,up c+_b,dn - c+_a,dn c+_b,up)/sqrt2; uncovered sites are holes.
    // Sign = parity of sorting the creation string to ascending spin-orbital order (as in exact_sector.cu).
    int vbs_nd = 0; std::vector<int> vbs_up, vbs_dn;
    if (getenv("INIT") && std::string(getenv("INIT")) == "vbs") {
        std::vector<std::pair<int,int>> dm; { std::stringstream ss(getenv("DIMERS")?getenv("DIMERS"):""); std::string tok;
            while (std::getline(ss, tok, ',')) { size_t k = tok.find('-'); if (k != std::string::npos) dm.push_back({atoi(tok.substr(0,k).c_str()), atoi(tok.substr(k+1).c_str())}); } }
        if (dm.empty()) { fprintf(stderr, "INIT=vbs needs DIMERS\n"); return 2; }
        // VBS_UP / VBS_DN = "i,j,...": unpaired spins c+_i,up / c+_i,dn, created first (singlet covering with holes)
        auto sites_of = [](const char *e) { std::vector<int> v; if (!e) return v; std::stringstream ss(e); std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(atoi(tok.c_str())); return v; };
        vbs_up = sites_of(getenv("VBS_UP")); vbs_dn = sites_of(getenv("VBS_DN"));
        vbs_nd = (int)dm.size(); CState cs; double amp0 = std::pow(2.0, -0.5 * vbs_nd);
        for (long c = 0; c < (1L << vbs_nd); ++c) { std::vector<int> ops; double sg = 1;
            for (int u : vbs_up) ops.push_back(u); for (int d : vbs_dn) ops.push_back(Ls + d);
            for (int k = 0; k < vbs_nd; ++k) { int i = dm[k].first, j = dm[k].second;
                if (((c >> k) & 1) == 0) { ops.push_back(i); ops.push_back(Ls + j); } else { ops.push_back(Ls + i); ops.push_back(j); sg = -sg; } }
            int inv = 0; for (size_t x = 0; x < ops.size(); ++x) for (size_t y = x + 1; y < ops.size(); ++y) if (ops[x] > ops[y]) ++inv;
            if (inv & 1) sg = -sg; Det d = 0; for (int o : ops) d |= dbit(o); cs.push_back({d, chost(sg * amp0, 0)});
            if (c == 0) MDL.init = d; }                      // occupied slots for IPSTEP continuity = the c=0 configuration
        cpu_sort_reduce(cs); thrust::host_vector<Det> hd(cs.size()); thrust::host_vector<cdev> ha(cs.size());
        for (size_t i = 0; i < cs.size(); ++i) { hd[i] = cs[i].first; ha[i] = cdev(cs[i].second.real(), cs[i].second.imag()); }
        s.d = hd; s.a = ha; fprintf(stderr, "[INIT vbs: %d singlets + %zu up + %zu dn singles, %zu dets]\n", vbs_nd, vbs_up.size(), vbs_dn.size(), cs.size());
    }
    // PROTO=otoc|otoc2 or PROTO_SPEC="...": operator-string protocol (protocol.cuh) instead of the lattice observables.
    // argv: T = longest scan time, nstep = T/dt, M = budget (argv 7), midcap (argv 8); PROTO_STRIDE = scan stride in steps (8).
    if (getenv("PROTO") || getenv("PROTO_SPEC")) {
        if (!Marg) { fprintf(stderr, "PROTO needs a budget M\n"); return 2; }
        std::string spec = getenv("PROTO_SPEC") ? getenv("PROTO_SPEC") : proto_preset(getenv("PROTO"));
        Protocol PR = parse_protocol(spec, Ls);
        ProtoCtx X; X.L = L; X.Ls = Ls; X.tsite = &MDL.tsite; X.ipairs = &MDL.ipairs; X.midcap = (size_t)midcap; X.M = (size_t)Marg;
        X.dt = dt; X.loc_iters = getenv("LOC") ? atoi(getenv("LOC")) : 200;
        X.w = getenv("SEL_W") ? atof(getenv("SEL_W")) : 0.0; X.chim = getenv("SEL_CHIM") ? std::max(1.0, atof(getenv("SEL_CHIM"))) : 1.0;
        X.gate_nochi = getenv("SEL_GATE") && std::string(getenv("SEL_GATE")) == "nochi";
        X.occtype.assign(L, 0); for (int q = 0; q < L; ++q) X.occtype[q] = (int)((MDL.init >> q) & 1);
        dappend(X.psi0, s); X.C0 = C;
        int rc = run_protocol(PR, X, nstep, getenv("PROTO_STRIDE") ? atoi(getenv("PROTO_STRIDE")) : 8); g_res.close(); return rc;
    }
    // OBS=wilson WILSON="3,4,5,6": hole-doublon Wilson line by dense projection onto the site basis (wilson_proj.cuh; up to 4x4).
    // WTARGET = M whose operator drives the selection (default: first in WILSON); O = f_M - V g_M, V = latest measured value.
    // With SEL_W, WTARGET may list several M (e.g. 3,4,5,6): one adjoint channel per M (select_bfam.cuh basket).
    const bool wil = std::string(obsname) == "wilson";
    SiteProj sp; std::vector<int> wMs, wks; int wk = 0; double wVrun = 0.0; std::vector<double> wVr;   // wVr[k]: latest V per M; wVrun = wVr[wk] (O-closed reference)
    const int wevery = getenv("WEVERY") ? std::max(1, atoi(getenv("WEVERY"))) : 1;   // measure the Wilson line every WEVERY steps (+ last)
    // WALIGN=1: measure when (step + 1) is a multiple of WEVERY, i.e. at t = k WEVERY dt;
    // default: step % WEVERY == 0 (t = dt + k WEVERY dt). The choice also changes when the V used by the selection is updated.
    const bool walign = getenv("WALIGN") && atoi(getenv("WALIGN")) == 1;
    if (wil) { std::stringstream ss(getenv("WILSON")?getenv("WILSON"):"3"); std::string tok; while (std::getline(ss, tok, ',')) if (!tok.empty()) wMs.push_back(atoi(tok.c_str()));
        { std::stringstream st(getenv("WTARGET") ? getenv("WTARGET") : std::to_string(wMs[0]));   // WTARGET = M or a list
          while (std::getline(st, tok, ',')) for (size_t k = 0; k < wMs.size(); ++k) if (!tok.empty() && wMs[k] == atoi(tok.c_str())) wks.push_back((int)k); }
        if (wks.empty()) wks.push_back(0);
        wk = wks[0]; wVr.assign(wMs.size(), 0.0);
        int nup = vbs_nd ? vbs_nd + (int)vbs_up.size() : popcnt128(MDL.init & (dbit(Ls) - 1)),
            ndn = vbs_nd ? vbs_nd + (int)vbs_dn.size() : popcnt128(MDL.init >> Ls);
        sp.init(Lx, Ly, nup, ndn, wMs);
        sp.build(s, C, L); sp.psi_from(s); for (size_t k = 0; k < wMs.size(); ++k) { double r[5]; sp.wilson((int)k, r); if (r[1] > 0) wVr[k] = r[0] / r[1]; }
        wVrun = wVr[wk]; }   // seed V_run from the initial state

    // IPSTEP=1: interaction-picture step (kinetic moves the frame, U acts on dets exactly; frame realigned to NO with
    // Procrustes continuity + LOC localization). Default Strang (2nd order); YOSHIDA=1: 4th-order splitting.
    // With truncation on the lattice path prefer Strang: Yoshida's backward substep (-1.70 dt) loses its cancellation once the
    // substeps are trimmed, so it discards several times more weight (5x5, U=8, m=131k: kept norm 0.21 against 0.50 at t=1.2).
    // Yoshida is the better choice when truncation is light (4x4 with m >= 2e6).
    const bool ipstep = getenv("IPSTEP") != nullptr;
    const bool yoshida = getenv("YOSHIDA") ? atoi(getenv("YOSHIDA")) != 0 : false;
    const int loc_iters = getenv("LOC") ? atoi(getenv("LOC")) : 200;
    std::vector<int> occtype(L, 0); for (int q = 0; q < L; ++q) occtype[q] = (int)((MDL.init >> q) & 1);
    if (ipstep) fprintf(stderr, "[IPSTEP on: yoshida=%d LOC=%d]\n", (int)yoshida, loc_iters);
    if (grow && !ipstep) { fprintf(stderr, "TRIM=grow needs IPSTEP=1 (labels persist only in the interaction picture)\n"); return 2; }
    if (grow) fprintf(stderr, "[TRIM=grow: h=%g/J, h/dt=%g]\n", growh, growh / dt);
    StepGuard guard(ipstep);                                       // step_guard.cuh
    double Nms=0, Nnd=0, Z2=1.0; size_t ndet=0;   // renorm-each-step + track cumulative survival Z2 (raw = Z2*N)
    int ndevery = getenv("NDEVERY")?atoi(getenv("NDEVERY")):1;   // measure 2-body doublon every NDEVERY steps (cost knob)
    // ---- two-pass selection (SEL_W = w > 0; rule in select_bfam.cuh): pass 1 selects by amplitude and records frames and sources
    // O psi; the backward sweep gives chi = adjoint of O along the recorded steps (amplitude-truncated); pass 2 replays the frames and
    // keeps the M largest s_a = |v_a|^2/sum + w |v_a||chi_a|/sum. SEL_TARGET=final (default): O at the last step; sum: O at every step
    // (adjoint of the trajectory-summed observable). SEL_CHECK: print Re<chi_k|psi1_k> (= <O> at every k when untruncated).
    // SEL_ITER=n: n selection passes, each with chi from the previous pass's trajectory; SEL_CHIM, SEL_DIAG: see select_bfam.cuh.
    StateDump dumpst; dumpst.init();                                 // DUMPSTATE / DUMPPREFIX (statedump.cuh)
    BFamSelect sel = BFamSelect::from_env(nstep, wil ? (int)wks.size() : 1);                         // select_bfam.cuh
    const bool sel2 = sel.on();
    const int ckptK = getenv("CKPT") ? atoi(getenv("CKPT")) : 0;    // checkpointed two-pass with K segments (0 = store all steps)
    if (sel2) {
        // per step: chi (chim x M, plus a source appended in sum mode) and the stored source; sources are larger than M
        // (one-body O in the frame, Wilson projections on the candidate table): counted as 2 MEM_SRCF M entries per stored step.
        // MEM_SRCF = 4 in sum mode is calibrated on a Wilson run (4x4 U=8 m=524288 nstep 60 WILSON=3..6: peak host memory
        // 8.8 GB = 60 x 524288 x 32 B x (1 + 2 x 3.9)); 1 otherwise.
        const double srcf = getenv("MEM_SRCF") ? atof(getenv("MEM_SRCF")) : (sel.sum ? 4.0 : 1.0);
        if (ckptK > 0) { const int K = std::max(1, std::min(ckptK, nstep)), S = (nstep + K - 1) / K;   // snapshots + chi checkpoints + one segment
            host_mem_check("two-pass rule (CKPT)", (double)sel.nch * (2.0 * K * (sel.chim + 1.0) * (double)Marg + S * (sel.chim * (double)Marg + (sel.sum ? 2.0 : 2.0 / nstep) * srcf * (double)Marg))); }
        else host_mem_check("two-pass rule", (double)sel.nch * nstep * (sel.chim * (double)Marg + (sel.sum ? 2.0 : 2.0 / nstep) * srcf * (double)Marg)); }
    if (sel2 && (!ipstep || yoshida || !Marg)) { fprintf(stderr, "SEL_W needs IPSTEP=1, YOSHIDA=0 and a budget M\n"); return 2; }
    if (sel.scored() && (oclosed || grow)) { fprintf(stderr, "SEL_W/SEL_WE replace TRIM=oclosed/grow\n"); return 2; }
    if (sel.wE > 0 && (!ipstep || !Marg)) { fprintf(stderr, "SEL_WE needs IPSTEP=1 and a budget M\n"); return 2; }
    // ECONS=1: restore <H> = E0 after every trim (econs.cuh). H in the frame Cf: kinetic C^d t C + U sum_i n_iu n_id.
    const bool econs = getenv("ECONS") && atoi(getenv("ECONS")) != 0;
    auto applyH_in = [&](const HMat &Cf, const DState &x) {
        HMat h = conj_T_C(Cf, tsite, L); std::vector<NZ> nz;
        for (int p = 0; p < L; ++p) for (int q = 0; q < L; ++q) { chost v = h[(size_t)p * L + q]; if (std::abs(v) > 1e-14) nz.push_back({p, q, cdev(v.real(), v.imag())}); }
        thrust::device_vector<NZ> dnz(nz.begin(), nz.end()); std::vector<thrust::device_vector<cdev>> cr(L);
        for (int i = 0; i < L; ++i) { thrust::host_vector<cdev> r(L); for (int j = 0; j < L; ++j) { chost cij = AT(Cf, L, i, j); r[j] = cdev(cij.real(), cij.imag()); } cr[i] = r; }
        DState y = apply_onebody_gpu(dnz, x); DState u = applyObs_2body_gpu(x, DBL.O2, cr, L); gpu_scale(u, U * Ls);
        dappend(y, u); gpu_sort_reduce(y); return y; };
    double E0 = 0; if (econs) { double kt = g_droptol; g_droptol = 1e-14; DState h0 = applyH_in(C, s); E0 = overlap_gpu(s, h0).real() / gpu_norm2(s);
        g_droptol = kt; fprintf(stderr, "[ECONS on: restore <H> = E0 = %.8f (%.8f per site) after every trim]\n", E0, E0 / Ls); }
    const DState s_init = s; const HMat C_init = C; const double wVrun_init = wVrun, droptol_init = g_droptol; const std::vector<double> wVr_init = wVr;
    // One time step as a function of (step, pass), so that the checkpointed two-pass (CKPT=K) can replay segments of pass 1.
    // last: no source is recorded any more; loud: this is the output pass.
    auto do_step = [&](int step, int pass, bool last, bool loud) {
      DState s_start; if (grow) { s_start.d = s.d; s_start.a = s.a; }   // det-sorted (state is sorted after every trim)
      if (ipstep) {
        ip_step(s, C, tsite, ipairs, L, Ls, occtype, dt, yoshida, (size_t)midcap, loc_iters,
                (sel2 && pass == 0) ? &sel.recs[step] : nullptr, (sel2 && pass >= 1) ? &sel.recs[step] : nullptr);
      } else {
        HMat h = conj_T_C(C, tsite, L);
        ModelG H; H.L=L; H.icap=(size_t)icap;
        std::vector<NZ> nz; for(int p=0;p<L;++p) for(int q=0;q<L;++q){ chost v=h[(size_t)p*L+q];
            if(std::abs(v)>1e-14) nz.push_back({p,q,cdev(v.real(),v.imag())}); }
        H.d_nz.assign(nz.begin(),nz.end());
        if (getenv("DUMPHNO") && step < 20) {            // h_NO entry-magnitude distribution -> heat-bath feasibility
            std::vector<double> mags; double mx=0;
            for(int p=0;p<L;++p)for(int q=0;q<L;++q){double m=std::abs(h[(size_t)p*L+q]); if(m>1e-14){mags.push_back(m); if(m>mx)mx=m;}}
            std::sort(mags.rbegin(),mags.rend()); double tot=0; for(double m:mags)tot+=m;
            double cum=0; size_t k99=0; for(double m:mags){cum+=m;++k99; if(cum>0.99*tot)break;}
            // per-row q: avg # of p with |h_pq| > 0.01*max (the candidates heat-bath would keep per occupied q)
            double rsig=0; for(int q=0;q<L;++q){int c=0; for(int p=0;p<L;++p) if(std::abs(h[(size_t)p*L+q])>0.01*mx)++c; rsig+=c;} rsig/=L;
            fprintf(stderr,"HNO step %2d: nnz=%zu/%d max=%.2e median=%.2e | k99=%zu (%.0f%% of nnz hold 99%% weight) | per-row sig(>1%%max)=%.1f / L=%d -> heatbath cut ~%.1fx\n",
                step,mags.size(),L*L,mags.empty()?0:mags[0],mags.empty()?0:mags[mags.size()/2],k99,100.0*k99/std::max((size_t)1,mags.size()),rsig,L,(double)L/std::max(1.0,rsig));
        }
        H.ipairs=ipairs; H.crow.resize(L);
        for(int i=0;i<L;++i){ thrust::host_vector<cdev> r(L); for(int j=0;j<L;++j){ chost cij=AT(C,L,i,j); r[j]=cdev(cij.real(),cij.imag()); } H.crow[i]=r; }
        s = taylor_step_gpu(H, s, dt, order, (size_t)midcap);
        if (midcap) trim_amp_gpu(s,(size_t)midcap);
        if (moving && (step % rotk == 0)) rotate_to_NO_gpu(s, C, L, nsweeps, (size_t)midcap, rothr);
      }
        // observable in the CURRENT (post-rotate) NO frame; one applyO closure feeds BOTH selection and measurement
        HMat O_NO; thrust::device_vector<NZ> Onz;            // 1-body path
        std::vector<thrust::device_vector<cdev>> ocrow;      // 2-body path: C.row in current frame (also used by doublon)
        std::function<DState(const DState&)> applyO;
        // ocrow built unconditionally: the doublon (2-body) is measured every step regardless of OBS selection.
        ocrow.resize(L); for(int i=0;i<L;++i){ thrust::host_vector<cdev> r(L);
            for(int j=0;j<L;++j){ chost cij=AT(C,L,i,j); r[j]=cdev(cij.real(),cij.imag()); } ocrow[i]=r; }
        if (OBS.has1) {
            O_NO = conj_T_C(C, OBS.O1site, L);
            std::vector<NZ> onz; for(int p=0;p<L;++p) for(int q=0;q<L;++q){ chost v=O_NO[(size_t)p*L+q];
                if(std::abs(v)>1e-14) onz.push_back({p,q,cdev(v.real(),v.imag())}); }
            Onz.assign(onz.begin(),onz.end());
            applyO = [&](const DState&c){ return apply_onebody_gpu(Onz, c); };
        } else {
            applyO = [&](const DState&c){ return applyObs_2body_gpu(c, OBS.O2, ocrow, L); };
        }
        if (wil) {                                            // site projection tables for this frame and det list
            sp.build(s, C, L);
            if (oclosed) { double Vrun = wVrun;               // reference value from the latest measurement (V varies slowly)
                applyO = [&, Vrun](const DState &c) { return sp.apply_on_ref(s, c, wk, Vrun); }; }
        }
        DState sref; if (sel2 && !last && wil) sref = s;   // Wilson source needs the list sp.build saw (apply_on_ref labels = that list)
        if (Marg) {
            if (oclosed)   trim_oclosed_gpu(s,(size_t)Marg,applyO,frac);   // O-closed: amp core + O-bridge partners
            else if (grow) trim_grow_gpu(s, s_start, (size_t)Marg, growh / dt);
            else if (sel.scored()) {                       // B score: O channels after the first pass, energy channel in every pass
                DState chiE; if (sel.wE > 0) chiE = energy_adjoint(s, [&](const DState &x) { return applyH_in(C, x); });
                sel.trim(s, step, (size_t)Marg, pass + 1, sel2 && pass >= 1, sel.wE > 0 ? &chiE : nullptr); }
            else           trim_amp_gpu(s,(size_t)Marg);
        }
        // FINALTRIM=k (diagnostic): run untruncated, trim to the k largest |c| only at the last step, then measure.
        // Gives the representation floor of keeping k configurations at the final time, without dynamical selection error.
        if (getenv("FINALTRIM") && step == nstep - 1) trim_amp_gpu(s, (size_t)atol(getenv("FINALTRIM")));
        double nrm2 = gpu_norm2(s); Z2 *= nrm2; guard.norm(step, Z2);   // renorm-each-step: track cumulative survival, scale to 1
        if (nrm2 > 0) gpu_scale(s, 1.0/std::sqrt(nrm2));
        if (econs && Marg) { double Eb; double lam = energy_restore(s, [&](const DState &x) { return applyH_in(C, x); }, E0, Eb);
            if (loud && getenv("EPRINT")) { printf("  econs step %2d E_before=%.6f lam=%.4e (per site)\n", step, Eb / Ls, lam); fflush(stdout); } }
        if (dauto > 0 && Marg && s.size()) {                 // adaptive DROPTOL: anchor next step's generation filter
            double amin2 = thrust::transform_reduce(s.a.begin(), s.a.end(), AmpNormSq(), 1e300, thrust::minimum<double>());
            g_droptol = std::max(1e-14, dauto * std::sqrt(amin2));   // f x smallest kept |amp| (post-renorm scale)
        }
        // Measurements use their own generation filter MEAS_DROPTOL (default 1e-14), not the dynamics' adaptive DROPTOL_AUTO
        // threshold: with DROPTOL_AUTO = 0.01 at m = 1 that threshold is 0.01 and the doublon estimator would drop every contribution
        // below it (n_d = 0 at t = 0.01, U = 0, where the exact value is 2.5e-4).
        const double dyn_droptol = g_droptol; g_droptol = meas_droptol;
        if (OBS.has1) { std::vector<chost> g = rdm1_gpu(s, L); Nms = expect_1body(g, O_NO, L); }   // <O>=Re sum g*O_NO
        else          { Nms = expect_2body_sum_gpu(s, OBS.O2, ocrow, L); }   // 2-body <O>: scalar sum pair by pair
        if (loud && (step%ndevery==0 || step==nstep-1))                  // doublon density: every NDEVERY steps, output pass only;
        { Nnd = expect_2body_sum_gpu(s, DBL.O2, ocrow, L); guard.density(step, Nnd); }   // in between, the output repeats the last value
        g_droptol = dyn_droptol;                                         // back to the dynamics' filter (selection sources below use it)
        ndet = s.size();
        if (sel2 && !last && sel.wants_source(step))
        { std::vector<DState> src; if (wil) for (int k : wks) src.push_back(sp.apply_on_ref(sref, s, k, wVr[k])); else src.push_back(applyO(s));
          sel.record(step, s, std::move(src)); }
        if (loud && getenv("EPRINT")) {   // energy per site (normalized state): exact dynamics conserves it, truncation may heat
            HMat T_NO = conj_T_C(C, tsite, L); std::vector<chost> g = rdm1_gpu(s, L); double ek = expect_1body(g, T_NO, L) / Ls;
            g_droptol = meas_droptol; double ep = U * expect_2body_sum_gpu(s, DBL.O2, ocrow, L); g_droptol = dyn_droptol;   // every printed step (NDEVERY only strides the doublon output)
            printf("  energy step %2d Ekin=%.6f Epot=%.6f E=%.6f (per site)\n", step, ek, ep, ek + ep); fflush(stdout); }
        if (loud) g_res.row("step", {{"t", (step + 1) * dt}, {"ms", Z2 * Nms}, {"msN", Nms}, {"nd", Z2 * Nnd}, {"ndN", Nnd}, {"Z2", Z2}},
                            {{"step", step}, {"ndet", (long long)ndet}});
        if (loud && getenv("VERB")){ printf("  step %2d ms=%.6f msN=%.6f nd=%.6f ndN=%.6f Z2=%.6f ndet=%zu\n",step,Z2*Nms,Nms,Z2*Nnd,Nnd,Z2,ndet); fflush(stdout); }
        // SITEDENS=k: every k steps (and the last) print the normalized site-spin densities n_{so} = <c+_so c_so>,
        // so = sp*Ls + (y*Lx+x), from the NO-frame rdm1: n_i = Re sum_pq g[p,q] conj(C[i,p]) C[i,q].
        // msD = (1/Ls) sum eps (n_up - n_dn) must equal msN (consistency check printed on the same line).
        if (const char *sd = loud ? getenv("SITEDENS") : nullptr) { int ke = atoi(sd);
            if (ke > 0 && (step % ke == 0 || step == nstep - 1)) {
                std::vector<chost> g = rdm1_gpu(s, L); std::vector<double> nso(L, 0.0);
                for (int i = 0; i < L; ++i) { double v = 0;
                    for (int p = 0; p < L; ++p) { chost cip = std::conj(AT(C, L, i, p)); if (cip == chost(0, 0)) continue;
                        for (int q = 0; q < L; ++q) v += (g[(size_t)p * L + q] * cip * AT(C, L, i, q)).real(); }
                    nso[i] = v; }
                double msD = 0; for (int i = 0; i < Ls; ++i) msD += MDL.eps[i] * (nso[i] - nso[Ls + i]); msD /= Ls;
                g_res.row_array("dens", {{"step", step}}, {{"t", (step + 1) * dt}, {"msD", msD}}, "n", nso);
                printf("  dens step %2d msD=%.6f :", step, msD);
                for (int i = 0; i < L; ++i) printf(" %.6f", nso[i]);
                printf("\n"); fflush(stdout); } }
        if (wil && ((walign ? (step + 1) % wevery == 0 : step % wevery == 0) || step == nstep - 1)) { sp.psi_from(s);   // trimmed s is a subset of the list the tables were built for
            for (size_t k = 0; k < wMs.size(); ++k) { double r[5]; sp.wilson((int)k, r); if (r[1] > 0) { wVr[k] = r[0] / r[1]; if ((int)k == wk) wVrun = wVr[k]; }
                if (loud) g_res.row("wilson", {{"t", (step + 1) * dt}, {"V", r[1] > 0 ? r[0] / r[1] : 0.0}, {"Vlin", r[3] > 0 ? r[2] / r[3] : 0.0},
                                              {"Ppair", r[4] > 0 ? r[1] / r[4] : 0.0}, {"Vf", r[4] > 0 ? r[0] / r[4] : 0.0}}, {{"step", step}, {"M", wMs[k]}});
                // Vf = <f> with f = 0 for configurations without a pair (V_hd(M) of the paper) = V * Ppair; V is the conditional mean
                if (loud) printf("  wilson step %2d M=%d V=%.8f Vlin=%.8f Ppair=%.6f\n", step, wMs[k], r[1] > 0 ? r[0] / r[1] : 0.0, r[3] > 0 ? r[2] / r[3] : 0.0, r[4] > 0 ? r[1] / r[4] : 0.0);
                else printf("  wilsonP%d step %2d M=%d V=%.8f\n", pass + 1, step, wMs[k], r[1] > 0 ? r[0] / r[1] : 0.0); }
            fflush(stdout); }   // earlier passes print as wilsonP<p> (parsers read "wilson step" = last pass); V_run feeds O = f - V g
        if (loud && dumpst.wants(step)) dumpst.write(s, C, Lx, Ly, L, step, (step + 1) * dt, Z2);
    };
    if (ckptK > 0 && sel2) {
      // CKPT=K: host memory O((2 K + steps/K) M) instead of O(steps M), for four forward passes and two sweeps instead of two and one.
      // Phase A: pass 1, keeping only state snapshots at the K segment starts. Phase B: per segment, last to first: replay pass 1 from
      // its snapshot storing that segment's sources, sweep backward through the segment (bfam_backward_seg), keep chi at the segment
      // start. Phase C: pass 2; at each segment start, replay pass 1 for the segment again and sweep back from the next chi
      // checkpoint, so chi exists for the current segment only.
      // The engine is deterministic, so the replays reproduce pass 1 bit for bit and the result equals CKPT=0 (gate G29).
      if (sel.iter != 1 || sel.check) { fprintf(stderr, "CKPT needs SEL_ITER=1 and no SEL_CHECK\n"); return 2; }
      struct Snap { HState s; HMat C; std::vector<double> wVr; double wVrun = 0, droptol = 0, Z2 = 1, Nms = 0, Nnd = 0; size_t ndet = 0; };
      auto take = [&]() { Snap q; q.s = to_host(s); q.C = C; q.wVr = wVr; q.wVrun = wVrun; q.droptol = g_droptol; q.Z2 = Z2; q.Nms = Nms; q.Nnd = Nnd; q.ndet = ndet; return q; };
      auto put = [&](const Snap &q) { s = to_dev(q.s); C = q.C; wVr = q.wVr; wVrun = q.wVrun; g_droptol = q.droptol; Z2 = q.Z2; Nms = q.Nms; Nnd = q.Nnd; ndet = q.ndet; guard.reset(); guard.zmin[0] = std::min(1.0, Z2); };
      const int K = std::max(1, std::min(ckptK, nstep)), S = (nstep + K - 1) / K;
      std::vector<int> a; for (int k = 0; k < nstep; k += S) a.push_back(k); a.push_back(nstep); const int nseg = (int)a.size() - 1;
      fprintf(stderr, "[CKPT: %d segments of <= %d steps]\n", nseg, S);
      std::vector<Snap> ck(nseg);
      sel.win_lo = sel.win_hi = 0;                                                     // phase A
      for (int jj = 0; jj < nseg; ++jj) { ck[jj] = take(); for (int st = a[jj]; st < a[jj + 1]; ++st) do_step(st, 0, false, false); }
      printf("HubGPU-pass%d ms=%.6f msN=%.6f Z2=%.6f ndet=%zu\n", 1, Z2 * Nms, Nms, Z2, ndet); fflush(stdout);
      std::vector<std::vector<HState>> chik(sel.nch, std::vector<HState>(nseg));
      for (int jj = nseg - 1; jj >= 0; --jj) {                                          // phase B
        put(ck[jj]); sel.win_lo = a[jj]; sel.win_hi = a[jj + 1];
        { const long rj = g_ip_rejected, gc = g_ip_gcapped;                              // replays must not change the counters
          for (int st = a[jj]; st < a[jj + 1]; ++st) do_step(st, 0, false, false); g_ip_rejected = rj; g_ip_gcapped = gc; }
        g_droptol = droptol_init;
        for (int c = 0; c < sel.nch; ++c)
            chik[c][jj] = to_host(bfam_backward_seg(sel, c, jj == nseg - 1 ? DState() : to_dev(chik[c][jj + 1]), a[jj], a[jj + 1], ipairs, L, dt, (size_t)midcap, (size_t)Marg));
        bfam_free(sel, a[jj], a[jj + 1], true, true);
      }
      s = s_init; C = C_init; wVrun = wVrun_init; wVr = wVr_init; g_droptol = droptol_init; Z2 = 1.0; Nms = Nnd = 0; ndet = 0; guard.reset();
      for (int jj = 0; jj < nseg; ++jj) {                                               // phase C
        Snap p2 = take(); put(ck[jj]); sel.win_lo = a[jj]; sel.win_hi = a[jj + 1];
        { const long rj = g_ip_rejected, gc = g_ip_gcapped;
          for (int st = a[jj]; st < a[jj + 1]; ++st) do_step(st, 0, false, false); g_ip_rejected = rj; g_ip_gcapped = gc; }
        g_droptol = droptol_init;
        for (int c = 0; c < sel.nch; ++c)
            bfam_backward_seg(sel, c, jj == nseg - 1 ? DState() : to_dev(chik[c][jj + 1]), a[jj], a[jj + 1], ipairs, L, dt, (size_t)midcap, (size_t)Marg);
        bfam_free(sel, a[jj], a[jj + 1], true, false); put(p2);
        for (int st = a[jj]; st < a[jj + 1]; ++st) do_step(st, 1, true, true);
        bfam_free(sel, a[jj], a[jj + 1], false, true);
      }
    } else
    for (int pass = 0; pass < sel.npass(); ++pass) {
      const bool last = pass == sel.npass() - 1, loud = last;   // earlier passes only feed the next backward sweep
      if (pass >= 1) {
        g_droptol = droptol_init;                         // the sweep must not inherit pass 1's last adaptive (psi-scale) threshold
        bfam_backward(sel, ipairs, L, dt, (size_t)midcap, (size_t)Marg);
        s = s_init; C = C_init; wVrun = wVrun_init; wVr = wVr_init; g_droptol = droptol_init; Z2 = 1.0; Nms = Nnd = 0; ndet = 0; guard.reset();
      }
      for (int step = 0; step < nstep; ++step) do_step(step, pass, last, loud);
      if (sel2 && !last) { printf("HubGPU-pass%d ms=%.6f msN=%.6f Z2=%.6f ndet=%zu\n", pass + 1, Z2 * Nms, Nms, Z2, ndet); fflush(stdout); }
    }
    if (ipstep) fprintf(stderr, "[frame] realignments rejected by the norm guard: %ld; rate-limited by GCAP: %ld; skipped by RALIGN_TOL: %ld\n", g_ip_rejected, g_ip_gcapped, g_ip_skipped);
    g_res.row("final", {{"T", T}, {"U", U}, {"ms", Z2 * Nms}, {"msN", Nms}, {"nd", Z2 * Nnd}, {"ndN", Nnd}, {"Z2", Z2}},
              {{"nstep", nstep}, {"M", (long long)Marg}, {"ndet", (long long)ndet}, {"rejected", g_ip_rejected}});
    g_res.close();
    printf("HubGPU %dx%d U=%g T=%g nstep=%d moving=%d M=%ld : ms=%.6f msN=%.6f nd=%.6f ndN=%.6f Z2=%.6f eps=%.6f ndet=%zu\n",
           Lx,Ly,U,T,nstep,moving,Marg, Z2*Nms, Nms, Z2*Nnd, Nnd, Z2, 1.0-Z2, ndet);
    if (g_profile && ipstep) ip_profile_report(nstep);
    if (g_profile && !ipstep) {
        fprintf(stderr,"PROFILE applyH over %d steps: onebody(kinetic)=%.0fms  vchain(interaction)=%.0fms  final_sort=%.0fms  | total=%.0fms\n",
            nstep, g_t_onebody, g_t_vchain, g_t_sort, g_t_onebody+g_t_vchain+g_t_sort);
        double rk = g_t_rk_alloc+g_t_rk_kernel+g_t_rk_sort;
        fprintf(stderr,"PROFILE rank1 breakdown (V-chain inner): cand_alloc(resize)=%.0fms (%.0f%%)  gen_kernel=%.0fms (%.0f%%)  sort_reduce(dedup)=%.0fms (%.0f%%)  | rank1_total=%.0fms\n",
            g_t_rk_alloc, 100*g_t_rk_alloc/rk, g_t_rk_kernel, 100*g_t_rk_kernel/rk, g_t_rk_sort, 100*g_t_rk_sort/rk, rk);
        double sr = g_sr_alloc+g_sr_radix+g_sr_reduce+g_sr_fin;
        fprintf(stderr,"PROFILE sort_reduce internals: scratch_alloc=%.0fms (%.0f%%)  radix_sort=%.0fms (%.0f%%)  reduce_by_key=%.0fms (%.0f%%)  finalize(remove_if+assign)=%.0fms (%.0f%%)  | sr_total=%.0fms\n",
            g_sr_alloc, 100*g_sr_alloc/sr, g_sr_radix, 100*g_sr_radix/sr, g_sr_reduce, 100*g_sr_reduce/sr, g_sr_fin, 100*g_sr_fin/sr, sr);
    }
    return 0;
}
