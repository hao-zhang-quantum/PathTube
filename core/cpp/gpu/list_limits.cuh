// Limits on the length of a list (state, candidates, trim budgets).
//  1. gpu_sort_reduce hands an int count to cub::DeviceRadixSort::SortPairs: 2^31 - 1 entries.
//  2. CCCL 3.1.0 to 3.3.3 (e.g. CUDA 13.2, CCCL 3.2.0) computes a byte offset in 32 bits when Thrust copies an array through
//     cub::DeviceTransform (kernel_transform.cuh, `offset * unsigned{sizeof(T)}`): entry i >= 2^32 / sizeof(T) is read from
//     i - 2^32 / sizeof(T), without an error. Affected here: the copy back after a sort whose values are zip(det, amplitude), and
//     thrust::transform with a standard functor such as thrust::plus<double>. Not affected: kernels, plain key/value sorts, reduce_by_key,
//     copy_if, remove_if, gather, transforms with our own functors or lambdas (core/tests/gate_list_limit.sh).
//     3.0.x, 3.4.0 and later, and builds with -DTHRUST_FORCE_64_BIT_OFFSET_TYPE do not have it.
#pragma once
#include <cub/version.cuh>
#if CUB_VERSION >= 300100 && CUB_VERSION < 300400 && !defined(THRUST_FORCE_64_BIT_OFFSET_TYPE)
static const bool pt_copy_offset32 = true;
#else
static const bool pt_copy_offset32 = false;
#endif
static const size_t PT_LIST_MAX = 2147483647ULL;
static size_t pt_copy_limit(size_t bytes) { return pt_copy_offset32 ? std::min(PT_LIST_MAX, (size_t)(4294967296ULL / bytes)) : PT_LIST_MAX; }
// entries a trim may keep: keep_top_gpu sorts a 4-byte index and gathers, which does not use the affected copy
static size_t pt_trim_limit() { return PT_LIST_MAX; }
static void pt_check_len(size_t n, size_t lim, const char *what) {
    if (n <= lim) return;
    fprintf(stderr, "[limits] %s = %zu exceeds %zu entries (CCCL %d.%d.%d%s), stopping (exit 2)\n", what, n, lim, CUB_VERSION / 100000, CUB_VERSION / 100 % 1000,
            CUB_VERSION % 100, pt_copy_offset32 && lim < PT_LIST_MAX ? ", 32-bit copy offsets: use CCCL >= 3.4.0 or build with -DTHRUST_FORCE_64_BIT_OFFSET_TYPE" : "");
    exit(2); }
// Start-up check of the settings a trim can use. LISTCHECK=0 skips it (for caps that a small sector never reaches); the checks at the trims stay.
static void pt_check_settings(long M, long midcap, long icap, size_t fused_cap) {
    if (getenv("LISTCHECK") && atoi(getenv("LISTCHECK")) == 0) return;
    const size_t lim = pt_trim_limit(); const long fin = getenv("FINALTRIM") ? atol(getenv("FINALTRIM")) : 0; const double chim = getenv("SEL_CHIM") ? atof(getenv("SEL_CHIM")) : 0;
    if (M > 0) pt_check_len((size_t)M, lim, "M"); if (midcap > 0) pt_check_len((size_t)midcap, lim, "midcap"); if (icap > 0) pt_check_len((size_t)icap, lim, "ICAP");
    if (fused_cap) pt_check_len(fused_cap, lim, "FUSED cap"); if (fin > 0) pt_check_len((size_t)fin, lim, "FINALTRIM");
    if (chim > 0 && M > 0) pt_check_len((size_t)(chim * (double)M), lim, "SEL_CHIM x M"); }
