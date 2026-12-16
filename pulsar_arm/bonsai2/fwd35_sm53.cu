// fwd35_sm53.cu: Ternary-Bonsai-2 (arch qwen35, PTQ1_0 or PQ2_0 weights) on the Jetson Nano GPU (sm_53).
//
// Bit-exact port of fwd35_ref.c (itself bit-exact vs the PrismML fork's x86 CPU build): every
// op keeps the fork's evaluation order, so the greedy stream and every logit equal the fork's.
//
//   build: nvcc -O3 -gencode arch=compute_53,code=sm_53 --fmad=false -Xcompiler -fopenmp,-ffp-contract=off
//          -o fwd35 fwd35_sm53.cu -lgomp
//   usage: fwd35 model.gguf N id id ...   (prints N greedy ids, one per line; speeds on stderr)
//   env:   E_DUMP=f     raw f32 logits of every step appended to f (same format as R_DUMP)
//          E_TDUMP=f E_TSTEP=s   named intermediates of the forward that yields step s (no graph)
//          E_CTX=n      K/V cache positions (default 4096)   E_GRAPH=0  no CUDA graph
//          E_RPCHK=1    re-run the per-weight PTQ1_0 decode on every load chunk and compare
//
// PQ2_0 GGUFs of the same checkpoints carry the same codes and scales (checked tensor by tensor
// for the 2B and 4B: identical, code 3 never used), so they load to the same planes and give the
// same stream bit for bit. This engine keeps the PTQ1_0 activation path (Q8_0) for both; the fork
// itself runs PQ2_0 against Q8_K, which is a different stream.
//
// Weights: PTQ1_0 (base-3 packed trits, 28 bytes per 128) is re-encoded at load into two bit
// planes per 128-weight group, b0 and b1 with code = b0 + 2 b1 = trit + 1, so a 32-weight
// integer sum is a handful of LOP3 + POPC against the bit-sliced Q8_0 activation (the one
// 128-lane SM cannot afford a base-3 decode per weight). The integer sums are encoding-independent, the
// float chain after them is the fork's: sumi = fma(d8_k, s_k, sumi) over the 4 sub-blocks,
// sumf = fma(d, sumi, sumf) over the blocks in order. 34 bytes per 128 weights (+21 %).
//
// Long double sums (rms_norm, l2_norm: sequential double adds in the fork) run one warp
// wide and stay exact: inside one binade of the running sum every add rounds the term to the
// same ulp grid independently, so a chunk of 32 is an integer prefix scan; binade crossings
// and exact ties (whose rounding depends on the state) fall back to one real double add.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>
#include "glibc_mathf.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)
#define FULL 0xffffffffu
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* ---------------- fp16 (IEEE binary16, round to nearest even) ---------------- */
static float f16f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        if (!m) return bitsf(s);
        return bitsf(fbits(ldexpf((float)m, -24)) | s);
    }
    if (e == 31) return bitsf(s | 0x7f800000u | (m << 13));
    return bitsf(s | ((e + 112) << 23) | (m << 13));
}
static uint16_t ff16(float ff) {
    const uint32_t f32infty = 255u << 23, f16max = (127u + 16) << 23;
    const uint32_t denorm_magic = ((127u - 15) + (23 - 10) + 1) << 23;
    uint32_t f = fbits(ff), sign = f & 0x80000000u;
    uint16_t o;
    f ^= sign;
    if (f >= f16max) o = (f > f32infty) ? 0x7e00 : 0x7c00;
    else if (f < (113u << 23)) {
        float t = bitsf(f) + bitsf(denorm_magic);
        o = (uint16_t)(fbits(t) - denorm_magic);
    } else {
        uint32_t mant_odd = (f >> 13) & 1;
        f += ((uint32_t)(15 - 127) << 23) + 0xfff;
        f += mant_odd;
        o = (uint16_t)(f >> 13);
    }
    return o | (uint16_t)(sign >> 16);
}

/* ---------------- GGUF ---------------- */
typedef struct { const char *k; uint64_t kl; uint32_t t; const uint8_t *v; } KV;
typedef struct { const char *n; uint64_t nl; uint32_t nd, type; int64_t ne[4]; uint64_t off; const uint8_t *d; } TI;
static const uint8_t *G; static size_t GN;
static KV *kvs; static uint64_t nkv;
static TI *tis; static uint64_t nti;

static uint64_t rd64(const uint8_t **p) { uint64_t v; memcpy(&v, *p, 8); *p += 8; return v; }
static uint32_t rd32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static const size_t gsz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
static void skipv(const uint8_t **p, uint32_t t) {
    if (t == 8) { uint64_t l = rd64(p); *p += l; return; }
    if (t == 9) { uint32_t at = rd32(p); uint64_t n = rd64(p);
        for (uint64_t i = 0; i < n; i++) skipv(p, at);
        return; }
    *p += gsz[t];
}
static void gguf_open(const char *path) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); exit(1); }
    const uint64_t off = getenv("E_GGUF_OFFSET") ? strtoull(getenv("E_GGUF_OFFSET"), NULL, 10) : 0;
    uint64_t len = getenv("E_GGUF_LEN") ? strtoull(getenv("E_GGUF_LEN"), NULL, 10) : 0;
    const uint64_t fsz = (uint64_t)st.st_size;
    if (len == 0) {
        if (off >= fsz) { fprintf(stderr, "gguf offset out of range\n"); exit(1); }
        len = fsz - off;
    } else if (off + len > fsz) { fprintf(stderr, "gguf range out of bounds\n"); exit(1); }
    GN = (size_t)len;
    G = (const uint8_t *)mmap(NULL, GN, PROT_READ, MAP_PRIVATE, fd, (off_t)off);
    if (G == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
    const uint8_t *p = G;
    if (memcmp(p, "GGUF", 4)) { fprintf(stderr, "not gguf\n"); exit(1); }
    p += 8;
    nti = rd64(&p); nkv = rd64(&p);
    kvs = (KV *)calloc(nkv, sizeof(KV)); tis = (TI *)calloc(nti, sizeof(TI));
    for (uint64_t i = 0; i < nkv; i++) {
        kvs[i].kl = rd64(&p); kvs[i].k = (const char *)p; p += kvs[i].kl;
        kvs[i].t = rd32(&p); kvs[i].v = p; skipv(&p, kvs[i].t);
    }
    for (uint64_t i = 0; i < nti; i++) {
        TI *t = &tis[i];
        t->nl = rd64(&p); t->n = (const char *)p; p += t->nl;
        t->nd = rd32(&p);
        for (int j = 0; j < 4; j++) t->ne[j] = 1;
        for (uint32_t j = 0; j < t->nd; j++) t->ne[j] = (int64_t)rd64(&p);
        t->type = rd32(&p); t->off = rd64(&p);
    }
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++)
        if (kvs[i].kl == 17 && !memcmp(kvs[i].k, "general.alignment", 17)) align = *(const uint32_t *)kvs[i].v;
    size_t base = ((size_t)(p - G) + align - 1) / align * align;
    for (uint64_t i = 0; i < nti; i++) tis[i].d = G + base + tis[i].off;
}
static const KV *kv_get(const char *k) {
    size_t l = strlen(k);
    for (uint64_t i = 0; i < nkv; i++) if (kvs[i].kl == l && !memcmp(kvs[i].k, k, l)) return &kvs[i];
    return NULL;
}
static int64_t kv_int(const char *k, int64_t def) {
    const KV *e = kv_get(k); if (!e) return def;
    switch (e->t) {
        case 0: return *(const uint8_t *)e->v;  case 1: return *(const int8_t *)e->v;
        case 4: return *(const uint32_t *)e->v; case 5: return *(const int32_t *)e->v;
        case 7: return *(const uint8_t *)e->v;
        case 10: return (int64_t)*(const uint64_t *)e->v; case 11: return *(const int64_t *)e->v;
    }
    fprintf(stderr, "kv %s: type %u\n", k, e->t); exit(1);
}
static float kv_f32(const char *k, float def) {
    const KV *e = kv_get(k); if (!e) return def;
    if (e->t != 6) { fprintf(stderr, "kv %s not f32\n", k); exit(1); }
    return *(const float *)e->v;
}
// int32 array: returns element pointer and count
static const int32_t *kv_i32arr(const char *k, uint64_t *n) {
    const KV *e = kv_get(k); if (!e || e->t != 9) return NULL;
    const uint8_t *p = e->v; uint32_t at = rd32(&p); *n = rd64(&p);
    if (at != 5 && at != 4) { fprintf(stderr, "kv %s: array type %u\n", k, at); exit(1); }
    return (const int32_t *)p;
}
static const TI *tget(const char *n, int must) {
    size_t l = strlen(n);
    for (uint64_t i = 0; i < nti; i++) if (tis[i].nl == l && !memcmp(tis[i].n, n, l)) return &tis[i];
    if (must) { fprintf(stderr, "missing tensor %s\n", n); exit(1); }
    return NULL;
}

/* ---------------- model ---------------- */
/* ======================= device arithmetic (fork x86 order) ======================= */
__device__ __forceinline__ float f16r(float x) { return __half2float(__float2half_rn(x)); }
// ggml_v_expf (AVX2+FMA), one lane
__device__ __forceinline__ float d_vexpf(float x) {
    const float r = 0x1.8p23f;
    const float z = fmaf(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
    const uint32_t e = __float_as_uint(z) << 23;
    const float k = __uint_as_float(e + __float_as_uint(1.0f));
    const float u = b * b;
    const float j = fmaf(fmaf(fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                              fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                         u, 0x1.ffffecp-1f * b);
    if (!(fabsf(n) > 126.0f)) return fmaf(j, k, k);
    const uint32_t g = (n <= 0.0f) ? 0x82000000u : 0u;
    const float s1 = __uint_as_float(g + 0x7f000000u);
    const float s2 = __uint_as_float(e - g);
    if (fabsf(n) > 192.0f) return s1 * s1;
    return fmaf(s2, j, s2) * s1;
}
__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + d_vexpf(0.0f - x)); }
__device__ __forceinline__ float d_sigm(float x) { return 1.0f / (1.0f + gm_expf(-x)); }

/* Exact value of   double s = 0; for (i < n) s += (double)(x[i] * x[i]);   on one warp.
 * The terms t are floats >= 0, s only grows. Inside the binade [2^e, 2^(e+1)) of s every
 * add rounds the exact sum s + t on the ulp grid u = 2^(e-52), and since s is a multiple of
 * u, RN(s + t) = s + RN_u(t) as long as the result stays in the binade and t is not an exact
 * tie (a tie rounds to even, which depends on s). So a chunk of 32 terms becomes an integer
 * prefix scan of r_i = RN_u(t_i); at the first lane whose step leaves the binade or ties,
 * the committed prefix is turned back into s and that one step is a real double add, then the
 * rest of the chunk is rescanned. While s == 0 the steps are taken one by one. */
__device__ __forceinline__ double d_mk(int e, long long S) {
    return __longlong_as_double(((long long)(e + 1023) << 52) | (S & ((1ll << 52) - 1)));
}
/* zc != NULL: a running k_gemv copies each stored row into zc, which holds 0xffffffff (a NaN
   payload arithmetic never produces) until then; the value is its own flag, so no fence is
   needed. Each lane takes its element from zc and puts the sentinel back. */
#define ZC_EMPTY 0xffffffffu
/* E_WSF fast path of wsum_sq: if every float term t = x^2 has its top bit within 53 bits of the
   lowest set bit lo over all terms, and the integer total in units of 2^lo stays below 2^53, then
   every prefix of the sequential double sum is exactly representable (the terms are >= 0, so a
   prefix never exceeds the total): no add rounds, and the tree sum of the integers is the same
   double. Otherwise (or for inf / NaN terms) the caller runs the sequential walk. */
__constant__ int c_wsf = 1;
__device__ __forceinline__ bool wsum_sq_fast(const float *x, int n, int lane, double *out) {
    int lo = 0x7fffffff, hi = -0x7fffffff;
    bool bad = false;
    for (int i = lane; i < n; i += 32) {
        const float xv = x[i], t = xv * xv;
        const uint32_t tb = __float_as_uint(t);
        const int tex = (int)(tb >> 23);
        const uint32_t tm = tex ? ((tb & 0x7fffffu) | 0x800000u) : (tb & 0x7fffffu);
        const int te = tex ? tex - 150 : -149;
        if (tex == 255) bad = true;
        if (tm) { lo = min(lo, te + __ffs(tm) - 1); hi = max(hi, te + 31 - __clz(tm)); }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(FULL, lo, o));
        hi = max(hi, __shfl_xor_sync(FULL, hi, o));
    }
    if (__any_sync(FULL, bad)) return false;
    if (hi == -0x7fffffff) { *out = 0.0; return true; }
    if (hi - lo > 52) return false;
    unsigned long long S = 0;
    for (int i = lane; i < n; i += 32) {
        const float xv = x[i], t = xv * xv;
        const uint32_t tb = __float_as_uint(t);
        const int tex = (int)(tb >> 23);
        const uint32_t tm = tex ? ((tb & 0x7fffffu) | 0x800000u) : (tb & 0x7fffffu);
        const int sh = (tex ? tex - 150 : -149) - lo;
        S += sh >= 0 ? (unsigned long long)tm << sh : (unsigned long long)(tm >> -sh);
    }
    if (S >= (1ull << 53)) S = 1ull << 53; /* n <= 4096: a lane adds < 2^60 before this */
#pragma unroll
    for (int o = 16; o; o >>= 1) S += __shfl_xor_sync(FULL, S, o);
    if (S >= (1ull << 53)) return false;
    *out = ldexp((double)S, lo);
    return true;
}
__device__ double wsum_sq(const float *x, int n, int lane, uint32_t *zc = NULL) {
    double s = 0.0;
    if (!zc && c_wsf) { double f; if (wsum_sq_fast(x, n, lane, &f)) return f; }
    for (int base = 0; base < n; base += 32) {
        const int i = base + lane;
        float xv = 0.0f;
        if (zc) {
            if (i < n) {
                uint32_t u;
                while ((u = ((volatile uint32_t *)zc)[i]) == ZC_EMPTY) {}
                xv = __uint_as_float(u); zc[i] = ZC_EMPTY;
            }
        } else xv = i < n ? x[i] : 0.0f;
        const float t = xv * xv;
        const uint32_t tb = __float_as_uint(t);
        const int tex = (int)(tb >> 23);
        const uint32_t tm = tex ? ((tb & 0x7fffffu) | 0x800000u) : (tb & 0x7fffffu);
        const int te = tex ? tex - 150 : -149;
        unsigned todo = n - base >= 32 ? FULL : ((1u << (n - base)) - 1u);
        while (todo) {
            if (s == 0.0) {
                const int f = __ffs(todo) - 1;
                s = s + (double)__shfl_sync(FULL, t, f);
                todo &= todo - 1;
                continue;
            }
            const unsigned long long sb = (unsigned long long)__double_as_longlong(s);
            const int e = (int)(sb >> 52) - 1023;
            const long long S0 = (long long)((sb & ((1ull << 52) - 1)) | (1ull << 52));
            const int sh = te - (e - 52);
            long long r = 0;
            bool ev = false;
            if (tm) {
                if (sh >= 0) { if (sh > 29) ev = true; else r = (long long)tm << sh; }
                else {
                    const int k = -sh;
                    if (k <= 25) {
                        const uint32_t half = 1u << (k - 1), rem = tm & ((half << 1) - 1u);
                        if (rem == half) ev = true;
                        r = (long long)(tm >> k) + (rem > half ? 1 : 0);
                    }
                }
            }
            const bool act = (todo >> lane) & 1u;
            if (!act) { r = 0; ev = false; }
            long long P = r;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const long long v = __shfl_up_sync(FULL, P, o);
                if (lane >= o) P += v;
            }
            if (act && S0 + P >= (1ll << 53)) ev = true;
            const unsigned evm = __ballot_sync(FULL, ev);
            if (!evm) {
                s = d_mk(e, S0 + __shfl_sync(FULL, P, 31));
                todo = 0;
            } else {
                const int f = __ffs(evm) - 1;
                const long long Pb = __shfl_sync(FULL, P, f > 0 ? f - 1 : 0);
                const double tf = (double)__shfl_sync(FULL, t, f);
                s = d_mk(e, S0 + (f > 0 ? Pb : 0)) + tf;
                todo &= f == 31 ? 0u : (FULL << (f + 1));
            }
        }
    }
    return s;
}
__device__ __forceinline__ float rms_scale(double s, int n, float eps) {
    const float mean = (float)(s / n);
    return 1.0f / sqrtf(mean + eps);
}
// ggml_vec_dot_f32 AVX2 reduction: lane 8j+l holds accumulator a[j][l]
__device__ __forceinline__ float dotg_reduce(float a, int lane) {
    float o = __shfl_down_sync(FULL, a, 16); if (lane < 16) a = a + o;
    o = __shfl_down_sync(FULL, a, 8); if (lane < 8) a = a + o;
    o = __shfl_down_sync(FULL, a, 4); if (lane < 4) a = a + o;
    o = __shfl_down_sync(FULL, a, 1); if (!(lane & 1)) a = a + o;
    o = __shfl_down_sync(FULL, a, 2); if (lane == 0) a = a + o;
    return __shfl_sync(FULL, a, 0);
}
// tinyBLAS<8> hsum: lanes 0..7 hold c[i]
__device__ __forceinline__ float dott_reduce(float c, int lane) {
    float o = __shfl_down_sync(FULL, c, 4); if (lane < 4) c = o + c;
    o = __shfl_down_sync(FULL, c, 2); if (lane < 2) c = c + o;
    o = __shfl_down_sync(FULL, c, 1); if (lane == 0) c = c + o;
    return __shfl_sync(FULL, c, 0);
}

__constant__ int c_hqo; /* word offset of the fp16 q/2 activations inside a token's d_pl stride */
/* ---- Q8_0 activation, bit-sliced: per 128-group 40 words [d8 x4][N x4][Q0 x4]..[Q6 x4][cg x4],
 * word k of a plane = elements 32k..32k+31 of the group (bit = element), N = sign, Q_b =
 * bit b of |q|, cg = -S of the GEMV identity below (S = sum |q|).
 * quantize_row_q8_0: d = amax/127 stored fp16, q = rint(x * 127/amax). */
__device__ __forceinline__ void q8word(float xv, int lane, uint32_t *pl, int word) {
    float amax = fabsf(xv);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, o));
    const float d = amax / 127.0f;
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    const int q = (int)rintf(xv * id);
    const uint32_t N = __ballot_sync(FULL, q < 0);
    const int a = q < 0 ? -q : q;
    uint32_t *g = pl + (word >> 2) * 40;
    const int k = word & 3;
    if (lane == 0) g[k] = __float_as_uint(f16r(d));
    if (lane == 1) g[4 + k] = N;
#pragma unroll
    for (int b = 0; b < 7; b++) {
        const uint32_t Q = __ballot_sync(FULL, (a >> b) & 1);
        if (lane == 2 + b) g[8 + 4 * b + k] = Q;
    }
    int c = a;
#pragma unroll
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(FULL, c, o);
    if (lane == 9) g[36 + k] = (uint32_t)(-c);
    if (gridDim.y > 1) { /* a token batch: also q/2 as fp16 in k_hg's pair order */
        const int e = lane & 15, h = (e & 1) ? 8 + (e >> 1) : (e >> 1);
        ((__half *)(pl + c_hqo))[word * 32 + h * 2 + (lane >> 4)] = __float2half_rn(0.5f * (float)q);
    }
}
/* q8word on Q consecutive words of a lane (Q a power of two <= 32): the amax and |q| sums of
 * the Q words reduce together (transposed: at offset 1 << k < Q a lane keeps the half of its
 * values its bit k selects and adds / maxes in the partner's other half, then the remaining
 * xor stages), so lane r ends with word r's value. max and integer sums are exact in any
 * order, so every word is q8word's. E_Q8T=0 keeps q8word. */
template <int Q, typename T, typename F>
__device__ __forceinline__ T q8t_red(T (&a)[Q], int lane, F op) {
#pragma unroll
    for (int st = 1; st < Q; st <<= 1) {
        const bool up = lane & st;
#pragma unroll
        for (int i = 0; i < Q / (2 * st); i++) {
            const T keep = up ? a[2 * i + 1] : a[2 * i], send = up ? a[2 * i] : a[2 * i + 1];
            a[i] = op(keep, __shfl_xor_sync(FULL, send, st));
        }
    }
    T z = a[0];
#pragma unroll
    for (int st = Q; st < 32; st <<= 1) z = op(z, __shfl_xor_sync(FULL, z, st));
    return z;
}
template <int Q>
__device__ __forceinline__ void q8words(const float (&xv)[Q], int lane, uint32_t *pl, int word0) {
    float am[Q];
#pragma unroll
    for (int r = 0; r < Q; r++) am[r] = fabsf(xv[r]);
    const float za = q8t_red<Q>(am, lane, [](float x, float y) { return fmaxf(x, y); });
    int ca[Q];
#pragma unroll
    for (int r = 0; r < Q; r++) {
        const float amax = __shfl_sync(FULL, za, r);
        const int word = word0 + r;
        const float d = amax / 127.0f;
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        const int q = (int)rintf(xv[r] * id);
        const uint32_t N = __ballot_sync(FULL, q < 0);
        const int a = q < 0 ? -q : q;
        uint32_t *g = pl + (word >> 2) * 40;
        const int k = word & 3;
        if (lane == 0) g[k] = __float_as_uint(f16r(d));
        if (lane == 1) g[4 + k] = N;
#pragma unroll
        for (int b = 0; b < 7; b++) {
            const uint32_t Qb = __ballot_sync(FULL, (a >> b) & 1);
            if (lane == 2 + b) g[8 + 4 * b + k] = Qb;
        }
        ca[r] = a;
        if (gridDim.y > 1) {
            const int e = lane & 15, h = (e & 1) ? 8 + (e >> 1) : (e >> 1);
            ((__half *)(pl + c_hqo))[word * 32 + h * 2 + (lane >> 4)] = __float2half_rn(0.5f * (float)q);
        }
    }
    const int zc = q8t_red<Q>(ca, lane, [](int x, int y) { return x + y; });
    if (lane < Q) { const int word = word0 + lane; pl[(word >> 2) * 40 + 36 + (word & 3)] = (uint32_t)(-zc); }
}
__constant__ int c_q8t = 1;
// v[0..bs) in shared: scale, Sylvester butterflies, then Q8_0 planes of words b0/32 + ...
__device__ void fwht_q8(float *v, int bs, float fsc, uint32_t *pl, int b0) {
    const int T = blockDim.x, tid = threadIdx.x;
    for (int i = tid; i < bs; i += T) v[i] = v[i] * fsc;
    __syncthreads();
    for (int len = 1; len < bs; len <<= 1) {
        for (int p = tid; p < bs / 2; p += T) {
            const int i = ((p & ~(len - 1)) << 1) | (p & (len - 1));
            const float u = v[i], w = v[i + len];
            v[i] = u + w; v[i + len] = u - w;
        }
        __syncthreads();
    }
    const int lane = tid & 31, wid = tid >> 5, nw = T >> 5;
    for (int wd = wid; wd < bs / 32; wd += nw) q8word(v[wd * 32 + lane], lane, pl, (b0 >> 5) + wd);
}
/* FWHT + Q8_0 of a Hadamard block of 32 P elements on P / Q warps, Q elements per lane: lane of
 * warp wq holds element 32 (Q wq + r) + lane in v[r]. Stages len < 32 pair lanes (lane ^ len) by
 * shuffle, len < 32 Q pair registers, longer ones go through shared xs (two barriers each; with
 * Q = P there are none). Every butterfly is the shared-memory form's (u + w at the lower index,
 * u - w at the upper, same operands), and word Q wq + r ends in v[r] as q8word wants. */
template <int P, int Q>
__device__ __forceinline__ void fwht_q8w(float (&v)[Q], int lane, int wq, float *xs, float fsc, uint32_t *pl, int b0) {
#pragma unroll
    for (int r = 0; r < Q; r++) v[r] = v[r] * fsc;
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const bool up = lane & len;
#pragma unroll
        for (int r = 0; r < Q; r++) {
            const float o = __shfl_xor_sync(FULL, v[r], len);
            v[r] = up ? o - v[r] : v[r] + o;
        }
    }
#pragma unroll
    for (int rl = 1; rl < Q; rl <<= 1)
#pragma unroll
        for (int r = 0; r < Q; r++)
            if (!(r & rl)) { const float u = v[r], w = v[r + rl]; v[r] = u + w; v[r + rl] = u - w; }
#pragma unroll
    for (int wl = 1; wl < P / Q; wl <<= 1) {
        const bool up = wq & wl;
#pragma unroll
        for (int r = 0; r < Q; r++) xs[32 * (Q * wq + r) + lane] = v[r];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < Q; r++) {
            const float o = xs[32 * (Q * (wq ^ wl) + r) + lane];
            v[r] = up ? o - v[r] : v[r] + o;
        }
        __syncthreads();
    }
    if (c_q8t) { q8words<Q>(v, lane, pl, (b0 >> 5) + Q * wq); return; }
#pragma unroll
    for (int r = 0; r < Q; r++) q8word(v[r], lane, pl, (b0 >> 5) + Q * wq + r);
}
// k_xq on P / Q warps per Hadamard block (E_XQW); a block runs HB Hadamard blocks
template <int P, int Q>
__global__ void k_xqw(const float *a, const float *b, int mode, const float *sg, float fsc,
                      uint32_t *pl, int nk, int rep, int as, int pls, int nb) {
    __shared__ float xs[P / Q > 1 ? 32 * P * (P / Q < 4 ? 4 / (P / Q) : 1) : 1]; /* max(128, 32 P / Q) threads */
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wq = warp % (P / Q), hb = warp / (P / Q);
    const int blk = blockIdx.x * (blockDim.x / (32 * (P / Q))) + hb;
    const int b0 = min(blk, nb - 1) * 32 * P;
    a += (size_t)blockIdx.y * as; if (b) b += (size_t)blockIdx.y * as; pl += (size_t)blockIdx.y * pls;
    float v[Q];
#pragma unroll
    for (int r = 0; r < Q; r++) {
        const int ix = b0 + 32 * (Q * wq + r) + lane;
        float x;
        if (mode == 0) x = a[ix];
        else if (mode == 1) {
            const int hd = ix >> 7, j = ix & 127, rr = hd % rep, k = hd / rep;
            x = a[128 * (k + nk * rr) + j];
        } else x = d_silu(a[ix]) * b[ix];
        v[r] = x * sg[ix];
    }
    /* out-of-range Hadamard blocks recompute the last one (barriers stay uniform), same bits */
    fwht_q8w<P, Q>(v, lane, wq, xs + (P / Q > 1 ? hb * 32 * P : 0), fsc, pl, b0);
}
// k_norm_xq likewise; the rms sum comes from sp (k_ssq / k_ssqn) or warp 0 computes it
template <int P, int Q>
__global__ void k_norm_xqw(const float *x, const float *w, int n, float eps, float *xn,
                           const float *sg, float fsc, uint32_t *pl, int pls, const double *sp, int nb) {
    __shared__ float s_sc;
    __shared__ float xs[P / Q > 1 ? 32 * P : 1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wq = warp % (P / Q);
    const int blk = blockIdx.x;
    x += (size_t)blockIdx.y * n; if (xn) xn += (size_t)blockIdx.y * n; pl += (size_t)blockIdx.y * pls;
    if (sp) { if (threadIdx.x == 0) s_sc = rms_scale(sp[blockIdx.y], n, eps); }
    else if (warp == 0) {
        const double s = wsum_sq(x, n, lane);
        if (lane == 0) s_sc = rms_scale(s, n, eps);
    }
    __syncthreads();
    const float sc = s_sc;
    const int b0 = blk * 32 * P;
    float v[Q];
#pragma unroll
    for (int r = 0; r < Q; r++) {
        const int ix = b0 + 32 * (Q * wq + r) + lane;
        const float y = (x[ix] * sc) * w[ix];
        if (xn) xn[ix] = y;
        v[r] = y * sg[ix];
    }
    fwht_q8w<P, Q>(v, lane, wq, xs, fsc, pl, b0);
}
// rms_norm(x) * w -> xn (optional), then signs, FWHT, Q8_0. One block per Hadamard block;
// warp 0 of every block computes the (exact, cheap) full-width sum.
__global__ void k_norm_xq(const float *x, const float *w, int n, float eps, float *xn,
                          const float *sg, int bs, float fsc, uint32_t *pl, int pls, const double *sp) {
    extern __shared__ float sv[];
    __shared__ float s_sc;
    const int b0 = blockIdx.x * bs, tid = threadIdx.x;
    x += (size_t)blockIdx.y * n; if (xn) xn += (size_t)blockIdx.y * n; pl += (size_t)blockIdx.y * pls;
    if (sp) { if (tid == 0) s_sc = rms_scale(sp[blockIdx.y], n, eps); }
    else if (tid < 32) {
        const double s = wsum_sq(x, n, tid);
        if (tid == 0) s_sc = rms_scale(s, n, eps);
    }
    __syncthreads();
    const float sc = s_sc;
    for (int i = tid; i < bs; i += blockDim.x) {
        const float y = (x[b0 + i] * sc) * w[b0 + i];
        if (xn) xn[b0 + i] = y;
        sv[i] = y * sg[b0 + i];
    }
    fwht_q8(sv, bs, fsc, pl, b0);
}
// the rms sums of a token batch, once per token (one warp each), for k_norm_xq (E_SSQN=1)
__global__ void k_ssqn(const float *x, int n, double *out) {
    const double s = wsum_sq(x + (size_t)blockIdx.x * n, n, threadIdx.x);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}
// the rms sum of x while the residual k_gemv writing x is still running (one warp)
__global__ void k_ssq(int n, uint32_t *zc, double *out) {
    const double s = wsum_sq(NULL, n, threadIdx.x, zc);
    if (threadIdx.x == 0) *out = s;
}
/* bsum_sq: the sequential double sum of x[i]^2 (float squares) by all threads of a block.
   Terms are squares, so s never shrinks, and inside the binade of s RN(s + t) = s + RN_u(t)
   with t rounded to the ulp of s: an exact integer prefix sum. Thread k owns the contiguous
   positions [k T, k T + T).
   Fast path: a float prefix scan predicts the binade of s before every term; each term is
   rounded to its predicted ulp, and an event is any term that ties, is too large (r would
   reach 2^52), or after which the predicted binade changes. One unsigned 64-bit scan (the
   events contribute 0) gives every segment's sum; one lane then walks the events in order:
   a segment is accepted only if s really lies in the predicted binade and the segment sum
   keeps it there, and each event term is a real double add. r < 2^52 and n < 4096 keep the
   unsigned prefix from wrapping. Any rejection (or more than BS_EVM events, or a non-finite
   float prefix) resumes the old block iteration from the last accepted point.
   It runs once per norm between big GEMVs, so it starts with a cold instruction cache: the
   fast path is short rolled loops over the row staged in smem (TM >= T terms per thread),
   not unrolled register arrays (3x the code: 35.7 us per call in the engine vs 16.7). */
#define BS_EZ (-100000) /* predicted s == 0 */
#define BS_EVM 64
__device__ __forceinline__ int bs_fbin(float a) {
    const uint32_t b = __float_as_uint(a);
    const int ex = (int)(b >> 23);
    if (ex) return ex - 127;
    return b ? (31 - __clz((int)b)) - 149 : BS_EZ;
}
__device__ __forceinline__ void bs_round(uint32_t tm, int te, int e, unsigned long long &rr, bool &ee) {
    /* branch-free: sh >= 0 shifts left (event past 28), sh < 0 rounds half-even away k = -sh bits
       (k >= 25 always rounds to 0 without a tie: tm < 2^24, so clamping k to 31 is exact) */
    const int sh = te - (e - 52);
    const int kk = min(-sh, 31), sl = min(max(sh, 0), 28);
    const uint32_t half = 1u << (max(kk, 1) - 1), rem = tm & ((half << 1) - 1u);
    const unsigned long long up = (unsigned long long)tm << sl;
    const unsigned long long dn = (unsigned long long)((tm >> max(kk, 0)) + (rem > half ? 1u : 0u));
    const bool ez = e == BS_EZ;
    rr = ez || sh > 28 ? 0ull : (sh >= 0 ? up : dn);
    ee = tm && (ez || (sh >= 0 ? sh > 28 : rem == half));
}
template <int TM, int NT>
__device__ double bsum_sq(const float *x, int n) {
    __shared__ float b_ft[32];
    __shared__ unsigned long long b_tot[32], e_pb[BS_EVM];
    __shared__ int b_cnt[32], e_f[BS_EVM], e_e[BS_EVM], b_fin_e, b_pos;
    __shared__ float e_t[BS_EVM];
    __shared__ double b_s;
    __shared__ float b_x[TM * NT];
    constexpr int NW = NT / 32;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int T = (n + NT - 1) / NT, i0 = tid * T;
    /* coalesced staging, then each thread reads its contiguous T */
#pragma unroll
    for (int k = 0; k < TM; k++) { const int i = tid + NT * k; if (i < n) b_x[i] = x[i]; }
    __syncthreads();
    /* compact code: the terms are re-read from smem in three short loops (P0 float sum,
       P1 rounded sum + event count, P2 event records) instead of unrolled register arrays */
    const int jn = max(0, min(T, n - i0)); /* valid terms of this thread */
    float ts = 0.0f;
#pragma unroll 1
    for (int j = 0; j < jn; j++) { const float xv = b_x[i0 + j]; ts += xv * xv; }
    /* float exclusive prefix: warp scan of thread totals, then warp bases in fixed order */
    float fi = ts;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const float v = __shfl_up_sync(FULL, fi, o); if (lane >= o) fi += v; }
    float fl = __shfl_up_sync(FULL, fi, 1);
    if (lane == 0) fl = 0.0f;
    if (lane == 31) b_ft[w] = fi;
    __syncthreads();
    float wb = 0.0f, wbn = 0.0f;
#pragma unroll
    for (int k = 0; k < NW; k++) { if (k < w) wb += b_ft[k]; if (k <= w) wbn += b_ft[k]; }
    const float base = wb + fl;
    float nbase = __shfl_down_sync(FULL, base, 1);
    if (lane == 31) nbase = wbn + 0.0f;
    bool bad = false;
    unsigned long long R = 0;
    int C = 0, elast = BS_EZ;
    /* the first two events of this thread are kept in registers for P2 */
    unsigned long long q0 = 0, q1 = 0;
    float t0 = 0.0f, t1 = 0.0f;
    int f0 = 0, f1 = 0, h0 = 0, h1 = 0;
    {
        float a = base;
#pragma unroll 1
        for (int j = 0; j < jn; j++) {
            const float xv = b_x[i0 + j], t = xv * xv;
            const uint32_t tb = __float_as_uint(t);
            const int tex = (int)(tb >> 23);
            const uint32_t tm = tex ? ((tb & 0x7fffffu) | 0x800000u) : (tb & 0x7fffffu);
            const int te = tex ? tex - 150 : -149;
            const int eh = bs_fbin(a);
            const float an = j + 1 < T ? a + t : nbase;
            const int en = bs_fbin(an);
            unsigned long long rr;
            bool ee;
            bs_round(tm, te, eh, rr, ee);
            ee = ee || (i0 + j + 1 < n && en != eh);
            bad |= eh >= 128 || en >= 128;
            if (ee) {
                if (C == 0) { q0 = R; t0 = t; f0 = i0 + j; h0 = eh; }
                else if (C == 1) { q1 = R; t1 = t; f1 = i0 + j; h1 = eh; }
            }
            R += ee ? 0ull : rr; C += ee;
            elast = eh;
            a = an;
        }
    }
    unsigned long long P = R;
    int Cs = C;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long v = __shfl_up_sync(FULL, P, o);
        const int c = __shfl_up_sync(FULL, Cs, o);
        if (lane >= o) { P += v; Cs += c; }
    }
    if (lane == 31) { b_tot[w] = P; b_cnt[w] = Cs; }
    if (jn > 0 && i0 + jn == n) b_fin_e = elast;
    bad = __syncthreads_or(bad);
    unsigned long long off = 0, tot = 0;
    int coff = 0, nev = 0;
#pragma unroll
    for (int k = 0; k < NW; k++) { const unsigned long long v = b_tot[k]; const int c = b_cnt[k]; if (k < w) { off += v; coff += c; } tot += v; nev += c; }
    if (C && C <= 2) {
        const unsigned long long Q = off + P - R;
        const int c = coff + Cs - C;
        if (c < BS_EVM) { e_f[c] = f0; e_pb[c] = Q + q0; e_t[c] = t0; e_e[c] = h0; }
        if (C == 2 && c + 1 < BS_EVM) { e_f[c + 1] = f1; e_pb[c + 1] = Q + q1; e_t[c + 1] = t1; e_e[c + 1] = h1; }
    } else if (C) { /* P2: more than two events, re-walk this thread's terms and record them */
        unsigned long long Q = off + P - R;
        int c = coff + Cs - C;
        float a = base;
#pragma unroll 1
        for (int j = 0; j < jn; j++) {
            const float xv = b_x[i0 + j], t = xv * xv;
            const uint32_t tb = __float_as_uint(t);
            const int tex = (int)(tb >> 23);
            const uint32_t tm = tex ? ((tb & 0x7fffffu) | 0x800000u) : (tb & 0x7fffffu);
            const int te = tex ? tex - 150 : -149;
            const int eh = bs_fbin(a);
            const float an = j + 1 < T ? a + t : nbase;
            const int en = bs_fbin(an);
            unsigned long long rr;
            bool ee;
            bs_round(tm, te, eh, rr, ee);
            ee = ee || (i0 + j + 1 < n && en != eh);
            if (ee) { if (c < BS_EVM) { e_f[c] = i0 + j; e_pb[c] = Q; e_t[c] = t; e_e[c] = eh; } c++; }
            else Q += rr;
            a = an;
        }
    }
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        int pos = 0;
        if (!bad) {
            const int ne = nev < BS_EVM ? nev : BS_EVM;
            unsigned long long Pp = 0;
            int k = 0;
            for (; k < ne; k++) {
                const int e = e_e[k];
                const unsigned long long seg = e_pb[k] - Pp;
                if (s == 0.0) { if (e != BS_EZ || seg) break; }
                else {
                    const unsigned long long sb = (unsigned long long)__double_as_longlong(s);
                    const unsigned long long S = (sb & ((1ull << 52) - 1)) | (1ull << 52);
                    if (e != (int)(sb >> 52) - 1023 || S + seg >= (1ull << 53)) break;
                    s = d_mk(e, (long long)(S + seg));
                }
                s = s + (double)e_t[k];
                pos = e_f[k] + 1;
                Pp = e_pb[k];
            }
            if (k == nev) {
                if (pos < n) { /* the final segment (no events) */
                    const int e = b_fin_e;
                    const unsigned long long seg = tot - Pp;
                    if (s == 0.0) { if (e == BS_EZ && !seg) pos = n; }
                    else {
                        const unsigned long long sb = (unsigned long long)__double_as_longlong(s);
                        const unsigned long long S = (sb & ((1ull << 52) - 1)) | (1ull << 52);
                        if (e == (int)(sb >> 52) - 1023 && S + seg < (1ull << 53)) { s = d_mk(e, (long long)(S + seg)); pos = n; }
                    }
                }
            }
        }
        b_s = s; b_pos = pos;
    }
    __syncthreads();
    double s = b_s;
    int pos = b_pos;
    /* fallback: one block iteration per event, from the last accepted point */
    __shared__ long long f_tot[32];
    __shared__ long long f_pb[32];
    __shared__ float f_tf[32];
    __shared__ int f_f[32], f_fl[32];
    if (pos >= n) return s;
    float t[TM];
    uint32_t tm[TM];
    int te[TM];
#pragma unroll
    for (int j = 0; j < TM; j++) {
        const float xv = j < T && i0 + j < n ? b_x[i0 + j] : 0.0f;
        t[j] = xv * xv;
        const uint32_t tb = __float_as_uint(t[j]);
        const int tex = (int)(tb >> 23);
        tm[j] = tex ? ((tb & 0x7fffffu) | 0x800000u) : (tb & 0x7fffffu);
        te[j] = tex ? tex - 150 : -149;
    }
    while (pos < n) {
        if (s == 0.0) {
            int fj = TM;
#pragma unroll
            for (int j = TM - 1; j >= 0; j--) if (tm[j] && i0 + j >= pos) fj = j;
            const unsigned m = __ballot_sync(FULL, fj < TM);
            if (m && lane == __ffs(m) - 1) {
                float tv = t[0];
#pragma unroll
                for (int j = 1; j < TM; j++) if (j == fj) tv = t[j];
                f_tf[w] = tv; f_f[w] = i0 + fj;
            }
            if (lane == 0) f_fl[w] = m != 0;
            __syncthreads();
            int fw = NW;
            for (int k = NW - 1; k >= 0; k--) if (f_fl[k]) fw = k;
            if (fw == NW) break;
            s = (double)f_tf[fw]; pos = f_f[fw] + 1;
            __syncthreads();
            continue;
        }
        const unsigned long long sb = (unsigned long long)__double_as_longlong(s);
        const int e = (int)(sb >> 52) - 1023;
        const long long S0 = (long long)((sb & ((1ull << 52) - 1)) | (1ull << 52));
        long long rr[TM], RR = 0;
        bool ee[TM];
#pragma unroll
        for (int j = 0; j < TM; j++) {
            const int sh = te[j] - (e - 52);
            long long q = 0;
            bool g = false;
            if (tm[j]) {
                if (sh >= 0) { if (sh > 29) g = true; else q = (long long)tm[j] << sh; }
                else {
                    const int k = -sh;
                    if (k <= 25) {
                        const uint32_t half = 1u << (k - 1), rem = tm[j] & ((half << 1) - 1u);
                        if (rem == half) g = true;
                        q = (long long)(tm[j] >> k) + (rem > half ? 1 : 0);
                    }
                }
            }
            if (i0 + j < pos) { q = 0; g = false; }
            rr[j] = q; ee[j] = g; RR += q;
        }
        long long PP = RR;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const long long v = __shfl_up_sync(FULL, PP, o);
            if (lane >= o) PP += v;
        }
        if (lane == 31) f_tot[w] = PP;
        __syncthreads();
        long long fo = 0, ft = 0;
        for (int k = 0; k < NW; k++) { const long long v = f_tot[k]; if (k < w) fo += v; ft += v; }
        long long Q = fo + PP - RR, Qb = 0;
        int fj = TM;
#pragma unroll
        for (int j = 0; j < TM; j++) {
            const long long Qp = Q;
            Q += rr[j];
            if (fj == TM && (ee[j] || (rr[j] && S0 + Q >= (1ll << 53)))) { fj = j; Qb = Qp; }
        }
        const unsigned m = __ballot_sync(FULL, fj < TM);
        if (m && lane == __ffs(m) - 1) {
            float tv = t[0];
#pragma unroll
            for (int j = 1; j < TM; j++) if (j == fj) tv = t[j];
            f_pb[w] = Qb; f_tf[w] = tv; f_f[w] = i0 + fj;
        }
        if (lane == 0) f_fl[w] = m != 0;
        __syncthreads();
        int fw = NW;
        for (int k = NW - 1; k >= 0; k--) if (f_fl[k]) fw = k;
        if (fw == NW) { s = d_mk(e, S0 + ft); break; }
        s = d_mk(e, S0 + f_pb[fw]) + (double)f_tf[fw];
        pos = f_f[fw] + 1;
    }
    return s;
}
// E_SSQ = 2: the rms sum of a token row by one 512-thread block (bsum_sq, same bits as wsum_sq)
template <int TM>
__global__ void __launch_bounds__(512) k_ssqb(const float *x, int n, double *out) {
    const double s = bsum_sq<TM, 512>(x + (size_t)blockIdx.x * n, n);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}
// xform + Q8_0 of a: mode 0 plain, 1 GDN head regroup (rep = NV/NK), 2 silu(a) * b
__global__ void k_xq(const float *a, const float *b, int mode, const float *sg, int bs, float fsc,
                     uint32_t *pl, int nk, int rep, int as, int pls) {
    extern __shared__ float sv[];
    const int b0 = blockIdx.x * bs, tid = threadIdx.x;
    a += (size_t)blockIdx.y * as; if (b) b += (size_t)blockIdx.y * as; pl += (size_t)blockIdx.y * pls;
    for (int i = tid; i < bs; i += blockDim.x) {
        const int ix = b0 + i;
        float v;
        if (mode == 0) v = a[ix];
        else if (mode == 1) {
            const int hd = ix >> 7, j = ix & 127, r = hd % rep, k = hd / rep;
            v = a[128 * (k + nk * r) + j];
        } else v = d_silu(a[ix]) * b[ix];
        sv[i] = v * sg[ix];
    }
    fwht_q8(sv, bs, fsc, pl, b0);
}

/* ---- ternary GEMV. Weight row r: G uint4 of plane b0, then G uint4 of plane b1 (word k of
 * group g = weights 128g + 32k ..), scale half per group. Weight w = b0 + 2 b1 - 1. Against the
 * sign-magnitude activation (N = sign, Q_b = bit b of |x|) take the exclusive masks
 *   c0 = b0 (w = 0),  c1 = (w = +1, x >= 0) | (w = -1, x < 0),
 * so each lane's v = (c0 + 2 c1) |x| = w x + |x| is below 256 and its bit q is
 * D_q = c0 Q_q | c1 Q_{q-1} (no carries): sum w x = sum_q 2^q popc(D_q) - S, S = sum |x|.
 * 8 POPC per 32 weights for both planes together; the integer equals the old 9-POPC
 * carry-save form's, so the float chain after it is untouched. */
__device__ __forceinline__ uint32_t lop_c1(uint32_t m0, uint32_t m1, uint32_t n) {
    uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x46;" : "=r"(r) : "r"(m0), "r"(m1), "r"(n)); return r;
}
__device__ __forceinline__ uint32_t lop_ao(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
__device__ __forceinline__ int tw(const uint32_t (&nq)[8][4], int k, uint32_t m0, uint32_t m1) {
    const uint32_t c1 = lop_c1(m0, m1, nq[0][k]);
    int acc = __popc(m0 & nq[1][k]);
#pragma unroll
    for (int q = 1; q < 7; q++) acc += __popc(lop_ao(m0, nq[1 + q][k], c1 & nq[q][k])) << q;
    return acc + (__popc(c1 & nq[7][k]) << 7);
}
/* A team of WR warps holds R = 32 WR / G rows per pass (lane = slot * G + group); a batch is
 * RB passes = RB * R rows. Each lane leaves (sumi, d) of its group in a shared tile, lane i of
 * the team then runs row i's block chain sumf = fma(d, sumi, sumf) in group order. PD rows of
 * weights are in flight per lane. resid: y[r] = sumf + y[r] (the residual add, fused). */
template <int G, int WR, int TPB, int RB, int PD, int AD>
__global__ __launch_bounds__(32 * WR * TPB)
void k_gemv(const uint4 *__restrict__ wc, const __half *__restrict__ ws, const uint32_t *__restrict__ pl,
            float *__restrict__ y, int N, int resid, uint32_t *zc) {
    constexpr int L = 32 * WR, R = L / G, RBR = RB * R, PS = G + 1;
    constexpr int NBUF = WR > 1 ? 2 : 1;
    static_assert(R >= 1 && RBR <= L && RB % PD == 0, "shape");
    __shared__ float2 tile[TPB][NBUF][RBR * PS];
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int team = warp / WR, wt = warp - team * WR, lid = wt * 32 + lane;
    const int slot = lid / G, g = lid - slot * G;
    const bool act = slot < R;
    uint32_t nq[8][4];
    float d8[4];
    int cg[4];
    if (act) {
        const uint32_t *pb = pl + g * 40;
#pragma unroll
        for (int k = 0; k < 4; k++) d8[k] = __uint_as_float(__ldg(pb + k));
#pragma unroll
        for (int q = 0; q < 8; q++)
#pragma unroll
            for (int k = 0; k < 4; k++) nq[q][k] = __ldg(pb + 4 + 4 * q + k);
#pragma unroll
        for (int k = 0; k < 4; k++) cg[k] = (int)__ldg(pb + 36 + k);
    }
    const int nbatch = (N + RBR - 1) / RBR;
    const int stride = (int)gridDim.x * TPB;
    int bi = (int)blockIdx.x * TPB + team;
    if (bi >= nbatch) return; /* team-uniform */
    /* AD 1: rows past N read the next tensor or the arena tail pad (never stored), so the
     * row addresses of a batch are one base plus immediate offsets. AD 0: clamped rows. */
    const uint4 *wb = wc + g + (size_t)(bi * RBR + slot) * (2 * G);
    const __half *sb = ws + g + (size_t)(bi * RBR + slot) * G;
    const size_t wstep = (size_t)stride * RBR * 2 * G, sstep = (size_t)stride * RBR * G;
    uint4 c0r[PD], c1r[PD];
    __half sr[PD];
    if (act) {
#pragma unroll
        for (int i = 0; i < PD; i++) {
            if (AD) { c0r[i] = __ldg(wb + i * R * 2 * G); c1r[i] = __ldg(wb + i * R * 2 * G + G); sr[i] = __ldg(sb + i * R * G); }
            else {
                const size_t r = (size_t)min(bi * RBR + i * R + slot, N - 1);
                c0r[i] = __ldg(wc + g + r * 2 * G); c1r[i] = __ldg(wc + g + r * 2 * G + G); sr[i] = ws[g + r * G];
            }
        }
    }
    int buf = 0;
    for (;;) {
        const int bnext = bi + stride;
        const bool more = bnext < nbatch;
        const uint4 *wn = more ? wb + wstep : wb;
        const __half *sn = more ? sb + sstep : sb;
        float2 *P = tile[team][buf];
        if (act) {
#pragma unroll
            for (int rr = 0; rr < RB; rr++) {
                const uint4 c0 = c0r[rr % PD], c1 = c1r[rr % PD];
                const __half wsh = sr[rr % PD];
                if (AD) {
                    const uint4 *wl = rr + PD < RB ? wb + (rr + PD) * R * 2 * G : wn + (rr + PD - RB) * R * 2 * G;
                    const __half *sl = rr + PD < RB ? sb + (rr + PD) * R * G : sn + (rr + PD - RB) * R * G;
                    c0r[rr % PD] = __ldg(wl); c1r[rr % PD] = __ldg(wl + G); sr[rr % PD] = __ldg(sl);
                } else {
                    const int nb = rr + PD < RB ? bi : (more ? bnext : bi), nr = rr + PD < RB ? rr + PD : rr + PD - RB;
                    const size_t r = (size_t)min(nb * RBR + nr * R + slot, N - 1);
                    c0r[rr % PD] = __ldg(wc + g + r * 2 * G); c1r[rr % PD] = __ldg(wc + g + r * 2 * G + G);
                    sr[rr % PD] = ws[g + r * G];
                }
                const int s0 = tw(nq, 0, c0.x, c1.x) + cg[0];
                const int s1 = tw(nq, 1, c0.y, c1.y) + cg[1];
                const int s2 = tw(nq, 2, c0.z, c1.z) + cg[2];
                const int s3 = tw(nq, 3, c0.w, c1.w) + cg[3];
                float si = fmaf(d8[0], (float)s0, 0.0f);
                si = fmaf(d8[1], (float)s1, si);
                si = fmaf(d8[2], (float)s2, si);
                si = fmaf(d8[3], (float)s3, si);
                P[(rr * R + slot) * PS + g] = make_float2(si, __half2float(wsh));
            }
        }
        if (WR == 1) __syncwarp();
        else asm volatile("bar.sync %0, %1;" ::"r"(team + 1), "r"(L));
        if (lid < RBR) {
            const int r = bi * RBR + lid;
            const float2 *src = P + lid * PS;
            float acc = 0.0f;
#pragma unroll 8
            for (int k = 0; k < G; k++) { const float2 v = src[k]; acc = fmaf(v.y, v.x, acc); }
            if (r < N) {
                const float v = resid ? acc + y[r] : acc;
                y[r] = v;
                if (zc) ((volatile float *)zc)[r] = v;
            }
        }
        if (!more) break;
        if (WR == 1) __syncwarp();
        else buf ^= 1;
        bi = bnext; wb = wn; sb = sn;
    }
}

/* Lane = row GEMV on the 32-row tiled layout (li_on): tile t of rows 32t..32t+31 holds, per
 * group g, the 32 rows' c0 uint4s then their c1 uint4s (64 G uint4 per tile) and the 32 scales
 * (32 G halves), so every weight load of a warp is one contiguous 512 B line. The activation
 * planes of the whole K sit in shared memory (broadcast reads); each lane runs its own row's
 * chain in group order: s_k = tw + cg, si = fma(d8, s, si) over k, sumf = fma(sc, si, sumf)
 * over groups, k_gemv's arithmetic with no tile, barrier or serial chain. PD groups in flight. */
template <int G, int W, int PD>
__global__ __launch_bounds__(32 * W) void k_li(const uint4 *__restrict__ wc, const __half *__restrict__ ws,
        const uint32_t *__restrict__ pl, float *__restrict__ y, int N, int resid, uint32_t *zc) {
    __shared__ uint4 sp[G * 10];
    for (int i = threadIdx.x; i < G * 10; i += 32 * W) sp[i] = __ldg((const uint4 *)pl + i);
    const int r = blockIdx.x * 32 * W + threadIdx.x, lane = threadIdx.x & 31;
    const uint4 *wr = wc + (size_t)(r >> 5) * 64 * G + lane;
    const __half *sr = ws + (size_t)(r >> 5) * 32 * G + lane;
    uint4 b0[PD], b1[PD];
    __half bs[PD];
#pragma unroll
    for (int i = 0; i < PD; i++) { b0[i] = __ldg(wr + i * 64); b1[i] = __ldg(wr + i * 64 + 32); bs[i] = __ldg(sr + i * 32); }
    __syncthreads();
    float sumf = 0.0f;
#pragma unroll 1
    for (int g0 = 0; g0 < G; g0 += PD) {
#pragma unroll
        for (int i = 0; i < PD; i++) {
            const int g = g0 + i;
            if (PD > 1 && g >= G) break;
            const uint4 c0 = b0[i], c1 = b1[i];
            const float sc = __half2float(bs[i]);
            const int gn = min(g + PD, G - 1);
            b0[i] = __ldg(wr + gn * 64); b1[i] = __ldg(wr + gn * 64 + 32); bs[i] = __ldg(sr + gn * 32);
            const uint4 *a = sp + g * 10;
            uint32_t nq[8][4];
            const uint4 dv = a[0];
#pragma unroll
            for (int q = 0; q < 8; q++) { const uint4 v = a[1 + q]; nq[q][0] = v.x; nq[q][1] = v.y; nq[q][2] = v.z; nq[q][3] = v.w; }
            const uint4 cv = a[9];
            const int s0 = tw(nq, 0, c0.x, c1.x) + (int)cv.x;
            const int s1 = tw(nq, 1, c0.y, c1.y) + (int)cv.y;
            const int s2 = tw(nq, 2, c0.z, c1.z) + (int)cv.z;
            const int s3 = tw(nq, 3, c0.w, c1.w) + (int)cv.w;
            float si = fmaf(__uint_as_float(dv.x), (float)s0, 0.0f);
            si = fmaf(__uint_as_float(dv.y), (float)s1, si);
            si = fmaf(__uint_as_float(dv.z), (float)s2, si);
            si = fmaf(__uint_as_float(dv.w), (float)s3, si);
            sumf = fmaf(sc, si, sumf);
        }
    }
    if (r < N) {
        const float v = resid ? sumf + y[r] : sumf;
        y[r] = v;
        if (zc) ((volatile float *)zc)[r] = v;
    }
}

__device__ __forceinline__ __half2 u2h(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
/* Batched GEMV for nt <= NT tokens (prefill chunks), on the fp16 pipe: lane = row (RB rows per
 * lane, 32 W apart). Each 32-weight word pair is decoded once to 16 half2 of +-2 / 0 (nz = ~b0,
 * neg = ~(b0 | b1), even and odd elements interleaved so one shift + mask yields a half2 of
 * elements (i, i + 16)), and multiplied against the token's activations q/2 (exact in fp16, from
 * q8word, staged GC groups at a time in shared memory). Each half lane sums 16 products 2 w q / 2
 * = w q, integers of at most 2032, which fp16 holds exactly, so lo + hi in fp32 is exactly the
 * single-token kernel's integer s and the float chain after it (si = fma(d8, s, si) over the 4
 * words, sumf = fma(scale, si, sumf) over the groups) is k_gemv's: the bits are equal. */
template <int G, int W, int NT, int GC, int RB, int MB, int LI>
__global__ __launch_bounds__(32 * W, MB) void k_hg(const uint4 *__restrict__ wc, const __half *__restrict__ ws,
        const uint32_t *__restrict__ pl, int pls, const __half *__restrict__ hq, int hqs,
        float *__restrict__ y, int ys, int N, int resid, int nt) {
    __shared__ uint4 sa[NT][GC][4][4];
    __shared__ float sd[NT][GC][4];
    const int r0 = blockIdx.x * 32 * W * RB + threadIdx.x;
    const uint4 *wr[RB];
    const __half *sr[RB];
#pragma unroll
    for (int b = 0; b < RB; b++) {
        const int rr = min(r0 + b * 32 * W, N - 1);
        if (LI) { wr[b] = wc + (size_t)(rr >> 5) * 64 * G + (rr & 31); sr[b] = ws + (size_t)(rr >> 5) * 32 * G + (rr & 31); }
        else { wr[b] = wc + (size_t)rr * 2 * G; sr[b] = ws + (size_t)rr * G; }
    }
    constexpr int HGS = LI ? 64 : 1, HC1 = LI ? 32 : G, HSS = LI ? 32 : 1; /* group / c1 / scale strides */
    float sumf[RB][NT];
#pragma unroll
    for (int b = 0; b < RB; b++)
#pragma unroll
        for (int t = 0; t < NT; t++) sumf[b][t] = 0.0f;
    uint4 nm0[RB], nm1[RB];
    float nsc[RB];
#pragma unroll
    for (int b = 0; b < RB; b++) { nm0[b] = __ldg(wr[b]); nm1[b] = __ldg(wr[b] + HC1); nsc[b] = __half2float(sr[b][0]); }
    for (int g0 = 0; g0 < G; g0 += GC) {
        __syncthreads();
        for (int i = threadIdx.x; i < NT * GC * 16; i += 32 * W) {
            const int t = i / (GC * 16), rem = i - t * GC * 16, gg = rem >> 4, j = rem & 15;
            sa[t][gg][j >> 2][j & 3] = t < nt ? __ldg((const uint4 *)(hq + (size_t)t * hqs) + (g0 + gg) * 16 + j) : make_uint4(0, 0, 0, 0);
        }
        for (int i = threadIdx.x; i < NT * GC * 4; i += 32 * W) {
            const int t = i / (GC * 4), rem = i - t * GC * 4, gg = rem >> 2, k = rem & 3;
            sd[t][gg][k] = t < nt ? __uint_as_float(__ldg(pl + (size_t)t * pls + (g0 + gg) * 40 + k)) : 0.0f;
        }
        __syncthreads();
#pragma unroll 1
        for (int gg = 0; gg < GC; gg++) {
            uint4 m0[RB], m1[RB];
            float sc[RB];
#pragma unroll
            for (int b = 0; b < RB; b++) { m0[b] = nm0[b]; m1[b] = nm1[b]; sc[b] = nsc[b]; }
            const int gn = g0 + gg + 1 < G ? g0 + gg + 1 : g0 + gg;
#pragma unroll
            for (int b = 0; b < RB; b++) { nm0[b] = __ldg(wr[b] + gn * HGS); nm1[b] = __ldg(wr[b] + HC1 + gn * HGS); nsc[b] = __half2float(sr[b][gn * HSS]); }
            float si[RB][NT];
#pragma unroll
            for (int b = 0; b < RB; b++)
#pragma unroll
                for (int t = 0; t < NT; t++) si[b][t] = 0.0f;
            const uint4 *sak = &sa[0][gg][0][0];
            const float *sdk = &sd[0][gg][0];
#pragma unroll 1
            for (int k = 0; k < 4; k++) {
                __half2 w[RB][16];
#pragma unroll
                for (int b = 0; b < RB; b++) {
                    const uint32_t a0 = m0[b].x, a1 = m1[b].x;
                    m0[b].x = m0[b].y; m0[b].y = m0[b].z; m0[b].z = m0[b].w;
                    m1[b].x = m1[b].y; m1[b].y = m1[b].z; m1[b].z = m1[b].w;
                    const uint32_t nz = ~a0, ng = ~(a0 | a1);
                    const uint32_t xe = (nz & 0x55555555u) | ((ng << 1) & 0xAAAAAAAAu);
                    const uint32_t xo = ((nz >> 1) & 0x55555555u) | (ng & 0xAAAAAAAAu);
#pragma unroll
                    for (int j = 0; j < 8; j++) { w[b][j] = u2h((xe << (14 - 2 * j)) & 0xC000C000u); w[b][8 + j] = u2h((xo << (14 - 2 * j)) & 0xC000C000u); }
                }
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    __half2 acc[RB];
#pragma unroll
                    for (int b = 0; b < RB; b++) acc[b] = u2h(0);
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const uint4 v = sak[t * GC * 16 + q];
#pragma unroll
                        for (int b = 0; b < RB; b++) {
                            acc[b] = __hfma2(w[b][4 * q], u2h(v.x), acc[b]); acc[b] = __hfma2(w[b][4 * q + 1], u2h(v.y), acc[b]);
                            acc[b] = __hfma2(w[b][4 * q + 2], u2h(v.z), acc[b]); acc[b] = __hfma2(w[b][4 * q + 3], u2h(v.w), acc[b]);
                        }
                    }
                    const float d = sdk[t * GC * 4];
#pragma unroll
                    for (int b = 0; b < RB; b++) {
                        const float s = __low2float(acc[b]) + __high2float(acc[b]);
                        si[b][t] = fmaf(d, s, si[b][t]);
                    }
                }
                sak += 4; sdk += 1;
            }
#pragma unroll
            for (int b = 0; b < RB; b++)
#pragma unroll
                for (int t = 0; t < NT; t++) sumf[b][t] = fmaf(sc[b], si[b][t], sumf[b][t]);
        }
    }
#pragma unroll
    for (int b = 0; b < RB; b++) {
        const int r = r0 + b * 32 * W;
        if (r < N)
#pragma unroll
            for (int t = 0; t < NT; t++) if (t < nt) { float *yy = y + (size_t)t * ys + r; *yy = resid ? sumf[b][t] + *yy : sumf[b][t]; }
    }
}

/* Batched POPC form (sm_61, whose fp16 pipe is 1/64 rate) for nt <= NTM tokens: the RB rows of a batch
 * stay in registers while the lane walks the tokens, so a weight row is read once for all of
 * them. Per (row, token) the arithmetic is the single-token kernel's, so the bits are equal. */
template <int G, int WR, int TPB, int RB, int NTN>
__global__ __launch_bounds__(32 * WR * TPB)
void k_gemvN(const uint4 *__restrict__ wc, const __half *__restrict__ ws, const uint32_t *__restrict__ pl, int pls,
             float *__restrict__ y, int ys, int N, int resid, int nt) {
    constexpr int L = 32 * WR, R = L / G, RBR = RB * R, PS = G + 1;
    static_assert(R >= 1 && RBR <= L, "shape");
    __shared__ float2 tile[TPB][NTN][RBR * PS];
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int team = warp / WR, wt = warp - team * WR, lid = wt * 32 + lane;
    const int slot = lid / G, g = lid - slot * G;
    const bool act = slot < R;
    const int nbatch = (N + RBR - 1) / RBR;
    const int stride = (int)gridDim.x * TPB;
    const uint4 *wq = wc + g;
    const __half *sq = ws + g;
    const uint4 *pa = (const uint4 *)pl + g * 10;
    for (int bi = (int)blockIdx.x * TPB + team; bi < nbatch; bi += stride) {
        if (act) {
            uint4 c0r[RB], c1r[RB];
            float sr[RB];
#pragma unroll
            for (int i = 0; i < RB; i++) {
                const size_t r = (size_t)min(bi * RBR + i * R + slot, N - 1);
                c0r[i] = __ldg(wq + r * 2 * G); c1r[i] = __ldg(wq + r * 2 * G + G); sr[i] = __half2float(sq[r * G]);
            }
            for (int t = 0; t < nt; t++) {
                const uint4 *pt = pa + (size_t)t * (pls >> 2);
                const uint4 dv = __ldg(pt), cv = __ldg(pt + 9);
                uint32_t nq[8][4];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const uint4 v = __ldg(pt + 1 + q);
                    nq[q][0] = v.x; nq[q][1] = v.y; nq[q][2] = v.z; nq[q][3] = v.w;
                }
                float2 *P = tile[team][t];
#pragma unroll
                for (int rr = 0; rr < RB; rr++) {
                    const uint4 c0 = c0r[rr], c1 = c1r[rr];
                    const int s0 = tw(nq, 0, c0.x, c1.x) + (int)cv.x;
                    const int s1 = tw(nq, 1, c0.y, c1.y) + (int)cv.y;
                    const int s2 = tw(nq, 2, c0.z, c1.z) + (int)cv.z;
                    const int s3 = tw(nq, 3, c0.w, c1.w) + (int)cv.w;
                    float si = fmaf(__uint_as_float(dv.x), (float)s0, 0.0f);
                    si = fmaf(__uint_as_float(dv.y), (float)s1, si);
                    si = fmaf(__uint_as_float(dv.z), (float)s2, si);
                    si = fmaf(__uint_as_float(dv.w), (float)s3, si);
                    P[(rr * R + slot) * PS + g] = make_float2(si, sr[rr]);
                }
            }
        }
        if (WR == 1) __syncwarp();
        else asm volatile("bar.sync %0, %1;" ::"r"(team + 1), "r"(L));
        if (lid < RBR) {
            const int r = bi * RBR + lid;
            for (int t = 0; t < nt; t++) {
                const float2 *src = tile[team][t] + lid * PS;
                float acc = 0.0f;
#pragma unroll 8
                for (int k = 0; k < G; k++) { const float2 v = src[k]; acc = fmaf(v.y, v.x, acc); }
                if (r < N) { float *yy = y + (size_t)t * ys + r; *yy = resid ? acc + *yy : acc; }
            }
        }
        if (WR == 1) __syncwarp();
        else asm volatile("bar.sync %0, %1;" ::"r"(team + 1), "r"(L));
    }
}

/* ---- GDN (gated delta net) layer pieces ---- */
// ssm_beta / ssm_alpha F32 projections of xn: ggml_vec_dot_f32 order (tiny = 0, one token) or
// tinyBLAS order (tiny = 1, the prompt batch)
// one k_ab row on one warp: the AVX2 ggml_vec_dot_f32 order, or tinyBLAS's (tiny)
__device__ __forceinline__ float ab_row(const float *w, const float *xn, int E, int tiny, int lane) {
    if (!tiny) {
        float a = 0.0f;
        int i = 0;
        for (; i + 256 <= E; i += 256) { /* loads first, then the chain in the same order */
            float wv[8], xv[8];
#pragma unroll
            for (int u = 0; u < 8; u++) { wv[u] = __ldg(w + i + 32 * u + lane); xv[u] = xn[i + 32 * u + lane]; }
#pragma unroll
            for (int u = 0; u < 8; u++) a = fmaf(wv[u], xv[u], a);
        }
        for (; i < E; i += 32) a = fmaf(w[i + lane], xn[i + lane], a);
        return dotg_reduce(a, lane);
    }
    float c = 0.0f;
    if (lane < 8) for (int l = 0; l < E; l += 8) c = fmaf(w[l + lane], xn[l + lane], c);
    return dott_reduce(c, lane);
}
__global__ void k_ab(const float *wb, const float *wa, const float *xn, int E, int NV, int tiny, float *out) {
    const int lane = threadIdx.x & 31;
    xn += (size_t)blockIdx.y * E; out += (size_t)blockIdx.y * 2 * NV;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= 2 * NV) return;
    const float *w = row < NV ? wb + (size_t)row * E : wa + (size_t)(row - NV) * E;
    const float r = ab_row(w, xn, E, tiny, lane);
    if (lane == 0) out[row] = r;
}
/* k_ab's tiny order for a prompt batch, 4 tokens per warp: lanes 8 t' .. 8 t' + 7 run token
 * t = 4 blockIdx.y + t' with dott_reduce's chains and tree inside their group of 8. */
__global__ void k_abt(const float *wb, const float *wa, const float *xn, int E, int NV, int nt, float *out) {
    const int lane = threadIdx.x & 31, s = lane & 7, t = blockIdx.y * 4 + (lane >> 3);
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= 2 * NV) return;
    const float *w = row < NV ? wb + (size_t)row * E : wa + (size_t)(row - NV) * E;
    const float *x = xn + (size_t)min(t, nt - 1) * E;
    float c = 0.0f;
    for (int l = 0; l < E; l += 8) c = fmaf(w[l + s], x[l + s], c);
    float o = __shfl_down_sync(FULL, c, 4, 8); if (s < 4) c = o + c;
    o = __shfl_down_sync(FULL, c, 2, 8); if (s < 2) c = c + o;
    o = __shfl_down_sync(FULL, c, 1, 8); if (s == 0) c = c + o;
    if (s == 0 && t < nt) out[(size_t)t * 2 * NV + row] = c;
}
/* k_abt with float4 loads (E_ABT=2): k_abt's 8 chains of a (row, token) on 2 lanes, lane h holding
 * chains 4h .. 4h + 3, so one LDG.128 of w and one LDS.128 of x (8 tokens staged in smem, ABT_KC
 * columns at a time) feed 4 chains. Lanes 2 t + h of each half warp run token t; a warp covers 2
 * rows, a block 16. The tree is k_abt's (c[s] = c[s + 4] + c[s], then c[s] + c[s + 2], then
 * c[0] + c[1]). Latency bound: the fully unrolled 256-column chunk keeps 16 LDG.128 in flight. */
#define ABT_KC 256
__global__ void __launch_bounds__(256) k_abt2(const float *wb, const float *wa, const float *xn, int E, int NV, int nt, float *out) {
    __shared__ float4 xs[8][ABT_KC / 4 + 2];
    const int lane = threadIdx.x & 31, h = lane & 1, t = (lane >> 1) & 7;
    const int row = blockIdx.x * 16 + (threadIdx.x >> 5) * 2 + (lane >> 4), rr = min(row, 2 * NV - 1);
    const float *w = rr < NV ? wb + (size_t)rr * E : wa + (size_t)(rr - NV) * E;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int k0 = 0; k0 < E; k0 += ABT_KC) {
        const int kn = min(ABT_KC, E - k0) >> 2;
        __syncthreads();
        for (int i = threadIdx.x; i < 8 * kn; i += blockDim.x) {
            const int tt = i / kn, j = i - tt * kn;
            xs[tt][j] = ((const float4 *)(xn + (size_t)min(blockIdx.y * 8 + tt, nt - 1) * E + k0))[j];
        }
        __syncthreads();
        const float4 *wk = (const float4 *)(w + k0) + h, *xk = &xs[t][h];
#pragma unroll 16
        for (int l = 0; l < kn; l += 2) {
            const float4 a = __ldg(wk + l), b = xk[l];
            c0 = fmaf(a.x, b.x, c0); c1 = fmaf(a.y, b.y, c1); c2 = fmaf(a.z, b.z, c2); c3 = fmaf(a.w, b.w, c3);
        }
    }
    const float o0 = __shfl_xor_sync(FULL, c0, 1), o1 = __shfl_xor_sync(FULL, c1, 1);
    const float o2 = __shfl_xor_sync(FULL, c2, 1), o3 = __shfl_xor_sync(FULL, c3, 1);
    c0 = o0 + c0; c1 = o1 + c1; c2 = o2 + c2; c3 = o3 + c3;
    c0 = c0 + c2; c1 = c1 + c3;
    c0 = c0 + c1;
    const int tg = blockIdx.y * 8 + t;
    if (h == 0 && tg < nt && row < 2 * NV) out[(size_t)tg * 2 * NV + row] = c0;
}
// causal conv over [s0 s1 s2 x] (products rounded, summed in order), silu; state shifts
__global__ void k_conv(const float *qkv, const float *cw, float *st, int CH, float *cv, int nt, int qs) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;
    const float *k = cw + 4 * c;
    float w0 = st[c], w1 = st[CH + c], w2 = st[2 * CH + c];
    for (int t = 0; t < nt; t++) {
        const float w3 = qkv[(size_t)t * qs + c];
        float s = 0.0f;
        s += w0 * k[0]; s += w1 * k[1]; s += w2 * k[2]; s += w3 * k[3];
        cv[(size_t)t * CH + c] = d_silu(s);
        w0 = w1; w1 = w2; w2 = w3;
    }
    st[c] = w0; st[CH + c] = w1; st[2 * CH + c] = w2;
}
/* k_conv for a token batch: the nt <= NT inputs of a channel are loaded up front (restrict:
   no store can alias them), then the same chain as k_conv. E_CONV=0 keeps k_conv. */
template <int NT>
__global__ void k_conv2(const float *__restrict__ qkv, const float *__restrict__ cw, float *__restrict__ st, int CH,
                        float *__restrict__ cv, int nt, int qs) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;
    float x[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) x[t] = t < nt ? qkv[(size_t)t * qs + c] : 0.0f;
    const float k0 = cw[4 * c], k1 = cw[4 * c + 1], k2 = cw[4 * c + 2], k3 = cw[4 * c + 3];
    float w0 = st[c], w1 = st[CH + c], w2 = st[2 * CH + c];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t < nt) {
            const float w3 = x[t];
            float s = 0.0f;
            s += w0 * k0; s += w1 * k1; s += w2 * k2; s += w3 * k3;
            cv[(size_t)t * CH + c] = d_silu(s);
            w0 = w1; w1 = w2; w2 = w3;
        }
    }
    st[c] = w0; st[CH + c] = w1; st[2 * CH + c] = w2;
}
// l2_norm per 128-wide head, one warp per head, in place
__global__ void k_l2(float *x, int nh, float eps, int xs) {
    const int lane = threadIdx.x & 31, h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    x += (size_t)blockIdx.y * xs;
    if (h >= nh) return;
    float *v = x + 128 * h;
    const double s = wsum_sq(v, 128, lane);
    const float sc = 1.0f / fmaxf(sqrtf((float)s), eps);
    for (int i = lane; i < 128; i += 32) v[i] = v[i] * sc;
}
// one block per v head; warp per state row j (row j of M is the ref's M + j*DS). A warp runs
// RW rows j, j + nw, .. side by side (independent chains, same per-row arithmetic).
template <int RW>
__global__ void k_gdn(const float *cv0, const float *ab0, const float *ssm_a, const float *dtb, float *st,
                      float *o0, int NV, int NK, float scale, int nt, int CH, int INNER) {
    const int h = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int t = 0; t < nt; t++) {
    const float *cv = cv0 + (size_t)t * CH, *ab = ab0 + (size_t)t * 2 * NV;
    float *o = o0 + (size_t)t * INNER;
    const float *q = cv + 128 * (h % NK), *k = cv + NK * 128 + 128 * (h % NK), *v = cv + 2 * NK * 128 + 128 * h;
    __shared__ float s_be[2];
    if (threadIdx.x == 0) { /* the glibc-exact exp/log run in double (1/32 rate): once per block */
        const float xg = ab[NV + h] + dtb[h];
        const float g = ssm_a[h] * ((xg > 20.0f) ? xg : gm_logf(1.0f + gm_expf(xg)));
        s_be[0] = 1.0f / (1.0f + gm_expf(-ab[h]));
        s_be[1] = gm_expf(g);
    }
    __syncthreads();
    const float bt = s_be[0], eg = s_be[1];
    float kr[4], qr[4];
#pragma unroll
    for (int c = 0; c < 4; c++) { kr[c] = k[32 * c + lane]; qr[c] = q[32 * c + lane]; }
    float *M = st + (size_t)h * 128 * 128;
    for (int j0 = warp; j0 < 128; j0 += RW * nw) {
        float m[RW][4], a[RW], dt[RW], a2[RW];
#pragma unroll
        for (int u = 0; u < RW; u++) {
            a[u] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) { m[u][c] = M[(j0 + u * nw) * 128 + 32 * c + lane] * eg; a[u] = fmaf(m[u][c], kr[c], a[u]); }
        }
#pragma unroll
        for (int u = 0; u < RW; u++) dt[u] = dotg_reduce(a[u], lane);
#pragma unroll
        for (int u = 0; u < RW; u++) {
            const int j = j0 + u * nw;
            const float delta = (v[j] - dt[u]) * bt;
            a2[u] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                m[u][c] = fmaf(kr[c], delta, m[u][c]);
                a2[u] = fmaf(m[u][c], qr[c], a2[u]);
                M[j * 128 + 32 * c + lane] = m[u][c];
            }
        }
#pragma unroll
        for (int u = 0; u < RW; u++) {
            const float oo = dotg_reduce(a2[u], lane) * scale;
            if (lane == 0) o[h * 128 + j0 + u * nw] = oo;
        }
    }
    __syncthreads(); /* s_be is rewritten for the next token */
  }
}
/* dotg_reduce of R rows at once (lane holds a[r] of row r): the same tree per row (lane pairs
 * +16, +8, +4, then +1 on even lanes, then +2), but the first log2 R stages are transposed: a lane
 * keeps one row of a pair and sends the other, so one shuffle serves two rows (IEEE add is
 * commutative, so only the association matters). Row r ends in lane gtr_base(r); lane l's row is
 * gtr_row(l). */
__device__ __forceinline__ constexpr int gtr_off(int k) { return k < 3 ? 16 >> k : k == 3 ? 1 : 2; } /* dotg_reduce's stages */
template <int R> __device__ __forceinline__ int gtr_base(int r) {
    int b = 0;
#pragma unroll
    for (int k = 0; (1 << k) < R; k++) b |= ((r >> k) & 1) * gtr_off(k);
    return b;
}
template <int R> __device__ __forceinline__ int gtr_row(int lane) {
    int r = 0;
#pragma unroll
    for (int k = 0; (1 << k) < R; k++) r |= ((lane & gtr_off(k)) ? 1 : 0) << k;
    return r;
}
template <int R> __device__ __forceinline__ constexpr int gtr_rest() { /* lane bits of the untransposed stages */
    int m = 0;
    for (int k = 0; k < 5; k++) if ((1 << k) >= R) m |= gtr_off(k);
    return m;
}
template <int R>
__device__ __forceinline__ float dotg_reduceT(const float (&a)[R], int lane) {
    float v[R];
#pragma unroll
    for (int i = 0; i < R; i++) v[i] = a[i];
    int k = 0;
#pragma unroll
    for (int n = R; n > 1; n >>= 1, k++) {
        const int st = gtr_off(k);
        const bool up = lane & st;
#pragma unroll
        for (int i = 0; i < n / 2; i++) v[i] = (up ? v[2 * i + 1] : v[2 * i]) + __shfl_xor_sync(FULL, up ? v[2 * i] : v[2 * i + 1], st);
    }
    float z = v[0];
#pragma unroll
    for (; k < 5; k++) z = z + __shfl_down_sync(FULL, z, gtr_off(k));
    return z;
}
/* Chunked k_gdn for nt <= NT tokens (prefill): rows of M are independent, so each warp loads its
 * state rows once, runs them through the nt tokens in order and stores them once (k_gdn reads
 * and writes all of M per token). The per-row, per-token arithmetic is k_gdn's. */
template <int RW, int NT, bool TR>
__global__ void k_gdnc(const float *cv0, const float *ab0, const float *ssm_a, const float *dtb, float *st,
                       float *o0, int NV, int NK, float scale, int nt, int CH, int INNER) {
    const int h = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __shared__ float s_be[NT][2], sq[NT][128], sk[NT][128], sv[TR ? NT : 1][128];
    if (threadIdx.x < nt) { /* the glibc-exact exp/log in double: one thread per token */
        const int t = threadIdx.x;
        const float *ab = ab0 + (size_t)t * 2 * NV;
        const float xg = ab[NV + h] + dtb[h];
        const float g = ssm_a[h] * ((xg > 20.0f) ? xg : gm_logf(1.0f + gm_expf(xg)));
        s_be[t][0] = 1.0f / (1.0f + gm_expf(-ab[h]));
        s_be[t][1] = gm_expf(g);
    }
    for (int i = threadIdx.x; i < nt * 128; i += blockDim.x) {
        const int t = i >> 7, e = i & 127;
        const float *cv = cv0 + (size_t)t * CH;
        sq[t][e] = cv[128 * (h % NK) + e]; sk[t][e] = cv[NK * 128 + 128 * (h % NK) + e];
        if (TR) sv[t][e] = cv[2 * NK * 128 + 128 * h + e];
    }
    __syncthreads();
    float *M = st + (size_t)h * 128 * 128;
    for (int j0 = warp; j0 < 128; j0 += RW * nw) {
        float m[RW][4];
#pragma unroll
        for (int u = 0; u < RW; u++)
#pragma unroll
            for (int c = 0; c < 4; c++) m[u][c] = M[(j0 + u * nw) * 128 + 32 * c + lane];
        for (int t = 0; t < nt; t++) {
            const float bt = s_be[t][0], eg = s_be[t][1];
            const float *v = TR ? sv[t] : cv0 + (size_t)t * CH + 2 * NK * 128 + 128 * h;
            float kr[4], qr[4], a[RW], dt[RW], a2[RW];
#pragma unroll
            for (int c = 0; c < 4; c++) { kr[c] = sk[t][32 * c + lane]; qr[c] = sq[t][32 * c + lane]; }
#pragma unroll
            for (int u = 0; u < RW; u++) {
                a[u] = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; c++) { m[u][c] = m[u][c] * eg; a[u] = fmaf(m[u][c], kr[c], a[u]); }
            }
            if (TR) {
                const float z = dotg_reduceT<RW>(a, lane);
#pragma unroll
                for (int u = 0; u < RW; u++) dt[u] = __shfl_sync(FULL, z, gtr_base<RW>(u));
            } else {
#pragma unroll
                for (int u = 0; u < RW; u++) dt[u] = dotg_reduce(a[u], lane);
            }
#pragma unroll
            for (int u = 0; u < RW; u++) {
                const float delta = (v[j0 + u * nw] - dt[u]) * bt;
                a2[u] = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; c++) { m[u][c] = fmaf(kr[c], delta, m[u][c]); a2[u] = fmaf(m[u][c], qr[c], a2[u]); }
            }
            if (TR) {
                const float oo = dotg_reduceT<RW>(a2, lane) * scale;
                const int u = gtr_row<RW>(lane);
                if (!(lane & gtr_rest<RW>())) o0[(size_t)t * INNER + h * 128 + j0 + u * nw] = oo;
            } else {
#pragma unroll
                for (int u = 0; u < RW; u++) {
                    const float oo = dotg_reduce(a2[u], lane) * scale;
                    if (lane == 0) o0[(size_t)t * INNER + h * 128 + j0 + u * nw] = oo;
                }
            }
        }
#pragma unroll
        for (int u = 0; u < RW; u++)
#pragma unroll
            for (int c = 0; c < 4; c++) M[(j0 + u * nw) * 128 + 32 * c + lane] = m[u][c];
    }
}
// gated norm: silu(z) * rms_norm(o_head) * ssm_norm, warp per head
__global__ void k_gnorm(const float *o, const float *z, const float *w, int nh, float eps, float *out, int zs) {
    const int lane = threadIdx.x & 31, h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    o += (size_t)blockIdx.y * nh * 128; out += (size_t)blockIdx.y * nh * 128; z += (size_t)blockIdx.y * zs;
    if (h >= nh) return;
    const double s = wsum_sq(o + 128 * h, 128, lane);
    const float sc = rms_scale(s, 128, eps);
    for (int i = lane; i < 128; i += 32) {
        const float nrm = (o[128 * h + i] * sc) * w[i];
        out[128 * h + i] = d_silu(z[128 * h + i]) * nrm;
    }
}

/* Decode (one token) GDN fusions, E_GF. k_convl2 = k_conv + k_l2: one block of 128 threads per
 * 128-channel head, q and k heads l2-normed from shared. k_gdnf = k_ab + k_gdn + k_gnorm: block h
 * computes its own beta/alpha rows (k_ab's warp order), runs k_gdn's rows and gates its own 128
 * outputs from shared. Every value keeps the unfused kernels' arithmetic. */
__global__ __launch_bounds__(128) void k_convl2(const float *qkv, const float *cw, float *st, int CH, float *cv,
                                                int nqk, float eps) {
    __shared__ float y[128];
    __shared__ float s_sc;
    const int hd = blockIdx.x, c = hd * 128 + threadIdx.x;
    const float *k = cw + 4 * c;
    const float w0 = st[c], w1 = st[CH + c], w2 = st[2 * CH + c], w3 = qkv[c];
    float s = 0.0f;
    s += w0 * k[0]; s += w1 * k[1]; s += w2 * k[2]; s += w3 * k[3];
    const float v = d_silu(s);
    st[c] = w1; st[CH + c] = w2; st[2 * CH + c] = w3;
    if (hd >= nqk) { cv[c] = v; return; }
    y[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        const double q = wsum_sq(y, 128, threadIdx.x);
        if (threadIdx.x == 0) s_sc = 1.0f / fmaxf(sqrtf((float)q), eps);
    }
    __syncthreads();
    cv[c] = v * s_sc;
}
template <int RW>
__global__ void k_gdnf(const float *cv, const float *wb, const float *wa, const float *xn, int E, int tiny,
                       const float *ssm_a, const float *dtb, float *st, int NV, int NK, float scale,
                       const float *z, const float *nw_, float eps, float *g) {
    const int h = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __shared__ float s_ab[2], s_be[2], so[128], s_sc;
    if (warp < 2 || nw == 1) {
        const int r0 = nw == 1 ? 0 : warp, r1 = nw == 1 ? 2 : warp + 1;
        for (int r = r0; r < r1; r++) {
            const float v = ab_row(r == 0 ? wb + (size_t)h * E : wa + (size_t)h * E, xn, E, tiny, lane);
            if (lane == 0) s_ab[r] = v;
        }
    }
    __syncthreads();
    const float *q = cv + 128 * (h % NK), *k = cv + NK * 128 + 128 * (h % NK), *v = cv + 2 * NK * 128 + 128 * h;
    if (threadIdx.x == 0) {
        const float xg = s_ab[1] + dtb[h];
        const float gg = ssm_a[h] * ((xg > 20.0f) ? xg : gm_logf(1.0f + gm_expf(xg)));
        s_be[0] = 1.0f / (1.0f + gm_expf(-s_ab[0]));
        s_be[1] = gm_expf(gg);
    }
    __syncthreads();
    const float bt = s_be[0], eg = s_be[1];
    float kr[4], qr[4];
#pragma unroll
    for (int c = 0; c < 4; c++) { kr[c] = k[32 * c + lane]; qr[c] = q[32 * c + lane]; }
    float *M = st + (size_t)h * 128 * 128;
    for (int j0 = warp; j0 < 128; j0 += RW * nw) {
        float m[RW][4], a[RW], dt[RW], a2[RW];
#pragma unroll
        for (int u = 0; u < RW; u++) {
            a[u] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) { m[u][c] = M[(j0 + u * nw) * 128 + 32 * c + lane] * eg; a[u] = fmaf(m[u][c], kr[c], a[u]); }
        }
#pragma unroll
        for (int u = 0; u < RW; u++) dt[u] = dotg_reduce(a[u], lane);
#pragma unroll
        for (int u = 0; u < RW; u++) {
            const int j = j0 + u * nw;
            const float delta = (v[j] - dt[u]) * bt;
            a2[u] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                m[u][c] = fmaf(kr[c], delta, m[u][c]);
                a2[u] = fmaf(m[u][c], qr[c], a2[u]);
                M[j * 128 + 32 * c + lane] = m[u][c];
            }
        }
#pragma unroll
        for (int u = 0; u < RW; u++) {
            const float oo = dotg_reduce(a2[u], lane) * scale;
            if (lane == 0) so[j0 + u * nw] = oo;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const double ss = wsum_sq(so, 128, lane);
        if (lane == 0) s_sc = rms_scale(ss, 128, eps);
    }
    __syncthreads();
    const float sc = s_sc;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const float nrm = (so[i] * sc) * nw_[i];
        g[128 * h + i] = d_silu(z[128 * h + i]) * nrm;
    }
}

/* ---- full attention layer pieces (HD 256) ---- */
/* E_KPERM: K cache rows stored lane-major, logical element 32 * c + lane at lane * 8 + c, so the
   8 elements of a lane's score chain are one 16-byte load. Values and chains are unchanged. */
__constant__ int c_kperm;
__device__ __forceinline__ int kix(int d) { return c_kperm ? (d & 31) * 8 + (d >> 5) : d; }
// q/k rms_norm + imrope on the first nrot dims; k and v go to the f16 cache at pos
__global__ void k_qk(const float *buf, const float *qn, const float *kn, const int *posp, float *qo,
                     __half *kc, __half *vc, int NH, int NKV, int nrot, float ts, float eps, int bs_, int qk_after) {
    __shared__ float sh[8][256];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int hh = blockIdx.x * (blockDim.x >> 5) + warp;
    if (hh >= NH + NKV) return;
    const int pos = *posp + blockIdx.y;
    buf += (size_t)blockIdx.y * bs_; qo += (size_t)blockIdx.y * NH * 256;
    const bool isq = hh < NH;
    const float *x = isq ? buf + hh * 512 : buf + NH * 512 + (hh - NH) * 256;
    const float *w = isq ? qn : kn;
    float *y = sh[warp];
    if (!qk_after) {
        const double s = wsum_sq(x, 256, lane);
        const float sc = rms_scale(s, 256, eps);
        for (int i = lane; i < 256; i += 32) y[i] = (x[i] * sc) * w[i];
    } else {
        for (int i = lane; i < 256; i += 32) y[i] = x[i];
    }
    __syncwarp();
    const int half = nrot / 2;
    for (int i = lane; i < half; i += 32) {
        float th = (float)pos; for (int t = 0; t < i; t++) th *= ts;
        const float c = gm_cosf(th), sn = gm_sincos_sinf(th);  // fork: GCC-fused sincosf
        const float x0 = y[i], x1 = y[i + half];
        y[i] = fmaf(x0, c, -(x1 * sn));
        y[i + half] = fmaf(x0, sn, x1 * c);
    }
    __syncwarp();
    if (qk_after) {
        const double s = wsum_sq(y, 256, lane);
        const float sc = rms_scale(s, 256, eps);
        for (int i = lane; i < 256; i += 32) y[i] = (y[i] * sc) * w[i];
        __syncwarp();
    }
    if (isq) {
        for (int i = lane; i < 256; i += 32) qo[hh * 256 + i] = y[i];
    } else {
        const int kh = hh - NH;
        const float *vv = buf + NH * 512 + NKV * 256 + kh * 256;
        __half *kd = kc + (size_t)pos * NKV * 256 + kh * 256, *vd = vc + (size_t)pos * NKV * 256 + kh * 256;
        for (int i = lane; i < 256; i += 32) { kd[kix(i)] = __float2half_rn(y[i]); vd[i] = __float2half_rn(vv[i]); }
    }
}
/* flash attention, f16 K/V, the fork's one_chunk online softmax: per position
 * s = dot(k, f16(q)) * scale; if s > M: M = s, ms = exp(Mold - M), VKQ = f16(VKQ * ms)
 * else vs = exp(s - M); VKQ = f16(fma(v, vs, VKQ)); S = fma(S, ms, vs). The scores and the
 * (ms | vs) of every position only depend on the running max, a prefix max, so they are
 * computed in parallel; the f16 VKQ chain stays sequential per output dim. Then
 * out = VKQ / S * sigmoid(gate). One block of 256 threads per q head. */
#ifndef FAU
#define FAU 16
#endif
#ifndef FAK
#define FAK 4
#endif
__global__ void k_fa(const float *q, const float *buf, const __half *kc, const __half *vc, const int *posp,
                     float *att, float *fao, int NH, int NKV, int ctx, float scale, int bs_) {
    extern __shared__ float fsh[];
    __shared__ float qs[256], cm[256];
    /* one float per position: the score, then in place the weight (ms | vs, >= +0) with the
       sign bit set where the running max moved (ms); 4 B instead of 9 B per position */
    float *sc = fsh;
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = *posp + (int)blockIdx.y + 1, g = h / (NH / NKV);
    q += (size_t)blockIdx.y * NH * 256; buf += (size_t)blockIdx.y * bs_; att += (size_t)blockIdx.y * NH * 256;
    if (fao) fao += (size_t)blockIdx.y * NH * 256;
    qs[tid] = f16r(q[h * 256 + tid]);
    __syncthreads();
    float qr[8];
#pragma unroll
    for (int c = 0; c < 8; c++) qr[c] = qs[32 * c + lane];
    /* FAK positions per warp pass, their K loads issued together */
    for (int ic0 = warp * FAK; ic0 < n; ic0 += 8 * FAK) {
        __half kh[FAK][8];
#pragma unroll
        for (int u = 0; u < FAK; u++) {
            const __half *kr = kc + (size_t)min(ic0 + u, n - 1) * NKV * 256 + g * 256;
#pragma unroll
            for (int c = 0; c < 8; c++) kh[u][c] = kr[kix(32 * c + lane)];
        }
#pragma unroll
        for (int u = 0; u < FAK; u++) {
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; c++) a = fmaf(__half2float(kh[u][c]), qr[c], a);
            const float s = dotg_reduce(a, lane) * scale;
            if (lane == 0 && ic0 + u < n) sc[ic0 + u] = s;
        }
    }
    __syncthreads();
    const int chunk = (n + 255) / 256, lo = min(tid * chunk, n), hi = min(lo + chunk, n);
    float m = -INFINITY;
    for (int i = lo; i < hi; i++) m = fmaxf(m, sc[i]);
    cm[tid] = m;
    __syncthreads();
    if (tid == 0) {
        float run = -INFINITY;
        for (int t = 0; t < 256; t++) { const float v = cm[t]; cm[t] = run; run = fmaxf(run, v); }
    }
    __syncthreads();
    float run = cm[tid];
    for (int i = lo; i < hi; i++) {
        const float s = sc[i];
        if (s > run) { sc[i] = -gm_expf(run - s); run = s; }
        else sc[i] = gm_expf(s - run);
    }
    __syncthreads();
    float vk = 0.0f, S = 0.0f;
    const __half *vp = vc + g * 256 + tid;
    /* the V rows are independent of the f16 chain: issue FAU loads at once so one memory
       latency covers FAU positions instead of one */
    for (int ic0 = 0; ic0 < n; ic0 += FAU) {
        __half vh[FAU];
#pragma unroll
        for (int u = 0; u < FAU; u++) if (ic0 + u < n) vh[u] = vp[(size_t)(ic0 + u) * NKV * 256];
#pragma unroll
        for (int u = 0; u < FAU; u++) {
            if (ic0 + u >= n) break;
            const float sw = sc[ic0 + u], w = fabsf(sw);
            const float vv = __half2float(vh[u]);
            if (__float_as_uint(sw) >> 31) { vk = f16r(vk * w); vk = f16r(fmaf(vv, 1.0f, vk)); S = fmaf(S, w, 1.0f); }
            else { vk = f16r(fmaf(vv, w, vk)); S = fmaf(S, 1.0f, w); }
        }
    }
    const float Si = S == 0.0f ? 0.0f : 1.0f / S;
    const float acc = vk * Si;
    if (fao) fao[h * 256 + tid] = acc;
    att[h * 256 + tid] = acc * d_sigm(buf[h * 512 + 256 + tid]);
}

/* Split form of k_fa, same arithmetic in the same order, three kernels: k_fs computes every
   score with all blocks of the GPU (one block per KV group and 256-position tile, the GQ heads
   of the group share each K load), k_fw turns them into the in-place weights, k_fv runs the f16
   V chain. k_fa serialized the score phase inside one block per head. */
/* FK: K rows per warp pass; MB: minimum resident blocks per SM (register cap, occupancy). */
template <int GQ, int FK, int MB>
__global__ __launch_bounds__(256, MB) void k_fs(const float *q, const __half *kc, const int *posp, float *scg,
                                           int NH, int NKV, int ctx, float scale) {
    __shared__ float qs[GQ][256];
    const int g = blockIdx.x % NKV, base = blockIdx.x / NKV * 256, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = *posp + (int)blockIdx.y + 1, h0 = g * GQ;
    if (base >= n) return;
    q += (size_t)blockIdx.y * NH * 256; scg += (size_t)blockIdx.y * NH * ctx;
    for (int i = tid; i < GQ * 256; i += 256) qs[i >> 8][i & 255] = f16r(q[(h0 + (i >> 8)) * 256 + (i & 255)]);
    __syncthreads();
    float qr[GQ][8];
#pragma unroll
    for (int h = 0; h < GQ; h++)
#pragma unroll
        for (int c = 0; c < 8; c++) qr[h][c] = qs[h][32 * c + lane];
    const int cnt = min(256, n - base);
    for (int i0 = warp * FK; i0 < cnt; i0 += 8 * FK) {
        __half kh[FK][8];
#pragma unroll
        for (int u = 0; u < FK; u++) {
            const __half *kr = kc + (size_t)(base + min(i0 + u, cnt - 1)) * NKV * 256 + g * 256;
#pragma unroll
            for (int c = 0; c < 8; c++) kh[u][c] = kr[kix(32 * c + lane)];
        }
#pragma unroll
        for (int u = 0; u < FK; u++) {
            float a[GQ];
#pragma unroll
            for (int h = 0; h < GQ; h++) a[h] = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const float kv = __half2float(kh[u][c]);
#pragma unroll
                for (int h = 0; h < GQ; h++) a[h] = fmaf(kv, qr[h][c], a[h]);
            }
#pragma unroll
            for (int h = 0; h < GQ; h++) {
                const float sv = dotg_reduce(a[h], lane) * scale;
                if (lane == 0 && i0 + u < cnt) scg[(size_t)(h0 + h) * ctx + base + i0 + u] = sv;
            }
        }
    }
}
/* dotg_reduce's sum for lane 0 only: the predicates go (a lane whose value is read at a stage is one
   the predicated form also updates, and it is read before the stage's add) and so does the broadcast. */
__device__ __forceinline__ float dotg_reduce0(float a) {
    a = a + __shfl_down_sync(FULL, a, 16);
    a = a + __shfl_down_sync(FULL, a, 8);
    a = a + __shfl_down_sync(FULL, a, 4);
    a = a + __shfl_down_sync(FULL, a, 1);
    return a + __shfl_down_sync(FULL, a, 2);
}
/* Lean k_fs (E_FSL): row offsets stepped by a pass instead of recomputed per row, per-head store
   pointers, dotg_reduce0. Same chains, tree and scale as k_fs. */
template <int GQ, int FK, int MB, bool KP = false>
__global__ __launch_bounds__(256, MB) void k_fsl(const float *q, const __half *kc, const int *posp, float *scg,
                                            int NH, int NKV, int ctx, float scale) {
    __shared__ float qs[GQ][256];
    const int g = blockIdx.x % NKV, base = blockIdx.x / NKV * 256, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = *posp + (int)blockIdx.y + 1, h0 = g * GQ;
    if (base >= n) return;
    q += (size_t)blockIdx.y * NH * 256; scg += (size_t)blockIdx.y * NH * ctx;
    for (int i = tid; i < GQ * 256; i += 256) qs[i >> 8][i & 255] = f16r(q[(h0 + (i >> 8)) * 256 + (i & 255)]);
    __syncthreads();
    float qr[GQ][8];
#pragma unroll
    for (int h = 0; h < GQ; h++)
#pragma unroll
        for (int c = 0; c < 8; c++) qr[h][c] = qs[h][32 * c + lane];
    const int cnt = min(256, n - base), rs = NKV * 256;
    const __half *k0 = kc + (size_t)base * rs + g * 256 + (KP ? lane * 8 : lane), *kl = k0 + (size_t)(cnt - 1) * rs;
    float *sp = scg + (size_t)h0 * ctx + base;
    const __half *kp = k0 + (size_t)warp * FK * rs;
    for (int i0 = warp * FK; i0 < cnt; i0 += 8 * FK, kp += (size_t)8 * FK * rs) {
        __half kh[FK][8];
#pragma unroll
        for (int u = 0; u < FK; u++) {
            const __half *kr = i0 + u < cnt ? kp + u * rs : kl;
            if (KP) {
                const uint4 w = *(const uint4 *)kr;
                const __half *wh = (const __half *)&w;
#pragma unroll
                for (int c = 0; c < 8; c++) kh[u][c] = wh[c];
            } else
#pragma unroll
            for (int c = 0; c < 8; c++) kh[u][c] = kr[32 * c];
        }
#pragma unroll
        for (int u = 0; u < FK; u++) {
            float a[GQ];
#pragma unroll
            for (int h = 0; h < GQ; h++) a[h] = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const float kv = __half2float(kh[u][c]);
#pragma unroll
                for (int h = 0; h < GQ; h++) a[h] = fmaf(kv, qr[h][c], a[h]);
            }
            float sv[GQ];
#pragma unroll
            for (int h = 0; h < GQ; h++) sv[h] = dotg_reduce0(a[h]) * scale;
            if (lane == 0 && i0 + u < cnt)
#pragma unroll
                for (int h = 0; h < GQ; h++) sp[(size_t)h * ctx + i0 + u] = sv[h];
        }
    }
}
/* k_fs for a token batch (E_FSB): one block per KV group and 256-position tile scores all nt
   (<= 8) tokens of the chunk, so each K row is loaded and converted once per chunk instead of
   once per token. Per token and head the arithmetic is k_fs's: same 8-element lane chains, same
   dotg_reduce tree, same scale. TR: 32 / GQ positions per warp pass and the pass's 32 trees run
   transposed: at each stage (offsets 16, 8, 4, 1, 2) a lane keeps half its sets and swaps the
   other half with its partner, 31 shuffles for 32 scores instead of 160; every add is
   dotg_reduce's (lower lane + upper lane, addition commutes bitwise). Lane L ends holding set
   (L & 28) | (L & 1) << 1 | (L >> 1 & 1). */
template <int GQ, bool TR, bool KP = false>
__global__ __launch_bounds__(256) void k_fsb(const float *q, const __half *kc, const int *posp, float *scg,
                                            int NH, int NKV, int ctx, float scale, int nt) {
    __shared__ float qs[8][GQ][256];
    const int g = blockIdx.x % NKV, base = blockIdx.x / NKV * 256, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p0 = *posp, h0 = g * GQ, nmax = p0 + nt;
    if (base >= nmax) return;
    for (int i = tid; i < nt * GQ * 256; i += 256) {
        const int t = i / (GQ * 256), h = i / 256 % GQ, e = i & 255;
        qs[t][h][e] = f16r(q[(size_t)t * NH * 256 + (h0 + h) * 256 + e]);
    }
    __syncthreads();
    constexpr int U = TR ? 32 / GQ : FAK;
    const int cnt = min(256, nmax - base);
    const int ms = (lane & 28) | (lane & 1) << 1 | (lane >> 1 & 1), mu = ms / GQ, mh = ms % GQ;
    for (int i0 = warp * U; i0 < cnt; i0 += 8 * U) {
        float kf[U][8];
        {
            __half kh[U][8];
#pragma unroll
            for (int u = 0; u < U; u++) {
                const __half *kr = kc + (size_t)(base + min(i0 + u, cnt - 1)) * NKV * 256 + g * 256;
                if (KP) {
                    const uint4 w = *(const uint4 *)(kr + lane * 8);
                    const __half *wh = (const __half *)&w;
#pragma unroll
                    for (int c = 0; c < 8; c++) kh[u][c] = wh[c];
                } else
#pragma unroll
                for (int c = 0; c < 8; c++) kh[u][c] = kr[kix(32 * c + lane)];
            }
#pragma unroll
            for (int u = 0; u < U; u++)
#pragma unroll
                for (int c = 0; c < 8; c++) kf[u][c] = __half2float(kh[u][c]);
        }
        for (int t = 0; t < nt; t++) {
            const int n = p0 + t + 1;
            if (base + i0 >= n) continue;
            float qr[GQ][8];
#pragma unroll
            for (int h = 0; h < GQ; h++)
#pragma unroll
                for (int c = 0; c < 8; c++) qr[h][c] = qs[t][h][32 * c + lane];
            float *sc = scg + (size_t)t * NH * ctx;
            if (TR) {
                float a[32];
#pragma unroll
                for (int u = 0; u < U; u++) {
#pragma unroll
                    for (int h = 0; h < GQ; h++) a[u * GQ + h] = 0.0f;
#pragma unroll
                    for (int c = 0; c < 8; c++)
#pragma unroll
                        for (int h = 0; h < GQ; h++) a[u * GQ + h] = fmaf(kf[u][c], qr[h][c], a[u * GQ + h]);
                }
#pragma unroll
                for (int st = 0; st < 5; st++) {
                    const int d = st < 3 ? 16 >> st : (st == 3 ? 1 : 2), m = 16 >> st;
                    const bool up = lane & d;
#pragma unroll
                    for (int k = 0; k < m; k++) {
                        const float x = a[k], y = a[k + m];
                        const float o = __shfl_xor_sync(FULL, up ? x : y, d);
                        a[k] = (up ? y : x) + o;
                    }
                }
                if (base + i0 + mu < n) sc[(size_t)(h0 + mh) * ctx + base + i0 + mu] = a[0] * scale;
                continue;
            }
#pragma unroll
            for (int u = 0; u < U; u++) {
                float a[GQ];
#pragma unroll
                for (int h = 0; h < GQ; h++) a[h] = 0.0f;
#pragma unroll
                for (int c = 0; c < 8; c++)
#pragma unroll
                    for (int h = 0; h < GQ; h++) a[h] = fmaf(kf[u][c], qr[h][c], a[h]);
#pragma unroll
                for (int h = 0; h < GQ; h++) {
                    const float sv = dotg_reduce(a[h], lane) * scale;
                    if (lane == 0 && base + i0 + u < n) sc[(size_t)(h0 + h) * ctx + base + i0 + u] = sv;
                }
            }
        }
    }
}
/* fw_expf(x), x <= 0: gm_expf's bits on the FP32 pipe. Float-float evaluation of glibc's own
   formula (same k = rne(x * 32 / ln2), same table, same degree-3 polynomial) to ~2^-45 relative;
   the FP64 gm_expf runs instead when k is near a tie, when the value lies within 2^-38 (relative)
   of a float rounding midpoint, or when the result would be subnormal (x < -87). Certified
   against gm_expf over every float x <= 0 on the Nano (0 mismatches; ideas row 67). */
__device__ float fe_tab[64]; /* 2^(i/32) as glibc's table holds it, hi and lo floats (k_feinit) */
__global__ void k_feinit() {
    const int i = threadIdx.x;
    const double d = gm_asd(gm_exp2f_tab[i] + ((uint64_t)i << 47));
    fe_tab[2 * i] = (float)d; fe_tab[2 * i + 1] = (float)(d - (double)fe_tab[2 * i]);
}
__device__ __forceinline__ void fe_2s(float a, float b, float &s, float &e) {
    s = __fadd_rn(a, b); const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}
__device__ __noinline__ float fe_slow(float x) { return gm_expf(x); }
__device__ __forceinline__ float fw_expf(float x) {
    if (!(x >= -87.0f)) return fe_slow(x);
    const float A1 = 0x1.715476p+5f, A2 = 0x1.4ae0cp-21f, A3 = -0x1p-46f;
    const float ph = __fmul_rn(x, A1), pe = __fmaf_rn(x, A1, -ph);
    const float m1 = __fmul_rn(x, A2), e1 = __fmaf_rn(x, A2, -m1);
    float k = rintf(ph);
    float a, ae, rh, be;
    fe_2s(__fsub_rn(ph, k), pe, a, ae);
    fe_2s(a, m1, rh, be);
    float rl = __fadd_rn(__fadd_rn(__fadd_rn(ae, be), e1), __fmul_rn(x, A3));
    { const float s = __fadd_rn(rh, rl); rl = __fsub_rn(rl, __fsub_rn(s, rh)); rh = s; }
    if (rh > 0.5f) { rh = __fsub_rn(rh, 1.0f); k = __fadd_rn(k, 1.0f); }
    else if (rh < -0.5f) { rh = __fadd_rn(rh, 1.0f); k = __fsub_rn(k, 1.0f); }
    if (fabsf(fabsf(rh) - 0.5f) < 0x1p-20f) return fe_slow(x);
    const float C0 = 0x1.c6af84p-20f, C1H = 0x1.ebfce6p-13f, C1L = -0x1.e0a762p-38f,
                C2H = 0x1.62e43p-6f, C2L = -0x1.e75a54p-35f;
    /* q = C2 r + (C1 + C0 r) r^2 */
    const float t1h = __fmul_rn(C2H, rh), t1e = __fmaf_rn(C2H, rh, -t1h);
    const float t1l = __fadd_rn(__fadd_rn(t1e, __fmul_rn(C2H, rl)), __fmul_rn(C2L, rh));
    float ch, ce; fe_2s(C1H, __fmul_rn(C0, rh), ch, ce);
    const float cl = __fadd_rn(ce, C1L);
    const float r2h = __fmul_rn(rh, rh), r2e = __fadd_rn(__fmaf_rn(rh, rh, -r2h), __fmul_rn(__fmul_rn(2.0f, rh), rl));
    const float t2h = __fmul_rn(ch, r2h), t2e = __fmaf_rn(ch, r2h, -t2h);
    const float t2l = __fadd_rn(__fadd_rn(t2e, __fmul_rn(ch, r2e)), __fmul_rn(cl, r2h));
    float qh, qe; fe_2s(t1h, t2h, qh, qe);
    const float ql = __fadd_rn(__fadd_rn(qe, t1l), t2l);
    /* y = T (1 + q) */
    const int ki = (int)k, ti = ki & 31;
    const float Th = fe_tab[2 * ti], Tl = fe_tab[2 * ti + 1];
    const float m = __fmul_rn(Th, qh), me = __fmaf_rn(Th, qh, -m);
    float yh, ye; fe_2s(Th, m, yh, ye);
    const float rest = __fadd_rn(__fadd_rn(__fadd_rn(ye, me), __fadd_rn(__fmul_rn(Th, ql), Tl)), __fmul_rn(Tl, qh));
    const float f = __fadd_rn(yh, rest);
    const float d = __fadd_rn(__fsub_rn(yh, f), rest);
    const uint32_t fu = __float_as_uint(f);
    const float ulp = __int_as_float((int)(fu & 0x7F800000u) - (23 << 23));
    const float hg = (d < 0.0f && (fu & 0x7FFFFFu) == 0) ? __fmul_rn(ulp, 0.25f) : __fmul_rn(ulp, 0.5f);
    if (fabsf(__fsub_rn(fabsf(d), hg)) < __fmul_rn(f, 0x1p-38f)) return fe_slow(x);
    return __fmul_rn(f, __int_as_float(((ki >> 5) + 127) << 23));
}
template <bool FE>
__global__ __launch_bounds__(256) void k_fw(const int *posp, float *scg, int NH, int ctx) {
    __shared__ float cm[256];
    const int h = blockIdx.x, tid = threadIdx.x;
    const int n = *posp + (int)blockIdx.y + 1;
    float *sc = scg + ((size_t)blockIdx.y * NH + h) * ctx;
    const int chunk = (n + 255) / 256, lo = min(tid * chunk, n), hi = min(lo + chunk, n);
    float m = -INFINITY;
    for (int i = lo; i < hi; i++) m = fmaxf(m, sc[i]);
    cm[tid] = m;
    __syncthreads();
    if (tid == 0) {
        float run = -INFINITY;
        for (int t = 0; t < 256; t++) { const float v = cm[t]; cm[t] = run; run = fmaxf(run, v); }
    }
    __syncthreads();
    float run = cm[tid];
    for (int i = lo; i < hi; i++) {
        const float s = sc[i];
        if (s > run) { sc[i] = -(FE ? fw_expf(run - s) : gm_expf(run - s)); run = s; }
        else sc[i] = FE ? fw_expf(s - run) : gm_expf(s - run);
    }
}
/* k_fw with coalesced float4 groups (E_FWV): thread t takes groups t, t + 256, ... of 4 positions,
   keeps them in registers, and a shuffle scan of the group maxima (tile by tile, carried across
   tiles) gives every group its exclusive prefix max. Each output only depends on its score and the
   max of all earlier scores, so the result is k_fw's for any partition (fmaxf is order-free here;
   a -0 / +0 prefix gives the same s > run tests and the same exp arguments up to a zero's sign). */
template <bool FE>
__global__ __launch_bounds__(256) void k_fwv(const int *posp, float *scg, int NH, int ctx) {
    __shared__ float wm[8];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = *posp + (int)blockIdx.y + 1, T = (n + 1023) >> 10;
    float *sc = scg + ((size_t)blockIdx.y * NH + h) * ctx;
    float4 x[8]; float rn[8];
    float carry = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k >= T) break;
        const int i = 4 * (k * 256 + tid);
        float gm = -INFINITY;
        if (i < n) {
            x[k] = *(const float4 *)(sc + i);
            gm = x[k].x;
            if (i + 1 < n) gm = fmaxf(gm, x[k].y);
            if (i + 2 < n) gm = fmaxf(gm, x[k].z);
            if (i + 3 < n) gm = fmaxf(gm, x[k].w);
        }
        float in = gm;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float o = __shfl_up_sync(FULL, in, off);
            if (lane >= off) in = fmaxf(in, o);
        }
        if (lane == 31) wm[warp] = in;
        float ex = __shfl_up_sync(FULL, in, 1);
        if (lane == 0) ex = -INFINITY;
        __syncthreads();
        float pre = carry, all = carry;
#pragma unroll
        for (int w = 0; w < 8; w++) { const float v = wm[w]; if (w < warp) pre = fmaxf(pre, v); all = fmaxf(all, v); }
        rn[k] = fmaxf(pre, ex);
        carry = all;
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k >= T) break;
        const int i = 4 * (k * 256 + tid);
        if (i >= n) continue;
        float run = rn[k], v[4] = {x[k].x, x[k].y, x[k].z, x[k].w};
        const int m = min(4, n - i);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            if (e >= m) break;
            const float s = v[e];
            if (s > run) { v[e] = -(FE ? fw_expf(run - s) : gm_expf(run - s)); run = s; }
            else v[e] = FE ? fw_expf(s - run) : gm_expf(s - run);
        }
        if (m == 4) *(float4 *)(sc + i) = make_float4(v[0], v[1], v[2], v[3]);
        else for (int e = 0; e < m; e++) sc[i + e] = v[e];
    }
}
#ifndef FVU
#define FVU 4
#endif
/* FVD dims per thread: the weight load, the ms branch and the S chain (equal for every dim)
   are paid once per FVD chains instead of once per chain; FVD independent chains per thread
   still hide the conversion latency */
#define FVD 4
__global__ void k_fv(const float *buf, const __half *vc, const int *posp, const float *scg,
                     float *att, float *fao, int NH, int NKV, int ctx, int bs_) {
    const int h = blockIdx.x, tid = threadIdx.x;
    const int n = *posp + (int)blockIdx.y + 1, g = h / (NH / NKV);
    buf += (size_t)blockIdx.y * bs_; att += (size_t)blockIdx.y * NH * 256;
    if (fao) fao += (size_t)blockIdx.y * NH * 256;
    const float *wp = scg + ((size_t)blockIdx.y * NH + h) * ctx;
    const __half *vp = vc + g * 256 + tid * FVD;
    float vk[FVD], S = 0.0f;
#pragma unroll
    for (int d = 0; d < FVD; d++) vk[d] = 0.0f;
    for (int ic0 = 0; ic0 < n; ic0 += FVU) {
        uint2 vh[FVU]; float sw[FVU];
#pragma unroll
        for (int u = 0; u < FVU; u++)
            if (ic0 + u < n) { vh[u] = *(const uint2 *)(vp + (size_t)(ic0 + u) * NKV * 256); sw[u] = __ldg(wp + ic0 + u); }
#pragma unroll
        for (int u = 0; u < FVU; u++) {
            if (ic0 + u >= n) break;
            const float w = fabsf(sw[u]);
            __half hh[FVD]; memcpy(hh, &vh[u], sizeof(hh));
            if (__float_as_uint(sw[u]) >> 31) {
#pragma unroll
                for (int d = 0; d < FVD; d++) { vk[d] = f16r(vk[d] * w); vk[d] = f16r(fmaf(__half2float(hh[d]), 1.0f, vk[d])); }
                S = fmaf(S, w, 1.0f);
            } else {
#pragma unroll
                for (int d = 0; d < FVD; d++) vk[d] = f16r(fmaf(__half2float(hh[d]), w, vk[d]));
                S = fmaf(S, 1.0f, w);
            }
        }
    }
    const float Si = S == 0.0f ? 0.0f : 1.0f / S;
#pragma unroll
    for (int d = 0; d < FVD; d++) {
        const int j = h * 256 + tid * FVD + d;
        const float acc = vk[d] * Si;
        if (fao) fao[j] = acc;
        att[j] = acc * d_sigm(buf[h * 512 + 256 + tid * FVD + d]);
    }
}

/* k_fv with HG heads of one KV group per thread (FD dims each): the V element is loaded and
   converted once for the HG chains that read it. Per chain the arithmetic and order are k_fv's. */
template <int FD, int HG, bool PF, int U>
__global__ void k_fvg(const float *buf, const __half *vc, const int *posp, const float *scg,
                      float *att, float *fao, int NH, int NKV, int ctx, int bs_, int fvf) {
    const int h0 = blockIdx.x * HG, tid = threadIdx.x;
    const int n = *posp + (int)blockIdx.y + 1, g = h0 / (NH / NKV);
    buf += (size_t)blockIdx.y * bs_; att += (size_t)blockIdx.y * NH * 256;
    if (fao) fao += (size_t)blockIdx.y * NH * 256;
    const float *wp = scg + ((size_t)blockIdx.y * NH + h0) * ctx;
    const __half *vp = vc + g * 256 + tid * FD;
    float vk[HG][FD], S[HG];
#pragma unroll
    for (int j = 0; j < HG; j++) {
        S[j] = 0.0f;
#pragma unroll
        for (int d = 0; d < FD; d++) vk[j][d] = 0.0f;
    }
    __half nvh[U][FD]; float nsw[U][HG];
    auto ld = [&](int i0) {
#pragma unroll
        for (int u = 0; u < U; u++)
            if (i0 + u < n) {
                const __half *vr = vp + (size_t)(i0 + u) * NKV * 256;
                if (FD == 4) { const uint2 x = *(const uint2 *)vr; memcpy(nvh[u], &x, 8); }
                else if (FD == 2) { const uint32_t x = *(const uint32_t *)vr; memcpy(nvh[u], &x, 4); }
                else nvh[u][0] = *vr;
#pragma unroll
                for (int j = 0; j < HG; j++) nsw[u][j] = __ldg(wp + (size_t)j * ctx + i0 + u);
            }
    };
    if (PF) ld(0);
    for (int ic0 = 0; ic0 < n; ic0 += U) {
        if (!PF) ld(ic0);
        __half vh[U][FD]; float sw[U][HG];
        memcpy(vh, nvh, sizeof(vh)); memcpy(sw, nsw, sizeof(sw));
        if (PF && ic0 + U < n) ld(ic0 + U); /* the next group's loads fly under this group's chain */
        if (fvf && ic0 + U <= n) { /* no rescale weight in the group: the straight-line form */
            uint32_t sg = 0;
#pragma unroll
            for (int u = 0; u < U; u++)
#pragma unroll
                for (int j = 0; j < HG; j++) sg |= __float_as_uint(sw[u][j]);
            if (!(sg >> 31)) {
#pragma unroll
                for (int u = 0; u < U; u++) {
                    float vf[FD];
#pragma unroll
                    for (int d = 0; d < FD; d++) vf[d] = __half2float(vh[u][d]);
#pragma unroll
                    for (int j = 0; j < HG; j++) {
                        const float w = sw[u][j];
#pragma unroll
                        for (int d = 0; d < FD; d++) vk[j][d] = f16r(fmaf(vf[d], w, vk[j][d]));
                        S[j] = fmaf(S[j], 1.0f, w);
                    }
                }
                continue;
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (ic0 + u >= n) break;
            float vf[FD];
#pragma unroll
            for (int d = 0; d < FD; d++) vf[d] = __half2float(vh[u][d]);
#pragma unroll
            for (int j = 0; j < HG; j++) {
                const float w = fabsf(sw[u][j]);
                if (__float_as_uint(sw[u][j]) >> 31) {
#pragma unroll
                    for (int d = 0; d < FD; d++) { vk[j][d] = f16r(vk[j][d] * w); vk[j][d] = f16r(fmaf(vf[d], 1.0f, vk[j][d])); }
                    S[j] = fmaf(S[j], w, 1.0f);
                } else {
#pragma unroll
                    for (int d = 0; d < FD; d++) vk[j][d] = f16r(fmaf(vf[d], w, vk[j][d]));
                    S[j] = fmaf(S[j], 1.0f, w);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < HG; j++) {
        const float Si = S[j] == 0.0f ? 0.0f : 1.0f / S[j];
#pragma unroll
        for (int d = 0; d < FD; d++) {
            const int jj = (h0 + j) * 256 + tid * FD + d;
            const float acc = vk[j][d] * Si;
            if (fao) fao[jj] = acc;
            att[jj] = acc * d_sigm(buf[(h0 + j) * 512 + 256 + tid * FD + d]);
        }
    }
}

/* k_fvg<2, HG> with a lean loop (E_FVH): full groups of U positions load the weights of each head
   as float4 (U / 4 per head, ctx % 4 == 0) and V as one half2 word per position without
   predicates, and run the straight-line chain when no weight in the group is a rescale marker;
   other groups and the tail take k_fvg's per-position form. Arithmetic and order are k_fvg's. */
/* f16r with one F2F (R): |y| to half, its bits back to f32 by a 13-bit shift and the exact 2^112
   scale (denormal halves included), y's sign OR'd in. Equal to f16r for every |y| < 65520 (all 2^32
   inputs checked); om keeps the largest scaled value, >= 65536 only where f16r gives inf or NaN. */
template <bool R>
__device__ __forceinline__ float f16rr(float y, float &om) {
    if (!R) return f16r(y);
    const uint32_t h = __half_as_ushort(__float2half_rn(fabsf(y)));
    const float f = __uint_as_float(h << 13) * 0x1p112f;
    om = fmaxf(om, f);
    return __uint_as_float(__float_as_uint(f) | (__float_as_uint(y) & 0x80000000u));
}
template <int HG, int U, bool R, int NX = 0> /* NX: the first NX chains (j, d order) round with f16r, two F2F */
__device__ __forceinline__ float fvh_chain(const float *wp, const uint32_t *vp, int vs, int n, int ctx,
                                           float (&vk)[HG][2], float (&S)[HG]) {
    float om = 0.0f;
#pragma unroll
    for (int j = 0; j < HG; j++) { S[j] = 0.0f; vk[j][0] = 0.0f; vk[j][1] = 0.0f; }
    int ic0 = 0;
    for (; ic0 + U <= n; ic0 += U) {
        uint32_t vw[U]; float sw[U][HG];
        const uint32_t *vr = vp + (size_t)ic0 * vs;
#pragma unroll
        for (int u = 0; u < U; u++) vw[u] = vr[u * vs];
#pragma unroll
        for (int j = 0; j < HG; j++)
#pragma unroll
            for (int q = 0; q < U / 4; q++) {
                const float4 w4 = __ldg((const float4 *)(wp + (size_t)j * ctx + ic0) + q);
                sw[4 * q][j] = w4.x; sw[4 * q + 1][j] = w4.y; sw[4 * q + 2][j] = w4.z; sw[4 * q + 3][j] = w4.w;
            }
        uint32_t sg = 0;
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int j = 0; j < HG; j++) sg |= __float_as_uint(sw[u][j]);
        if (!(sg >> 31)) {
#pragma unroll
            for (int u = 0; u < U; u++) {
                __half2 h2; memcpy(&h2, &vw[u], 4);
                const float v0 = __low2float(h2), v1 = __high2float(h2);
#pragma unroll
                for (int j = 0; j < HG; j++) {
                    const float w = sw[u][j];
                    vk[j][0] = 2 * j < NX ? f16r(fmaf(v0, w, vk[j][0])) : f16rr<R>(fmaf(v0, w, vk[j][0]), om);
                    vk[j][1] = 2 * j + 1 < NX ? f16r(fmaf(v1, w, vk[j][1])) : f16rr<R>(fmaf(v1, w, vk[j][1]), om);
                    S[j] = fmaf(S[j], 1.0f, w);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < U; u++) {
                __half2 h2; memcpy(&h2, &vw[u], 4);
                const float vf[2] = {__low2float(h2), __high2float(h2)};
#pragma unroll
                for (int j = 0; j < HG; j++) {
                    const float w = fabsf(sw[u][j]);
                    if (__float_as_uint(sw[u][j]) >> 31) {
#pragma unroll
                        for (int d = 0; d < 2; d++) { vk[j][d] = f16rr<R>(vk[j][d] * w, om); vk[j][d] = f16rr<R>(fmaf(vf[d], 1.0f, vk[j][d]), om); }
                        S[j] = fmaf(S[j], w, 1.0f);
                    } else {
#pragma unroll
                        for (int d = 0; d < 2; d++) vk[j][d] = f16rr<R>(fmaf(vf[d], w, vk[j][d]), om);
                        S[j] = fmaf(S[j], 1.0f, w);
                    }
                }
            }
        }
    }
    for (; ic0 < n; ic0++) {
        __half2 h2; const uint32_t x = vp[(size_t)ic0 * vs]; memcpy(&h2, &x, 4);
        const float vf[2] = {__low2float(h2), __high2float(h2)};
#pragma unroll
        for (int j = 0; j < HG; j++) {
            const float sw = __ldg(wp + (size_t)j * ctx + ic0), w = fabsf(sw);
            if (__float_as_uint(sw) >> 31) {
#pragma unroll
                for (int d = 0; d < 2; d++) { vk[j][d] = f16rr<R>(vk[j][d] * w, om); vk[j][d] = f16rr<R>(fmaf(vf[d], 1.0f, vk[j][d]), om); }
                S[j] = fmaf(S[j], w, 1.0f);
            } else {
#pragma unroll
                for (int d = 0; d < 2; d++) vk[j][d] = f16rr<R>(fmaf(vf[d], w, vk[j][d]), om);
                S[j] = fmaf(S[j], 1.0f, w);
            }
        }
    }
    return om;
}
template <int HG, int U, bool RB, int NX = 0>
__global__ void k_fvh(const float *buf, const __half *vc, const int *posp, const float *scg,
                      float *att, float *fao, int NH, int NKV, int ctx, int bs_) {
    const int h0 = blockIdx.x * HG, tid = threadIdx.x;
    const int n = *posp + (int)blockIdx.y + 1, g = h0 / (NH / NKV);
    buf += (size_t)blockIdx.y * bs_; att += (size_t)blockIdx.y * NH * 256;
    if (fao) fao += (size_t)blockIdx.y * NH * 256;
    const float *wp = scg + ((size_t)blockIdx.y * NH + h0) * ctx;
    const uint32_t *vp = (const uint32_t *)(vc + g * 256) + tid;
    const int vs = NKV * 128;
    float vk[HG][2], S[HG];
    /* RB: the chain with f16rr<true>; a half overflow anywhere in this thread's chains reruns them with f16r */
    if (!RB || fvh_chain<HG, U, true, NX>(wp, vp, vs, n, ctx, vk, S) >= 65536.0f) fvh_chain<HG, U, false>(wp, vp, vs, n, ctx, vk, S);
#pragma unroll
    for (int j = 0; j < HG; j++) {
        const float Si = S[j] == 0.0f ? 0.0f : 1.0f / S[j];
#pragma unroll
        for (int d = 0; d < 2; d++) {
            const int jj = (h0 + j) * 256 + tid * 2 + d;
            const float acc = vk[j][d] * Si;
            if (fao) fao[jj] = acc;
            att[jj] = acc * d_sigm(buf[(h0 + j) * 512 + 256 + tid * 2 + d]);
        }
    }
}

/* ---- argmax: first index of the maximum ---- */
__device__ __forceinline__ void amx(float &v, int &i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
}
__global__ void k_argmax1(const float *x, int n, float *pv, int *pi) {
    __shared__ float sv[32]; __shared__ int si[32];
    x += (size_t)blockIdx.y * n; pv += blockIdx.y * gridDim.x; pi += blockIdx.y * gridDim.x;
    float v = -INFINITY; int ix = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) amx(v, ix, x[i], i);
    for (int o = 16; o; o >>= 1) amx(v, ix, __shfl_xor_sync(FULL, v, o), __shfl_xor_sync(FULL, ix, o));
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = ix; }
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < (blockDim.x >> 5) ? sv[threadIdx.x] : -INFINITY;
        ix = threadIdx.x < (blockDim.x >> 5) ? si[threadIdx.x] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) amx(v, ix, __shfl_xor_sync(FULL, v, o), __shfl_xor_sync(FULL, ix, o));
        if (threadIdx.x == 0) { pv[blockIdx.x] = v; pi[blockIdx.x] = ix; }
    }
}
__global__ void k_argmax2(const float *pv, const int *pi, int n, int *out) {
    float v = -INFINITY; int ix = 0x7fffffff;
    pv += blockIdx.x * n; pi += blockIdx.x * n; out += blockIdx.x;
    for (int i = threadIdx.x; i < n; i += 32) amx(v, ix, pv[i], pi[i]);
    for (int o = 16; o; o >>= 1) amx(v, ix, __shfl_xor_sync(FULL, v, o), __shfl_xor_sync(FULL, ix, o));
    if (threadIdx.x == 0) *out = ix;
}

/* ======================= host: model ======================= */
#define T_F32 0
#define T_PTQ1 143
#define PTQ_BYTES 28   /* qs[24] qh[2] d(fp16) per 128 weights */
#define T_PQ2 142
#define PQ2_BYTES 34   /* d(fp16) qs[32] per 128 weights, 2-bit code q, weight q - 1 */
#define T_Q4 2
#define Q4_BYTES 18   /* d(fp16) qs[16] per 32 weights, code-8 */
#define T_Q8 8
#define Q8_BYTES 34   /* d(fp16) qs[32] per 32 weights, int8 */
static int wpq2 = -1, wbytes = PTQ_BYTES; /* weight format of the GGUF (all ternary tensors alike) */
static int wmode = -1; /* 0=PTQ1_0 1=PQ2_0 2=Q4_0/Q8_0 mixed per tensor */
static int nohad_s = 0; /* pulsar.nohad: plain activations, no FWHT/signs (HF weights) */
static uint8_t *d_q4buf; static size_t q4_bytes_total; static int q4_kmax;
static int any_low = 0, any_q8 = 0; /* file uses Q4_0 and/or Q8_0 low-bit weights */
typedef struct { const TI *t; int K, N; size_t co, so, q4o; int wt; } DT;   /* device tensor; wt: 0=PTQ1 1=PQ2 2=Q4_0 3=Q8_0; q4o: low-bit padded byte offset */
typedef struct {
    int full, fi;
    float *attn_norm, *post_norm, *ssm_a, *ssm_alpha, *ssm_beta, *conv1d, *dt_bias, *ssm_norm, *q_norm, *k_norm;
    DT in, out, ffu, ffd;   /* in: qkv+gate | q+k+v merged; out: ssm_out | wo; ffu: gate+up; ffd: down */
} Layer;

static int NL, E, FF, NH, NKV, HD = 256, NV, NK, DS = 128, INNER, CH, NROT, VOCAB, BS, GROUPED, TIED, CTX = 4096;
static float EPS, ROPE_BASE, ROPE_TS, FSC, ATTN_SCALE;
static Layer *Ls;
static const TI *tok_t;
static DT head;
static float *d_out_norm_w;
static int nsign; static int sign_w[8]; static float *sign_h[8], *sign_d[8];
static int8_t LUT[256][5];
static uint8_t EV[256]; /* even bits 0,2,4,6 of a byte -> nibble */
static uint64_t TPL[2][256], TPH[2][256], TP2[2][256], TP3[2][256]; /* PTQ1 byte -> plane bit patterns */
static int rp_ref = 0, rp_chk = 0; /* E_RPCHK=1: the per-weight PTQ1 decode re-run on every chunk, compared */
static size_t rp_bad = 0;
static uint4 *d_codes; static __half *d_scales;
static int li_on = 1; /* 32-row tiled weight layout + k_li decode GEMV (E_LI, default on except sm_61) */
static size_t n_codes, n_scales;

static const TI *ptq(const char *n) {
    const TI *t = tget(n, 1);
    if (t->type != T_PTQ1 && t->type != T_PQ2 && t->type != T_Q4 && t->type != T_Q8) {
        fprintf(stderr, "%s: type %u, want PTQ1_0/PQ2_0/Q4_0/Q8_0\n", n, t->type); exit(1);
    }
    if (t->type == T_Q4 || t->type == T_Q8) { /* per-tensor Q4_0/Q8_0 (may be mixed) */
        if (wmode >= 0 && wmode != 2) { fprintf(stderr, "%s: mixed ternary and low-bit weights\n", n); exit(1); }
        wmode = 2;
        return t;
    }
    const int m = t->type == T_PQ2 ? 1 : 0;
    if (wmode < 0) { wmode = m; wpq2 = m == 1; wbytes = wpq2 ? PQ2_BYTES : PTQ_BYTES; }
    else if (wmode != m) { fprintf(stderr, "%s: mixed weight types\n", n); exit(1); }
    return t;
}
static float *f32d(const char *n) {
    const TI *t = tget(n, 1);
    if (t->type != T_F32) { fprintf(stderr, "%s: type %u, want F32\n", n, t->type); exit(1); }
    size_t c = 1; for (int j = 0; j < 4; j++) c *= (size_t)t->ne[j];
    float *d; CK(cudaMalloc(&d, c * 4)); CK(cudaMemcpy(d, t->d, c * 4, cudaMemcpyHostToDevice));
    return d;
}
static int sign_ix(int w) {
    for (int i = 0; i < nsign; i++) if (sign_w[i] == w) return i;
    fprintf(stderr, "no sign vector for width %d\n", w); exit(1);
}
/* merged device tensor: the listed PTQ1 tensors' rows back to back (same K) */
static DT dt_alloc(const TI **ts, int nt) {
    DT d; d.t = NULL; d.K = (int)ts[0]->ne[0]; d.N = 0; d.co = n_codes; d.so = n_scales; d.q4o = 0;
    d.wt = ts[0]->type == T_Q8 ? 3 : ts[0]->type == T_Q4 ? 2 : ts[0]->type == T_PQ2 ? 1 : 0;
    if (d.wt >= 2) { /* Q4_0/Q8_0: raw rows, per-tensor qtype, padded byte accounting */
        for (int i = 0; i < nt; i++) {
            const int wti = ts[i]->type == T_Q8 ? 3 : 2;
            if (wti != d.wt) { fprintf(stderr, "merge: mixed qtype in one tensor\n"); exit(1); }
            d.N += (int)ts[i]->ne[1];
        }
        d.q4o = (q4_bytes_total + 15) & ~(size_t)15;
        const int rb = d.K / 32 * (d.wt == 3 ? 36 : 20); /* padded block: codes + fp16 scale + pad */
        q4_bytes_total = d.q4o + (size_t)d.N * rb;
        if (d.K > q4_kmax) q4_kmax = d.K;
        any_low = 1; if (d.wt == 3) any_q8 = 1;
        return d;
    }
    for (int i = 0; i < nt; i++) {
        if ((int)ts[i]->ne[0] != d.K) { fprintf(stderr, "merge: K mismatch\n"); exit(1); }
        d.N += (int)ts[i]->ne[1];
    }
    const size_t G = d.K / 128;
    const size_t NA = li_on ? ((size_t)d.N + 31) & ~(size_t)31 : (size_t)d.N;
    n_codes += NA * 2 * G; n_scales += NA * G;
    n_scales = (n_scales + 127) & ~(size_t)127;
    return d;
}
/* PTQ1_0 rows -> b0/b1 planes. Trit n of qs[m] is weight 16n + m (m < 16), of qs[16 + m]
 * weight 80 + 8n + m, of qh[h] weight 120 + 2n + h. */
static void repack_rows(const uint8_t *src, int K, int nrows, uint32_t *codes, uint16_t *scales) {
    const int G = K / 128;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; r++) {
        const uint8_t *row = src + (size_t)r * G * wbytes;
        uint32_t *c = codes + (size_t)r * 8 * G;
        if (wpq2) { /* PQ2_0: byte m holds weights 4m..4m+3, code = b0 + 2 b1 already */
            for (int g = 0; g < G; g++) {
                const uint8_t *b = row + PQ2_BYTES * g;
                for (int k = 0; k < 4; k++) {
                    uint32_t p0 = 0, p1 = 0;
                    for (int m = 0; m < 8; m++) {
                        const uint8_t v = b[2 + 8 * k + m];
                        p0 |= (uint32_t)EV[v] << (4 * m);
                        p1 |= (uint32_t)EV[v >> 1] << (4 * m);
                    }
                    c[4 * g + k] = p0; c[4 * G + 4 * g + k] = p1;
                }
                memcpy(scales + (size_t)r * G + g, b, 2);
            }
            continue;
        }
        if (!rp_ref) { /* PTQ1_0 via per-byte plane patterns (TP*): bit 16n / 16 + 8n / 56 + 2n of
                        * byte m's (resp. 16 + m's, 24 + h's) trit n, shifted by m (h) */
            for (int g = 0; g < G; g++) {
                const uint8_t *b = row + PTQ_BYTES * g;
                uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
                for (int m = 0; m < 16; m++) {
                    lo0 |= TPL[0][b[m]] << m; hi0 |= TPH[0][b[m]] << m;
                    lo1 |= TPL[1][b[m]] << m; hi1 |= TPH[1][b[m]] << m;
                }
                for (int m = 0; m < 8; m++) { hi0 |= TP2[0][b[16 + m]] << m; hi1 |= TP2[1][b[16 + m]] << m; }
                for (int h = 0; h < 2; h++) { hi0 |= TP3[0][b[24 + h]] << h; hi1 |= TP3[1][b[24 + h]] << h; }
                uint32_t *c0 = c + 4 * g, *c1 = c + 4 * G + 4 * g;
                c0[0] = (uint32_t)lo0; c0[1] = (uint32_t)(lo0 >> 32); c0[2] = (uint32_t)hi0; c0[3] = (uint32_t)(hi0 >> 32);
                c1[0] = (uint32_t)lo1; c1[1] = (uint32_t)(lo1 >> 32); c1[2] = (uint32_t)hi1; c1[3] = (uint32_t)(hi1 >> 32);
                memcpy(scales + (size_t)r * G + g, b + 26, 2);
            }
            continue;
        }
        for (int g = 0; g < G; g++) {
            const uint8_t *b = row + PTQ_BYTES * g;
            uint32_t p0[4] = {0, 0, 0, 0}, p1[4] = {0, 0, 0, 0};
            int8_t t[128];
            for (int n = 0; n < 5; n++) for (int m = 0; m < 16; m++) t[n * 16 + m] = LUT[b[m]][n];
            for (int n = 0; n < 5; n++) for (int m = 0; m < 8; m++) t[80 + n * 8 + m] = LUT[b[16 + m]][n];
            for (int n = 0; n < 4; n++) for (int h = 0; h < 2; h++) t[120 + n * 2 + h] = LUT[b[24 + h]][n];
            for (int j = 0; j < 128; j++) {
                const int code = t[j] + 1;
                p0[j >> 5] |= (uint32_t)(code & 1) << (j & 31);
                p1[j >> 5] |= (uint32_t)(code >> 1) << (j & 31);
            }
            for (int k = 0; k < 4; k++) { c[4 * g + k] = p0[k]; c[4 * G + 4 * g + k] = p1[k]; }
            memcpy(scales + (size_t)r * G + g, b + 26, 2);
        }
    }
}
static void dt_fill(const DT *d, const TI **ts, int nt) {
    if (d->wt >= 2) { /* Q4_0 -> padded 20B blocks, Q8_0 -> padded 36B blocks (uint32-aligned) on the device */
        const int is8 = d->wt == 3;
        const size_t srb = (size_t)(d->K / 32) * (is8 ? Q8_BYTES : Q4_BYTES);
        const size_t drb = (size_t)(d->K / 32) * (is8 ? 36 : 20);
        size_t row = 0;
        uint8_t *pack = (uint8_t *)malloc((size_t)8192 * drb);
        for (int i = 0; i < nt; i++) {
            const int N = (int)ts[i]->ne[1];
            for (int r0 = 0; r0 < N; r0 += 8192) {
                const int nr = N - r0 < 8192 ? N - r0 : 8192;
                const uint8_t *srcp = ts[i]->d + (size_t)r0 * srb;
                const int nb = d->K / 32;
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < nr; r++)
                    for (int blk = 0; blk < nb; blk++) {
                        if (is8) {
                            uint8_t *dst = pack + ((size_t)r * nb + blk) * 36;
                            const uint8_t *sp = srcp + ((size_t)r * nb + blk) * Q8_BYTES;
                            memcpy(dst, sp + 2, 32); memcpy(dst + 32, sp, 2); dst[34] = 0; dst[35] = 0;
                        } else {
                            uint8_t *dst = pack + ((size_t)r * nb + blk) * 20;
                            const uint8_t *sp = srcp + ((size_t)r * nb + blk) * Q4_BYTES;
                            memcpy(dst, sp + 2, 16); memcpy(dst + 16, sp, 2); dst[18] = 0; dst[19] = 0;
                        }
                    }
                CK(cudaMemcpy(d_q4buf + d->q4o + (row + r0) * drb, pack, (size_t)nr * drb, cudaMemcpyHostToDevice));
            }
            uintptr_t a = (uintptr_t)ts[i]->d & ~(uintptr_t)4095, e = (uintptr_t)(ts[i]->d + (size_t)N * srb) & ~(uintptr_t)4095;
            if (ts[i] != tok_t && e > a) madvise((void *)a, e - a, MADV_DONTNEED);
            row += N;
        }
        free(pack);
        return;
    }
    const int G = d->K / 128, CHUNK = 8192;
    uint32_t *hc = (uint32_t *)malloc((size_t)CHUNK * 8 * G * 4);
    uint16_t *hs = (uint16_t *)malloc((size_t)CHUNK * G * 2);
    uint32_t *tc = li_on ? (uint32_t *)malloc((size_t)CHUNK * 8 * G * 4) : NULL;
    uint16_t *tsb = li_on ? (uint16_t *)malloc((size_t)CHUNK * G * 2) : NULL;
    size_t row = 0;
    for (int i = 0; i < nt; i++) {
        const int N = (int)ts[i]->ne[1];
        for (int r0 = 0; r0 < N; r0 += CHUNK) {
            const int nr = N - r0 < CHUNK ? N - r0 : CHUNK;
            const uint8_t *src = ts[i]->d + (size_t)r0 * G * wbytes;
            repack_rows(src, d->K, nr, hc, hs);
            if (rp_chk && !wpq2) {
                uint32_t *hc2 = (uint32_t *)malloc((size_t)nr * 8 * G * 4); uint16_t *hs2 = (uint16_t *)malloc((size_t)nr * G * 2);
                rp_ref = 1; repack_rows(src, d->K, nr, hc2, hs2); rp_ref = 0;
                if (memcmp(hc, hc2, (size_t)nr * 8 * G * 4) || memcmp(hs, hs2, (size_t)nr * G * 2)) rp_bad++;
                free(hc2); free(hs2);
            }
            if (li_on) { /* rows -> 32-row tiles (a tensor that is not the last must end on a tile) */
                if ((row & 31) || ((nr & 31) && i + 1 < nt)) { fprintf(stderr, "li: rows not tile aligned\n"); exit(1); }
                const int nra = (nr + 31) & ~31;
                memset(tc, 0, (size_t)nra * 8 * G * 4); memset(tsb, 0, (size_t)nra * G * 2);
                for (int r = 0; r < nr; r++)
                    for (int g = 0; g < G; g++) {
                        const size_t t = r >> 5, l = r & 31;
                        memcpy(tc + (t * 64 * G + g * 64 + l) * 4, hc + (size_t)r * 8 * G + 4 * g, 16);
                        memcpy(tc + (t * 64 * G + g * 64 + 32 + l) * 4, hc + (size_t)r * 8 * G + 4 * G + 4 * g, 16);
                        tsb[t * 32 * G + g * 32 + l] = hs[(size_t)r * G + g];
                    }
                CK(cudaMemcpy(d_codes + d->co + (row + r0) * 2 * G, tc, (size_t)nra * 8 * G * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_scales + d->so + (row + r0) * G, tsb, (size_t)nra * G * 2, cudaMemcpyHostToDevice));
            } else {
                CK(cudaMemcpy(d_codes + d->co + (row + r0) * 2 * G, hc, (size_t)nr * 8 * G * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_scales + d->so + (row + r0) * G, hs, (size_t)nr * G * 2, cudaMemcpyHostToDevice));
            }
            /* the source pages are not needed again (embedding rows aside) */
            uintptr_t a = (uintptr_t)src & ~(uintptr_t)4095, e = (uintptr_t)(src + (size_t)nr * G * wbytes) & ~(uintptr_t)4095;
            if (ts[i] != tok_t && e > a) madvise((void *)a, e - a, MADV_DONTNEED);
        }
        row += N;
    }
    free(hc); free(hs); free(tc); free(tsb);
}

static void load(void) {
    char a[64];
    NL = kv_int("qwen35.block_count", 0); E = kv_int("qwen35.embedding_length", 0);
    FF = kv_int("qwen35.feed_forward_length", 0);
    NH = kv_int("qwen35.attention.head_count", 0); NKV = kv_int("qwen35.attention.head_count_kv", 0);
    HD = kv_int("qwen35.attention.key_length", 256);
    NK = kv_int("qwen35.ssm.group_count", 0); NV = kv_int("qwen35.ssm.time_step_rank", 0);
    DS = kv_int("qwen35.ssm.state_size", 128); INNER = kv_int("qwen35.ssm.inner_size", 0);
    CH = INNER + 2 * NK * DS;
    NROT = kv_int("qwen35.rope.dimension_count", 64);
    EPS = kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    ROPE_BASE = kv_f32("qwen35.rope.freq_base", 1e7f);
    ATTN_SCALE = kv_f32("pulsar.attn_scale", 0.0f);
    const int fai = kv_int("qwen35.full_attention_interval", 4);
    BS = kv_int("prism.hadamard.block_size", 0);
    GROUPED = kv_int("prism.hadamard.gdn_v_grouped", 0);
    TIED = kv_int("prism.hadamard.tied_output", 0);
    nohad_s = kv_int("pulsar.nohad", 0);
    if ((!BS && !nohad_s) || kv_int("qwen35.ssm.conv_kernel", 4) != 4 || HD != 256 || DS != 128 || INNER != NV * DS ||
        NROT > (nohad_s ? 256 : 64) || NH % NKV || BS > 4096) {
        fprintf(stderr, "unsupported config\n"); exit(1);
    }
    if (!BS) BS = 1; /* NOHAD: FWHT paths never run */
    if (!nohad_s) {
    uint64_t nw = 0, nv = 0; const int32_t *sw = kv_i32arr("prism.hadamard.sign_widths", &nw);
    const int32_t *sv = kv_i32arr("prism.hadamard.sign_values", &nv);
    uint64_t o = 0;
    for (uint64_t i = 0; i < nw; i++) {
        int32_t swi; memcpy(&swi, sw + i, 4); sign_w[nsign] = swi; sign_h[nsign] = (float *)malloc(sizeof(float) * swi);
        for (int j = 0; j < swi; j++) { int32_t t; memcpy(&t, sv + o + j, 4); sign_h[nsign][j] = (float)t; }
        CK(cudaMalloc(&sign_d[nsign], sizeof(float) * swi));
        CK(cudaMemcpy(sign_d[nsign], sign_h[nsign], sizeof(float) * swi, cudaMemcpyHostToDevice));
        o += swi; nsign++;
    }
    if (o != nv) { fprintf(stderr, "sign_values length\n"); exit(1); }
    }
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    for (int v = 0; v < 256; v++)
        for (int n = 0; n < 5; n++) {
            const int code = (int)(((uint16_t)(uint8_t)(v * pow3[n]) * 3) >> 8); /* trit + 1 */
            for (int p = 0; p < 2; p++) {
                const uint64_t bit = (uint64_t)((code >> p) & 1);
                if (n < 4) TPL[p][v] |= bit << (16 * n); else TPH[p][v] |= bit;
                TP2[p][v] |= bit << (16 + 8 * n);
                if (n < 4) TP3[p][v] |= bit << (56 + 2 * n);
            }
        }
    for (int v = 0; v < 256; v++) { uint8_t e = 0; for (int j = 0; j < 4; j++) e |= ((v >> (2 * j)) & 1) << j; EV[v] = (uint8_t)e; }
    for (int b = 0; b < 256; b++)
        for (int n = 0; n < 5; n++) {
            uint8_t v = (uint8_t)(b * pow3[n]);
            LUT[b][n] = (int8_t)((((uint16_t)v * 3) >> 8) - 1);
        }
    tok_t = ptq("token_embd.weight"); VOCAB = (int)tok_t->ne[1];
    Ls = (Layer *)calloc(NL, sizeof(Layer));
    int nfi_s = 0;
    /* pass 1: layout; pass 2: fill */
    const TI *lt[64][4][3]; int lnt[64][4];
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        L->full = ((l + 1) % fai) == 0;
        L->fi = L->full ? nfi_s++ : -1;
#define N_(s) (snprintf(a, sizeof a, "blk.%d." s, l), a)
        if (L->full) {
            lt[l][0][0] = ptq(N_("attn_q.weight")); lt[l][0][1] = ptq(N_("attn_k.weight"));
            lt[l][0][2] = ptq(N_("attn_v.weight")); lnt[l][0] = 3;
            lt[l][1][0] = ptq(N_("attn_output.weight")); lnt[l][1] = 1;
        } else {
            lt[l][0][0] = ptq(N_("attn_qkv.weight")); lt[l][0][1] = ptq(N_("attn_gate.weight")); lnt[l][0] = 2;
            lt[l][1][0] = ptq(N_("ssm_out.weight")); lnt[l][1] = 1;
        }
        lt[l][2][0] = ptq(N_("ffn_gate.weight")); lt[l][2][1] = ptq(N_("ffn_up.weight")); lnt[l][2] = 2;
        lt[l][3][0] = ptq(N_("ffn_down.weight")); lnt[l][3] = 1;
        L->in = dt_alloc(lt[l][0], lnt[l][0]); L->out = dt_alloc(lt[l][1], lnt[l][1]);
        L->ffu = dt_alloc(lt[l][2], lnt[l][2]); L->ffd = dt_alloc(lt[l][3], lnt[l][3]);
        L->attn_norm = f32d(N_("attn_norm.weight")); L->post_norm = f32d(N_("post_attention_norm.weight"));
        if (L->full) { L->q_norm = f32d(N_("attn_q_norm.weight")); L->k_norm = f32d(N_("attn_k_norm.weight")); }
        else {
            L->ssm_a = f32d(N_("ssm_a")); L->ssm_alpha = f32d(N_("ssm_alpha.weight"));
            L->ssm_beta = f32d(N_("ssm_beta.weight")); L->conv1d = f32d(N_("ssm_conv1d.weight"));
            L->dt_bias = f32d(N_("ssm_dt.bias")); L->ssm_norm = f32d(N_("ssm_norm.weight"));
        }
#undef N_
    }
    d_out_norm_w = f32d("output_norm.weight");
    const TI *ht = TIED ? tok_t : ptq("output.weight");
    head = dt_alloc(&ht, 1);
    fprintf(stderr, "fwd35: weights %.1f MB planes + %.1f MB scales on the GPU\n", n_codes * 16 / 1048576.0, n_scales * 2 / 1048576.0);
    CK(cudaMalloc(&d_codes, n_codes * 16 + (2 << 20))); CK(cudaMalloc(&d_scales, n_scales * 2 + (1 << 20))); /* tail pad */
    if (any_low) { CK(cudaMalloc(&d_q4buf, q4_bytes_total + 4096)); li_on = 0; fprintf(stderr, "fwd35: Q4_0/Q8_0 weights %.1f MB padded on the GPU (per-tensor qtype%s)\n", q4_bytes_total / 1048576.0, any_q8 ? ", Q8 present" : ""); }
    const double t0 = omp_get_wtime();
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        dt_fill(&L->in, lt[l][0], lnt[l][0]); dt_fill(&L->out, lt[l][1], lnt[l][1]);
        dt_fill(&L->ffu, lt[l][2], lnt[l][2]); dt_fill(&L->ffd, lt[l][3], lnt[l][3]);
    }
    dt_fill(&head, &ht, 1);
    fprintf(stderr, "fwd35: repack %.1f s\n", omp_get_wtime() - t0);
    if (rp_chk) fprintf(stderr, "fwd35: E_RPCHK %s (%zu chunks differ)\n", rp_bad ? "FAIL" : "ok", rp_bad);
}

/* host embedding: dequantized row, FWHT, signs (fwd35_ref embed) */
static void embed(int id, float *x) {
    const int nb = E / 128;
    if (tok_t->type == T_Q8) {
        const int nb32 = E / 32;
        const uint8_t *row = tok_t->d + (size_t)id * nb32 * Q8_BYTES;
        for (int i = 0; i < nb32; i++) {
            const uint8_t *b = row + Q8_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            float *y = x + 32 * i;
            for (int j = 0; j < 32; j++) y[j] = (float)(int8_t)b[2 + j] * d;
        }
        return; /* NOHAD: no FWHT/signs on the residual stream */
    }
    if (tok_t->type == T_Q4) {
        const int nb32 = E / 32;
        const uint8_t *row = tok_t->d + (size_t)id * nb32 * Q4_BYTES;
        for (int i = 0; i < nb32; i++) {
            const uint8_t *b = row + Q4_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            float *y = x + 32 * i;
            for (int j = 0; j < 16; j++) { y[2 * j] = (float)((b[2 + j] & 15) - 8) * d; y[2 * j + 1] = (float)((b[2 + j] >> 4) - 8) * d; }
        }
        return; /* NOHAD: no FWHT/signs on the residual stream */
    }
    const uint8_t *row = tok_t->d + (size_t)id * nb * wbytes;
    for (int i = 0; i < nb && wpq2; i++) {
        const uint8_t *b = row + PQ2_BYTES * i;
        uint16_t dh; memcpy(&dh, b, 2);
        const float d = f16f(dh);
        for (int j = 0; j < 128; j++) x[128 * i + j] = (float)(((b[2 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d;
    }
    for (int i = 0; i < nb && !wpq2; i++) {
        const uint8_t *b = row + PTQ_BYTES * i;
        uint16_t dh; memcpy(&dh, b + 26, 2);
        const float d = f16f(dh);
        float *y = x + 128 * i; int o = 0;
        for (int n = 0; n < 5; n++) for (int m = 0; m < 16; m++) y[o++] = (float)LUT[b[m]][n] * d;
        for (int n = 0; n < 5; n++) for (int m = 0; m < 8; m++) y[o++] = (float)LUT[b[16 + m]][n] * d;
        for (int n = 0; n < 4; n++) for (int h = 0; h < 2; h++) y[o++] = (float)LUT[b[24 + h]][n] * d;
    }
    if (nohad_s) return;
    for (int b0 = 0; b0 < E; b0 += BS) {
        float *v = x + b0;
        for (int j = 0; j < BS; j++) v[j] = v[j] * FSC;
        for (int len = 1; len < BS; len <<= 1)
            for (int i = 0; i < BS; i += 2 * len)
                for (int j = 0; j < len; j++) {
                    const float u = v[i + j], w = v[i + len + j];
                    v[i + j] = u + w; v[i + len + j] = u - w;
                }
    }
    const float *s = sign_h[sign_ix(E)];
    for (int i = 0; i < E; i++) x[i] = x[i] * s[i];
}

/* ======================= host: forward ======================= */
static float *d_sc;   /* split attention scores / weights: NTM x NH x CTX */
static int fa_split, fvg;
static float *d_x, *d_xn, *d_buf, *d_cv, *d_ab, *d_o, *d_g, *d_q, *d_att, *d_fao, *d_logits, *d_pv;
static uint32_t *d_pl;
static int *d_pos, *d_pi, *d_out;
static float **d_conv, **d_ssm;
static __half **d_kc, **d_vc;
static cudaStream_t st;
#ifndef NTM
#define NTM 8          /* most tokens per batched forward */
#endif
static int BIG, PLS, HQW; /* d_buf / d_pl per-token strides (floats / words), fp16 q/2 tail words */

static uint32_t *gzc; /* row copy buffer for the next gemv launch (NULL: none) */
template <int G, int WR, int TPB, int RB, int PD, int AD = 1>
static void gemv_t(const DT *d, float *y, int resid) {
    static int nres = 0;
    if (!nres) {
        int per = 0, dev = 0, nsm = 1;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_gemv<G, WR, TPB, RB, PD, AD>, 32 * WR * TPB, 0));
        cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        nres = (per > 0 ? per : 1) * nsm;
    }
    constexpr int RBR = RB * (32 * WR / G);
    const int nbatch = (d->N + RBR - 1) / RBR;
    int nblk = (nbatch + TPB - 1) / TPB;
    if (nblk > nres) nblk = nres;
    k_gemv<G, WR, TPB, RB, PD, AD><<<nblk, 32 * WR * TPB, 0, st>>>(d_codes + d->co, d_scales + d->so, d_pl, y, d->N, resid, gzc);
}
template <int G>
static void gemvN_t(const DT *d, float *y, int resid, int nt, int ys) {
    constexpr int W = 4, RB = 2;
    const dim3 gr((d->N + 32 * W * RB - 1) / (32 * W * RB));
    if (li_on) k_hg<G, W, NTM, 4, RB, 1, 1><<<gr, 32 * W, 0, st>>>(
        d_codes + d->co, d_scales + d->so, d_pl, PLS, (const __half *)(d_pl + PLS - HQW), 2 * PLS, y, ys, d->N, resid, nt);
    else k_hg<G, W, NTM, 4, RB, 1, 0><<<gr, 32 * W, 0, st>>>(
        d_codes + d->co, d_scales + d->so, d_pl, PLS, (const __half *)(d_pl + PLS - HQW), 2 * PLS, y, ys, d->N, resid, nt);
}
template <int G, int WR, int TPB, int RB>
static void gemvP_t(const DT *d, float *y, int resid, int nt, int ys) {
    static int nres = 0;
    if (!nres) {
        int per = 0, dev = 0, nsm = 1;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_gemvN<G, WR, TPB, RB, NTM>, 32 * WR * TPB, 0));
        cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        nres = (per > 0 ? per : 1) * nsm;
    }
    constexpr int RBR = RB * (32 * WR / G);
    const int nbatch = (d->N + RBR - 1) / RBR;
    int nblk = (nbatch + TPB - 1) / TPB;
    if (nblk > nres) nblk = nres;
    k_gemvN<G, WR, TPB, RB, NTM><<<nblk, 32 * WR * TPB, 0, st>>>(d_codes + d->co, d_scales + d->so, d_pl, PLS, y, ys,
                                                                  d->N, resid, nt);
}
/* ---- NOHAD plain activations + Q4_0 GEMV (pulsar.nohad=1) ----
   Activations: plain RMSNorm to d_xn (float, for GDN/alpha/beta readers) plus a
   standard GGML Q8_0 block buffer d_q8 (per 32: fp16 scale + 32 int8) consumed by
   k_q4g. Weights: raw Q4_0 rows in d_q4buf (dt_fill memcpy, no load-time repack). */
static uint8_t *d_q8; static int q8_stride; static float *d_scratch;
__global__ void __launch_bounds__(256) k_norm_plain(const float *x, const float *w, float *xn, int E, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ double sh[256];
    double s = 0.0;
    for (int i = tid; i < E; i += 256) { const double v = x[(size_t)t * E + i]; s += v * v; }
    sh[tid] = s; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float sc = 1.0f / sqrtf((float)(sh[0] / E) + eps);
    for (int i = tid; i < E; i += 256) xn[(size_t)t * E + i] = (x[(size_t)t * E + i] * sc) * w[i];
}
__global__ void __launch_bounds__(32) k_q8qnt(const float *xf, uint8_t *q8, int n, int stride, int istride) {
    const int lane = threadIdx.x & 31, blk = blockIdx.x % (n / 32), tok = blockIdx.x / (n / 32);
    const float *v = xf + (size_t)tok * istride + blk * 32;
    float am = fabsf(v[lane]);
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_down_sync(FULL, am, o));
    am = __shfl_sync(FULL, am, 0);
    const float d = am / 127.0f;
    const float id = am != 0.0f ? 127.0f / am : 0.0f;
    uint8_t *out = q8 + (size_t)tok * stride + blk * 36;
    const __half ds = __float2half_rn(d);
    memcpy(out + 32, &ds, 2);
    out[lane] = (uint8_t)(int8_t)rintf(v[lane] * id);
}
__global__ void k_perm_copy(const float *a, float *b, int n, int nt, int NK_, int NV_) { /* GDN v-grouped permute, DS=128 */
    const int rep = NV_ / NK_;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nt * n; idx += gridDim.x * blockDim.x) {
        const int t = idx / n, i = idx % n, h = i / 128, j = i % 128;
        /* inverse of ref xform perm: o[DS*(r+rep*k)+j] = x[DS*(k+NK*r)+j] */
        const int kk = h / rep, rr = h % rep;
        b[(size_t)t * n + i] = a[(size_t)t * n + (kk + NK_ * rr) * 128 + j];
    }
}
__global__ void k_silu_mul(const float *a, float *out, int n, int nt, int astride, int up_off) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nt * n; idx += gridDim.x * blockDim.x) {
        const int t = idx / n, i = idx % n;
        const float g = a[(size_t)t * astride + i], u = a[(size_t)t * astride + up_off + i];
        out[idx] = (g / (1.0f + expf(-g))) * u;
    }
}
template <int NT>
__global__ void __launch_bounds__(128) k_q4g(const uint8_t *__restrict__ w, const uint8_t *__restrict__ q8,
                                             int K, int N, float *y, int ys, int resid, int nt, int q8stride) {
    /* warp per row; lane owns blocks lane, lane+32, ...; padded layouts make every
       load a uint32: weights 20B/blk ([scale][codes x16][pad]), activations
       36B/blk ([codes x32][scale][pad]) */
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    const int nb = K / 32, rb = nb * 20;
    const uint8_t *row = w + (size_t)r * rb;
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        const uint32_t *b32 = (const uint32_t *)(row + blk * 20);
        __half dh2; memcpy(&dh2, row + blk * 20 + 16, 2);
        const float dw = __half2float(dh2);
        const uint32_t cw0 = b32[0], cw1 = b32[1], cw2 = b32[2], cw3 = b32[3];
        for (int t = 0; t < NT; t++) {
            if (t >= nt) break;
            const uint8_t *qb = q8 + (size_t)t * q8stride + blk * 36;
            __half qh2; memcpy(&qh2, qb + 32, 2);
            const float dx = __half2float(qh2);
            const uint32_t *aw = (const uint32_t *)qb;
            int s = 0;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const uint32_t c = u == 0 ? cw0 : u == 1 ? cw1 : u == 2 ? cw2 : cw3;
                const uint32_t a0 = aw[2 * u], a1 = aw[2 * u + 1];
                s += ((int)(c & 15u) - 8) * (int)(int8_t)(a0 & 255u);
                s += ((int)((c >> 4) & 15u) - 8) * (int)(int8_t)((a0 >> 8) & 255u);
                s += ((int)((c >> 8) & 15u) - 8) * (int)(int8_t)((a0 >> 16) & 255u);
                s += ((int)((c >> 12) & 15u) - 8) * (int)(int8_t)((a0 >> 24) & 255u);
                s += ((int)((c >> 16) & 15u) - 8) * (int)(int8_t)(a1 & 255u);
                s += ((int)((c >> 20) & 15u) - 8) * (int)(int8_t)((a1 >> 8) & 255u);
                s += ((int)((c >> 24) & 15u) - 8) * (int)(int8_t)((a1 >> 16) & 255u);
                s += ((int)((c >> 28) & 15u) - 8) * (int)(int8_t)((a1 >> 24) & 255u);
            }
            acc[t] = fmaf(dw * dx, (float)s, acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) {
        if (t >= nt) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(FULL, a, o);
        if (lane == 0) { float *yy = y + (size_t)t * ys + r; *yy = resid ? a + *yy : a; }
    }
}
template <int NT>
__global__ void __launch_bounds__(128) k_q8g(const uint8_t *__restrict__ w, const uint8_t *__restrict__ q8,
                                             int K, int N, float *y, int ys, int resid, int nt, int q8stride) {
    /* warp per row; padded 36B blocks ([int8 codes x32][fp16 scale][pad]) and 36B Q8
       activations make every read a uint32 */
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    const int nb = K / 32, rb = nb * 36;
    const uint8_t *row = w + (size_t)r * rb;
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        const uint32_t *cw = (const uint32_t *)(row + blk * 36);
        __half dh2; memcpy(&dh2, row + blk * 36 + 32, 2);
        const float dw = __half2float(dh2);
        const uint32_t cw0 = cw[0], cw1 = cw[1], cw2 = cw[2], cw3 = cw[3];
        const uint32_t cw4 = cw[4], cw5 = cw[5], cw6 = cw[6], cw7 = cw[7];
        for (int t = 0; t < NT; t++) {
            if (t >= nt) break;
            const uint8_t *qb = q8 + (size_t)t * q8stride + blk * 36;
            __half qh2; memcpy(&qh2, qb + 32, 2);
            const float dx = __half2float(qh2);
            const uint32_t *aw = (const uint32_t *)qb;
            const uint32_t cws[8] = {cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7};
            int s = 0;
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                const uint32_t c = cws[u], a = aw[u];
                s += (int)(int8_t)(c & 255u) * (int)(int8_t)(a & 255u);
                s += (int)(int8_t)((c >> 8) & 255u) * (int)(int8_t)((a >> 8) & 255u);
                s += (int)(int8_t)((c >> 16) & 255u) * (int)(int8_t)((a >> 16) & 255u);
                s += (int)(int8_t)((c >> 24) & 255u) * (int)(int8_t)((a >> 24) & 255u);
            }
            acc[t] = fmaf(dw * dx, (float)s, acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) {
        if (t >= nt) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(FULL, a, o);
        if (lane == 0) { float *yy = y + (size_t)t * ys + r; *yy = resid ? a + *yy : a; }
    }
}
static void q4_gemv(const DT *d, float *y, int resid, int nt, int ys) {
    const dim3 gr((d->N + 3) / 4);
    if (nt == 1) k_q4g<1><<<gr, 128, 0, st>>>(d_q4buf + d->q4o, d_q8, d->K, d->N, y, ys, resid, nt, q8_stride);
    else k_q4g<NTM><<<gr, 128, 0, st>>>(d_q4buf + d->q4o, d_q8, d->K, d->N, y, ys, resid, nt, q8_stride);
}
static void q8_gemv(const DT *d, float *y, int resid, int nt, int ys) {
    const dim3 gr((d->N + 3) / 4);
    if (nt == 1) k_q8g<1><<<gr, 128, 0, st>>>(d_q4buf + d->q4o, d_q8, d->K, d->N, y, ys, resid, nt, q8_stride);
    else k_q8g<NTM><<<gr, 128, 0, st>>>(d_q4buf + d->q4o, d_q8, d->K, d->N, y, ys, resid, nt, q8_stride);
}
static int hg_on = 1; /* k_hg (fp16 pipe) for batches, else k_gemvN */
static void gemv(const DT *d, float *y, int resid);
static void gemvn(const DT *d, float *y, int resid, int nt, int ys) {
    if (d->wt >= 2) { if (d->wt == 3) q8_gemv(d, y, resid, nt, ys); else q4_gemv(d, y, resid, nt, ys); return; }
    if (nt == 1) { gemv(d, y, resid); return; }
    if (!hg_on) {
        switch (d->K / 128) {
        case 16: gemvP_t<16, 1, 8, 2>(d, y, resid, nt, ys); return;
        case 20: gemvP_t<20, 5, 2, 2>(d, y, resid, nt, ys); return;
        case 32: gemvP_t<32, 1, 8, 2>(d, y, resid, nt, ys); return;
        case 48: gemvP_t<48, 3, 2, 2>(d, y, resid, nt, ys); return;
        case 72: gemvP_t<72, 9, 1, 2>(d, y, resid, nt, ys); return;
        case 96: gemvP_t<96, 3, 2, 2>(d, y, resid, nt, ys); return;
        }
    }
    switch (d->K / 128) {
    case 16: gemvN_t<16>(d, y, resid, nt, ys); break;
    case 20: gemvN_t<20>(d, y, resid, nt, ys); break;
    case 32: gemvN_t<32>(d, y, resid, nt, ys); break;
    case 48: gemvN_t<48>(d, y, resid, nt, ys); break;
    case 72: gemvN_t<72>(d, y, resid, nt, ys); break;
    case 96: gemvN_t<96>(d, y, resid, nt, ys); break;
    default: fprintf(stderr, "gemv: K %d unsupported\n", d->K); exit(1);
    }
}
template <int G, int PD>
static void li_t(const DT *d, float *y, int resid) {
    constexpr int W = 4;
    k_li<G, W, PD><<<(d->N + 32 * W - 1) / (32 * W), 32 * W, 0, st>>>(d_codes + d->co, d_scales + d->so, d_pl, y, d->N, resid, gzc);
}
static void gemv(const DT *d, float *y, int resid) {
    if (d->wt >= 2) { if (d->wt == 3) q8_gemv(d, y, resid, 1, 1); else q4_gemv(d, y, resid, 1, 1); return; }
    if (li_on) {
        switch (d->K / 128) {
        case 16: { static int pd = -1; if (pd < 0) pd = getenv("E_LI16") ? atoi(getenv("E_LI16")) : 2;
            if (pd == 1) li_t<16, 1>(d, y, resid); else if (pd == 4) li_t<16, 4>(d, y, resid); else if (pd == 8) li_t<16, 8>(d, y, resid); else li_t<16, 2>(d, y, resid); return; }
        case 20: li_t<20, 2>(d, y, resid); return;
        case 32: li_t<32, 2>(d, y, resid); return;
        case 48: { static int pd = -1; if (pd < 0) pd = getenv("E_LI48") ? atoi(getenv("E_LI48")) : 2;
            if (pd == 2) li_t<48, 2>(d, y, resid); else if (pd == 8) li_t<48, 8>(d, y, resid); else if (pd == 6) li_t<48, 6>(d, y, resid); else li_t<48, 4>(d, y, resid); return; }
        case 72: li_t<72, 4>(d, y, resid); return;
        case 96: li_t<96, 4>(d, y, resid); return;
        default: fprintf(stderr, "gemv: K %d unsupported\n", d->K); exit(1);
        }
    }
    static int v20 = -1, v72 = -1, v32 = -1, v16 = -1, v48 = -1, v96 = -1;
    if (v20 < 0) {
        const char *e16 = getenv("E_V16"), *e48 = getenv("E_V48");
        v16 = e16 ? atoi(e16) : 0; v48 = e48 ? atoi(e48) : 0;
        const char *e = getenv("E_V20"); v20 = e ? atoi(e) : 0;
        e = getenv("E_V72"); v72 = e ? atoi(e) : 0; e = getenv("E_V32"); v32 = e ? atoi(e) : 0;
        e = getenv("E_V96"); v96 = e ? atoi(e) : 0;
    }
    if (d->K == 12288 && v96) {
        switch (v96) {
        case 1: gemv_t<96, 3, 2, 4, 2>(d, y, resid); return;
        case 2: gemv_t<96, 3, 2, 3, 3, 0>(d, y, resid); return;
        case 3: gemv_t<96, 6, 1, 2, 2, 0>(d, y, resid); return;
        case 4: gemv_t<96, 3, 1, 4, 2, 0>(d, y, resid); return;
        case 5: gemv_t<96, 3, 4, 2, 2, 0>(d, y, resid); return;
        }
    }
    if (d->K == 2048 && v16) {
        switch (v16) {
        case 1: gemv_t<16, 1, 8, 2, 2, 0>(d, y, resid); return;
        case 2: gemv_t<16, 1, 4, 2, 2, 0>(d, y, resid); return;
        }
    }
    if (d->K == 6144 && v48) {
        switch (v48) {
        case 1: gemv_t<48, 3, 2, 4, 2, 0>(d, y, resid); return;
        case 2: gemv_t<48, 3, 2, 3, 3, 0>(d, y, resid); return;
        case 3: gemv_t<48, 3, 2, 3, 3>(d, y, resid); return;
        case 4: gemv_t<48, 3, 1, 3, 3, 0>(d, y, resid); return;
        }
    }
    if (d->K == 2560 && v20) {
        switch (v20) {
        case 1: gemv_t<20, 5, 1, 3, 3, 0>(d, y, resid); return;
        }
    }
    if (d->K == 9216 && v72) {
        switch (v72) {
        case 1: gemv_t<72, 9, 1, 2, 1, 0>(d, y, resid); return;
        }
    }
    if (d->K == 4096 && v32) {
        switch (v32) {
        case 1: gemv_t<32, 1, 8, 4, 2, 0>(d, y, resid); return;
        case 2: gemv_t<32, 1, 8, 3, 3>(d, y, resid); return;
        case 3: gemv_t<32, 1, 4, 4, 2>(d, y, resid); return;
        case 4: gemv_t<32, 2, 4, 4, 2>(d, y, resid); return;
        case 5: gemv_t<32, 1, 8, 6, 3>(d, y, resid); return;
        }
    }
    switch (d->K / 128) {
    case 16: gemv_t<16, 1, 8, 2, 2, 0>(d, y, resid); break;
    case 20: gemv_t<20, 5, 1, 3, 3>(d, y, resid); break;
    case 32: gemv_t<32, 1, 8, 4, 2>(d, y, resid); break;
    case 48: gemv_t<48, 3, 2, 4, 2, 0>(d, y, resid); break;
    case 72: gemv_t<72, 9, 1, 2, 1, 0>(d, y, resid); break;
    case 96: gemv_t<96, 3, 2, 4, 2, 0>(d, y, resid); break;
    default: fprintf(stderr, "gemv: K %d unsupported\n", d->K); exit(1);
    }
}
/* E_SSQ = 1: a residual nt = 1 GEMV into d_x forks a one-warp k_ssq on st2 that sums
 * x^2 as the GEMV's row batches land (same chunked order as wsum_sq), so the next norm_xq of
 * d_x reads the finished sum instead of paying the serial warp reduction. 2 (default): no fork; every
 * one-token norm_xq first runs the one-block k_ssqb on the main stream (E <= 4096) */
static cudaStream_t st2;
static cudaEvent_t evf, evj;
static uint32_t *d_zc;
static int ssq_ready, ssq_on = -1;
static double *d_ssq, *d_ssqn;
static int ssqn_on = 2; /* E_SSQN: batch rms sums once per token, 2 = one k_ssqb block each, 1 = one k_ssqn warp each */
static int fvgv = 0, fvgp = 2; /* E_FVGV / E_FVGP (one token / a token batch): 1 = k_fvg<1, 4>, 2 = k_fvg<2, 4> (4 heads share each V conversion), else k_fvg<2, 2> */
static int fwv_on = 1; /* E_FWV: k_fwv, coalesced float4 groups + shuffle prefix max for the weight pass */
static int fvu8 = 8, fvup = 8; /* E_FVU8 / E_FVUP: positions per group (4, 8, 16) of the mixed-rounding k_fvh, decode / prefill */
static int kperm = 1; /* E_KPERM: lane-major K cache rows (c_kperm), 16-byte K loads in k_fsl / k_fsb */
static int fsl_on = 1; /* E_FSL: lean k_fsl for the one-token score pass (GQ 4) */
static int fsk_d = 21; /* E_FSK: k_fs<4> variant, 10 * K rows per pass + min blocks per SM (0: FAK, 1; 21: 80 registers, 3 blocks per SM) */
static int fvr_on = 3; /* E_FVR: k_fvh rounds with f16rr<true> (bit 0: one token, bit 1: a token batch) */
static int fvx = 1, fvxp = 2; /* E_FVX / E_FVXP (one token / a token batch): the first N V chains of a k_fvh thread round with the two-F2F f16r */
static int fvh_on = 1; /* E_FVH: k_fvh lean-loop V chain (2: groups of 8 positions) */
static int fvu_d = 4; /* E_FVU: k_fvg positions per load group at one token */
static int fvp_on = 1; /* E_FVP: k_fvg issues the next position group's loads before the current chain */
#define FVG_L(PFV, U) if (fvg && (nt > 1 ? fvgp : fvgv) == 1 && NH / NKV % 4 == 0) k_fvg<1, 4, PFV, U><<<dim3(NH / 4, nt), 256, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG, fvf_on); else if (fvg && (nt > 1 ? fvgp : fvgv) == 2 && NH / NKV % 4 == 0) k_fvg<2, 4, PFV, U><<<dim3(NH / 4, nt), 128, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG, fvf_on); else if (fvg) k_fvg<2, 2, PFV, U><<<dim3(NH / 2, nt), 128, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG, fvf_on);
static int fvf_on = 1; /* E_FVF: k_fvg straight-line groups without a rescale weight */
static int fsb_on = 2; /* E_FSB: k_fsb, chunk tokens share each K load (2: transposed reduce, 1: dotg_reduce per score) */
static int fexp_on = 1; /* E_FEXP: k_fw weights with the certified FP32 fw_expf */
static void gemv_res(const DT *d, int nt) {
    if (ssq_on < 0) ssq_on = getenv("E_SSQ") ? atoi(getenv("E_SSQ")) : 2;
    if (nt != 1 || ssq_on != 1) { gemvn(d, d_x, 1, nt, E); return; }
    CK(cudaEventRecord(evf, st)); CK(cudaStreamWaitEvent(st2, evf, 0));
    gzc = d_zc; gemv(d, d_x, 1); gzc = NULL;
    k_ssq<<<1, 32, 0, st2>>>(E, d_zc, d_ssq);
    CK(cudaEventRecord(evj, st2)); CK(cudaStreamWaitEvent(st, evj, 0));
    ssq_ready = 1;
}
static int conv_on = 1; /* E_CONV: prefill causal conv with preloaded inputs (k_conv2) */
static int xqw_on = 1; /* E_XQW: warp-form FWHT + Q8_0 (k_xqw, k_norm_xqw) */
static int xqw_q1 = 2, xqw_qn = 4; /* E_XQWD / E_XQWP: elements per lane at one token / a token batch (16 / Q warps per Hadamard block) */
#define XQW_SW(Q, CALL) switch (Q) { case 1: CALL(1); break; case 2: CALL(2); break; case 4: CALL(4); break; case 8: CALL(8); break; default: CALL(16); }
static void norm_xq(const float *x, const float *w, float *xn, int nt) {
    if (nohad_s) { /* plain RMSNorm -> xn (float) and Q8_0 blocks -> d_q8 for k_q4g */
        float *dst = xn ? xn : d_scratch;
        k_norm_plain<<<nt, 256, 0, st>>>(x, w, dst, E, EPS);
        k_q8qnt<<<nt * (E / 32), 32, 0, st>>>(dst, d_q8, E, q8_stride, E);
        return;
    }
    const double *sp = ssq_ready && nt == 1 && x == d_x ? d_ssq : NULL;
    if (!sp && nt > 1 && ssqn_on == 2 && E <= 4096) {
        if (E <= 2560) k_ssqb<5><<<nt, 512, 0, st>>>(x, E, d_ssqn); else k_ssqb<8><<<nt, 512, 0, st>>>(x, E, d_ssqn);
        sp = d_ssqn;
    }
    if (!sp && nt > 1 && ssqn_on) { k_ssqn<<<nt, 32, 0, st>>>(x, E, d_ssqn); sp = d_ssqn; }
    if (ssq_on < 0) ssq_on = getenv("E_SSQ") ? atoi(getenv("E_SSQ")) : 2;
    if (!sp && nt == 1 && ssq_on == 2 && E <= 4096) {
        if (E <= 2560) k_ssqb<5><<<1, 512, 0, st>>>(x, E, d_ssq); else k_ssqb<8><<<1, 512, 0, st>>>(x, E, d_ssq);
        sp = d_ssq;
    }
    ssq_ready = 0;
    static int nt1 = -1;
    if (nt1 < 0) nt1 = getenv("E_NT") ? atoi(getenv("E_NT")) : 0;
    const int T = nt1 ? (BS < 1024 ? BS : 1024) : (BS / 2 < 1024 ? BS / 2 : 1024); /* E/BS blocks of BS threads overflow 2048/SM at E 2560 */
    if (xqw_on && BS == 512) {
        const int nb = E / BS;
        const int q = nt == 1 ? xqw_q1 : xqw_qn;
#define NXQ(Q) k_norm_xqw<16, Q><<<dim3(nb, nt), 32 * (16 / Q), 0, st>>>(x, w, E, EPS, xn, sign_d[sign_ix(E)], FSC, d_pl, PLS, sp, nb)
        XQW_SW(q, NXQ)
#undef NXQ
        return;
    }
    k_norm_xq<<<dim3(E / BS, nt), T, BS * 4, st>>>(x, w, E, EPS, xn, sign_d[sign_ix(E)], BS, FSC, d_pl, PLS, sp);
}
static void xq(const float *a, const float *b, int mode, int n, int as, int nt) {
    if (nohad_s) { /* plain (optionally permuted / SwiGLU) copy -> Q8_0 blocks for k_q4g */
        if (mode == 2) { /* silu(gate)*up: gate at a[t*as], up at a[t*as+n] (b = a+n base) */
            k_silu_mul<<<(nt * n + 255) / 256, 256, 0, st>>>(a, d_scratch, n, nt, as, n);
            k_q8qnt<<<nt * (n / 32), 32, 0, st>>>(d_scratch, d_q8, n, q8_stride, n);
            return;
        }
        const float *src = a;
        if (mode == 1) { float *dst = b ? const_cast<float *>(b) : d_scratch; k_perm_copy<<<(nt * n + 255) / 256, 256, 0, st>>>(a, dst, n, nt, NK, NV); src = dst; }
        k_q8qnt<<<nt * (n / 32), 32, 0, st>>>(src, d_q8, n, q8_stride, as);
        return;
    }
    if (xqw_on && BS == 512) {
        const int nb = n / BS, q = nt == 1 ? xqw_q1 : xqw_qn, hb = q >= 4 ? q / 4 : 1;
#define XQ(Q) k_xqw<16, Q><<<dim3((nb + hb - 1) / hb, nt), 32 * (16 / Q) * hb, 0, st>>>(a, b, mode, sign_d[sign_ix(n)], FSC, d_pl, NK, NV / NK, as, PLS, nb)
        XQW_SW(q, XQ)
#undef XQ
        return;
    }
    const int T = BS < 1024 ? BS : 1024;
    k_xq<<<dim3(n / BS, nt), T, BS * 4, st>>>(a, b, mode, sign_d[sign_ix(n)], BS, FSC, d_pl, NK, NV / NK, as, PLS);
}

/* E_TDUMP: named intermediates (fork_greedy FG_TDUMP / fwd35_ref R_TDUMP record format) */
static FILE *tdf; static int tcur = -1, tstep = -2;
static void tdump(const char *fmt, int il, const float *dv, int n) {
    if (!tdf || tcur != tstep) return;
    CK(cudaStreamSynchronize(st));
    float *h = (float *)malloc(4 * (size_t)n);
    CK(cudaMemcpy(h, dv, 4 * (size_t)n, cudaMemcpyDeviceToHost));
    char nm[64]; snprintf(nm, sizeof nm, fmt, il);
    uint32_t nl = strlen(nm); uint64_t ne[4] = {(uint64_t)n, 1, 1, 1}, nn = n;
    fwrite(&nl, 4, 1, tdf); fwrite(nm, 1, nl, tdf); fwrite(ne, 8, 4, tdf); fwrite(&nn, 8, 1, tdf); fwrite(h, 4, n, tdf);
    free(h);
}

/* nt consecutive tokens at positions *d_pos .. + nt - 1 (inputs d_x[t]). tiny: the prompt-batch
 * order of the F32 projections. want: 0 no head, 1 logits of the last token, 2 of every token. */
static int gdn_rw = 2, gdn_nw = 2;
static int gf_on = 1; /* E_GF: decode GDN fusions k_convl2 + k_gdnf */
static int abt_on = 2; /* prompt batches (E_ABT): 2 = k_abt2 (float4, tokens staged in smem), 1 = k_abt */
static int gtr_on = 1; /* E_GTR: k_gdnc's row sums of a warp with the transposed dotg_reduceT, v staged in smem */
static int gdn_c = 1, gdn_crw = 8, gdn_cnw = 4; /* chunked k_gdnc for nt > 1 (E_GDNC, E_GCRW, E_GCNW) */ /* rows per warp chain, warps per block (128 % (rw * nw) == 0) */
static void enqueue(int nt, int tiny, int want) {
    ssq_ready = 0;
    const float gscale = 1.0f / sqrtf((float)DS), ascale = ATTN_SCALE > 0 ? ATTN_SCALE : 1.0f / sqrtf((float)HD);
    static int ldbg = -1; if (ldbg < 0) ldbg = getenv("E_LDBG") ? 1 : 0;
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        norm_xq(d_x, L->attn_norm, d_xn, nt);
        gemvn(&L->in, d_buf, 0, nt, BIG);
        if (!L->full) {
            if (nt == 1 && gf_on && !tdf) {
                k_convl2<<<CH / 128, 128, 0, st>>>(d_buf, L->conv1d, d_conv[l], CH, d_cv, 2 * NK, EPS);
                switch (gdn_rw) {
                case 1: k_gdnf<1><<<NV, 32 * gdn_nw, 0, st>>>(d_cv, L->ssm_beta, L->ssm_alpha, d_xn, E, tiny, L->ssm_a, L->dt_bias, d_ssm[l], NV, NK, gscale, d_buf + CH, L->ssm_norm, EPS, d_g); break;
                case 2: k_gdnf<2><<<NV, 32 * gdn_nw, 0, st>>>(d_cv, L->ssm_beta, L->ssm_alpha, d_xn, E, tiny, L->ssm_a, L->dt_bias, d_ssm[l], NV, NK, gscale, d_buf + CH, L->ssm_norm, EPS, d_g); break;
                default: k_gdnf<4><<<NV, 32 * gdn_nw, 0, st>>>(d_cv, L->ssm_beta, L->ssm_alpha, d_xn, E, tiny, L->ssm_a, L->dt_bias, d_ssm[l], NV, NK, gscale, d_buf + CH, L->ssm_norm, EPS, d_g); break;
                }
                xq(d_g, NULL, GROUPED && NV > NK ? 1 : 0, INNER, INNER, nt);
                gemv_res(&L->out, nt);
                goto ffn;
            }
            if (tiny && nt > 1 && abt_on == 2)
                k_abt2<<<dim3((2 * NV + 15) / 16, (nt + 7) / 8), 256, 0, st>>>(L->ssm_beta, L->ssm_alpha, d_xn, E, NV, nt, d_ab);
            else if (tiny && nt > 1 && abt_on)
                k_abt<<<dim3((2 * NV + 3) / 4, (nt + 3) / 4), 128, 0, st>>>(L->ssm_beta, L->ssm_alpha, d_xn, E, NV, nt, d_ab);
            else
                k_ab<<<dim3((2 * NV + 3) / 4, nt), 128, 0, st>>>(L->ssm_beta, L->ssm_alpha, d_xn, E, NV, tiny, d_ab);
            if (conv_on && nt > 1) k_conv2<NTM><<<(CH + 127) / 128, 128, 0, st>>>(d_buf, L->conv1d, d_conv[l], CH, d_cv, nt, BIG);
            else k_conv<<<(CH + 255) / 256, 256, 0, st>>>(d_buf, L->conv1d, d_conv[l], CH, d_cv, nt, BIG);
            tdump("conv_output_silu-%d", l, d_cv, CH);
            tdump("alpha-%d", l, d_ab + NV, NV); tdump("beta-%d", l, d_ab, NV);
            k_l2<<<dim3((2 * NK + 3) / 4, nt), 128, 0, st>>>(d_cv, 2 * NK, EPS, CH);
            if (nt > 1 && gdn_c) {
#define GDNC(RW) do { if (gtr_on) k_gdnc<RW, NTM, true><<<NV, 32 * gdn_cnw, 0, st>>>(d_cv, d_ab, L->ssm_a, L->dt_bias, d_ssm[l], d_o, NV, NK, gscale, nt, CH, INNER); \
                           else k_gdnc<RW, NTM, false><<<NV, 32 * gdn_cnw, 0, st>>>(d_cv, d_ab, L->ssm_a, L->dt_bias, d_ssm[l], d_o, NV, NK, gscale, nt, CH, INNER); } while (0)
                switch (gdn_crw) {
                case 1: GDNC(1); break;
                case 2: GDNC(2); break;
                case 8: GDNC(8); break;
                case 16: GDNC(16); break;
                default: GDNC(4); break;
                }
#undef GDNC

            } else switch (gdn_rw) {
            case 1: k_gdn<1><<<NV, 32 * gdn_nw, 0, st>>>(d_cv, d_ab, L->ssm_a, L->dt_bias, d_ssm[l], d_o, NV, NK, gscale, nt, CH, INNER); break;
            case 2: k_gdn<2><<<NV, 32 * gdn_nw, 0, st>>>(d_cv, d_ab, L->ssm_a, L->dt_bias, d_ssm[l], d_o, NV, NK, gscale, nt, CH, INNER); break;
            default: k_gdn<4><<<NV, 32 * gdn_nw, 0, st>>>(d_cv, d_ab, L->ssm_a, L->dt_bias, d_ssm[l], d_o, NV, NK, gscale, nt, CH, INNER); break;
            }
            tdump("attn_output-%d", l, d_o, INNER);
            k_gnorm<<<dim3((NV + 3) / 4, nt), 128, 0, st>>>(d_o, d_buf + CH, L->ssm_norm, NV, EPS, d_g, BIG);
            tdump("final_output-%d", l, d_g, INNER);
            xq(d_g, NULL, GROUPED && NV > NK ? 1 : 0, INNER, INNER, nt);
            gemv_res(&L->out, nt);
        } else {
            const int fi = L->fi;
            k_qk<<<dim3((NH + NKV + 3) / 4, nt), 128, 0, st>>>(d_buf, L->q_norm, L->k_norm, d_pos, d_q, d_kc[fi], d_vc[fi],
                                                             NH, NKV, NROT, ROPE_TS, EPS, BIG, kv_int("pulsar.qk_after_rope", 0));
            tdump("Qcur-%d", l, d_q, NH * HD);
            if (fa_split) {
                const dim3 gs(NKV * ((CTX + 255) / 256), nt);
                if (fsb_on && nt > 1 && nt <= 8) switch (NH / NKV) {
                case 1: if (fsb_on == 2 && kperm) k_fsb<1, true, true><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); else if (fsb_on == 2) k_fsb<1, true><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); else k_fsb<1, false><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); break;
                case 2: if (fsb_on == 2 && kperm) k_fsb<2, true, true><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); else if (fsb_on == 2) k_fsb<2, true><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); else k_fsb<2, false><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); break;
                default: if (fsb_on == 2 && kperm) k_fsb<4, true, true><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); else if (fsb_on == 2) k_fsb<4, true><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); else k_fsb<4, false><<<gs.x, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale, nt); break;
                } else switch (NH / NKV) {
                case 1: k_fs<1, FAK, 1><<<gs, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale); break;
                case 2: k_fs<2, FAK, 1><<<gs, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale); break;
                default:
#define FS4(FK, MB) k_fs<4, FK, MB><<<gs, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale)
                    if (fsl_on) switch (fsk_d) {
#define FSL(FK, MB) if (kperm) k_fsl<4, FK, MB, true><<<gs, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale); else k_fsl<4, FK, MB><<<gs, 256, 0, st>>>(d_q, d_kc[fi], d_pos, d_sc, NH, NKV, CTX, ascale)
                    case 41: FSL(4, 1); break;
                    case 42: FSL(4, 2); break;
                    case 22: FSL(2, 2); break;
                    case 23: FSL(2, 3); break;
                    case 81: FSL(8, 1); break;
                    case 24: FSL(2, 4); break;
                    case 25: FSL(2, 5); break;
                    case 14: FSL(1, 4); break;
                    default: FSL(2, 1); break;
#undef FSL
                    } else switch (fsk_d) {
                    case 42: FS4(4, 2); break;
                    case 43: FS4(4, 3); break;
                    case 21: FS4(2, 1); break;
                    case 23: FS4(2, 3); break;
                    case 24: FS4(2, 4); break;
                    case 81: FS4(8, 1); break;
                    default: FS4(FAK, 1); break;
                    }
#undef FS4
                    break;
                }
                if (fwv_on && CTX % 4 == 0 && CTX <= 8192) {
                    if (fexp_on) k_fwv<true><<<dim3(NH, nt), 256, 0, st>>>(d_pos, d_sc, NH, CTX);
                    else k_fwv<false><<<dim3(NH, nt), 256, 0, st>>>(d_pos, d_sc, NH, CTX);
                } else if (fexp_on) k_fw<true><<<dim3(NH, nt), 256, 0, st>>>(d_pos, d_sc, NH, CTX);
                else k_fw<false><<<dim3(NH, nt), 256, 0, st>>>(d_pos, d_sc, NH, CTX);
                if (fvh_on && fvg && CTX % 4 == 0 && (nt > 1 ? fvgp : fvgv) != 1) {
                    const int hg4 = (nt > 1 ? fvgp : fvgv) == 2 && NH / NKV % 4 == 0;
#define FVH_X(HG, NX) if ((nt > 1 ? fvup : fvu8) == 16) k_fvh<HG, 16, true, NX><<<dim3(NH / HG, nt), 128, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG); else if ((nt > 1 ? fvup : fvu8) == 8) k_fvh<HG, 8, true, NX><<<dim3(NH / HG, nt), 128, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG); else k_fvh<HG, 4, true, NX><<<dim3(NH / HG, nt), 128, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG)
#define FVH_L(HG, U, RB) if (RB && U == 4 && (nt > 1 ? fvxp : fvx)) switch (nt > 1 ? fvxp : fvx) { case 1: FVH_X(HG, 1); break; case 2: FVH_X(HG, 2); break; case 3: FVH_X(HG, 3); break; case 4: FVH_X(HG, 4); break; default: FVH_X(HG, 6); break; } else k_fvh<HG, U, RB><<<dim3(NH / HG, nt), 128, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG)
                    const bool rb = fvr_on & (nt > 1 ? 2 : 1);
                    if (hg4) { if (fvh_on == 2) FVH_L(4, 8, false); else if (rb) FVH_L(4, 4, true); else FVH_L(4, 4, false); }
                    else { if (fvh_on == 2) FVH_L(2, 8, false); else if (rb) FVH_L(2, 4, true); else FVH_L(2, 4, false); }
#undef FVH_L
                }
                else if (nt == 1 && fvp_on) switch (fvu_d) {
                case 8: FVG_L(true, 8) break;
                case 16: FVG_L(true, 16) break;
                case 32: FVG_L(true, 32) break;
                default: FVG_L(true, 4) break;
                }
                else if (fvp_on) { FVG_L(true, 4) }
                else { FVG_L(false, 4) }
                if (!fvg) k_fv<<<dim3(NH, nt), 256 / FVD, 0, st>>>(d_buf, d_vc[fi], d_pos, d_sc, d_att, tdf ? d_fao : NULL, NH, NKV, CTX, BIG);
            } else
                k_fa<<<dim3(NH, nt), 256, (size_t)CTX * 4, st>>>(d_q, d_buf, d_kc[fi], d_vc[fi], d_pos, d_att,
                                                                 tdf ? d_fao : NULL, NH, NKV, CTX, ascale, BIG);
            tdump("fa_out-%d", l, d_fao, NH * HD);
            tdump("attn_gated-%d", l, d_att, NH * HD);
            xq(d_att, NULL, 0, NH * HD, NH * HD, nt);
            gemv_res(&L->out, nt);
        }
    ffn:
        tdump("attn_residual-%d", l, d_x, E);
        norm_xq(d_x, L->post_norm, d_xn, nt);
        gemvn(&L->ffu, d_buf, 0, nt, BIG);
        xq(d_buf, d_buf + FF, 2, FF, BIG, nt);
        gemv_res(&L->ffd, nt);
        tdump("l_out-%d", l, d_x, E);
    }
    if (!want) return;
    const int nh = want == 2 ? nt : 1;
    norm_xq(d_x + (want == 2 ? 0 : (size_t)(nt - 1) * E), d_out_norm_w, NULL, nh);
    gemvn(&head, d_logits, 0, nh, VOCAB);
    k_argmax1<<<dim3(64, nh), 1024, 0, st>>>(d_logits, VOCAB, d_pv, d_pi);
    k_argmax2<<<nh, 32, 0, st>>>(d_pv, d_pi, 64, d_out);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static cudaGraphExec_t gx[NTM + 1][2][3];
static int use_graph = 1;
static int EOS_ID;
static void run(int nt, int tiny, int want) {
    if (!use_graph || tdf) { enqueue(nt, tiny, want); return; }
    cudaGraphExec_t *e = &gx[nt][tiny][want];
    if (!*e) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        enqueue(nt, tiny, want);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(e, g, NULL, NULL, 0));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaGraphLaunch(*e, st));
}

/* ---- prefix snapshot (E_SNAP_PREFIX=n E_SNAP_FILE=f / E_LOAD_PREFIX=f) ----
   Copies the recurrent state after n prompt tokens (full-layer K/V caches for
   positions [0,n), GDN recurrent states and conv rings) to/from a file, so a
   restarted process can skip re-prefilling the fixed system prefix. The caller
   must guarantee the prompt's first n ids are the same ones snapshotted. */
static void snap_write(const char *path, int N) {
    FILE *f = fopen(path, "wb"); if (!f) { perror(path); exit(1); }
    fwrite("PULSAR-SNAP1", 1, 12, f);
    uint32_t hdr[4] = {(uint32_t)N, (uint32_t)NL, (uint32_t)NKV, (uint32_t)HD};
    fwrite(hdr, 4, 4, f);
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t nb = (size_t)N * NKV * HD * 2;
            uint8_t *hb = (uint8_t *)malloc(nb);
            CK(cudaMemcpy(hb, d_kc[Ls[l].fi], nb, cudaMemcpyDeviceToHost)); fwrite(hb, 1, nb, f);
            CK(cudaMemcpy(hb, d_vc[Ls[l].fi], nb, cudaMemcpyDeviceToHost)); fwrite(hb, 1, nb, f);
            free(hb);
        } else {
            const size_t sb = (size_t)NV * DS * DS * 4, cb = (size_t)3 * CH * 4;
            uint8_t *hb = (uint8_t *)malloc(sb > cb ? sb : cb);
            CK(cudaMemcpy(hb, d_ssm[l], sb, cudaMemcpyDeviceToHost)); fwrite(hb, 1, sb, f);
            CK(cudaMemcpy(hb, d_conv[l], cb, cudaMemcpyDeviceToHost)); fwrite(hb, 1, cb, f);
            free(hb);
        }
    }
    fclose(f);
    fprintf(stderr, "fwd35: prefix snapshot %d tok -> %s\n", N, path);
}
static int snap_read(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    char magic[13] = {0};
    if (fread(magic, 1, 12, f) != 12 || memcmp(magic, "PULSAR-SNAP1", 12)) { fprintf(stderr, "bad snapshot %s\n", path); exit(1); }
    uint32_t hdr[4]; if (fread(hdr, 4, 4, f) != 4) exit(1);
    const int N = (int)hdr[0];
    if ((int)hdr[1] != NL || (int)hdr[2] != NKV || (int)hdr[3] != HD || N > CTX) { fprintf(stderr, "snapshot mismatch\n"); exit(1); }
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t nb = (size_t)N * NKV * HD * 2;
            uint8_t *hb = (uint8_t *)malloc(nb);
            if (fread(hb, 1, nb, f) != nb) exit(1);
            CK(cudaMemcpy(d_kc[Ls[l].fi], hb, nb, cudaMemcpyHostToDevice));
            if (fread(hb, 1, nb, f) != nb) exit(1);
            CK(cudaMemcpy(d_vc[Ls[l].fi], hb, nb, cudaMemcpyHostToDevice));
            free(hb);
        } else {
            const size_t sb = (size_t)NV * DS * DS * 4, cb = (size_t)3 * CH * 4;
            uint8_t *hb = (uint8_t *)malloc(sb > cb ? sb : cb);
            if (fread(hb, 1, sb, f) != sb) exit(1);
            CK(cudaMemcpy(d_ssm[l], hb, sb, cudaMemcpyHostToDevice));
            if (fread(hb, 1, cb, f) != cb) exit(1);
            CK(cudaMemcpy(d_conv[l], hb, cb, cudaMemcpyHostToDevice));
            free(hb);
        }
    }
    fclose(f);
    fprintf(stderr, "fwd35: prefix snapshot loaded (%d tok) from %s\n", N, path);
    return N;
}


/* ---- resident serve mode: in-memory prefix snapshot + OpenAI wrapper pipe ----
   Two snapshot slots: slot 0 (long) = latest captured prefix, slot 1
   (short) = shortest captured prefix.  A single-slot cache thrashes when
   a coincidental consecutive-pair prefix overwrites the universal template
   prefix: the next prompts then miss entirely (and, unlike pure KV, the
   GDN/conv state cannot be truncated to a shorter prefix).  Lookup tries
   long first, then short. */
static cudaEvent_t q_evx[2];
static int *q_cache_ids[2] = {NULL, NULL}; static int q_cache_len[2] = {0, 0};
static uint8_t *q_snap[2] = {NULL, NULL}; static size_t q_snapbytes[2] = {0, 0};
static int *q_prev_ids = NULL; static int q_prev_n = 0;

static void q_snap_capture(int slot, int N) {
    size_t need = 0;
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) need += (size_t)N * NKV * HD * 2 * 2;
        else need += (size_t)NV * DS * DS * 4 + (size_t)3 * CH * 4;
    }
    if (q_snapbytes[slot] < need) { free(q_snap[slot]); q_snap[slot] = (uint8_t *)malloc(need); q_snapbytes[slot] = need; }
    uint8_t *p = q_snap[slot];
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t nb = (size_t)N * NKV * HD * 2;
            CK(cudaMemcpy(p, d_kc[Ls[l].fi], nb, cudaMemcpyDeviceToHost)); p += nb;
            CK(cudaMemcpy(p, d_vc[Ls[l].fi], nb, cudaMemcpyDeviceToHost)); p += nb;
        } else {
            const size_t sb = (size_t)NV * DS * DS * 4, cb = (size_t)3 * CH * 4;
            CK(cudaMemcpy(p, d_ssm[l], sb, cudaMemcpyDeviceToHost)); p += sb;
            CK(cudaMemcpy(p, d_conv[l], cb, cudaMemcpyDeviceToHost)); p += cb;
        }
    }
}
static void q_snap_restore(int slot, int N) {
    const uint8_t *p = q_snap[slot];
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t nb = (size_t)N * NKV * HD * 2;
            CK(cudaMemcpy(d_kc[Ls[l].fi], p, nb, cudaMemcpyHostToDevice)); p += nb;
            CK(cudaMemcpy(d_vc[Ls[l].fi], p, nb, cudaMemcpyHostToDevice)); p += nb;
        } else {
            const size_t sb = (size_t)NV * DS * DS * 4, cb = (size_t)3 * CH * 4;
            CK(cudaMemcpy(d_ssm[l], p, sb, cudaMemcpyHostToDevice)); p += sb;
            CK(cudaMemcpy(d_conv[l], p, cb, cudaMemcpyHostToDevice)); p += cb;
        }
    }
}
static void q_cache_capture(const int *ids, int target) {
    q_snap_capture(0, target);
    free(q_cache_ids[0]); q_cache_ids[0] = (int *)malloc(sizeof(int) * target);
    memcpy(q_cache_ids[0], ids, sizeof(int) * target); q_cache_len[0] = target;
    if (q_cache_len[1] == 0 || target < q_cache_len[1]) {
        q_snap_capture(1, target);
        free(q_cache_ids[1]); q_cache_ids[1] = (int *)malloc(sizeof(int) * target);
        memcpy(q_cache_ids[1], ids, sizeof(int) * target); q_cache_len[1] = target;
    }
}
static void q_state_reset(void) {
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t b = (size_t)CTX * NKV * HD * 2;
            CK(cudaMemsetAsync(d_kc[Ls[l].fi], 0, b, st));
            CK(cudaMemsetAsync(d_vc[Ls[l].fi], 0, b, st));
        } else {
            CK(cudaMemsetAsync(d_conv[l], 0, (size_t)3 * CH * 4, st));
            CK(cudaMemsetAsync(d_ssm[l], 0, (size_t)NV * DS * DS * 4, st));
        }
    }
}
static int q_prefill_seg(const int *ids, int from, int to, int final_want, int pos_start,
                         float *hx, int *hpos, int pch, int tiny) {
    int pos = pos_start, chunk = 0;
    for (int i = from; i < to;) {
        const int nt = to - i < pch ? to - i : pch;
        const int ci = chunk & 1;
        float *hb = hx + (size_t)E * NTM * ci;
        if (chunk >= 2) CK(cudaEventSynchronize(q_evx[ci]));
        for (int t = 0; t < nt; t++) embed(ids[i + t], hb + (size_t)E * t);
        hpos[pos] = pos;
        CK(cudaMemcpyAsync(d_x, hb, 4 * (size_t)E * nt, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_pos, hpos + pos, 4, cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(q_evx[ci], st));
        i += nt; pos += nt; chunk++;
        run(nt, tiny, final_want && i == to ? 1 : 0);
    }
    return pos;
}
static void q_serve_loop(float *hx, int *hpos, int *hid, int pch) {
    char *line = NULL; size_t cap = 0; ssize_t n;
    int *ids = (int *)malloc(sizeof(int) * (CTX + 8));
    int stop_ids[8];
    while ((n = getline(&line, &cap, stdin)) > 0) {
        char *p = line;
        if (*p != 'R') { fprintf(stdout, "ERR badcmd\n"); fflush(stdout); continue; }
        p++;
        int max_new = (int)strtol(p, &p, 10);
        int nstop = (int)strtol(p, &p, 10);
        for (int i = 0; i < nstop && i < 8; i++) stop_ids[i] = (int)strtol(p, &p, 10);
        int np = (int)strtol(p, &p, 10);
        if (np <= 0 || np > CTX) { fprintf(stdout, "ERR prompt_len\n"); fflush(stdout); continue; }
        for (int i = 0; i < np; i++) ids[i] = (int)strtol(p, &p, 10);
        if (max_new < 1) max_new = 1;
        if (max_new > 1024) max_new = 1024;
        int lcp = 0;
        while (lcp < np && lcp < q_prev_n && ids[lcp] == q_prev_ids[lcp]) lcp++;
        int slot = -1;
        for (int s = 0; s < 2; s++)
            if (slot < 0 && q_cache_len[s] > 0 && q_cache_len[s] <= np && memcmp(ids, q_cache_ids[s], sizeof(int) * q_cache_len[s]) == 0) slot = s;
        int use_cache = slot >= 0;
        int start = use_cache ? q_cache_len[slot] : 0;
        int target = 0;
        if (lcp > start && lcp < np) target = lcp;
        else if (lcp == np && np > 1 && lcp > start) target = np - 1;
        if (target > np - 1) target = np - 1;
        const int tiny = np >= 2 ? 1 : 0;
        const double t0 = now();
        int pos;
        if (use_cache) { q_snap_restore(slot, q_cache_len[slot]); pos = q_cache_len[slot]; }
        else { q_state_reset(); pos = 0; }
        if (target > pos) {
            pos = q_prefill_seg(ids, pos, target, 0, pos, hx, hpos, pch, tiny);
            CK(cudaStreamSynchronize(st));
            q_cache_capture(ids, target);
        }
        pos = q_prefill_seg(ids, pos, np, 1, pos, hx, hpos, pch, tiny);
        CK(cudaMemcpyAsync(hid, d_out, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double t1 = now();
        int out_ids[1024], gout = 0, cur = *hid;
        double t2 = t1;
        for (int s = 0; s < max_new; s++) {
            out_ids[gout++] = cur;
            int stop = 0; for (int i = 0; i < nstop && i < 8; i++) if (cur == stop_ids[i]) stop = 1;
            if (stop || s + 1 >= max_new) break;
            embed(cur, hx);
            hpos[pos] = pos;
            CK(cudaMemcpyAsync(d_x, hx, 4 * (size_t)E, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_pos, hpos + pos, 4, cudaMemcpyHostToDevice, st));
            pos++;
            run(1, 0, 1);
            CK(cudaMemcpyAsync(hid, d_out, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            cur = *hid;
            t2 = now();
        }
        fprintf(stdout, "OK %d %.3f %.3f %d %d", gout, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, use_cache ? 1 : 0, np - start);
        for (int i = 0; i < gout; i++) fprintf(stdout, " %d", out_ids[i]);
        fprintf(stdout, "\n"); fflush(stdout);
        free(q_prev_ids); q_prev_ids = (int *)malloc(sizeof(int) * np);
        memcpy(q_prev_ids, ids, sizeof(int) * np); q_prev_n = np;
    }
    free(line); free(ids);
    for (int s = 0; s < 2; s++) { free(q_cache_ids[s]); free(q_snap[s]); }
    free(q_prev_ids);
}

int main(int argc, char **argv) {
    const double tstart = now();
    const int serve = getenv("E_SERVE") ? atoi(getenv("E_SERVE")) : 0;
    if (argc < (serve ? 2 : 4)) { fprintf(stderr, "usage: %s model.gguf N id id ... (or E_SERVE=1 model.gguf)\n", argv[0]); return 1; }
    if (getenv("E_CTX")) CTX = atoi(getenv("E_CTX"));
    if (getenv("E_GRAPH")) use_graph = atoi(getenv("E_GRAPH"));
    CK(cudaFree(0));
    {
        int mj = 0, mn = 0, dv = 0;
        cudaGetDevice(&dv);
        cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dv);
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dv);
        li_on = getenv("E_LI") ? atoi(getenv("E_LI")) : mj * 10 + mn != 61;
    }
    gguf_open(argv[1]);
    if (getenv("E_RPCHK")) rp_chk = atoi(getenv("E_RPCHK"));
    load();
    int N = serve ? 0 : atoi(argv[2]); const int np = serve ? 0 : argc - 3;
    EOS_ID = (int)kv_int("tokenizer.ggml.eos_token_id", 248046);
    ROPE_TS = powf(ROPE_BASE, -2.0f / NROT);
    FSC = 1.0f / sqrtf((float)BS);
    fprintf(stderr, "fwd35: rope theta_scale %a\n", ROPE_TS);
    fprintf(stderr, "fwd35: L=%d E=%d FF=%d H=%d/%d NV=%d NK=%d BS=%d grouped=%d tied=%d vocab=%d ctx=%d\n",
            NL, E, FF, NH, NKV, NV, NK, BS, GROUPED, TIED, VOCAB, CTX);
    if (np + N > CTX) { fprintf(stderr, "prompt + generation exceeds ctx %d\n", CTX); return 1; }
    if ((size_t)CTX * 4 > 48 * 1024 - 2048) { fprintf(stderr, "ctx too large for the attention kernel\n"); return 1; }
    CK(cudaFuncSetAttribute(k_fa, cudaFuncAttributeMaxDynamicSharedMemorySize, CTX * 4));
    int big = FF * 2; if (CH + INNER > big) big = CH + INNER; if (2 * NH * HD + 2 * NKV * HD > big) big = 2 * NH * HD + 2 * NKV * HD;
    int kmax = E; if (FF > kmax) kmax = FF; if (INNER > kmax) kmax = INNER; if (NH * HD > kmax) kmax = NH * HD;
    BIG = big; HQW = kmax / 2; PLS = kmax / 32 * 10 + HQW;
    { const int o = PLS - HQW; CK(cudaMemcpyToSymbol(c_hqo, &o, sizeof o)); }
    CK(cudaMalloc(&d_x, 4 * (size_t)NTM * E)); CK(cudaMalloc(&d_xn, 4 * (size_t)NTM * E));
    CK(cudaMalloc(&d_buf, 4 * (size_t)NTM * big));
    CK(cudaMalloc(&d_cv, 4 * (size_t)NTM * CH)); CK(cudaMalloc(&d_ab, 4 * (size_t)NTM * 2 * NV));
    CK(cudaMalloc(&d_o, 4 * (size_t)NTM * INNER)); CK(cudaMalloc(&d_g, 4 * (size_t)NTM * INNER));
    CK(cudaMalloc(&d_q, 4 * (size_t)NTM * NH * HD)); CK(cudaMalloc(&d_att, 4 * (size_t)NTM * NH * HD));
    fa_split = NH % NKV == 0 && (NH / NKV == 1 || NH / NKV == 2 || NH / NKV == 4) && (!getenv("E_FASPLIT") || atoi(getenv("E_FASPLIT")));
    if (fa_split) CK(cudaMalloc(&d_sc, 4 * (size_t)NTM * NH * CTX));
    fvg = NH / NKV % 2 == 0 && (!getenv("E_FVG") || atoi(getenv("E_FVG"))); /* 2 heads x 2 dims per k_fvg thread */
    CK(cudaMalloc(&d_fao, 4 * (size_t)NTM * NH * HD)); CK(cudaMalloc(&d_logits, 4 * (size_t)NTM * VOCAB));
    CK(cudaMalloc(&d_pv, 4 * 64 * NTM)); CK(cudaMalloc(&d_pi, 4 * 64 * NTM)); CK(cudaMalloc(&d_out, 4 * NTM));
    CK(cudaMalloc(&d_pos, 4));
    CK(cudaMalloc(&d_pl, 4 * (size_t)NTM * PLS));
    if (any_low) { q8_stride = q4_kmax / 32 * 36; CK(cudaMalloc(&d_q8, (size_t)NTM * q8_stride)); CK(cudaMalloc(&d_scratch, 4 * (size_t)NTM * (BIG > q4_kmax ? BIG : q4_kmax))); }
    d_conv = (float **)calloc(NL, sizeof(float *)); d_ssm = (float **)calloc(NL, sizeof(float *));
    d_kc = (__half **)calloc(NL, sizeof(__half *)); d_vc = (__half **)calloc(NL, sizeof(__half *));
    size_t stbytes = 0;
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t b = (size_t)CTX * NKV * HD * 2;
            CK(cudaMalloc(&d_kc[Ls[l].fi], b)); CK(cudaMalloc(&d_vc[Ls[l].fi], b));
            CK(cudaMemset(d_kc[Ls[l].fi], 0, b)); CK(cudaMemset(d_vc[Ls[l].fi], 0, b)); stbytes += 2 * b;
        } else {
            CK(cudaMalloc(&d_conv[l], 4 * (size_t)3 * CH)); CK(cudaMemset(d_conv[l], 0, 4 * (size_t)3 * CH));
            CK(cudaMalloc(&d_ssm[l], 4 * (size_t)NV * DS * DS)); CK(cudaMemset(d_ssm[l], 0, 4 * (size_t)NV * DS * DS));
            stbytes += 4 * ((size_t)3 * CH + (size_t)NV * DS * DS);
        }
    }
    fprintf(stderr, "fwd35: state %.1f MB (K/V f16 at ctx %d, GDN, conv)\n", stbytes / 1048576.0, CTX);
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&evf, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&evj, cudaEventDisableTiming));
    CK(cudaMalloc(&d_zc, 4 * (size_t)E)); CK(cudaMemset(d_zc, 0xff, 4 * (size_t)E)); CK(cudaMalloc(&d_ssq, 8)); CK(cudaMalloc(&d_ssqn, 8 * NTM));
    float *hx; CK(cudaMallocHost(&hx, sizeof(float) * E * NTM * 2)); /* two prompt staging buffers */
    int *hpos; CK(cudaMallocHost(&hpos, sizeof(int) * (serve ? (CTX + 8) : (np + N + 2))));
    int *hid; CK(cudaMallocHost(&hid, sizeof(int) * NTM));
    float *hl = NULL;
    const char *dump = getenv("E_DUMP");
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    if (df) hl = (float *)malloc(4 * (size_t)VOCAB);
    if (getenv("E_TDUMP")) { tdf = fopen(getenv("E_TDUMP"), "wb"); tstep = atoi(getenv("E_TSTEP")); }
    /* batched prefill: on sm_53 the POPC batch k_gemvN ran 1.36-1.81x slower per token than
     * nt = 1 (ALU-bound per (row, token)); the fp16 k_hg runs nt = 8 1.5-1.67x faster per token
     * (Nano, 4B). sm_61 keeps k_gemvN (3.3x faster at nt = 8 there; its fp16 pipe is 1/64 rate).
     * E_HG=0 forces k_gemvN. */
    int ccmaj = 0, ccmin = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&ccmin, cudaDevAttrComputeCapabilityMinor, dev);
    hg_on = getenv("E_HG") ? atoi(getenv("E_HG")) : ccmaj * 10 + ccmin != 61;
    if (li_on) hg_on = 1; /* k_gemvN reads the row-major layout only */
    int pch = getenv("E_PCHUNK") ? atoi(getenv("E_PCHUNK")) : NTM;
    if (pch < 1) pch = 1;
    if (pch > NTM) pch = NTM;
    if (tdf) pch = 1;
    const int tiny = np >= 2;
    if (getenv("E_GRW")) gdn_rw = atoi(getenv("E_GRW"));
    if (getenv("E_GNW")) gdn_nw = atoi(getenv("E_GNW"));
    if (getenv("E_GDNC")) gdn_c = atoi(getenv("E_GDNC"));
    if (getenv("E_ABT")) abt_on = atoi(getenv("E_ABT"));
    if (getenv("E_GF")) gf_on = atoi(getenv("E_GF"));
    if (getenv("E_FVGV")) fvgv = atoi(getenv("E_FVGV"));
    if (getenv("E_FVGP")) fvgp = atoi(getenv("E_FVGP"));
    if (getenv("E_FVX")) fvx = atoi(getenv("E_FVX"));
    if (getenv("E_FVXP")) fvxp = atoi(getenv("E_FVXP"));
    if (getenv("E_FVF")) fvf_on = atoi(getenv("E_FVF"));
    if (getenv("E_FVP")) fvp_on = atoi(getenv("E_FVP"));
    if (getenv("E_FVU")) fvu_d = atoi(getenv("E_FVU"));
    if (getenv("E_FVH")) fvh_on = atoi(getenv("E_FVH"));
    if (getenv("E_FVR")) fvr_on = atoi(getenv("E_FVR"));
    if (getenv("E_FSK")) fsk_d = atoi(getenv("E_FSK"));
    if (getenv("E_FSL")) fsl_on = atoi(getenv("E_FSL"));
    if (getenv("E_KPERM")) kperm = atoi(getenv("E_KPERM"));
    if (getenv("E_FWV")) fwv_on = atoi(getenv("E_FWV"));
    if (getenv("E_FVU8")) fvu8 = atoi(getenv("E_FVU8"));
    if (getenv("E_FVUP")) fvup = atoi(getenv("E_FVUP"));
    CK(cudaMemcpyToSymbol(c_kperm, &kperm, sizeof(int)));
    if (getenv("E_FSB")) fsb_on = atoi(getenv("E_FSB"));
    if (getenv("E_XQW")) xqw_on = atoi(getenv("E_XQW"));
    if (getenv("E_XQWD")) xqw_q1 = atoi(getenv("E_XQWD"));
    if (getenv("E_XQWP")) xqw_qn = atoi(getenv("E_XQWP"));
    if (getenv("E_SSQN")) ssqn_on = atoi(getenv("E_SSQN"));
    if (getenv("E_FEXP")) fexp_on = atoi(getenv("E_FEXP"));
    k_feinit<<<1, 32>>>();
    if (getenv("E_GCRW")) gdn_crw = atoi(getenv("E_GCRW"));
    if (getenv("E_GTR")) gtr_on = atoi(getenv("E_GTR"));
    if (getenv("E_WSF")) { const int v = atoi(getenv("E_WSF")); CK(cudaMemcpyToSymbol(c_wsf, &v, sizeof v)); }
    if (getenv("E_CONV")) conv_on = atoi(getenv("E_CONV"));
    if (getenv("E_Q8T")) { const int q8t = atoi(getenv("E_Q8T")); CK(cudaMemcpyToSymbol(c_q8t, &q8t, sizeof q8t)); }
    if (getenv("E_GCNW")) gdn_cnw = atoi(getenv("E_GCNW"));
    /* capture outside the timed region */
    if (use_graph && !tdf) {
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal)); /* warm the occupancy queries */
        cudaGraph_t g; enqueue(2, tiny, 2); enqueue(1, tiny, 1); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphDestroy(g));
    }
    if (serve) {
        CK(cudaEventCreateWithFlags(&q_evx[0], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&q_evx[1], cudaEventDisableTiming));
        q_serve_loop(hx, hpos, hid, pch);
        return 0;
    }
    int pos = 0;
    int snapN = getenv("E_SNAP_PREFIX") ? atoi(getenv("E_SNAP_PREFIX")) : 0;
    const char *snapf = getenv("E_SNAP_FILE");
    if (const char *loadf = getenv("E_LOAD_PREFIX")) pos = snap_read(loadf);
    tcur = 0;
    /* demo switches, stream unchanged: E_STEPMS=1 prints each token's step time, E_STOP=1 ends
       after the end-of-turn id (it is printed; later steps are not run) */
    const int stepms = getenv("E_STEPMS") ? atoi(getenv("E_STEPMS")) : 0;
    const int stop = getenv("E_STOP") ? atoi(getenv("E_STOP")) : 0;
    const double t0 = now();
    if (stepms) fprintf(stderr, "fwd35: load %.3f s\n", t0 - tstart);
    cudaEvent_t evx[2];
    for (int k = 0; k < 2; k++) CK(cudaEventCreateWithFlags(&evx[k], cudaEventDisableTiming));
    int chunk = 0;
    for (int i = pos; i < np;) {
        const int nt = np - i < pch ? np - i : pch;
        /* ping-pong staging: the host embeds chunk k + 1 while the GPU runs chunk k; a buffer is
           rewritten only after the copy that read it two chunks ago has completed */
        float *hb = hx + (size_t)E * NTM * (chunk & 1);
        if (chunk >= 2) CK(cudaEventSynchronize(evx[chunk & 1]));
        for (int t = 0; t < nt; t++) embed(atoi(argv[3 + i + t]), hb + (size_t)E * t);
        hpos[pos] = pos;
        CK(cudaMemcpyAsync(d_x, hb, 4 * (size_t)E * nt, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_pos, hpos + pos, 4, cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(evx[chunk & 1], st));
        i += nt; pos += nt; chunk++;
        run(nt, tiny, i == np ? 1 : 0);
        if (snapN && pos == snapN) { CK(cudaStreamSynchronize(st)); snap_write(snapf ? snapf : "prefix.snap", snapN); snapN = 0; }
    }
    CK(cudaMemcpyAsync(hid, d_out, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const double t1 = now();
    double t2 = t1;
    if (getenv("E_PROF")) CK(cudaProfilerStart()); /* nvprof --profile-from-start off: decode only */
    for (int s = 0; s < N; s++) {
        const int a = *hid;
        if (df) { CK(cudaMemcpy(hl, d_logits, 4 * (size_t)VOCAB, cudaMemcpyDeviceToHost)); fwrite(hl, 4, VOCAB, df); }
        printf("%d\n", a); fflush(stdout);
        tcur = s + 1;
        if (stop && a == EOS_ID) { N = s + 1; break; }
        if (s + 1 < N) {
            const double ts = now();
            embed(a, hx);
            hpos[pos] = pos;
            CK(cudaMemcpyAsync(d_x, hx, 4 * E, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_pos, hpos + pos, 4, cudaMemcpyHostToDevice, st));
            pos++;
            run(1, 0, 1);
            CK(cudaMemcpyAsync(hid, d_out, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (stepms) fprintf(stderr, "STEP %d ms=%.2f\n", s + 1, 1000 * (now() - ts));
        }
        t2 = now();
    }
    CK(cudaGetLastError());
    fprintf(stderr, "fwd35: prefill %d tok %.3f s = %.2f tok/s | decode %d tok %.3f s = %.2f tok/s\n",
            np, t1 - t0, np / (t1 - t0), N - 1, t2 - t1, N > 1 ? (N - 1) / (t2 - t1) : 0.0);
    if (df) fclose(df);
    if (tdf) fclose(tdf);
    return 0;
}
