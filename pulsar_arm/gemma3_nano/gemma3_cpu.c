// gemma3_cpu.c: CPU-only PULSAR-ASM engine for Gemma-3-270M (hidden 640,
// 18 layers, 4 Q heads / 1 KV head, head_dim 256, 5:1 sliding(512)/global,
// dual RoPE, GeGLU gelu_tanh, Gemma-3 (1+w) RMSNorm, tied embed/lm_head).
//
// Zero-dependency C99 + OpenMP engine loading the exact PULSAR-ASM GGUF
// format used by pulsar_arm/gemma3_nano/gemma3_sm53.cu (Q8_0 and/or Q4_0 /
// q4_q8head per-tensor weights, Q8_0 activations).  Op-for-op identical to
// gemma3_ref.c: same block-wise integer dot sums and same sequential fmaf
// accumulation, so greedy token output matches gemma3_ref / gemma3q CUDA.
//
// SIMD paths (selected at compile time):
//   ARM64 NEON (__aarch64__):
//     - default ARMv8.0 (Jetson Nano Cortex-A57): vld1q_s8 + vmlal_s8 into
//       int16 accumulators (2 products/lane max, no overflow), pairwise widen
//       vpadalq_s16 into int32, fmaf(d_w * d_x, s).
//     - optional __ARM_FEATURE_DOTPROD (ARMv8.2+): vdotq_s32.
//   x86_64 AVX2 (__AVX2__):
//     - int8xint8 via _mm256_sign_epi8 + _mm256_maddubs_epi16 +
//       _mm256_madd_epi16 over 32-element GGML blocks.
//   Portable scalar C fallback (#else).
// Multi-row register blocking (4 output rows share the quantized input block)
// + OpenMP over row groups.
//
// Usage:
//   gemma3_cpu model.gguf N id id ...   (greedy CLI, ids on stdout, telemetry stderr)
//   E_SERVE=1 gemma3_cpu model.gguf     (resident line protocol on stdin/stdout)
//
// Resident protocol (identical to gemma3_sm53.cu / openai_server.py):
//   R <max_new> <nstop> <stop_id...> <nprompt> <prompt_id...>
//   OK <gout> <prefill_ms> <decode_ms> <use_cache> <ntok_computed> <ids...>
// Two-slot KV prefix cache: slot 0 = latest captured prefix, slot 1 = shortest
// captured prefix; lookup tries long then short; no-cache requests zero the KV
// cache first.
//
// Env: E_CTX (default 1024), E_THREADS (OpenMP threads; OMP_NUM_THREADS also
// honoured), E_SERVE=1, E_STOP (CLI stop token id, default 0 = off).
//
// build (x86_64 AVX2):
//   gcc -O3 -march=native -fopenmp -ffp-contract=off -I pulsar_arm/bonsai2 \
//       -o gemma3_cpu pulsar_arm/gemma3_nano/gemma3_cpu.c -lm
// build (Jetson Nano ARM64 Cortex-A57):
//   gcc -O3 -mcpu=cortex-a57 -fopenmp -ffp-contract=off -I pulsar_arm/bonsai2 \
//       -o gemma3_cpu pulsar_arm/gemma3_nano/gemma3_cpu.c -lm
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#include "glibc_mathf.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float f16f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        if (!m) { float f; uint32_t u = s; memcpy(&f, &u, 4); return f; }
        float f = ldexpf((float)m, -24); uint32_t u; memcpy(&u, &f, 4); u |= s; memcpy(&f, &u, 4); return f;
    }
    if (e == 31) { uint32_t u = s | 0x7f800000u | (m << 13); float f; memcpy(&f, &u, 4); return f; }
    uint32_t u = s | ((e + 112) << 23) | (m << 13); float f; memcpy(&f, &u, 4); return f;
}
static uint16_t ff16(float ff) {
    uint32_t f; memcpy(&f, &ff, 4);
    const uint32_t f32infty = 255u << 23, f16max = (127u + 16) << 23;
    const uint32_t denorm_magic = ((127u - 15) + (23 - 10) + 1) << 23;
    uint32_t sign = f & 0x80000000u;
    uint16_t o; f ^= sign;
    if (f >= f16max) o = (f > f32infty) ? 0x7e00 : 0x7c00;
    else if (f < (113u << 23)) {
        float t = ff; uint32_t tb; memcpy(&tb, &t, 4); tb ^= sign;
        float tt; uint32_t tu = tb + denorm_magic; memcpy(&tt, &tu, 4);
        uint32_t ub; memcpy(&ub, &tt, 4);
        o = (uint16_t)(ub - denorm_magic);
    } else {
        uint32_t mant_odd = (f >> 13) & 1; f += ((uint32_t)(15 - 127) << 23) + 0xfff; f += mant_odd; o = (uint16_t)(f >> 13);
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
    if (t == 9) { uint32_t at = rd32(p); uint64_t n = rd64(p); for (uint64_t i = 0; i < n; i++) skipv(p, at); return; }
    *p += gsz[t];
}
static void gguf_open(const char *path, uint64_t off, uint64_t len) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); exit(1); }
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
    p += 8; nti = rd64(&p); nkv = rd64(&p);
    kvs = calloc(nkv, sizeof(KV)); tis = calloc(nti, sizeof(TI));
    for (uint64_t i = 0; i < nkv; i++) {
        kvs[i].kl = rd64(&p); kvs[i].k = (const char *)p; p += kvs[i].kl;
        kvs[i].t = rd32(&p); kvs[i].v = p; skipv(&p, kvs[i].t);
    }
    for (uint64_t i = 0; i < nti; i++) {
        TI *t = &tis[i]; t->nl = rd64(&p); t->n = (const char *)p; p += t->nl;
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
        case 0: return *(const uint8_t *)e->v; case 1: return *(const int8_t *)e->v;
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
static const TI *tget(const char *n, int must) {
    size_t l = strlen(n);
    for (uint64_t i = 0; i < nti; i++) if (tis[i].nl == l && !memcmp(tis[i].n, n, l)) return &tis[i];
    if (must) { fprintf(stderr, "missing tensor %s\n", n); exit(1); }
    return NULL;
}

/* ---------------- model ---------------- */
#define T_F32 0
#define T_Q4 2
#define Q4_BYTES 18
#define T_Q8 8
#define Q8_BYTES 34
typedef struct { const uint8_t *w; int K, N, wt; } PT; /* wt: 2=Q4_0 3=Q8_0 */
typedef struct {
    const float *in_norm, *post_attn_norm, *pre_ffn_norm, *post_ffn_norm, *q_norm, *k_norm;
    PT q, k, v, o, gate, up, down;
    int full;
} Layer;
static int NL, E, FF, NH, NKV, HD = 256, CTX = 1024, SW = 512, NROT;
static float EPS, ROPE_BASE, ROPE_LOCAL, EMB_SCALE, ATTN_SCALE;
static Layer *Ls;
static PT tok_embd;
static const float *out_norm;
static float *cos_loc, *sin_loc, *cos_glob, *sin_glob; /* [CTX * HD/2] */
static float **Kc, **Vc; /* per layer: [CTX][HD] f32 */

static PT pt(const char *n) {
    const TI *t = tget(n, 1);
    if (t->type != T_Q4 && t->type != T_Q8) { fprintf(stderr, "%s: type %u want Q4_0/Q8_0\n", n, t->type); exit(1); }
    PT p = { t->d, (int)t->ne[0], (int)t->ne[1], t->type == T_Q8 ? 3 : 2 };
    return p;
}
static const float *f32t(const char *n) {
    const TI *t = tget(n, 1);
    if (t->type != T_F32) { fprintf(stderr, "%s: type %u want F32\n", n, t->type); exit(1); }
    return (const float *)t->d;
}

static void build_rope_table(float base, float **cbuf, float **sbuf) {
    const int half = HD / 2;
    float *inv = malloc(sizeof(float) * half);
    for (int i = 0; i < half; i++) inv[i] = powf(base, -2.0f * (float)i / (float)HD);
    float *cs = malloc(sizeof(float) * CTX * half), *sn = malloc(sizeof(float) * CTX * half);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < CTX; p++)
        for (int i = 0; i < half; i++) {
            const float th = (float)p * inv[i];
            cs[(size_t)p * half + i] = gm_cosf(th);
            sn[(size_t)p * half + i] = gm_sinf(th);
        }
    free(inv);
    *cbuf = cs; *sbuf = sn;
}

static void load(void) {
    char a[64];
    NL = (int)kv_int("gemma3.block_count", 0); E = (int)kv_int("gemma3.embedding_length", 0);
    FF = (int)kv_int("gemma3.feed_forward_length", 0);
    NH = (int)kv_int("gemma3.attention.head_count", 0); NKV = (int)kv_int("gemma3.attention.head_count_kv", 0);
    HD = (int)kv_int("gemma3.attention.key_length", 256);
    SW = (int)kv_int("gemma3.attention.sliding_window", 512);
    NROT = (int)kv_int("gemma3.rope.dimension_count", HD);
    EPS = kv_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
    ROPE_BASE = kv_f32("gemma3.rope.freq_base", 1000000.0f);
    ROPE_LOCAL = kv_f32("gemma3.rope.local.freq_base", 10000.0f);
    const float qs = kv_f32("gemma3.attention.query_pre_attn_scalar", 256.0f);
    ATTN_SCALE = 1.0f / sqrtf(qs);
    EMB_SCALE = sqrtf((float)E);
    if (NL != 18 || E != 640 || FF != 2048 || NH != 4 || NKV != 1 || HD != 256 || NROT != 256) {
        fprintf(stderr, "unsupported gemma3 config L=%d E=%d FF=%d H=%d/%d HD=%d NROT=%d\n", NL, E, FF, NH, NKV, HD, NROT);
        exit(1);
    }
    tok_embd = pt("token_embd.weight");
    out_norm = f32t("output_norm.weight");
    Ls = calloc(NL, sizeof(Layer));
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        L->full = ((l + 1) % 6) == 0;
#define N_(s) (snprintf(a, sizeof a, "blk.%d." s, l), a)
        L->in_norm = f32t(N_("attn_norm.weight")); L->post_attn_norm = f32t(N_("post_attn_norm.weight"));
        L->pre_ffn_norm = f32t(N_("pre_ffn_norm.weight")); L->post_ffn_norm = f32t(N_("post_ffn_norm.weight"));
        L->q_norm = f32t(N_("attn_q_norm.weight")); L->k_norm = f32t(N_("attn_k_norm.weight"));
        L->q = pt(N_("attn_q.weight")); L->k = pt(N_("attn_k.weight"));
        L->v = pt(N_("attn_v.weight")); L->o = pt(N_("attn_output.weight"));
        L->gate = pt(N_("ffn_gate.weight")); L->up = pt(N_("ffn_up.weight")); L->down = pt(N_("ffn_down.weight"));
#undef N_
    }
    build_rope_table(ROPE_LOCAL, &cos_loc, &sin_loc);
    build_rope_table(ROPE_BASE, &cos_glob, &sin_glob);
    Kc = calloc(NL, sizeof(float *)); Vc = calloc(NL, sizeof(float *));
    for (int l = 0; l < NL; l++) {
        Kc[l] = calloc((size_t)CTX * HD, sizeof(float));
        Vc[l] = calloc((size_t)CTX * HD, sizeof(float));
    }
}

/* ---------------- float dot / axpy for attention ---------------- */
#if defined(__aarch64__)
static inline float dot_f32_simd(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t s = vaddq_f32(s0, s1);
    float t[4]; vst1q_f32(t, s);
    float r = (t[0] + t[1]) + (t[2] + t[3]);
    for (; i < n; i++) r = fmaf(a[i], b[i], r);
    return r;
}
static inline void axpy_f32_simd(float *y, const float *x, float w, int n) {
    const float32x4_t wv = vdupq_n_f32(w);
    int i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), wv));
    for (; i < n; i++) y[i] = fmaf(x[i], w, y[i]);
}
#elif defined(__AVX2__)
static inline float dot_f32_simd(const float *a, const float *b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
#if defined(__FMA__)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
#else
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
#endif
    }
    for (; i + 8 <= n; i += 8) {
#if defined(__FMA__)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
#else
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
#endif
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s0), hi = _mm256_extractf128_ps(s0, 1);
    lo = _mm_add_ps(lo, hi);
    float t[4]; _mm_storeu_ps(t, lo);
    float r = (t[0] + t[1]) + (t[2] + t[3]);
    for (; i < n; i++) r = fmaf(a[i], b[i], r);
    return r;
}
static inline void axpy_f32_simd(float *y, const float *x, float w, int n) {
    const __m256 wv = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
#if defined(__FMA__)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i), wv, _mm256_loadu_ps(y + i)));
#else
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), wv), _mm256_loadu_ps(y + i)));
#endif
    }
    for (; i < n; i++) y[i] = fmaf(x[i], w, y[i]);
}
#else
static inline float dot_f32_simd(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s = fmaf(a[i], b[i], s);
    return s;
}
static inline void axpy_f32_simd(float *y, const float *x, float w, int n) {
    for (int i = 0; i < n; i++) y[i] = fmaf(x[i], w, y[i]);
}
#endif

/* ---------------- primitives ---------------- */
static void rmsnorm_g3(const float *x, const float *w, float *y, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)(x[i] * x[i]);
    const float mean = (float)(s / n);
    const float sc = 1.0f / sqrtf(mean + EPS);
    for (int i = 0; i < n; i++) y[i] = (x[i] * sc) * (1.0f + w[i]);
}
typedef struct { int8_t *q; float *d; } Q8;
static void q8(const float *x, int n, Q8 *o) {
    for (int b = 0; b < n / 32; b++) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[32 * b + j]));
        const float d = amax / 127.0f;
        o->d[b] = f16f(ff16(d));
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < 32; j++) o->q[32 * b + j] = (int8_t)rintf(x[32 * b + j] * id);
    }
}

/* ---------------- SIMD block dot products ---------------- */
#if defined(__aarch64__)
static inline int dot_i8x32_neon(const int8x16_t xa, const int8x16_t xb,
                                 const int8x16_t wa, const int8x16_t wb) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), xa, wa);
    acc = vdotq_s32(acc, xb, wb);
    return vaddvq_s32(acc);
#else
    /* ARMv8.0: two products per int16 lane max (2*127*127 = 32258 < 32767),
       then pairwise widen to int32 with vpaddlq_s16 / vpadalq_s16. */
    const int16x8_t z = vdupq_n_s16(0);
    int16x8_t a0 = vmlal_s8(z, vget_low_s8(xa), vget_low_s8(wa));
    a0 = vmlal_s8(a0, vget_high_s8(xa), vget_high_s8(wa));
    int16x8_t a1 = vmlal_s8(z, vget_low_s8(xb), vget_low_s8(wb));
    a1 = vmlal_s8(a1, vget_high_s8(xb), vget_high_s8(wb));
    int32x4_t s = vpaddlq_s16(a0);
    s = vpadalq_s16(s, a1);
    return vaddvq_s32(s);
#endif
}
static inline int dot_q8x32_neon(const int8x16_t xa, const int8x16_t xb, const uint8_t *blk) {
    const int8x16_t wa = vld1q_s8((const int8_t *)(blk + 2));
    const int8x16_t wb = vld1q_s8((const int8_t *)(blk + 18));
    return dot_i8x32_neon(xa, xb, wa, wb);
}
static inline int dot_q4x32_neon(const int8x16_t xa, const int8x16_t xb, const uint8_t *blk) {
    /* Q4_0 block: 2-byte f16 scale + 16 packed bytes; low nibble = element
       2*j, high nibble = element 2*j+1 (matches gemma3_ref dot_q4). */
    const uint8x16_t pk = vld1q_u8(blk + 2);
    const uint8x16_t m15 = vdupq_n_u8(15), e8 = vdupq_n_u8(8);
    const int8x16_t lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(pk, m15), e8));
    const int8x16_t hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(pk, 4), e8));
    return dot_i8x32_neon(xa, xb, vzip1q_s8(lo, hi), vzip2q_s8(lo, hi));
}
#elif defined(__AVX2__)
static inline int hsum_i32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
static inline int dot_i8x32_avx2(const __m256i ax, const __m256i sx,
                                 const __m256i w, const __m256i ones) {
    /* ax = abs(x) as u8, sx = x (sign source). sw = w * sign(x); then
       maddubs(ax, sw) = x*w pairwise summed into i16 (no saturation:
       max 2*127*127 = 32258), madd_epi16(.., ones) sums pairs into i32. */
    const __m256i sw = _mm256_sign_epi8(w, sx);
    const __m256i p = _mm256_maddubs_epi16(ax, sw);
    const __m256i q = _mm256_madd_epi16(p, ones);
    return hsum_i32_256(q);
}
static inline __m256i q4_unpack_avx2(const uint8_t *blk) {
    const __m128i pk = _mm_loadu_si128((const __m128i *)(blk + 2));
    const __m128i m15 = _mm_set1_epi8(0x0f), e8 = _mm_set1_epi8(8);
    const __m128i lo = _mm_sub_epi8(_mm_and_si128(pk, m15), e8);
    const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pk, 4), m15), e8);
    const __m128i ilo = _mm_unpacklo_epi8(lo, hi);
    const __m128i ihi = _mm_unpackhi_epi8(lo, hi);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);
}
#else
static inline int dot_q8x32_scalar(const uint8_t *blk, const int8_t *x) {
    int s = 0;
    for (int j = 0; j < 32; j++) s += (int)(int8_t)blk[2 + j] * (int)x[j];
    return s;
}
static inline int dot_q4x32_scalar(const uint8_t *blk, const int8_t *x) {
    int s = 0;
    for (int j = 0; j < 16; j++) {
        const int c0 = (blk[2 + j] & 15) - 8, c1 = (blk[2 + j] >> 4) - 8;
        s += c0 * (int)x[2 * j] + c1 * (int)x[2 * j + 1];
    }
    return s;
}
#endif

/* ---------------- GEMV: 4-row register blocking + OpenMP ---------------- */
#if defined(__aarch64__)
static void gemv_q8_neon(const PT *W, const Q8 *y, float *out) {
    const int nb = W->K / 32;
    const size_t bt = Q8_BYTES, rb = (size_t)nb * bt;
    #pragma omp parallel for schedule(static)
    for (int r0 = 0; r0 < W->N; r0 += 4) {
        const int nr = (W->N - r0 >= 4) ? 4 : (W->N - r0);
        const uint8_t *row0 = W->w + rb * r0;
        if (nr == 4) {
            const uint8_t *row1 = row0 + rb, *row2 = row1 + rb, *row3 = row2 + rb;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const int8_t *x = y->q + 32 * b;
                const int8x16_t xa = vld1q_s8(x), xb = vld1q_s8(x + 16);
                const float dx = y->d[b];
                const size_t o = (size_t)b * bt;
                const uint8_t *b0 = row0 + o, *b1 = row1 + o, *b2 = row2 + o, *b3 = row3 + o;
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, b0, 2); memcpy(&h1, b1, 2); memcpy(&h2, b2, 2); memcpy(&h3, b3, 2);
                s0 = fmaf(f16f(h0) * dx, (float)dot_q8x32_neon(xa, xb, b0), s0);
                s1 = fmaf(f16f(h1) * dx, (float)dot_q8x32_neon(xa, xb, b1), s1);
                s2 = fmaf(f16f(h2) * dx, (float)dot_q8x32_neon(xa, xb, b2), s2);
                s3 = fmaf(f16f(h3) * dx, (float)dot_q8x32_neon(xa, xb, b3), s3);
            }
            out[r0] = s0; out[r0 + 1] = s1; out[r0 + 2] = s2; out[r0 + 3] = s3;
        } else {
            for (int k = 0; k < nr; k++) {
                const uint8_t *row = row0 + rb * k;
                float sf = 0.0f;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + (size_t)b * bt;
                    const int8_t *x = y->q + 32 * b;
                    uint16_t h; memcpy(&h, blk, 2);
                    sf = fmaf(f16f(h) * y->d[b],
                              (float)dot_q8x32_neon(vld1q_s8(x), vld1q_s8(x + 16), blk), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
static void gemv_q4_neon(const PT *W, const Q8 *y, float *out) {
    const int nb = W->K / 32;
    const size_t bt = Q4_BYTES, rb = (size_t)nb * bt;
    #pragma omp parallel for schedule(static)
    for (int r0 = 0; r0 < W->N; r0 += 4) {
        const int nr = (W->N - r0 >= 4) ? 4 : (W->N - r0);
        const uint8_t *row0 = W->w + rb * r0;
        if (nr == 4) {
            const uint8_t *row1 = row0 + rb, *row2 = row1 + rb, *row3 = row2 + rb;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const int8_t *x = y->q + 32 * b;
                const int8x16_t xa = vld1q_s8(x), xb = vld1q_s8(x + 16);
                const float dx = y->d[b];
                const size_t o = (size_t)b * bt;
                const uint8_t *b0 = row0 + o, *b1 = row1 + o, *b2 = row2 + o, *b3 = row3 + o;
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, b0, 2); memcpy(&h1, b1, 2); memcpy(&h2, b2, 2); memcpy(&h3, b3, 2);
                s0 = fmaf(f16f(h0) * dx, (float)dot_q4x32_neon(xa, xb, b0), s0);
                s1 = fmaf(f16f(h1) * dx, (float)dot_q4x32_neon(xa, xb, b1), s1);
                s2 = fmaf(f16f(h2) * dx, (float)dot_q4x32_neon(xa, xb, b2), s2);
                s3 = fmaf(f16f(h3) * dx, (float)dot_q4x32_neon(xa, xb, b3), s3);
            }
            out[r0] = s0; out[r0 + 1] = s1; out[r0 + 2] = s2; out[r0 + 3] = s3;
        } else {
            for (int k = 0; k < nr; k++) {
                const uint8_t *row = row0 + rb * k;
                float sf = 0.0f;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + (size_t)b * bt;
                    const int8_t *x = y->q + 32 * b;
                    uint16_t h; memcpy(&h, blk, 2);
                    sf = fmaf(f16f(h) * y->d[b],
                              (float)dot_q4x32_neon(vld1q_s8(x), vld1q_s8(x + 16), blk), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
#elif defined(__AVX2__)
static void gemv_q8_avx2(const PT *W, const Q8 *y, float *out) {
    const int nb = W->K / 32;
    const size_t bt = Q8_BYTES, rb = (size_t)nb * bt;
    const __m256i ones = _mm256_set1_epi16(1);
    #pragma omp parallel for schedule(static)
    for (int r0 = 0; r0 < W->N; r0 += 4) {
        const int nr = (W->N - r0 >= 4) ? 4 : (W->N - r0);
        const uint8_t *row0 = W->w + rb * r0;
        if (nr == 4) {
            const uint8_t *row1 = row0 + rb, *row2 = row1 + rb, *row3 = row2 + rb;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const int8_t *x = y->q + 32 * b;
                const __m256i sx = _mm256_loadu_si256((const __m256i *)x);
                const __m256i ax = _mm256_sign_epi8(sx, sx);
                const float dx = y->d[b];
                const size_t o = (size_t)b * bt;
                const uint8_t *b0 = row0 + o, *b1 = row1 + o, *b2 = row2 + o, *b3 = row3 + o;
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, b0, 2); memcpy(&h1, b1, 2); memcpy(&h2, b2, 2); memcpy(&h3, b3, 2);
                const __m256i w0 = _mm256_loadu_si256((const __m256i *)(b0 + 2));
                const __m256i w1 = _mm256_loadu_si256((const __m256i *)(b1 + 2));
                const __m256i w2 = _mm256_loadu_si256((const __m256i *)(b2 + 2));
                const __m256i w3 = _mm256_loadu_si256((const __m256i *)(b3 + 2));
                s0 = fmaf(f16f(h0) * dx, (float)dot_i8x32_avx2(ax, sx, w0, ones), s0);
                s1 = fmaf(f16f(h1) * dx, (float)dot_i8x32_avx2(ax, sx, w1, ones), s1);
                s2 = fmaf(f16f(h2) * dx, (float)dot_i8x32_avx2(ax, sx, w2, ones), s2);
                s3 = fmaf(f16f(h3) * dx, (float)dot_i8x32_avx2(ax, sx, w3, ones), s3);
            }
            out[r0] = s0; out[r0 + 1] = s1; out[r0 + 2] = s2; out[r0 + 3] = s3;
        } else {
            for (int k = 0; k < nr; k++) {
                const uint8_t *row = row0 + rb * k;
                float sf = 0.0f;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + (size_t)b * bt;
                    const int8_t *x = y->q + 32 * b;
                    const __m256i sx = _mm256_loadu_si256((const __m256i *)x);
                    const __m256i ax = _mm256_sign_epi8(sx, sx);
                    const __m256i w = _mm256_loadu_si256((const __m256i *)(blk + 2));
                    uint16_t h; memcpy(&h, blk, 2);
                    sf = fmaf(f16f(h) * y->d[b],
                              (float)dot_i8x32_avx2(ax, sx, w, ones), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
static void gemv_q4_avx2(const PT *W, const Q8 *y, float *out) {
    const int nb = W->K / 32;
    const size_t bt = Q4_BYTES, rb = (size_t)nb * bt;
    const __m256i ones = _mm256_set1_epi16(1);
    #pragma omp parallel for schedule(static)
    for (int r0 = 0; r0 < W->N; r0 += 4) {
        const int nr = (W->N - r0 >= 4) ? 4 : (W->N - r0);
        const uint8_t *row0 = W->w + rb * r0;
        if (nr == 4) {
            const uint8_t *row1 = row0 + rb, *row2 = row1 + rb, *row3 = row2 + rb;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const int8_t *x = y->q + 32 * b;
                const __m256i sx = _mm256_loadu_si256((const __m256i *)x);
                const __m256i ax = _mm256_sign_epi8(sx, sx);
                const float dx = y->d[b];
                const size_t o = (size_t)b * bt;
                const uint8_t *b0 = row0 + o, *b1 = row1 + o, *b2 = row2 + o, *b3 = row3 + o;
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, b0, 2); memcpy(&h1, b1, 2); memcpy(&h2, b2, 2); memcpy(&h3, b3, 2);
                const __m256i w0 = q4_unpack_avx2(b0), w1 = q4_unpack_avx2(b1);
                const __m256i w2 = q4_unpack_avx2(b2), w3 = q4_unpack_avx2(b3);
                s0 = fmaf(f16f(h0) * dx, (float)dot_i8x32_avx2(ax, sx, w0, ones), s0);
                s1 = fmaf(f16f(h1) * dx, (float)dot_i8x32_avx2(ax, sx, w1, ones), s1);
                s2 = fmaf(f16f(h2) * dx, (float)dot_i8x32_avx2(ax, sx, w2, ones), s2);
                s3 = fmaf(f16f(h3) * dx, (float)dot_i8x32_avx2(ax, sx, w3, ones), s3);
            }
            out[r0] = s0; out[r0 + 1] = s1; out[r0 + 2] = s2; out[r0 + 3] = s3;
        } else {
            for (int k = 0; k < nr; k++) {
                const uint8_t *row = row0 + rb * k;
                float sf = 0.0f;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + (size_t)b * bt;
                    const int8_t *x = y->q + 32 * b;
                    const __m256i sx = _mm256_loadu_si256((const __m256i *)x);
                    const __m256i ax = _mm256_sign_epi8(sx, sx);
                    const __m256i w = q4_unpack_avx2(blk);
                    uint16_t h; memcpy(&h, blk, 2);
                    sf = fmaf(f16f(h) * y->d[b],
                              (float)dot_i8x32_avx2(ax, sx, w, ones), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
#else
static void gemv_q8_scalar(const PT *W, const Q8 *y, float *out) {
    const int nb = W->K / 32;
    const size_t bt = Q8_BYTES, rb = (size_t)nb * bt;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < W->N; r++) {
        const uint8_t *row = W->w + rb * r;
        float sf = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = row + (size_t)b * bt;
            uint16_t h; memcpy(&h, blk, 2);
            sf = fmaf(f16f(h) * y->d[b], (float)dot_q8x32_scalar(blk, y->q + 32 * b), sf);
        }
        out[r] = sf;
    }
}
static void gemv_q4_scalar(const PT *W, const Q8 *y, float *out) {
    const int nb = W->K / 32;
    const size_t bt = Q4_BYTES, rb = (size_t)nb * bt;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < W->N; r++) {
        const uint8_t *row = W->w + rb * r;
        float sf = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = row + (size_t)b * bt;
            uint16_t h; memcpy(&h, blk, 2);
            sf = fmaf(f16f(h) * y->d[b], (float)dot_q4x32_scalar(blk, y->q + 32 * b), sf);
        }
        out[r] = sf;
    }
}
#endif

static Q8 qa;
static void gemv(const PT *W, const float *xt, float *y) {
    q8(xt, W->K, &qa);
#if defined(__aarch64__)
    if (W->wt == 3) gemv_q8_neon(W, &qa, y); else gemv_q4_neon(W, &qa, y);
#elif defined(__AVX2__)
    if (W->wt == 3) gemv_q8_avx2(W, &qa, y); else gemv_q4_avx2(W, &qa, y);
#else
    if (W->wt == 3) gemv_q8_scalar(W, &qa, y); else gemv_q4_scalar(W, &qa, y);
#endif
}

static void embed(int id, float *x) {
    if (tok_embd.wt == 3) {
        const int nb = E / 32;
        const uint8_t *row = tok_embd.w + (size_t)id * nb * Q8_BYTES;
        for (int i = 0; i < nb; i++) {
            const uint8_t *b = row + Q8_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            for (int j = 0; j < 32; j++) x[32 * i + j] = (float)(int8_t)b[2 + j] * d;
        }
    } else {
        const int nb = E / 32;
        const uint8_t *row = tok_embd.w + (size_t)id * nb * Q4_BYTES;
        for (int i = 0; i < nb; i++) {
            const uint8_t *b = row + Q4_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            for (int j = 0; j < 16; j++) {
                x[32 * i + 2 * j] = (float)((b[2 + j] & 15) - 8) * d;
                x[32 * i + 2 * j + 1] = (float)((b[2 + j] >> 4) - 8) * d;
            }
        }
    }
    for (int i = 0; i < E; i++) x[i] *= EMB_SCALE;
}
static float gelu_tanh_f(float x) {
    const float k = 0.7978845608028654f; /* sqrt(2/pi) */
    const float z = k * fmaf(0.044715f, x * x * x, x);
    const float e = gm_expf(-2.0f * fabsf(z));
    const float t = (1.0f - e) / (1.0f + e);
    return 0.5f * x * (1.0f + copysignf(t, z));
}
static float *xn, *h, *qraw, *qbuf, *kraw, *kbuf, *vbuf, *att, *ffa, *ffb, *logits;
static float *tmphead;

static void rope_apply(float *v, int nheads, int pos, int global) {
    const int half = HD / 2;
    const float *cs = (global ? cos_glob : cos_loc) + (size_t)pos * half;
    const float *sn = (global ? sin_glob : sin_loc) + (size_t)pos * half;
    for (int hi = 0; hi < nheads; hi++) {
        float *x = v + hi * HD;
        for (int i = 0; i < half; i++) {
            const float a = x[i], b = x[i + half];
            const float c = cs[i], s = sn[i];
            x[i] = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }
}

static void forward(int id, int pos, int want_logits) {
    embed(id, h);
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        rmsnorm_g3(h, L->in_norm, xn, E);
        gemv(&L->q, xn, qraw);
        gemv(&L->k, xn, kraw);
        gemv(&L->v, xn, vbuf);
        /* q_norm / k_norm (per head, (1+w) RMSNorm), then RoPE */
        for (int hi = 0; hi < NH; hi++) rmsnorm_g3(qraw + hi * HD, L->q_norm, qbuf + hi * HD, HD);
        rmsnorm_g3(kraw, L->k_norm, kbuf, HD);
        rope_apply(qbuf, NH, pos, L->full);
        rope_apply(kbuf, 1, pos, L->full);
        memcpy(Kc[l] + (size_t)pos * HD, kbuf, sizeof(float) * HD);
        memcpy(Vc[l] + (size_t)pos * HD, vbuf, sizeof(float) * HD);
        /* attention: 4 Q heads share 1 KV head, f32 cache, scale 1/sqrt(256) */
        const int lo = L->full ? 0 : (pos - SW + 1 > 0 ? pos - SW + 1 : 0);
        #pragma omp parallel for schedule(static)
        for (int hi = 0; hi < NH; hi++) {
            const float *q = qbuf + hi * HD;
            float *av = att + hi * HD;
            float sc[CTX], wv[CTX];
            const int np_ = pos - lo + 1;
            float mx = -INFINITY;
            for (int p = lo; p <= pos; p++) {
                const float s = dot_f32_simd(q, Kc[l] + (size_t)p * HD, HD) * ATTN_SCALE;
                sc[p - lo] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int i = 0; i < np_; i++) {
                const float w = gm_expf(sc[i] - mx);
                wv[i] = w; sum += w;
            }
            for (int d = 0; d < HD; d++) av[d] = 0.0f;
            for (int i = 0; i < np_; i++)
                axpy_f32_simd(av, Vc[l] + (size_t)(lo + i) * HD, wv[i], HD);
            const float inv = 1.0f / sum;
            for (int d = 0; d < HD; d++) av[d] *= inv;
        }
        gemv(&L->o, att, xn);
        rmsnorm_g3(xn, L->post_attn_norm, tmphead, E);
        for (int i = 0; i < E; i++) h[i] = h[i] + tmphead[i];
        rmsnorm_g3(h, L->pre_ffn_norm, xn, E);
        gemv(&L->gate, xn, ffa);
        gemv(&L->up, xn, ffb);
        for (int i = 0; i < FF; i++) ffa[i] = gelu_tanh_f(ffa[i]) * ffb[i];
        gemv(&L->down, ffa, xn);
        rmsnorm_g3(xn, L->post_ffn_norm, tmphead, E);
        for (int i = 0; i < E; i++) h[i] = h[i] + tmphead[i];
    }
    if (!want_logits) return;
    rmsnorm_g3(h, out_norm, xn, E);
    gemv(&tok_embd, xn, logits);
}

static int argmax_logits(void) {
    int a = 0;
    for (int i = 1; i < 262144; i++) if (logits[i] > logits[a]) a = i;
    return a;
}

/* ---------------- prefix cache / serve ----------------
   Two snapshot slots: slot 0 (long) = latest captured prefix, slot 1
   (short) = shortest captured prefix (same policy as gemma3_sm53.cu).
   Lookup tries long first, then short.  No-cache requests zero the whole KV
   cache so stale positions can never be attended. */
static int *cache_ids[2] = {NULL, NULL}; static int cache_len[2] = {0, 0};
static float *snapbuf[2] = {NULL, NULL}; static size_t snapbytes[2] = {0, 0};
static int snap_ro[2] = {0, 0};
static int *prev_ids = NULL; static int prev_n = 0;

static void snap_capture(int slot, int len) {
    const size_t per = (size_t)len * HD;
    const size_t need = (size_t)NL * 2 * per * sizeof(float);
    if (snap_ro[slot] || snapbytes[slot] < need) {
        if (!snap_ro[slot]) free(snapbuf[slot]);
        snapbuf[slot] = (float *)malloc(need); snapbytes[slot] = need; snap_ro[slot] = 0;
    }
    float *p = snapbuf[slot];
    for (int l = 0; l < NL; l++) {
        memcpy(p, Kc[l], per * sizeof(float)); p += per;
        memcpy(p, Vc[l], per * sizeof(float)); p += per;
    }
}
static void snap_restore(int slot, int len) {
    const size_t per = (size_t)len * HD;
    const float *p = snapbuf[slot];
    for (int l = 0; l < NL; l++) {
        memcpy(Kc[l], p, per * sizeof(float)); p += per;
        memcpy(Vc[l], p, per * sizeof(float)); p += per;
    }
}
static void cache_capture(const int *ids, int target) {
    snap_capture(0, target);
    free(cache_ids[0]); cache_ids[0] = (int *)malloc(sizeof(int) * target);
    memcpy(cache_ids[0], ids, sizeof(int) * target); cache_len[0] = target;
    if (cache_len[1] == 0 || target < cache_len[1]) {
        snap_capture(1, target);
        free(cache_ids[1]); cache_ids[1] = (int *)malloc(sizeof(int) * target);
        memcpy(cache_ids[1], ids, sizeof(int) * target); cache_len[1] = target;
    }
}
static void state_reset(void) {
    const size_t per = (size_t)CTX * HD;
    for (int l = 0; l < NL; l++) {
        memset(Kc[l], 0, per * sizeof(float));
        memset(Vc[l], 0, per * sizeof(float));
    }
}
static int prefill_seg(const int *ids, int from, int to, int final_want, int pos_start) {
    int pos = pos_start;
    for (int i = from; i < to; i++, pos++) {
        const int want = final_want && (i == to - 1);
        forward(ids[i], pos, want);
    }
    return pos;
}

static int g3_generate_core(const int *ids, int np, int max_new, const int *stops, int nstop,
                            int *out_ids, double *prefill_ms, double *decode_ms,
                            int *use_cache_o, int *ntok_computed_o) {
    if (np <= 0 || np > CTX) return -1;
    if (max_new < 1) max_new = 1;
    if (max_new > 1024) max_new = 1024;
    int lcp = 0;
    while (lcp < np && lcp < prev_n && ids[lcp] == prev_ids[lcp]) lcp++;
    int slot = -1;
    for (int s = 0; s < 2; s++)
        if (slot < 0 && cache_len[s] > 0 && cache_len[s] < np &&
            memcmp(ids, cache_ids[s], sizeof(int) * cache_len[s]) == 0) slot = s;
    int use_cache = slot >= 0;
    int start = use_cache ? cache_len[slot] : 0;
    int target = 0;
    if (lcp > start && lcp < np) target = lcp;
    else if (lcp == np && np > 1 && lcp > start) target = np - 1;
    if (target > np - 1) target = np - 1;
    const double t0 = now();
    int pos = start;
    if (use_cache) { snap_restore(slot, cache_len[slot]); pos = cache_len[slot]; }
    else { state_reset(); pos = 0; }
    if (target > pos) { pos = prefill_seg(ids, pos, target, 0, pos); cache_capture(ids, target); }
    pos = prefill_seg(ids, pos, np, 1, pos);
    int cur = argmax_logits();
    const double t1 = now();
    int gout = 0; double t2 = t1;
    for (int s = 0; s < max_new; s++) {
        out_ids[gout++] = cur;
        int stop = 0; for (int i = 0; i < nstop && i < 8; i++) if (cur == stops[i]) stop = 1;
        if (stop || s + 1 >= max_new) break;
        forward(cur, pos, 1); pos++;
        cur = argmax_logits();
        t2 = now();
    }
    if (prefill_ms) *prefill_ms = (t1 - t0) * 1000.0;
    if (decode_ms) *decode_ms = (t2 - t1) * 1000.0;
    if (use_cache_o) *use_cache_o = use_cache ? 1 : 0;
    if (ntok_computed_o) *ntok_computed_o = np - start;
    free(prev_ids); prev_ids = (int *)malloc(sizeof(int) * np);
    memcpy(prev_ids, ids, sizeof(int) * np); prev_n = np;
    return gout;
}

static void serve_loop(void) {
    char *line = NULL; size_t cap = 0; ssize_t n;
    int *ids = (int *)malloc(sizeof(int) * (CTX + 8));
    while ((n = getline(&line, &cap, stdin)) > 0) {
        char *p = line;
        if (*p != 'R') { fprintf(stdout, "ERR badcmd\n"); fflush(stdout); continue; }
        p++;
        int max_new = (int)strtol(p, &p, 10);
        int nstop = (int)strtol(p, &p, 10);
        int stops[8];
        for (int i = 0; i < nstop && i < 8; i++) stops[i] = (int)strtol(p, &p, 10);
        int np = (int)strtol(p, &p, 10);
        if (np <= 0 || np > CTX) { fprintf(stdout, "ERR prompt_len\n"); fflush(stdout); continue; }
        for (int i = 0; i < np; i++) ids[i] = (int)strtol(p, &p, 10);
        int out_ids[1024];
        double prefill_ms = 0, decode_ms = 0; int use_cache = 0, ntc = np;
        int gout = g3_generate_core(ids, np, max_new, stops, nstop, out_ids,
                                    &prefill_ms, &decode_ms, &use_cache, &ntc);
        if (gout < 0) { fprintf(stdout, "ERR gen\n"); fflush(stdout); continue; }
        fprintf(stdout, "OK %d %.3f %.3f %d %d", gout, prefill_ms, decode_ms, use_cache, ntc);
        for (int i = 0; i < gout; i++) fprintf(stdout, " %d", out_ids[i]);
        fprintf(stdout, "\n"); fflush(stdout);
    }
    free(line); free(ids);
    for (int s = 0; s < 2; s++) { free(cache_ids[s]); if (!snap_ro[s]) free(snapbuf[s]); }
    free(prev_ids);
}

/* ---- portable prefix snapshot (G3S0001) ---- */
static size_t g3_snap_need_bytes(int N) {
    return (size_t)NL * 2 * (size_t)N * HD * sizeof(float);
}
typedef struct {
    char magic[8];       /* "G3S0001" */
    char backend[8];     /* "CPU0\0..." */
    uint64_t model_size;
    uint32_t n_layers;
    uint32_t ctx;
    uint32_t n_tokens;
    uint32_t reserved;
    uint64_t payload_bytes;
    uint64_t fnv64;
} G3SnapHdr;
typedef char g3_snap_size_check[(sizeof(G3SnapHdr) == 56) ? 1 : -1];
static uint64_t g3_fnv_update(uint64_t h, const void *p, size_t n) {
    /* FNV-1a 64 word-wise over 8-byte words (+ tail bytes) for fast boot validation */
    const uint8_t *b = (const uint8_t *)p;
    while (n >= 8) { uint64_t w; memcpy(&w, b, 8); h ^= w; h *= 1099511628211ULL; b += 8; n -= 8; }
    while (n--) { h ^= *b++; h *= 1099511628211ULL; }
    return h;
}
int gemma3_cpu_load_prefix_mem(const uint8_t *buf, size_t len, int *out_tokens) {
    if (!buf || len < sizeof(G3SnapHdr)) return -1;
    G3SnapHdr h;
    memcpy(&h, buf, sizeof h);
    if (memcmp(h.magic, "G3S0001", 8) != 0) return -1;
    if (memcmp(h.backend, "CPU0", 4) != 0) return -1;
    if (h.model_size != (uint64_t)GN) return -1;
    if (h.n_layers != (uint32_t)NL) return -1;
    if (h.n_tokens == 0 || h.n_tokens > (uint32_t)CTX) return -1;
    const size_t need = g3_snap_need_bytes((int)h.n_tokens);
    if (h.payload_bytes != (uint64_t)need) return -1;
    if (len != sizeof(G3SnapHdr) + (size_t)h.n_tokens * 4 + need) return -1;
    const uint8_t *ids_p = buf + sizeof(G3SnapHdr);
    const uint8_t *pay_p = ids_p + (size_t)h.n_tokens * 4;
    uint64_t hv = 14695981039346656037ULL;
    hv = g3_fnv_update(hv, buf, 48);
    hv = g3_fnv_update(hv, ids_p, (size_t)h.n_tokens * 4);
    hv = g3_fnv_update(hv, pay_p, need);
    if (hv != h.fnv64) return -1;
    const uint32_t n = h.n_tokens;
    /* zero-copy: both cache slots borrow the (mmap)ed snapshot payload;
       copy-on-write happens in snap_capture() if a slot is ever overwritten. */
    for (int s = 0; s < 2; s++) {
        if (!snap_ro[s]) { free(snapbuf[s]); snapbuf[s] = NULL; snapbytes[s] = 0; }
        snapbuf[s] = (float *)(uintptr_t)pay_p; snapbytes[s] = need; snap_ro[s] = 1;
        free(cache_ids[s]);
        cache_ids[s] = (int *)malloc(sizeof(int) * n);
        memcpy(cache_ids[s], ids_p, (size_t)n * 4);
        cache_len[s] = (int)n;
    }
    if (out_tokens) *out_tokens = (int)n;
    return 0;
}
int gemma3_cpu_load_prefix_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st; if (fstat(fd, &st)) { close(fd); return -1; }
    uint8_t *b = (uint8_t *)malloc((size_t)st.st_size);
    ssize_t off = 0, r;
    while (off < st.st_size && (r = read(fd, b + off, (size_t)(st.st_size - off))) > 0) off += r;
    close(fd);
    int ok = (off == st.st_size) ? gemma3_cpu_load_prefix_mem(b, (size_t)st.st_size, NULL) : -1;
    if (ok != 0) free(b); /* on success the engine borrows b for its lifetime */
    return ok;
}
int gemma3_cpu_save_prefix(const char *path) {
    if (cache_len[0] <= 0 || !snapbuf[0] || !cache_ids[0]) return -1;
    const uint32_t n = (uint32_t)cache_len[0];
    const size_t need = g3_snap_need_bytes((int)n);
    G3SnapHdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, "G3S0001", 8);
    memcpy(h.backend, "CPU0", 4);
    h.model_size = (uint64_t)GN;
    h.n_layers = (uint32_t)NL;
    h.ctx = (uint32_t)CTX;
    h.n_tokens = n;
    h.payload_bytes = (uint64_t)need;
    uint64_t hv = 14695981039346656037ULL;
    hv = g3_fnv_update(hv, &h, 48);
    hv = g3_fnv_update(hv, cache_ids[0], (size_t)n * 4);
    hv = g3_fnv_update(hv, snapbuf[0], need);
    h.fnv64 = hv;
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s.tmp.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) { perror(tmp); return -1; }
    int ok = 1;
    if (fwrite(&h, 1, sizeof h, f) != sizeof h) ok = 0;
    if (ok && fwrite(cache_ids[0], 4, n, f) != n) ok = 0;
    if (ok && fwrite(snapbuf[0], 1, need, f) != need) ok = 0;
    if (fclose(f) != 0) ok = 0;
    if (!ok) { unlink(tmp); return -1; }
    if (rename(tmp, path) != 0) { perror("rename"); unlink(tmp); return -1; }
    return 0;
}
int gemma3_cpu_warmup_prefix(const int *ids, int n, double *prefill_ms) {
    if (n <= 0 || n > CTX) return -1;
    state_reset();
    const double t0 = now();
    for (int i = 0; i < n; i++) forward(ids[i], i, 0);
    const double t1 = now();
    cache_len[0] = 0; cache_len[1] = 0;
    cache_capture(ids, n);
    if (cache_len[1] == 0 || n < cache_len[1]) {
        snap_capture(1, n);
        free(cache_ids[1]); cache_ids[1] = (int *)malloc(sizeof(int) * n);
        memcpy(cache_ids[1], ids, sizeof(int) * n); cache_len[1] = n;
    }
    if (prefill_ms) *prefill_ms = (t1 - t0) * 1000.0;
    return 0;
}
int gemma3_cpu_prefix_len(void) { return cache_len[0]; }
int gemma3_cpu_generate(const int *ids, int np, int max_new, const int *stops, int nstop,
                        int *out_ids, double *prefill_ms, double *decode_ms,
                        int *use_cache, int *ntok_computed) {
    return g3_generate_core(ids, np, max_new, stops, nstop, out_ids, prefill_ms, decode_ms,
                            use_cache, ntok_computed);
}

static int g3_resolve_threads(int explicit_threads) {
#ifdef _OPENMP
    int t = explicit_threads;
    if (t <= 0) { const char *e = getenv("E_THREADS"); if (e && atoi(e) > 0) t = atoi(e); }
    if (t <= 0) { const char *e = getenv("OMP_NUM_THREADS"); if (e && atoi(e) > 0) t = atoi(e); }
    if (t <= 0) t = 2;
    omp_set_num_threads(t);
    return omp_get_max_threads();
#else
    (void)explicit_threads;
    return 1;
#endif
}

static int gemma3_cpu_alloc_and_load(const char *path, uint64_t off, uint64_t len,
                                     int ctx, int threads) {
    const double tstart = now();
    if (ctx > 0) CTX = ctx;
    const int th = g3_resolve_threads(threads);
#ifdef _OPENMP
    /* create the OpenMP worker pool eagerly so /proc/<pid>/status reports the
       configured thread count immediately after boot (2 by default). */
    #pragma omp parallel
    { (void)omp_get_thread_num(); }
#endif
    gguf_open(path, off, len);
    load();
    int big = FF * 2; if (NH * HD > big) big = NH * HD; if (E > big) big = E;
    xn = malloc(sizeof(float) * big); h = malloc(sizeof(float) * E);
    qraw = malloc(sizeof(float) * NH * HD); qbuf = malloc(sizeof(float) * NH * HD);
    kraw = malloc(sizeof(float) * HD); kbuf = malloc(sizeof(float) * HD); vbuf = malloc(sizeof(float) * HD);
    att = malloc(sizeof(float) * NH * HD); ffa = malloc(sizeof(float) * FF); ffb = malloc(sizeof(float) * FF);
    tmphead = malloc(sizeof(float) * E); logits = malloc(sizeof(float) * 262144);
    qa.q = malloc(big); qa.d = malloc(sizeof(float) * big / 32);
    const char *wname = (tok_embd.wt == 3) ? "Q8_0" : "Q4_0";
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const char *isa = "aarch64-neon+dotprod";
#elif defined(__aarch64__)
    const char *isa = "aarch64-neon";
#elif defined(__AVX2__)
    const char *isa = "x86_64-avx2";
#else
    const char *isa = "scalar";
#endif
    fprintf(stderr, "gemma3_cpu: L=%d E=%d FF=%d H=%d/%d HD=%d ctx=%d wt=%s isa=%s threads=%d\n",
            NL, E, FF, NH, NKV, HD, CTX, wname, isa, th);
    fprintf(stderr, "gemma3_cpu: state %.1f MB (f32 K/V at ctx %d)\n",
            (2.0 * NL * CTX * HD * sizeof(float)) / 1048576.0, CTX);
    fprintf(stderr, "gemma3_cpu: load %.3f s\n", now() - tstart);
    return 0;
}

int gemma3_cpu_init(const char *path, uint64_t gguf_off, uint64_t gguf_len, int ctx, int threads,
                    const void *prefix_mem, size_t prefix_mem_len, const char *prefix_file,
                    int *out_prefix_tokens) {
    gemma3_cpu_alloc_and_load(path, gguf_off, gguf_len, ctx, threads);
    if (out_prefix_tokens) *out_prefix_tokens = 0;
    if (prefix_mem && prefix_mem_len) {
        if (gemma3_cpu_load_prefix_mem((const uint8_t *)prefix_mem, prefix_mem_len, out_prefix_tokens) != 0) {
            fprintf(stderr, "gemma3_cpu: embedded prefix snapshot rejected\n");
            return -1;
        }
        fprintf(stderr, "gemma3_cpu: prefix snapshot loaded from bundle (%d tokens)\n", out_prefix_tokens ? *out_prefix_tokens : 0);
    } else if (prefix_file) {
        if (gemma3_cpu_load_prefix_file(prefix_file) != 0) {
            fprintf(stderr, "gemma3_cpu: prefix file rejected: %s\n", prefix_file);
            return -1;
        }
        if (out_prefix_tokens) *out_prefix_tokens = cache_len[0];
        fprintf(stderr, "gemma3_cpu: prefix snapshot loaded from %s (%d tokens)\n", prefix_file, cache_len[0]);
    }
    return 0;
}

#ifndef GEMMA3_CPU_LIB
int main(int argc, char **argv) {
    const int serve = getenv("E_SERVE") ? atoi(getenv("E_SERVE")) : 0;
    if (argc < (serve ? 2 : 4)) {
        fprintf(stderr, "usage: %s model.gguf N id id ...   (or E_SERVE=1 %s model.gguf)\n", argv[0], argv[0]);
        return 1;
    }
    int ctx = 0;
    if (getenv("E_CTX")) ctx = atoi(getenv("E_CTX"));
    gemma3_cpu_alloc_and_load(argv[1], 0, 0, ctx, 0);
    if (serve) { serve_loop(); return 0; }
    const int N = atoi(argv[2]); const int np = argc - 3;
    if (np + N > CTX) { fprintf(stderr, "prompt + generation exceeds ctx %d\n", CTX); return 1; }
    int *ids = (int *)malloc(sizeof(int) * np);
    for (int i = 0; i < np; i++) ids[i] = atoi(argv[3 + i]);
    const int stop_en = getenv("E_STOP") ? atoi(getenv("E_STOP")) : 0;
    const double t0 = now();
    int pos = 0;
    for (int i = 0; i < np; i++, pos++) forward(ids[i], pos, i == np - 1);
    const double t1 = now();
    int cur = argmax_logits();
    int nout = 0; double t2 = t1;
    for (int s = 0; s < N; s++) {
        printf("%d\n", cur); fflush(stdout);
        nout++;
        if (stop_en && cur == stop_en) break;
        if (s + 1 < N) {
            forward(cur, pos, 1); pos++;
            cur = argmax_logits();
            t2 = now();
        }
    }
    const int dec_tok = nout > 1 ? nout - 1 : 0;
    const double dec_s = t2 - t1;
    fprintf(stderr, "gemma3_cpu: prefill %d tok %.3f s = %.2f tok/s | decode %d tok %.3f s = %.2f tok/s\n",
            np, t1 - t0, np / (t1 - t0), dec_tok, dec_s,
            dec_tok > 0 && dec_s > 0.0 ? dec_tok / dec_s : 0.0);
    free(ids);
    return 0;
}
#endif
