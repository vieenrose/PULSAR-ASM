// fwd35_ref.c: portable host reference for Ternary-Bonsai-2 (arch qwen35, PTQ1_0 weights).
// It mirrors the PrismML fork's x86 CPU arithmetic op for op (llama-simple style greedy,
// f16 K/V cache, flash attention), so its greedy stream equals the fork's bit for bit and
// it can serve as the parity oracle for the Nano GPU engine.
//
//   build: gcc -O2 -fopenmp -ffp-contract=off -o fwd35_ref fwd35_ref.c -lm
//   usage: fwd35_ref model.gguf N id id ...      (prints N greedy ids, one per line)
//   env:   R_MARGIN=1  "# step s id logit margin (2nd)" lines on stderr
//          R_DUMP=f    raw f32 logits of every step appended to f
//
// The prompt is evaluated as one batch, like llama_decode on the whole prompt: every op is
// per token and in token order, except the F32 ssm_alpha/ssm_beta projections, which the
// fork runs through tinyBLAS when the batch has >= 2 rows and through ggml_vec_dot_f32 for
// a single row. Those two dot orders differ, so the prompt and decode paths are kept apart.
//
// Every fused multiply-add below is an explicit fmaf() at a place where the fork's x86
// build emits vfmadd (SIMD intrinsics or compiler contraction); everything else is
// separately rounded, which is why the file is built with -ffp-contract=off. libm calls go
// through glibc_mathf.h, so the reference returns the same bits on x86 and on the Nano.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#include "glibc_mathf.h"   // libm expf/logf/sinf/cosf, bit-identical on every platform

#ifndef ROPE_DST1_X0SIN
#define ROPE_DST1_X0SIN 0   // 0: dst1 = fma(x0, sin, round(x1*cos)), as the x86 build compiles it (verified)
#endif
#ifndef CONV_FMA
#define CONV_FMA 0          // ssm_conv: products rounded, then summed
#endif
#ifndef FA_S_FMA
#define FA_S_FMA 1          // flash attention: S = fma(S, ms, vs)
#endif

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9; }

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
static void gguf_open(const char *path, uint64_t off, uint64_t len) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); exit(1); }
    const uint64_t fsz = (uint64_t)st.st_size;
    if (len == 0) {
        if (off >= fsz) { fprintf(stderr, "gguf offset out of range\n"); exit(1); }
        len = fsz - off;
    } else if (off + len > fsz) { fprintf(stderr, "gguf range out of bounds\n"); exit(1); }
    GN = (size_t)len;
    G = mmap(NULL, GN, PROT_READ, MAP_PRIVATE, fd, (off_t)off);
    if (G == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
    const uint8_t *p = G;
    if (memcmp(p, "GGUF", 4)) { fprintf(stderr, "not gguf\n"); exit(1); }
    p += 8;
    nti = rd64(&p); nkv = rd64(&p);
    kvs = calloc(nkv, sizeof(KV)); tis = calloc(nti, sizeof(TI));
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
#define T_F32 0
#define T_PTQ1 143
#define PTQ_BYTES 28   /* qs[24] qh[2] d(fp16) per 128 weights */
#define T_PQ2 142
#define PQ2_BYTES 34   /* d(fp16) qs[32] per 128 weights, 2-bit code q, weight (q-1)*d */
#define T_Q4 2
#define Q4_BYTES 18   /* d(fp16) qs[16] per 32 weights, code-8 */
#define T_Q8 8
#define Q8_BYTES 34   /* d(fp16) qs[32] per 32 weights, int8 */
typedef struct { const uint8_t *w; int K, N, wt; } PT; /* wt: 0=PTQ1 1=PQ2 2=Q4_0 3=Q8_0 */
static int NOHAD, NO_GATE, QK_AFTER_ROPE; /* pulsar.* kv flags (0 = Bonsai behaviour) */
typedef struct {
    int full, fi;
    const float *attn_norm, *post_norm;
    PT qkv, gate, ssm_out, wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down;
    const float *ssm_a, *ssm_alpha, *ssm_beta, *conv1d, *dt_bias, *ssm_norm, *q_norm, *k_norm;
} Layer;

static int NL, E, FF, NH, NKV, HD = 256, NV, NK, DS = 128, INNER, CH, NROT, VOCAB, BS, GROUPED, TIED, CTX = 4096;
static float EPS, ROPE_BASE, ATTN_SCALE;
static Layer *Ls;
static PT tok_embd, out_w;
static const float *out_norm;
static int nsign; static int sign_w[8]; static float *sign_v[8];
static int8_t LUT[256][5];

static PT pt(const char *n) {
    const TI *t = tget(n, 1);
    if (t->type != T_PTQ1 && t->type != T_PQ2 && t->type != T_Q4 && t->type != T_Q8) { fprintf(stderr, "%s: type %u, want PTQ1_0/PQ2_0/Q4_0/Q8_0\n", n, t->type); exit(1); }
    PT p = { t->d, (int)t->ne[0], (int)t->ne[1], t->type == T_PQ2 ? 1 : t->type == T_Q4 ? 2 : t->type == T_Q8 ? 3 : 0 }; return p;
}
static const float *f32t(const char *n, int must) {
    const TI *t = tget(n, must); if (!t) return NULL;
    if (t->type != T_F32) { fprintf(stderr, "%s: type %u, want F32\n", n, t->type); exit(1); }
    return (const float *)t->d;
}
static const float *signs_for(int w) {
    for (int i = 0; i < nsign; i++) if (sign_w[i] == w) return sign_v[i];
    fprintf(stderr, "no sign vector for width %d\n", w); exit(1);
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
    int fai = kv_int("qwen35.full_attention_interval", 4);
    BS = kv_int("prism.hadamard.block_size", 0);
    GROUPED = kv_int("prism.hadamard.gdn_v_grouped", 0);
    TIED = kv_int("prism.hadamard.tied_output", 0);
    NOHAD = kv_int("pulsar.nohad", 0); NO_GATE = kv_int("pulsar.no_gate", 0); QK_AFTER_ROPE = kv_int("pulsar.qk_after_rope", 0);
    if ((!BS && !NOHAD) || kv_int("qwen35.ssm.conv_kernel", 4) != 4 || HD > 256 || (fai > 1 && HD != 256) || DS != 128 || INNER != NV * DS) {
        fprintf(stderr, "unsupported config\n"); exit(1);
    }
    if (!BS) BS = 1; /* NOHAD: FWHT never runs */
    if (!NOHAD) {
    uint64_t nw = 0, nv = 0; const int32_t *sw = kv_i32arr("prism.hadamard.sign_widths", &nw);
    const int32_t *sv = kv_i32arr("prism.hadamard.sign_values", &nv);
    uint64_t o = 0;
    for (uint64_t i = 0; i < nw; i++) {
        int32_t swi; memcpy(&swi, sw + i, 4); sign_w[nsign] = swi; sign_v[nsign] = malloc(sizeof(float) * swi);
        for (int j = 0; j < swi; j++) { int32_t t; memcpy(&t, sv + o + j, 4); sign_v[nsign][j] = (float)t; }
        o += swi; nsign++;
    }
    if (o != nv) { fprintf(stderr, "sign_values length\n"); exit(1); }
    }
    tok_embd = pt("token_embd.weight"); VOCAB = tok_embd.N;
    out_w = TIED ? tok_embd : pt("output.weight");
    out_norm = f32t("output_norm.weight", 1);
    Ls = calloc(NL, sizeof(Layer));
    int nfi = 0;
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        L->full = ((l + 1) % fai) == 0;
        L->fi = L->full ? nfi++ : -1;
#define N_(s) (snprintf(a, sizeof a, "blk.%d." s, l), a)
        L->attn_norm = f32t(N_("attn_norm.weight"), 1);
        L->post_norm = f32t(N_("post_attention_norm.weight"), 1);
        L->ffn_gate = pt(N_("ffn_gate.weight")); L->ffn_up = pt(N_("ffn_up.weight"));
        L->ffn_down = pt(N_("ffn_down.weight"));
        if (L->full) {
            L->wq = pt(N_("attn_q.weight")); L->wk = pt(N_("attn_k.weight"));
            L->wv = pt(N_("attn_v.weight")); L->wo = pt(N_("attn_output.weight"));
            L->q_norm = f32t(N_("attn_q_norm.weight"), 1); L->k_norm = f32t(N_("attn_k_norm.weight"), 1);
        } else {
            L->qkv = pt(N_("attn_qkv.weight")); L->gate = pt(N_("attn_gate.weight"));
            L->ssm_out = pt(N_("ssm_out.weight"));
            L->ssm_a = f32t(N_("ssm_a"), 1); L->ssm_alpha = f32t(N_("ssm_alpha.weight"), 1);
            L->ssm_beta = f32t(N_("ssm_beta.weight"), 1); L->conv1d = f32t(N_("ssm_conv1d.weight"), 1);
            L->dt_bias = f32t(N_("ssm_dt.bias"), 1); L->ssm_norm = f32t(N_("ssm_norm.weight"), 1);
        }
#undef N_
    }
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    for (int b = 0; b < 256; b++)
        for (int n = 0; n < 5; n++) {
            uint8_t v = (uint8_t)(b * pow3[n]);
            LUT[b][n] = (int8_t)((((uint16_t)v * 3) >> 8) - 1);
        }
}

/* ---------------- arithmetic primitives (fork x86 order) ---------------- */
// ggml_vec_dot_f32 / ggml_vec_dot_f16 AVX2: 4 accumulators x 8 lanes, then the F32x8 reduce.
static float dotg(const float *x, const float *y, int n) {
#if defined(__aarch64__)
    float32x4_t a0l = vdupq_n_f32(0.0f), a0h = a0l, a1l = a0l, a1h = a0l;
    float32x4_t a2l = a0l, a2h = a0l, a3l = a0l, a3h = a0l;
    for (int i = 0; i < n; i += 32) {
        a0l = vfmaq_f32(a0l, vld1q_f32(x + i),      vld1q_f32(y + i));
        a0h = vfmaq_f32(a0h, vld1q_f32(x + i + 4),  vld1q_f32(y + i + 4));
        a1l = vfmaq_f32(a1l, vld1q_f32(x + i + 8),  vld1q_f32(y + i + 8));
        a1h = vfmaq_f32(a1h, vld1q_f32(x + i + 12), vld1q_f32(y + i + 12));
        a2l = vfmaq_f32(a2l, vld1q_f32(x + i + 16), vld1q_f32(y + i + 16));
        a2h = vfmaq_f32(a2h, vld1q_f32(x + i + 20), vld1q_f32(y + i + 20));
        a3l = vfmaq_f32(a3l, vld1q_f32(x + i + 24), vld1q_f32(y + i + 24));
        a3h = vfmaq_f32(a3h, vld1q_f32(x + i + 28), vld1q_f32(y + i + 28));
    }
    a0l = vaddq_f32(a0l, a2l); a1l = vaddq_f32(a1l, a3l); a0l = vaddq_f32(a0l, a1l);
    a0h = vaddq_f32(a0h, a2h); a1h = vaddq_f32(a1h, a3h); a0h = vaddq_f32(a0h, a1h);
    float lo[4], hi[4];
    vst1q_f32(lo, a0l); vst1q_f32(hi, a0h);
    const float t0 = lo[0] + hi[0], t1 = lo[1] + hi[1], t2 = lo[2] + hi[2], t3 = lo[3] + hi[3];
    return (t0 + t1) + (t2 + t3);
#elif defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i),      a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8),  a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24), a3);
    }
    float a[4][8];
    _mm256_storeu_ps(a[0], a0); _mm256_storeu_ps(a[1], a1);
    _mm256_storeu_ps(a[2], a2); _mm256_storeu_ps(a[3], a3);
    for (int l = 0; l < 8; l++) { a[0][l] += a[2][l]; a[1][l] += a[3][l]; a[0][l] += a[1][l]; }
    float t[4];
    for (int l = 0; l < 4; l++) t[l] = a[0][l] + a[0][l + 4];
    float r = (t[0] + t[1]) + (t[2] + t[3]);
    for (; i < n; i++) r = fmaf(x[i], y[i], r);
    return r;
#else
    float a[4][8] = {{0}};
    for (int i = 0; i < n; i += 32)
        for (int j = 0; j < 4; j++)
            for (int l = 0; l < 8; l++) a[j][l] = fmaf(x[i + 8 * j + l], y[i + 8 * j + l], a[j][l]);
    float t[4];
    for (int l = 0; l < 8; l++) { a[0][l] += a[2][l]; a[1][l] += a[3][l]; a[0][l] += a[1][l]; }
    for (int l = 0; l < 4; l++) t[l] = a[0][l] + a[0][l + 4];
    return (t[0] + t[1]) + (t[2] + t[3]);
#endif
}
// tinyBLAS<8, __m256> F32 gemm element: one 8-lane fma accumulator, hsum.
static float dott(const float *a, const float *b, int k) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (int l = 0; l + 8 <= k; l += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + l), _mm256_loadu_ps(b + l), acc);
    float c[8];
    _mm256_storeu_ps(c, acc);
    for (int l = (k / 8) * 8; l < k; l++) c[l & 7] = fmaf(a[l], b[l], c[l & 7]);
#else
    float c[8] = {0};
    for (int l = 0; l < k; l += 8)
        for (int i = 0; i < 8; i++) c[i] = fmaf(a[l + i], b[l + i], c[i]);
#endif
    float h[4];
    for (int i = 0; i < 4; i++) h[i] = c[i + 4] + c[i];
    return (h[0] + h[2]) + (h[1] + h[3]);
}
// ggml_v_expf (AVX2+FMA), one lane
static float vexpf(float x) {
    const float r = 0x1.8p23f;
    const float z = fmaf(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
    const uint32_t e = fbits(z) << 23;
    const float k = bitsf(e + fbits(1.0f));
    const float u = b * b;
    const float j = fmaf(fmaf(fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                              fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                         u, 0x1.ffffecp-1f * b);
    if (!(fabsf(n) > 126.0f)) return fmaf(j, k, k);
    const uint32_t g = (n <= 0.0f) ? 0x82000000u : 0u;
    const float s1 = bitsf(g + 0x7f000000u);
    const float s2 = bitsf(e - g);
    if (fabsf(n) > 192.0f) return s1 * s1;
    return fmaf(s2, j, s2) * s1;
}
static float vsilu(float x) { return x / (1.0f + vexpf(0.0f - x)); }
static float sigm(float x) { return 1.0f / (1.0f + gm_expf(-x)); }

// rms_norm + mul: double sum of rounded squares, (x*scale)*w
static void rmsnorm(const float *x, const float *w, float *y, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)(x[i] * x[i]);
    const float mean = (float)(s / n);
    const float sc = 1.0f / sqrtf(mean + EPS);
    for (int i = 0; i < n; i++) y[i] = (x[i] * sc) * w[i];
}
static void l2norm(float *x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)(x[i] * x[i]);
    const float sc = 1.0f / fmaxf(sqrtf((float)s), EPS);
    for (int i = 0; i < n; i++) x[i] = x[i] * sc;
}
// normalized Sylvester-Walsh-Hadamard per block: scale first, then butterflies
static void fwht(float *x, int n) {
    const float sc = 1.0f / sqrtf((float)BS);
    for (int b0 = 0; b0 < n; b0 += BS) {
        float *v = x + b0;
        for (int j = 0; j < BS; j++) v[j] = v[j] * sc;
        for (int len = 1; len < BS; len <<= 1)
            for (int i = 0; i < BS; i += 2 * len)
                for (int j = 0; j < len; j++) {
                    const float u = v[i + j], w = v[i + len + j];
                    v[i + j] = u + w; v[i + len + j] = u - w;
                }
    }
}
// activation side of a Hadamard-folded matmul: [GDN head regroup], signs, FWHT
static void xform(const float *x, int n, float *o, int perm) {
    if (perm) {
        const int rep = NV / NK;
        for (int k = 0; k < NK; k++)
            for (int r = 0; r < rep; r++)
                memcpy(o + DS * (r + rep * k), x + DS * (k + NK * r), sizeof(float) * DS);
    } else memcpy(o, x, sizeof(float) * n);
    if (NOHAD) return; /* plain HF weights: identity activation transform */
    const float *s = signs_for(n);
    for (int i = 0; i < n; i++) o[i] = o[i] * s[i];
    fwht(o, n);
}
// quantize_row_q8_0 (AVX): d = amax/127 as fp16, q = round_half_even(x * 127/amax)
typedef struct { int8_t *q; float *d; int8_t *qe, *qo; int32_t *qsum; } Q8;
static void q8(const float *x, int n, Q8 *o) {
#if defined(__aarch64__)
    for (int b = 0; b < n / 32; b++) {
        const float *xb = x + 32 * b;
        const float32x4_t v0 = vld1q_f32(xb),      v1 = vld1q_f32(xb + 4);
        const float32x4_t v2 = vld1q_f32(xb + 8),  v3 = vld1q_f32(xb + 12);
        const float32x4_t v4 = vld1q_f32(xb + 16), v5 = vld1q_f32(xb + 20);
        const float32x4_t v6 = vld1q_f32(xb + 24), v7 = vld1q_f32(xb + 28);
        float32x4_t m = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                  vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        m = vmaxq_f32(m, vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                   vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7))));
        float amax = fmaxf(fmaxf(vgetq_lane_f32(m, 0), vgetq_lane_f32(m, 1)),
                           fmaxf(vgetq_lane_f32(m, 2), vgetq_lane_f32(m, 3)));
        amax = fmaxf(amax, 0.0f);
        const float d = amax / 127.0f;
        o->d[b] = f16f(ff16(d));
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        const float32x4_t vid = vdupq_n_f32(id);
        int8_t *qb = o->q + 32 * b;
        const int16x8_t p0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vid))),
                                          vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vid))));
        const int16x8_t p1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vid))),
                                          vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vid))));
        const int16x8_t p2 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vid))),
                                          vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vid))));
        const int16x8_t p3 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vid))),
                                          vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vid))));
        vst1_s8(qb,      vqmovn_s16(p0));
        vst1_s8(qb + 8,  vqmovn_s16(p1));
        vst1_s8(qb + 16, vqmovn_s16(p2));
        vst1_s8(qb + 24, vqmovn_s16(p3));
        int32_t sum = 0;
        for (int j = 0; j < 16; j++) {
            o->qe[16 * b + j] = qb[2 * j];
            o->qo[16 * b + j] = qb[2 * j + 1];
            sum += qb[2 * j] + qb[2 * j + 1];
        }
        o->qsum[b] = sum;
    }
#elif defined(__AVX2__)
    for (int b = 0; b < n / 32; b++) {
        const float *xb = x + 32 * b;
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < 32; j += 8)
            m = _mm256_max_ps(m, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(xb + j)));
        float mt[8]; _mm256_storeu_ps(mt, m);
        float amax = mt[0];
        for (int j = 1; j < 8; j++) if (mt[j] > amax) amax = mt[j];
        if (amax < 0.0f) amax = 0.0f;
        const float d = amax / 127.0f;
        o->d[b] = f16f(ff16(d));
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        const __m256 vid = _mm256_set1_ps(id);
        int8_t *qb = o->q + 32 * b;
        for (int j = 0; j < 32; j += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xb + j), vid);
            __m256i iv = _mm256_cvtps_epi32(v);
            __m128i lo = _mm256_castsi256_si128(iv), hi = _mm256_extracti128_si256(iv, 1);
            __m128i i16 = _mm_packs_epi32(lo, hi);
            __m128i i8 = _mm_packs_epi16(i16, i16);
            _mm_storel_epi64((__m128i *)(qb + j), i8);
        }
        int32_t sum = 0;
        for (int j = 0; j < 16; j++) {
            o->qe[16 * b + j] = qb[2 * j];
            o->qo[16 * b + j] = qb[2 * j + 1];
            sum += qb[2 * j] + qb[2 * j + 1];
        }
        o->qsum[b] = sum;
    }
#else
    for (int b = 0; b < n / 32; b++) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[32 * b + j]));
        const float d = amax / 127.0f;
        o->d[b] = f16f(ff16(d));
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < 32; j++) o->q[32 * b + j] = (int8_t)rintf(x[32 * b + j] * id);
        int32_t sum = 0;
        for (int j = 0; j < 32; j++) sum += o->q[32 * b + j];
        for (int j = 0; j < 16; j++) { o->qe[16 * b + j] = o->q[32 * b + 2 * j]; o->qo[16 * b + j] = o->q[32 * b + 2 * j + 1]; }
        o->qsum[b] = sum;
    }
#endif
}
// ggml_vec_dot_ptq1_0_q8_0 (x86): exact int sums per 32, fma chain per block, fma over blocks
static float dot_ptq(const uint8_t *row, int nb, const Q8 *y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t *b = row + PTQ_BYTES * i;
        const int8_t *q = y->q + 128 * i;
        int s[4] = {0, 0, 0, 0};
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 16; m++) { const int ix = n * 16 + m; s[ix >> 5] += LUT[b[m]][n] * q[ix]; }
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 8; m++) { const int ix = 80 + n * 8 + m; s[ix >> 5] += LUT[b[16 + m]][n] * q[ix]; }
        for (int n = 0; n < 4; n++)
            for (int h = 0; h < 2; h++) { const int ix = 120 + n * 2 + h; s[3] += LUT[b[24 + h]][n] * q[ix]; }
        float sumi = 0.0f;
        for (int k = 0; k < 4; k++) sumi = fmaf(y->d[4 * i + k], (float)s[k], sumi);
        uint16_t dh; memcpy(&dh, b + 26, 2);
        sumf = fmaf(f16f(dh), sumi, sumf);
    }
    return sumf;
}
// PQ2_0 x Q8_0: same int-sum + fma chain shape as dot_ptq; value = code-1 in {-1,0,1,2}
static float dot_pq2(const uint8_t *row, int nb, const Q8 *y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t *b = row + PQ2_BYTES * i;
        const int8_t *q = y->q + 128 * i;
        int s[4] = {0, 0, 0, 0};
        for (int j = 0; j < 128; j++) { const int code = (b[2 + (j >> 2)] >> (2 * (j & 3))) & 3; s[j >> 5] += (code - 1) * q[j]; }
        float sumi = 0.0f;
        for (int k = 0; k < 4; k++) sumi = fmaf(y->d[4 * i + k], (float)s[k], sumi);
        uint16_t dh; memcpy(&dh, b, 2);
        sumf = fmaf(f16f(dh), sumi, sumf);
    }
    return sumf;
}
/* Q4_0 x Q8_0 and Q8_0 x Q8_0: per 32-block exact integer dot sums, fmaf
   chain over blocks (order preserved vs scalar reference). 4-row register
   blocked GEMV + OpenMP over row groups. */
#if defined(__aarch64__)
static inline float f16_load_hw(const uint8_t *p) { return (float)*(const __fp16 *)p; }
#if defined(__ARM_FEATURE_DOTPROD)
static inline int dot_q4x32_neon(const int8x16_t xa, const int8x16_t xb, const uint8_t *blk) {
    const uint8x16_t pk = vld1q_u8(blk + 2);
    const uint8x16_t m15 = vdupq_n_u8(15), e8 = vdupq_n_u8(8);
    const int8x16_t lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(pk, m15), e8));
    const int8x16_t hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(pk, 4), e8));
    const int8x16_t wa = vzip1q_s8(lo, hi), wb = vzip2q_s8(lo, hi);
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), xa, wa);
    acc = vdotq_s32(acc, xb, wb);
    return vaddvq_s32(acc);
}
static inline int dot_q8x32_neon(const int8x16_t xa, const int8x16_t xb, const uint8_t *blk) {
    const int8x16_t wa = vld1q_s8((const int8_t *)(blk + 2));
    const int8x16_t wb = vld1q_s8((const int8_t *)(blk + 18));
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), xa, wa);
    acc = vdotq_s32(acc, xb, wb);
    return vaddvq_s32(acc);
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
                s0 = fmaf(f16_load_hw(b0) * dx, (float)dot_q4x32_neon(xa, xb, b0), s0);
                s1 = fmaf(f16_load_hw(b1) * dx, (float)dot_q4x32_neon(xa, xb, b1), s1);
                s2 = fmaf(f16_load_hw(b2) * dx, (float)dot_q4x32_neon(xa, xb, b2), s2);
                s3 = fmaf(f16_load_hw(b3) * dx, (float)dot_q4x32_neon(xa, xb, b3), s3);
            }
            out[r0] = s0; out[r0 + 1] = s1; out[r0 + 2] = s2; out[r0 + 3] = s3;
        } else {
            for (int k = 0; k < nr; k++) {
                const uint8_t *row = row0 + rb * k;
                float sf = 0.0f;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + (size_t)b * bt;
                    const int8_t *x = y->q + 32 * b;
                    sf = fmaf(f16_load_hw(blk) * y->d[b],
                              (float)dot_q4x32_neon(vld1q_s8(x), vld1q_s8(x + 16), blk), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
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
#else
/* ARMv8.0-A Cortex-A57 (no dotprod): 64-bit packed loads + pre-deinterleaved
   Q8 even/odd vectors, 4 output rows share the quantized activation loads. */
static inline int dot_q4_blk_q(const uint8_t *b, int8x8_t qe0, int8x8_t qe1,
                               int8x8_t qo0, int8x8_t qo1, int32_t qsum) {
    const uint8x8_t pk0 = vld1_u8(b + 2), pk1 = vld1_u8(b + 10);
    const uint8x8_t m0f = vdup_n_u8(15);
    const int8x8_t ce0 = vreinterpret_s8_u8(vand_u8(pk0, m0f));
    const int8x8_t co0 = vreinterpret_s8_u8(vshr_n_u8(pk0, 4));
    const int8x8_t ce1 = vreinterpret_s8_u8(vand_u8(pk1, m0f));
    const int8x8_t co1 = vreinterpret_s8_u8(vshr_n_u8(pk1, 4));
    int16x8_t p0 = vmull_s8(ce0, qe0);
    p0 = vmlal_s8(p0, co0, qo0);
    int16x8_t p1 = vmull_s8(ce1, qe1);
    p1 = vmlal_s8(p1, co1, qo1);
    const int32x4_t sv = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
    return vaddvq_s32(sv) - 8 * qsum;
}
static inline int dot_q8_blk_q(const uint8_t *b, int8x16_t qa0, int8x16_t qb0) {
    const int8x16_t wa0 = vld1q_s8((const int8_t *)(b + 2));
    const int8x16_t wb0 = vld1q_s8((const int8_t *)(b + 18));
    int16x8_t a0 = vmull_s8(vget_low_s8(qa0), vget_low_s8(wa0));
    a0 = vmlal_s8(a0, vget_high_s8(qa0), vget_high_s8(wa0));
    int16x8_t b0 = vmull_s8(vget_low_s8(qb0), vget_low_s8(wb0));
    b0 = vmlal_s8(b0, vget_high_s8(qb0), vget_high_s8(wb0));
    int32x4_t s = vpaddlq_s16(a0);
    s = vpadalq_s16(s, b0);
    return vaddvq_s32(s);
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
                const int8_t *qe = y->qe + 16 * b, *qo = y->qo + 16 * b;
                const int8x8_t qe0 = vld1_s8(qe), qe1 = vld1_s8(qe + 8);
                const int8x8_t qo0 = vld1_s8(qo), qo1 = vld1_s8(qo + 8);
                const int32_t qsum = y->qsum[b];
                const float dx = y->d[b];
                const size_t o = (size_t)b * bt;
                const uint8_t *b0 = row0 + o, *b1 = row1 + o, *b2 = row2 + o, *b3 = row3 + o;
                s0 = fmaf(f16_load_hw(b0) * dx, (float)dot_q4_blk_q(b0, qe0, qe1, qo0, qo1, qsum), s0);
                s1 = fmaf(f16_load_hw(b1) * dx, (float)dot_q4_blk_q(b1, qe0, qe1, qo0, qo1, qsum), s1);
                s2 = fmaf(f16_load_hw(b2) * dx, (float)dot_q4_blk_q(b2, qe0, qe1, qo0, qo1, qsum), s2);
                s3 = fmaf(f16_load_hw(b3) * dx, (float)dot_q4_blk_q(b3, qe0, qe1, qo0, qo1, qsum), s3);
            }
            out[r0] = s0; out[r0 + 1] = s1; out[r0 + 2] = s2; out[r0 + 3] = s3;
        } else {
            for (int k = 0; k < nr; k++) {
                const uint8_t *row = row0 + rb * k;
                float sf = 0.0f;
                for (int b = 0; b < nb; b++) {
                    const int8_t *qe = y->qe + 16 * b, *qo = y->qo + 16 * b;
                    const uint8_t *blk = row + (size_t)b * bt;
                    const int32_t qsum = y->qsum[b];
                    sf = fmaf(f16_load_hw(blk) * y->d[b],
                              (float)dot_q4_blk_q(blk, vld1_s8(qe), vld1_s8(qe + 8),
                                                  vld1_s8(qo), vld1_s8(qo + 8), qsum), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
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
                const int8x16_t qa0 = vld1q_s8(x), qb0 = vld1q_s8(x + 16);
                const float dx = y->d[b];
                const size_t o = (size_t)b * bt;
                const uint8_t *b0 = row0 + o, *b1 = row1 + o, *b2 = row2 + o, *b3 = row3 + o;
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, b0, 2); memcpy(&h1, b1, 2); memcpy(&h2, b2, 2); memcpy(&h3, b3, 2);
                s0 = fmaf(f16f(h0) * dx, (float)dot_q8_blk_q(b0, qa0, qb0), s0);
                s1 = fmaf(f16f(h1) * dx, (float)dot_q8_blk_q(b1, qa0, qb0), s1);
                s2 = fmaf(f16f(h2) * dx, (float)dot_q8_blk_q(b2, qa0, qb0), s2);
                s3 = fmaf(f16f(h3) * dx, (float)dot_q8_blk_q(b3, qa0, qb0), s3);
            }
            out[r0] = s0; out[r0 + 1] = s1; out[r0 + 2] = s2; out[r0 + 3] = s3;
        } else {
            for (int k = 0; k < nr; k++) {
                const uint8_t *row = row0 + rb * k;
                float sf = 0.0f;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + (size_t)b * bt;
                    const int8_t *x = y->q + 32 * b;
                    const int8x16_t qa0 = vld1q_s8(x), qb0 = vld1q_s8(x + 16);
                    uint16_t h; memcpy(&h, blk, 2);
                    sf = fmaf(f16f(h) * y->d[b], (float)dot_q8_blk_q(blk, qa0, qb0), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
#endif
static float dot_q4(const uint8_t *row, int nb32, const Q8 *y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb32; i++) {
        const uint8_t *b = row + Q4_BYTES * i;
        const int8_t *qe = y->qe + 16 * i, *qo = y->qo + 16 * i;
#if defined(__ARM_FEATURE_DOTPROD)
        const int8_t *x = y->q + 32 * i;
        int s = dot_q4x32_neon(vld1q_s8(x), vld1q_s8(x + 16), b);
        sumf = fmaf(f16f(*(const uint16_t *)b) * y->d[i], (float)s, sumf);
#else
        int s = dot_q4_blk_q(b, vld1_s8(qe), vld1_s8(qe + 8),
                             vld1_s8(qo), vld1_s8(qo + 8), y->qsum[i]);
        sumf = fmaf(f16f(*(const uint16_t *)b) * y->d[i], (float)s, sumf);
#endif
    }
    return sumf;
}
static float dot_q8(const uint8_t *row, int nb32, const Q8 *y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb32; i++) {
        const uint8_t *b = row + Q8_BYTES * i;
        const int8_t *x = y->q + 32 * i;
        uint16_t dh; memcpy(&dh, b, 2);
#if defined(__ARM_FEATURE_DOTPROD)
        int s = dot_q8x32_neon(vld1q_s8(x), vld1q_s8(x + 16), b);
#else
        int s = dot_q8_blk_q(b, vld1q_s8(x), vld1q_s8(x + 16));
#endif
        sumf = fmaf(f16f(dh) * y->d[i], (float)s, sumf);
    }
    return sumf;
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
                    sf = fmaf(f16f(h) * y->d[b], (float)dot_i8x32_avx2(ax, sx, w, ones), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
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
                    sf = fmaf(f16f(h) * y->d[b], (float)dot_i8x32_avx2(ax, sx, w, ones), sf);
                }
                out[r0 + k] = sf;
            }
        }
    }
}
static float dot_q4(const uint8_t *row, int nb32, const Q8 *y) {
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (int i = 0; i < nb32; i++) {
        const uint8_t *blk = row + Q4_BYTES * i;
        const int8_t *x = y->q + 32 * i;
        const __m256i sx = _mm256_loadu_si256((const __m256i *)x);
        const __m256i ax = _mm256_sign_epi8(sx, sx);
        const __m256i w = q4_unpack_avx2(blk);
        uint16_t h; memcpy(&h, blk, 2);
        sumf = fmaf(f16f(h) * y->d[i], (float)dot_i8x32_avx2(ax, sx, w, ones), sumf);
    }
    return sumf;
}
static float dot_q8(const uint8_t *row, int nb32, const Q8 *y) {
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (int i = 0; i < nb32; i++) {
        const uint8_t *blk = row + Q8_BYTES * i;
        const int8_t *x = y->q + 32 * i;
        const __m256i sx = _mm256_loadu_si256((const __m256i *)x);
        const __m256i ax = _mm256_sign_epi8(sx, sx);
        const __m256i w = _mm256_loadu_si256((const __m256i *)(blk + 2));
        uint16_t h; memcpy(&h, blk, 2);
        sumf = fmaf(f16f(h) * y->d[i], (float)dot_i8x32_avx2(ax, sx, w, ones), sumf);
    }
    return sumf;
}
#else
static float dot_q4(const uint8_t *row, int nb32, const Q8 *y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb32; i++) {
        const uint8_t *b = row + Q4_BYTES * i;
        const int8_t *q = y->q + 32 * i;
        int s = 0;
        for (int j = 0; j < 16; j++) { const int c0 = (b[2 + j] & 15) - 8, c1 = (b[2 + j] >> 4) - 8; s += c0 * q[2 * j] + c1 * q[2 * j + 1]; }
        uint16_t dh; memcpy(&dh, b, 2);
        sumf = fmaf(f16f(dh) * y->d[i], (float)s, sumf);
    }
    return sumf;
}
static float dot_q8(const uint8_t *row, int nb32, const Q8 *y) {
    float sumf = 0.0f;
    for (int i = 0; i < nb32; i++) {
        const uint8_t *b = row + Q8_BYTES * i;
        const int8_t *q = y->q + 32 * i;
        int s = 0;
        for (int j = 0; j < 32; j++) s += (int)(int8_t)b[2 + j] * (int)q[j];
        uint16_t dh; memcpy(&dh, b, 2);
        sumf = fmaf(f16f(dh) * y->d[i], (float)s, sumf);
    }
    return sumf;
}
#endif
static Q8 qa;   // scratch for the quantized activation
static void gemv(const PT *W, const float *xt, float *y) {   // xt: already transformed
    q8(xt, W->K, &qa);
#if defined(__aarch64__)
    if (W->wt == 2) { gemv_q4_neon(W, &qa, y); return; }
    if (W->wt == 3) { gemv_q8_neon(W, &qa, y); return; }
#elif defined(__AVX2__)
    if (W->wt == 2) { gemv_q4_avx2(W, &qa, y); return; }
    if (W->wt == 3) { gemv_q8_avx2(W, &qa, y); return; }
#endif
    const int nb = W->K / 128;
    const size_t rb = (size_t)nb * (W->wt == 1 ? PQ2_BYTES : W->wt == 2 ? Q4_BYTES * 4 : PTQ_BYTES);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < W->N; r++) y[r] = W->wt == 1 ? dot_pq2(W->w + rb * r, nb, &qa) : W->wt == 2 ? dot_q4(W->w + rb * r, W->K / 32, &qa) : dot_ptq(W->w + rb * r, nb, &qa);
}

/* ---------------- state ---------------- */
static float **conv_st;   // per linear layer: [3][CH], oldest first
static float **ssm_st;    // per linear layer: [NV][128][128], row j = column j of S
static uint16_t **kc, **vc; // per full layer: [CTX][NKV*HD] f16

static void embed(int id, float *x) {
    const int nb = E / 128;
    if (tok_embd.wt == 3) {
        const int nb32 = E / 32;
        const uint8_t *row = tok_embd.w + (size_t)id * nb32 * Q8_BYTES;
        for (int i = 0; i < nb32; i++) {
            const uint8_t *b = row + Q8_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            float *y = x + 32 * i;
            for (int j = 0; j < 32; j++) y[j] = (float)(int8_t)b[2 + j] * d;
        }
        if (!NOHAD) { fwht(x, E); const float *s = signs_for(E); for (int i = 0; i < E; i++) x[i] = x[i] * s[i]; }
        return;
    }
    if (tok_embd.wt == 2) {
        const int nb32 = E / 32;
        const uint8_t *row = tok_embd.w + (size_t)id * nb32 * Q4_BYTES;
        for (int i = 0; i < nb32; i++) {
            const uint8_t *b = row + Q4_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            float *y = x + 32 * i;
            for (int j = 0; j < 16; j++) { y[2 * j] = (float)((b[2 + j] & 15) - 8) * d; y[2 * j + 1] = (float)((b[2 + j] >> 4) - 8) * d; }
        }
        if (!NOHAD) { fwht(x, E); const float *s = signs_for(E); for (int i = 0; i < E; i++) x[i] = x[i] * s[i]; }
        return;
    }
    if (tok_embd.wt == 1) {
        const uint8_t *row = tok_embd.w + (size_t)id * nb * PQ2_BYTES;
        for (int i = 0; i < nb; i++) {
            const uint8_t *b = row + PQ2_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            float *y = x + 128 * i;
            for (int j = 0; j < 128; j++) y[j] = (float)(((b[2 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d;
        }
        if (!NOHAD) { fwht(x, E); const float *s = signs_for(E); for (int i = 0; i < E; i++) x[i] = x[i] * s[i]; }
        return;
    }
    const uint8_t *row = tok_embd.w + (size_t)id * nb * PTQ_BYTES;
    for (int i = 0; i < nb; i++) {
        const uint8_t *b = row + PTQ_BYTES * i;
        uint16_t dh; memcpy(&dh, b + 26, 2);
        const float d = f16f(dh);
        float *y = x + 128 * i; int o = 0;
        for (int n = 0; n < 5; n++) for (int m = 0; m < 16; m++) y[o++] = (float)LUT[b[m]][n] * d;
        for (int n = 0; n < 5; n++) for (int m = 0; m < 8; m++) y[o++] = (float)LUT[b[16 + m]][n] * d;
        for (int n = 0; n < 4; n++) for (int h = 0; h < 2; h++) y[o++] = (float)LUT[b[24 + h]][n] * d;
    }
    if (!NOHAD) { fwht(x, E); const float *s = signs_for(E); for (int i = 0; i < E; i++) x[i] = x[i] * s[i]; }
}

// R_TDUMP=file R_TSTEP=s: dump named intermediates of the forward that yields step s's
// logits, in fork_greedy's FG_TDUMP record format, to localize a divergence.
static FILE *tdf; static int tcur = -1, tstep = -2;
static void tdump(const char *fmt, int il, const float *v, int n) {
    if (!tdf || tcur != tstep) return;
    char nm[64]; snprintf(nm, sizeof nm, fmt, il);
    uint32_t nl = strlen(nm); uint64_t ne[4] = {(uint64_t)n, 1, 1, 1}, nn = n;
    fwrite(&nl, 4, 1, tdf); fwrite(nm, 1, nl, tdf); fwrite(ne, 8, 4, tdf); fwrite(&nn, 8, 1, tdf); fwrite(v, 4, n, tdf);
}

static float *xn, *xt, *t1, *t2, *t3, *t4, *t5, *ffa, *ffb;

static void layer_linear(int l, Layer *L, float *x, int batch) {
    float *qkv = t1, *z = t2, *o = t3;
    float beta[64], alpha[64];
    rmsnorm(x, L->attn_norm, xn, E);
    xform(xn, E, xt, 0);
    gemv(&L->qkv, xt, qkv);
    gemv(&L->gate, xt, z);
    for (int h = 0; h < NV; h++) {
        beta[h]  = batch ? dott(L->ssm_beta + (size_t)h * E, xn, E)  : dotg(L->ssm_beta + (size_t)h * E, xn, E);
        alpha[h] = batch ? dott(L->ssm_alpha + (size_t)h * E, xn, E) : dotg(L->ssm_alpha + (size_t)h * E, xn, E);
    }
    // causal conv over the window [s0 s1 s2 x], then silu
    float *cs = conv_st[l], *cv = t4;
    for (int c = 0; c < CH; c++) {
        const float *k = L->conv1d + 4 * c;
        const float w0 = cs[c], w1 = cs[CH + c], w2 = cs[2 * CH + c], w3 = qkv[c];
#if CONV_FMA
        float s = fmaf(w0, k[0], 0.0f); s = fmaf(w1, k[1], s); s = fmaf(w2, k[2], s); s = fmaf(w3, k[3], s);
#else
        float s = 0.0f; s += w0 * k[0]; s += w1 * k[1]; s += w2 * k[2]; s += w3 * k[3];
#endif
        cv[c] = vsilu(s);
        cs[c] = w1; cs[CH + c] = w2; cs[2 * CH + c] = w3;
    }
    tdump("conv_output_silu-%d", l, cv, CH);
    tdump("alpha-%d", l, alpha, NV); tdump("beta-%d", l, beta, NV);
    for (int h = 0; h < 2 * NK; h++) l2norm(cv + DS * h, DS);
    const float *qh = cv, *kh = cv + NK * DS, *vh = cv + 2 * NK * DS;
    const float scale = 1.0f / sqrtf((float)DS);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < NV; h++) {
        float *M = ssm_st[l] + (size_t)h * DS * DS, delta[128];
        const float *q = qh + DS * (h % NK), *k = kh + DS * (h % NK), *v = vh + DS * h;
        const float bt = 1.0f / (1.0f + gm_expf(-beta[h]));
        const float xg = alpha[h] + L->dt_bias[h];
        const float g = L->ssm_a[h] * ((xg > 20.0f) ? xg : gm_logf(1.0f + gm_expf(xg)));
        const float eg = gm_expf(g);
        for (int i = 0; i < DS * DS; i++) M[i] = M[i] * eg;
        for (int j = 0; j < DS; j++) delta[j] = (v[j] - dotg(M + j * DS, k, DS)) * bt;
        for (int j = 0; j < DS; j++) for (int i = 0; i < DS; i++) M[j * DS + i] = fmaf(k[i], delta[j], M[j * DS + i]);
        for (int j = 0; j < DS; j++) o[h * DS + j] = dotg(M + j * DS, q, DS) * scale;
    }
    tdump("attn_output-%d", l, o, INNER);
    // gated norm: silu(z) * rms(o, ssm_norm), per v head
    for (int h = 0; h < NV; h++) {
        float nrm[128];
        rmsnorm(o + h * DS, L->ssm_norm, nrm, DS);
        for (int i = 0; i < DS; i++) o[h * DS + i] = vsilu(z[h * DS + i]) * nrm[i];
    }
    xform(o, INNER, xt, GROUPED && NV > NK);
    tdump("final_output-%d", l, o, INNER);
    gemv(&L->ssm_out, xt, t5);
    tdump("linear_attn_out-%d", l, t5, E);
    for (int i = 0; i < E; i++) x[i] = t5[i] + x[i];
    tdump("attn_residual-%d", l, x, E);
}

static float ROPE_TS;   // powf(base, -2/n_rot), printed in hex at start-up to compare platforms
static void rope(float *v, int pos) {
    const float ts = ROPE_TS;
    float th = (float)pos;
    const int half = NROT / 2;
    for (int i = 0; i < half; i++) {
        const float c = gm_cosf(th), s = gm_sincos_sinf(th);  // fork: GCC-fused sincosf
        const float x0 = v[i], x1 = v[i + half];
        v[i] = fmaf(x0, c, -(x1 * s));
#if ROPE_DST1_X0SIN
        v[i + half] = fmaf(x1, c, x0 * s);
#else
        v[i + half] = fmaf(x0, s, x1 * c);
#endif
        th *= ts;
    }
}

static void layer_full(int l, Layer *L, float *x, int pos) {
    const int fi = L->fi;
    float *qf = t1, *kk = t2, *vv = t3, *att = t4;
    rmsnorm(x, L->attn_norm, xn, E);
    xform(xn, E, xt, 0);
    gemv(&L->wq, xt, qf);
    gemv(&L->wk, xt, kk);
    gemv(&L->wv, xt, vv);
    float *q = ffa;   // NH*HD normed + roped queries
    const int HQ = NO_GATE ? HD : 2 * HD; /* q rows per head in qf */
    for (int h = 0; h < NH; h++) {
        if (QK_AFTER_ROPE) { memcpy(q + h * HD, qf + h * HQ, sizeof(float) * HD); rope(q + h * HD, pos); rmsnorm(q + h * HD, L->q_norm, q + h * HD, HD); }
        else { rmsnorm(qf + h * HQ, L->q_norm, q + h * HD, HD); rope(q + h * HD, pos); }
    }
    tdump("Qcur-%d", l, q, NH * HD);
    float kdump[2048];
    for (int h = 0; h < NKV; h++) {
        float kn[256];
        if (QK_AFTER_ROPE) { memcpy(kn, kk + h * HD, sizeof(float) * HD); rope(kn, pos); rmsnorm(kn, L->k_norm, kn, HD); }
        else { rmsnorm(kk + h * HD, L->k_norm, kn, HD); rope(kn, pos); }
        memcpy(kdump + h * HD, kn, sizeof(float) * HD);
        for (int d = 0; d < HD; d++) { kc[fi][(size_t)pos * NKV * HD + h * HD + d] = ff16(kn[d]);
                                       vc[fi][(size_t)pos * NKV * HD + h * HD + d] = ff16(vv[h * HD + d]); }
    }
    tdump("k_cache_in-%d", l, kdump, NKV * HD);
    static float fao[8192];
    const float scale = ATTN_SCALE > 0 ? ATTN_SCALE : 1.0f / sqrtf((float)HD);
    const int grp = NH / NKV;
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < NH; h++) {
        float qv[256], kv[256], acc[256];
        uint16_t vk[256];
        for (int d = 0; d < HD; d++) qv[d] = f16f(ff16(q[h * HD + d]));
        memset(vk, 0, sizeof vk);
        float S = 0.0f, M = -INFINITY;
        const int g = h / grp;
        for (int ic = 0; ic <= pos; ic++) {
            const uint16_t *kr = kc[fi] + (size_t)ic * NKV * HD + g * HD;
            const uint16_t *vr = vc[fi] + (size_t)ic * NKV * HD + g * HD;
            for (int d = 0; d < HD; d++) kv[d] = f16f(kr[d]);
            float s = dotg(kv, qv, HD);
            s = s * scale;
            const float Mold = M;
            float ms = 1.0f, vs = 1.0f;
            if (s > M) {
                M = s; ms = gm_expf(Mold - M);
                for (int d = 0; d < HD; d++) vk[d] = ff16(f16f(vk[d]) * ms);
            } else vs = gm_expf(s - M);
            for (int d = 0; d < HD; d++) vk[d] = ff16(fmaf(f16f(vr[d]), vs, f16f(vk[d])));
#if FA_S_FMA
            S = fmaf(S, ms, vs);
#else
            S = S * ms + vs;
#endif
        }
        const float Si = S == 0.0f ? 0.0f : 1.0f / S;
        for (int d = 0; d < HD; d++) acc[d] = f16f(vk[d]) * Si;
        memcpy(fao + h * HD, acc, sizeof acc);
        const float *gt = qf + h * HQ + HD;
        for (int d = 0; d < HD; d++) att[h * HD + d] = NO_GATE ? acc[d] : acc[d] * sigm(gt[d]);
    }
    xform(att, NH * HD, xt, 0);
    tdump("fa_out-%d", l, fao, NH * HD);
    tdump("attn_gated-%d", l, att, NH * HD);
    gemv(&L->wo, xt, t5);
    for (int i = 0; i < E; i++) x[i] = t5[i] + x[i];
    tdump("attn_residual-%d", l, x, E);
}

static int ffn_il;
static void ffn(Layer *L, float *x) {
    rmsnorm(x, L->post_norm, xn, E);
    xform(xn, E, xt, 0);
    gemv(&L->ffn_gate, xt, ffa);
    gemv(&L->ffn_up, xt, ffb);
    for (int i = 0; i < FF; i++) ffa[i] = vsilu(ffa[i]) * ffb[i];
    xform(ffa, FF, xt, 0);
    gemv(&L->ffn_down, xt, t5);
    tdump("ffn_out-%d", ffn_il, t5, E);
    for (int i = 0; i < E; i++) x[i] = t5[i] + x[i];
    tdump("l_out-%d", ffn_il, x, E);
}

static float *logits;
static void forward(int id, int pos, int batch, int want_logits) {
    static float *x;
    if (!x) x = malloc(sizeof(float) * E);
    embed(id, x);
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        if (L->full) layer_full(l, L, x, pos); else layer_linear(l, L, x, batch);
        ffn_il = l; ffn(L, x);
    }
    if (!want_logits) return;
    rmsnorm(x, out_norm, xn, E);
    xform(xn, E, xt, 0);
    gemv(&out_w, xt, logits);
}

static int argmax_logits(void) {
    int a = 0;
    for (int i = 1; i < VOCAB; i++) if (logits[i] > logits[a]) a = i;
    return a;
}

/* ---- resident serve mode: in-memory two-slot prefix cache ----
   Slot 0 (long) = latest captured prefix, slot 1 (short) = shortest captured
   prefix; lookup tries long then short.  Snapshots hold full state: f16 full-
   attention K/V for positions [0,N) plus GDN ssm state and conv ring for each
   linear-layer head.  No-cache requests zero all recurrent/KV state first. */
static uint8_t *q_snap[2] = {NULL, NULL}; static size_t q_snapbytes[2] = {0, 0};
static int q_snap_ro[2] = {0, 0};
static int *q_cache_ids[2] = {NULL, NULL}; static int q_cache_len[2] = {0, 0};
static int *q_prev_ids = NULL; static int q_prev_n = 0;

static size_t snap_need_bytes(int N) {
    size_t need = 0;
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) need += (size_t)N * NKV * HD * 2 * 2;
        else need += (size_t)NV * DS * DS * 4 + (size_t)3 * CH * 4;
    }
    return need;
}
static void q_snap_capture(int slot, int N) {
    const size_t need = snap_need_bytes(N);
    if (q_snap_ro[slot] || q_snapbytes[slot] < need) {
        if (!q_snap_ro[slot]) free(q_snap[slot]);
        q_snap[slot] = (uint8_t *)malloc(need); q_snapbytes[slot] = need; q_snap_ro[slot] = 0;
    }
    uint8_t *p = q_snap[slot];
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t nb = (size_t)N * NKV * HD * 2;
            memcpy(p, kc[Ls[l].fi], nb); p += nb;
            memcpy(p, vc[Ls[l].fi], nb); p += nb;
        } else {
            const size_t sb = (size_t)NV * DS * DS * 4, cb = (size_t)3 * CH * 4;
            memcpy(p, ssm_st[l], sb); p += sb;
            memcpy(p, conv_st[l], cb); p += cb;
        }
    }
}
static void q_snap_restore(int slot, int N) {
    const uint8_t *p = q_snap[slot];
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            const size_t nb = (size_t)N * NKV * HD * 2;
            memcpy(kc[Ls[l].fi], p, nb); p += nb;
            memcpy(vc[Ls[l].fi], p, nb); p += nb;
        } else {
            const size_t sb = (size_t)NV * DS * DS * 4, cb = (size_t)3 * CH * 4;
            memcpy(ssm_st[l], p, sb); p += sb;
            memcpy(conv_st[l], p, cb); p += cb;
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
            memset(kc[Ls[l].fi], 0, b);
            memset(vc[Ls[l].fi], 0, b);
        } else {
            memset(conv_st[l], 0, (size_t)3 * CH * 4);
            memset(ssm_st[l], 0, (size_t)NV * DS * DS * 4);
        }
    }
}
static int q_prefill_seg(const int *ids, int from, int to, int final_want, int pos_start, int batch) {
    int pos = pos_start;
    for (int i = from; i < to; i++, pos++) {
        const int want = final_want && (i == to - 1);
        forward(ids[i], pos, batch, want);
    }
    return pos;
}
static int q_generate_core(const int *ids, int np, int max_new, const int *stop_ids, int nstop,
                           int *out_ids, double *prefill_ms, double *decode_ms,
                           int *use_cache_o, int *ntok_computed_o) {
    if (np <= 0 || np > CTX) return -1;
    if (max_new < 1) max_new = 1;
    if (max_new > 1024) max_new = 1024;
    int lcp = 0;
    while (lcp < np && lcp < q_prev_n && ids[lcp] == q_prev_ids[lcp]) lcp++;
    int slot = -1;
    for (int s = 0; s < 2; s++)
        if (slot < 0 && q_cache_len[s] > 0 && q_cache_len[s] < np &&
            memcmp(ids, q_cache_ids[s], sizeof(int) * q_cache_len[s]) == 0) slot = s;
    const int use_cache = slot >= 0;
    const int start = use_cache ? q_cache_len[slot] : 0;
    int target = 0;
    if (lcp > start && lcp < np) target = lcp;
    else if (lcp == np && np > 1 && lcp > start) target = np - 1;
    if (target > np - 1) target = np - 1;
    const int batch = np >= 2 ? 1 : 0;
    const double t0 = now();
    int pos;
    if (use_cache) { q_snap_restore(slot, q_cache_len[slot]); pos = q_cache_len[slot]; }
    else { q_state_reset(); pos = 0; }
    if (target > pos) { pos = q_prefill_seg(ids, pos, target, 0, pos, batch); q_cache_capture(ids, target); }
    pos = q_prefill_seg(ids, pos, np, 1, pos, batch);
    int cur = argmax_logits();
    const double t1 = now();
    int gout = 0;
    double t2 = t1;
    for (int s = 0; s < max_new; s++) {
        out_ids[gout++] = cur;
        int stop = 0;
        for (int i = 0; i < nstop && i < 8; i++) if (cur == stop_ids[i]) stop = 1;
        if (stop || s + 1 >= max_new) break;
        forward(cur, pos, 0, 1); pos++;
        cur = argmax_logits();
        t2 = now();
    }
    if (prefill_ms) *prefill_ms = (t1 - t0) * 1000.0;
    if (decode_ms) *decode_ms = (t2 - t1) * 1000.0;
    if (use_cache_o) *use_cache_o = use_cache ? 1 : 0;
    if (ntok_computed_o) *ntok_computed_o = np - start;
    free(q_prev_ids); q_prev_ids = (int *)malloc(sizeof(int) * np);
    memcpy(q_prev_ids, ids, sizeof(int) * np); q_prev_n = np;
    return gout;
}

static void q_serve_loop(void) {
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
        int out_ids[1024];
        double prefill_ms = 0, decode_ms = 0;
        int use_cache = 0, ntc = np;
        int gout = q_generate_core(ids, np, max_new, stop_ids, nstop, out_ids,
                                   &prefill_ms, &decode_ms, &use_cache, &ntc);
        if (gout < 0) { fprintf(stdout, "ERR gen\n"); fflush(stdout); continue; }
        fprintf(stdout, "OK %d %.3f %.3f %d %d", gout, prefill_ms, decode_ms, use_cache, ntc);
        for (int i = 0; i < gout; i++) fprintf(stdout, " %d", out_ids[i]);
        fprintf(stdout, "\n"); fflush(stdout);
    }
    free(line); free(ids);
    for (int s = 0; s < 2; s++) { free(q_cache_ids[s]); if (!q_snap_ro[s]) free(q_snap[s]); }
    free(q_prev_ids);
}

/* ---- portable prefix snapshot (P35S0001) ---- */
typedef struct {
    char magic[8];       /* "P35S0001" */
    char backend[8];     /* "CPU0\0..." */
    uint64_t model_size;
    uint32_t n_layers;
    uint32_t ctx;
    uint32_t n_tokens;
    uint32_t reserved;
    uint64_t payload_bytes;
    uint64_t fnv64;
} P35SnapHdr;
typedef char p35_snap_size_check[(sizeof(P35SnapHdr) == 56) ? 1 : -1];

static uint64_t p35_fnv_update(uint64_t h, const void *p, size_t n) {
    /* FNV-1a 64 word-wise over 8-byte words (+ tail bytes) for fast boot validation */
    const uint8_t *b = (const uint8_t *)p;
    while (n >= 8) { uint64_t w; memcpy(&w, b, 8); h ^= w; h *= 1099511628211ULL; b += 8; n -= 8; }
    while (n--) { h ^= *b++; h *= 1099511628211ULL; }
    return h;
}
static int fwd35_cpu_load_prefix_mem(const uint8_t *buf, size_t len, int *out_tokens) {
    if (!buf || len < sizeof(P35SnapHdr)) return -1;
    P35SnapHdr h;
    memcpy(&h, buf, sizeof h);
    if (memcmp(h.magic, "P35S0001", 8) != 0) return -1;
    if (memcmp(h.backend, "CPU0", 4) != 0) return -1;
    if (h.model_size != (uint64_t)GN) return -1;
    if (h.n_layers != (uint32_t)NL) return -1;
    if (h.n_tokens == 0 || h.n_tokens > (uint32_t)CTX) return -1;
    const size_t need = snap_need_bytes((int)h.n_tokens);
    if (h.payload_bytes != (uint64_t)need) return -1;
    if (len != sizeof(P35SnapHdr) + (size_t)h.n_tokens * 4 + need) return -1;
    const uint8_t *ids_p = buf + sizeof(P35SnapHdr);
    const uint8_t *pay_p = ids_p + (size_t)h.n_tokens * 4;
    uint64_t hv = 14695981039346656037ULL;
    hv = p35_fnv_update(hv, buf, 48);
    hv = p35_fnv_update(hv, ids_p, (size_t)h.n_tokens * 4);
    hv = p35_fnv_update(hv, pay_p, need);
    if (hv != h.fnv64) return -1;
    const uint32_t n = h.n_tokens;
    /* zero-copy: both cache slots borrow the (mmap)ed snapshot payload;
       copy-on-write happens in q_snap_capture() if a slot is ever overwritten. */
    for (int s = 0; s < 2; s++) {
        if (!q_snap_ro[s]) { free(q_snap[s]); q_snap[s] = NULL; q_snapbytes[s] = 0; }
        q_snap[s] = (uint8_t *)(uintptr_t)pay_p; q_snapbytes[s] = need; q_snap_ro[s] = 1;
        free(q_cache_ids[s]);
        q_cache_ids[s] = (int *)malloc(sizeof(int) * n);
        memcpy(q_cache_ids[s], ids_p, (size_t)n * 4);
        q_cache_len[s] = (int)n;
    }
    if (out_tokens) *out_tokens = (int)n;
    return 0;
}
int fwd35_cpu_load_prefix_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st; if (fstat(fd, &st)) { close(fd); return -1; }
    uint8_t *b = (uint8_t *)malloc((size_t)st.st_size);
    ssize_t off = 0, r;
    while (off < st.st_size && (r = read(fd, b + off, (size_t)(st.st_size - off))) > 0) off += r;
    close(fd);
    int ok = (off == st.st_size) ? fwd35_cpu_load_prefix_mem(b, (size_t)st.st_size, NULL) : -1;
    if (ok != 0) free(b); /* on success the engine borrows b for its lifetime */
    return ok;
}
int fwd35_cpu_save_prefix(const char *path) {
    if (q_cache_len[0] <= 0 || !q_snap[0] || !q_cache_ids[0]) return -1;
    const uint32_t n = (uint32_t)q_cache_len[0];
    const size_t need = snap_need_bytes((int)n);
    P35SnapHdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, "P35S0001", 8);
    memcpy(h.backend, "CPU0", 4);
    h.model_size = (uint64_t)GN;
    h.n_layers = (uint32_t)NL;
    h.ctx = (uint32_t)CTX;
    h.n_tokens = n;
    h.payload_bytes = (uint64_t)need;
    uint64_t hv = 14695981039346656037ULL;
    hv = p35_fnv_update(hv, &h, 48);
    hv = p35_fnv_update(hv, q_cache_ids[0], (size_t)n * 4);
    hv = p35_fnv_update(hv, q_snap[0], need);
    h.fnv64 = hv;
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s.tmp.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) { perror(tmp); return -1; }
    int ok = 1;
    if (fwrite(&h, 1, sizeof h, f) != sizeof h) ok = 0;
    if (ok && fwrite(q_cache_ids[0], 4, n, f) != n) ok = 0;
    if (ok && fwrite(q_snap[0], 1, need, f) != need) ok = 0;
    if (fclose(f) != 0) ok = 0;
    if (!ok) { unlink(tmp); return -1; }
    if (rename(tmp, path) != 0) { perror("rename"); unlink(tmp); return -1; }
    return 0;
}
int fwd35_cpu_warmup_prefix(const int *ids, int n, double *prefill_ms) {
    if (n <= 0 || n > CTX) return -1;
    q_state_reset();
    const int batch = n >= 2 ? 1 : 0;
    const double t0 = now();
    for (int i = 0; i < n; i++) forward(ids[i], i, batch, 0);
    const double t1 = now();
    q_cache_len[0] = 0; q_cache_len[1] = 0;
    q_cache_capture(ids, n);
    /* both slots hold the same pre-warmed prefix */
    if (q_cache_len[1] == 0 || n < q_cache_len[1]) {
        q_snap_capture(1, n);
        free(q_cache_ids[1]); q_cache_ids[1] = (int *)malloc(sizeof(int) * n);
        memcpy(q_cache_ids[1], ids, sizeof(int) * n); q_cache_len[1] = n;
    }
    if (prefill_ms) *prefill_ms = (t1 - t0) * 1000.0;
    return 0;
}
int fwd35_cpu_prefix_len(void) { return q_cache_len[0]; }
int fwd35_cpu_generate(const int *ids, int np, int max_new, const int *stops, int nstop,
                       int *out_ids, double *prefill_ms, double *decode_ms,
                       int *use_cache, int *ntok_computed) {
    return q_generate_core(ids, np, max_new, stops, nstop, out_ids, prefill_ms, decode_ms,
                           use_cache, ntok_computed);
}

static int fwd35_resolve_threads(int explicit_threads) {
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

static int fwd35_cpu_alloc_and_load(const char *path, uint64_t off, uint64_t len,
                                    int ctx, int threads) {
    const double tstart = now();
    if (ctx > 0) CTX = ctx;
    const int th = fwd35_resolve_threads(threads);
#ifdef _OPENMP
    /* create the OpenMP worker pool eagerly so /proc/<pid>/status reports the
       configured thread count immediately after boot (2 by default). */
    #pragma omp parallel
    { (void)omp_get_thread_num(); }
#endif
    gguf_open(path, off, len);
    load();
    int big = FF; if (CH > big) big = CH; if (2 * NH * HD > big) big = 2 * NH * HD; if (INNER > big) big = INNER;
    if (E > big) big = E;
    xn = malloc(sizeof(float) * big); xt = malloc(sizeof(float) * big);
    t1 = malloc(sizeof(float) * big); t2 = malloc(sizeof(float) * big); t3 = malloc(sizeof(float) * big);
    t4 = malloc(sizeof(float) * big); t5 = malloc(sizeof(float) * big);
    ffa = malloc(sizeof(float) * big); ffb = malloc(sizeof(float) * big);
    qa.q = malloc(big); qa.d = malloc(sizeof(float) * big / 32);
    qa.qe = malloc(big / 2); qa.qo = malloc(big / 2); qa.qsum = malloc(sizeof(int32_t) * big / 32);
    logits = malloc(sizeof(float) * VOCAB);
    conv_st = calloc(NL, sizeof(float *)); ssm_st = calloc(NL, sizeof(float *));
    kc = calloc(NL, sizeof(uint16_t *)); vc = calloc(NL, sizeof(uint16_t *));
    double state_mb = 0.0;
    for (int l = 0; l < NL; l++) {
        if (Ls[l].full) {
            kc[Ls[l].fi] = calloc((size_t)CTX * NKV * HD, 2);
            vc[Ls[l].fi] = calloc((size_t)CTX * NKV * HD, 2);
            state_mb += 2.0 * (double)CTX * NKV * HD * 2.0 / 1048576.0;
        } else {
            conv_st[l] = calloc((size_t)3 * CH, sizeof(float));
            ssm_st[l] = calloc((size_t)NV * DS * DS, sizeof(float));
            state_mb += ((double)3 * CH + (double)NV * DS * DS) * sizeof(float) / 1048576.0;
        }
    }
    ROPE_TS = powf(ROPE_BASE, -2.0f / NROT);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const char *isa = "aarch64-neon+dotprod";
#elif defined(__aarch64__)
    const char *isa = "aarch64-neon";
#elif defined(__AVX2__)
    const char *isa = "x86_64-avx2";
#else
    const char *isa = "scalar";
#endif
    fprintf(stderr, "fwd35_cpu: rope theta_scale %a\n", ROPE_TS);
    fprintf(stderr, "fwd35_cpu: L=%d E=%d FF=%d H=%d/%d NV=%d NK=%d BS=%d grouped=%d tied=%d vocab=%d ctx=%d isa=%s threads=%d\n",
            NL, E, FF, NH, NKV, NV, NK, BS, GROUPED, TIED, VOCAB, CTX, isa, th);
    fprintf(stderr, "fwd35_cpu: state %.1f MB (K/V f16 at ctx %d, GDN, conv)\n", state_mb, CTX);
    fprintf(stderr, "fwd35_cpu: weights %.1f MB (Q4_0/Q8_0 per tensor, mmap)\n", (double)GN / (1024.0 * 1024.0));
    fprintf(stderr, "fwd35_cpu: load %.3f s\n", now() - tstart);
    return 0;
}

int fwd35_cpu_init(const char *path, uint64_t gguf_off, uint64_t gguf_len, int ctx, int threads,
                   const void *prefix_mem, size_t prefix_mem_len, const char *prefix_file,
                   int *out_prefix_tokens) {
    fwd35_cpu_alloc_and_load(path, gguf_off, gguf_len, ctx, threads);
    if (out_prefix_tokens) *out_prefix_tokens = 0;
    if (prefix_mem && prefix_mem_len) {
        if (fwd35_cpu_load_prefix_mem((const uint8_t *)prefix_mem, prefix_mem_len, out_prefix_tokens) != 0) {
            fprintf(stderr, "fwd35_cpu: embedded prefix snapshot rejected\n");
            return -1;
        }
        fprintf(stderr, "fwd35_cpu: prefix snapshot loaded from bundle (%d tokens)\n", out_prefix_tokens ? *out_prefix_tokens : 0);
    } else if (prefix_file) {
        if (fwd35_cpu_load_prefix_file(prefix_file) != 0) {
            fprintf(stderr, "fwd35_cpu: prefix file rejected: %s\n", prefix_file);
            return -1;
        }
        if (out_prefix_tokens) *out_prefix_tokens = q_cache_len[0];
        fprintf(stderr, "fwd35_cpu: prefix snapshot loaded from %s (%d tokens)\n", prefix_file, q_cache_len[0]);
    }
    return 0;
}

#ifndef FWD35_CPU_LIB
int main(int argc, char **argv) {
    const int serve = getenv("E_SERVE") ? atoi(getenv("E_SERVE")) : 0;
    if (argc < (serve ? 2 : 4)) {
        fprintf(stderr, "usage: %s model.gguf N id id ...   (or E_SERVE=1 %s model.gguf)\n", argv[0], argv[0]);
        return 1;
    }
    int ctx = 0;
    if (getenv("E_CTX")) ctx = atoi(getenv("E_CTX"));
    fwd35_cpu_alloc_and_load(argv[1], 0, 0, ctx, 0);
    if (serve) { q_serve_loop(); return 0; }
    const int N = atoi(argv[2]), np = argc - 3;
    if (np + N > CTX) { fprintf(stderr, "prompt + generation exceeds ctx %d\n", CTX); return 1; }
    int *ids = (int *)malloc(sizeof(int) * np);
    for (int i = 0; i < np; i++) ids[i] = atoi(argv[3 + i]);
    const int batch = np >= 2 ? 1 : 0;
    const double t0 = now();
    int pos = 0;
    for (int i = 0; i < np; i++, pos++) forward(ids[i], pos, batch, i == np - 1);
    const double t1 = now();
    int cur = argmax_logits();
    int nout = 0; double t2 = t1;
    for (int s = 0; s < N; s++) {
        printf("%d\n", cur); fflush(stdout);
        nout++;
        if (s + 1 < N) {
            forward(cur, pos, 0, 1); pos++;
            cur = argmax_logits();
            t2 = now();
        }
    }
    const int dec_tok = nout > 1 ? nout - 1 : 0;
    const double dec_s = t2 - t1;
    fprintf(stderr, "fwd35_cpu: prefill %d tok %.3f s = %.2f tok/s | decode %d tok %.3f s = %.2f tok/s\n",
            np, t1 - t0, np / (t1 - t0), dec_tok, dec_s,
            dec_tok > 0 && dec_s > 0.0 ? dec_tok / dec_s : 0.0);
    free(ids);
    return 0;
}
#endif
