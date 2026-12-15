// gemma3_ref.c: portable CPU reference for Gemma-3-270M (hidden 640, 18 layers,
// 4 Q heads / 1 KV head, head_dim 256, 5:1 sliding(512)/global, dual RoPE,
// GeGLU gelu_tanh, Gemma3 (1+w) RMSNorm, tied embed/lm_head).
// GGUF weights Q4_0 (type 2) and/or Q8_0 (type 8), Q8_0 activations,
// matching gemma3_sm53.cu op-for-op for token-for-token greedy parity.
// build: gcc -O2 -fopenmp -ffp-contract=off -I../bonsai2 -o gemma3_ref gemma3_ref.c -lm
// usage: gemma3_ref model.gguf N id id ...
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
#include "glibc_mathf.h"

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static float f16f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) { if (!m) return bitsf(s); return bitsf(fbits(ldexpf((float)m, -24)) | s); }
    if (e == 31) return bitsf(s | 0x7f800000u | (m << 13));
    return bitsf(s | ((e + 112) << 23) | (m << 13));
}
static uint16_t ff16(float ff) {
    const uint32_t f32infty = 255u << 23, f16max = (127u + 16) << 23;
    const uint32_t denorm_magic = ((127u - 15) + (23 - 10) + 1) << 23;
    uint32_t f = fbits(ff), sign = f & 0x80000000u;
    uint16_t o; f ^= sign;
    if (f >= f16max) o = (f > f32infty) ? 0x7e00 : 0x7c00;
    else if (f < (113u << 23)) { float t = bitsf(f) + bitsf(denorm_magic); o = (uint16_t)(fbits(t) - denorm_magic); }
    else { uint32_t mant_odd = (f >> 13) & 1; f += ((uint32_t)(15 - 127) << 23) + 0xfff; f += mant_odd; o = (uint16_t)(f >> 13); }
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
static void gguf_open(const char *path) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); exit(1); }
    GN = st.st_size; G = mmap(NULL, GN, PROT_READ, MAP_PRIVATE, fd, 0);
    if (G == MAP_FAILED) { perror("mmap"); exit(1); }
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
static float *inv_loc, *inv_glob; /* [HD/2] inverse frequencies */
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

static void build_rope_table(float base, float **ibuf, float **cbuf, float **sbuf) {
    const int half = HD / 2;
    float *inv = malloc(sizeof(float) * half);
    for (int i = 0; i < half; i++) inv[i] = powf(base, -2.0f * (float)i / (float)HD);
    float *cs = malloc(sizeof(float) * CTX * half), *sn = malloc(sizeof(float) * CTX * half);
    for (int p = 0; p < CTX; p++)
        for (int i = 0; i < half; i++) {
            const float th = (float)p * inv[i];
            cs[(size_t)p * half + i] = gm_cosf(th);
            sn[(size_t)p * half + i] = gm_sinf(th);
        }
    *ibuf = inv; *cbuf = cs; *sbuf = sn;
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
    build_rope_table(ROPE_LOCAL, &inv_loc, &cos_loc, &sin_loc);
    build_rope_table(ROPE_BASE, &inv_glob, &cos_glob, &sin_glob);
    Kc = calloc(NL, sizeof(float *)); Vc = calloc(NL, sizeof(float *));
    for (int l = 0; l < NL; l++) {
        Kc[l] = calloc((size_t)CTX * HD, sizeof(float));
        Vc[l] = calloc((size_t)CTX * HD, sizeof(float));
    }
}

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
static Q8 qa;
static void gemv(const PT *W, const float *xt, float *y) {
    const int nb32 = W->K / 32;
    q8(xt, W->K, &qa);
    const size_t rb = (size_t)nb32 * (W->wt == 3 ? Q8_BYTES : Q4_BYTES);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < W->N; r++)
        y[r] = W->wt == 3 ? dot_q8(W->w + rb * r, nb32, &qa) : dot_q4(W->w + rb * r, nb32, &qa);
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
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF EMB"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", h[i]); fprintf(stderr,"\n"); }
        rmsnorm_g3(h, L->in_norm, xn, E);
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF N0"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", xn[i]); fprintf(stderr,"\n"); }
        gemv(&L->q, xn, qraw);
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF Q"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", qraw[i]); fprintf(stderr,"\n"); }
        gemv(&L->k, xn, kraw);
        gemv(&L->v, xn, vbuf);
        /* q_norm / k_norm (per head, (1+w) RMSNorm), then RoPE */
        for (int hi = 0; hi < NH; hi++) rmsnorm_g3(qraw + hi * HD, L->q_norm, qbuf + hi * HD, HD);
        rmsnorm_g3(kraw, L->k_norm, kbuf, HD);
        rope_apply(qbuf, NH, pos, L->full);
        rope_apply(kbuf, 1, pos, L->full);
        memcpy(Kc[l] + (size_t)pos * HD, kbuf, sizeof(float) * HD);
        memcpy(Vc[l] + (size_t)pos * HD, vbuf, sizeof(float) * HD);
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF V"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", vbuf[i]); fprintf(stderr,"\n"); }
        /* attention: 4 Q heads share 1 KV head, f32 cache, scale 1/sqrt(256) */
        const int lo = L->full ? 0 : (pos - SW + 1 > 0 ? pos - SW + 1 : 0);
        for (int hi = 0; hi < NH; hi++) {
            const float *q = qbuf + hi * HD;
            float *av = att + hi * HD;
            float mx = -INFINITY;
            for (int p = lo; p <= pos; p++) {
                const float *kp = Kc[l] + (size_t)p * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; d++) s = fmaf(q[d], kp[d], s);
                s *= ATTN_SCALE;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int d = 0; d < HD; d++) av[d] = 0.0f;
            for (int p = lo; p <= pos; p++) {
                const float *kp = Kc[l] + (size_t)p * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; d++) s = fmaf(q[d], kp[d], s);
                const float w = gm_expf(s * ATTN_SCALE - mx);
                sum += w;
                const float *vp = Vc[l] + (size_t)p * HD;
                for (int d = 0; d < HD; d++) av[d] = fmaf(vp[d], w, av[d]);
            }
            const float inv = 1.0f / sum;
            for (int d = 0; d < HD; d++) av[d] *= inv;
        }
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF ATT"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", att[i]); fprintf(stderr,"\n"); }
        gemv(&L->o, att, xn); /* o_proj: [E, NH*HD] */
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF O"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", xn[i]); fprintf(stderr,"\n"); }
        rmsnorm_g3(xn, L->post_attn_norm, tmphead, E);
        for (int i = 0; i < E; i++) h[i] = h[i] + tmphead[i];
        rmsnorm_g3(h, L->pre_ffn_norm, xn, E);
        gemv(&L->gate, xn, ffa);
        gemv(&L->up, xn, ffb);
        for (int i = 0; i < FF; i++) ffa[i] = gelu_tanh_f(ffa[i]) * ffb[i];
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF FFA"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", ffa[i]); fprintf(stderr,"\n"); }
        gemv(&L->down, ffa, xn);
        if (l==0 && getenv("G3DBG")) { fprintf(stderr, "REF D"); for(int i=0;i<4;i++) fprintf(stderr," %.5f", xn[i]); fprintf(stderr,"\n"); }
        rmsnorm_g3(xn, L->post_ffn_norm, tmphead, E);
        for (int i = 0; i < E; i++) h[i] = h[i] + tmphead[i];
        if (getenv("G3DBG")) { fprintf(stderr, "REF L%d", l); for (int i=0;i<4;i++) fprintf(stderr, " %.5f", h[i]); fprintf(stderr, "\n"); }
    }
    if (!want_logits) return;
    rmsnorm_g3(h, out_norm, xn, E);
    if (getenv("G3DBG")) { fprintf(stderr, "REF NF"); for (int i=0;i<4;i++) fprintf(stderr, " %.5f", xn[i]); fprintf(stderr, "\n"); }
    gemv(&tok_embd, xn, logits);
    if (getenv("G3DBG")) { fprintf(stderr, "REF LG"); for (int i=0;i<4;i++) fprintf(stderr, " %.5f", logits[i]); fprintf(stderr, "\n"); }
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf N id id ...\n", argv[0]); return 1; }
    if (getenv("E_CTX")) CTX = atoi(getenv("E_CTX"));
    gguf_open(argv[1]);
    load();
    const int N = atoi(argv[2]), np = argc - 3;
    int big = FF * 2; if (NH * HD > big) big = NH * HD; if (E > big) big = E;
    xn = malloc(sizeof(float) * big); h = malloc(sizeof(float) * E);
    qraw = malloc(sizeof(float) * NH * HD); qbuf = malloc(sizeof(float) * NH * HD);
    kraw = malloc(sizeof(float) * HD); kbuf = malloc(sizeof(float) * HD); vbuf = malloc(sizeof(float) * HD);
    att = malloc(sizeof(float) * NH * HD); ffa = malloc(sizeof(float) * FF); ffb = malloc(sizeof(float) * FF);
    tmphead = malloc(sizeof(float) * E); logits = malloc(sizeof(float) * 262144);
    qa.q = malloc(big); qa.d = malloc(sizeof(float) * big / 32);
    int pos = 0;
    fprintf(stderr, "gemma3_ref: L=%d E=%d FF=%d H=%d/%d HD=%d ctx=%d wt=%s\n", NL, E, FF, NH, NKV, HD, CTX,
            tok_embd.wt == 3 ? "Q8_0" : "Q4_0");
    for (int i = 0; i < np; i++, pos++) forward(atoi(argv[3 + i]), pos, i == np - 1);
    for (int s = 0; s < N; s++) {
        int a = 0;
        for (int i = 1; i < 262144; i++) if (logits[i] > logits[a]) a = i;
        printf("%d\n", a); fflush(stdout);
        if (s + 1 < N) forward(a, pos++, 1);
    }
    return 0;
}
