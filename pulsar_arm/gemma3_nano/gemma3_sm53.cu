// gemma3_sm53.cu: Gemma-3-270M (hidden 640, 18 layers, 4 Q / 1 KV heads, head_dim 256,
// 5:1 sliding(512)/global attention, dual RoPE, GeGLU gelu_tanh, Gemma3 (1+w) RMSNorm,
// tied embed/lm_head) on Jetson Nano Gen1 (Tegra X1, sm_53, CUDA 10.2).
//
// Pure C/CUDA engine modeled on fwd35_sm53.cu: no PTX blobs, no llama.cpp/cuBLAS,
// per-tensor Q4_0 / Q8_0 weights (uint32-aligned padded layouts), Q8_0 activations,
// mmap + MADV_DONTNEED load hygiene, resident stdout/stdin serve mode with automatic
// fixed-prompt prefix caching (KV snapshot restore/reset per request).
//
// build (Nano):
//   nvcc -O3 -gencode arch=compute_53,code=sm_53 --fmad=false \
//        -Xcompiler -fopenmp,-ffp-contract=off -o gemma3q gemma3_sm53.cu -lgomp
// usage:
//   gemma3q model.gguf N id id ...          (greedy CLI, ids on stdout)
//   E_SERVE=1 gemma3q model.gguf            (resident protocol on stdin/stdout)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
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
static float f16f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) { if (!m) return bitsf(s); return bitsf(fbits(ldexpf((float)m, -24)) | s); }
    if (e == 31) return bitsf(s | 0x7f800000u | (m << 13));
    return bitsf(s | ((e + 112) << 23) | (m << 13));
}
__device__ __forceinline__ float d_f16f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) { if (!m) return __uint_as_float(s); return __uint_as_float(__float_as_uint(ldexpf((float)m, -24)) | s); }
    if (e == 31) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112) << 23) | (m << 13));
}
__device__ __forceinline__ uint16_t d_ff16(float ff) {
    const uint32_t f32infty = 255u << 23, f16max = (127u + 16) << 23;
    const uint32_t denorm_magic = ((127u - 15) + (23 - 10) + 1) << 23;
    uint32_t f = __float_as_uint(ff), sign = f & 0x80000000u;
    uint16_t o; f ^= sign;
    if (f >= f16max) o = (f > f32infty) ? 0x7e00 : 0x7c00;
    else if (f < (113u << 23)) { float t = __uint_as_float(f) + __uint_as_float(denorm_magic); o = (uint16_t)(__float_as_uint(t) - denorm_magic); }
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
    p += 8; nti = rd64(&p); nkv = rd64(&p);
    kvs = (KV *)calloc(nkv, sizeof(KV)); tis = (TI *)calloc(nti, sizeof(TI));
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
#define NTM 8
typedef struct { int K, N, wt; size_t wo; } DT; /* wt 2=Q4_0 3=Q8_0; wo padded byte offset */
typedef struct {
    int full;
    float *in_norm, *post_attn_norm, *pre_ffn_norm, *post_ffn_norm, *q_norm, *k_norm;
    DT q, k, v, o, gate, up, down;
} Layer;
static int NL, E, FF, NH, NKV, HD = 256, CTX = 1024, SW = 512, NROT, VOCAB;
static float EPS, ROPE_BASE, ROPE_LOCAL, EMB_SCALE, ATTN_SCALE;
static Layer *Ls;
static DT tok_dt;
static const TI *tok_t;
static float *d_out_norm;
static float *h_inv_loc, *h_inv_glob, *h_cos_loc, *h_sin_loc, *h_cos_glob, *h_sin_glob;
static float *d_cos_loc, *d_sin_loc, *d_cos_glob, *d_sin_glob;
static float **d_kcf, **d_vcf; /* per layer f32 K/V caches [CTX][HD] */
static uint8_t *d_wbuf; static size_t wbuf_total;
struct Reg { DT *d; const TI *t; };
static struct Reg regs[512]; static int nreg;
static float *d_f32v; static size_t f32_total; static const TI *f32_reg[512]; static float *f32_ptr[512]; static int nf32;
static int wt_any8 = 0;

static float *f32d(const char *n) {
    const TI *t = tget(n, 1);
    if (t->type != T_F32) { fprintf(stderr, "%s: type %u want F32\n", n, t->type); exit(1); }
    size_t c = 1; for (int j = 0; j < 4; j++) c *= (size_t)t->ne[j];
    float *d; CK(cudaMalloc(&d, c * 4)); CK(cudaMemcpy(d, t->d, c * 4, cudaMemcpyHostToDevice));
    return d;
}
static void dt_reg(DT *d, const char *name) {
    const TI *t = tget(name, 1);
    if (t->type != T_Q4 && t->type != T_Q8) { fprintf(stderr, "%s: type %u want Q4_0/Q8_0\n", name, t->type); exit(1); }
    d->K = (int)t->ne[0]; d->N = (int)t->ne[1];
    d->wt = t->type == T_Q8 ? 3 : 2;
    const int rb = d->K / 32 * (d->wt == 3 ? 36 : 20);
    d->wo = (wbuf_total + 15) & ~(size_t)15;
    wbuf_total = d->wo + (size_t)d->N * rb;
    if (d->wt == 3) wt_any8 = 1;
    if (nreg < 512) { regs[nreg].d = d; regs[nreg].t = t; nreg++; }
}
static void build_rope_host(void) {
    const int half = HD / 2;
    h_inv_loc = (float *)malloc(sizeof(float) * half); h_inv_glob = (float *)malloc(sizeof(float) * half);
    for (int i = 0; i < half; i++) {
        h_inv_loc[i] = powf(ROPE_LOCAL, -2.0f * (float)i / (float)HD);
        h_inv_glob[i] = powf(ROPE_BASE, -2.0f * (float)i / (float)HD);
    }
    h_cos_loc = (float *)malloc(sizeof(float) * CTX * half); h_sin_loc = (float *)malloc(sizeof(float) * CTX * half);
    h_cos_glob = (float *)malloc(sizeof(float) * CTX * half); h_sin_glob = (float *)malloc(sizeof(float) * CTX * half);
    for (int p = 0; p < CTX; p++)
        for (int i = 0; i < half; i++) {
            const float tl = (float)p * h_inv_loc[i], tg = (float)p * h_inv_glob[i];
            h_cos_loc[(size_t)p * half + i] = gm_cosf(tl); h_sin_loc[(size_t)p * half + i] = gm_sinf(tl);
            h_cos_glob[(size_t)p * half + i] = gm_cosf(tg); h_sin_glob[(size_t)p * half + i] = gm_sinf(tg);
        }
    const size_t nb = sizeof(float) * CTX * half;
    CK(cudaMalloc(&d_cos_loc, nb)); CK(cudaMalloc(&d_sin_loc, nb));
    CK(cudaMalloc(&d_cos_glob, nb)); CK(cudaMalloc(&d_sin_glob, nb));
    CK(cudaMemcpy(d_cos_loc, h_cos_loc, nb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_sin_loc, h_sin_loc, nb, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cos_glob, h_cos_glob, nb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_sin_glob, h_sin_glob, nb, cudaMemcpyHostToDevice));
}
static const size_t *f32_slots[512]; static int nf32_slots;
static char f32_names[128][64];
static void f32_reg_new(const char *name) {
    /* allocate slots first, fill after malloc */
    snprintf(f32_names[nf32_slots], 64, "%s", name);
    f32_slots[nf32_slots] = NULL;
    nf32_slots++;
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
    VOCAB = (int)kv_int("gemma3.vocab_size", 262144);
    if (NL != 18 || E != 640 || FF != 2048 || NH != 4 || NKV != 1 || HD != 256 || NROT != 256 || VOCAB != 262144) {
        fprintf(stderr, "unsupported gemma3 config L=%d E=%d FF=%d H=%d/%d HD=%d NROT=%d V=%d\n", NL, E, FF, NH, NKV, HD, NROT, VOCAB);
        exit(1);
    }
    tok_t = tget("token_embd.weight", 1);
    if (tok_t->type != T_Q4 && tok_t->type != T_Q8) { fprintf(stderr, "token_embd: bad type\n"); exit(1); }
    dt_reg(&tok_dt, "token_embd.weight");
    Ls = (Layer *)calloc(NL, sizeof(Layer));
    int fi = 0;
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        L->full = ((l + 1) % 6) == 0;
        if (L->full) fi++;
#define N_(s) (snprintf(a, sizeof a, "blk.%d." s, l), a)
        f32_reg_new(N_("attn_norm.weight")); f32_reg_new(N_("post_attn_norm.weight"));
        f32_reg_new(N_("pre_ffn_norm.weight")); f32_reg_new(N_("post_ffn_norm.weight"));
        f32_reg_new(N_("attn_q_norm.weight")); f32_reg_new(N_("attn_k_norm.weight"));
        dt_reg(&L->q, N_("attn_q.weight")); dt_reg(&L->k, N_("attn_k.weight"));
        dt_reg(&L->v, N_("attn_v.weight")); dt_reg(&L->o, N_("attn_output.weight"));
        dt_reg(&L->gate, N_("ffn_gate.weight")); dt_reg(&L->up, N_("ffn_up.weight")); dt_reg(&L->down, N_("ffn_down.weight"));
#undef N_
    }
    f32_reg_new("output_norm.weight");
    (void)fi;
    /* allocate f32 vectors */
    size_t tot = 0;
    for (int i = 0; i < nf32_slots; i++) tot += 1024;
    CK(cudaMalloc(&d_f32v, tot * 4));
    memset(f32_ptr, 0, sizeof f32_ptr);
    for (int i = 0; i < nf32_slots; i++) {
        const TI *t = tget(f32_names[i], 1);
        if (t->type != T_F32) { fprintf(stderr, "%s: type %u want F32\n", f32_names[i], t->type); exit(1); }
        size_t c = 1; for (int j = 0; j < 4; j++) c *= (size_t)t->ne[j];
        float *d = d_f32v + i * 1024;
        CK(cudaMemcpy(d, t->d, c * 4, cudaMemcpyHostToDevice));
        f32_ptr[i] = d;
    }
    /* map layer f32 pointers (same registration order) */
    int k = 0;
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        L->in_norm = f32_ptr[k++]; L->post_attn_norm = f32_ptr[k++];
        L->pre_ffn_norm = f32_ptr[k++]; L->post_ffn_norm = f32_ptr[k++];
        L->q_norm = f32_ptr[k++]; L->k_norm = f32_ptr[k++];
    }
    d_out_norm = f32_ptr[k++];
    CK(cudaMalloc(&d_wbuf, wbuf_total + 4096));
}

static void fill_weights(void) {
    /* repack all registered Q4_0/Q8_0 tensors into padded uint32-aligned device blocks */
    const int CHUNK = 2048;
    uint8_t *pack = NULL; size_t packsz = 0;
    const double t0 = omp_get_wtime();
    for (int ri = 0; ri < nreg; ri++) {
        DT *d = regs[ri].d; const TI *t = regs[ri].t;
        const int is8 = d->wt == 3;
        const size_t srb = (size_t)(d->K / 32) * (is8 ? Q8_BYTES : Q4_BYTES);
        const size_t drb = (size_t)(d->K / 32) * (is8 ? 36 : 20);
        const int nb = d->K / 32;
        if (packsz < (size_t)CHUNK * drb) { free(pack); packsz = (size_t)CHUNK * drb; pack = (uint8_t *)malloc(packsz); }
        for (int r0 = 0; r0 < d->N; r0 += CHUNK) {
            const int nr = d->N - r0 < CHUNK ? d->N - r0 : CHUNK;
            const uint8_t *srcp = t->d + (size_t)r0 * srb;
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
            CK(cudaMemcpy(d_wbuf + d->wo + (size_t)r0 * drb, pack, (size_t)nr * drb, cudaMemcpyHostToDevice));
        }
        uintptr_t a = (uintptr_t)t->d & ~(uintptr_t)4095, e = (uintptr_t)(t->d + (size_t)d->N * srb) & ~(uintptr_t)4095;
        if (t != tok_t && e > a) madvise((void *)a, e - a, MADV_DONTNEED);
    }
    free(pack);
    fprintf(stderr, "gemma3: weights %.1f MB padded on the GPU (%s), fill %.2f s\n", wbuf_total / 1048576.0,
            wt_any8 ? "Q4_0/Q8_0 per tensor" : "Q4_0", omp_get_wtime() - t0);
}

/* ---------------- kernels ---------------- */
__global__ void __launch_bounds__(32) k_q8qnt(const float *xf, uint8_t *q8, int n, int stride, int istride) {
    const int lane = threadIdx.x & 31, blk = blockIdx.x % (n / 32), tok = blockIdx.x / (n / 32);
    const float *v = xf + (size_t)tok * istride + blk * 32;
    float am = fabsf(v[lane]);
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_down_sync(FULL, am, o));
    am = __shfl_sync(FULL, am, 0);
    const float d = am / 127.0f;
    const float id = am != 0.0f ? 127.0f / am : 0.0f;
    uint8_t *out = q8 + (size_t)tok * stride + blk * 36;
    const uint16_t hb = d_ff16(d);
    out[32] = (uint8_t)(hb & 255u); out[33] = (uint8_t)(hb >> 8);
    out[lane] = (uint8_t)(int8_t)rintf(v[lane] * id);
}
__global__ void __launch_bounds__(256) k_g3norm(const float *x, const float *w, float *y, int n, float eps, int xs, int ys) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ double sh[256];
    double s = 0.0;
    for (int i = tid; i < n; i += 256) { const double v = x[(size_t)t * xs + i]; s += v * v; }
    sh[tid] = s; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float sc = 1.0f / sqrtf((float)(sh[0] / n) + eps);
    for (int i = tid; i < n; i += 256) y[(size_t)t * ys + i] = (x[(size_t)t * xs + i] * sc) * (1.0f + w[i]);
}
__global__ void __launch_bounds__(256) k_g3_headnorm_rope(const float *raw, const float *w, const float *cos_t, const float *sin_t,
                                                          const int *posp, float *out, int nheads, int raw_stride, int out_stride, float eps) {
    const int head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, base = *posp + t;
    const int half = 128;
    const float *x = raw + (size_t)t * raw_stride + head * 256;
    __shared__ double sh[256];
    __shared__ float tmp[256];
    const double v = x[tid];
    sh[tid] = v * v; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid + o]; __syncthreads(); }
    const float sc = 1.0f / sqrtf((float)(sh[0] / 256.0f) + eps);
    tmp[tid] = (x[tid] * sc) * (1.0f + w[tid]);
    __syncthreads();
    float *o = out + (size_t)t * out_stride + head * 256;
    if (tid < half) {
        const float a = tmp[tid], b = tmp[tid + half];
        const float c = cos_t[(size_t)base * half + tid], s = sin_t[(size_t)base * half + tid];
        o[tid] = a * c - b * s;
        o[tid + half] = b * c + a * s;
    }
}
__global__ void __launch_bounds__(256) k_store_kv(const float *kn, const float *v, float *kc, float *vc, const int *posp, int nt) {
    const int t = blockIdx.x, d = threadIdx.x, p = *posp + t;
    kc[(size_t)p * 256 + d] = kn[(size_t)t * 256 + d];
    vc[(size_t)p * 256 + d] = v[(size_t)t * 256 + d];
}
template <int SLIDING>
__global__ void __launch_bounds__(256) k_g3_fa(const float *q, const float *kc, const float *vc, const int *posp,
                                               float *att, int nt, int nheads, int sw, float ascale) {
    const int head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int pos = *posp + t;
    const int lo = SLIDING ? (pos - sw + 1 > 0 ? pos - sw + 1 : 0) : 0;
    const float *qp = q + ((size_t)t * nheads + head) * 256;
    float qv[8]; for (int j = 0; j < 8; j++) qv[j] = qp[lane * 8 + j];
    float maxv = -INFINITY, sumv = 0.0f, acc[8] = {0,0,0,0,0,0,0,0};
    for (int p = lo + warp; p <= pos; p += 8) {
        const float *kp = kc + (size_t)p * 256;
        float dot = 0.0f;
        for (int j = 0; j < 8; j++) dot = fmaf(qv[j], kp[lane * 8 + j], dot);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(FULL, dot, o);
        dot = __shfl_sync(FULL, dot, 0) * ascale;
        float w;
        if (dot > maxv) {
            const float corr = (maxv == -INFINITY) ? 0.0f : expf(maxv - dot);
            sumv = sumv * corr + 1.0f;
            for (int j = 0; j < 8; j++) acc[j] *= corr;
            maxv = dot; w = 1.0f;
        } else { w = expf(dot - maxv); sumv += w; }
        const float *vp = vc + (size_t)p * 256;
        for (int j = 0; j < 8; j++) acc[j] = fmaf(vp[lane * 8 + j], w, acc[j]);
    }
    __shared__ float smax[8], ssum[8], sacc[8][256];
    if (lane == 0) { smax[warp] = maxv; ssum[warp] = sumv; }
    for (int j = 0; j < 8; j++) sacc[warp][lane * 8 + j] = acc[j];
    __syncthreads();
    const int d = tid;
    float gmax = -INFINITY;
    for (int w = 0; w < 8; w++) gmax = fmaxf(gmax, smax[w]);
    float gsum = 0.0f;
    for (int w = 0; w < 8; w++) { const float sc = (smax[w] == -INFINITY) ? 0.0f : expf(smax[w] - gmax); gsum += ssum[w] * sc; }
    float out = 0.0f;
    for (int w = 0; w < 8; w++) { const float sc = (smax[w] == -INFINITY) ? 0.0f : expf(smax[w] - gmax); out += sc * sacc[w][d]; }
    att[((size_t)t * nheads + head) * 256 + d] = gsum > 0.0f ? out / gsum : 0.0f;
}
__global__ void k_gelu_mul(const float *gate, const float *up, float *out, int n, int nt, int stride) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nt * n; idx += gridDim.x * blockDim.x) {
        const int t = idx / n, i = idx % n;
        const float x = gate[(size_t)t * stride + i];
        const float k = 0.7978845608028654f;
        const float z = k * fmaf(0.044715f, x * x * x, x);
        const float e = expf(-2.0f * fabsf(z));
        const float th = (1.0f - e) / (1.0f + e);
        const float g = 0.5f * x * (1.0f + copysignf(th, z));
        out[idx] = g * up[(size_t)t * stride + i];
    }
}
__global__ void k_add_inplace(float *x, const float *y, int n, int nt) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nt * n; idx += gridDim.x * blockDim.x) x[idx] += y[idx];
}
template <int NT>
__global__ void __launch_bounds__(128) k_q4g(const uint8_t *__restrict__ w, const uint8_t *__restrict__ q8,
                                             int K, int N, float *y, int ys, int resid, int nt, int q8stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    const int nb = K / 32, rb = nb * 20;
    const uint8_t *row = w + (size_t)r * rb;
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        const uint32_t *b32 = (const uint32_t *)(row + blk * 20);
        uint16_t dh2; memcpy(&dh2, row + blk * 20 + 16, 2);
        const float dw = d_f16f(dh2);
        const uint32_t cw0 = b32[0], cw1 = b32[1], cw2 = b32[2], cw3 = b32[3];
        for (int t = 0; t < NT; t++) {
            if (t >= nt) break;
            const uint8_t *qb = q8 + (size_t)t * q8stride + blk * 36;
            uint16_t qh2; memcpy(&qh2, qb + 32, 2);
            const float dx = d_f16f(qh2);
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
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    const int nb = K / 32, rb = nb * 36;
    const uint8_t *row = w + (size_t)r * rb;
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        const uint32_t *cw = (const uint32_t *)(row + blk * 36);
        uint16_t dh2; memcpy(&dh2, row + blk * 36 + 32, 2);
        const float dw = d_f16f(dh2);
        const uint32_t c0 = cw[0], c1 = cw[1], c2 = cw[2], c3 = cw[3], c4 = cw[4], c5 = cw[5], c6 = cw[6], c7 = cw[7];
        for (int t = 0; t < NT; t++) {
            if (t >= nt) break;
            const uint8_t *qb = q8 + (size_t)t * q8stride + blk * 36;
            uint16_t qh2; memcpy(&qh2, qb + 32, 2);
            const float dx = d_f16f(qh2);
            const uint32_t *aw = (const uint32_t *)qb;
            const uint32_t cs[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
            int s = 0;
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                const uint32_t c = cs[u], a = aw[u];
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

/* ---------------- host forward ---------------- */
static float *d_x, *d_xn, *d_qraw, *d_q, *d_kraw, *d_kn, *d_v, *d_att, *d_o, *d_ffg, *d_ffu, *d_ff, *d_logits;
static uint8_t *d_q8; static int q8_stride;
static int *d_pos, *d_pi, *d_out;
static float *d_pv;
static cudaStream_t st;
static cudaEvent_t evx_f[2];
static int *hpos_pin;
static int BIGQ8;

static void gemv_dt(const DT *d, int nt, float *y, int ys) {
    const dim3 gr((d->N + 3) / 4);
    if (d->wt == 3) {
        if (nt == 1) k_q8g<1><<<gr, 128, 0, st>>>(d_wbuf + d->wo, d_q8, d->K, d->N, y, ys, 0, nt, q8_stride);
        else k_q8g<NTM><<<gr, 128, 0, st>>>(d_wbuf + d->wo, d_q8, d->K, d->N, y, ys, 0, nt, q8_stride);
    } else {
        if (nt == 1) k_q4g<1><<<gr, 128, 0, st>>>(d_wbuf + d->wo, d_q8, d->K, d->N, y, ys, 0, nt, q8_stride);
        else k_q4g<NTM><<<gr, 128, 0, st>>>(d_wbuf + d->wo, d_q8, d->K, d->N, y, ys, 0, nt, q8_stride);
    }
}
static void quant(const float *src, int n, int nt, int istride) {
    k_q8qnt<<<nt * (n / 32), 32, 0, st>>>(src, d_q8, n, q8_stride, istride);
}
static void enqueue(int nt, int want) {
    const int NHD = NH * HD;
    static int dbg = -1; if (dbg < 0) dbg = getenv("G3DBG") ? 1 : 0;
    for (int l = 0; l < NL; l++) {
        Layer *L = &Ls[l];
        const float *cl = L->full ? d_cos_glob : d_cos_loc, *sl = L->full ? d_sin_glob : d_sin_loc;
        k_g3norm<<<nt, 256, 0, st>>>(d_x, L->in_norm, d_xn, E, EPS, E, E);
        if (dbg && l==0) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_x, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU EMB"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); CK(cudaMemcpy(hv, d_xn, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU N0"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); }
        quant(d_xn, E, nt, E);
        if (dbg && l==0 && getenv("G3DUMP")) { CK(cudaStreamSynchronize(st)); float *hh=(float*)malloc(640*4); CK(cudaMemcpy(hh,d_xn,640*4,cudaMemcpyDeviceToHost)); FILE*fp=fopen("/tmp/gpu_n0.bin","wb"); fwrite(hh,4,640,fp); fclose(fp); free(hh); uint8_t*qq=(uint8_t*)malloc(E/32*36); CK(cudaMemcpy(qq,d_q8,E/32*36,cudaMemcpyDeviceToHost)); fp=fopen("/tmp/gpu_q8.bin","wb"); fwrite(qq,1,E/32*36,fp); fclose(fp); free(qq); }
        gemv_dt(&L->q, nt, d_qraw, NHD);
        if (dbg && l==0) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_qraw, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU Q"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); if(getenv("G3DUMP")){ float *qq=(float*)malloc(NHD*4); CK(cudaMemcpy(qq,d_qraw,NHD*4,cudaMemcpyDeviceToHost)); FILE*fp=fopen("/tmp/gpu_qraw.bin","wb"); fwrite(qq,4,NHD,fp); fclose(fp); free(qq);} }
        gemv_dt(&L->k, nt, d_kraw, HD);
        gemv_dt(&L->v, nt, d_v, HD);
        if (dbg && l==0) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_v, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU V"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); }
        k_g3_headnorm_rope<<<dim3(NH, nt), 256, 0, st>>>(d_qraw, L->q_norm, cl, sl, d_pos, d_q, NH, NHD, NHD, EPS);
        k_g3_headnorm_rope<<<dim3(1, nt), 256, 0, st>>>(d_kraw, L->k_norm, cl, sl, d_pos, d_kn, 1, HD, HD, EPS);
        k_store_kv<<<nt, 256, 0, st>>>(d_kn, d_v, d_kcf[l], d_vcf[l], d_pos, nt);
        if (L->full) k_g3_fa<0><<<dim3(NH, nt), 256, 0, st>>>(d_q, d_kcf[l], d_vcf[l], d_pos, d_att, nt, NH, SW, ATTN_SCALE);
        else k_g3_fa<1><<<dim3(NH, nt), 256, 0, st>>>(d_q, d_kcf[l], d_vcf[l], d_pos, d_att, nt, NH, SW, ATTN_SCALE);
        if (dbg && l==0) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_att, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU ATT"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); }
        quant(d_att, NHD, nt, NHD);
        gemv_dt(&L->o, nt, d_o, E);
        if (dbg && l==0) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_o, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU O"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); }
        k_g3norm<<<nt, 256, 0, st>>>(d_o, L->post_attn_norm, d_xn, E, EPS, E, E);
        k_add_inplace<<<(nt * E + 255) / 256, 256, 0, st>>>(d_x, d_xn, E, nt);
        k_g3norm<<<nt, 256, 0, st>>>(d_x, L->pre_ffn_norm, d_xn, E, EPS, E, E);
        quant(d_xn, E, nt, E);
        gemv_dt(&L->gate, nt, d_ffg, FF);
        gemv_dt(&L->up, nt, d_ffu, FF);
        k_gelu_mul<<<(nt * FF + 255) / 256, 256, 0, st>>>(d_ffg, d_ffu, d_ff, FF, nt, FF);
        if (dbg && l==0) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_ff, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU FFA"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); }
        quant(d_ff, FF, nt, FF);
        gemv_dt(&L->down, nt, d_o, E);
        if (dbg && l==0) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_o, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU D"); for(int i=0;i<4;i++) fprintf(stderr," %.5f",hv[i]); fprintf(stderr,"\n"); }
        k_g3norm<<<nt, 256, 0, st>>>(d_o, L->post_ffn_norm, d_xn, E, EPS, E, E);
        k_add_inplace<<<(nt * E + 255) / 256, 256, 0, st>>>(d_x, d_xn, E, nt);
        if (dbg) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_x, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU L%d", l); for (int i=0;i<4;i++) fprintf(stderr, " %.5f", hv[i]); fprintf(stderr, "\n"); }
    }
    if (!want) return;
    const float *last = d_x + (size_t)(nt - 1) * E;
    k_g3norm<<<1, 256, 0, st>>>(last, d_out_norm, d_xn, E, EPS, E, E);
    quant(d_xn, E, 1, E);
    gemv_dt(&tok_dt, 1, d_logits, VOCAB);
    if (dbg) { float hv[4]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hv, d_xn, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU NF"); for (int i=0;i<4;i++) fprintf(stderr, " %.5f", hv[i]); fprintf(stderr, "\n"); CK(cudaMemcpy(hv, d_logits, 16, cudaMemcpyDeviceToHost)); fprintf(stderr, "GPU LG"); for (int i=0;i<4;i++) fprintf(stderr, " %.5f", hv[i]); fprintf(stderr, "\n"); }
    k_argmax1<<<dim3(64, 1), 1024, 0, st>>>(d_logits, VOCAB, d_pv, d_pi);
    k_argmax2<<<1, 32, 0, st>>>(d_pv, d_pi, 64, d_out);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static cudaGraphExec_t gx[NTM + 1][2];
static int use_graph = 1;
static void run(int nt, int want) {
    if (!use_graph) { enqueue(nt, want); return; }
    cudaGraphExec_t *e = &gx[nt][want];
    if (!*e) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        enqueue(nt, want);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(e, g, NULL, NULL, 0));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaGraphLaunch(*e, st));
}

/* host embedding: dequant token_embd row * sqrt(hidden) into staged float[E] */
static void embed_host(int id, float *x) {
    if (tok_t->type == T_Q8) {
        const int nb = E / 32;
        const uint8_t *row = tok_t->d + (size_t)id * nb * Q8_BYTES;
        for (int i = 0; i < nb; i++) {
            const uint8_t *b = row + Q8_BYTES * i;
            uint16_t dh; memcpy(&dh, b, 2);
            const float d = f16f(dh);
            for (int j = 0; j < 32; j++) x[32 * i + j] = (float)(int8_t)b[2 + j] * d;
        }
    } else {
        const int nb = E / 32;
        const uint8_t *row = tok_t->d + (size_t)id * nb * Q4_BYTES;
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

static int prefill_ids_cli(int *ids, int np, float *hx) {
    int pos = 0, ch = 0;
    for (int i = 0; i < np;) {
        const int nt = np - i < NTM ? np - i : NTM;
        float *hb = hx + (size_t)E * NTM * (ch & 1);
        if (ch >= 2) CK(cudaEventSynchronize(evx_f[ch & 1]));
        for (int t = 0; t < nt; t++) embed_host(ids[i + t], hb + (size_t)E * t);
        CK(cudaMemcpyAsync(d_x, hb, 4 * (size_t)E * nt, cudaMemcpyHostToDevice, st));
        hpos_pin[ch & 1] = pos;
        CK(cudaMemcpyAsync(d_pos, hpos_pin + (ch & 1), 4, cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(evx_f[ch & 1], st));
        i += nt; pos += nt; ch++;
        run(nt, i == np ? 1 : 0);
    }
    CK(cudaStreamSynchronize(st));
    return pos;
}
static int prefill_seg_from_ids(char **argv, int off, int np, float *hx, int final_want, int max_pref) {
    int *ids = (int *)malloc(sizeof(int) * np);
    for (int i = 0; i < np; i++) ids[i] = atoi(argv[off + i]);
    int pos = 0, ch = 0;
    for (int i = 0; i < np;) {
        const int nt = np - i < NTM ? np - i : NTM;
        float *hb = hx + (size_t)E * NTM * (ch & 1);
        if (ch >= 2) CK(cudaEventSynchronize(evx_f[ch & 1]));
        for (int t = 0; t < nt; t++) embed_host(ids[i + t], hb + (size_t)E * t);
        CK(cudaMemcpyAsync(d_x, hb, 4 * (size_t)E * nt, cudaMemcpyHostToDevice, st));
        hpos_pin[ch & 1] = pos;
        CK(cudaMemcpyAsync(d_pos, hpos_pin + (ch & 1), 4, cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(evx_f[ch & 1], st));
        i += nt; pos += nt; ch++;
        const int want = final_want && (i == np);
        run(nt, want);
    }
    CK(cudaStreamSynchronize(st));
    free(ids);
    return pos;
}
/* ---------------- prefix cache / serve ----------------
   Two snapshot slots: slot 0 (long) = latest captured prefix, slot 1
   (short) = shortest captured prefix.  A single-slot cache thrashes when
   a coincidental consecutive-pair prefix (e.g. 715 tok for two English
   prompts) overwrites the universal template prefix (713 tok): the next
   prompts then miss entirely.  Lookup tries long first, then short. */
static int *cache_ids[2] = {NULL, NULL}; static int cache_len[2] = {0, 0};
static uint8_t *snapbuf[2] = {NULL, NULL}; static size_t snapbytes[2] = {0, 0};
static int *prev_ids = NULL; static int prev_n = 0;

static void snap_capture(int slot, int len) {
    const size_t per = (size_t)len * HD * 4;
    const size_t need = (size_t)NL * 2 * per;
    if (snapbytes[slot] < need) { free(snapbuf[slot]); snapbuf[slot] = (uint8_t *)malloc(need); snapbytes[slot] = need; }
    uint8_t *p = snapbuf[slot];
    for (int l = 0; l < NL; l++) {
        CK(cudaMemcpy(p, d_kcf[l], per, cudaMemcpyDeviceToHost)); p += per;
        CK(cudaMemcpy(p, d_vcf[l], per, cudaMemcpyDeviceToHost)); p += per;
    }
}
static void snap_restore(int slot, int len) {
    const size_t per = (size_t)len * HD * 4;
    const uint8_t *p = snapbuf[slot];
    for (int l = 0; l < NL; l++) {
        CK(cudaMemcpy(d_kcf[l], p, per, cudaMemcpyHostToDevice)); p += per;
        CK(cudaMemcpy(d_vcf[l], p, per, cudaMemcpyHostToDevice)); p += per;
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
    /* zero the whole KV cache so a no-cache request never attends (even
       incidentally, e.g. a sliding-window layer reading stale positions
       from a previous, longer prompt) to a previous request's entries */
    const size_t b = (size_t)CTX * HD * 4;
    for (int l = 0; l < NL; l++) {
        CK(cudaMemsetAsync(d_kcf[l], 0, b, st));
        CK(cudaMemsetAsync(d_vcf[l], 0, b, st));
    }
    CK(cudaStreamSynchronize(st));
}

static int prefill_seg(const int *ids, int from, int to, int final_want, int pos_start,
                       float *hx, int *hpos_dev_dummy, int max_pref) {
    (void)hpos_dev_dummy;
    int pos = pos_start, ch = 0;
    for (int i = from; i < to;) {
        const int nt = to - i < NTM ? to - i : NTM;
        float *hb = hx + (size_t)E * NTM * (ch & 1);
        if (ch >= 2) CK(cudaEventSynchronize(evx_f[ch & 1]));
        for (int t = 0; t < nt; t++) embed_host(ids[i + t], hb + (size_t)E * t);
        CK(cudaMemcpyAsync(d_x, hb, 4 * (size_t)E * nt, cudaMemcpyHostToDevice, st));
        hpos_pin[ch & 1] = pos;
        CK(cudaMemcpyAsync(d_pos, hpos_pin + (ch & 1), 4, cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(evx_f[ch & 1], st));
        i += nt; pos += nt; ch++;
        const int want = final_want && (i == to && to == max_pref) ? 1 : 0;
        run(nt, want);
    }
    if (final_want) CK(cudaStreamSynchronize(st));
    return pos;
}

static void serve_loop(void) {
    char *line = NULL; size_t cap = 0; ssize_t n;
    float *hx; CK(cudaMallocHost(&hx, sizeof(float) * E * NTM * 2));
    int *hout; CK(cudaMallocHost(&hout, 4));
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
        if (max_new < 1) max_new = 1;
        if (max_new > 1024) max_new = 1024;
        /* longest common prefix with previous prompt */
        int lcp = 0;
        while (lcp < np && lcp < prev_n && ids[lcp] == prev_ids[lcp]) lcp++;
        int slot = -1;
        for (int s = 0; s < 2; s++)
            if (slot < 0 && cache_len[s] > 0 && cache_len[s] <= np && memcmp(ids, cache_ids[s], sizeof(int) * cache_len[s]) == 0) slot = s;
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
        if (target > pos) { pos = prefill_seg(ids, pos, target, 0, pos, hx, NULL, np); CK(cudaStreamSynchronize(st)); cache_capture(ids, target); }
        pos = prefill_seg(ids, pos, np, 1, pos, hx, NULL, np);
        CK(cudaMemcpyAsync(hout, d_out, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double t1 = now();
        int out_ids[1024]; int gout = 0; int cur = *hout;
        double t2 = t1;
        for (int s = 0; s < max_new; s++) {
            out_ids[gout++] = cur;
            int stop = 0; for (int i = 0; i < nstop && i < 8; i++) if (cur == stops[i]) stop = 1;
            if (stop || s + 1 >= max_new) break;
            embed_host(cur, hx);
            CK(cudaMemcpyAsync(d_x, hx, 4 * (size_t)E, cudaMemcpyHostToDevice, st));
            hpos_pin[0] = pos;
            CK(cudaMemcpyAsync(d_pos, hpos_pin, 4, cudaMemcpyHostToDevice, st));
            pos++;
            run(1, 1);
            CK(cudaMemcpyAsync(hout, d_out, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            cur = *hout;
            t2 = now();
        }
        fprintf(stdout, "OK %d %.3f %.3f %d %d", gout, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, use_cache ? 1 : 0, np - start);
        for (int i = 0; i < gout; i++) fprintf(stdout, " %d", out_ids[i]);
        fprintf(stdout, "\n"); fflush(stdout);
        free(prev_ids); prev_ids = (int *)malloc(sizeof(int) * np); memcpy(prev_ids, ids, sizeof(int) * np); prev_n = np;
    }
    free(line); free(ids);
    for (int s = 0; s < 2; s++) { free(cache_ids[s]); free(snapbuf[s]); }
    free(prev_ids);
}

int main(int argc, char **argv) {
    const double tstart = now();
    const int serve = getenv("E_SERVE") ? atoi(getenv("E_SERVE")) : 0;
    if (argc < (serve ? 2 : 4)) { fprintf(stderr, "usage: %s model.gguf N id id ... (or E_SERVE=1 model.gguf)\n", argv[0]); return 1; }
    if (getenv("E_CTX")) CTX = atoi(getenv("E_CTX"));
    if (getenv("E_GRAPH")) use_graph = atoi(getenv("E_GRAPH"));
    gguf_open(argv[1]);
    load();
    build_rope_host();
    d_kcf = (float **)calloc(NL, sizeof(float *)); d_vcf = (float **)calloc(NL, sizeof(float *));
    size_t stbytes = 0;
    for (int l = 0; l < NL; l++) {
        const size_t b = (size_t)CTX * HD * 4;
        CK(cudaMalloc(&d_kcf[l], b)); CK(cudaMalloc(&d_vcf[l], b));
        CK(cudaMemset(d_kcf[l], 0, b)); CK(cudaMemset(d_vcf[l], 0, b)); stbytes += 2 * b;
    }
    fprintf(stderr, "gemma3: state %.1f MB (f32 K/V at ctx %d)\n", stbytes / 1048576.0, CTX);
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int NHD = NH * HD;
    int kmax = E; if (FF > kmax) kmax = FF; if (NHD > kmax) kmax = NHD;
    BIGQ8 = kmax; q8_stride = kmax / 32 * 36;
    CK(cudaMalloc(&d_x, 4 * (size_t)NTM * E)); CK(cudaMalloc(&d_xn, 4 * (size_t)NTM * E));
    CK(cudaMalloc(&d_qraw, 4 * (size_t)NTM * NHD)); CK(cudaMalloc(&d_q, 4 * (size_t)NTM * NHD));
    CK(cudaMalloc(&d_kraw, 4 * (size_t)NTM * HD)); CK(cudaMalloc(&d_kn, 4 * (size_t)NTM * HD));
    CK(cudaMalloc(&d_v, 4 * (size_t)NTM * HD)); CK(cudaMalloc(&d_att, 4 * (size_t)NTM * NHD));
    CK(cudaMalloc(&d_o, 4 * (size_t)NTM * E));
    CK(cudaMalloc(&d_ffg, 4 * (size_t)NTM * FF)); CK(cudaMalloc(&d_ffu, 4 * (size_t)NTM * FF)); CK(cudaMalloc(&d_ff, 4 * (size_t)NTM * FF));
    CK(cudaMalloc(&d_q8, (size_t)NTM * q8_stride));
    CK(cudaMalloc(&d_logits, 4 * (size_t)VOCAB));
    CK(cudaMalloc(&d_pv, 4 * 64)); CK(cudaMalloc(&d_pi, 4 * 64)); CK(cudaMalloc(&d_out, 4));
    CK(cudaMalloc(&d_pos, 4));
    CK(cudaMallocHost(&hpos_pin, 8));
    for (int k = 0; k < 2; k++) CK(cudaEventCreateWithFlags(&evx_f[k], cudaEventDisableTiming));
    fill_weights();
    fprintf(stderr, "gemma3: load %.3f s\n", now() - tstart);
    if (serve) { serve_loop(); return 0; }
    int N = atoi(argv[2]); const int np = argc - 3;
    if (np + N > CTX) { fprintf(stderr, "prompt + generation exceeds ctx %d\n", CTX); return 1; }
    const char *stopenv = getenv("E_STOP");
    const int stop = stopenv ? atoi(stopenv) : 1;
    float *hx; CK(cudaMallocHost(&hx, sizeof(float) * E * NTM * 2));
    int *hout; CK(cudaMallocHost(&hout, 4));
    const double t0 = now();
    const int pos_end = prefill_seg_from_ids(argv, 3, np, hx, 1, np);
    (void)pos_end;
    CK(cudaMemcpyAsync(hout, d_out, 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    const double t1 = now();
    int cur = *hout; int pos = np; double t2 = t1; int printed = 0;
    for (int s = 0; s < N; s++) {
        printf("%d\n", cur); fflush(stdout); printed++;
        if (stop && cur == 1) break;
        if (s + 1 < N) {
            embed_host(cur, hx);
            CK(cudaMemcpyAsync(d_x, hx, 4 * (size_t)E, cudaMemcpyHostToDevice, st));
            hpos_pin[0] = pos;
            CK(cudaMemcpyAsync(d_pos, hpos_pin, 4, cudaMemcpyHostToDevice, st));
            pos++;
            run(1, 1);
            CK(cudaMemcpyAsync(hout, d_out, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            cur = *hout;
            t2 = now();
        }
    }
    fprintf(stderr, "gemma3: prefill %d tok %.3f s = %.2f tok/s | decode %d tok %.3f s = %.2f tok/s\n",
            np, t1 - t0, np / (t1 - t0), printed - 1, t2 - t1, printed > 1 ? (printed - 1) / (t2 - t1) : 0.0);
    return 0;
}
