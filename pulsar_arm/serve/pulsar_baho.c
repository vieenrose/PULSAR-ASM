/* pulsar_baho.c -- shared pure-C99 single-file OpenAI HTTP/1.1 server for the
 * Baho v2 PULSAR-ASM engines.  Compiled twice:
 *   -DMODEL_QWEN35 : Qwen3.5-0.8B v2 Q4_0 QAT (fwd35_cpu + qwen35_bpe)
 *   -DMODEL_GEMMA3 : Gemma-3-270M v2 Q8_0     (gemma3_cpu + gemma3_bpe)
 *
 * ZERO Python, ZERO pip, ZERO compiler at runtime.  Can run as a thin ELF with
 * --model/--tokenizer flags, or as a llamafile-style single-file executable
 * with page-aligned PBUNDLE1 payloads self-appended (GGUF zero-copy mmap from
 * /proc/self/exe, tokenizer.json parsed then unmapped, pre-warmed Baho prefix
 * snapshot loaded into both cache slots, and a dormant per-arch CUDA engine
 * executable launched via memfd_create+execveat ONLY when --backend cuda).
 *
 * Defaults: CPU-only backend, 2 OpenMP threads, epoll-free serially-served
 * HTTP; on 4-core aarch64 (Jetson Nano) CPU mode self-pins to cores 2,3.
 *
 * Special tokens are hex-escaped in C strings (\x3cthink\x3e etc).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <stdarg.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sched.h>
#include <pthread.h>
extern char **environ;

#include "pbundle.h"
#include "bpe_json.h"

#ifdef MODEL_QWEN35
#define FWD35_CPU_LIB
#include "../bonsai2/fwd35_cpu.c"
#include "qwen35_bpe.h"
typedef QwenBPE ServerTok;
#define TOK_INIT(T, b, l) qwen35_bpe_init((T), (b), (l))
#define TOK_ENCODE(T, s, l, add, out) qwen35_encode((T), (s), (l), (add), (out))
#define TOK_DECODE(T, ids, n, skip, out) qwen35_decode((T), (ids), (n), (skip), (out))
#define TOK_CHAT(roles, contents, nmsg, addgen, enable, out) qwen35_chat_text((roles), (contents), (nmsg), (addgen), (enable), (out))
#define ENGINE_INIT fwd35_cpu_init
#define ENGINE_GEN fwd35_cpu_generate
#define ENGINE_WARMUP fwd35_cpu_warmup_prefix
#define ENGINE_SAVE fwd35_cpu_save_prefix
#define ENGINE_PREFIX_LEN fwd35_cpu_prefix_len
#define SERVER_MODEL_NAME "baho-qwen35-0.8b-v2-qat-q4_0"
#define SERVER_PORT 18083
#define CUDA_ARGV0 "fwd35q"
static const int g_default_stops[2] = { 248046, 248044 };
#else
#define GEMMA3_CPU_LIB
#include "../gemma3_nano/gemma3_cpu.c"
#include "gemma3_bpe.h"
typedef GemmaBPE ServerTok;
#define TOK_INIT(T, b, l) gemma3_bpe_init((T), (b), (l))
#define TOK_ENCODE(T, s, l, add, out) gemma3_encode((T), (s), (l), (add), (out))
#define TOK_DECODE(T, ids, n, skip, out) gemma3_decode((T), (ids), (n), (skip), (out))
#define TOK_CHAT(roles, contents, nmsg, addgen, enable, out) gemma3_chat_text((roles), (contents), (nmsg), (addgen), (out))
#define ENGINE_INIT gemma3_cpu_init
#define ENGINE_GEN gemma3_cpu_generate
#define ENGINE_WARMUP gemma3_cpu_warmup_prefix
#define ENGINE_SAVE gemma3_cpu_save_prefix
#define ENGINE_PREFIX_LEN gemma3_cpu_prefix_len
#define SERVER_MODEL_NAME "baho-gemma3-270m-v2-q8_0"
#define SERVER_PORT 18082
#define CUDA_ARGV0 "gemma3q"
static const int g_default_stops[2] = { 106, 1 };
#endif

#define PULSAR_VERSION "2.0-pulsar-baho"
#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif

static double srv_now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---------------- globals / server state ---------------- */
static ServerTok g_tok;
static int g_bundled = 0;
static char g_backend[16] = "cpu";
static int g_threads = 2;
static char g_cpus[64] = "all";
static int g_ctx = 2048;
static char g_model_name[256] = SERVER_MODEL_NAME;
static char g_host[64] = "127.0.0.1";
static int g_port = SERVER_PORT;
static int g_prefix_tokens = 0;
static int g_prefix_warmed = 0;
static double g_start_time = 0.0, g_first_response_at = 0.0;
static long long g_req_count = 0, g_cache_hits = 0, g_cached_tokens = 0;
static long long g_prompt_tokens_total = 0, g_gen_tokens_total = 0;
static double g_prefill_ms_total = 0.0, g_decode_ms_total = 0.0;
static volatile sig_atomic_t g_stop = 0;
static pthread_mutex_t g_infer_lock = PTHREAD_MUTEX_INITIALIZER;

/* ---------------- CUDA child engine ---------------- */
static pid_t g_cuda_pid = -1;
static FILE *g_cuda_in = NULL, *g_cuda_out = NULL;
static unsigned char *g_cuda_buf = NULL;
static size_t g_cuda_len = 0;
static char g_cuda_tmp_path[256] = "";

/* ---------------- helpers ---------------- */
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "pulsar-baho: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}
static unsigned char *read_region(const char *path, uint64_t off, uint64_t len, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open %s: %s", path, strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); die("fstat %s failed", path); }
    uint64_t fsz = (uint64_t)st.st_size;
    if (len == 0) { if (off >= fsz) { close(fd); die("offset out of range in %s", path); } len = fsz - off; }
    if (off + len > fsz) { close(fd); die("range out of bounds in %s", path); }
    unsigned char *buf = (unsigned char *)malloc((size_t)len + 1);
    if (!buf) { close(fd); die("oom"); }
    size_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, buf + got, (size_t)(len - got), (off_t)(off + got));
        if (r <= 0) { close(fd); free(buf); die("read short on %s", path); }
        got += (size_t)r;
    }
    close(fd);
    buf[len] = 0;
    *out_len = (size_t)len;
    return buf;
}
static void *map_region(const char *path, uint64_t off, uint64_t len, size_t *out_len, int *out_fd) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open %s: %s", path, strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); die("fstat %s failed", path); }
    uint64_t fsz = (uint64_t)st.st_size;
    if (len == 0) { if (off == 0) len = fsz; else { if (off >= fsz) { close(fd); die("offset out of range"); } len = fsz - off; } }
    if (off + len > fsz || (off & 4095ULL)) { close(fd); die("mmap region invalid (off=%llu len=%llu fsz=%llu)", (unsigned long long)off, (unsigned long long)len, (unsigned long long)fsz); }
    void *p = mmap(NULL, (size_t)len, PROT_READ, MAP_PRIVATE, fd, (off_t)off);
    if (p == MAP_FAILED) { close(fd); die("mmap %s failed: %s", path, strerror(errno)); }
    *out_len = (size_t)len;
    if (out_fd) *out_fd = fd; else close(fd);
    return p;
}
static void write_all_fd(int fd, const void *buf, size_t n) {
    const unsigned char *p = (const unsigned char *)buf;
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) { if (errno == EINTR) continue; break; }
        p += w; n -= (size_t)w;
    }
}

/* ---------------- CPU affinity ---------------- */
static int parse_cpu_spec(const char *spec, cpu_set_t *set) {
    CPU_ZERO(set);
    int count = 0;
    const char *p = spec;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        long a = strtol(p, &end, 10);
        if (end == p) return -1;
        p = end;
        long b = a;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '-') { p++; b = strtol(p, &end, 10); if (end == p) return -1; p = end; }
        if (a < 0 || b < a || b >= CPU_SETSIZE) return -1;
        for (long i = a; i <= b; i++) { CPU_SET((int)i, set); count++; }
    }
    return count;
}
static void format_cpu_spec(const cpu_set_t *set, char *out, size_t outsz) {
    out[0] = 0;
    int first = 1;
    int i = 0;
    while (i < CPU_SETSIZE) {
        if (!CPU_ISSET(i, set)) { i++; continue; }
        int j = i;
        while (j + 1 < CPU_SETSIZE && CPU_ISSET(j + 1, set)) j++;
        char seg[32];
        if (i == j) snprintf(seg, sizeof seg, "%d", i);
        else snprintf(seg, sizeof seg, "%d-%d", i, j);
        if (!first) strncat(out, ",", outsz - strlen(out) - 1);
        strncat(out, seg, outsz - strlen(out) - 1);
        first = 0;
        i = j + 1;
    }
    if (first) snprintf(out, outsz, "all");
}
static void apply_cpu_policy(const char *cli_cpus, const char *backend) {
    const char *spec = cli_cpus;
    if (!spec || !*spec) spec = getenv("PULSAR_CPUS");
    char defbuf[32];
    if (!spec || !*spec) {
#if defined(__aarch64__) && defined(__linux__)
        if (!strcmp(backend, "cpu") && sysconf(_SC_NPROCESSORS_ONLN) == 4) spec = "2,3";
        else spec = "none";
#else
        spec = "none";
#endif
    }
    (void)defbuf;
    if (!strcmp(spec, "none") || !*spec) { snprintf(g_cpus, sizeof g_cpus, "all"); return; }
    cpu_set_t set;
    if (parse_cpu_spec(spec, &set) <= 0) {
        fprintf(stderr, "pulsar-baho: invalid --cpus '%s'; not pinning\n", spec);
        snprintf(g_cpus, sizeof g_cpus, "all");
        return;
    }
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        fprintf(stderr, "pulsar-baho: sched_setaffinity failed: %s\n", strerror(errno));
        snprintf(g_cpus, sizeof g_cpus, "all");
        return;
    }
    format_cpu_spec(&set, g_cpus, sizeof g_cpus);
}
static int resolve_threads(int cli_threads) {
    if (cli_threads > 0) return cli_threads;
    const char *e = getenv("PULSAR_THREADS");
    if (e && atoi(e) > 0) return atoi(e);
    e = getenv("E_THREADS");
    if (e && atoi(e) > 0) return atoi(e);
    e = getenv("OMP_NUM_THREADS");
    if (e && atoi(e) > 0) return atoi(e);
    return 2;
}

/* ---------------- JSON request DOM ---------------- */
typedef enum { JT_NULL, JT_BOOL, JT_NUM, JT_STR, JT_ARR, JT_OBJ } JType;
typedef struct JVal {
    JType t;
    int b;
    double num;
    char *str; uint32_t slen;
    struct JVal **arr; uint32_t alen;
    char **keys; struct JVal **vals; uint32_t olen;
} JVal;
static void jval_free(JVal *v) {
    if (!v) return;
    if (v->t == JT_STR) free(v->str);
    else if (v->t == JT_ARR) { for (uint32_t i = 0; i < v->alen; i++) jval_free(v->arr[i]); free(v->arr); }
    else if (v->t == JT_OBJ) {
        for (uint32_t i = 0; i < v->olen; i++) { free(v->keys[i]); jval_free(v->vals[i]); }
        free(v->keys); free(v->vals);
    }
    free(v);
}
static JVal *jparse_value(const char *b, size_t n, size_t *p, int depth);
static char *jparse_string_alloc(const char *b, size_t n, size_t *p, uint32_t *out_len) {
    BSBuf t; bs_init(&t, 32);
    if (!json_decode_string(b, n, p, &t)) { bs_free(&t); return NULL; }
    char *s = (char *)malloc(t.len + 1);
    if (!s) { bs_free(&t); return NULL; }
    if (t.len) memcpy(s, t.s, t.len);
    s[t.len] = 0;
    if (out_len) *out_len = t.len;
    bs_free(&t);
    return s;
}
static JVal *jparse_value(const char *b, size_t n, size_t *p, int depth) {
    if (depth > 64) return NULL;
    json_ws(b, n, p);
    if (*p >= n) return NULL;
    char c = b[*p];
    JVal *v = (JVal *)calloc(1, sizeof(JVal));
    if (!v) return NULL;
    if (c == 'n') { if (*p + 4 <= n && !memcmp(b + *p, "null", 4)) { *p += 4; v->t = JT_NULL; return v; } }
    else if (c == 't') { if (*p + 4 <= n && !memcmp(b + *p, "true", 4)) { *p += 4; v->t = JT_BOOL; v->b = 1; return v; } }
    else if (c == 'f') { if (*p + 5 <= n && !memcmp(b + *p, "false", 5)) { *p += 5; v->t = JT_BOOL; v->b = 0; return v; } }
    else if (c == '"') {
        uint32_t sl = 0; char *s = jparse_string_alloc(b, n, p, &sl);
        if (!s) { free(v); return NULL; }
        v->t = JT_STR; v->str = s; v->slen = sl; return v;
    } else if (c == '[') {
        (*p)++; json_ws(b, n, p);
        v->t = JT_ARR;
        if (*p < n && b[*p] == ']') { (*p)++; return v; }
        uint32_t cap = 8;
        v->arr = (JVal **)malloc(sizeof(JVal *) * cap);
        for (;;) {
            JVal *it = jparse_value(b, n, p, depth + 1);
            if (!it) { jval_free(v); return NULL; }
            if (v->alen == cap) { cap *= 2; v->arr = (JVal **)realloc(v->arr, sizeof(JVal *) * cap); }
            v->arr[v->alen++] = it;
            json_ws(b, n, p);
            if (*p >= n) { jval_free(v); return NULL; }
            if (b[*p] == ',') { (*p)++; continue; }
            if (b[*p] == ']') { (*p)++; return v; }
            jval_free(v); return NULL;
        }
    } else if (c == '{') {
        (*p)++; json_ws(b, n, p);
        v->t = JT_OBJ;
        if (*p < n && b[*p] == '}') { (*p)++; return v; }
        uint32_t cap = 8;
        v->keys = (char **)malloc(sizeof(char *) * cap);
        v->vals = (JVal **)malloc(sizeof(JVal *) * cap);
        for (;;) {
            json_ws(b, n, p);
            char *k = jparse_string_alloc(b, n, p, NULL);
            if (!k) { jval_free(v); return NULL; }
            json_ws(b, n, p);
            if (*p >= n || b[*p] != ':') { free(k); jval_free(v); return NULL; }
            (*p)++;
            JVal *it = jparse_value(b, n, p, depth + 1);
            if (!it) { free(k); jval_free(v); return NULL; }
            if (v->olen == cap) {
                cap *= 2;
                v->keys = (char **)realloc(v->keys, sizeof(char *) * cap);
                v->vals = (JVal **)realloc(v->vals, sizeof(JVal *) * cap);
            }
            v->keys[v->olen] = k; v->vals[v->olen] = it; v->olen++;
            json_ws(b, n, p);
            if (*p >= n) { jval_free(v); return NULL; }
            if (b[*p] == ',') { (*p)++; continue; }
            if (b[*p] == '}') { (*p)++; return v; }
            jval_free(v); return NULL;
        }
    } else {
        size_t q = *p;
        if (b[q] == '-' || b[q] == '+') q++;
        while (q < n && ((b[q] >= '0' && b[q] <= '9') || b[q] == '.' || b[q] == 'e' || b[q] == 'E' ||
                         b[q] == '+' || b[q] == '-')) q++;
        if (q == *p) { free(v); return NULL; }
        char tmp[128]; size_t L = q - *p; if (L >= sizeof tmp) L = sizeof tmp - 1;
        memcpy(tmp, b + *p, L); tmp[L] = 0;
        v->t = JT_NUM; v->num = strtod(tmp, NULL);
        *p = q;
        return v;
    }
    free(v);
    return NULL;
}
static JVal *jobj_get(const JVal *o, const char *key) {
    if (!o || o->t != JT_OBJ) return NULL;
    size_t kl = strlen(key);
    for (uint32_t i = 0; i < o->olen; i++)
        if (strlen(o->keys[i]) == kl && !memcmp(o->keys[i], key, kl)) return o->vals[i];
    return NULL;
}

/* ---------------- JSON output helpers ---------------- */
static void jw_str(BSBuf *b, const char *s, size_t n) {
    bs_putc(b, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': bs_puts(b, "\\\""); break;
            case '\\': bs_puts(b, "\\\\"); break;
            case '\b': bs_puts(b, "\\b"); break;
            case '\f': bs_puts(b, "\\f"); break;
            case '\n': bs_puts(b, "\\n"); break;
            case '\r': bs_puts(b, "\\r"); break;
            case '\t': bs_puts(b, "\\t"); break;
            default:
                if (c < 0x20) { char t[8]; snprintf(t, sizeof t, "\\u%04X", c); bs_puts(b, t); }
                else bs_putc(b, (char)c);
        }
    }
    bs_putc(b, '"');
}
static void jw_cstr(BSBuf *b, const char *s) { jw_str(b, s, strlen(s)); }
static void jw_double(BSBuf *b, double v, int prec) {
    char t[64]; snprintf(t, sizeof t, "%.*f", prec, v); bs_puts(b, t);
}
static void jw_ll(BSBuf *b, long long v) { char t[32]; snprintf(t, sizeof t, "%lld", v); bs_puts(b, t); }

/* ---------------- HTTP connection ---------------- */
typedef struct { int fd; unsigned char buf[8192]; size_t len, pos; } Conn;
static int conn_getbyte(Conn *c, unsigned char *ch) {
    if (c->pos >= c->len) {
        ssize_t r = recv(c->fd, c->buf, sizeof c->buf, 0);
        if (r <= 0) return 0;
        c->len = (size_t)r; c->pos = 0;
    }
    *ch = c->buf[c->pos++];
    return 1;
}
static int conn_getline(Conn *c, BSBuf *line) {
    bs_reset(line);
    unsigned char ch;
    while (conn_getbyte(c, &ch)) {
        bs_putc(line, (char)ch);
        if (ch == '\n') { bs_reserve(line, 1); line->s[line->len] = 0; return 1; }
        if (line->len > 131072) return 0;
    }
    return 0;
}
static int conn_read_into(Conn *c, BSBuf *out, size_t n) {
    bs_reserve(out, (uint32_t)n + 1);
    size_t got = 0;
    while (got < n) {
        if (c->pos < c->len) {
            size_t avail = c->len - c->pos;
            size_t take = n - got < avail ? n - got : avail;
            memcpy(out->s + out->len, c->buf + c->pos, take);
            out->len += (uint32_t)take; c->pos += take; got += take;
        } else {
            ssize_t r = recv(c->fd, c->buf, sizeof c->buf, 0);
            if (r <= 0) return 0;
            c->len = (size_t)r; c->pos = 0;
        }
    }
    return 1;
}
static void send_all_sock(int fd, const void *buf, size_t n) {
    const char *p = (const char *)buf;
    while (n) {
        ssize_t w = send(fd, p, n, 0);
        if (w <= 0) { if (errno == EINTR) continue; break; }
        p += w; n -= (size_t)w;
    }
}
static void send_response(int fd, int code, const char *msg, const char *body, size_t len) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof hdr,
                      "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\nServer: pulsar-baho-c99\r\n\r\n",
                      code, msg, len);
    send_all_sock(fd, hdr, (size_t)hl);
    if (len) send_all_sock(fd, body, len);
}
static void send_json_buf(int fd, int code, const char *msg, BSBuf *b) {
    send_response(fd, code, msg, b->s ? b->s : "{}", b->len);
}
static void send_json_error(int fd, int code, const char *msg, const char *emsg, const char *etype) {
    BSBuf b; bs_init(&b, 256);
    bs_puts(&b, "{\"error\":{\"message\":");
    jw_cstr(&b, emsg);
    bs_puts(&b, ",\"type\":"); jw_cstr(&b, etype);
    bs_puts(&b, ",\"param\":null,\"code\":null}}");
    send_json_buf(fd, code, msg, &b);
    bs_free(&b);
}

/* ---------------- Baho YAML warmup config -> prefix tokens ---------------- */
typedef struct { char *s; size_t len; } YLine;
typedef struct { char *name; BSBuf desc; } YEntity;
static int y_line_indent(const YLine *l) {
    size_t i = 0; while (i < l->len && l->s[i] == ' ') i++;
    return (int)i;
}
static int y_line_blank_or_comment(const YLine *l) {
    size_t i = 0; while (i < l->len && (l->s[i] == ' ' || l->s[i] == '\t' || l->s[i] == '\r')) i++;
    return i >= l->len || l->s[i] == '#';
}
static void y_trim(const char *s, size_t len, const char **os, size_t *ol) {
    size_t a = 0, b = len;
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) b--;
    *os = s + a; *ol = b - a;
}
/* parse a scalar or literal block value starting after `key:` on line idx.
   parent_indent = indent of the key line.  Returns index of first line after
   the consumed value block. */
static int y_parse_value(const YLine *L, int nl, int idx, int parent_indent, BSBuf *out) {
    bs_reset(out);
    const YLine *kl = &L[idx];
    const char *colon = (const char *)memchr(kl->s, ':', kl->len);
    size_t rest_off = colon ? (size_t)(colon - kl->s) + 1 : kl->len;
    const char *vs; size_t vl;
    y_trim(kl->s + rest_off, kl->len - rest_off, &vs, &vl);
    int block = 0, chomp = 0; /* chomp: 0 clip |, -1 strip, 1 keep */
    if (vl == 1 && vs[0] == '|') block = 1;
    else if (vl == 2 && vs[0] == '|' && vs[1] == '-') { block = 1; chomp = -1; }
    else if (vl == 2 && vs[0] == '|' && vs[1] == '+') { block = 1; chomp = 1; }
    else if (vl == 1 && vs[0] == '>') block = 1;
    if (block) {
        int i = idx + 1;
        int block_indent = -1;
        for (; i < nl; i++) {
            if (y_line_blank_or_comment(&L[i])) continue;
            block_indent = y_line_indent(&L[i]);
            break;
        }
        if (block_indent <= parent_indent) return idx + 1;
        int last = idx;
        for (i = idx + 1; i < nl; i++) {
            if (y_line_blank_or_comment(&L[i])) continue;
            int ind = y_line_indent(&L[i]);
            if (ind < block_indent) break;
            last = i;
        }
        for (int k = idx + 1; k <= last; k++) {
            const YLine *ln = &L[k];
            if (y_line_blank_or_comment(ln)) {
                /* blank line inside block */
                int all_ws = 1;
                for (size_t q = 0; q < ln->len; q++) if (ln->s[q] != ' ' && ln->s[q] != '\r') { all_ws = 0; break; }
                if (all_ws || ln->len == 0) { bs_putc(out, '\n'); continue; }
            }
            int ind = y_line_indent(ln);
            size_t start = (size_t)(ind >= block_indent ? block_indent : ind);
            size_t end = ln->len;
            while (end > start && ln->s[end - 1] == '\r') end--;
            bs_put(out, ln->s + start, (uint32_t)(end - start));
            bs_putc(out, '\n');
        }
        if (chomp < 0) {
            while (out->len && out->s[out->len - 1] == '\n') out->len--;
        } else if (chomp == 0) {
            while (out->len > 1 && out->s[out->len - 1] == '\n' && out->s[out->len - 2] == '\n') out->len--;
        }
        bs_reserve(out, 1); out->s[out->len] = 0;
        return last + 1;
    }
    /* plain/quoted scalar */
    if (vl >= 2 && (vs[0] == '"' || vs[0] == '\'') && vs[vl - 1] == vs[0]) {
        bs_put(out, vs + 1, (uint32_t)(vl - 2));
    } else {
        /* strip trailing comment preceded by space */
        size_t cut = vl;
        for (size_t q = 0; q + 1 < vl; q++) if (vs[q] == ' ' && vs[q + 1] == '#') { cut = q; break; }
        while (cut > 0 && (vs[cut - 1] == ' ' || vs[cut - 1] == '\t')) cut--;
        bs_put(out, vs, (uint32_t)cut);
    }
    bs_reserve(out, 1); out->s[out->len] = 0;
    return idx + 1;
}
static int y_find_section(const YLine *L, int nl, const char *key, int *out_start, int *out_end) {
    size_t kl = strlen(key);
    for (int i = 0; i < nl; i++) {
        if (y_line_indent(&L[i]) != 0) continue;
        if (L[i].len < kl + 1 || memcmp(L[i].s, key, kl) != 0) continue;
        size_t q = kl;
        while (q < L[i].len && (L[i].s[q] == ' ' || L[i].s[q] == '\t')) q++;
        if (q < L[i].len && L[i].s[q] != ':') continue;
        int j = i + 1;
        for (; j < nl; j++) {
            if (y_line_blank_or_comment(&L[j])) continue;
            if (y_line_indent(&L[j]) == 0) break;
        }
        *out_start = i + 1; *out_end = j;
        return 1;
    }
    return 0;
}
static int y_find_key(const YLine *L, int s, int e, int parent_indent, const char *key, int *out_idx) {
    size_t kl = strlen(key);
    for (int i = s; i < e; i++) {
        if (y_line_blank_or_comment(&L[i])) continue;
        int ind = y_line_indent(&L[i]);
        if (ind <= parent_indent) continue;
        const char *p = L[i].s + ind;
        size_t rem = L[i].len - (size_t)ind;
        if (rem < kl + 1 || memcmp(p, key, kl) != 0) continue;
        size_t q = kl;
        while (q < rem && (p[q] == ' ' || p[q] == '\t')) q++;
        if (q < rem && p[q] == ':') { *out_idx = i; return 1; }
    }
    return 0;
}
/* Build the fixed Baho prompt prefix text (up to the user utterance inside
   chat_history) from a Baho config.yaml. */
static int build_baho_prefix_text(const char *yaml_path, BSBuf *out) {
    size_t flen = 0;
    unsigned char *raw = read_region(yaml_path, 0, 0, &flen);
    int nl = 0;
    for (size_t i = 0; i < flen; i++) if (raw[i] == '\n') nl++;
    if (flen && raw[flen - 1] != '\n') nl++;
    YLine *L = (YLine *)calloc((size_t)nl + 1, sizeof(YLine));
    int li = 0; size_t start = 0;
    for (size_t i = 0; i <= flen; i++) {
        if (i == flen || raw[i] == '\n') {
            if (i == flen && start == flen) break;
            L[li].s = (char *)(raw + start);
            L[li].len = i - start;
            li++;
            start = i + 1;
        }
    }
    nl = li;

    int es = 0, ee = 0;
    if (!y_find_section(L, nl, "entities", &es, &ee)) { fprintf(stderr, "yaml: no entities section in %s\n", yaml_path); return -1; }
    /* determine entity entry indent */
    int ent_indent = -1;
    for (int i = es; i < ee; i++) {
        if (y_line_blank_or_comment(&L[i])) continue;
        ent_indent = y_line_indent(&L[i]);
        break;
    }
    YEntity ents[32]; int nent = 0;
    for (int i = es; i < ee && nent < 32; ) {
        if (y_line_blank_or_comment(&L[i]) || y_line_indent(&L[i]) != ent_indent) { i++; continue; }
        int j = i + 1;
        while (j < ee) {
            if (y_line_blank_or_comment(&L[j])) { j++; continue; }
            if (y_line_indent(&L[j]) <= ent_indent) break;
            j++;
        }
        /* entity block [i, j) */
        BSBuf name; bs_init(&name, 32);
        BSBuf desc; bs_init(&desc, 256);
        int has_name = 0, has_desc = 0;
        for (int k = i + 1; k < j; ) {
            if (y_line_blank_or_comment(&L[k])) { k++; continue; }
            int ind = y_line_indent(&L[k]);
            const char *p = L[k].s + ind; size_t rem = L[k].len - (size_t)ind;
            if (rem > 5 && !memcmp(p, "name:", 5)) {
                y_parse_value(L, j, k, ind, &name);
                has_name = 1; k++; continue;
            }
            if (rem > 12 && !memcmp(p, "description:", 12)) {
                k = y_parse_value(L, j, k, ind, &desc);
                has_desc = 1; continue;
            }
            k++;
        }
        if (has_name && has_desc) {
            ents[nent].name = (char *)malloc(name.len + 1);
            memcpy(ents[nent].name, name.s, name.len); ents[nent].name[name.len] = 0;
            ents[nent].desc.s = (char *)malloc(desc.len + 1);
            memcpy(ents[nent].desc.s, desc.s, desc.len); ents[nent].desc.s[desc.len] = 0;
            ents[nent].desc.len = desc.len; ents[nent].desc.cap = desc.len + 1;
            nent++;
        }
        bs_free(&name); bs_free(&desc);
        i = j;
    }
    int ps = 0, pe = 0;
    if (!y_find_section(L, nl, "prompt", &ps, &pe)) { fprintf(stderr, "yaml: no prompt section in %s\n", yaml_path); return -1; }
    int tidx = -1;
    /* prompt section contains `template:` directly under prompt: (indent 2) */
    if (!y_find_key(L, ps, pe, 0, "template", &tidx)) { fprintf(stderr, "yaml: no prompt.template\n"); return -1; }
    BSBuf tmpl; bs_init(&tmpl, 1024);
    y_parse_value(L, pe, tidx, y_line_indent(&L[tidx]), &tmpl);

    BSBuf fi; bs_init(&fi, 2048);
    bs_puts(&fi, "The output should be a markdown code snippet formatted in the following schema, including the leading and trailing \"```json\" and \"```\":\n\n```json\n{\n");
    for (int i = 0; i < nent; i++) {
        if (i) bs_putc(&fi, '\n');
        bs_puts(&fi, "\t\"");
        bs_puts(&fi, ents[i].name);
        bs_puts(&fi, "\": string  // ");
        bs_put(&fi, ents[i].desc.s, ents[i].desc.len);
    }
    bs_puts(&fi, "\n}\n```");

    bs_reset(out);
    const char *t = tmpl.s; size_t tl = tmpl.len;
    for (size_t i = 0; i < tl; ) {
        if (i + 21 <= tl && !memcmp(t + i, "{format_instructions}", 21)) { bs_put(out, fi.s, fi.len); i += 21; continue; }
        if (i + 14 <= tl && !memcmp(t + i, "{chat_history}", 14)) {
            /* fixed prefix ends where the user utterance begins inside the
               rendered Python chat_history list repr: stop here. */
            bs_puts(out, "[{'role': 'user', 'content': '");
            break;
        }
        bs_putc(out, t[i]); i++;
    }
    bs_reserve(out, 1); out->s[out->len] = 0;
    bs_free(&fi); bs_free(&tmpl);
    for (int i = 0; i < nent; i++) { free(ents[i].name); free(ents[i].desc.s); }
    free(L); free(raw);
    return 0;
}
static int build_warmup_prefix_ids(const char *config_path, TokIds *ids) {
    BSBuf prefix; bs_init(&prefix, 4096);
    if (build_baho_prefix_text(config_path, &prefix) != 0) { bs_free(&prefix); return -1; }
    const char *cs; size_t cn;
    utf8_strip_slice(prefix.s, prefix.len, &cs, &cn);
    BSBuf chat; bs_init(&chat, 4096 + (uint32_t)cn);
#ifdef MODEL_QWEN35
    bs_puts(&chat, "<|im_start|>user\n");
    bs_put(&chat, cs, (uint32_t)cn);
#else
    bs_puts(&chat, "<bos><start_of_turn>user\n");
    bs_put(&chat, cs, (uint32_t)cn);
#endif
    TOK_ENCODE(&g_tok, chat.s, chat.len, 0, ids);
    bs_free(&chat); bs_free(&prefix);
    return 0;
}

/* ---------------- tokenizer load ---------------- */
static void load_tokenizer(const char *path, uint64_t off, uint64_t len) {
    size_t maplen = 0; int fd = -1;
    double t0 = srv_now();
    void *p = map_region(path, off, len, &maplen, &fd);
    int rc = TOK_INIT(&g_tok, (const char *)p, maplen);
    munmap(p, maplen);
    if (fd >= 0) close(fd);
    if (rc != 0) die("tokenizer init failed (%s)", path);
    fprintf(stderr, "[pulsar-baho] tokenizer loaded in %.3f s (%zu bytes)\n", srv_now() - t0, maplen);
}

/* ---------------- CUDA child engine ---------------- */
static int spawn_cuda_child(const char *model_path_for_child, uint64_t gguf_off, uint64_t gguf_len) {
    uint64_t crc = pbundle_fnv(g_cuda_buf, g_cuda_len);
    snprintf(g_cuda_tmp_path, sizeof g_cuda_tmp_path, "/tmp/.pulsar_%s_%016llx",
             CUDA_ARGV0, (unsigned long long)crc);
    unlink(g_cuda_tmp_path);
    int mfd = -1;
#ifdef SYS_memfd_create
    mfd = (int)syscall(SYS_memfd_create, CUDA_ARGV0, 0);
    if (mfd >= 0) {
        write_all_fd(mfd, g_cuda_buf, g_cuda_len);
        fchmod(mfd, 0700);
        lseek(mfd, 0, SEEK_SET);
    }
#endif
    int inpipe[2], outpipe[2];
    if (pipe(inpipe) != 0 || pipe(outpipe) != 0) die("pipe() failed");
    pid_t pid = fork();
    if (pid < 0) die("fork() failed");
    if (pid == 0) {
        dup2(inpipe[0], 0); dup2(outpipe[1], 1);
        close(inpipe[0]); close(inpipe[1]); close(outpipe[0]); close(outpipe[1]);
        setenv("E_SERVE", "1", 1);
        char nb[64];
        snprintf(nb, sizeof nb, "%d", g_ctx); setenv("E_CTX", nb, 1);
        if (gguf_off > 0) {
            snprintf(nb, sizeof nb, "%llu", (unsigned long long)gguf_off); setenv("E_GGUF_OFFSET", nb, 1);
            snprintf(nb, sizeof nb, "%llu", (unsigned long long)gguf_len); setenv("E_GGUF_LEN", nb, 1);
        }
        char *argv[3] = { (char *)CUDA_ARGV0, (char *)model_path_for_child, NULL };
#ifdef SYS_execveat
        if (mfd >= 0) {
            syscall(SYS_execveat, mfd, "", argv, environ, AT_EMPTY_PATH);
        }
#endif
        if (mfd >= 0) lseek(mfd, 0, SEEK_SET);
        int fd = open(g_cuda_tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0755);
        if (fd >= 0) {
            if (mfd >= 0) {
                unsigned char tmp[65536]; ssize_t r;
                while ((r = read(mfd, tmp, sizeof tmp)) > 0) write_all_fd(fd, tmp, (size_t)r);
            } else {
                write_all_fd(fd, g_cuda_buf, g_cuda_len);
            }
            close(fd);
            chmod(g_cuda_tmp_path, 0755);
            execve(g_cuda_tmp_path, argv, environ);
        }
        perror("pulsar-baho: exec cuda engine");
        _exit(127);
    }
    close(inpipe[0]); close(outpipe[1]);
    if (mfd >= 0) close(mfd);
    g_cuda_pid = pid;
    g_cuda_in = fdopen(inpipe[1], "w");
    g_cuda_out = fdopen(outpipe[0], "r");
    if (!g_cuda_in || !g_cuda_out) die("fdopen cuda pipes failed");
    return 0;
}
static int cuda_generate(const int *ids, int np, int max_new, const int *stops, int nstop,
                         int *out_ids, double *prefill_ms, double *decode_ms,
                         int *use_cache, int *ntok_computed) {
    if (!g_cuda_in || !g_cuda_out) return -1;
    fprintf(g_cuda_in, "R %d %d", max_new, nstop);
    for (int i = 0; i < nstop && i < 8; i++) fprintf(g_cuda_in, " %d", stops[i]);
    fprintf(g_cuda_in, " %d", np);
    for (int i = 0; i < np; i++) fprintf(g_cuda_in, " %d", ids[i]);
    fputc('\n', g_cuda_in);
    fflush(g_cuda_in);
    char *line = NULL; size_t cap = 0;
    ssize_t n = getline(&line, &cap, g_cuda_out);
    if (n <= 0) { free(line); return -1; }
    char *p = line;
    char *tok = strtok(p, " \t\r\n");
    if (!tok || strcmp(tok, "OK") != 0) { free(line); return -1; }
    char *g = strtok(NULL, " \t\r\n");
    char *pf = strtok(NULL, " \t\r\n");
    char *dc = strtok(NULL, " \t\r\n");
    char *uc = strtok(NULL, " \t\r\n");
    char *nt = strtok(NULL, " \t\r\n");
    if (!g || !pf || !dc || !uc || !nt) { free(line); return -1; }
    int gout = atoi(g);
    if (gout < 0 || gout > 1024) { free(line); return -1; }
    if (prefill_ms) *prefill_ms = strtod(pf, NULL);
    if (decode_ms) *decode_ms = strtod(dc, NULL);
    if (use_cache) *use_cache = atoi(uc);
    if (ntok_computed) *ntok_computed = atoi(nt);
    for (int i = 0; i < gout; i++) {
        char *t = strtok(NULL, " \t\r\n");
        out_ids[i] = t ? atoi(t) : 0;
    }
    free(line);
    return gout;
}
static void stop_cuda_child(void) {
    if (g_cuda_in) { fclose(g_cuda_in); g_cuda_in = NULL; }
    if (g_cuda_out) { fclose(g_cuda_out); g_cuda_out = NULL; }
    if (g_cuda_pid > 0) {
        int st = 0;
        for (int i = 0; i < 30; i++) {
            pid_t r = waitpid(g_cuda_pid, &st, WNOHANG);
            if (r == g_cuda_pid) { g_cuda_pid = -1; break; }
            usleep(50000);
        }
        if (g_cuda_pid > 0) { kill(g_cuda_pid, SIGTERM); waitpid(g_cuda_pid, &st, 0); g_cuda_pid = -1; }
    }
    if (g_cuda_tmp_path[0]) { unlink(g_cuda_tmp_path); g_cuda_tmp_path[0] = 0; }
}

/* ---------------- chat request handling ---------------- */
static int build_content_str(const JVal *v, BSBuf *out) {
    if (!v) return 1;
    if (v->t == JT_STR) { bs_put(out, v->str, v->slen); return 1; }
    if (v->t == JT_ARR) {
        for (uint32_t i = 0; i < v->alen; i++) {
            JVal *it = v->arr[i];
            if (it->t == JT_OBJ) {
                JVal *tx = jobj_get(it, "text");
                if (tx) { if (tx->t == JT_STR) bs_put(out, tx->str, tx->slen); continue; }
                JVal *ty = jobj_get(it, "type");
                if (ty && ty->t == JT_STR && ty->slen == 4 && !memcmp(ty->str, "text", 4)) {
                    JVal *tx2 = jobj_get(it, "text");
                    if (tx2 && tx2->t == JT_STR) bs_put(out, tx2->str, tx2->slen);
                }
            } else if (it->t == JT_STR) {
                bs_put(out, it->str, it->slen);
            }
        }
    }
    return 1;
}
static void handle_health(int fd) {
    BSBuf b; bs_init(&b, 1024);
    bs_puts(&b, "{\"status\":\"ok\",\"ready\":true,\"engine\":\"pulsar-baho-c99\",\"python_free\":true,\"bundled\":");
    bs_puts(&b, g_bundled ? "true" : "false");
    bs_puts(&b, ",\"backend\":"); jw_cstr(&b, g_backend);
    bs_puts(&b, ",\"threads\":"); jw_ll(&b, g_threads);
    bs_puts(&b, ",\"cpus\":"); jw_cstr(&b, g_cpus);
    bs_puts(&b, ",\"model\":"); jw_cstr(&b, g_model_name);
    bs_puts(&b, ",\"prefix_warmed\":"); bs_puts(&b, g_prefix_warmed ? "true" : "false");
    bs_puts(&b, ",\"prefix_tokens\":"); jw_ll(&b, g_prefix_tokens);
    bs_puts(&b, ",\"requests\":"); jw_ll(&b, g_req_count);
    bs_puts(&b, ",\"cache_hits\":"); jw_ll(&b, g_cache_hits);
    bs_puts(&b, ",\"cached_tokens\":"); jw_ll(&b, g_cached_tokens);
    bs_puts(&b, ",\"ctx\":"); jw_ll(&b, g_ctx);
    bs_puts(&b, ",\"engine_alive\":true,\"engine_pid\":null,\"uptime_s\":"); jw_double(&b, srv_now() - g_start_time, 3);
    bs_puts(&b, ",\"first_response_s\":");
    if (g_first_response_at > 0) jw_double(&b, g_first_response_at - g_start_time, 3); else bs_puts(&b, "null");
    bs_puts(&b, ",\"stats\":{\"requests\":"); jw_ll(&b, g_req_count);
    bs_puts(&b, ",\"cache_hits\":"); jw_ll(&b, g_cache_hits);
    bs_puts(&b, ",\"prompt_tokens\":"); jw_ll(&b, g_prompt_tokens_total);
    bs_puts(&b, ",\"cached_tokens\":"); jw_ll(&b, g_cached_tokens);
    bs_puts(&b, ",\"generated_tokens\":"); jw_ll(&b, g_gen_tokens_total);
    bs_puts(&b, ",\"prefill_ms_total\":"); jw_double(&b, g_prefill_ms_total, 3);
    bs_puts(&b, ",\"decode_ms_total\":"); jw_double(&b, g_decode_ms_total, 3);
    bs_puts(&b, "}}");
    send_json_buf(fd, 200, "OK", &b);
    bs_free(&b);
}
static void handle_models(int fd) {
    BSBuf b; bs_init(&b, 512);
    bs_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    jw_cstr(&b, g_model_name);
    bs_puts(&b, ",\"object\":\"model\",\"created\":");
    jw_ll(&b, (long long)g_start_time);
    bs_puts(&b, ",\"owned_by\":\"pulsar-asm-jetson-nano\"}]}");
    send_json_buf(fd, 200, "OK", &b);
    bs_free(&b);
}
static void handle_chat(int fd, const char *body, size_t body_len) {
    double t0 = srv_now();
    size_t p = 0;
    JVal *root = jparse_value(body, body_len, &p, 0);
    if (!root || root->t != JT_OBJ) { jval_free(root); send_json_error(fd, 400, "Bad Request", "invalid JSON body", "invalid_request_error"); return; }
    JVal *stream = jobj_get(root, "stream");
    if (stream && ((stream->t == JT_BOOL && stream->b) || (stream->t == JT_NUM && stream->num != 0) || (stream->t == JT_STR && stream->slen))) {
        jval_free(root); send_json_error(fd, 400, "Bad Request", "streaming is not supported by this server", "invalid_request_error"); return;
    }
    JVal *msgs = jobj_get(root, "messages");
    if (!msgs || msgs->t != JT_ARR || msgs->alen == 0) {
        jval_free(root); send_json_error(fd, 400, "Bad Request", "\"messages\" must be a non-empty array", "invalid_request_error"); return;
    }
    long long max_new = -1;
    JVal *mt = jobj_get(root, "max_tokens");
    if (!mt) mt = jobj_get(root, "max_completion_tokens");
    if (mt && mt->t != JT_NULL) {
        if (mt->t == JT_NUM) max_new = (long long)mt->num;
        else if (mt->t == JT_STR) { char *ep = NULL; max_new = strtoll(mt->str, &ep, 10); if (ep == mt->str) max_new = 0; }
        else max_new = 0;
        if (max_new < 1) { jval_free(root); send_json_error(fd, 400, "Bad Request", "\"max_tokens\" must be an integer", "invalid_request_error"); return; }
    } else {
        max_new = 256;
    }
    /* stop strings */
    const char *stops[64]; int nstops = 0;
    JVal *sv = jobj_get(root, "stop");
    if (sv) {
        if (sv->t == JT_STR && nstops < 64) stops[nstops++] = sv->str;
        else if (sv->t == JT_ARR) {
            for (uint32_t i = 0; i < sv->alen && nstops < 64; i++)
                if (sv->arr[i]->t == JT_STR) stops[nstops++] = sv->arr[i]->str;
        }
    }
    int nmsg = (int)msgs->alen;
    const char **roles = (const char **)calloc((size_t)nmsg, sizeof(char *));
    char **contents = (char **)calloc((size_t)nmsg, sizeof(char *));
    int bad = 0;
    for (int i = 0; i < nmsg; i++) {
        JVal *m = msgs->arr[i];
        if (m->t != JT_OBJ) { bad = 1; break; }
        JVal *rv = jobj_get(m, "role");
        JVal *cv = jobj_get(m, "content");
        if (!rv || !cv || rv->t != JT_STR) { bad = 1; break; }
        BSBuf cb; bs_init(&cb, 128);
        build_content_str(cv, &cb);
        bs_reserve(&cb, 1); cb.s[cb.len] = 0;
        roles[i] = rv->str;
        contents[i] = cb.s;
    }
    if (bad) {
        for (int i = 0; i < nmsg; i++) free(contents[i]);
        free(contents); free(roles); jval_free(root);
        send_json_error(fd, 400, "Bad Request", "each message needs \"role\" and \"content\"", "invalid_request_error");
        return;
    }
    BSBuf chat; bs_init(&chat, 4096);
    TOK_CHAT(roles, (const char *const *)contents, nmsg, 1, 0, &chat);
    for (int i = 0; i < nmsg; i++) free(contents[i]);
    free(contents); free(roles);
    TokIds pids; ti_init(&pids);
    TOK_ENCODE(&g_tok, chat.s, chat.len, 0, &pids);
    int np = (int)pids.len;
    if (np >= g_ctx) {
        char msg[128]; snprintf(msg, sizeof msg, "prompt_too_long: %d tokens >= ctx %d", np, g_ctx);
        ti_free(&pids); bs_free(&chat); jval_free(root);
        send_json_error(fd, 400, "Bad Request", msg, "invalid_request_error");
        return;
    }
    int allowed = g_ctx - np;
    if (allowed > 1024) allowed = 1024;
    if (max_new > allowed) max_new = allowed;
    /* stop token ids */
    int stop_ids[16]; int nstop = 2;
    stop_ids[0] = g_default_stops[0]; stop_ids[1] = g_default_stops[1];
    for (int i = 0; i < nstops; i++) {
        TokIds enc; ti_init(&enc);
        TOK_ENCODE(&g_tok, stops[i], strlen(stops[i]), 0, &enc);
        if (enc.len == 1) {
            int sid = enc.v[0];
            int already = 0;
            for (int j = 0; j < nstop; j++) if (stop_ids[j] == sid) already = 1;
            if (!already && nstop < 16) stop_ids[nstop++] = sid;
        }
        ti_free(&enc);
    }
    /* For prefix-cache hit calculation: default stops always included. */
    int out_ids[1024];
    double prefill_ms = 0.0, decode_ms = 0.0;
    int use_cache = 0, ntok_computed = np;
    int gout = -1;
    pthread_mutex_lock(&g_infer_lock);
    if (!strcmp(g_backend, "cuda")) {
        gout = cuda_generate(pids.v, np, (int)max_new, stop_ids, nstop, out_ids,
                             &prefill_ms, &decode_ms, &use_cache, &ntok_computed);
    } else {
        gout = ENGINE_GEN(pids.v, np, (int)max_new, stop_ids, nstop, out_ids,
                          &prefill_ms, &decode_ms, &use_cache, &ntok_computed);
    }
    pthread_mutex_unlock(&g_infer_lock);
    ti_free(&pids);
    if (gout < 0) {
        bs_free(&chat); jval_free(root);
        send_json_error(fd, 502, "Bad Gateway", "engine error", "server_error");
        return;
    }
    /* stats */
    g_req_count++;
    if (use_cache) { g_cache_hits++; g_cached_tokens += np - ntok_computed; }
    g_prompt_tokens_total += np;
    g_gen_tokens_total += gout;
    g_prefill_ms_total += prefill_ms;
    g_decode_ms_total += decode_ms;
    if (g_first_response_at <= 0) g_first_response_at = srv_now();
    /* stop handling */
    int cut = gout;
    for (int i = 0; i < gout; i++) {
        int hit = 0;
        for (int j = 0; j < nstop; j++) if (out_ids[i] == stop_ids[j]) { hit = 1; break; }
        if (hit) { cut = i; break; }
    }
    BSBuf content; bs_init(&content, 512);
    TOK_DECODE(&g_tok, out_ids, (size_t)cut, 1, &content);
    bs_reserve(&content, 1); content.s[content.len] = 0;
    int stopped = 0;
    for (int i = 0; i < gout; i++) {
        for (int j = 0; j < nstop; j++) if (out_ids[i] == stop_ids[j]) { stopped = 1; break; }
    }
    int text_stopped = 0;
    for (int i = 0; i < nstops; i++) {
        size_t sl = strlen(stops[i]);
        if (!sl) continue;
        char *pos = memmem(content.s, content.len, stops[i], sl);
        if (pos) { content.len = (uint32_t)(pos - content.s); content.s[content.len] = 0; text_stopped = 1; }
    }
    if (text_stopped) stopped = 1;
    const char *finish = (stopped || gout < (int)max_new) ? "stop" : "length";
    int cached = use_cache ? (np - ntok_computed) : 0;
    double elapsed_ms = (srv_now() - t0) * 1000.0;
    fprintf(stderr, "[server] chat prompt=%d cached=%d use_cache=%s gen=%d prefill=%.1fms decode=%.1fms total=%.1fms finish=%s\n",
            np, cached, use_cache ? "True" : "False", gout, prefill_ms, decode_ms, elapsed_ms, finish);
    fflush(stderr);
    JVal *mname = jobj_get(root, "model");
    const char *resp_model = (mname && mname->t == JT_STR && mname->slen) ? mname->str : g_model_name;
    BSBuf b; bs_init(&b, 1024 + content.len);
    bs_puts(&b, "{\"id\":\"chatcmpl-");
    jw_ll(&b, (long long)(t0 * 1000.0));
    bs_puts(&b, "\",\"object\":\"chat.completion\",\"created\":");
    jw_ll(&b, (long long)t0);
    bs_puts(&b, ",\"model\":"); jw_cstr(&b, resp_model);
    bs_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    jw_str(&b, content.s, content.len);
    bs_puts(&b, "},\"logprobs\":null,\"finish_reason\":"); jw_cstr(&b, finish);
    bs_puts(&b, "}],\"usage\":{\"prompt_tokens\":"); jw_ll(&b, np);
    bs_puts(&b, ",\"completion_tokens\":"); jw_ll(&b, gout);
    bs_puts(&b, ",\"total_tokens\":"); jw_ll(&b, (long long)np + gout);
    bs_puts(&b, ",\"prompt_tokens_details\":{\"cached_tokens\":"); jw_ll(&b, cached);
    bs_puts(&b, "}},\"prefix_cache\":{\"hit\":"); bs_puts(&b, use_cache ? "true" : "false");
    bs_puts(&b, ",\"cached_tokens\":"); jw_ll(&b, cached);
    bs_puts(&b, ",\"computed_tokens\":"); jw_ll(&b, ntok_computed);
    bs_puts(&b, ",\"prefill_ms\":"); jw_double(&b, prefill_ms, 3);
    bs_puts(&b, ",\"decode_ms\":"); jw_double(&b, decode_ms, 3);
    bs_puts(&b, "}}");
    send_json_buf(fd, 200, "OK", &b);
    bs_free(&b); bs_free(&content); bs_free(&chat); jval_free(root);
}

static void handle_connection(int fd) {
    Conn c; c.fd = fd; c.len = 0; c.pos = 0;
    BSBuf line; bs_init(&line, 256);
    if (!conn_getline(&c, &line)) { bs_free(&line); close(fd); return; }
    /* request line */
    char method[16] = "", target[1024] = "";
    {
        char *p = line.s;
        char *sp = strchr(p, ' ');
        if (!sp) { bs_free(&line); close(fd); return; }
        size_t ml = (size_t)(sp - p); if (ml >= sizeof method) ml = sizeof method - 1;
        memcpy(method, p, ml); method[ml] = 0;
        char *q = sp + 1; char *sp2 = strchr(q, ' ');
        size_t tl = sp2 ? (size_t)(sp2 - q) : strlen(q);
        while (tl > 0 && (q[tl - 1] == '\r' || q[tl - 1] == '\n')) tl--;
        if (tl >= sizeof target) tl = sizeof target - 1;
        memcpy(target, q, tl); target[tl] = 0;
    }
    char *qm = strchr(target, '?');
    if (qm) *qm = 0;
    long long content_length = -1;
    int chunked = 0, expect_continue = 0;
    for (;;) {
        if (!conn_getline(&c, &line)) { bs_free(&line); close(fd); return; }
        while (line.len && (line.s[line.len - 1] == '\n' || line.s[line.len - 1] == '\r')) line.s[--line.len] = 0;
        if (line.len == 0) break;
        char *colon = strchr(line.s, ':');
        if (!colon) continue;
        *colon = 0;
        char *val = colon + 1;
        while (*val == ' ' || *val == '\t') val++;
        char *end = val + strlen(val);
        while (end > val && (end[-1] == ' ' || end[-1] == '\t')) *--end = 0;
        if (!strcasecmp(line.s, "Content-Length")) content_length = strtoll(val, NULL, 10);
        else if (!strcasecmp(line.s, "Transfer-Encoding") && strcasestr(val, "chunked")) chunked = 1;
        else if (!strcasecmp(line.s, "Expect") && strcasestr(val, "100-continue")) expect_continue = 1;
    }
    if (expect_continue) {
        const char *cont = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all_sock(fd, cont, strlen(cont));
    }
    BSBuf body; bs_init(&body, 1024);
    if (chunked) {
        for (;;) {
            if (!conn_getline(&c, &line)) break;
            char *p = line.s;
            while (*p == ' ' || *p == '\t') p++;
            unsigned long sz = strtoul(p, NULL, 16);
            if (sz == 0) {
                /* consume trailer lines until blank */
                while (conn_getline(&c, &line)) {
                    int empty = 1;
                    for (uint32_t i = 0; i < line.len; i++)
                        if (line.s[i] != '\r' && line.s[i] != '\n') { empty = 0; break; }
                    if (empty) break;
                }
                break;
            }
            if (!conn_read_into(&c, &body, sz)) break;
            unsigned char cr, lf;
            conn_getbyte(&c, &cr); conn_getbyte(&c, &lf);
        }
    } else if (content_length > 0) {
        if (!conn_read_into(&c, &body, (size_t)content_length)) { bs_free(&body); bs_free(&line); close(fd); return; }
    }
    bs_reserve(&body, 1); body.s[body.len] = 0;
    if (!strcmp(method, "GET")) {
        if (!strcmp(target, "/health") || !strcmp(target, "/v1/health")) handle_health(fd);
        else if (!strcmp(target, "/v1/models") || !strcmp(target, "/models")) handle_models(fd);
        else if (!strcmp(target, "/") || !strcmp(target, "/v1")) {
            BSBuf b; bs_init(&b, 384);
            bs_puts(&b, "{\"service\":\"pulsar-baho-c99\",\"model\":"); jw_cstr(&b, g_model_name);
            bs_puts(&b, ",\"kind\":");
#ifdef MODEL_QWEN35
            jw_cstr(&b, "qwen");
#else
            jw_cstr(&b, "gemma");
#endif
            bs_puts(&b, ",\"endpoints\":[\"/health\",\"/v1/models\",\"/v1/chat/completions\"]}");
            send_json_buf(fd, 200, "OK", &b);
            bs_free(&b);
        } else {
            BSBuf msg; bs_init(&msg, 128);
            bs_puts(&msg, "not found: "); bs_puts(&msg, target);
            send_json_error(fd, 404, "Not Found", msg.s, "not_found_error");
            bs_free(&msg);
        }
    } else if (!strcmp(method, "POST")) {
        if (!strcmp(target, "/v1/chat/completions") || !strcmp(target, "/chat/completions")) {
            handle_chat(fd, body.s, body.len);
        } else {
            BSBuf msg; bs_init(&msg, 128);
            bs_puts(&msg, "not found: "); bs_puts(&msg, target);
            send_json_error(fd, 404, "Not Found", msg.s, "not_found_error");
            bs_free(&msg);
        }
    } else {
        send_json_error(fd, 404, "Not Found", "not found", "not_found_error");
    }
    bs_free(&body); bs_free(&line);
    close(fd);
}

/* ---------------- built-in PBUNDLE1 packer ---------------- */
static void copy_stream_fd(int out_fd, int in_fd, uint64_t nbytes) {
    unsigned char buf[1 << 20];
    uint64_t left = nbytes;
    while (left) {
        size_t want = left < sizeof buf ? (size_t)left : sizeof buf;
        ssize_t r = read(in_fd, buf, want);
        if (r <= 0) die("read failed during pack");
        write_all_fd(out_fd, buf, (size_t)r);
        left -= (uint64_t)r;
    }
}
static void write_zeros(int fd, uint64_t n) {
    static const unsigned char z[4096] = {0};
    while (n) { size_t w = n < sizeof z ? (size_t)n : sizeof z; write_all_fd(fd, z, w); n -= w; }
}
static uint64_t pack_add_payload(int out_fd, const char *path, uint64_t *cur_off, uint64_t *len_out) {
    int in = open(path, O_RDONLY);
    if (in < 0) die("cannot open payload %s: %s", path, strerror(errno));
    struct stat st;
    if (fstat(in, &st) != 0) die("fstat %s failed", path);
    uint64_t len = (uint64_t)st.st_size;
    uint64_t off = *cur_off;
    copy_stream_fd(out_fd, in, len);
    close(in);
    uint64_t padded = (len + PBUNDLE_ALIGN - 1) / PBUNDLE_ALIGN * PBUNDLE_ALIGN;
    write_zeros(out_fd, padded - len);
    *cur_off = off + padded;
    if (len_out) *len_out = len;
    fprintf(stderr, "[pulsar-baho] packed payload %s off=%llu len=%llu\n",
            path, (unsigned long long)off, (unsigned long long)len);
    return off;
}
static int do_pack(const char *out_path, const char *model, const char *tok,
                   const char *cuda_bin, const char *prefix_file) {
    if (!out_path) die("--pack needs an output path");
    if (!model && !tok) die("--pack needs --model and/or --tokenizer");
    PBundleFooter oldf; uint64_t self_size = 0;
    int has_old = pbundle_read_self(&oldf, &self_size);
    uint64_t base_size = self_size;
    if (has_old) {
        uint64_t offs[4] = { oldf.gguf_off, oldf.tok_off, oldf.cuda_off, oldf.snap_off };
        for (int i = 0; i < 4; i++) if (offs[i] && offs[i] < base_size) base_size = offs[i];
    }
    int src = open("/proc/self/exe", O_RDONLY);
    if (src < 0) die("cannot open /proc/self/exe");
    char tmpout[1024];
    snprintf(tmpout, sizeof tmpout, "%s.tmp.%d", out_path, (int)getpid());
    int out = open(tmpout, O_WRONLY | O_CREAT | O_TRUNC, 0755);
    if (out < 0) die("cannot create %s: %s", tmpout, strerror(errno));
    copy_stream_fd(out, src, base_size);
    close(src);
    uint64_t cur = base_size;
    uint64_t pad = (PBUNDLE_ALIGN - (cur % PBUNDLE_ALIGN)) % PBUNDLE_ALIGN;
    if (pad) { write_zeros(out, pad); cur += pad; }
    PBundleFooter f; memset(&f, 0, sizeof f);
    memcpy(f.magic, "PBUNDLE1", 8);
    if (model) f.gguf_off = pack_add_payload(out, model, &cur, &f.gguf_len);
    if (tok) f.tok_off = pack_add_payload(out, tok, &cur, &f.tok_len);
    if (cuda_bin) f.cuda_off = pack_add_payload(out, cuda_bin, &cur, &f.cuda_len);
    if (prefix_file) f.snap_off = pack_add_payload(out, prefix_file, &cur, &f.snap_len);
    f.crc64 = pbundle_fnv(&f, 72);
    write_all_fd(out, &f, sizeof f);
    close(out);
    if (rename(tmpout, out_path) != 0) die("rename %s failed: %s", out_path, strerror(errno));
    chmod(out_path, 0755);
    fprintf(stderr, "[pulsar-baho] wrote %s (gguf=%llu tok=%llu cuda=%llu snap=%llu footer=80)\n",
            out_path, (unsigned long long)f.gguf_len, (unsigned long long)f.tok_len,
            (unsigned long long)f.cuda_len, (unsigned long long)f.snap_len);
    return 0;
}

/* ---------------- usage ---------------- */
static void usage(const char *prog) {
    printf("pulsar-baho %s (pure-C99 single-file Baho v2 server, %s)\n", PULSAR_VERSION,
#ifdef MODEL_QWEN35
           "Qwen3.5-0.8B v2 QAT Q4_0"
#else
           "Gemma-3-270M v2 Q8_0"
#endif
    );
    printf("Usage: %s [options]\n"
           "  (zero-arg run uses embedded PBUNDLE1 payloads from /proc/self/exe)\n"
           "  --backend cpu|cuda       inference backend (default cpu; NEVER auto-CUDA)\n"
           "  --threads N              OpenMP threads (default 2; PULSAR_THREADS/E_THREADS/OMP_NUM_THREADS)\n"
           "  --cpus <list|none>       CPU affinity list e.g. 2,3 (default 2,3 on 4-core aarch64 CPU; PULSAR_CPUS)\n"
           "  --host IP                bind address (default 127.0.0.1)\n"
           "  --port N                 listen port (default %d)\n"
           "  --model FILE             GGUF path (overrides embedded payload)\n"
           "  --tokenizer FILE         tokenizer.json path (overrides embedded payload)\n"
           "  --cuda-bin FILE          CUDA engine binary (overrides embedded payload)\n"
           "  --prefix-file FILE       pre-warmed prefix snapshot (overrides embedded payload)\n"
           "  --warmup-baho-config Y   Baho config.yaml used to build the fixed prefix\n"
           "  --model-name NAME        model id reported by the API (default %s)\n"
           "  --ctx N                  context length (default 2048)\n"
           "  --pack OUT --model GGUF --tokenizer JSON [--cuda-bin BIN] [--prefix-file SNAP]\n"
           "                           built-in llamafile packer (pure C, ~1s)\n"
           "  --dump-prefix OUT.snap --model GGUF --tokenizer JSON --warmup-baho-config CFG\n"
           "                           prefill fixed Baho prefix once and save .snap\n"
           "  --version | --help\n", prog, SERVER_PORT, SERVER_MODEL_NAME);
}

static void on_sigterm(int sig) { (void)sig; g_stop = 1; }

/* ---------------- main ---------------- */
int main(int argc, char **argv) {
    g_start_time = srv_now();
    const char *opt_backend = NULL, *opt_cpus = NULL;
    int opt_threads = 0, opt_port = -1, opt_ctx = 0;
    const char *opt_host = NULL, *opt_model = NULL, *opt_tok = NULL, *opt_cuda = NULL;
    const char *opt_prefix = NULL, *opt_warmcfg = NULL, *opt_model_name = NULL;
    const char *opt_pack = NULL, *opt_dump = NULL;
    for (int i = 1; i < argc; i++) {
        char *arg = argv[i];
        char *eq = NULL;
        if (arg[0] == '-' && arg[1] == '-') {
            eq = strchr(arg, '=');
            if (eq) *eq = 0;
        }
        const char *val = NULL;
#define NEEDVAL() do { if (eq) val = eq + 1; else if (i + 1 < argc) val = argv[++i]; else die("%s needs a value", arg); } while (0)
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) { usage(argv[0]); return 0; }
        else if (!strcmp(arg, "--version")) { printf("pulsar-baho %s\n", PULSAR_VERSION); return 0; }
        else if (!strcmp(arg, "--backend")) { NEEDVAL(); opt_backend = val; }
        else if (!strcmp(arg, "--threads")) { NEEDVAL(); opt_threads = atoi(val); }
        else if (!strcmp(arg, "--cpus")) { NEEDVAL(); opt_cpus = val; }
        else if (!strcmp(arg, "--host")) { NEEDVAL(); opt_host = val; }
        else if (!strcmp(arg, "--port")) { NEEDVAL(); opt_port = atoi(val); }
        else if (!strcmp(arg, "--model")) { NEEDVAL(); opt_model = val; }
        else if (!strcmp(arg, "--tokenizer")) { NEEDVAL(); opt_tok = val; }
        else if (!strcmp(arg, "--cuda-bin")) { NEEDVAL(); opt_cuda = val; }
        else if (!strcmp(arg, "--prefix-file")) { NEEDVAL(); opt_prefix = val; }
        else if (!strcmp(arg, "--warmup-baho-config")) { NEEDVAL(); opt_warmcfg = val; }
        else if (!strcmp(arg, "--model-name")) { NEEDVAL(); opt_model_name = val; }
        else if (!strcmp(arg, "--ctx")) { NEEDVAL(); opt_ctx = atoi(val); }
        else if (!strcmp(arg, "--pack")) { NEEDVAL(); opt_pack = val; }
        else if (!strcmp(arg, "--dump-prefix")) { NEEDVAL(); opt_dump = val; }
        else die("unknown option %s", arg);
#undef NEEDVAL
    }
    if (opt_pack) return do_pack(opt_pack, opt_model, opt_tok, opt_cuda, opt_prefix);

    /* backend / threads / ctx / host / port / model name */
    const char *be = opt_backend;
    if (!be) be = getenv("PULSAR_BACKEND");
    if (!be || !*be) be = "cpu";
    if (strcmp(be, "cpu") && strcmp(be, "cuda")) die("invalid --backend '%s' (want cpu|cuda)", be);
    snprintf(g_backend, sizeof g_backend, "%s", be);
    g_threads = resolve_threads(opt_threads);
    if (opt_ctx > 0) g_ctx = opt_ctx;
    else { const char *e = getenv("E_CTX"); if (e && atoi(e) > 0) g_ctx = atoi(e); }
    if (g_ctx < 256) die("--ctx too small (%d)", g_ctx);
    const char *host = opt_host;
    if (!host) host = getenv("PULSAR_HOST");
    if (!host || !*host) host = "127.0.0.1";
    snprintf(g_host, sizeof g_host, "%s", host);
    g_port = opt_port > 0 ? opt_port : (getenv("PULSAR_PORT") ? atoi(getenv("PULSAR_PORT")) : SERVER_PORT);
    if (opt_model_name && *opt_model_name) snprintf(g_model_name, sizeof g_model_name, "%s", opt_model_name);
    else { const char *e = getenv("PULSAR_MODEL_NAME"); if (e && *e) snprintf(g_model_name, sizeof g_model_name, "%s", e); }

    /* bundle footer */
    PBundleFooter footer; memset(&footer, 0, sizeof footer);
    uint64_t self_size = 0;
    int footer_ok = pbundle_read_self(&footer, &self_size);

    /* resolve model + tokenizer sources */
    const char *model_path = opt_model;
    uint64_t gguf_off = 0, gguf_len = 0;
    int model_embedded = 0;
    if (!model_path) {
        if (footer_ok && footer.gguf_len > 0) {
            model_path = "/proc/self/exe"; gguf_off = footer.gguf_off; gguf_len = footer.gguf_len;
            model_embedded = 1;
        } else die("no --model given and no embedded GGUF payload in this executable");
    }
    const char *tok_path = opt_tok;
    uint64_t tok_off = 0, tok_len = 0;
    int tok_embedded = 0;
    if (!tok_path) {
        if (footer_ok && footer.tok_len > 0) {
            tok_path = "/proc/self/exe"; tok_off = footer.tok_off; tok_len = footer.tok_len;
            tok_embedded = 1;
        } else die("no --tokenizer given and no embedded tokenizer payload in this executable");
    }
    g_bundled = footer_ok && (model_embedded || tok_embedded) ? 1 : 0;

    /* CPU policy (applies to CPU backend and to --dump-prefix/--pack? pack already returned) */
    apply_cpu_policy(opt_cpus, g_backend);

    /* set OpenMP thread count before tokenizer load so its merge-table parse
       can use the configured 2 threads (default 2 everywhere). */
#ifdef _OPENMP
    omp_set_num_threads(g_threads);
#endif
    /* load tokenizer */
    load_tokenizer(tok_path, tok_off, tok_len);

    /* prefix dump mode */
    if (opt_dump) {
        if (!opt_warmcfg) die("--dump-prefix requires --warmup-baho-config <config.yaml>");
        TokIds ids; ti_init(&ids);
        if (build_warmup_prefix_ids(opt_warmcfg, &ids) != 0) die("failed to build warmup prefix from %s", opt_warmcfg);
        int ptok = 0;
        if (ENGINE_INIT(model_path, gguf_off, gguf_len, g_ctx, g_threads, NULL, 0, NULL, &ptok) != 0)
            die("engine init failed");
        double pms = 0.0;
        if (ENGINE_WARMUP(ids.v, (int)ids.len, &pms) != 0) die("warmup_prefix failed");
        if (ENGINE_SAVE(opt_dump) != 0) die("failed to save prefix snapshot %s", opt_dump);
        printf("dump-prefix ok tokens=%zu prefill_ms=%.1f threads=%d ctx=%d out=%s\n",
               ids.len, pms, g_threads, g_ctx, opt_dump);
        fflush(stdout);
        ti_free(&ids);
        return 0;
    }

    /* CUDA setup */
    if (!strcmp(g_backend, "cuda")) {
        if (opt_cuda) {
            g_cuda_buf = read_region(opt_cuda, 0, 0, &g_cuda_len);
        } else if (footer_ok && footer.cuda_len > 0) {
            g_cuda_buf = read_region("/proc/self/exe", footer.cuda_off, footer.cuda_len, &g_cuda_len);
        } else die("--backend cuda requires --cuda-bin or an embedded CUDA payload");
        char child_model_buf[64];
        const char *child_model = model_path;
        if (gguf_off > 0) {
            /* child is fwd35q/gemma3q, so its /proc/self/exe is NOT the packed
               server file: point the CUDA engine at the parent's executable
               (which owns the PBUNDLE1 GGUF payload at gguf_off). */
            snprintf(child_model_buf, sizeof child_model_buf, "/proc/%d/exe", (int)getpid());
            child_model = child_model_buf;
        }
        spawn_cuda_child(child_model, gguf_off, gguf_len);
        fprintf(stderr, "[pulsar-baho] cuda engine spawned pid=%d (%s, %zu bytes)\n",
                (int)g_cuda_pid, opt_cuda ? opt_cuda : "embedded", g_cuda_len);
    }

    /* CPU engine setup + prefix snapshot */
    if (!strcmp(g_backend, "cpu")) {
        void *snap_ptr = NULL; size_t snap_maplen = 0; int snap_fd = -1;
        const char *prefix_file = opt_prefix;
        if (!prefix_file) {
            if (footer_ok && footer.snap_len > 0) {
                snap_ptr = map_region("/proc/self/exe", footer.snap_off, footer.snap_len, &snap_maplen, &snap_fd);
            }
        }
        int ptok = 0;
        int rc = ENGINE_INIT(model_path, gguf_off, gguf_len, g_ctx, g_threads,
                             snap_ptr, snap_ptr ? snap_maplen : 0,
                             prefix_file, &ptok);
        if (snap_ptr) {
            if (rc != 0) { munmap(snap_ptr, snap_maplen); if (snap_fd >= 0) close(snap_fd); }
            else { if (snap_fd >= 0) close(snap_fd); /* keep zero-copy snapshot mapping alive */ }
        }
        if (rc != 0 && prefix_file) die("explicit prefix snapshot rejected: %s", prefix_file);
        if (rc != 0) {
            fprintf(stderr, "[pulsar-baho] WARNING: embedded prefix snapshot rejected; continuing cold\n");
            ptok = 0;
        }
        g_prefix_tokens = ptok;
        g_prefix_warmed = ptok > 0 ? 1 : 0;
        /* optional dynamic warmup from config when no snapshot was loaded */
        if (!g_prefix_warmed && opt_warmcfg) {
            TokIds ids; ti_init(&ids);
            if (build_warmup_prefix_ids(opt_warmcfg, &ids) == 0) {
                double pms = 0.0;
                if (ENGINE_WARMUP(ids.v, (int)ids.len, &pms) == 0) {
                    g_prefix_tokens = (int)ids.len; g_prefix_warmed = 1;
                    fprintf(stderr, "[pulsar-baho] dynamic prefix warmup %zu tokens in %.1f ms\n", ids.len, pms);
                    if (prefix_file && ENGINE_SAVE(prefix_file) == 0)
                        fprintf(stderr, "[pulsar-baho] saved prefix snapshot %s\n", prefix_file);
                }
            }
            ti_free(&ids);
        }
        if (prefix_file && g_prefix_warmed) g_prefix_warmed = 1;
        fprintf(stderr, "[pulsar-baho] CPU engine ready (prefix_warmed=%d tokens=%d)\n",
                g_prefix_warmed, g_prefix_tokens);
    }

    /* bind socket */
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) die("socket() failed: %s", strerror(errno));
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr; memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET; addr.sin_port = htons((uint16_t)g_port);
    if (inet_pton(AF_INET, g_host, &addr.sin_addr) != 1) die("invalid --host '%s'", g_host);
    if (bind(srv, (struct sockaddr *)&addr, sizeof addr) != 0) die("bind %s:%d failed: %s", g_host, g_port, strerror(errno));
    if (listen(srv, 16) != 0) die("listen failed: %s", strerror(errno));
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigterm;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* interrupt accept() so g_stop is observed */
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    double ready_t = srv_now() - g_start_time;
    fprintf(stderr, "[pulsar-baho] listening on %s:%d model=%s backend=%s threads=%d cpus=%s ctx=%d bundled=%s prefix_warmed=%s tokens=%d python_free=true ready_in=%.3fs\n",
            g_host, g_port, g_model_name, g_backend, g_threads, g_cpus, g_ctx,
            g_bundled ? "true" : "false", g_prefix_warmed ? "true" : "false", g_prefix_tokens, ready_t);
    fflush(stderr);
    for (;;) {
        int fd = accept(srv, NULL, NULL);
        if (fd < 0) { if (errno == EINTR) { if (g_stop) break; continue; } continue; }
        handle_connection(fd);
    }
    close(srv);
    stop_cuda_child();
    return 0;
}
