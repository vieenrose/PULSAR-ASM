/* tok_core.h -- shared compact loader for Qwen3.5 / Gemma-3 tokenizer.json
   (vocab, added_tokens, merges -> flat string arena + open-addressing tables).
   Pure C99, zero dependencies beyond libc.  Loads from an mmap()ed
   tokenizer.json buffer so the caller can munmap() it immediately after.
   Optimised for fast startup on ARM Cortex-A57 (tight single-pass JSON parse,
   stack buffers for token strings, lazy merge-result resolution). */
#ifndef TOK_CORE_H
#define TOK_CORE_H
#include "bpe_json.h"
#include <time.h>

#define TC_FLAG_VOCAB   1
#define TC_FLAG_ADDED   2
#define TC_FLAG_SPECIAL 4

typedef struct { int32_t *v; size_t len, cap; } TokIds;
static void ti_init(TokIds *t) { t->v = NULL; t->len = t->cap = 0; }
static void ti_free(TokIds *t) { free(t->v); t->v = NULL; t->len = t->cap = 0; }
static void ti_push(TokIds *t, int32_t id) {
    if (t->len == t->cap) {
        size_t nc = t->cap ? t->cap * 2 : 64;
        int32_t *p = (int32_t *)realloc(t->v, nc * sizeof(int32_t));
        if (!p) { fprintf(stderr, "oom ids\n"); exit(1); }
        t->v = p; t->cap = nc;
    }
    t->v[t->len++] = id;
}

typedef struct { uint32_t hash; int32_t id; } TcIdSlot;
typedef struct { uint32_t a, b, rank; } TcMergeSlot;

typedef struct {
    char *arena; size_t alen, acap;
    uint32_t *id_off, *id_len; uint8_t *id_flags; uint32_t n_ids, id_cap;
    TcIdSlot *vtab[2]; uint32_t vmask[2];
    TcIdSlot *atab; uint32_t amask;
    TcMergeSlot *mtab[2]; uint32_t mmask[2];
    uint32_t max_addlen;
    uint8_t add_first[256];
    int32_t unk_id;
} TokCore;

static inline uint32_t tc_fnv(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t w; memcpy(&w, b + i, 4);
        h = (h ^ w) * 16777619u;
    }
    for (; i < n; i++) h = (h ^ b[i]) * 16777619u;
    return h;
}
static uint32_t tc_next_pow2(uint32_t n) {
    uint32_t c = 16;
    while (c < n) c <<= 1;
    return c;
}
static uint32_t tc_arena_put(TokCore *T, const char *s, uint32_t len) {
    if (T->alen + len > T->acap) {
        size_t nc = T->acap ? T->acap : (1u << 20);
        while (nc < T->alen + len) nc *= 2;
        char *p = (char *)realloc(T->arena, nc);
        if (!p) { fprintf(stderr, "oom arena\n"); exit(1); }
        T->arena = p; T->acap = nc;
    }
    uint32_t off = (uint32_t)T->alen;
    if (len) memcpy(T->arena + T->alen, s, len);
    T->alen += len;
    return off;
}
static void tc_ensure_id(TokCore *T, uint32_t id) {
    if (id < T->id_cap) { if (id + 1 > T->n_ids) T->n_ids = id + 1; return; }
    uint32_t nc = T->id_cap ? T->id_cap : 1024;
    while (nc <= id) nc *= 2;
    T->id_off = (uint32_t *)realloc(T->id_off, sizeof(uint32_t) * nc);
    T->id_len = (uint32_t *)realloc(T->id_len, sizeof(uint32_t) * nc);
    T->id_flags = (uint8_t *)realloc(T->id_flags, nc);
    if (!T->id_off || !T->id_len || !T->id_flags) { fprintf(stderr, "oom ids\n"); exit(1); }
    for (uint32_t i = T->id_cap; i < nc; i++) { T->id_off[i] = 0; T->id_len[i] = 0; T->id_flags[i] = 0; }
    T->id_cap = nc;
    if (id + 1 > T->n_ids) T->n_ids = id + 1;
}
static inline int32_t tc_id_lookup_h(const TcIdSlot *tab, uint32_t mask, const TokCore *T,
                                     const char *s, uint32_t len, uint32_t h) {
    if (!tab) return -1;
    uint32_t idx = h & mask;
    for (uint32_t probe = 0; probe <= mask; probe++) {
        int32_t id = tab[idx].id;
        if (id < 0) return -1;
        if (tab[idx].hash == h && T->id_len[id] == len &&
            (len == 0 || !memcmp(T->arena + T->id_off[id], s, len))) return id;
        idx = (idx + 1) & mask;
    }
    return -1;
}
static inline int32_t tc_vocab_lookup(const TokCore *T, const char *s, uint32_t len) {
    uint32_t h = tc_fnv(s, len);
    uint32_t ti = h & 1u;
    return tc_id_lookup_h(T->vtab[ti], T->vmask[ti], T, s, len, h);
}
static inline int32_t tc_added_lookup(const TokCore *T, const char *s, uint32_t len) {
    return tc_id_lookup_h(T->atab, T->amask, T, s, len, tc_fnv(s, len));
}
static inline int32_t tc_lookup_h(const TokCore *T, const char *s, uint32_t len, uint32_t h) {
    uint32_t ti = h & 1u;
    int32_t id = tc_id_lookup_h(T->vtab[ti], T->vmask[ti], T, s, len, h);
    if (id < 0) id = tc_id_lookup_h(T->atab, T->amask, T, s, len, h);
    return id;
}
static inline int32_t tc_lookup(const TokCore *T, const char *s, uint32_t len) {
    return tc_lookup_h(T, s, len, tc_fnv(s, len));
}
static void tc_idtab_init(TcIdSlot *tab, uint32_t cap) {
    for (uint32_t i = 0; i < cap; i++) { tab[i].hash = 0; tab[i].id = -1; }
}
static void tc_idtab_insert_h(TcIdSlot *tab, uint32_t mask, TokCore *T, int32_t id, uint32_t h) {
    const char *s = T->arena + T->id_off[id];
    uint32_t len = T->id_len[id];
    uint32_t idx = h & mask;
    for (uint32_t probe = 0; probe <= mask; probe++) {
        if (tab[idx].id < 0) { tab[idx].hash = h; tab[idx].id = id; return; }
        if (tab[idx].hash == h) {
            int32_t eid = tab[idx].id;
            if (T->id_len[eid] == len && (len == 0 || !memcmp(T->arena + T->id_off[eid], s, len))) {
                tab[idx].id = id; /* duplicate content: last wins */
                return;
            }
        }
        idx = (idx + 1) & mask;
    }
    fprintf(stderr, "id hash table full\n"); exit(1);
}
static void tc_idtab_insert(TcIdSlot *tab, uint32_t mask, TokCore *T, int32_t id) {
    tc_idtab_insert_h(tab, mask, T, id, tc_fnv(T->arena + T->id_off[id], T->id_len[id]));
}
static inline uint32_t tc_pair_hash(uint32_t a, uint32_t b) {
    uint64_t k = ((uint64_t)a << 32) | b;
    return tc_fnv(&k, 8);
}
static inline uint32_t tc_merge_rank_t(const TokCore *T, int ti, uint32_t a, uint32_t b) {
    const TcMergeSlot *tab = T->mtab[ti];
    if (!tab) return 0xFFFFFFFFu;
    uint32_t mask = T->mmask[ti];
    uint32_t h = tc_pair_hash(a, b);
    uint32_t idx = h & mask;
    for (uint32_t probe = 0; probe <= mask; probe++) {
        const TcMergeSlot *s = &tab[idx];
        if (s->a == 0xFFFFFFFFu) return 0xFFFFFFFFu;
        if (s->a == a && s->b == b) return s->rank;
        idx = (idx + 1) & mask;
    }
    return 0xFFFFFFFFu;
}
static inline int tc_merge_lookup_rank(const TokCore *T, uint32_t a, uint32_t b, uint32_t *rank) {
    uint32_t r0 = tc_merge_rank_t(T, 0, a, b);
    uint32_t r1 = tc_merge_rank_t(T, 1, a, b);
    uint32_t r = r0 < r1 ? r0 : r1;
    if (r == 0xFFFFFFFFu) return 0;
    if (rank) *rank = r;
    return 1;
}
static inline uint32_t tc_merge_rank(const TokCore *T, uint32_t a, uint32_t b) {
    uint32_t r;
    return tc_merge_lookup_rank(T, a, b, &r) ? r : 0xFFFFFFFFu;
}
/* lazy merge result: token id of token_string(a) + token_string(b) */
static uint32_t tc_merge_result(const TokCore *T, uint32_t a, uint32_t b) {
    char tmp[2048];
    uint32_t la = T->id_len[a], lb = T->id_len[b];
    if (la + lb >= sizeof tmp) return 0xFFFFFFFFu;
    memcpy(tmp, T->arena + T->id_off[a], la);
    memcpy(tmp + la, T->arena + T->id_off[b], lb);
    int32_t id = tc_lookup(T, tmp, la + lb);
    return id >= 0 ? (uint32_t)id : 0xFFFFFFFFu;
}
static inline void tc_merge_insert_t(TokCore *T, int ti, uint32_t a, uint32_t b, uint32_t rank) {
    uint32_t mask = T->mmask[ti];
    TcMergeSlot *tab = T->mtab[ti];
    uint32_t h = tc_pair_hash(a, b);
    uint32_t idx = h & mask;
    for (uint32_t probe = 0; probe <= mask; probe++) {
        TcMergeSlot *s = &tab[idx];
        if (s->a == 0xFFFFFFFFu) { s->a = a; s->b = b; s->rank = rank; return; }
        if (s->a == a && s->b == b) { s->rank = rank; return; }
        idx = (idx + 1) & mask;
    }
    fprintf(stderr, "merge hash table full (table %d)\n", ti); exit(1);
}

/* ---- tight string decoder into a fixed/owned output buffer ---- */
static int tc_hex4p(const char *p, const char *end, uint32_t *out) {
    if (p + 4 > end) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i]; v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return 0;
    }
    *out = v; return 1;
}
static inline int tc_buf_put_utf8(char *out, uint32_t *o, uint32_t cap, uint32_t cp) {
    if (cp < 0x80) {
        if (*o + 1 >= cap) return 0;
        out[(*o)++] = (char)cp;
    } else if (cp < 0x800) {
        if (*o + 2 >= cap) return 0;
        out[(*o)++] = (char)(0xC0 | (cp >> 6)); out[(*o)++] = (char)(0x80 | (cp & 63));
    } else if (cp < 0x10000) {
        if (*o + 3 >= cap) return 0;
        out[(*o)++] = (char)(0xE0 | (cp >> 12));
        out[(*o)++] = (char)(0x80 | ((cp >> 6) & 63));
        out[(*o)++] = (char)(0x80 | (cp & 63));
    } else {
        if (*o + 4 >= cap) return 0;
        out[(*o)++] = (char)(0xF0 | (cp >> 18));
        out[(*o)++] = (char)(0x80 | ((cp >> 12) & 63));
        out[(*o)++] = (char)(0x80 | ((cp >> 6) & 63));
        out[(*o)++] = (char)(0x80 | (cp & 63));
    }
    return 1;
}
static inline int tc_dec_str(const char *b, size_t n, size_t *pp, char *out, uint32_t cap, uint32_t *olen) {
    size_t p = *pp;
    if (p >= n || b[p] != '"') return 0;
    p++;
    uint32_t o = 0;
    const char *end = b + n;
    while (p < n) {
        unsigned char c = (unsigned char)b[p++];
        if (c == '"') { out[o] = 0; *olen = o; *pp = p; return 1; }
        if (c != '\\') {
            if (o + 1 >= cap) return 0;
            out[o++] = (char)c;
            continue;
        }
        if (p >= n) return 0;
        char e = b[p++];
        switch (e) {
            case '"': if (o + 1 >= cap) return 0; out[o++] = '"'; break;
            case '\\': if (o + 1 >= cap) return 0; out[o++] = '\\'; break;
            case '/': if (o + 1 >= cap) return 0; out[o++] = '/'; break;
            case 'b': if (o + 1 >= cap) return 0; out[o++] = '\b'; break;
            case 'f': if (o + 1 >= cap) return 0; out[o++] = '\f'; break;
            case 'n': if (o + 1 >= cap) return 0; out[o++] = '\n'; break;
            case 'r': if (o + 1 >= cap) return 0; out[o++] = '\r'; break;
            case 't': if (o + 1 >= cap) return 0; out[o++] = '\t'; break;
            case 'u': {
                uint32_t u;
                if (!tc_hex4p(b + p, end, &u)) return 0;
                p += 4;
                if (u >= 0xD800 && u <= 0xDBFF && p + 6 <= n && b[p] == '\\' && b[p + 1] == 'u') {
                    uint32_t lo;
                    if (tc_hex4p(b + p + 2, end, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                }
                if (!tc_buf_put_utf8(out, &o, cap, u)) return 0;
                break;
            }
            default: return 0;
        }
    }
    return 0;
}

/* fast-path string decoder: tight byte loop, falls back to tc_dec_str on '\' */
static inline int tc_dec_str_f(const char *b, size_t n, size_t *pp, char *out, uint32_t cap, uint32_t *olen) {
    size_t p = *pp;
    if (p >= n || b[p] != '"') return 0;
    size_t start = p;
    p++;
    uint32_t o = 0;
    while (p < n) {
        unsigned char c = (unsigned char)b[p++];
        if (c == '"') { out[o] = 0; *olen = o; *pp = p; return 1; }
        if (c == '\\') { *pp = start; return tc_dec_str(b, n, pp, out, cap, olen); }
        if (o + 1 >= cap) return 0;
        out[o++] = (char)c;
    }
    return 0;
}
/* zero-copy JSON string ref for unescaped strings, fallback to tmp buffer */
static inline int tc_dec_str_ref(const char *b, size_t n, size_t *pp,
                                 char *tmp, uint32_t cap, const char **out, uint32_t *olen) {
    size_t p = *pp;
    if (p >= n || b[p] != '"') return 0;
    size_t start = p + 1;
    size_t q = start;
    while (q < n) {
        unsigned char c = (unsigned char)b[q];
        if (c == '"') { *out = b + start; *olen = (uint32_t)(q - start); *pp = q + 1; return 1; }
        if (c == '\\') { *pp = p; return tc_dec_str(b, n, pp, tmp, cap, olen) ? (*out = tmp, 1) : 0; }
        q++;
    }
    return 0;
}
static inline void tc_skip_ws(const char *b, size_t n, size_t *p) {
    while (*p < n && (unsigned char)b[*p] <= 32) (*p)++;
}

/* parse model.vocab object at *pp, advancing past closing '}' */
static int tc_parse_vocab(TokCore *T, const char *b, size_t n, size_t *pp, uint32_t *count) {
    size_t p = *pp;
    if (p >= n || b[p] != '{') return -1;
    p++; tc_skip_ws(b, n, &p);
    char buf[2048];
    uint32_t cnt = 0;
    if (p < n && b[p] != '}') {
        for (;;) {
            tc_skip_ws(b, n, &p);
            uint32_t slen = 0;
            if (!tc_dec_str(b, n, &p, buf, sizeof buf, &slen)) return -1;
            tc_skip_ws(b, n, &p);
            if (p >= n || b[p] != ':') return -1;
            p++; tc_skip_ws(b, n, &p);
            if (p >= n || b[p] < '0' || b[p] > '9') return -1;
            uint32_t id = 0;
            while (p < n && b[p] >= '0' && b[p] <= '9') { id = id * 10 + (uint32_t)(b[p] - '0'); p++; }
            tc_ensure_id(T, id);
            uint32_t off = tc_arena_put(T, buf, slen);
            T->id_off[id] = off; T->id_len[id] = slen; T->id_flags[id] = TC_FLAG_VOCAB;
            cnt++;
            tc_skip_ws(b, n, &p);
            if (p >= n) return -1;
            if (b[p] == ',') { p++; continue; }
            if (b[p] == '}') { p++; break; }
            return -1;
        }
    } else p++;
    *pp = p; *count = cnt;
    return 0;
}

/* parse added_tokens array at pos_added */
static int tc_parse_added(TokCore *T, const char *b, size_t n, size_t pos_added) {
    size_t q = pos_added;
    int nadd = json_count_array(b, n, &q);
    if (nadd < 0) return -1;
    uint32_t cap = tc_next_pow2((uint32_t)nadd * 2 + 1);
    T->atab = (TcIdSlot *)malloc(sizeof(TcIdSlot) * cap);
    T->amask = cap - 1;
    tc_idtab_init(T->atab, cap);
    size_t a = pos_added;
    tc_skip_ws(b, n, &a);
    if (b[a] != '[') return -1;
    a++;
    BSBuf key, content; bs_init(&key, 32); bs_init(&content, 128);
    if (a < n && b[a] != ']') {
        for (;;) {
            tc_skip_ws(b, n, &a);
            if (b[a] != '{') return -1;
            a++;
            tc_skip_ws(b, n, &a);
            long long idv = -1; int special = 0, have_content = 0;
            uint32_t coff = 0, clen = 0;
            if (b[a] != '}') {
                for (;;) {
                    tc_skip_ws(b, n, &a);
                    bs_reset(&key);
                    if (!json_decode_string(b, n, &a, &key)) return -1;
                    tc_skip_ws(b, n, &a);
                    if (a >= n || b[a] != ':') return -1;
                    a++; tc_skip_ws(b, n, &a);
                    if (key.len == 2 && !memcmp(key.s, "id", 2)) {
                        if (!json_parse_int(b, n, &a, &idv)) return -1;
                    } else if (key.len == 7 && !memcmp(key.s, "content", 7)) {
                        bs_reset(&content);
                        if (!json_decode_string(b, n, &a, &content)) return -1;
                        coff = tc_arena_put(T, content.s, content.len);
                        clen = content.len; have_content = 1;
                    } else if (key.len == 7 && !memcmp(key.s, "special", 7)) {
                        if (!json_parse_bool(b, n, &a, &special)) {
                            if (!json_skip_value(b, n, &a)) return -1;
                        }
                    } else {
                        if (!json_skip_value(b, n, &a)) return -1;
                    }
                    tc_skip_ws(b, n, &a);
                    if (a >= n) return -1;
                    if (b[a] == ',') { a++; continue; }
                    if (b[a] == '}') { a++; break; }
                    return -1;
                }
            } else a++;
            if (have_content && idv >= 0) {
                uint32_t id = (uint32_t)idv;
                tc_ensure_id(T, id);
                uint8_t f = T->id_flags[id] & TC_FLAG_VOCAB;
                T->id_off[id] = coff; T->id_len[id] = clen;
                T->id_flags[id] = (uint8_t)(f | TC_FLAG_ADDED | (special ? TC_FLAG_SPECIAL : 0));
                if (clen > T->max_addlen) T->max_addlen = clen;
                if (clen) T->add_first[(uint8_t)T->arena[coff]] = 1;
                tc_idtab_insert(T->atab, T->amask, T, (int32_t)id);
            }
            tc_skip_ws(b, n, &a);
            if (a >= n) return -1;
            if (b[a] == ',') { a++; continue; }
            if (b[a] == ']') { a++; break; }
            return -1;
        }
    }
    bs_free(&key); bs_free(&content);
    return 0;
}

/* parse a range of merge elements into one merge table (table_id 0 or 1,
   ranks encoded as (table_id << 28) | local_index so t0 ranks < t1 ranks). */
static int tc_parse_merges_range(TokCore *T, const char *b, size_t n,
                                 size_t start_p, size_t stop_p, int is_last,
                                 int table_id) {
    size_t p = start_p;
    char sa[2048], sb[2048], sx[2048];
    uint32_t idx = 0;
    for (;;) {
        tc_skip_ws(b, n, &p);
        if (p >= stop_p) break;
        if (is_last && p < n && b[p] == ']') break;
        if (b[p] == '[') {
            p++; tc_skip_ws(b, n, &p);
            const char *pa = NULL, *pb = NULL;
            uint32_t la = 0, lb = 0;
            if (!tc_dec_str_ref(b, n, &p, sa, sizeof sa, &pa, &la)) return -1;
            tc_skip_ws(b, n, &p);
            int ok2 = 1;
            if (p < n && b[p] == ',') {
                p++; tc_skip_ws(b, n, &p);
                if (!tc_dec_str_ref(b, n, &p, sb, sizeof sb, &pb, &lb)) return -1;
                tc_skip_ws(b, n, &p);
                while (p < n && b[p] == ',') {
                    p++; tc_skip_ws(b, n, &p);
                    const char *pt = NULL; uint32_t lt = 0;
                    if (!tc_dec_str_ref(b, n, &p, sx, sizeof sx, &pt, &lt)) { if (!json_skip_value(b, n, &p)) return -1; }
                    tc_skip_ws(b, n, &p);
                    ok2 = 0;
                }
            } else ok2 = 0;
            if (p >= n || b[p] != ']') return -1;
            p++;
            if (ok2) {
                int32_t ida = tc_lookup_h(T, pa, la, tc_fnv(pa, la));
                int32_t idb = tc_lookup_h(T, pb, lb, tc_fnv(pb, lb));
                if (ida >= 0 && idb >= 0)
                    tc_merge_insert_t(T, table_id, (uint32_t)ida, (uint32_t)idb,
                                      ((uint32_t)table_id << 28) | idx);
            }
        } else if (b[p] == '"') {
            const char *px = NULL; uint32_t lx = 0;
            if (!tc_dec_str_ref(b, n, &p, sx, sizeof sx, &px, &lx)) return -1;
            const char *sp = (const char *)memchr(px, ' ', lx);
            if (sp) {
                uint32_t la = (uint32_t)(sp - px), lb = lx - la - 1;
                int32_t ida = tc_lookup_h(T, px, la, tc_fnv(px, la));
                int32_t idb = tc_lookup_h(T, sp + 1, lb, tc_fnv(sp + 1, lb));
                if (ida >= 0 && idb >= 0)
                    tc_merge_insert_t(T, table_id, (uint32_t)ida, (uint32_t)idb,
                                      ((uint32_t)table_id << 28) | idx);
            }
        } else {
            if (!json_skip_value(b, n, &p)) return -1;
        }
        idx++;
        tc_skip_ws(b, n, &p);
        if (p >= stop_p) break;
        if (p < n && b[p] == ',') { p++; continue; }
        if (is_last && p < n && b[p] == ']') break;
        if (!is_last) break;
        return -1;
    }
    return 0;
}
static int tc_parse_merges(TokCore *T, const char *b, size_t n, size_t pos_merges) {
    size_t p = pos_merges;
    tc_skip_ws(b, n, &p);
    if (p >= n || b[p] != '[') return -1;
    p++; tc_skip_ws(b, n, &p);
    if (p >= n) return -1;
    if (b[p] == ']') return 0;
    int is_array = b[p] == '[';
    size_t elems_start = p;
    size_t rem = n - pos_merges;
    uint32_t est = rem > 10000000u ? (uint32_t)(rem / 40) + 1024 : (uint32_t)(rem / 16) + 1024;
    uint32_t cap_full = tc_next_pow2(est);
    uint32_t cap_half = tc_next_pow2((uint32_t)(est / 2) + 1024);
    if (cap_half < 16) cap_half = 16;
    /* find a safe split element boundary near the middle (raw newline outside strings) */
    size_t mid = pos_merges + rem / 2;
    size_t split = 0;
    {
        const char *q = b + mid;
        const char *end = b + n;
        while (q < end) {
            const char *nl = (const char *)memchr(q, '\n', (size_t)(end - q));
            if (!nl) break;
            const char *r = nl + 1;
            while (r < end && (*r == ' ' || *r == '\t' || *r == '\r')) r++;
            if (r < end && (*r == (is_array ? '[' : '"'))) { split = (size_t)(r - b); break; }
            q = nl + 1;
        }
    }
    if (split > elems_start && split < n - 2) {
        int rc0 = 0, rc1 = 0;
        #define TC_INIT_MTAB(ti) do { \
            T->mtab[ti] = (TcMergeSlot *)malloc(sizeof(TcMergeSlot) * cap_half); \
            T->mmask[ti] = cap_half - 1; \
            for (uint32_t _i = 0; _i < cap_half; _i++) { \
                T->mtab[ti][_i].a = 0xFFFFFFFFu; T->mtab[ti][_i].b = 0; T->mtab[ti][_i].rank = 0; } \
        } while (0)
#ifdef _OPENMP
        #pragma omp parallel sections num_threads(2)
        {
            #pragma omp section
            { TC_INIT_MTAB(0); rc0 = tc_parse_merges_range(T, b, n, elems_start, split, 0, 0); }
            #pragma omp section
            { TC_INIT_MTAB(1); rc1 = tc_parse_merges_range(T, b, n, split, n, 1, 1); }
        }
#else
        TC_INIT_MTAB(0); rc0 = tc_parse_merges_range(T, b, n, elems_start, split, 0, 0);
        TC_INIT_MTAB(1); rc1 = tc_parse_merges_range(T, b, n, split, n, 1, 1);
#endif
        #undef TC_INIT_MTAB
        if (rc0 != 0 || rc1 != 0) return -1;
        return 0;
    }
    /* single-thread fallback */
    T->mtab[0] = (TcMergeSlot *)malloc(sizeof(TcMergeSlot) * cap_full);
    T->mmask[0] = cap_full - 1;
    for (uint32_t i = 0; i < cap_full; i++) { T->mtab[0][i].a = 0xFFFFFFFFu; T->mtab[0][i].b = 0; T->mtab[0][i].rank = 0; }
    return tc_parse_merges_range(T, b, n, elems_start, n, 1, 0);
}

static int tc_load(TokCore *T, const char *buf, size_t len) {
    const int _tt = getenv("TOK_TIMING") != NULL;
    clock_t _ca = clock();
    memset(T, 0, sizeof *T);
    T->unk_id = -1;
    size_t pos_added = 0, pos_vocab = 0, pos_merges = 0;
    uint32_t nvocab = 0;
    size_t p = 0;
    tc_skip_ws(buf, len, &p);
    if (p >= len || buf[p] != '{') { fprintf(stderr, "tokenizer: bad JSON root\n"); return -1; }
    p++; tc_skip_ws(buf, len, &p);
    char key[128]; uint32_t klen = 0;
    int done = 0;
    if (p < len && buf[p] != '}') {
        while (!done) {
            tc_skip_ws(buf, len, &p);
            if (!tc_dec_str(buf, len, &p, key, sizeof key, &klen)) { fprintf(stderr, "tokenizer: bad key\n"); return -1; }
            tc_skip_ws(buf, len, &p);
            if (p >= len || buf[p] != ':') return -1;
            p++; tc_skip_ws(buf, len, &p);
            if (klen == 12 && !memcmp(key, "added_tokens", 12)) {
                pos_added = p;
                if (!json_skip_value(buf, len, &p)) return -1;
            } else if (klen == 5 && !memcmp(key, "model", 5)) {
                if (p >= len || buf[p] != '{') return -1;
                p++; tc_skip_ws(buf, len, &p);
                if (p < len && buf[p] != '}') {
                    for (;;) {
                        tc_skip_ws(buf, len, &p);
                        if (!tc_dec_str(buf, len, &p, key, sizeof key, &klen)) return -1;
                        tc_skip_ws(buf, len, &p);
                        if (p >= len || buf[p] != ':') return -1;
                        p++; tc_skip_ws(buf, len, &p);
                        if (klen == 5 && !memcmp(key, "vocab", 5)) {
                            pos_vocab = p;
                            if (tc_parse_vocab(T, buf, len, &p, &nvocab) != 0) { fprintf(stderr, "tokenizer: bad vocab\n"); return -1; }
                        } else if (klen == 6 && !memcmp(key, "merges", 6)) {
                            pos_merges = p;
                            if (pos_vocab && pos_added) { done = 1; break; }
                            if (!json_skip_value(buf, len, &p)) return -1;
                        } else {
                            if (!json_skip_value(buf, len, &p)) return -1;
                        }
                        tc_skip_ws(buf, len, &p);
                        if (p >= len) return -1;
                        if (buf[p] == ',') { p++; continue; }
                        if (buf[p] == '}') { p++; break; }
                        return -1;
                    }
                } else p++;
            } else {
                if (!json_skip_value(buf, len, &p)) return -1;
            }
            if (done) break;
            tc_skip_ws(buf, len, &p);
            if (p >= len) return -1;
            if (buf[p] == ',') { p++; continue; }
            if (buf[p] == '}') { p++; break; }
            return -1;
        }
    }
    if (!pos_vocab) { fprintf(stderr, "tokenizer: missing model.vocab\n"); return -1; }
    if (_tt) fprintf(stderr, "[tok] scan+vocab %.3f (n=%u)\n", (double)(clock()-_ca)/CLOCKS_PER_SEC, nvocab);
    clock_t _cb = clock();

    /* build vocab hash tables (two partitions by hash bit, built in parallel) */
    {
        uint32_t vcap_total = tc_next_pow2(nvocab * 2 + 1);
        uint32_t vcap = vcap_total / 2;
        if (vcap < 16) vcap = 16;
#ifdef _OPENMP
        #pragma omp parallel sections num_threads(2)
        {
            #pragma omp section
            {
                T->vtab[0] = (TcIdSlot *)malloc(sizeof(TcIdSlot) * vcap);
                T->vmask[0] = vcap - 1;
                tc_idtab_init(T->vtab[0], vcap);
                for (uint32_t i = 0; i < T->n_ids; i++)
                    if ((T->id_flags[i] & TC_FLAG_VOCAB) &&
                        ((tc_fnv(T->arena + T->id_off[i], T->id_len[i]) & 1u) == 0))
                        tc_idtab_insert(T->vtab[0], T->vmask[0], T, (int32_t)i);
            }
            #pragma omp section
            {
                T->vtab[1] = (TcIdSlot *)malloc(sizeof(TcIdSlot) * vcap);
                T->vmask[1] = vcap - 1;
                tc_idtab_init(T->vtab[1], vcap);
                for (uint32_t i = 0; i < T->n_ids; i++)
                    if ((T->id_flags[i] & TC_FLAG_VOCAB) &&
                        ((tc_fnv(T->arena + T->id_off[i], T->id_len[i]) & 1u) == 1))
                        tc_idtab_insert(T->vtab[1], T->vmask[1], T, (int32_t)i);
            }
        }
#else
        for (int ti = 0; ti < 2; ti++) {
            T->vtab[ti] = (TcIdSlot *)malloc(sizeof(TcIdSlot) * vcap);
            T->vmask[ti] = vcap - 1;
            tc_idtab_init(T->vtab[ti], vcap);
            for (uint32_t i = 0; i < T->n_ids; i++)
                if ((T->id_flags[i] & TC_FLAG_VOCAB) &&
                    ((tc_fnv(T->arena + T->id_off[i], T->id_len[i]) & 1u) == (uint32_t)ti))
                    tc_idtab_insert(T->vtab[ti], T->vmask[ti], T, (int32_t)i);
        }
#endif
    }
    if (_tt) fprintf(stderr, "[tok] vtab       %.3f\n", (double)(clock()-_cb)/CLOCKS_PER_SEC);
    clock_t _cc = clock();
    if (pos_added) {
        if (tc_parse_added(T, buf, len, pos_added) != 0) { fprintf(stderr, "tokenizer: bad added_tokens\n"); return -1; }
    }
    if (_tt) fprintf(stderr, "[tok] added      %.3f\n", (double)(clock()-_cc)/CLOCKS_PER_SEC);
    clock_t _cd = clock();
    if (pos_merges) {
        if (tc_parse_merges(T, buf, len, pos_merges) != 0) { fprintf(stderr, "tokenizer: bad merges\n"); return -1; }
    }
    if (_tt) fprintf(stderr, "[tok] merges     %.3f\n", (double)(clock()-_cd)/CLOCKS_PER_SEC);
    T->unk_id = tc_lookup(T, "<unk>", 5);
    return 0;
}
#endif
