/* bpe_json.h -- minimal growable byte buffer + streaming JSON helpers for the
   pure-C99 tokenizers (loads tokenizer.json directly from an mmap()ed buffer). */
#ifndef BPE_JSON_H
#define BPE_JSON_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct { char *s; uint32_t len, cap; } BSBuf;

static void bs_init(BSBuf *b, uint32_t cap) {
    if (cap < 16) cap = 16;
    b->s = (char *)malloc(cap);
    if (!b->s) { fprintf(stderr, "oom\n"); exit(1); }
    b->len = 0; b->cap = cap;
}
static void bs_free(BSBuf *b) { free(b->s); b->s = NULL; b->len = b->cap = 0; }
static void bs_reset(BSBuf *b) { b->len = 0; }
static void bs_reserve(BSBuf *b, uint32_t extra) {
    if (b->len + extra <= b->cap) return;
    uint32_t nc = b->cap ? b->cap : 16;
    while (nc < b->len + extra) nc *= 2;
    char *p = (char *)realloc(b->s, nc);
    if (!p) { fprintf(stderr, "oom\n"); exit(1); }
    b->s = p; b->cap = nc;
}
static void bs_put(BSBuf *b, const void *d, uint32_t n) {
    if (!n) return;
    bs_reserve(b, n);
    memcpy(b->s + b->len, d, n); b->len += n;
}
static void bs_putc(BSBuf *b, char c) { bs_reserve(b, 1); b->s[b->len++] = c; }
static void bs_puts(BSBuf *b, const char *s) { bs_put(b, s, (uint32_t)strlen(s)); }
static void bs_put_u32(BSBuf *b, uint32_t v) {
    char t[16]; int n = 0;
    if (v == 0) { bs_putc(b, '0'); return; }
    while (v) { t[n++] = (char)('0' + v % 10); v /= 10; }
    bs_reserve(b, (uint32_t)n);
    for (int i = n - 1; i >= 0; i--) b->s[b->len++] = t[i];
}
static void bs_put_utf8(BSBuf *b, uint32_t cp) {
    if (cp < 0x80) bs_putc(b, (char)cp);
    else if (cp < 0x800) { bs_putc(b, (char)(0xC0 | (cp >> 6))); bs_putc(b, (char)(0x80 | (cp & 63))); }
    else if (cp < 0x10000) {
        bs_putc(b, (char)(0xE0 | (cp >> 12)));
        bs_putc(b, (char)(0x80 | ((cp >> 6) & 63)));
        bs_putc(b, (char)(0x80 | (cp & 63)));
    } else {
        bs_putc(b, (char)(0xF0 | (cp >> 18)));
        bs_putc(b, (char)(0x80 | ((cp >> 12) & 63)));
        bs_putc(b, (char)(0x80 | ((cp >> 6) & 63)));
        bs_putc(b, (char)(0x80 | (cp & 63)));
    }
}
/* decode one UTF-8 codepoint from bytes; returns length (1..4) or 0 on invalid */
static int utf8_decode(const uint8_t *s, size_t n, uint32_t *cp) {
    if (!n) return 0;
    uint8_t c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && n >= 2 && (s[1] & 0xC0) == 0x80) {
        uint32_t v = ((uint32_t)(c & 0x1F) << 6) | (s[1] & 0x3F);
        if (v >= 0x80) { *cp = v; return 2; }
    } else if ((c & 0xF0) == 0xE0 && n >= 3 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        uint32_t v = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        if (v >= 0x800 && !(v >= 0xD800 && v <= 0xDFFF)) { *cp = v; return 3; }
    } else if ((c & 0xF8) == 0xF0 && n >= 4 && (s[1] & 0xC0) == 0x80 &&
               (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) {
        uint32_t v = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
                     ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        if (v >= 0x10000 && v <= 0x10FFFF) { *cp = v; return 4; }
    }
    /* fallback: treat byte as latin-1 so callers make progress */
    *cp = c;
    return 1;
}

static void json_ws(const char *b, size_t n, size_t *p) {
    while (*p < n) {
        char c = b[*p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') (*p)++;
        else break;
    }
}
static int json_hex4(const char *b, size_t n, size_t *p, uint32_t *out) {
    if (*p + 4 > n) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = b[*p + i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return 0;
    }
    *p += 4; *out = v; return 1;
}
/* decode a JSON string at *p (must point at '"') and append decoded UTF-8 to out */
static int json_decode_string(const char *b, size_t n, size_t *p, BSBuf *out) {
    if (*p >= n || b[*p] != '"') return 0;
    (*p)++;
    const char *cur = b + *p;
    const char *end = b + n;
    for (;;) {
        const char *q = (const char *)memchr(cur, '"', (size_t)(end - cur));
        if (!q) return 0;
        const char *bs = (const char *)memchr(cur, '\\', (size_t)(q - cur));
        if (!bs) {
            if (q > cur) bs_put(out, cur, (uint32_t)(q - cur));
            *p = (size_t)(q - b) + 1;
            bs_reserve(out, 1); out->s[out->len] = '\0';
            return 1;
        }
        if (bs > cur) bs_put(out, cur, (uint32_t)(bs - cur));
        cur = bs + 1;
        if (cur >= end) return 0;
        char e = *cur++;
        switch (e) {
            case '"': bs_putc(out, '"'); break;
            case '\\': bs_putc(out, '\\'); break;
            case '/': bs_putc(out, '/'); break;
            case 'b': bs_putc(out, '\b'); break;
            case 'f': bs_putc(out, '\f'); break;
            case 'n': bs_putc(out, '\n'); break;
            case 'r': bs_putc(out, '\r'); break;
            case 't': bs_putc(out, '\t'); break;
            case 'u': {
                uint32_t u;
                size_t qq = (size_t)(cur - b);
                if (!json_hex4(b, n, &qq, &u)) return 0;
                cur = b + qq;
                if (u >= 0xD800 && u <= 0xDBFF && cur + 1 < end && cur[0] == '\\' && cur[1] == 'u') {
                    size_t q2 = (size_t)(cur + 2 - b); uint32_t lo;
                    if (json_hex4(b, n, &q2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                        cur = b + q2;
                    }
                }
                bs_put_utf8(out, u);
                break;
            }
            default: return 0;
        }
    }
}
static int json_skip_string(const char *b, size_t n, size_t *p) {
    if (*p >= n || b[*p] != '"') return 0;
    const char *cur = b + *p + 1;
    const char *end = b + n;
    for (;;) {
        const char *q = (const char *)memchr(cur, '"', (size_t)(end - cur));
        if (!q) return 0;
        const char *bs = (const char *)memchr(cur, '\\', (size_t)(q - cur));
        if (!bs) { *p = (size_t)(q - b) + 1; return 1; }
        cur = bs + 2;
    }
}
static int json_skip_value(const char *b, size_t n, size_t *p);
static int json_skip_container(const char *b, size_t n, size_t *p, char open, char close) {
    if (*p >= n || b[*p] != open) return 0;
    (*p)++;
    json_ws(b, n, p);
    if (*p < n && b[*p] == close) { (*p)++; return 1; }
    for (;;) {
        if (open == '{') {
            json_ws(b, n, p);
            if (!json_skip_string(b, n, p)) return 0;
            json_ws(b, n, p);
            if (*p >= n || b[*p] != ':') return 0;
            (*p)++;
        }
        json_ws(b, n, p);
        if (!json_skip_value(b, n, p)) return 0;
        json_ws(b, n, p);
        if (*p >= n) return 0;
        if (b[*p] == ',') { (*p)++; continue; }
        if (b[*p] == close) { (*p)++; return 1; }
        return 0;
    }
}
static int json_skip_value(const char *b, size_t n, size_t *p) {
    json_ws(b, n, p);
    if (*p >= n) return 0;
    char c = b[*p];
    if (c == '"') return json_skip_string(b, n, p);
    if (c == '{') return json_skip_container(b, n, p, '{', '}');
    if (c == '[') return json_skip_container(b, n, p, '[', ']');
    if (c == 't') { if (*p + 4 <= n && !memcmp(b + *p, "true", 4)) { *p += 4; return 1; } return 0; }
    if (c == 'f') { if (*p + 5 <= n && !memcmp(b + *p, "false", 5)) { *p += 5; return 1; } return 0; }
    if (c == 'n') { if (*p + 4 <= n && !memcmp(b + *p, "null", 4)) { *p += 4; return 1; } return 0; }
    /* number */
    size_t q = *p;
    if (b[q] == '-' || b[q] == '+') q++;
    while (q < n && ((b[q] >= '0' && b[q] <= '9') || b[q] == '.' || b[q] == 'e' || b[q] == 'E' ||
                     b[q] == '+' || b[q] == '-')) q++;
    if (q == *p) return 0;
    *p = q;
    return 1;
}
static int json_parse_int(const char *b, size_t n, size_t *p, long long *out) {
    json_ws(b, n, p);
    if (*p >= n) return 0;
    int neg = 0;
    if (b[*p] == '-') { neg = 1; (*p)++; }
    if (*p >= n || b[*p] < '0' || b[*p] > '9') return 0;
    long long v = 0;
    while (*p < n && b[*p] >= '0' && b[*p] <= '9') { v = v * 10 + (b[*p] - '0'); (*p)++; }
    *out = neg ? -v : v;
    return 1;
}
static int json_parse_bool(const char *b, size_t n, size_t *p, int *out) {
    json_ws(b, n, p);
    if (*p + 4 <= n && !memcmp(b + *p, "true", 4)) { *p += 4; *out = 1; return 1; }
    if (*p + 5 <= n && !memcmp(b + *p, "false", 5)) { *p += 5; *out = 0; return 1; }
    return 0;
}
static int json_count_object(const char *b, size_t n, size_t *p) {
    json_ws(b, n, p);
    if (*p >= n || b[*p] != '{') return -1;
    (*p)++;
    json_ws(b, n, p);
    int cnt = 0;
    if (*p < n && b[*p] == '}') { (*p)++; return 0; }
    for (;;) {
        json_ws(b, n, p);
        if (!json_skip_string(b, n, p)) return -1;
        json_ws(b, n, p);
        if (*p >= n || b[*p] != ':') return -1;
        (*p)++;
        if (!json_skip_value(b, n, p)) return -1;
        cnt++;
        json_ws(b, n, p);
        if (*p >= n) return -1;
        if (b[*p] == ',') { (*p)++; continue; }
        if (b[*p] == '}') { (*p)++; return cnt; }
        return -1;
    }
}
static int json_count_array(const char *b, size_t n, size_t *p) {
    json_ws(b, n, p);
    if (*p >= n || b[*p] != '[') return -1;
    (*p)++;
    json_ws(b, n, p);
    int cnt = 0;
    if (*p < n && b[*p] == ']') { (*p)++; return 0; }
    for (;;) {
        if (!json_skip_value(b, n, p)) return -1;
        cnt++;
        json_ws(b, n, p);
        if (*p >= n) return -1;
        if (b[*p] == ',') { (*p)++; continue; }
        if (b[*p] == ']') { (*p)++; return cnt; }
        return -1;
    }
}
#endif
