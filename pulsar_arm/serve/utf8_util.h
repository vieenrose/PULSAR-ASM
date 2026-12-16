/* utf8_util.h -- UTF-8 decode-with-replace (Python 'replace' style) and strip */
#ifndef UTF8_UTIL_H
#define UTF8_UTIL_H
#include "bpe_json.h"
#include "unicode_cat_ranges.h"

static void bs_put_fffd(BSBuf *out) { bs_putc(out, (char)0xEF); bs_putc(out, (char)0xBF); bs_putc(out, (char)0xBD); }

/* Decode UTF-8 bytes like Python bytes.decode('utf-8', 'replace'): invalid
   maximal subparts become one U+FFFD each. */
static void bs_append_utf8_replace(BSBuf *out, const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80) { bs_putc(out, (char)c); i++; continue; }
        int len = 0; uint32_t cp = 0;
        if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1F; }
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07; }
        else { bs_put_fffd(out); i++; continue; }
        int ok = 1, consumed = 1;
        for (int j = 1; j < len; j++) {
            if (i + (size_t)j >= n) { ok = 0; break; }
            uint8_t b = s[i + j];
            if ((b & 0xC0) != 0x80) { ok = 0; break; }
            if (j == 1) {
                if (len == 3) {
                    if (c == 0xE0 && b < 0xA0) { ok = 0; break; }
                    if (c == 0xED && b > 0x9F) { ok = 0; break; }
                } else if (len == 4) {
                    if (c == 0xF0 && b < 0x90) { ok = 0; break; }
                    if (c == 0xF4 && b > 0x8F) { ok = 0; break; }
                }
            }
            cp = (cp << 6) | (b & 0x3F);
            consumed = j + 1;
        }
        if (!ok) {
            bs_put_fffd(out);
            i += (size_t)consumed;
        } else {
            bs_put_utf8(out, cp);
            i += (size_t)len;
        }
    }
}

/* Python str.strip() slice on UTF-8 bytes (whitespace = Python isspace set). */
static void utf8_strip_slice(const char *s, size_t len, const char **os, size_t *olen) {
    size_t a = 0, b = len;
    while (a < len) {
        uint32_t cp; int cl = utf8_decode((const uint8_t *)s + a, len - a, &cp);
        if (!cl) cl = 1;
        if (!u_is_space(cp)) break;
        a += (size_t)cl;
    }
    while (b > a) {
        /* find start of last codepoint within [a,b) */
        size_t q = b - 1;
        while (q > a && ((uint8_t)s[q] & 0xC0) == 0x80) q--;
        uint32_t cp; int cl = utf8_decode((const uint8_t *)s + q, b - q, &cp);
        if (!cl) cl = 1;
        if (!u_is_space(cp)) break;
        b = q;
    }
    *os = s + a; *olen = b - a;
}
#endif
