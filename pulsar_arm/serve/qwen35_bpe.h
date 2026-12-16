/* qwen35_bpe.h -- exact pure-C99 Qwen3.5 ByteLevel BPE tokenizer (NFC + GPT-2
   regex pre-tokenizer + min-rank BPE merges + added_tokens), reproducing
   pulsar_arm/serve/pure_tokenizer.py bit-for-bit.  Loads tokenizer.json from a
   memory buffer (mmap or embedded PBUNDLE1 payload) into compact flat C tables;
   the source buffer can be unmapped/freed immediately after qwen35_bpe_init(). */
#ifndef QWEN35_BPE_H
#define QWEN35_BPE_H
#include "tok_core.h"
#include "unicode_cat_ranges.h"
#include "utf8_util.h"

typedef struct {
    TokCore T;
    int32_t byte_id[256];   /* GPT-2 byte-level alphabet -> vocab token id */
    int32_t u2b[324];       /* unicode codepoint -> byte value for decode (-1 = none) */
} QwenBPE;

static int qwen35_bpe_init(QwenBPE *Q, const char *buf, size_t len) {
    if (tc_load(&Q->T, buf, len) != 0) return -1;
    /* _bytes_to_unicode(): bs = printable ranges + missing bytes, cs = same then 256+n */
    int bs[256], cs[256], nb = 0;
    for (int c = 33; c <= 126; c++) bs[nb] = c, cs[nb] = c, nb++;
    for (int c = 161; c <= 172; c++) bs[nb] = c, cs[nb] = c, nb++;
    for (int c = 174; c <= 255; c++) bs[nb] = c, cs[nb] = c, nb++;
    int present[256]; memset(present, 0, sizeof present);
    for (int i = 0; i < nb; i++) present[bs[i]] = 1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!present[b]) { bs[nb] = b; cs[nb] = 256 + n; nb++; n++; }
    }
    int b2cp[256]; for (int i = 0; i < 256; i++) b2cp[i] = -1;
    for (int i = 0; i < nb; i++) b2cp[bs[i]] = cs[i];
    for (int i = 0; i < 324; i++) Q->u2b[i] = -1;
    for (int b = 0; b < 256; b++) {
        int cp = b2cp[b];
        if (cp < 0) return -1;
        if (cp < 324) Q->u2b[cp] = b;
        BSBuf t; bs_init(&t, 8);
        bs_put_utf8(&t, (uint32_t)cp);
        int32_t id = tc_lookup(&Q->T, t.s, t.len);
        bs_free(&t);
        if (id < 0) { fprintf(stderr, "qwen35: byte token %d missing in vocab\n", b); return -1; }
        Q->byte_id[b] = id;
    }
    return 0;
}

/* ---- GPT-2 pre-tokenizer emulation over codepoints ---- */
static int qwen_ci_eq_ascii(uint32_t c, char want) {
    if (c >= 'A' && c <= 'Z') c += 32;
    return c == (uint32_t)want;
}
static size_t qwen_gpt2_match(const uint32_t *s, size_t n, size_t i) {
    uint32_t ch = s[i];
    /* 1) contractions, case-insensitive: 's 't 're 've 'm 'll 'd */
    if (ch == '\'') {
        if (i + 1 < n) {
            uint32_t c1 = s[i + 1];
            if (qwen_ci_eq_ascii(c1, 's') || qwen_ci_eq_ascii(c1, 't') ||
                qwen_ci_eq_ascii(c1, 'm') || qwen_ci_eq_ascii(c1, 'd'))
                return i + 2;
            if (c1 == 'r' || c1 == 'R') {
                if (i + 2 < n && qwen_ci_eq_ascii(s[i + 2], 'e')) return i + 3;
            }
            if (c1 == 'v' || c1 == 'V') {
                if (i + 2 < n && qwen_ci_eq_ascii(s[i + 2], 'e')) return i + 3;
            }
            if (c1 == 'l' || c1 == 'L') {
                if (i + 2 < n && qwen_ci_eq_ascii(s[i + 2], 'l')) return i + 3;
            }
        }
    }
    /* 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (ch != '\r' && ch != '\n' && !u_is_letter(ch) && !u_is_number(ch)) {
        size_t j = i + 1;
        if (j < n && (u_is_letter(s[j]) || u_is_mark(s[j]))) {
            j++;
            while (j < n && (u_is_letter(s[j]) || u_is_mark(s[j]))) j++;
            return j;
        }
    }
    if (u_is_letter(ch) || u_is_mark(ch)) {
        size_t j = i + 1;
        while (j < n && (u_is_letter(s[j]) || u_is_mark(s[j]))) j++;
        return j;
    }
    /* 3) \p{N} exactly one char */
    if (u_is_number(ch)) return i + 1;
    /* 4)  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    {
        size_t j = i;
        if (s[j] == ' ') j++;
        size_t k = j;
        while (k < n) {
            uint32_t c = s[k];
            if (u_is_space(c) || u_is_letter(c) || u_is_mark(c) || u_is_number(c)) break;
            k++;
        }
        if (k > j) {
            while (k < n && (s[k] == '\r' || s[k] == '\n')) k++;
            return k;
        }
    }
    /* 5/6/7) whitespace alternatives */
    if (u_is_space(ch)) {
        size_t run_end = i;
        while (run_end < n && u_is_space(s[run_end])) run_end++;
        for (size_t end = run_end; end > i; end--) {
            if (s[end - 1] == '\r' || s[end - 1] == '\n') return end;
        }
        for (size_t ln = run_end - i; ln >= 1; ln--) {
            size_t end = i + ln;
            if (end >= n || u_is_space(s[end])) return end;
        }
        return run_end;
    }
    return i + 1;
}

static size_t qwen_bpe_merge(QwenBPE *Q, int32_t *k, size_t m) {
    while (m > 1) {
        uint32_t best_rank = 0xFFFFFFFFu;
        size_t bi = 0;
        for (size_t i = 0; i + 1 < m; i++) {
            uint32_t r = 0;
            if (tc_merge_lookup_rank(&Q->T, (uint32_t)k[i], (uint32_t)k[i + 1], &r)) {
                if (r < best_rank) { best_rank = r; bi = i; }
            }
        }
        if (best_rank == 0xFFFFFFFFu) break;
        uint32_t res = tc_merge_result(&Q->T, (uint32_t)k[bi], (uint32_t)k[bi + 1]);
        if (res == 0xFFFFFFFFu) break;
        k[bi] = (int32_t)res;
        if (bi + 2 < m) memmove(&k[bi + 1], &k[bi + 2], (m - bi - 2) * sizeof(int32_t));
        m--;
    }
    return m;
}

/* encode one text segment (NFC normalize -> GPT-2 split -> ByteLevel BPE) */
static void qwen35_encode_segment(QwenBPE *Q, const char *text, size_t len, TokIds *out) {
    if (!len) return;
    /* decode UTF-8 to codepoints */
    uint32_t *cps = (uint32_t *)malloc(sizeof(uint32_t) * (len + 1));
    size_t ncp = 0;
    for (size_t i = 0; i < len;) {
        uint32_t cp; int cl = utf8_decode((const uint8_t *)text + i, len - i, &cp);
        if (!cl) cl = 1;
        cps[ncp++] = cp; i += (size_t)cl;
    }
    /* NFC normalize */
    size_t ncap = ncp * 8 + 32;
    uint32_t *nc = (uint32_t *)malloc(sizeof(uint32_t) * ncap);
    int nn = u_nfc(cps, (int)ncp, nc, (int)ncap);
    free(cps);
    if (nn < 0) { free(nc); return; }
    /* encode normalized codepoints back to UTF-8, keep cp byte offsets */
    BSBuf nb; bs_init(&nb, (uint32_t)(len * 3 + 32));
    uint32_t *offs = (uint32_t *)malloc(sizeof(uint32_t) * ((size_t)nn + 1));
    for (int i = 0; i < nn; i++) {
        offs[i] = nb.len;
        bs_put_utf8(&nb, nc[i]);
    }
    offs[nn] = nb.len;
    int32_t *syms = (int32_t *)malloc(sizeof(int32_t) * (nb.len + 2));
    size_t pos = 0;
    while (pos < (size_t)nn) {
        size_t end = qwen_gpt2_match(nc, (size_t)nn, pos);
        if (end <= pos) end = pos + 1;
        uint32_t b0 = offs[pos], b1 = offs[end];
        size_t ns = 0;
        for (uint32_t bb = b0; bb < b1; bb++) syms[ns++] = Q->byte_id[(uint8_t)nb.s[bb]];
        if (ns > 1) ns = qwen_bpe_merge(Q, syms, ns);
        for (size_t q = 0; q < ns; q++) ti_push(out, syms[q]);
        pos = end;
    }
    free(nc); free(syms); free(offs);
    bs_free(&nb);
}

static void qwen35_encode(QwenBPE *Q, const char *text, size_t len, int add_special_tokens,
                          TokIds *out) {
    (void)add_special_tokens; /* Qwen has no automatic BOS token */
    size_t i = 0, seg_start = 0;
    while (i < len) {
        if (Q->T.add_first[(uint8_t)text[i]]) {
            uint32_t maxl = Q->T.max_addlen;
            if (maxl > len - i) maxl = (uint32_t)(len - i);
            int matched = 0;
            for (uint32_t L = maxl; L >= 1; L--) {
                int32_t id = tc_added_lookup(&Q->T, text + i, L);
                if (id >= 0) {
                    if (i > seg_start) qwen35_encode_segment(Q, text + seg_start, i - seg_start, out);
                    ti_push(out, id);
                    i += L; seg_start = i; matched = 1; break;
                }
            }
            if (matched) continue;
        }
        uint32_t cp; int cl = utf8_decode((const uint8_t *)text + i, len - i, &cp);
        if (!cl) cl = 1;
        i += (size_t)cl;
    }
    if (seg_start < len) qwen35_encode_segment(Q, text + seg_start, len - seg_start, out);
}

static void qwen35_decode(QwenBPE *Q, const int32_t *ids, size_t n, int skip_special, BSBuf *out) {
    BSBuf bytes; bs_init(&bytes, 64);
    for (size_t q = 0; q < n; q++) {
        int32_t id = ids[q];
        if (id < 0 || (uint32_t)id >= Q->T.n_ids) continue;
        uint8_t flags = Q->T.id_flags[id];
        if (!(flags & (TC_FLAG_VOCAB | TC_FLAG_ADDED))) continue;
        if ((flags & TC_FLAG_ADDED) && !(flags & TC_FLAG_VOCAB)) {
            if (bytes.len) { bs_append_utf8_replace(out, (const uint8_t *)bytes.s, bytes.len); bytes.len = 0; }
            if (!(skip_special && (flags & TC_FLAG_SPECIAL)))
                bs_put(out, Q->T.arena + Q->T.id_off[id], Q->T.id_len[id]);
            continue;
        }
        const char *tok = Q->T.arena + Q->T.id_off[id];
        uint32_t tl = Q->T.id_len[id];
        uint32_t p = 0;
        while (p < tl) {
            uint32_t cp; int cl = utf8_decode((const uint8_t *)tok + p, tl - p, &cp);
            if (!cl) cl = 1;
            if (cp < 324 && Q->u2b[cp] >= 0) {
                bs_putc(&bytes, (char)Q->u2b[cp]);
            } else {
                if (bytes.len) { bs_append_utf8_replace(out, (const uint8_t *)bytes.s, bytes.len); bytes.len = 0; }
                bs_put_utf8(out, cp);
            }
            p += (uint32_t)cl;
        }
    }
    if (bytes.len) bs_append_utf8_replace(out, (const uint8_t *)bytes.s, bytes.len);
    bs_free(&bytes);
}

/* Build Qwen chat text (mirrors pure_tokenizer._chat_qwen). */
static void qwen35_chat_text(const char *const *roles, const char *const *contents,
                             int nmsg, int add_gen, int enable_thinking, BSBuf *out) {
    bs_reset(out);
    for (int i = 0; i < nmsg; i++) {
        const char *c = contents[i]; size_t clen = strlen(c);
        const char *cs; size_t cn;
        utf8_strip_slice(c, clen, &cs, &cn);
        bs_puts(out, "<|im_start|>");
        bs_puts(out, roles[i]);
        bs_putc(out, '\n');
        bs_put(out, cs, (uint32_t)cn);
        bs_puts(out, "<|im_end|>\n");
    }
    if (add_gen) {
        if (enable_thinking) {
            bs_puts(out, "<|im_start|>assistant\n\x3cthink\x3e\n");
        } else {
            bs_puts(out, "<|im_start|>assistant\n\x3cthink\x3e\n\n\x3c/think\x3e\n\n");
        }
    }
}
#endif
