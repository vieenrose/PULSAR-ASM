/* gemma3_bpe.h -- exact pure-C99 Gemma-3-270M tokenizer (added_tokens longest
   match, ' ' -> U+2581 normalizer, SentencePiece-style BPE with <0xXX> byte
   fallback), reproducing pulsar_arm/serve/pure_tokenizer.py bit-for-bit. */
#ifndef GEMMA3_BPE_H
#define GEMMA3_BPE_H
#include "tok_core.h"
#include "utf8_util.h"

typedef struct {
    TokCore T;
    int32_t unk_id;
    int32_t bos_id;
} GemmaBPE;

static int gemma3_bpe_init(GemmaBPE *G, const char *buf, size_t len) {
    if (tc_load(&G->T, buf, len) != 0) return -1;
    G->unk_id = G->T.unk_id;
    G->bos_id = tc_added_lookup(&G->T, "<bos>", 5);
    if (G->bos_id < 0) G->bos_id = 2;
    return 0;
}

static size_t gemma3_bpe_merge(GemmaBPE *G, int32_t *k, size_t m) {
    while (m > 1) {
        uint32_t best_rank = 0xFFFFFFFFu;
        size_t bi = 0;
        for (size_t i = 0; i + 1 < m; i++) {
            uint32_t r = 0;
            if (tc_merge_lookup_rank(&G->T, (uint32_t)k[i], (uint32_t)k[i + 1], &r)) {
                if (r < best_rank) { best_rank = r; bi = i; }
            }
        }
        if (best_rank == 0xFFFFFFFFu) break;
        uint32_t res = tc_merge_result(&G->T, (uint32_t)k[bi], (uint32_t)k[bi + 1]);
        if (res == 0xFFFFFFFFu) break;
        k[bi] = (int32_t)res;
        if (bi + 2 < m) memmove(&k[bi + 1], &k[bi + 2], (m - bi - 2) * sizeof(int32_t));
        m--;
    }
    return m;
}

/* encode one text segment: space -> U+2581, per-char or byte-fallback symbols,
   BPE merges over whole segment (matches pure_tokenizer Py3.6/current path). */
static void gemma3_encode_segment(GemmaBPE *G, const char *text, size_t len, TokIds *out) {
    if (!len) return;
    BSBuf seg; bs_init(&seg, (uint32_t)(len * 2 + 16));
    for (size_t i = 0; i < len; i++) {
        if (text[i] == ' ') { bs_putc(&seg, (char)0xE2); bs_putc(&seg, (char)0x96); bs_putc(&seg, (char)0x81); }
        else bs_putc(&seg, text[i]);
    }
    int32_t *syms = (int32_t *)malloc(sizeof(int32_t) * (seg.len * 4 + 8));
    size_t ns = 0;
    size_t p = 0;
    static const char hexd[] = "0123456789ABCDEF";
    while (p < seg.len) {
        uint32_t cp; int cl = utf8_decode((const uint8_t *)seg.s + p, seg.len - p, &cp);
        if (!cl) cl = 1;
        int32_t id = tc_vocab_lookup(&G->T, seg.s + p, (uint32_t)cl);
        if (id >= 0) {
            syms[ns++] = id;
        } else {
            /* byte_fallback: every UTF-8 byte becomes <0xXX> (vocab token) */
            for (int b = 0; b < cl; b++) {
                char tok[8];
                uint8_t v = (uint8_t)seg.s[p + b];
                tok[0] = '<'; tok[1] = '0'; tok[2] = 'x';
                tok[3] = hexd[(v >> 4) & 15]; tok[4] = hexd[v & 15];
                tok[5] = '>'; tok[6] = 0;
                int32_t bid = tc_vocab_lookup(&G->T, tok, 6);
                if (bid < 0) bid = tc_added_lookup(&G->T, tok, 6);
                if (bid < 0) bid = G->unk_id;
                if (bid < 0) { fprintf(stderr, "gemma3: missing byte token %02X\n", v); free(syms); bs_free(&seg); return; }
                syms[ns++] = bid;
            }
        }
        p += (size_t)cl;
    }
    if (ns > 1) ns = gemma3_bpe_merge(G, syms, ns);
    for (size_t i = 0; i < ns; i++) ti_push(out, syms[i]);
    free(syms);
    bs_free(&seg);
}

static void gemma3_encode(GemmaBPE *G, const char *text, size_t len, int add_special_tokens,
                          TokIds *out) {
    if (add_special_tokens) ti_push(out, G->bos_id);
    size_t i = 0, seg_start = 0;
    while (i < len) {
        if (G->T.add_first[(uint8_t)text[i]]) {
            uint32_t maxl = G->T.max_addlen;
            if (maxl > len - i) maxl = (uint32_t)(len - i);
            int matched = 0;
            for (uint32_t L = maxl; L >= 1; L--) {
                int32_t id = tc_added_lookup(&G->T, text + i, L);
                if (id >= 0) {
                    if (i > seg_start) gemma3_encode_segment(G, text + seg_start, i - seg_start, out);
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
    if (seg_start < len) gemma3_encode_segment(G, text + seg_start, len - seg_start, out);
}

static int gemma3_hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void gemma3_decode(GemmaBPE *G, const int32_t *ids, size_t n, int skip_special, BSBuf *out) {
    BSBuf bytes; bs_init(&bytes, 64);
    static const char sp_utf8[3] = {(char)0xE2, (char)0x96, (char)0x81}; /* U+2581 */
    for (size_t q = 0; q < n; q++) {
        int32_t id = ids[q];
        if (id < 0 || (uint32_t)id >= G->T.n_ids) continue;
        uint8_t flags = G->T.id_flags[id];
        if (!(flags & (TC_FLAG_VOCAB | TC_FLAG_ADDED))) continue;
        const char *tok = G->T.arena + G->T.id_off[id];
        uint32_t tl = G->T.id_len[id];
        if (tl == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
            int h1 = gemma3_hexval(tok[3]), h2 = gemma3_hexval(tok[4]);
            if (h1 >= 0 && h2 >= 0) { bs_putc(&bytes, (char)((h1 << 4) | h2)); continue; }
        }
        if (bytes.len) { bs_append_utf8_replace(out, (const uint8_t *)bytes.s, bytes.len); bytes.len = 0; }
        if (skip_special && (flags & TC_FLAG_SPECIAL)) continue;
        /* replace every U+2581 with ASCII space */
        for (uint32_t p = 0; p < tl;) {
            if (p + 3 <= tl && !memcmp(tok + p, sp_utf8, 3)) { bs_putc(out, ' '); p += 3; continue; }
            bs_putc(out, tok[p]); p++;
        }
    }
    if (bytes.len) bs_append_utf8_replace(out, (const uint8_t *)bytes.s, bytes.len);
    bs_free(&bytes);
}

static void gemma3_chat_text(const char *const *roles, const char *const *contents,
                             int nmsg, int add_gen, BSBuf *out) {
    bs_reset(out);
    int start = 0;
    const char *pre_s = NULL; size_t pre_n = 0;
    if (nmsg > 0 && !strcmp(roles[0], "system")) {
        utf8_strip_slice(contents[0], strlen(contents[0]), &pre_s, &pre_n);
        start = 1;
    }
    bs_puts(out, "<bos>");
    for (int i = start; i < nmsg; i++) {
        const char *role = roles[i];
        if (!strcmp(role, "assistant")) role = "model";
        const char *cs; size_t cn;
        utf8_strip_slice(contents[i], strlen(contents[i]), &cs, &cn);
        bs_puts(out, "<start_of_turn>");
        bs_puts(out, role);
        bs_putc(out, '\n');
        if (i == start && pre_s) { bs_put(out, pre_s, (uint32_t)pre_n); bs_puts(out, "\n\n"); }
        bs_put(out, cs, (uint32_t)cn);
        bs_puts(out, "<end_of_turn>\n");
    }
    if (add_gen) bs_puts(out, "<start_of_turn>model\n");
}
#endif
