# pure_tokenizer.py -- zero-dependency (stdlib only, Python 3.6+) tokenizer
# for the two Baho v2 models, loading tokenizer.json directly:
#
#   * Qwen3.5-0.8B : NFC normalizer + GPT-2 regex pre-tokenizer + ByteLevel BPE
#                    (+ added_tokens such as <|im_start|>/<|im_end|>/<think>)
#   * Gemma-3-270M : ' ' -> '\u2581' normalizer + SentencePiece-style BPE with
#                    byte-fallback (<0xXX>) + added_tokens (6415 entries,
#                    incl. <bos>/<start_of_turn>/<end_of_turn> and the long
#                    '\n'/'\t'/'\u2581' run tokens)
#
# No `transformers`, no `tokenizers`, no `regex` module.  The GPT-2 pattern
# from tokenizer.json is re-implemented by hand with unicodedata.category()
# (Python's `re` has no \p{...}).
#
# Chat rendering matches the HF chat templates for string-content messages:
#   * Qwen : "<|im_start|>user\n" + content.trim() + "<|im_end|>\n" ... and a
#            generation prompt "<|im_start|>assistant\n<think>\n\n</think>\n\n"
#            when enable_thinking=False.
#   * Gemma: "<bos>" + "<start_of_turn>user\n" + content.trim() +
#            "<end_of_turn>\n" ... generation prompt "<start_of_turn>model\n".
# These reproduce work/tok/ref_qwen_texts.json / ref_gemma_texts.json exactly
# and, fed through encode(..., add_special_tokens=False), reproduce
# ref_qwen.json / ref_gemma.json token-for-token (verified 30/30).
#
# Encoding note (Gemma): after added-token extraction and the space->'\u2581'
# replacement, BPE merges are applied over the whole remaining segment.
# This matches HF `tokenizers` behaviour for this tokenizer.json (merges
# cannot cross a '\u2581' boundary except into the '\u2581'-led token, and
# '\u2581' runs merge to the run tokens, e.g. "hello  world" ->
# ['hello', '\u2581\u2581', 'world'] and "> </" -> ['>\u2581</']).
from __future__ import print_function

import heapq
import io
import json
import os
import unicodedata


def _cat(ch):
    return unicodedata.category(ch)


def _is_letter(ch):
    return _cat(ch)[0] == 'L'


def _is_number(ch):
    return _cat(ch)[0] == 'N'


def _is_mark(ch):
    return _cat(ch)[0] == 'M'


def _is_space(ch):
    # Unicode \s (Rust regex) -- Python str.isspace covers the same set for
    # the characters occurring in practice (space, \t, \n, \r, \x0b, \x0c,
    # and the Unicode spaces).
    return ch.isspace()


# --------------------------------------------------------------------------
# GPT-2 pre-tokenizer (Qwen pattern), hand-written regex emulation.
# Pattern:
#   (?i:'s|'t|'re|'ve|'m|'ll|'d)
#   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
#   |\p{N}
#   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
#   |\s*[\r\n]+
#   |\s+(?!\S)
#   |\s+
# Alternatives are tried in order at each position, greedily, with the
# backtracking needed for the optional prefix / lookahead alternatives.
# --------------------------------------------------------------------------

_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _gpt2_match(s, i):
    n = len(s)
    ch = s[i]

    # 1) contractions, case-insensitive
    if ch == "'":
        rest = s[i:i + 3].lower()
        for c in _CONTRACTIONS:
            if rest.startswith(c):
                return i + len(c)

    # 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    #    try with the optional prefix character first (regex order)
    if ch not in '\r\n' and not _is_letter(ch) and not _is_number(ch):
        j = i + 1
        if j < n and (_is_letter(s[j]) or _is_mark(s[j])):
            j += 1
            while j < n and (_is_letter(s[j]) or _is_mark(s[j])):
                j += 1
            return j
    if _is_letter(ch) or _is_mark(ch):
        j = i + 1
        while j < n and (_is_letter(s[j]) or _is_mark(s[j])):
            j += 1
        return j

    # 3) \p{N}  (exactly one number character)
    if _is_number(ch):
        return i + 1

    # 4)  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    j = i
    if s[j] == ' ':
        j += 1
    k = j
    while k < n:
        c = s[k]
        if _is_space(c) or _is_letter(c) or _is_mark(c) or _is_number(c):
            break
        k += 1
    if k > j:
        while k < n and s[k] in '\r\n':
            k += 1
        return k

    # 5) \s*[\r\n]+  : whitespace run containing at least one CR/LF; the
    #    match ends just after a CR/LF (greedy \s* backtracks so that the
    #    trailing [\r\n]+ can match).
    if _is_space(ch):
        run_end = i
        while run_end < n and _is_space(s[run_end]):
            run_end += 1
        # largest end <= run_end whose last char is \r or \n, and which
        # leaves a non-empty [\r\n]+ suffix preceded only by whitespace
        for end in range(run_end, i, -1):
            if s[end - 1] in '\r\n':
                # suffix of CR/LF ending at `end`
                m = end
                while m > i and s[m - 1] in '\r\n':
                    m -= 1
                if m > i or end > i:
                    # \s* covers s[i:m] (whitespace if m>i, since the run
                    # is whitespace and the CR/LF streak is whitespace too)
                    return end
        # 6) \s+(?!\S) : whitespace run not followed by a non-whitespace
        for ln in range(run_end - i, 0, -1):
            end = i + ln
            if end >= n or _is_space(s[end]):
                return end
        # 7) \s+
        return run_end

    # Fallback (should be unreachable): consume one char.
    return i + 1


def gpt2_pretokenize(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        j = _gpt2_match(s, i)
        if j <= i:
            j = i + 1
        out.append(s[i:j])
        i = j
    return out


# --------------------------------------------------------------------------
# GPT-2 byte-level alphabet (bytes 0..255 <-> printable unicode chars)
# --------------------------------------------------------------------------

def _bytes_to_unicode():
    bs = (list(range(ord('!'), ord('~') + 1)) + list(range(ord('\xa1'), ord('\xac') + 1)) +
          list(range(ord('\xae'), ord('\xff') + 1)))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict((b, chr(c)) for b, c in zip(bs, cs))


# --------------------------------------------------------------------------
# BPE merging by rank (heap + doubly linked list), stdlib only.
# symbols: list of token strings; ranks: {(a, b): rank}
# --------------------------------------------------------------------------

def bpe_merge(symbols, ranks):
    n = len(symbols)
    if n < 2:
        return list(symbols)
    tok = list(symbols)
    prev = [i - 1 for i in range(n)]
    nxt = [i + 1 if i + 1 < n else -1 for i in range(n)]
    alive = [True] * n

    def pair_rank(i):
        j = nxt[i]
        if j < 0:
            return None
        return ranks.get((tok[i], tok[j]))

    heap = []
    for i in range(n - 1):
        r = ranks.get((tok[i], tok[i + 1]))
        if r is not None:
            heap.append((r, i))
    heapq.heapify(heap)

    while heap:
        r, i = heapq.heappop(heap)
        if not alive[i]:
            continue
        j = nxt[i]
        if j < 0 or not alive[j]:
            continue
        if ranks.get((tok[i], tok[j])) != r:
            continue
        # merge j into i
        tok[i] = tok[i] + tok[j]
        alive[j] = False
        nj = nxt[j]
        nxt[i] = nj
        if nj >= 0:
            prev[nj] = i
        # push refreshed neighbour pairs
        if prev[i] >= 0:
            pr = pair_rank(prev[i])
            if pr is not None:
                heapq.heappush(heap, (pr, prev[i]))
        nr = pair_rank(i)
        if nr is not None:
            heapq.heappush(heap, (nr, i))
    return [tok[i] for i in range(n) if alive[i]]


# --------------------------------------------------------------------------
# Tokenizer loading tokenizer.json
# --------------------------------------------------------------------------

class PureTokenizer(object):
    """Auto-detects Qwen (ByteLevel) vs Gemma (SentencePiece) from the
    pre_tokenizer / normalizer fields of tokenizer.json."""

    def __init__(self, tokenizer_json_path):
        with io.open(tokenizer_json_path, 'r', encoding='utf-8') as f:
            spec = json.load(f)
        self.path = tokenizer_json_path
        model = spec.get('model') or {}
        self.vocab = dict(model.get('vocab') or {})          # token -> id
        self.added = {}                                       # content -> id
        self.added_special = {}                               # content -> bool
        self._added_by_first = {}                             # first char -> [(content, id)] longest first
        for a in spec.get('added_tokens') or []:
            content = a['content']
            self.added[content] = int(a['id'])
            self.added_special[content] = bool(a.get('special'))
        for content, tid in self.added.items():
            if content:
                self._added_by_first.setdefault(content[0], []).append((content, tid))
        for lst in self._added_by_first.values():
            lst.sort(key=lambda ci: -len(ci[0]))

        # id -> token (vocab first, added tokens win on their ids)
        self.id_to_token = {}
        for tok, tid in self.vocab.items():
            self.id_to_token[tid] = tok
        for content, tid in self.added.items():
            self.id_to_token[tid] = content
        self._vocab_ids = set(self.vocab.values())
        self._added_id_to_content = dict((tid, c) for c, tid in self.added.items())

        # merges -> ranks (only pairs whose concatenation is a vocab token)
        self.ranks = {}
        merges = model.get('merges') or []
        for idx, m in enumerate(merges):
            if isinstance(m, list):
                if len(m) != 2:
                    continue
                a, b = m[0], m[1]
            else:
                a, b = m.split(' ', 1)
            if (a + b) in self.vocab or (a + b) in self.added:
                self.ranks[(a, b)] = idx

        self.byte_fallback = bool(model.get('byte_fallback'))
        self.unk_token = model.get('unk_token')

        pre = spec.get('pre_tokenizer') or {}
        norm = spec.get('normalizer') or {}
        self.normalizer_type = norm.get('type')
        pre_type = pre.get('type')
        # Qwen: Sequence[Split(regex), ByteLevel]; Gemma: Split(' ')
        is_bytelevel = False
        if pre_type == 'Sequence':
            for sub in pre.get('pretokenizers') or []:
                if sub.get('type') == 'ByteLevel':
                    is_bytelevel = True
        elif pre_type == 'ByteLevel':
            is_bytelevel = True
        if is_bytelevel:
            self.kind = 'qwen'
        elif self.normalizer_type == 'Replace' or self.byte_fallback:
            self.kind = 'gemma'
        else:
            self.kind = 'qwen' if is_bytelevel else 'gemma'

        if self.kind == 'qwen':
            self._b2u = _bytes_to_unicode()
            self._u2b = dict((v, k) for k, v in self._b2u.items())
        else:
            self._b2u = None
            self._u2b = None

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_file(cls, path):
        return cls(path)

    @classmethod
    def from_dir(cls, directory):
        return cls(os.path.join(directory, 'tokenizer.json'))

    # -- basic properties ----------------------------------------------------
    @property
    def vocab_size(self):
        return len(self.id_to_token)

    def token_id(self, token):
        if token in self.vocab:
            return self.vocab[token]
        return self.added.get(token)

    def convert_ids_to_tokens(self, ids):
        return [self.id_to_token.get(int(i)) for i in ids]

    # -- added-token aware segmentation --------------------------------------
    def _split_added(self, text):
        """Yield ('text', str) / ('added', id) pieces.  Leftmost-longest
        match over added_tokens, grouped by first character."""
        if not text:
            return
        by_first = self._added_by_first
        if not by_first:
            yield ('text', text)
            return
        i = 0
        n = len(text)
        start = 0
        while i < n:
            cands = by_first.get(text[i])
            hit = None
            if cands:
                for content, tid in cands:
                    if text.startswith(content, i):
                        hit = (content, tid)
                        break
            if hit is not None:
                if start < i:
                    yield ('text', text[start:i])
                yield ('added', hit[1])
                i += len(hit[0])
                start = i
            else:
                i += 1
        if start < n:
            yield ('text', text[start:n])

    # -- per-segment encoding -------------------------------------------------
    def _encode_qwen_segment(self, segment):
        segment = unicodedata.normalize('NFC', segment)
        ids = []
        b2u = self._b2u
        for pre in gpt2_pretokenize(segment):
            symbols = [b2u[b] for b in pre.encode('utf-8')]
            if len(symbols) > 1:
                symbols = bpe_merge(symbols, self.ranks)
            for tok in symbols:
                tid = self.vocab.get(tok)
                if tid is None:
                    tid = self.added.get(tok)
                if tid is None:
                    # byte-level symbols are always single chars in vocab;
                    # reaching here means a merge produced an unknown token.
                    raise KeyError('token not in vocab: %r' % (tok,))
                ids.append(tid)
        return ids

    def _encode_gemma_segment(self, segment):
        # normalizer: ' ' (0x20) -> '\u2581'
        segment = segment.replace(' ', '\u2581')
        vocab = self.vocab
        symbols = []
        for ch in segment:
            if ch in vocab:
                symbols.append(ch)
            elif self.byte_fallback:
                for b in bytearray(ch.encode('utf-8')):
                    symbols.append('<0x%02X>' % b)
            elif self.unk_token is not None:
                symbols.append(self.unk_token)
            else:
                raise KeyError('char not in vocab: %r' % (ch,))
        if len(symbols) > 1:
            symbols = bpe_merge(symbols, self.ranks)
        ids = []
        for tok in symbols:
            tid = vocab.get(tok)
            if tid is None:
                tid = self.added.get(tok)
            if tid is None:
                raise KeyError('token not in vocab: %r' % (tok,))
            ids.append(tid)
        return ids

    # -- public encode ---------------------------------------------------------
    def encode(self, text, add_special_tokens=True):
        ids = []
        if self.kind == 'qwen':
            head = []
            enc_seg = self._encode_qwen_segment
        else:
            # Gemma TemplateProcessing post-processor adds <bos> (id 2 when
            # add_special_tokens); the chat text itself already contains
            # <bos> as an added token and is encoded with
            # add_special_tokens=False by encode_chat().
            head = [self.added.get('<bos>', 2)] if add_special_tokens else []
            enc_seg = self._encode_gemma_segment
        for kind, val in self._split_added(text):
            if kind == 'added':
                ids.append(val)
            else:
                ids.extend(enc_seg(val))
        return head + ids

    def __call__(self, text, add_special_tokens=True):
        return self.encode(text, add_special_tokens=add_special_tokens)

    # -- chat rendering ---------------------------------------------------------
    @staticmethod
    def _content_str(content):
        if isinstance(content, str):
            return content
        # list of parts [{'type': 'text', 'text': ...}, ...]
        parts = []
        for item in content or []:
            if isinstance(item, dict):
                if 'text' in item:
                    parts.append(item['text'])
                elif item.get('type') == 'text':
                    parts.append(item.get('text', ''))
            elif isinstance(item, str):
                parts.append(item)
        return ''.join(parts)

    def apply_chat_template(self, messages, add_generation_prompt=True,
                            enable_thinking=False):
        """Render string-content messages exactly like the HF templates
        of Qwen3.5 / Gemma-3 for the (single/multi-turn) text case."""
        if self.kind == 'qwen':
            return self._chat_qwen(messages, add_generation_prompt, enable_thinking)
        return self._chat_gemma(messages, add_generation_prompt)

    def _chat_special_ids(self):
        # not used for rendering (rendering is textual), kept for clarity
        return None

    def _chat_qwen(self, messages, add_generation_prompt, enable_thinking):
        out = []
        msgs = list(messages)
        # leading system message
        if msgs and msgs[0].get('role') == 'system':
            content = self._content_str(msgs[0].get('content')).strip()
            out.append('<|im_start|>system\n' + content + '<|im_end|>\n')
            msgs = msgs[1:]
        for msg in msgs:
            role = msg.get('role')
            content = self._content_str(msg.get('content')).strip()
            if role == 'user':
                out.append('<|im_start|>user\n' + content + '<|im_end|>\n')
            elif role == 'assistant':
                out.append('<|im_start|>assistant\n' + content + '<|im_end|>\n')
            elif role == 'system':
                out.append('<|im_start|>system\n' + content + '<|im_end|>\n')
            else:
                out.append('<|im_start|>' + str(role) + '\n' + content + '<|im_end|>\n')
        if add_generation_prompt:
            if enable_thinking:
                out.append('<|im_start|>assistant\n<think>\n')
            else:
                out.append('<|im_start|>assistant\n<think>\n\n</think>\n\n')
        return ''.join(out)

    def _chat_gemma(self, messages, add_generation_prompt):
        msgs = list(messages)
        first_user_prefix = ''
        if msgs and msgs[0].get('role') == 'system':
            first_user_prefix = self._content_str(msgs[0].get('content')).strip() + '\n\n'
            msgs = msgs[1:]
        out = ['<bos>']
        for idx, msg in enumerate(msgs):
            role = msg.get('role')
            if role == 'assistant':
                role = 'model'
            content = self._content_str(msg.get('content')).strip()
            prefix = first_user_prefix if idx == 0 else ''
            out.append('<start_of_turn>' + str(role) + '\n' + prefix + content + '<end_of_turn>\n')
        if add_generation_prompt:
            out.append('<start_of_turn>model\n')
        return ''.join(out)

    def encode_chat(self, messages, add_generation_prompt=True,
                    enable_thinking=False):
        text = self.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking)
        # The rendered text already carries <bos> (Gemma) / the special
        # tokens (Qwen); encode it verbatim like HF's
        # encode(apply_chat_template(...), add_special_tokens=False).
        return self.encode(text, add_special_tokens=False)

    # -- decode ---------------------------------------------------------
    def decode(self, ids, skip_special_tokens=False):
        if self.kind == 'qwen':
            return self._decode_qwen(ids, skip_special_tokens)
        return self._decode_gemma(ids, skip_special_tokens)

    def _decode_qwen(self, ids, skip_special_tokens):
        out = []
        buf = bytearray()

        def flush():
            if buf:
                out.append(bytes(buf).decode('utf-8', 'replace'))
                del buf[:]

        for i in ids:
            i = int(i)
            content = None
            # added-token ids that are not also plain vocab ids (Qwen)
            if i in self._added_id_to_content and i not in self._vocab_ids:
                content = self._added_id_to_content[i]
            if content is not None:
                flush()
                if not (skip_special_tokens and self.added_special.get(content)):
                    out.append(content)
                continue
            tok = self.id_to_token.get(i)
            if tok is None:
                continue
            if skip_special_tokens and self.added_special.get(tok):
                continue
            for ch in tok:
                b = self._u2b.get(ch)
                if b is not None:
                    buf.append(b)
                else:
                    flush()
                    out.append(ch)
        flush()
        return ''.join(out)

    def _decode_gemma(self, ids, skip_special_tokens):
        out = []
        buf = bytearray()

        def flush():
            if buf:
                out.append(bytes(buf).decode('utf-8', 'replace'))
                del buf[:]

        for i in ids:
            i = int(i)
            tok = self.id_to_token.get(i)
            if tok is None:
                continue
            if len(tok) == 6 and tok.startswith('<0x') and tok.endswith('>'):
                try:
                    buf.append(int(tok[3:5], 16))
                    continue
                except ValueError:
                    pass
            flush()
            if skip_special_tokens and self.added_special.get(tok):
                continue
            out.append(tok.replace('\u2581', ' '))
        flush()
        return ''.join(out)
