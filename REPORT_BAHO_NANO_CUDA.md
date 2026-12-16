# Baho v2 on Jetson Nano (sm_53 CUDA) — pure tokenizer, resident OpenAI server, hardware benchmarks

Date: 2026-12-15/16 (+08). Branch: `baho-v2-jetson-nano` in `vieenrose/PULSAR-ASM`.
Code commits: `1ca1489` (CUDA `sm_53` engines + serve) and CPU-only engine commit in §11/§12.

Locked owner decision (2026-12-15 21:26 +08): primary Nano deployment targets are
**Gemma-3-270M v2 Full Q8_0** (`gemma3_v2_q8_0.gguf`, 272 MB) and
**Qwen3.5-0.8B v2 Q4_0** (`qwen35_v2_q4_0.gguf`, 408 MB), plus the QAT winner
`qwen35_v2_qat_q4_0.gguf` once available on HF (it landed during this session;
benchmarked in §6.3).

Hardware: `picard@picard-desktop` = Jetson Nano Gen1 (Tegra X1, sm_53, CUDA 10.2,
Python 3.6.9), Tailscale `100.84.151.116`. Secondary check on `pesi@ipho-nano`
(§7). No live service on either Nano was stopped or modified; `baho/` in
`baho-ner-ft` was not modified (md5 `config.yaml` `c74bc7c6…`, `app/ner.py`
`1b832991…` before and after; `git status` clean there).

## TL;DR

| Model (GGUF) | joint3 (int) | joint3_surface | surface_exact_np | parse_fail | warm latency Baho p50 / p95 | cold prefill | decode |
|---|---|---|---|---|---|---|---|
| Gemma-3-270M v2 Q8_0 (local conv.) | 21/30 = 0.700 | 19/30 = 0.633 | 24/30 = 0.800 | 0/30 | 4.15 s / 5.43 s | 47.5 tok/s | 11.7 tok/s |
| Gemma-3-270M v2 Q8_0 (HF winner) | 22/30 = 0.733 | 20/30 = 0.667 | 24/30 = 0.800 | 0/30 | 4.15 s / 5.29 s | 47.6 tok/s | 11.7 tok/s |
| Qwen3.5-0.8B v2 PTQ Q4_0 | 25/30 = 0.833 | 22/30 = 0.733 | 26/30 = 0.867 | 0/30 | 6.98 s / 8.49 s | 21.5 tok/s | 8.3 tok/s |
| **Qwen3.5-0.8B v2 QAT Q4_0 (winner)** | **29/30 = 0.967** | **26/30 = 0.867** | **27/30 = 0.900** | **0/30** | 6.85 s / 8.42 s | 21.5 tok/s | 8.3 tok/s |

All four models run **live, unmodified `PESI/baho`** (`BahoNER` from
`/home/luigi/orca/projects/baho-ner-ft/baho/app/ner.py`, only a *copy* of
`config.yaml` pointed at the Nano server — §6.1) on all 30 OOD rows with
**zero parse failures**. Warm latency = rows 3–30 with the fixed-prompt prefix
cache resident (713 Gemma / 701 Qwen cached tokens per request).

## 1. Pure tokenizer (`pulsar_arm/serve/pure_tokenizer.py`)

Zero-dependency (stdlib only, Python 3.6+) tokenizer loading `tokenizer.json`
directly:

- **Qwen3.5**: NFC normalizer + hand-written GPT-2 regex pre-tokenizer
  (Python `re` has no `\p{…}`; alternatives re-implemented with
  `unicodedata.category`, including backtracking for
  `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`, `\s*[\r\n]+`, `\s+(?!\S)`) + ByteLevel BPE
  + `added_tokens`. Chat rendering matches the HF template with
  `enable_thinking=False`.
- **Gemma-3**: `' ' → '▁'` normalizer + SentencePiece-style BPE with
  byte-fallback (`<0xXX>`) + all 6415 `added_tokens` (longest-match scan
  grouped by first char, incl. the `\n`/`\t`/`▁` run tokens). BPE merges are
  applied to the whole normalized segment, which reproduces HF `tokenizers`
  behaviour for this file (e.g. `"hello  world" → ['hello','▁▁','world']`,
  `"> </" → ['>▁</']`). Chat rendering matches the Gemma template
  (`<bos><start_of_turn>user … <end_of_turn>\n<start_of_turn>model\n`).
- BPE merge by rank via heap + linked list (no O(n²) rescans).

**Verification (both laptop CPython and Nano Python 3.6.9):**

| Check | Qwen3.5 | Gemma-3 |
|---|---|---|
| chat text == `work/tok/ref_*_texts.json` | 30/30 | 30/30 |
| token IDs == `work/tok/ref_*.json` (HF `AutoTokenizer`) | **30/30 exact** | **30/30 exact** |
| `decode(encode(text)) == text` round-trip | 30/30 | 30/30 |
| encode time, first prompt, Nano | 0.041 s | 0.054 s |
| load time, Nano | 2.26 s | 4.88 s |

References were the pre-generated fixtures in `work/tok/` (HF-tokenized
`prompts30.json` built from the real Baho template + `StructuredOutputParser`
format instructions).

## 2. Qwen3.5 step-8 parity difference — investigated, not a chunking bug

On `ood_01` (764-token prompt), CPU ref (`fwd35_ref`) and CUDA (`fwd35q`,
`qwen35_v2_q4_0.gguf`) agree on tokens 0–7, then diverge at step 8
(ref margin 1.9955):

| step-8 token | ref logit | CUDA logit | decoded |
|---|---|---|---|
| 125552 (ref #1) | 22.608 | 21.009 | `四個` |
| 96301 (CUDA #1) | 20.612 | 21.448 | `四` |

Decoded generations (first 12 tokens):

- ref: ```` ```json\n{"num_people": "四個大人", " ````
- CUDA: ```` ```json\n{"num_people": "四", "reservation ````

Both are valid JSON prefixes; CUDA then continues with exactly the ref token
stream (`", "reservation_date": …`) shifted by the one-token-shorter surface.
Runs done on `picard-desktop` with `E_DUMP`/`R_DUMP` full logit dumps:

1. **Chunked vs sequential prefill: bit-identical.** `E_PCHUNK=8` (default)
   vs `E_PCHUNK=1` produced *identical* logits for all 20 dumped steps
   (`np.array_equal` per row). There is no prefill-chunking discrepancy to fix.
2. **Ref vs CUDA logits differ from step 0** (RMS ≈ 0.78, cosine ≈ 0.955,
   slope ≈ 0.87) — i.e. the two quantized implementations accumulate
   arithmetic differently (Q8 activations, f16 K/V, split reductions in
   attention/GDN/softmax). Margins on steps 0–7 are large (8.8–15.6) so the
   argmax survives; at step 8 the margin is only 2.0 and the candidates flip
   (each is rank 2 in the other implementation).
3. **Neither matches HF BF16 closely**: teacher-forced HF (fp32 cast of the
   BF16 safetensors) logits differ from *both* by RMS 1.7–2.6 (Q4_0 tied head),
   and HF itself ranks `96301` (15.33) above `125552` (14.64) at step 8.
   CUDA is in fact slightly *closer* to HF than the CPU ref on steps 0–9.
4. `E_HG=0` (k_gemvN path) is irrelevant for Q4_0 weights — `k_q4g` serves
   both paths (outputs bit-identical, as observed).

Conclusion: expected numerical divergence between two independently-rounded
quantized engines, **not a bug**; nothing to fix in `fwd35_sm53.cu` for this.
Real-world impact is measured end-to-end in §6: Qwen PTQ still scores
`num_people` int-exact 30/30 (the `四` surface normalizes to gold int `4`);
only the *surface* metric loses that row (`joint3_surface` 22/30 vs 26/30
for QAT, §6.3). The QAT winner emits `四位` on this row.

Gemma-3 parity was already verified in the prior session (CPU-ref ↔ CUDA
`sm_53`: 10/10 exact tokens for `q4_0`, `q4_q8head`, `q8_0` — task brief).
This session cross-checks: Nano server output == CLI output on `ood_01`,
warm-prefix output == cold output (ood_01 repeated), and `ipho-nano` output
== `picard-desktop` output for both engines (§7) — all identical.

## 3. Resident serve mode + prefix-cache fix

Both engines already had an `E_SERVE=1` stdin/stdout line protocol
(`R <max_new> <nstop> <stops…> <np> <ids…>` → `OK <gout> <prefill_ms>
<decode_ms> <use_cache> <ntok_computed> <ids…>`); verified working on Nano
for both (deterministic repeated requests). Two changes made this session:

1. **Gemma state reset** (`gemma3_sm53.cu`): zero the KV cache on a no-cache
   serve request (previously the cache slots were only overwritten from
   position 0 — stale entries from a longer previous prompt were one kernel
   bug away from being read).
2. **Two-slot prefix cache (both engines)** — a real thrash bug found in the
   first live Baho run: the single-slot snapshot captured the longest
   *consecutive-pair* prefix (715 tok for the English `ood_22→ood_23` pair,
   overwriting the universal 713-token template prefix). The next two
   requests then missed entirely (full 15.5 s prefill) before re-capturing.
   Fix: slot 0 = latest captured prefix, slot 1 = shortest captured prefix;
   lookup tries long, then short. (Truncating a snapshot to a shorter prefix
   is *not* valid for Qwen — GDN/conv state is not prefix-truncatable — hence
   two physical slots.) After the fix, `ood_24`/`ood_25` go from 19.4 s/18.8 s
   to 5.3 s/4.6 s (Gemma) with byte-identical outputs.

Cache behaviour in a Baho sequence: request 1 = cold full prefill;
request 2 = full prefill that captures the shared prefix at its end
(lcp with request 1); requests 3+ = hit (713/701 tokens restored, only the
~30–65-token user delta computed). Reported per-request in the OpenAI
response field `prefix_cache` and in `usage.prompt_tokens_details.cached_tokens`.

## 4. OpenAI server (`pulsar_arm/serve/openai_server.py`)

Python 3.6 stdlib `http.server`, threaded, engine subprocess resident.
Endpoints: `GET /health` (engine pid/uptime/cache stats), `GET /v1/models`,
`POST /v1/chat/completions` (also `/chat/completions` alias). Greedy decoding
only (argmax engines); `temperature`/`service_tier`/unknown fields accepted
and ignored; `stream=true` → 400. `max_tokens` is clamped to
`min(1024, ctx − prompt_tokens)` so a Baho `maxtoken: 2048` can never overrun
the KV cache (Gemma ctx 1024, Qwen ctx 4096). Stop strings: single-token
stops are passed to the engine, all stops also enforced textually;
default stops Qwen `[248046, 248044]`, Gemma `[106, 1]`. Engine death →
one automatic restart+retry, then 502.

Run (Nano):
```sh
python3 serve/openai_server.py --engine-bin ./gemma3q \
  --model models/gemma3_v2_q8_0.gguf \
  --tokenizer serve/tokenizers/gemma3/tokenizer.json \
  --model-name baho-gemma3-270m-v2-q8_0 --port 18080
python3 serve/openai_server.py --engine-bin ./fwd35q \
  --model models/qwen35_v2_qat_q4_0.gguf \
  --tokenizer serve/tokenizers/qwen35/tokenizer.json \
  --model-name baho-qwen35-0.8b-v2-qat-q4_0 --port 18081
```
Tested from the laptop over Tailscale (`http://100.84.151.116:18080/v1`,
`:18081/v1`) with the real `openai` Python client (via BahoNER, §6) and raw
HTTP. Server startup wall to first `/health` 200: Gemma **5.25 s**
(tokenizer load dominates), Qwen **2.77 s**.

## 5. CLI hardware benchmarks (`picard-desktop`, `bench_cli.py`)

One-shot CLI runs on the `ood_01` prompt, N=48, with peak child RSS
(`getrusage`) and a concurrent `tegrastats` sample. Binaries rebuilt on-Nano
with the final sources (`nvcc -O3 -gencode arch=compute_53,code=sm_53
--fmad=false -Xcompiler -fopenmp,-ffp-contract=off`, gemma3q 669 KB,
fwd35q 4.6 MB).

| Model | load | prefill (775/764 tok) | decode | peak RSS (child) | tegrastats RAM max (CLI run) |
|---|---|---|---|---|---|
| Gemma Q8_0 local | 0.75 s | 15.96 s = **48.6 tok/s** | **11.7 tok/s** | 194.7 MB | 1406/3964 MB, GR3D 99% |
| Gemma Q8_0 winner | 0.74 s | 16.27 s = **47.6 tok/s** | **11.7 tok/s** | 194.7 MB | 1464/3964 MB, GR3D 99% |
| Qwen PTQ Q4_0 | 1.19 s | 35.84 s = **21.3 tok/s** | **8.3 tok/s** | 186.0 MB | 1621/3964 MB, GR3D 99% |
| Qwen QAT Q4_0 | 1.19 s | 35.59 s = **21.5 tok/s** | **8.3 tok/s** | 184.0 MB | 1582/3964 MB, GR3D 99% |

State sizes: Gemma KV 36.0 MB (f32, ctx 1024); Qwen 67.3 MB (K/V f16 +
GDN + conv, ctx 4096). Padded GPU weights: Gemma 287.6 MB, Qwen 447.8 MB.
(CLI note: `gemma3q` CLI stops only on `<eos>`=1, so N=48 continues past
`<end_of_turn>` — timing unaffected; the server stops correctly at 106.)

Resident-server memory (after a 30-request Baho run, `/proc/<pid>/status`):

| Run | server python VmHWM | engine VmHWM | tegrastats RAM max (server run) |
|---|---|---|---|
| Gemma local | 310.7 MB | 259.5 MB | 1740/3964 MB |
| Gemma winner | 310.7 MB | 257.0 MB | 1763/3964 MB |
| Qwen PTQ | 186.3 MB | 251.8 MB | 1886/3964 MB |
| Qwen QAT | 186.3 MB | 251.9 MB | 1908/3964 MB |

(Resident engine RSS > CLI RSS because of the two host-side prefix snapshot
buffers; server RSS is mostly the in-memory tokenizer.)

## 6. Live unmodified `PESI/baho` 30-row OOD on the Nano

### 6.1 Method

Harness `pulsar_arm/serve/bench_baho_ood.py` (run from the laptop with
`/var/tmp/ft_slm_270m/.pydeps_venv/bin/python`) imports the real
`BahoNER` + `scripts/normalization.py` read-only and calls
`extract_entities()` per row, sequentially `ood_01…ood_30`, against a freshly
started resident server (§4) over Tailscale. Only a **copy** of
`baho/config.yaml` differs, in exactly 4 lines: model name, `timeout: 180`,
`service_tier: ""` (clears the Gemini flex tier; Baho code treats `""` as
absent), and `api.base_url` → the Nano server. Entities/prompt template are
byte-identical; `maxtoken: 2048` kept (server clamps, §4). The raw LLM string
is captured by wrapping `_get_llm_response` for reporting only — the network
call itself is BahoNER's own.

Scoring (same definitions as `scripts/baho_v2_ft/score_v2.py`):
`joint3` = SUCCESS ∧ `norm_num_people_fixed(pred) == gold_int` ∧
`date_exact` ∧ `norm_phone`; `joint3_surface` replaces the first term with
verbatim surface equality against the HF `Luigi/dinercall-ner-surface` gold
(local file sha256 `9204c57e…`, verified identical texts/dates/phones to the
int file; only the `num_people` representation differs).
`parse_fail` = ResultCode RETRY (JSON parse) or FAILURE (API/empty).
The int-gold file actually lives at `data/ood_baho_stress.jsonl` (the task
brief's `data/dinercall_ner_v2/…` sub-path does not exist).

### 6.2 Results

| Model | joint3 int | joint3_surface | surface_exact_np | np_int | date | phone | parse_fail | Baho latency all p50/p95 | warm (rows 3–30) p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|
| Gemma Q8_0 local | 0.700 | 0.633 | 0.800 | 0.900 | 0.933 | 0.800 | 0.000 | 4.22 s / 13.03 s* | **4.15 s / 5.43 s** |
| Gemma Q8_0 winner | 0.733 | 0.667 | 0.800 | 0.900 | 1.000 | 0.800 | 0.000 | 4.25 s / 12.98 s* | **4.15 s / 5.29 s** |
| Qwen PTQ Q4_0 | 0.833 | 0.733 | 0.867 | 1.000 | 0.967 | 0.867 | 0.000 | 7.03 s / 26.08 s* | **6.98 s / 8.49 s** |
| Qwen QAT Q4_0 | 0.967 | 0.867 | 0.900 | 1.000 | 1.000 | 0.967 | 0.000 | 6.95 s / 25.80 s* | **6.85 s / 8.42 s** |

\* all-rows p95 includes the first two cold-cache rows (19–42 s); the warm
subset is the steady-state number. Server-side per-request example (Qwen QAT):
cold `prefill=35.5 s, decode=4.9 s` → warm hit `cached=701, computed≈45 tok,
prefill=2.2 s, decode=4.6 s`. Cache stats over each 30-run: 28/30 hits,
19,628–19,964 cached prompt tokens reused.

### 6.3 QAT winners on device

At first HF check (~23:20) `qat_v2_winners/` did not yet exist in
`Luigi/baho-ner-v2-staging-private` (model repo). After Worker A uploaded
them, both GGUFs were downloaded **directly onto `picard-desktop`**
(HF token passed via an ephemeral mode-600 file, deleted immediately after;
token never printed/logged) and sha256-verified:

- `qwen35_v2_qat_q4_0.gguf` — 426,981,888 B,
  sha256 `dfe168264a0ec262e44b6e3baaae1757d2c19997fda0e0e181f62e2ed6480e19` ✓
- `gemma3_v2_qat_q8_0.gguf` — 285,033,312 B,
  sha256 `5e2a83b552b0d7da61e08693545b8525f2d8d18cf62f052bcbaa8227388fe1f4` ✓
  (same size as our local conversion but different bytes, sha256
  `c191739e…`; on-device it differs on 2/30 raw outputs and gains ood_14
  date-exact: joint3 0.733 vs 0.700, date 1.000 vs 0.933.)

Qwen QAT vs PTQ on the Nano: raw outputs differ on 9/30 rows;
joint3 29/30 vs 25/30, `surface_exact_np` 27/30 (0.900 — exactly Worker A's
claimed HF surface score) vs 26/30, date 30/30 vs 29/30, phone 29/30 vs 26/30.
Its only joint3 failure is `ood_29`: gold phone is `""` (the spoken
`零九八七六五四三二一零` is 11 digits) and the model emits the 11-digit
`09876543210`. QAT surface-only misses: `ood_01` (`四位` vs gold `四個大人`),
`ood_21` (`for 6 adults` vs `6 adults`), `ood_28` (`for 3 people` vs
`3 peoples`). PTQ surface misses additionally `ood_10`, `ood_24`.

Failure notes for the other models (joint3 failures):
- **Gemma (both)**: `ood_04` phone false-extract (11-digit spoken number,
  gold `""`), `ood_09` `num_people="一把"` false extract, `ood_12` date put
  in `num_people` + phone missed, `ood_15/27/28` phone missed (dotted/spaced
  numbers), `ood_23` English “table for 2” missed, `ood_29` phone
  false-extract (11-digit spoken). Local conversion additionally `ood_14`
  date spacing (`6月1日 中午12點` vs gold `6月1日的中午12點`).
- **Qwen PTQ**: `ood_04` phone false-extract, `ood_06` landline
  `0223250531` hallucinated (gold `""`), `ood_17` `0812345678` hallucinated
  (gold `""`), `ood_28` date `next Tuesday at 8pm` vs gold `next Tuesday 8pm`,
  `ood_29` phone false-extract.

## 7. `ipho-nano` coexistence check

State before: `/` 252 MB free (99%), `/mnt/usbdisk/7EF9-2875` (VFAT) 5.4 GB
free; Mem 3.9 GB, ~1.0 GB available; live: `pt_v21_serve` :8090 (pid 3568),
`phone/server.py` (pid 3968), Orca server (pid 4604) — untouched throughout.
Temporary staging dir created on the USB disk via `sudo` (VFAT mount is
root-owned 755 for pesi; `chmod` is a no-op on VFAT), GGUFs streamed there
(md5 verified), engines run **sequentially**, 48-token prompt, N=4:

| Engine | fill/load | prefill | decode | output (== picard) | tegrastats RAM max |
|---|---|---|---|---|---|
| `gemma3q` Q8_0 | load 6.52 s (USB fill 5.92 s) | 61.0 tok/s | 12.5 tok/s | `63529 7604 62190 236918` ✓ | 3186/3965 MB, GR3D 99% |
| `fwd35q` Q4_0 | repack 17.6 s (USB) | 19.9 tok/s | 8.0 tok/s | `198 12 220 110934` ✓ | 3277/3965 MB, GR3D 99% |

After each run: same live PIDs, ports 8090/6768 still listening, available RAM
≥ 1.13 GB. Staging directory and all temp files removed afterwards
(USB back to 5.4 GB free; only the pre-existing `aec/lfm3/personal` remain).

## 8. Files in this commit

- `pulsar_arm/serve/pure_tokenizer.py` — new (§1)
- `pulsar_arm/serve/openai_server.py` — new (§4)
- `pulsar_arm/serve/bench_baho_ood.py` — new harness (§6.1)
- `pulsar_arm/serve/bench_cli.py` — new CLI benchmark wrapper (§5)
- `pulsar_arm/gemma3_nano/gemma3_sm53.cu` — Gemma engine incl. serve mode,
  KV reset + two-slot prefix cache (§3)
- `pulsar_arm/gemma3_nano/gemma3_cpu.c` — new CPU-only engine (ARM64 NEON /
  x86_64 AVX2 / scalar, serve mode + two-slot prefix cache) (§12)
- `pulsar_arm/gemma3_nano/gemma3_ref.c`,
  `pulsar_arm/gemma3_nano/convert_gemma3_gguf.py` — prior-session Gemma
  ref/converter (already on Nano)
- `pulsar_arm/bonsai2/fwd35_sm53.cu` — Qwen engine: two-slot prefix cache (§3)
  on top of the prior NOHAD/Q4_0 serve work
- `pulsar_arm/bonsai2/fwd35_ref.c`,
  `pulsar_arm/qwen35_hunyuan/convert_hf_pq2.py` — prior-session NOHAD/Q4_0
  conversion support (unchanged this session; included as-is on this branch)
- `REPORT_BAHO_NANO_CUDA.md` — this report

Scratch (`work/`, benchmark logs/JSONs, Nano-side test copies) was removed
before commit; no weights, no secrets in the tree. Tokenizer fixtures
(`tokenizer.json` for both models) must be staged next to the server on the
Nano (`serve/tokenizers/{qwen35,gemma3}/`) — they are model assets, not
committed here.

## 9. Reproduce (Nano)

```sh
# build (on the Nano)
nvcc -O3 -gencode arch=compute_53,code=sm_53 --fmad=false \
  -Xcompiler -fopenmp,-ffp-contract=off -I pulsar_arm/bonsai2 \
  -o gemma3q pulsar_arm/gemma3_nano/gemma3_sm53.cu -lgomp
nvcc -O3 -gencode arch=compute_53,code=sm_53 --fmad=false \
  -Xcompiler -fopenmp,-ffp-contract=off \
  -o fwd35q pulsar_arm/bonsai2/fwd35_sm53.cu -lgomp
# tokenizer check (30/30 vs HF refs), server, benchmarks: see §1/§4/§5/§6.1
```

## 10. Caveats

- Greedy only; no streaming; single-request-at-a-time engine (HTTP threads
  queue on the engine lock).
- `max_tokens` above the ctx headroom is clamped by the server (§4), so a
  client asking for 2048 tokens on Gemma gets ≤249 — by design.
- Baho latency p50/p95 are client-measured (prompt build + HTTP + parse);
  server-log `prefill_ms`/`decode_ms` are in the raw logs (§6.2 example).
- Qwen PTQ `num_people` surface on `ood_01` is `四` (int-correct); if surface
  fidelity matters, deploy the QAT winner (§6.3) — it emits `四位` there and
  wins or ties every metric in the table above.
- ipho-nano numbers are short-prompt coexistence checks only (USB load
  dominates); steady-state serving is measured on `picard-desktop` (§5/§6).

## 11. Push

Pushed to `vieenrose/PULSAR-ASM` branch `baho-v2-jetson-nano`:
CUDA code commit `1ca14895030923c247707e09e880f1ac382b6ec1`, CPU-only engine
commit `a15ee40731b7a4fee1aee584de0e3ba7689cf8db` (`gemma3_cpu.c`), and this
`REPORT_BAHO_NANO_CUDA.md` §12 update commit on top.

## 12. CPU-Only Engine (`gemma3_cpu.c` — ARM64 NEON + x86_64 AVX2)

Unified 100% `PULSAR-ASM` stack: the **same single GGUF**
`gemma3_v2_q8_0.gguf` (285,033,312 B, sha256
`5e2a83b552b0d7da61e08693545b8525f2d8d18cf62f052bcbaa8227388fe1f4`, HF winner)
and the **same** `openai_server.py` + `pure_tokenizer.py` run on CUDA
(`gemma3q`) and CPU-only (`gemma3_cpu`). Zero new dependencies (C99 + OpenMP,
no GPU, no `llama.cpp`).

Implementation (`pulsar_arm/gemma3_nano/gemma3_cpu.c`):
- Exact `PULSAR-ASM` GGUF loader (per-tensor `Q8_0` / `Q4_0` / `q4_q8head`,
  tied `embed_tokens`/`lm_head`, 18 layers, `E=640`, `FF=2048`, `H=4/1`,
  `HD=256`, sliding 512 / global 5:1, dual RoPE, Gemma-3 `(1+w)` RMSNorm,
  GeGLU `gelu_tanh`).
- `lm_head` (`262144×640`) is computed **only** on the final prefill token and
  decode tokens; intermediate prefill tokens skip it.
- 4-row register-blocked `Q8_0×Q8_0` / `Q4_0×Q8_0` GEMV + OpenMP over row
  groups: ARMv8.0 NEON (`vld1q_s8` + `vmlal_s8` int16 accumulators, pairwise
  widen `vpadalq_s16`, `fmaf(d_w*d_x, s)`; no `sdot` required on Cortex-A57),
  optional `__ARM_FEATURE_DOTPROD` (`vdotq_s32`), x86_64 AVX2
  (`_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`), and a
  portable scalar fallback. `E_CTX` default 1024, `E_THREADS` / OpenMP.
- Identical `E_SERVE=1` line protocol and two-slot KV prefix cache as
  `gemma3_sm53.cu` (slot 0 latest, slot 1 shortest; long→short lookup;
  full KV zeroing on no-cache requests). No server changes required.

Build commands (verified):
```sh
# x86_64 AVX2 (laptop: Intel Core Ultra 7 155H, gcc 15.2.0)
gcc -O3 -march=native -fopenmp -ffp-contract=off -I pulsar_arm/bonsai2 \
    -o /tmp/gemma3_cpu_x86 pulsar_arm/gemma3_nano/gemma3_cpu.c -lm
# Jetson Nano ARM64 Cortex-A57 NEON (picard-desktop, gcc 8.4.0)
gcc -O3 -mcpu=cortex-a57 -fopenmp -ffp-contract=off -I pulsar_arm/bonsai2 \
    -o ~/pulsar-baho/gemma3_cpu ~/pulsar-baho/pulsar_arm/gemma3_nano/gemma3_cpu.c -lm
```

### 12.1 Greedy parity (10/10 exact, cold + warm-prefix)

Prompt `prompts_gemma_ood01.ids` (775 tokens), `gemma3_v2_q8_0.gguf` (HF winner),
N=10. Expected token IDs: `14937 3744 236779 21991 1083 623 238134 237629 68350 827`.

| Host / ISA | `gemma3_cpu` cold CLI | vs `gemma3_ref` | vs `gemma3q` CUDA | warm-prefix serve (3× same `R`, req2 `use_cache=1 ntok=1`) |
|---|---|---|---|---|
| Jetson Nano ARM64 Cortex-A57 NEON (4 thr) | 10/10 exact | 10/10 exact | 10/10 exact | 10/10 exact, 2nd request `use_cache=0` capture, 3rd hit `use_cache=1`, `ntok_computed=1`, prefill 133.0 ms, decode 1086.0 ms |
| Laptop x86_64 AVX2+FMA (4 thr) | 10/10 exact | 10/10 exact | same sequence (CUDA ref on Nano 10/10) | 10/10 exact, 3rd hit `use_cache=1`, `ntok_computed=1`, prefill 31.9 ms, decode 237.5 ms |

CLI cold telemetry (N=48, HF winner):

| Host / CPU | Threads | cold prefill (775 tok) | decode (47 tok) |
|---|---:|---|---|
| Jetson Nano Gen1, 4× ARM Cortex-A57 @ 1.47 GHz (ARMv8.0 NEON, no dotprod), gcc 8.4.0 | 4 | **37.50 s = 20.67 tok/s** | **5.68 s = 8.27 tok/s** |
| Laptop Intel Core Ultra 7 155H (x86_64 AVX2+FMA), gcc 15.2.0 | 4 | **8.54 s = 90.70 tok/s** | **1.26 s = 37.37 tok/s** |

(Laptop prefill varies with the CPU governor/background load: server cold request
measured 13.64 s / 56.8 tok/s; the N=48 CLI run above is the reported number.)

### 12.2 Live unmodified `PESI/baho` 30-row OOD — both CPU-only hardware targets

Method identical to §6.1: unmodified `BahoNER.extract_entities` from
`PESI/baho` (`baho/` submodule untouched at `9a7f758`), only a copy of
`config.yaml` differs in model name, `timeout: 180`, `service_tier: ""` and
`api.base_url`; all 30 `ood_surface` rows scored with canonical
`normalization.py` int + HF surface gold.

Server command (both hosts):
```sh
E_THREADS=4 python3 serve/openai_server.py --engine-bin ./gemma3_cpu \
  --model models/gemma3_v2_q8_0.gguf \
  --tokenizer serve/tokenizers/gemma3/tokenizer.json \
  --model-name baho-gemma3-270m-v2-q8_0-cpu --port 18082
```

| Model / host | joint3 (int) | joint3_surface | surface_exact_np | np_int | date | phone | parse_fail | warm Baho p50 / p95 (rows 3–30) | cold first 2 requests | server VmHWM / engine VmHWM |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **Gemma-3-270M `Q8_0` CPU-only — Jetson Nano ARM64 Cortex-A57 NEON** (4 thr, 0% GPU) | **23/30 = 0.7667** | **18/30 = 0.6000** | 23/30 = 0.7667 | 28/30 = 0.9333 | 28/30 = 0.9333 | 24/30 = 0.8000 | **0/30 (0.0)** | **6.802 s / 8.444 s** | 43.00 s / 42.09 s | 317,848 kB / 371,820 kB (310 / 363 MiB) |
| **Gemma-3-270M `Q8_0` CPU-only — x86_64 AVX2+FMA** (Intel Core Ultra 7 155H, 4 thr, 0% GPU) | **22/30 = 0.7333** | **17/30 = 0.5667** | 22/30 = 0.7333 | 27/30 = 0.9000 | 27/30 = 0.9000 | 24/30 = 0.8000 | **0/30 (0.0)** | **1.936 s / 2.823 s** | 15.14 s / 13.06 s | 297,448 kB / 372,568 kB (290 / 364 MiB) |

Both CPU runs used **0% GPU** (Nano `tegrastats`: 649 samples, `GR3D_FREQ`
always `0`; RAM max 1480/3964 MB). Prefix cache: 28/30 hits on each host,
19,964 cached prompt tokens reused (713-token fixed Baho prefix captured once);
server-side warm example (Nano): `prompt=758 cached=713 use_cache=True
prefill=2405.2ms decode=4597.5ms total=7060.8ms`; x86: `prompt=753
cached=713 prefill=758.1ms decode=1356.6ms total=2126.5ms`. Cold server request
(Nano): `prompt=775 prefill=37586.5ms decode=5082.4ms gen=43 total=42726.3ms`;
(x86): `prompt=775 prefill=13636.2ms decode=1262.6ms gen=43 total=14911.8ms`.

CPU outputs differ from the CUDA table (§6.2) on a few borderline OOD rows
(e.g. `ood_14` date spacing, `ood_02` one phone digit, `ood_23` people span)
because the attention `q·k` float reductions are SIMD-reordered differently
on AVX2 vs NEON vs scalar ref; all three agree 10/10 exact on the
`prompts_gemma_ood01.ids` parity prompt (§12.1). The CPU engine keeps the
exact same Q8_0 weights and tokenizer/server, with zero parse failures and
sub-second-to-few-second warm latency on both CPU-only targets.

## 13. Python-Free Single-File `pulsar-baho` (PBUNDLE1) — Qwen3.5-0.8B `Q4_0` QAT + Gemma-3-270M `Q8_0`

Date: 2026-12-16 (+08). Branch: `baho-v2-jetson-nano` (`vieenrose/PULSAR-ASM`).
Deliverable: one pure-C99 executable per model/arch (zero Python, zero pip, zero
compiler, zero runtime extraction), **llamafile-style self-appended `PBUNDLE1`
payloads** (4096-byte aligned + 80-byte footer at EOF) with a built-in `--pack`
mode, **CPU-only 2-core / 2-thread default everywhere**, and **manual CUDA
opt-in (`--backend cuda` / `PULSAR_BACKEND=cuda`) only** from the exact same
single file on Jetson Nano `aarch64` (`GR3D_FREQ 0%` in CPU mode).

### 13.1 Architecture implemented

- **Pure-C99 HTTP/1.1 OpenAI server** `pulsar_arm/serve/pulsar_baho.c` (compiled
  `-DMODEL_QWEN35` / `-DMODEL_GEMMA3` for the two thin targets; zero Python):
  embedded `fwd35_cpu.c` / `gemma3_cpu.c`, pure-C99 tokenizers, and
  `pbundle.h`. Endpoints: `/health`, `/v1/models`, `/v1/chat/completions`
  (non-streaming, greedy, JSON UTF-8 + `\uXXXX`/surrogates, `Content-Length`,
  chunked, `Expect: 100-continue`, string or text-part `content`,
  `max_tokens`/`max_completion_tokens`, `stop` string/array, extra fields
  ignored). Default `--ctx 2048`; `prompt_tokens < ctx` with
  `prompt_tokens + max_tokens > ctx` clamps effective `max_tokens` to
  `ctx - prompt_tokens`; `--host` binds with `inet_pton` (no NSS/getaddrinfo).
- **Self-appended `PBUNDLE1` footer** (`pulsar_arm/serve/pbundle.h`, 80 bytes,
  packed layout, FNV-1a 64-bit over the preceding 72 bytes):
  `gguf_off/len`, `tok_off/len`, `cuda_off/len`, `snap_off/len`, `crc64`.
  `pulsar-baho --pack OUT --model GGUF --tokenizer JSON [--cuda-bin BIN]
  [--prefix-file SNAP]` copies `/proc/self/exe` up to its ELF size, appends
  payloads 4096-byte aligned in ~1 s, writes the footer and `chmod 0755`.
  Zero external packer, 100% Python-free.
- **Zero-copy embedded GGUF** (`fwd35_cpu.c`, `gemma3_cpu.c`):
  `gguf_open(path, gguf_off, gguf_len)` `mmap()`s the payload directly from
  `/proc/self/exe` (zero copy, zero extra RAM). `--model` overrides embedded
  payloads.
- **Pure-C99 tokenizers** (`unicode_cat_ranges.h`, `qwen35_bpe.h`,
  `gemma3_bpe.h`, `tok_core.h`, `bpe_json.h`, `utf8_util.h`):
  Unicode L/N/M/space ranges + generated canonical NFC tables (decomposition /
  CCC / composition pairs / algorithmic Hangul) matching Python
  `unicodedata` bit-for-bit; exact GPT-2 regex emulation; ByteLevel BPE
  (Qwen) and added-tokens + `' '→▁` + SentencePiece BPE with `<0xXX>` byte
  fallback (Gemma); compact flat string arena + partitioned open-addressing
  tables with lazy merge-result resolution and a 2-thread parallel merge parse.
  `tokenizer.json` is `mmap()`ed from `/proc/self/exe`, parsed into ~17 MiB
  (Qwen) / ~28 MiB (Gemma) compact C tables, then `munmap()`ed immediately.
  Tokenizer init on Jetson Nano: 0.17 s (Qwen) / 0.35 s (Gemma).
- **Engine upgrades**: `fwd35_cpu.c` (ARMv8.0 NEON + optional
  `__ARM_FEATURE_DOTPROD` + x86_64 AVX2+FMA + scalar fallback, 4-row
  register-blocked GEMV on NEON and AVX2, default 2 OpenMP threads, `#ifndef
  FWD35_CPU_LIB` main guard); `gemma3_cpu.c` (default 2 threads, mmap offset,
  `#ifndef GEMMA3_CPU_LIB`); `fwd35_sm53.cu` / `gemma3_sm53.cu` support
  `E_GGUF_OFFSET`/`E_GGUF_LEN` so the embedded CUDA engine maps the GGUF
  directly from the packed `/proc/<server-pid>/exe` (no extraction). 2-thread
  default when neither `--threads`, `PULSAR_THREADS`, `E_THREADS` nor
  `OMP_NUM_THREADS` is set; `/proc/<pid>/status` reports `Threads: 2`.
- **2-core self-pinning**: on 4-core `aarch64` Linux in CPU mode, the server
  self-pins via `sched_setaffinity()` to cores `2,3` by default
  (`Cpus_allowed_list: 2-3`, `/health` `"cpus":"2-3"`); overridable via
  `--cpus <list|none>` or `PULSAR_CPUS`; x86_64 default is no pinning
  (`"cpus":"all"`).
- **Pre-warmed Baho prefix snapshots** (`P35S0001` / `G3S0001`, 56-byte header
  + `token_ids[n]` + KV/GDN payload, FNV-64 validation):
  `--dump-prefix OUT.snap --model GGUF --tokenizer JSON --warmup-baho-config
  config.yaml` renders the fixed Baho prompt prefix from the YAML template +
  LangChain `StructuredOutputParser` format instructions, prefills it once,
  and saves the full state. Embedded snapshots are `mmap()`ed and **borrowed
  zero-copy by both cache slots** (`<50 ms` load, `copy-on-write` on any later
  capture), so **request #1 is already a prefix-cache hit**
  (Qwen 701 cached tokens, Gemma 713). Validation ignores `hdr.ctx` (only
  requires `n_tokens <= --ctx`), so one `.snap` works at `--ctx` 1024/2048/4096.
- **Dormant embedded CUDA engine (Nano `aarch64` only)**: `fwd35q` (4,815,544
  B) and `gemma3q` (684,848 B) are embedded but NEVER loaded in CPU mode
  (`GR3D_FREQ 0%`). Only `--backend cuda` / `PULSAR_BACKEND=cuda` spawns the
  engine via `memfd_create()+execveat(AT_EMPTY_PATH)` (with `/tmp` fallback),
  passing `E_SERVE=1`, `E_CTX`, `E_GGUF_OFFSET=<gguf_off>`, `E_GGUF_LEN` and
  the packed executable path (`/proc/<server-pid>/exe`).

### 13.2 Tokenizer parity gate (mandatory)

| Model | Parity (exact token IDs vs `pure_tokenizer.py`) | Result |
|---|---|---|
| Qwen3.5-0.8B | 1,520/1,520 test_v2 utterances + 30/30 full Baho prompts + 28/28 edge cases (exact IDs vs pure_tokenizer.py) | **0 mismatches** |
| Gemma-3-270M | 1,520/1,520 test_v2 utterances + 30/30 full Baho prompts + 29/29 edge cases (exact IDs vs pure_tokenizer.py) | **0 mismatches** |

Total **1,550/1,550** exact token-ID matches on both models (plus edge cases:
contractions, CR/LF/tab/space runs, NFC/NFD combining sequences, emoji ZWJ,
long runs, added tokens, punctuation/Chinese mixes). Tokenizer init time on
Nano (2 threads): Qwen 0.17 s, Gemma 0.35 s; x86_64: Qwen 0.03 s, Gemma 0.09 s.
Steady compact table memory ~17 MiB (Qwen) / ~28 MiB (Gemma), vs ~186 MiB /
~315 MiB Python `openai_server.py` + `pure_tokenizer.py` RSS.

### 13.3 Engine greedy parity (10/10 exact on winner GGUFs, `prompts_*_ood01.ids`)

| Model | Host / binary | Greedy 10 IDs | Parity |
|---|---|---|---|
| Qwen3.5-0.8B QAT Q4_0 | Nano `fwd35_cpu` (2 thr, default) | `71093 2164 198 4754 2334 60604 763 328 118677 487` | **10/10** vs ref + CUDA |
| Qwen3.5-0.8B QAT Q4_0 | Nano `fwd35q` (CUDA sm_53) | `71093 2164 198 4754 2334 60604 763 328 118677 487` | **10/10** |
| Qwen3.5-0.8B QAT Q4_0 | Laptop `fwd35_cpu` (AVX2+FMA, 2 thr) | `71093 2164 198 4754 2334 60604 763 328 118677 487` | **10/10** vs ref |
| Gemma-3-270M Q8_0 | Nano `gemma3_cpu` (2 thr, default) | `14937 3744 236779 21991 1083 623 238134 237629 68350 827` | **10/10** vs ref + CUDA |
| Gemma-3-270M Q8_0 | Nano `gemma3q` (CUDA sm_53) | `14937 3744 236779 21991 1083 623 238134 237629 68350 827` | **10/10** |
| Gemma-3-270M Q8_0 | Laptop `gemma3_cpu` (AVX2+FMA, 2 thr) | `14937 3744 236779 21991 1083 623 238134 237629 68350 827` | **10/10** vs ref |

### 13.4 Live all-in-one single-file tests on real hardware

Each all-in-one executable was copied **alone** into an empty temp dir
(`/tmp/test_onefile_*_nano` on `picard@picard-desktop`, `/tmp/test_onefile_x86`
on the laptop) and run with **zero flags** for CPU mode (`./pulsar-baho-...`).
Unmodified `PESI/baho` `BahoNER` (`baho/` submodule untouched at `9a7f758`) was
driven from the laptop over an SSH local forward to `127.0.0.1:18083` (Qwen) /
`18082` (Gemma) with the new drop-in configs
`baho_qwen35_q4_qat_pulsar.yaml` (`maxtoken: 256`, `timeout: 90`) and
`baho_gemma3_q8_pulsar.yaml` (`maxtoken: 96`, `timeout: 60`); only
`model.name` / `timeout` / `service_tier` / `api.base_url` differ from
`baho/config.yaml` (`entities:`/`prompt:` verified equal via
`yaml.safe_load`).

#### 13.4.1 Jetson Nano `picard-desktop` (aarch64, 4× Cortex-A57, JetPack 4 glibc 2.27) — default CPU-only, 2 threads, cores 2-3

| Model / single file | File size | `/health` | boot ready_in | `Threads` / `Cpus_allowed_list` | GR3D max | OOD joint3 | joint3_surface | parse_fail | warm p50 / p95 | all p50 / p95 | row1 | cache hits | VmHWM |
|---|---:|---|---|---|---:|---|---|---|---|---|---|---|---|---|
| **Qwen3.5-0.8B QAT `Q4_0`** `pulsar-baho-qwen35-linux-aarch64-nano` | 473,661,520 B (451.7 MiB) | bundled=true, python_free=true, backend=cpu, threads=2, cpus=2-3, prefix_warmed=true (701) | **0.190 s** | 2 / 2-3 | **0%** (True, 1417 samples) | **30/30 = 1.0000** | 27/30 = 0.9000 | **0/30** | **23.17 s / 30.12 s** | 23.59 s / 30.18 s | **30.21 s** | 30/30 (21030 tok) | **509 MiB** |
| **Gemma-3-270M `Q8_0`** `pulsar-baho-gemma3-linux-aarch64-nano` | 345,534,544 B (329.5 MiB) | bundled=true, python_free=true, backend=cpu, threads=2, cpus=2-3, prefix_warmed=true (713) | **0.395 s** | 2 / 2-3 | **0%** (True, 719 samples) | **23/30 = 0.7667** | 18/30 = 0.6000 | **0/30** | **11.90 s / 14.81 s** | 12.29 s / 14.99 s | **15.61 s** | 30/30 (21390 tok) | **382 MiB** |

Both CPU runs: **30/30 HTTP 200 SUCCESS**, **30/30 prefix-cache hits starting
from row 1** (pre-warmed snapshot 701/713 tokens), 0 parse failures,
`/proc/<pid>/status` `Threads: 2` and `Cpus_allowed_list: 2-3`; tegrastats
`GR3D_FREQ 0%` across all samples (max 0% Qwen /
0% Gemma); no inference Python process on the Nano
(only pre-existing system `jtop`/`networkd-dispatcher` daemons; zero
`openai_server.py`/`pure_tokenizer.py`).

#### 13.4.2 Jetson Nano manual CUDA opt-in from the exact same single file (`--backend cuda`)

| Model / command | `/health` | boot | 3-row live unmodified `BahoNER` | Result |
|---|---|---|---|---|
| `./pulsar-baho-qwen35-linux-aarch64-nano --backend cuda` | backend=cuda, bundled=true, python_free=true; embedded `fwd35q` spawned via memfd/execveat; `E_GGUF_OFFSET` maps GGUF from `/proc/<pid>/exe` | 0.206 s | 3/3 valid JSON extractions in 89.7 s total (cold 42.9 s, capture 39.8 s, warm 7.0 s) | **PASS** |
| `./pulsar-baho-gemma3-linux-aarch64-nano --backend cuda` | backend=cuda, bundled=true, python_free=true; embedded `gemma3q` spawned via memfd/execveat; `E_GGUF_OFFSET` maps GGUF from `/proc/<pid>/exe` | 0.377 s | 3/3 valid JSON extractions in 43.5 s total (cold 19.9 s, capture 19.1 s, warm 4.5 s) | **PASS** |

#### 13.4.3 Laptop x86_64 AVX2 (`-march=x86-64-v3`, statically linked thin ELF) — 2 threads default

| Model / single file | File size | `/health` | boot ready_in | OOD joint3 | joint3_surface | parse_fail | warm p50 / p95 | all p50 / p95 | cache hits | VmHWM |
|---|---:|---|---|---|---|---|---|---|---|---|
| **Qwen3.5-0.8B QAT `Q4_0`** `pulsar-baho-qwen35-linux-x86_64-avx2` | 470,122,576 B (448.3 MiB) | bundled=true, python_free=true, backend=cpu, threads=2, prefix_warmed=true (701) | **0.056 s** | **30/30 = 1.0000** | 27/30 = 0.9000 | **0/30** | **4.946 s / 6.492 s** | 5.014 s / 6.718 s | 30/30 (21030 tok) | **508 MiB** |
| **Gemma-3-270M `Q8_0`** `pulsar-baho-gemma3-linux-x86_64-avx2` | 346,124,368 B (330.1 MiB) | bundled=true, python_free=true, backend=cpu, threads=2, prefix_warmed=true (713) | **0.098 s** | **23/30 = 0.7667** | 18/30 = 0.6000 | **0/30** | **1.083 s / 1.389 s** | 1.094 s / 1.704 s | 30/30 (21390 tok) | **384 MiB** |

x86_64 `pulsar-baho` thin ELF is fully **static** (`ELF 64-bit LSB executable,
x86-64, statically linked`, `ldd` says not a dynamic executable; gcc 15.2.0
`-static -O3 -march=x86-64-v3 -fopenmp -ffp-contract=off ... -lm -lpthread`),
so no glibc-2.43 lock-in. Nano `aarch64` thin ELFs are dynamic against
JetPack glibc 2.27 (`ldd`: libm, libpthread, libgomp, libc only — **zero**
libcuda/libcudart/libpython).

**RAM savings vs Python architecture**: single-process `VmHWM` on Nano
Qwen **509 MiB** vs Python `openai_server.py` (~186 MB) + CPU engine (`fwd35_cpu` ~446.6 MB peak measured on ipho-nano) ≈ **633 MB** (~42% smaller); Gemma **382 MiB** vs Python server 317,848 kB + engine 371,692 kB = **689.7 MB** (~45% smaller). x86 single-process VmHWM: Qwen 508.2 MiB, Gemma 384.2 MiB.

### 13.5 Hosting / release layout

- **`vieenrose/PULSAR-ASM`** branch `baho-v2-jetson-nano`: all pure-C99 sources
  (`pulsar_arm/serve/{pbundle.h,bpe_json.h,utf8_util.h,tok_core.h,unicode_cat_ranges.h,qwen35_bpe.h,gemma3_bpe.h,pulsar_baho.c}`,
  `pulsar_arm/bonsai2/fwd35_cpu.c`, updated `fwd35_sm53.cu`/`gemma3_sm53.cu`,
  `pulsar_arm/gemma3_nano/gemma3_cpu.c`) + this §13. Built-in `--pack` / 
  `--dump-prefix` modes are the C packer (no Python packer needed).
- **Hugging Face `pulsarfile/` (single-file binaries, multi-hundred-MB CDN
  hosting; Gitea stays under its 100 MB attachment cap):**
  - `Luigi/Qwen3.5-0.8B-dinercall-ner-v2`:
    `pulsarfile/pulsar-baho-qwen35-linux-aarch64-nano` (473,661,520 B,
    451.7 MiB, sha256 `8d541dae1e3f8cdb9dc5e1e6a310574f1f2d010c833554ca203bf105ea0a889a`),
    `pulsarfile/pulsar-baho-qwen35-linux-x86_64-avx2` (470,122,576 B,
    448.3 MiB, sha256 `6f2b40fcdee5300125525e358bd33e5b939139fe6ccc6cd52666c74214f35169`)
  - `Luigi/gemma-3-270m-qat-dinercall-ner-v2`:
    `pulsarfile/pulsar-baho-gemma3-linux-aarch64-nano` (345,534,544 B,
    329.5 MiB, sha256 `57e2d57599251b4fc79819fbe92168d8417690d8814555fabfaa9543f0748c51`),
    `pulsarfile/pulsar-baho-gemma3-linux-x86_64-avx2` (346,124,368 B,
    330.1 MiB, sha256 `c2251b113e141f802eff6d5755e8491ed2743887f561e035dd39e70da3a1abd0`)
  - Both repos: updated `SHA256SUMS.txt` and `README.md` (single-file section).
- **Gitea `PESI/baho-ner-ft`** branch `release/pulsar-single-binary` (off
  untouched `main` `b6bfc1d`) + tag/Release **`v2.0-pulsar-baho`**:
  - configs `baho_qwen35_q4_qat_pulsar.yaml` (`:18083`, `maxtoken 256`,
    `timeout 90`) and `baho_gemma3_q8_pulsar.yaml` (`:18082`, `maxtoken 96`,
    `timeout 60`, name `baho-gemma3-270m-v2-q8_0`);
  - `scripts/integration/{pack_pulsarfile.sh,baho-pulsar.service,baho-pulsar-gemma3.service,baho-pulsar.env.example,README_DEPLOY.md}`;
  - Release assets (<6 MB, under Gitea's 100 MB cap):
    `pulsar-baho-thin-linux-aarch64-nano.tar.gz` (both aarch64 thin servers +
    `fwd35q` + `gemma3q` + configs + scripts + systemd templates),
    `pulsar-baho-thin-linux-x86_64-avx2.tar.gz` (both static x86_64 thin
    servers + configs/scripts/systemd), `SHA256SUMS.txt` (thin tarballs + all 4
    HF `pulsarfile/` executables + GGUFs/tokenizers). Release notes lead with
    direct `curl` commands for the 4 HF single-file binaries.
