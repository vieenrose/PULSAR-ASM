# PULSAR-ASM on Jetson Nano Gen1 4GB: Qwen3.5-0.8B + Hunyuan-0.5B-Instruct

Branch: **`qwen35-hunyuan-jetson-nano`** (from `bonsai-jetson-nano`, not merged to `main`).
Clone used for all work: `/var/tmp/pulsar-asm-jetson` on the laptop (moved off the
93%-full `/tmp` tmpfs on coordinator instruction; nothing was cloned into `~/.orca/bots/sloth/`).
Read-only inputs in `/tmp/ft_slm_20261211/`, `/var/tmp/ft_slm_174/` were not modified.

## 1. Inventory of the 2 Jetson Nano Gen1 4GB (tailnet)

| | `pesi@ipho-nano` (`100.70.245.36`) | `picard@picard-desktop` (`100.84.151.116`) |
|---|---|---|
| Board | NVIDIA Jetson Nano Developer Kit (Tegra X1, Maxwell `sm_53`, 4× Cortex-A57, 4 GB unified LPDDR4) — verified via `/proc/device-tree/model`, `uname -a` (L4T `4.9.201-tegra`) | same |
| CUDA / gcc / as | CUDA 10.2.89 (`/usr/local/cuda/bin/nvcc`), gcc 7.5.0, binutils 2.30, Python 3.8 | CUDA 10.2.89, gcc 8.4.0, Python 3.6.9 |
| RAM | 3.9 G total; at first contact 2.8 G used / 900 M available (Orca server + `pt_v21_serve` :8090 + phone/server.py running — left untouched) | 3.9 G total; ~800 M used / 2.7 G available (Orca server running) |
| Disk `/` | 14 G: **225 M free (99 %) at first contact** → cleaned by owner during the session → **819 M free** + 5.4 G free on `/mnt/usbdisk/7EF9-2875` | 118 G: 3.3 G free (98 %) at first contact, 2.5 G at end |
| Existing PULSAR state | `~/PULSAR-ASM` @ `bonsai-aarch64` (fecc563), `~/b2/Ternary-Bonsai-2-2B-PTQ1_0.gguf` | `~/b2/Ternary-Bonsai-2-4B-PTQ1_0.gguf`, `~/fwd35_build/fwd35_serve` (patched serve variant), llama.cpp-prism models |

`tegrastats` present on both. All builds/benches below ran natively on these boards
(primary: picard; secondary confirmation: ipho). No production service was killed.

## 2. Branch comparison and base choice

| branch | arch / engine | quant | Nano numbers (upstream README) | fit |
|---|---|---|---|---|
| `bonsai-jetson-nano` | **qwen35 hybrid** (3× Gated-DeltaNet + 1 full attn), `fwd35_sm53.cu` (3280 l.) + CPU ref `fwd35_ref.c` | PTQ1_0 ternary (1.75 bpw) / PQ2_0 2-bit, Hadamard-folded activations | 2B: 57.3 prefill / 24.2 decode tok/s @4k; 4B: 22.5 / 11.3 | **chosen**: Qwen3.5-0.8B *is* qwen35 (same GDN+full pattern, HD=256, conv4, partial RoPE 64); engine is GGUF-parameterised, clean CUDA source |
| `gemma-4-jetson-nano` | Gemma4 dense, C + AArch64 asm host + embedded PTX | Q4_0/Q6_K (Google QAT GGUF) | 9.9 decode / 17.5 prefill tok/s (E2B), RSS 707 MB | excellent dense engine but Gemma-specific (per-layer inputs, sliding/shared KV) and PTX blobs; worse starting point for GDN |
| `k2-horizon-jetson-nano` | K2 dense GQA, asm host + hand PTX | Q4_0 | 11–12 decode tok/s (0.9B); prefill token-by-token | prefill weakness is exactly what dinercall-ner (~250-token prompts) needs fixed |
| `nemotron-re-use-jetson-nano` | audio SEMamba/Mamba | fp32/fp16 stages | RTF 1.91 | not an LLM text engine |
| `bonsai-aarch64`, `gemma-4`, `main` | CPU-only / desktop | — | — | no sm_53 runtime |

Target configs (fetched from HF):

- **Qwen/Qwen3.5-0.8B** (`qwen3_5`, text tower): 24 layers (pattern L×3+full, `full_attention_interval=4`), hidden 1024, FF 3584, full attn 8 Q / 2 KV heads, `head_dim=256`, `attn_output_gate=true`, partial RoPE 0.25 (=64) θ=10⁷, GDN 16 key/value heads ×128, conv kernel 4, vocab 248320 tied, RMS ε=1e-6, **zero-centered RMSNorm `(1+w)`**, EOS 248044.
- **tencent/Hunyuan-0.5B-Instruct** (`hunyuan_v1_dense`): 24 dense layers, hidden 1024, FF 3584, 16 Q / 8 KV, `head_dim=128`, `use_qk_norm` (plain RMSNorm, applied **after** RoPE), RoPE θ=10⁴ full 128 (dynamic/NTK-alpha scaling in transformers — inert at our ≤512 positions), vocab 120818 tied, ε=1e-5, EOS 120020, chat template with `<｜hy_begin▁of▁sentence｜>`.

Both hidden/FF sizes coincide (1024/3584) — one engine serves both.

## 3. Extensions (C / AArch64 asm / CUDA sm_53)

Base branch `bonsai-jetson-nano`; new code in `pulsar_arm/bonsai2/fwd35_{ref.c,_sm53.cu}` + new `pulsar_arm/qwen35_hunyuan/`.

1. **NOHAD mode** (`pulsar.nohad=1`): Bonsai folds activations through FWHT+signs
   (weights are Hadamard-quantized). Plain HF weights need the identity transform:
   new plain activation kernels in sm_53 (`k_norm_plain` RMSNorm→float + Q8_0 block
   buffer, `k_q8qnt`, `k_silu_mul` for FFN mode-2, `k_perm_copy` for GDN grouping)
   and identity `xform`/`embed` in the ref. `BS=0` tolerated, sign tables skipped.
2. **Q4_0 weights** (GGUF type 2, 18 B/32): coordinator decision — 0.5–0.8B BF16 models
   fit 4 GB comfortably in Q4 (~400 MB), unlike 8B-class QAT models that forced
   1–2 bits upstream. Ref: `dot_q4`/`embed` Q4. sm_53: load-time repack into a
   **uint32-aligned padded layout** (20 B/block: codes‖scale‖pad; activations
   36 B/block codes‖scale‖pad) so the GEMV uses only aligned `uint32` loads
   (unaligned u32 loads on Maxwell collapsed to a timeout in testing).
   Kernel `k_q4g<NT>`: warp-per-row, codes held in registers (0 spills), integer
   dot vs Q8_0 activations, `NT=1` decode and `NT=8` batched prefill (weight read
   once per 8-token chunk). PQ2_0 (2-bit) kept as converter ablation (`--format pq2`);
   first converter draft OOM-thrashed swap (full-tensor int64 quantize) and was
   rewritten streaming (1024-row chunks, uint8 codes, direct-to-file GGUF writer).
3. **Gated-DeltaNet** (Qwen3.5): already in the base engine — verified against HF:
   `in_proj_qkv` rows `[q;k;v]` blocks, `in_proj_z` gate, `ssm_a = −exp(A_log)`,
   conv1d `[CH,4]`, per-head gated RMSNorm, state `NV×128×128` f32 per linear layer
   (**O(1) in sequence length — the 4 GB RAM advantage**). Converter splits/merges
   accordingly; norms stored `w+1` for Qwen's zero-centered RMSNorm.
4. **Hunyuan GQA**: fed through the same engine with `full_attention_interval=1`.
   Two engine fixes were required: sequential full-layer index `fi` (was `l/4`,
   colliding for fai=1) and a generalised `k_qk` (RoPE loop over all pairs,
   NROT≤256; optional **QK-norm-after-RoPE** `pulsar.qk_after_rope` — Hunyuan order).
   HD=128 kernels in sm_53 hard-code 256, so v1 converts Hunyuan to a **padded
   HD=256 GGUF** (exact): heads zero-padded 128→256, gate rows zero (σ=0.5,
   compensated by `o_proj×2`), `pulsar.attn_scale=1/√128`. The ref CPU engine
   accepts native HD=128 directly. **Native HD=128 sm_53 (templating the attention
   kernels, halving KV/attention cost) is the documented follow-up**, not done here.
5. **Converter** (`convert_hf_pq2.py`): HF safetensors (mmap, bf16-safe, no torch
   needed) → Q4_0 GGUF, streaming; optional LoRA merge per chunk
   (`W += (B@A)·α/r`, verified against the dinercall-ner ep2/ep1 adapters);
   vision tower excluded for Qwen; chat-template/stop tokens are prompt-side
   (tokenizer ids fed to the engine CLI), EOS 248044 (Qwen) / 120020 (Hunyuan).
6. **Prefix caching**: `E_SNAP_PREFIX=n` snapshots recurrent state after n prompt
   tokens (K/V slices + GDN states + conv rings, 22 MB @ n=192); `E_LOAD_PREFIX`
   restores it and prefills only the tail. Worked example in the README.
7. **RSS hygiene** (existing engine traits, kept): GGUF is `mmap`ed and source
   pages `MADV_DONTNEED`-released per tensor during load; single device copy of
   weights; no Python/llama.cpp/cuBLAS at runtime (links libc/libm/libdl/pthread/gomp + libcuda).

AArch64 hand-asm (`core.S`, `ternary_gemv.S`) is upstream's CPU path and was left
untouched; the Nano GPU path is the production one (CPU-only ≈1 tok/s upstream).

## 4. Parity and benchmarks on the real Nanos

Prompts: dinercall-ner system+user rendered with each model's chat template
(Qwen `enable_thinking=False`; Hunyuan template), greedy decoding.
Torch references: transformers 5.27 CPU fp32 (laptop venv), same token ids.

### Parity

| check | result |
|---|---|
| Qwen base Q4: Nano (sm_53) vs CPU ref, 239-tok prompt | **35/35 tokens identical** up to EOS 248044 |
| Qwen base Q4: ref vs Torch BF16/fp32 | 20/36 exact prefix, then valid-JSON drift (`"30號晚上11點"` vs `"明晚 11 點"`); both JSON-valid, agree 31/36 |
| Qwen base Q4: Nano vs Torch | same class of drift (above) |
| Qwen **LoRA ep2** Q4 on Nano, 3 prompts (zh×2, EN) | **3/3 JSON perfect, fields exact** (num_people/date/phone incl. `0987654321`, `0223456789`) |
| Hunyuan base: ref HD=128 vs Torch | first tokens identical (`<answer>\n…`), coherent |
| Hunyuan pad256: ref vs Torch | drift from token 3 (both coherent) |
| Hunyuan pad256: Nano intermediate dumps vs ref | corr 0.99998 @ layer 0, 0.98 @ layer 23 (Q8 accumulation drift, no sign/order bug) |
| Hunyuan **LoRA ep1** pad256 Q4 on Nano | JSON emitted but truncated/wrong fields on the test sample (`num_people "4"`, early EOS) — **Torch+LoRA BF16 is correct**, so pad256-Q4 degrades Hunyuan FT quality; not production-ready (see §5) |

### Speed / memory (picard@picard-desktop unless noted; cold process each run)

| run | prefill | decode | cold load (repack) | peak RSS (VmHWM poll) | GPU weights |
|---|---|---|---|---|---|
| *baseline: upstream engine, Bonsai-2-4B PTQ1* | 24.5 tok/s (220 tok) | 12.6 tok/s | 12.0 s | 197 MB | 1064 MB |
| Qwen3.5-0.8B Q4 (base & ep2) | **21.4 tok/s** (239 tok) | **8.4 tok/s** | **0.6 s** | **185 MB** (ep2+warm prefix 178 MB) | 448 MB |
| Qwen3.5-0.8B Q4 + prefix snapshot @192 | 11.3 s → **2.3 s** for the same call (output bit-identical) | 8.5 tok/s | 0.6 s + snap load ~0.1 s | 178 MB | 448 MB |
| Hunyuan-0.5B pad256 Q4 (base & ep1) | 14.8 tok/s (259 tok) | 7.7 tok/s | 0.6–0.9 s | 107 MB | 471 MB (+768 MB KV state @CTX=4096 → use `E_CTX=1024`: ~192 MB) |
| Qwen3.5-0.8B Q4 on **ipho-nano** | 21.5 tok/s | 8.6 tok/s | 2.6 s (loaded board) | 167 MB | 448 MB |

End-to-end dinercall-ner call (~240 in → ~36 out): **cold ≈16.5 s, warm-prefix ≈7.3 s**
(0.6 load + 2.3 prefill-tail + 4.2 decode) on picard. Per-parameter decode efficiency
already beats the 4B ternary baseline (8.4 tok/s @0.8B vs 12.6 @4B); further decode
speed needs a tiled 32-row GEMV in the style of upstream `k_li` (planned, §5).

GUI note: `tegrastats` was available on both boards; RSS figures above are
`/proc/<pid>/status VmHWM` polling (0.05–0.1 s), which is the unified-memory
resident peak of the process (weights/pages released via `MADV_DONTNEED`).

## 5. Left / next steps (honest status)

1. **Hunyuan native HD=128 in sm_53** — template `k_qk/k_fs/k_fv/k_fa` on head_dim
   (or a dedicated HD=128 kernel set), drop padding (weights 425→~300 MB, KV and
   attention ×½), then re-check FT JSON parity; consider Q8_0 for embed/head as a
   quality ablation. Until then Qwen3.5-0.8B is the production model on Nano.
2. **Decode kernel v2**: 32-row tiled GEMV (upstream `k_li` design) targeting
   ≥15 tok/s decode; current `k_q4g` is warp-per-row (8.4 tok/s).
3. **Resident server + prefix cache**: snapshot/restore exists at CLI level;
   wiring it into the serve variant (state reset per request, snapshot after the
   fixed system tokens) removes even the 0.6 s reload per call.
4. PQ2 2-bit ablation on Nano (converter ready; ref-validated only), and
   `E_CTX` sizing guide (dinercall-ner needs ≤1024).

## Files

- `pulsar_arm/qwen35_hunyuan/convert_hf_pq2.py` — streaming HF→Q4_0 GGUF (+LoRA merge, Hunyuan pad256)
- `pulsar_arm/qwen35_hunyuan/README.md` — build/run/prefix-cache instructions
- `pulsar_arm/bonsai2/fwd35_ref.c`, `fwd35_sm53.cu` — NOHAD mode, Q4_0, generalised `k_qk`, `fi` fix, `pulsar.attn_scale`, prefix snapshot
- This report: `REPORT_JETSON_NANO_QWEN35_HUNYUAN.md`
