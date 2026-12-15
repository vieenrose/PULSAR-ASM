# Qwen3.5-0.8B + Hunyuan-0.5B-Instruct on Jetson Nano Gen1 4GB (sm_53)

Extension of the `bonsai-jetson-nano` engine (`pulsar_arm/bonsai2/fwd35_sm53.cu`,
arch `qwen35`: 3 Gated-DeltaNet layers + 1 full-attention layer) to two plain
HF models, in a new **NOHAD** mode: no Bonsai Hadamard folding — activations are
plain RMSNorm + Q8_0 blocks, weights are **Q4_0** (GGUF type 2).

Branch: `qwen35-hunyuan-jetson-nano`. Full measurements: `../../REPORT_JETSON_NANO_QWEN35_HUNYUAN.md`.

## Models

| model | arch mapping | validated on Nano |
|---|---|---|
| `Qwen/Qwen3.5-0.8B` (text tower, vision excluded) | native `qwen35`, `fai=4`, HD=256, NROT=64 | **yes** — base + LoRA ep2 (`dinercall-ner`), 3/3 JSON exact |
| `tencent/Hunyuan-0.5B-Instruct` | dense GQA as `fai=1`, HD=128→**256 zero-padded** (exact), gate rows 0 + `o_proj×2`, `qk_after_rope`, attn scale `1/√128` | runs, coherent text; FT JSON quality insufficient under Q4 (see report) — native HD=128 is the follow-up |

## Convert HF → GGUF (streaming, chunked, LoRA merge built in)

```sh
python3 pulsar_arm/qwen35_hunyuan/convert_hf_pq2.py qwen35 \
  --src model.safetensors --out qwen35_q4.gguf                      # base
python3 pulsar_arm/qwen35_hunyuan/convert_hf_pq2.py qwen35 \
  --src model.safetensors --out qwen35_ep2_q4.gguf \
  --lora ep2_adapter_model.safetensors --lora-config adapter_config.json
python3 pulsar_arm/qwen35_hunyuan/convert_hf_pq2.py hunyuan --padded \
  --src model.safetensors --out hunyuan_pad256_q4.gguf              # for sm_53
python3 pulsar_arm/qwen35_hunyuan/convert_hf_pq2.py hunyuan \
  --src model.safetensors --out hunyuan_q4.gguf                     # HD=128, ref CPU only
# --format pq2 keeps the 2-bit ablation path (ref CPU validated; sm_53 plane path exists upstream)
```

## Build on the Nano (sm_53, CUDA 10.2)

```sh
export PATH=/usr/local/cuda/bin:$PATH
nvcc -O3 -gencode arch=compute_53,code=sm_53 --fmad=false \
  -Xcompiler -fopenmp,-ffp-contract=off -o fwd35q fwd35_sm53.cu -lgomp
# CPU parity oracle (any arch):
gcc -O2 -fopenmp -ffp-contract=off -o fwd35_ref fwd35_ref.c -lm
```

## Run

```sh
./fwd35q model_q4.gguf N id id ...        # N greedy ids on stdout, speeds on stderr
E_STOP=1 ./fwd35q ...                     # stop after EOS_ID (Qwen 248044)
E_CTX=1024 ./fwd35q ...                   # KV cache positions (default 4096); 1024 is plenty for dinercall-ner
```

Measured on Jetson Nano Gen1 4GB (`picard@picard-desktop`, see report):
Qwen3.5-0.8B Q4 — cold load ≈0.6 s, prefill 21.4 tok/s, decode 8.4 tok/s, peak RSS 185 MB.
Hunyuan-0.5B pad256 Q4 — prefill 14.8 tok/s, decode 7.7 tok/s, peak RSS 107 MB.

## Prefix caching (fixed ~211-token system prefix of dinercall-ner)

```sh
# first call: snapshot recurrent state after 192 prompt tokens (22 MB file)
E_SNAP_PREFIX=192 E_SNAP_FILE=prefix192.snap E_STOP=1 ./fwd35q qwen35_q4.gguf 48 <ids...>
# later calls: restore and prefill only the user tail (11.3 s -> 2.3 s, output bit-identical)
E_LOAD_PREFIX=prefix192.snap E_STOP=1 ./fwd35q qwen35_q4.gguf 48 <ids...>
```

The snapshot holds full-layer K/V (positions < N), GDN recurrent states and conv
rings. The caller must guarantee the first N prompt ids are unchanged.

## Engine changes vs `bonsai-jetson-nano`

- `pulsar.nohad=1` GGUF flag: plain activations (no FWHT/signs), plain embed/head.
- Q4_0 weights (type 2) in both engines; sm_53 repacks rows once at load into a
  uint32-aligned padded layout (20 B/block) — no per-token dequant copies.
- New plain activation kernels (`k_norm_plain`, `k_q8qnt`, `k_silu_mul`,
  `k_perm_copy`) + GEMV `k_q4g<NT>` (nt=1 decode and batched prefill).
- `k_qk` generalised: RoPE loop over all pairs (NROT up to 256), optional
  QK-norm-after-RoPE (`pulsar.qk_after_rope`, Hunyuan order).
- `pulsar.attn_scale` f32 override (Hunyuan `1/√128` under HD=256 padding).
- Sequential full-layer index `fi` (was `l/4`; breaks `full_attention_interval=1`).
- Prefix snapshot/restore (above). Bonsai PTQ1/PQ2 paths unchanged.
