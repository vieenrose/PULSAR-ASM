#!/usr/bin/env python3
"""HF safetensors -> quantized GGUF for pulsar_arm/gemma3_nano/gemma3_{ref,sm53}.

Self-contained streaming converter (mmap + numpy only, no torch). Handles
google/gemma-3-270m-it-qat-q4_0-unquantized (BF16 safetensors) with optional
LoRA merge (PEFT adapter_model.safetensors + adapter_config.json).

Formats (GGML block layouts):
  q4_0       GGUF type 2, 18 B/32 weights: f16 d, 16 B packed nibbles (code+8)
  q4_q8head  Q4_0 layers + Q8_0 token_embd.weight (tied lm_head)
  q8_0       GGUF type 8, 34 B/32 weights: f16 d, 32 int8 codes
Exact GGML quantization formulas: d = amax/8 (or /127) in f32, id = 1/d,
roundf half away from zero, fp16 scale stored in the GGUF block.
"""
import argparse, json, struct
import numpy as np


class Src:
    """Minimal safetensors reader (bf16-safe without torch): header JSON + mmap offsets."""

    def __init__(self, path):
        import mmap as _mmap
        self._fh = open(path, 'rb')
        self._mm = _mmap.mmap(self._fh.fileno(), 0, access=_mmap.ACCESS_READ)
        hlen = struct.unpack('<Q', self._mm[:8])[0]
        self.hdr = json.loads(self._mm[8:8 + hlen])
        self.base = 8 + hlen
        self.keys = {k for k in self.hdr if k != '__metadata__'}
        self._dt = {'BF16': np.uint16, 'F16': np.float16, 'F32': np.float32}

    def shape(self, name):
        return self.hdr[name]['shape']

    def _arr(self, name, rows=None):
        e = self.hdr[name]
        dt = self._dt[e['dtype']]
        cnt = int(np.prod(e['shape'], dtype=np.int64)) if e['shape'] else 1
        off = self.base + e['data_offsets'][0]
        if rows is not None:
            r0, r1 = rows
            rowlen = int(np.prod(e['shape'][1:], dtype=np.int64))
            off += r0 * rowlen * np.dtype(dt).itemsize
            cnt = (r1 - r0) * rowlen
            a = np.frombuffer(self._mm, dtype=dt, count=cnt, offset=off).reshape((r1 - r0,) + tuple(e['shape'][1:]))
        else:
            a = np.frombuffer(self._mm, dtype=dt, count=cnt, offset=off).reshape(e['shape'])
        return a

    def get(self, name, rows=None):
        a = self._arr(name, rows)
        if self.hdr[name]['dtype'] == 'BF16':
            return ((a.astype(np.uint32) << 16).view(np.float32)).copy()
        return a.astype(np.float32)


class LoraMerge:
    def __init__(self, path, cfg_path):
        cfg = json.load(open(cfg_path))
        self.scale = cfg['lora_alpha'] / cfg['r']
        self.lf = Src(path)
        self.mods = {}
        for k in self.lf.keys:
            if k.endswith('.lora_A.weight'):
                mod = k[:-len('.lora_A.weight')]
                rel = mod[len('base_model.model.'):] if mod.startswith('base_model.model.') else mod
                for cand in (rel + '.weight', rel.replace('model.layers.', 'model.language_model.layers.', 1) + '.weight'):
                    self.mods.setdefault(cand, mod)
        self._AB = {}

    def delta_rows(self, base_name, r0, r1):
        mod = self.mods.get(base_name)
        if mod is None:
            return None
        if mod not in self._AB:
            A = self.lf.get(mod + '.lora_A.weight')   # [r,K]
            B = self.lf.get(mod + '.lora_B.weight')   # [N,r]
            self._AB[mod] = (A, B)
        A, B = self._AB[mod]
        return self.scale * (B[r0:r1] @ A)


def _roundf(v):
    """C roundf: round half away from zero."""
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def quantize_chunk_q4(W):
    n, K = W.shape
    B = W.reshape(n, K // 32, 32)
    amax = np.abs(B).max(axis=2)
    d = (amax / 8.0).astype(np.float32)
    idf = np.where(d == 0, 0.0, 1.0 / np.where(d == 0, 1.0, d)).astype(np.float32)
    q = np.clip(_roundf(B * idf[..., None]).astype(np.int32) + 8, 0, 15).astype(np.uint8)
    packed = q[:, :, 0::2] | (q[:, :, 1::2] << 4)
    out = np.empty((n, K // 32, 18), dtype=np.uint8)
    dv = d.astype(np.float16).view(np.uint16)
    out[:, :, 0] = (dv & 0xff).astype(np.uint8)
    out[:, :, 1] = ((dv >> 8) & 0xff).astype(np.uint8)
    out[:, :, 2:] = packed
    return out.reshape(n * (K // 32) * 18)


def quantize_chunk_q8(W):
    n, K = W.shape
    B = W.reshape(n, K // 32, 32)
    amax = np.abs(B).max(axis=2)
    d = (amax / 127.0).astype(np.float32)
    idf = np.where(d == 0, 0.0, 1.0 / np.where(d == 0, 1.0, d)).astype(np.float32)
    q = np.clip(_roundf(B * idf[..., None]), -127, 127).astype(np.int8).view(np.uint8)
    out = np.empty((n, K // 32, 34), dtype=np.uint8)
    dv = d.astype(np.float16).view(np.uint16)
    out[:, :, 0] = (dv & 0xff).astype(np.uint8)
    out[:, :, 1] = ((dv >> 8) & 0xff).astype(np.uint8)
    out[:, :, 2:] = q
    return out.reshape(n * (K // 32) * 34)


class Plan:
    def __init__(self, fmt):
        self.fmt = fmt
        self.items = []  # (kind, gguf_name, type, ne, nbytes, src_name, aux)

    def mat_kind(self, gname):
        if self.fmt == 'q8_0':
            return 'q8'
        if self.fmt == 'q4_q8head' and gname == 'token_embd.weight':
            return 'q8'
        return 'q4'

    def mat_type(self, gname):
        return 8 if self.mat_kind(gname) == 'q8' else 2

    def mat_bytes(self, gname, rows, K):
        return rows * (K // 32) * (34 if self.mat_kind(gname) == 'q8' else 18)

    def quantize(self, W, gname):
        return quantize_chunk_q8(W) if self.mat_kind(gname) == 'q8' else quantize_chunk_q4(W)

    def add_mat(self, gname, src_name, shape):
        # shape is [rows N, cols K] in HF layout; GGUF ne = [K, N]
        self.items.append(('mat', gname, self.mat_type(gname), [shape[1], shape[0]],
                           self.mat_bytes(gname, shape[0], shape[1]), src_name, None))

    def add_f32(self, gname, src_name, shape):
        n = int(np.prod(shape)) if shape else 1
        self.items.append(('f32', gname, 0, list(shape), n * 4, src_name, None))


def kv_u32(k, v):
    return (k, 4, struct.pack('<I', v))


def kv_f32(k, v):
    return (k, 6, struct.pack('<f', v))


def kv_str(k, v):
    b = v.encode()
    return (k, 8, struct.pack('<Q', len(b)) + b)


def kv_i32arr(k, vals):
    return (k, 9, struct.pack('<IQ', 5, len(vals)) + b''.join(struct.pack('<i', v) for v in vals))


def write_gguf(out_path, kv, plan, src, lora):
    align = 32
    hdr = bytearray(b'GGUF' + struct.pack('<IQQ', 3, len(plan.items), len(kv)))
    for k, t, payload in kv:
        kb = k.encode()
        hdr += struct.pack('<Q', len(kb)) + kb + struct.pack('<I', t) + payload
    infos_at = len(hdr)
    info_len = 0
    for kind, name, typ, ne, nbytes, sname, aux in plan.items:
        info_len += 8 + len(name.encode()) + 4 + 8 * len(ne) + 4 + 8
    base = (infos_at + info_len + align - 1) // align * align
    offsets = []
    off = 0
    for it in plan.items:
        offsets.append(off)
        off += it[4]
        off = (off + align - 1) // align * align
    with open(out_path, 'wb') as f:
        f.write(hdr)
        for (kind, name, typ, ne, nbytes, sname, aux), o in zip(plan.items, offsets):
            nb = name.encode()
            f.write(struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(ne)))
            for d in ne:
                f.write(struct.pack('<Q', d))
            f.write(struct.pack('<IQ', typ, o))
        f.write(b'\x00' * (base - f.tell()))
        for kind, name, typ, ne, nbytes, sname, aux in plan.items:
            if kind == 'mat':
                rows = src.shape(sname)[0]
                for r0 in range(0, rows, 1024):
                    r1 = min(rows, r0 + 1024)
                    W = src.get(sname, (r0, r1))
                    if lora is not None:
                        dW = lora.delta_rows(sname, r0, r1)
                        if dW is not None:
                            W = W + dW
                    f.write(plan.quantize(np.ascontiguousarray(W), name).tobytes())
                    del W
            else:
                a = src.get(sname)
                f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())
            pad = (-f.tell()) % align
            if pad:
                f.write(b'\x00' * pad)
    print(f'wrote {out_path}: {off/1e6:.1f} MB data, {len(plan.items)} tensors')


def build_gemma3(src, plan):
    NL, E, FF, NH, NKV, HD = 18, 640, 2048, 4, 1, 256
    plan.add_mat('token_embd.weight', 'model.embed_tokens.weight', src.shape('model.embed_tokens.weight'))
    plan.add_f32('output_norm.weight', 'model.norm.weight', src.shape('model.norm.weight'))
    for l in range(NL):
        lp = f'model.layers.{l}.'; b = f'blk.{l}.'
        plan.add_f32(b + 'attn_norm.weight', lp + 'input_layernorm.weight', src.shape(lp + 'input_layernorm.weight'))
        plan.add_f32(b + 'post_attn_norm.weight', lp + 'post_attention_layernorm.weight', src.shape(lp + 'post_attention_layernorm.weight'))
        plan.add_f32(b + 'pre_ffn_norm.weight', lp + 'pre_feedforward_layernorm.weight', src.shape(lp + 'pre_feedforward_layernorm.weight'))
        plan.add_f32(b + 'post_ffn_norm.weight', lp + 'post_feedforward_layernorm.weight', src.shape(lp + 'post_feedforward_layernorm.weight'))
        for gg, ss in [('attn_q', 'q_proj'), ('attn_k', 'k_proj'), ('attn_v', 'v_proj'), ('attn_output', 'o_proj')]:
            plan.add_mat(b + gg + '.weight', lp + f'self_attn.{ss}.weight', src.shape(lp + f'self_attn.{ss}.weight'))
        plan.add_f32(b + 'attn_q_norm.weight', lp + 'self_attn.q_norm.weight', src.shape(lp + 'self_attn.q_norm.weight'))
        plan.add_f32(b + 'attn_k_norm.weight', lp + 'self_attn.k_norm.weight', src.shape(lp + 'self_attn.k_norm.weight'))
        for gg, ss in [('ffn_gate', 'gate_proj'), ('ffn_up', 'up_proj'), ('ffn_down', 'down_proj')]:
            plan.add_mat(b + gg + '.weight', lp + f'mlp.{ss}.weight', src.shape(lp + f'mlp.{ss}.weight'))
    # layers 5, 11, 17 full; others sliding (5:1 pattern, period 6)
    layer_types = ['full_attention' if (l + 1) % 6 == 0 else 'sliding_attention' for l in range(NL)]
    kv = [kv_u32('general.alignment', 32), kv_str('general.architecture', 'gemma3'),
          kv_u32('gemma3.block_count', NL), kv_u32('gemma3.embedding_length', E),
          kv_u32('gemma3.feed_forward_length', FF), kv_u32('gemma3.attention.head_count', NH),
          kv_u32('gemma3.attention.head_count_kv', NKV), kv_u32('gemma3.attention.key_length', HD),
          kv_u32('gemma3.attention.sliding_window', 512), kv_u32('gemma3.rope.dimension_count', HD),
          kv_f32('gemma3.attention.layer_norm_rms_epsilon', 1e-6),
          kv_f32('gemma3.attention.query_pre_attn_scalar', 256.0),
          kv_f32('gemma3.rope.freq_base', 1000000.0),
          kv_f32('gemma3.rope.local.freq_base', 10000.0),
          kv_u32('gemma3.vocab_size', 262144),
          kv_u32('tokenizer.ggml.eos_token_id', 1),
          kv_str('pulsar.fmt', plan.fmt)]
    return kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fmt', '--format', dest='fmt', choices=['q4_0', 'q4_q8head', 'q8_0'], default='q4_0')
    ap.add_argument('--lora')
    ap.add_argument('--lora-config')
    a = ap.parse_args()
    src = Src(a.src)
    lora = LoraMerge(a.lora, a.lora_config) if a.lora else None
    plan = Plan(a.fmt)
    kv = build_gemma3(src, plan)
    write_gguf(a.out, kv, plan, src, lora)


if __name__ == '__main__':
    main()
