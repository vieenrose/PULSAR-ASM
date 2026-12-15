#!/usr/bin/env python3
"""HF safetensors -> quantized GGUF for pulsar_arm/bonsai2/fwd35{,_ref} (NOHAD mode).

Streaming converter: tensors are read from the mmap'ed safetensors, quantized in
1024-row chunks (uint8 codes only) and written straight to the output file.
Peak extra RAM is a few tens of MB regardless of tensor size.

Formats: q4_0      (default; GGUF type 2, 18 B/32 weights, fp16 scale, nibble code+8)
         q4_q8head (Q4_0 layers + Q8_0 token_embd/output head; hybrid)
         q8_0      (GGUF type 8, 34 B/32 weights, fp16 scale, int8 codes)
         pq2       (GGUF type 142, 34 B/128 weights, values {-1,0,1,2}*scale; ablation)
Models:  qwen35  = Qwen/Qwen3.5-0.8B text tower (Gated-DeltaNet + full attn)
         hunyuan = tencent/Hunyuan-0.5B-Instruct (dense GQA via full_attention_interval=1)
Optional LoRA merge (--lora/--lora-config) applied per chunk: W += (B@A)*(alpha/r).
"""
import argparse, json, struct, sys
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
        self.mods = {}  # base tensor name -> module prefix in adapter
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
    """C roundf: round half away from zero (GGML quantize_row_q*_ref uses roundf)."""
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def quantize_chunk_q4(W):
    """W [n,K] f32 (K % 32 == 0) -> uint8 [n, K/32, 18]. GGML Q4_0 layout.
    Exact GGML formula: d = amax/8 (f32), id = 1/d, d stored fp16, q = roundf(x*id)+8."""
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
    """W [n,K] f32 (K % 32 == 0) -> uint8 [n, K/32, 34]. GGML Q8_0 layout.
    Exact GGML formula: d = amax/127 (f32), id = 1/d, d stored fp16, q = roundf(x*id) int8."""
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


def quantize_chunk_pq2(W):
    """W [n,K] f32 (K % 128 == 0) -> uint8 [n, K/128, 34]. Codes {-1,0,1,2}, grid-searched scale."""
    n, K = W.shape
    B = W.reshape(n, K // 128, 128)
    amax = B.max(axis=2); amin = B.min(axis=2)
    span = np.maximum(amax - amin, 1e-12)
    best_s = np.zeros_like(span); best_e = np.full(span.shape, np.inf)
    for f in (0.20, 0.25, 0.30, 1/3, 0.40, 0.45, 0.50, 0.60, 0.75, 1.0):
        s = span * f
        q = np.clip(np.rint(B / s[..., None]), -1, 2)
        e = ((q * s[..., None] - B) ** 2).sum(axis=2)
        m = e < best_e
        best_e = np.where(m, e, best_e); best_s = np.where(m, s, best_s)
    codes = (np.clip(np.rint(B / best_s[..., None]), -1, 2) + 1).astype(np.uint8).reshape(n, K // 128, 32, 4)
    packed = codes[..., 0] | (codes[..., 1] << 2) | (codes[..., 2] << 4) | (codes[..., 3] << 6)
    d = best_s.astype(np.float16).view(np.uint16)
    out = np.empty((n, K // 128, 34), dtype=np.uint8)
    out[:, :, 0] = (d & 0xff).astype(np.uint8); out[:, :, 1] = ((d >> 8) & 0xff).astype(np.uint8)
    out[:, :, 2:] = packed
    return out.reshape(n * (K // 128) * 34)


class Plan:
    """Ordered tensor plan: (gguf_name, gguf_type, ne_dims, src_name_or_None, kind, aux)."""

    def __init__(self, fmt):
        self.fmt = {'q4': 'q4_0'}.get(fmt, fmt)
        self.items = []  # kind: 'mat' (quantized 2D), 'f32' (small), 'f32_conv', 'ssm_a', 'norm_plus1'

    def mat_kind(self, gname):
        if self.fmt == 'pq2':
            return 'pq2'
        if self.fmt == 'q8_0':
            return 'q8'
        if self.fmt == 'q4_q8head' and gname == 'token_embd.weight':
            return 'q8'
        return 'q4'

    def mat_bytes(self, rows, K, gname=''):
        k = self.mat_kind(gname)
        if k == 'q4':
            return rows * (K // 32) * 18
        if k == 'q8':
            return rows * (K // 32) * 34
        return rows * (K // 128) * 34

    def mat_type(self, gname=''):
        k = self.mat_kind(gname)
        return 2 if k == 'q4' else 8 if k == 'q8' else 142

    def quantize(self, W, gname=''):
        k = self.mat_kind(gname)
        if k == 'q4':
            return quantize_chunk_q4(W)
        if k == 'q8':
            return quantize_chunk_q8(W)
        return quantize_chunk_pq2(W)

    def add_mat(self, gname, src_name, shape, kind='mat'):
        self.items.append((kind, gname, self.mat_type(gname), [shape[1], shape[0]], self.mat_bytes(shape[0], shape[1], gname), src_name, None))

    def add_f32(self, gname, src_name, shape, kind='f32'):
        n = int(np.prod(shape)) if shape else 1
        self.items.append((kind, gname, 0, list(shape), n * 4, src_name, None))


def write_gguf(out_path, kv, plan, src, lora):
    align = 32
    # header + kv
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
        pos = infos_at
        for (kind, name, typ, ne, nbytes, sname, aux), o in zip(plan.items, offsets):
            nb = name.encode()
            f.write(struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(ne)))
            for d in ne:
                f.write(struct.pack('<Q', d))
            f.write(struct.pack('<IQ', typ, o))
        f.write(b'\x00' * (base - f.tell()))
        for kind, name, typ, ne, nbytes, sname, aux in plan.items:
            if kind.startswith('pad_') and kind != 'pad_norm':
                W = src.get(sname)
                if lora is not None:
                    dW = lora.delta_rows(sname, 0, W.shape[0])
                    if dW is not None:
                        W = W + dW
                if kind == 'pad_q':
                    O = np.zeros((8192, W.shape[1]), dtype=np.float32)
                    for h in range(16):
                        O[h * 512:h * 512 + 128] = W[h * 128:(h + 1) * 128]
                elif kind == 'pad_kv':
                    O = np.zeros((2048, W.shape[1]), dtype=np.float32)
                    for h in range(8):
                        O[h * 256:h * 256 + 128] = W[h * 128:(h + 1) * 128]
                elif kind == 'pad_o':
                    O = np.zeros((W.shape[0], 4096), dtype=np.float32)
                    for h in range(16):
                        O[:, h * 256:h * 256 + 128] = 2.0 * W[:, h * 128:(h + 1) * 128]
                for r0 in range(0, O.shape[0], 1024):
                    f.write(plan.quantize(np.ascontiguousarray(O[r0:r0 + 1024]), name).tobytes())
                del W, O
            elif kind == 'pad_norm':
                a = np.ones(256, dtype=np.float32)
                a[:128] = src.get(sname)
                f.write(a.tobytes())
            elif kind == 'mat':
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
            elif kind == 'ssm_a':
                a = (-np.exp(src.get(sname))).astype(np.float32)
                f.write(a.tobytes())
            elif kind == 'f32_conv':
                a = src.get(sname)
                f.write(np.ascontiguousarray(a[:, 0, :], dtype=np.float32).tobytes())
            elif kind == 'norm_plus1':
                a = src.get(sname) + 1.0
                f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())
            else:
                a = src.get(sname)
                f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())
            pad = (-f.tell()) % align
            if pad and f.tell() < base + off:
                f.write(b'\x00' * pad)
    print(f'wrote {out_path}: {off/1e6:.1f} MB data, {len(plan.items)} tensors')


def kv_u32(k, v):
    return (k, 4, struct.pack('<I', v))


def kv_f32(k, v):
    return (k, 6, struct.pack('<f', v))


def kv_str(k, v):
    b = v.encode()
    return (k, 8, struct.pack('<Q', len(b)) + b)


def common_kv(NL, E, FF, NH, NKV, HD, NK, NV, fai, nrot, eps, base, no_gate, qk_after):
    DS = 128
    return [kv_u32('general.alignment', 32), kv_str('general.architecture', 'qwen35'),
            kv_u32('qwen35.block_count', NL), kv_u32('qwen35.embedding_length', E),
            kv_u32('qwen35.feed_forward_length', FF), kv_u32('qwen35.attention.head_count', NH),
            kv_u32('qwen35.attention.head_count_kv', NKV), kv_u32('qwen35.attention.key_length', HD),
            kv_u32('qwen35.ssm.group_count', NK), kv_u32('qwen35.ssm.time_step_rank', NV),
            kv_u32('qwen35.ssm.state_size', DS), kv_u32('qwen35.ssm.inner_size', NV * DS),
            kv_u32('qwen35.ssm.conv_kernel', 4), kv_u32('qwen35.full_attention_interval', fai),
            kv_u32('qwen35.rope.dimension_count', nrot),
            kv_u32('prism.hadamard.tied_output', 1),
            kv_u32('pulsar.nohad', 1), kv_u32('pulsar.no_gate', no_gate), kv_u32('pulsar.qk_after_rope', qk_after),
            kv_f32('qwen35.attention.layer_norm_rms_epsilon', eps), kv_f32('qwen35.rope.freq_base', base)]


def build_qwen35(src, plan):
    P = 'model.language_model.'
    NL = 24
    plan.add_mat('token_embd.weight', P + 'embed_tokens.weight', src.shape(P + 'embed_tokens.weight'))
    plan.add_f32('output_norm.weight', P + 'norm.weight', src.shape(P + 'norm.weight'), 'norm_plus1')
    for l in range(NL):
        lp = f'{P}layers.{l}.'; b = f'blk.{l}.'
        plan.add_f32(b + 'attn_norm.weight', lp + 'input_layernorm.weight', src.shape(lp + 'input_layernorm.weight'), 'norm_plus1')
        plan.add_f32(b + 'post_attention_norm.weight', lp + 'post_attention_layernorm.weight', src.shape(lp + 'post_attention_layernorm.weight'), 'norm_plus1')
        if (l + 1) % 4 == 0:
            for gg, ss in [('attn_q', 'q_proj'), ('attn_k', 'k_proj'), ('attn_v', 'v_proj'), ('attn_output', 'o_proj')]:
                plan.add_mat(b + gg + '.weight', lp + f'self_attn.{ss}.weight', src.shape(lp + f'self_attn.{ss}.weight'))
            plan.add_f32(b + 'attn_q_norm.weight', lp + 'self_attn.q_norm.weight', src.shape(lp + 'self_attn.q_norm.weight'), 'norm_plus1')
            plan.add_f32(b + 'attn_k_norm.weight', lp + 'self_attn.k_norm.weight', src.shape(lp + 'self_attn.k_norm.weight'), 'norm_plus1')
        else:
            la = lp + 'linear_attn.'
            plan.add_mat(b + 'attn_qkv.weight', la + 'in_proj_qkv.weight', src.shape(la + 'in_proj_qkv.weight'))
            plan.add_mat(b + 'attn_gate.weight', la + 'in_proj_z.weight', src.shape(la + 'in_proj_z.weight'))
            plan.add_mat(b + 'ssm_out.weight', la + 'out_proj.weight', src.shape(la + 'out_proj.weight'))
            plan.add_f32(b + 'ssm_alpha.weight', la + 'in_proj_a.weight', src.shape(la + 'in_proj_a.weight'))
            plan.add_f32(b + 'ssm_beta.weight', la + 'in_proj_b.weight', src.shape(la + 'in_proj_b.weight'))
            plan.add_f32(b + 'ssm_a', la + 'A_log', src.shape(la + 'A_log'), 'ssm_a')
            plan.add_f32(b + 'ssm_conv1d.weight', la + 'conv1d.weight', [6144, 4], 'f32_conv')
            plan.add_f32(b + 'ssm_dt.bias', la + 'dt_bias', src.shape(la + 'dt_bias'))
            plan.add_f32(b + 'ssm_norm.weight', la + 'norm.weight', src.shape(la + 'norm.weight'))
        for gg, ss in [('ffn_gate', 'gate_proj'), ('ffn_up', 'up_proj'), ('ffn_down', 'down_proj')]:
            plan.add_mat(b + gg + '.weight', lp + f'mlp.{ss}.weight', src.shape(lp + f'mlp.{ss}.weight'))
    kv = common_kv(NL, 1024, 3584, 8, 2, 256, 16, 16, 4, 64, 1e-6, 10000000.0, 0, 0)
    return kv


def build_hunyuan_padded(src, plan, rope_base):
    """Hunyuan HD=128 -> engine HD=256 by zero-padding heads (exact), gate rows zero
    (sigmoid(0)=0.5, compensated by o_proj x2), QK-norm after RoPE is an engine flag.
    Padded dims contribute 0 to scores/values; q/k RMS over 256 with zero pads = RMS over 128."""
    plan.hunyuan_pad = True
    return build_hunyuan(src, plan, rope_base, padded=True)


def build_hunyuan(src, plan, rope_base, padded=False):
    P = 'model.'
    NL = 24
    plan.add_mat('token_embd.weight', P + 'embed_tokens.weight', src.shape(P + 'embed_tokens.weight'))
    plan.add_f32('output_norm.weight', P + 'norm.weight', src.shape(P + 'norm.weight'))
    for l in range(NL):
        lp = f'{P}layers.{l}.'; b = f'blk.{l}.'
        plan.add_f32(b + 'attn_norm.weight', lp + 'input_layernorm.weight', src.shape(lp + 'input_layernorm.weight'))
        plan.add_f32(b + 'post_attention_norm.weight', lp + 'post_attention_layernorm.weight', src.shape(lp + 'post_attention_layernorm.weight'))
        if padded:
            plan.add_mat(b + 'attn_q.weight', lp + 'self_attn.q_proj.weight', [8192, 1024], 'pad_q')
            plan.add_mat(b + 'attn_k.weight', lp + 'self_attn.k_proj.weight', [2048, 1024], 'pad_kv')
            plan.add_mat(b + 'attn_v.weight', lp + 'self_attn.v_proj.weight', [2048, 1024], 'pad_kv')
            plan.add_mat(b + 'attn_output.weight', lp + 'self_attn.o_proj.weight', [1024, 4096], 'pad_o')
            plan.add_f32(b + 'attn_q_norm.weight', lp + 'self_attn.query_layernorm.weight', [256], 'pad_norm')
            plan.add_f32(b + 'attn_k_norm.weight', lp + 'self_attn.key_layernorm.weight', [256], 'pad_norm')
        else:
            for gg, ss in [('attn_q', 'q_proj'), ('attn_k', 'k_proj'), ('attn_v', 'v_proj'), ('attn_output', 'o_proj')]:
                plan.add_mat(b + gg + '.weight', lp + f'self_attn.{ss}.weight', src.shape(lp + f'self_attn.{ss}.weight'))
            plan.add_f32(b + 'attn_q_norm.weight', lp + 'self_attn.query_layernorm.weight', src.shape(lp + 'self_attn.query_layernorm.weight'))
            plan.add_f32(b + 'attn_k_norm.weight', lp + 'self_attn.key_layernorm.weight', src.shape(lp + 'self_attn.key_layernorm.weight'))
        for gg, ss in [('ffn_gate', 'gate_proj'), ('ffn_up', 'up_proj'), ('ffn_down', 'down_proj')]:
            plan.add_mat(b + gg + '.weight', lp + f'mlp.{ss}.weight', src.shape(lp + f'mlp.{ss}.weight'))
    kv = common_kv(NL, 1024, 3584, 16, 8, 256 if padded else 128, 16, 16, 1, 128, 1e-5, rope_base, 0 if padded else 1, 1)
    if padded:
        kv.append(kv_f32('pulsar.attn_scale', 0.08838834764831845))  # 1/sqrt(128), true Hunyuan scale
    return kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['qwen35', 'hunyuan'])
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fmt', '--format', dest='fmt', choices=['q4_0', 'q4_q8head', 'q8_0', 'q4', 'pq2'], default='q4_0')
    ap.add_argument('--lora')
    ap.add_argument('--lora-config')
    ap.add_argument('--rope-base', type=float, default=None)
    ap.add_argument('--padded', action='store_true', help='hunyuan: pad HD128->256 for the sm53 engine')
    a = ap.parse_args()
    src = Src(a.src)
    lora = LoraMerge(a.lora, a.lora_config) if a.lora else None
    plan = Plan(a.fmt)
    if a.model == 'qwen35':
        kv = build_qwen35(src, plan)
    elif a.padded:
        kv = build_hunyuan_padded(src, plan, a.rope_base or 10000.0)
    else:
        kv = build_hunyuan(src, plan, a.rope_base or 10000.0)
    write_gguf(a.out, kv, plan, src, lora)


if __name__ == '__main__':
    main()
