#!/usr/bin/env python3
"""
Generate tiny, valid GGUF v3 synthetic MoE models for EdgeMesh EP testing:
  1. qwen3moe  (standard MoE: 2 layers, 8 experts, top-2)
  2. qwen4exp  (Qwen4-style hybrid MoE: 4 layers = 3 linear Gated DeltaNet + 1 full QSA,
                Hyper-Connections hc=2, PLE n-gram hash table, 16 experts, top-4, shared expert)
Uses pure stdlib (no numpy/torch dependency).
"""

import argparse
import math
import os
import random
import struct

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


def align_up(n, a=32):
    r = n % a
    return n if r == 0 else n + (a - r)


class GgufWriter:
    def __init__(self, alignment=32):
        self.alignment = alignment
        self.kv = []
        self.tensors = []  # (name, dims_ne, ggml_type, raw_bytes)

    def add_str(self, k, v):
        self.kv.append((k, GGUF_TYPE_STRING, v))

    def add_u32(self, k, v):
        self.kv.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_i32(self, k, v):
        self.kv.append((k, GGUF_TYPE_INT32, int(v)))

    def add_f32(self, k, v):
        self.kv.append((k, GGUF_TYPE_FLOAT32, float(v)))

    def add_bool(self, k, v):
        self.kv.append((k, GGUF_TYPE_BOOL, bool(v)))

    def add_arr_str(self, k, vals):
        self.kv.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, list(vals))))

    def add_arr_f32(self, k, vals):
        self.kv.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, [float(x) for x in vals])))

    def add_arr_i32(self, k, vals):
        self.kv.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [int(x) for x in vals])))

    def add_arr_u32(self, k, vals):
        self.kv.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [int(x) for x in vals])))

    def add_arr_u64(self, k, vals):
        self.kv.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT64, [int(x) for x in vals])))

    def _pack_f32(self, vals):
        return struct.pack(f"<{len(vals)}f", *vals)

    def _pack_q8_0(self, vals):
        # Q8_0 block: 32 elements -> fp16 scale (2 bytes) + 32 int8 (32 bytes) = 34 bytes
        out = bytearray()
        n = len(vals)
        assert n % 32 == 0
        for i in range(0, n, 32):
            blk = vals[i:i + 32]
            amax = max(abs(x) for x in blk)
            d = amax / 127.0 if amax > 0 else 0.0
            inv_d = 1.0 / d if d > 0 else 0.0
            out.extend(struct.pack("<e", d))
            qs = [max(-127, min(127, int(round(x * inv_d)))) for x in blk]
            out.extend(struct.pack("<32b", *qs))
        return bytes(out)

    def add_tensor(self, name, ne, vals, ggml_type=GGML_TYPE_F32):
        # ne is in ggml order [ne0, ne1, ne2, ...]
        count = 1
        for d in ne:
            count *= d
        assert len(vals) == count, f"{name}: expected {count}, got {len(vals)}"
        if ggml_type == GGML_TYPE_Q8_0 and ne[0] % 32 == 0:
            raw = self._pack_q8_0(vals)
        else:
            ggml_type = GGML_TYPE_F32
            raw = self._pack_f32(vals)
        self.tensors.append((name, list(ne), ggml_type, raw))

    def _write_str(self, f, s):
        b = s.encode("utf-8")
        f.write(struct.pack("<Q", len(b)))
        f.write(b)

    def write(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kv)))
            for k, t, v in self.kv:
                self._write_str(f, k)
                f.write(struct.pack("<I", t))
                if t == GGUF_TYPE_STRING:
                    self._write_str(f, v)
                elif t == GGUF_TYPE_UINT32:
                    f.write(struct.pack("<I", v))
                elif t == GGUF_TYPE_INT32:
                    f.write(struct.pack("<i", v))
                elif t == GGUF_TYPE_FLOAT32:
                    f.write(struct.pack("<f", v))
                elif t == GGUF_TYPE_BOOL:
                    f.write(struct.pack("<?", v))
                elif t == GGUF_TYPE_ARRAY:
                    et, vals = v
                    f.write(struct.pack("<IQ", et, len(vals)))
                    for x in vals:
                        if et == GGUF_TYPE_STRING:
                            self._write_str(f, x)
                        elif et == GGUF_TYPE_FLOAT32:
                            f.write(struct.pack("<f", x))
                        elif et == GGUF_TYPE_INT32:
                            f.write(struct.pack("<i", x))
                        elif et == GGUF_TYPE_UINT32:
                            f.write(struct.pack("<I", x))
                        elif et == GGUF_TYPE_UINT64:
                            f.write(struct.pack("<Q", x))
                        else:
                            raise ValueError(f"Unsupported array elem type {et}")
                else:
                    raise ValueError(f"Unsupported KV type {t}")

            # Tensor infos with aligned relative offsets
            offset = 0
            offsets = []
            for name, ne, ggml_type, raw in self.tensors:
                self._write_str(f, name)
                f.write(struct.pack("<I", len(ne)))
                for d in ne:
                    f.write(struct.pack("<Q", d))
                f.write(struct.pack("<IQ", ggml_type, offset))
                offsets.append(offset)
                offset = align_up(offset + len(raw), self.alignment)

            # Pad to alignment before data section
            cur = f.tell()
            padded = align_up(cur, self.alignment)
            if padded > cur:
                f.write(b"\x00" * (padded - cur))

            data_start = f.tell()
            for (name, ne, ggml_type, raw), rel_off in zip(self.tensors, offsets):
                target = data_start + rel_off
                cur = f.tell()
                if target > cur:
                    f.write(b"\x00" * (target - cur))
                f.write(raw)


def rand_vec(rng, n, scale=0.05):
    return [rng.uniform(-scale, scale) for _ in range(n)]


def ones_vec(n, val=1.0):
    return [val] * n


def add_minimal_vocab(w, n_vocab):
    tokens = [f"t{i}" for i in range(n_vocab)]
    tokens[0] = "<unk>"
    tokens[1] = "<s>"
    tokens[2] = "</s>"
    scores = [0.0] * n_vocab
    token_types = [1] * n_vocab
    token_types[0] = 2
    token_types[1] = 3
    token_types[2] = 3
    w.add_str("tokenizer.ggml.model", "llama")
    w.add_arr_str("tokenizer.ggml.tokens", tokens)
    w.add_arr_f32("tokenizer.ggml.scores", scores)
    w.add_arr_i32("tokenizer.ggml.token_type", token_types)
    w.add_u32("tokenizer.ggml.bos_token_id", 1)
    w.add_u32("tokenizer.ggml.eos_token_id", 2)
    w.add_u32("tokenizer.ggml.unknown_token_id", 0)
    w.add_bool("tokenizer.ggml.add_bos_token", False)


def build_qwen4exp(out_path, seed=42, use_q8=False):
    rng = random.Random(seed)
    w = GgufWriter(alignment=32)

    arch = "qwen4exp"
    n_vocab = 64
    n_embd = 64
    n_layer = 4          # 3 linear Gated DeltaNet (0,1,2) + 1 full QSA (3)
    n_head = 4
    n_head_kv = 2
    head_dim = 16
    n_ff = 64
    n_ff_exp = 32
    n_ff_shexp = 32
    n_expert = 16
    n_expert_used = 4
    hc = 2
    hc_lr = 16
    hc_dim = hc * n_embd

    # Linear attention (DeltaNet)
    ssm_d_conv = 4
    ssm_d_state = 16
    ssm_n_group = 2
    ssm_dt_rank = 4
    ssm_d_inner = ssm_d_state * ssm_dt_rank
    key_dim = ssm_d_state * ssm_n_group
    value_dim = ssm_d_state * ssm_dt_rank
    conv_dim = key_dim * 2 + value_dim

    # Indexer (QSA)
    idx_n_head = 2
    idx_dim = 16
    idx_top_k = 8
    compress_ratio = 2

    # PLE
    ple_layers = [0]
    ple_ngram = 2
    ple_heads_per_ngram = 2
    ple_n_heads = (ple_ngram - 1) * ple_heads_per_ngram
    ple_conv_kernel = 4
    ple_head_dim = n_embd // ple_n_heads  # ple_n_heads * ple_head_dim == n_embd
    ple_vocab_per_head = 32
    ple_offsets = [h * ple_vocab_per_head for h in range(ple_n_heads)]
    ple_vocabs = [ple_vocab_per_head] * ple_n_heads
    ple_rows = ple_n_heads * ple_vocab_per_head

    w.add_str("general.architecture", arch)
    w.add_str("general.name", "Qwen4-35B-A3B-Synthetic-EP-Test")
    w.add_u32(f"{arch}.block_count", n_layer)
    w.add_u32(f"{arch}.context_length", 128)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_arr_i32(f"{arch}.rope.dimension_sections", [head_dim // 4, head_dim // 4, 0, 0])

    w.add_u32(f"{arch}.expert_count", n_expert)
    w.add_u32(f"{arch}.expert_used_count", n_expert_used)
    w.add_u32(f"{arch}.expert_feed_forward_length", n_ff_exp)
    w.add_u32(f"{arch}.expert_shared_feed_forward_length", n_ff_shexp)
    w.add_f32(f"{arch}.expert_weights_scale", 1.25)

    w.add_u32(f"{arch}.ssm.conv_kernel", ssm_d_conv)
    w.add_u32(f"{arch}.ssm.inner_size", ssm_d_inner)
    w.add_u32(f"{arch}.ssm.state_size", ssm_d_state)
    w.add_u32(f"{arch}.ssm.time_step_rank", ssm_dt_rank)
    w.add_u32(f"{arch}.ssm.group_count", ssm_n_group)

    w.add_u32(f"{arch}.hyper_connection.count", hc)
    w.add_u32(f"{arch}.hyper_connection.low_rank", hc_lr)

    w.add_u32(f"{arch}.attention.indexer.head_count", idx_n_head)
    w.add_u32(f"{arch}.attention.indexer.key_length", idx_dim)
    w.add_u32(f"{arch}.attention.indexer.top_k", idx_top_k)
    w.add_arr_u32(f"{arch}.attention.compress_ratios", [0, 0, 0, compress_ratio])
    w.add_u32(f"{arch}.full_attention_interval", 4)

    w.add_arr_u32(f"{arch}.ple.layers", ple_layers)
    w.add_u32(f"{arch}.ple.ngram_size", ple_ngram)
    w.add_u32(f"{arch}.ple.heads_per_ngram", ple_heads_per_ngram)
    w.add_u32(f"{arch}.ple.conv_kernel", ple_conv_kernel)
    w.add_u32(f"{arch}.ple.eos_token_id", 2)
    w.add_u32(f"{arch}.embedding_length_per_layer_input", ple_head_dim)
    w.add_arr_u64(f"{arch}.ple.layer_multipliers", [1000003, 1000033])
    w.add_arr_u64(f"{arch}.ple.head_offsets", ple_offsets)
    w.add_arr_u64(f"{arch}.ple.head_vocab_sizes", ple_vocabs)

    add_minimal_vocab(w, n_vocab)

    wt_type = GGML_TYPE_Q8_0 if use_q8 else GGML_TYPE_F32

    w.add_tensor("token_embd.weight", [n_embd, n_vocab], rand_vec(rng, n_embd * n_vocab, 0.2), GGML_TYPE_F32)
    w.add_tensor("output_hc_norm.weight", [n_embd, hc], ones_vec(n_embd * hc, 1.0), GGML_TYPE_F32)
    w.add_tensor("output_hc_down.weight", [hc_dim, hc_lr], rand_vec(rng, hc_dim * hc_lr, 0.1), wt_type)
    w.add_tensor("output_hc_up.weight", [hc_lr, hc_dim], rand_vec(rng, hc_lr * hc_dim, 0.1), wt_type)
    w.add_tensor("output.weight", [n_embd, n_vocab], rand_vec(rng, n_embd * n_vocab, 0.2), wt_type)
    w.add_tensor("per_layer_token_embd.weight", [ple_head_dim, ple_rows], rand_vec(rng, ple_head_dim * ple_rows, 0.05), GGML_TYPE_F32)

    for il in range(n_layer):
        w.add_tensor(f"blk.{il}.hc_attn_norm.weight", [n_embd, hc], ones_vec(n_embd * hc, 1.0), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.hc_attn_up.weight", [hc_lr, hc_dim], rand_vec(rng, hc_lr * hc_dim, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.hc_attn_down.weight", [hc_dim, hc_lr], rand_vec(rng, hc_dim * hc_lr, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.hc_attn_inject.weight", [hc_dim, hc], rand_vec(rng, hc_dim * hc, 0.08), wt_type)

        w.add_tensor(f"blk.{il}.hc_ffn_norm.weight", [n_embd, hc], ones_vec(n_embd * hc, 1.0), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.hc_ffn_up.weight", [hc_lr, hc_dim], rand_vec(rng, hc_lr * hc_dim, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.hc_ffn_down.weight", [hc_dim, hc_lr], rand_vec(rng, hc_dim * hc_lr, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.hc_ffn_inject.weight", [hc_dim, hc], rand_vec(rng, hc_dim * hc, 0.08), wt_type)

        is_recr = (il + 1) % 4 != 0
        if is_recr:
            w.add_tensor(f"blk.{il}.attn_qkv.weight", [n_embd, conv_dim], rand_vec(rng, n_embd * conv_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.attn_gate.weight", [n_embd, value_dim], rand_vec(rng, n_embd * value_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.ssm_conv1d.weight", [ssm_d_conv, conv_dim], rand_vec(rng, ssm_d_conv * conv_dim, 0.1), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.ssm_dt.bias", [ssm_dt_rank], rand_vec(rng, ssm_dt_rank, 0.1), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.ssm_a", [ssm_dt_rank], [-0.5 - 0.1 * i for i in range(ssm_dt_rank)], GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.ssm_beta.weight", [n_embd, ssm_dt_rank], rand_vec(rng, n_embd * ssm_dt_rank, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.ssm_alpha.weight", [n_embd, ssm_dt_rank], rand_vec(rng, n_embd * ssm_dt_rank, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.ssm_norm.weight", [ssm_d_state], ones_vec(ssm_d_state, 1.0), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.ssm_out.weight", [value_dim, n_embd], rand_vec(rng, value_dim * n_embd, 0.08), wt_type)
        else:
            q_dim = head_dim * n_head * 2
            kv_dim = head_dim * n_head_kv
            w.add_tensor(f"blk.{il}.attn_q.weight", [n_embd, q_dim], rand_vec(rng, n_embd * q_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.attn_k.weight", [n_embd, kv_dim], rand_vec(rng, n_embd * kv_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.attn_v.weight", [n_embd, kv_dim], rand_vec(rng, n_embd * kv_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.attn_output.weight", [head_dim * n_head, n_embd], rand_vec(rng, head_dim * n_head * n_embd, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.attn_q_norm.weight", [head_dim], ones_vec(head_dim, 1.0), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.attn_k_norm.weight", [head_dim], ones_vec(head_dim, 1.0), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.indexer.q_proj.weight", [n_embd, idx_n_head * idx_dim], rand_vec(rng, n_embd * idx_n_head * idx_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.indexer.k_proj.weight", [n_embd, idx_dim], rand_vec(rng, n_embd * idx_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.indexer.q_norm.weight", [idx_dim], ones_vec(idx_dim, 1.0), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.indexer.k_norm.weight", [idx_dim], ones_vec(idx_dim, 1.0), GGML_TYPE_F32)

        if il in ple_layers:
            w.add_tensor(f"blk.{il}.ple_key.weight", [n_embd, hc_dim], rand_vec(rng, n_embd * hc_dim, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.ple_value.weight", [n_embd, n_embd], rand_vec(rng, n_embd * n_embd, 0.08), wt_type)
            w.add_tensor(f"blk.{il}.ple_norm_key.weight", [n_embd, hc], ones_vec(n_embd * hc, 1.0), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.ple_norm_query.weight", [n_embd, hc], ones_vec(n_embd * hc, 1.0), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.ple_norm_conv.weight", [n_embd, hc], ones_vec(n_embd * hc, 1.0), GGML_TYPE_F32)
            w.add_tensor(f"blk.{il}.ple_conv1d.weight", [ple_conv_kernel, hc_dim], rand_vec(rng, ple_conv_kernel * hc_dim, 0.1), GGML_TYPE_F32)

        # Routed MoE experts (separate gate/up/down, 3D with expert index on dim 2)
        w.add_tensor(f"blk.{il}.ffn_gate_inp.weight", [n_embd, n_expert], rand_vec(rng, n_embd * n_expert, 0.2), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.ffn_gate_exps.weight", [n_embd, n_ff_exp, n_expert], rand_vec(rng, n_embd * n_ff_exp * n_expert, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.ffn_up_exps.weight", [n_embd, n_ff_exp, n_expert], rand_vec(rng, n_embd * n_ff_exp * n_expert, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.ffn_down_exps.weight", [n_ff_exp, n_embd, n_expert], rand_vec(rng, n_ff_exp * n_embd * n_expert, 0.08), wt_type)

        # Shared expert with sigmoid gate
        w.add_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight", [n_embd], rand_vec(rng, n_embd, 0.1), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.ffn_gate_shexp.weight", [n_embd, n_ff_shexp], rand_vec(rng, n_embd * n_ff_shexp, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.ffn_up_shexp.weight", [n_embd, n_ff_shexp], rand_vec(rng, n_embd * n_ff_shexp, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.ffn_down_shexp.weight", [n_ff_shexp, n_embd], rand_vec(rng, n_ff_shexp * n_embd, 0.08), wt_type)

    w.write(out_path)
    print(f"Wrote synthetic qwen4exp GGUF: {out_path} ({os.path.getsize(out_path)} bytes)")


def build_qwen3moe(out_path, seed=123, use_q8=False):
    rng = random.Random(seed)
    w = GgufWriter(alignment=32)

    arch = "qwen3moe"
    n_vocab = 64
    n_embd = 64
    n_layer = 2
    n_head = 4
    n_head_kv = 2
    head_dim = 16
    n_ff = 64
    n_ff_exp = 32
    n_expert = 8
    n_expert_used = 2

    w.add_str("general.architecture", arch)
    w.add_str("general.name", "Qwen3MoE-Synthetic-EP-Test")
    w.add_u32(f"{arch}.block_count", n_layer)
    w.add_u32(f"{arch}.context_length", 128)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_u32(f"{arch}.expert_count", n_expert)
    w.add_u32(f"{arch}.expert_used_count", n_expert_used)
    w.add_u32(f"{arch}.expert_feed_forward_length", n_ff_exp)
    w.add_bool(f"{arch}.norm_top_k_prob", True)

    add_minimal_vocab(w, n_vocab)

    wt_type = GGML_TYPE_Q8_0 if use_q8 else GGML_TYPE_F32
    w.add_tensor("token_embd.weight", [n_embd, n_vocab], rand_vec(rng, n_embd * n_vocab, 0.2), GGML_TYPE_F32)
    w.add_tensor("output_norm.weight", [n_embd], ones_vec(n_embd, 1.0), GGML_TYPE_F32)
    w.add_tensor("output.weight", [n_embd, n_vocab], rand_vec(rng, n_embd * n_vocab, 0.2), wt_type)

    for il in range(n_layer):
        w.add_tensor(f"blk.{il}.attn_norm.weight", [n_embd], ones_vec(n_embd, 1.0), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.attn_q.weight", [n_embd, n_head * head_dim], rand_vec(rng, n_embd * n_head * head_dim, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.attn_k.weight", [n_embd, n_head_kv * head_dim], rand_vec(rng, n_embd * n_head_kv * head_dim, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.attn_v.weight", [n_embd, n_head_kv * head_dim], rand_vec(rng, n_embd * n_head_kv * head_dim, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.attn_output.weight", [n_head * head_dim, n_embd], rand_vec(rng, n_head * head_dim * n_embd, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.attn_q_norm.weight", [head_dim], ones_vec(head_dim, 1.0), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.attn_k_norm.weight", [head_dim], ones_vec(head_dim, 1.0), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.ffn_norm.weight", [n_embd], ones_vec(n_embd, 1.0), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.ffn_gate_inp.weight", [n_embd, n_expert], rand_vec(rng, n_embd * n_expert, 0.2), GGML_TYPE_F32)
        w.add_tensor(f"blk.{il}.ffn_gate_exps.weight", [n_embd, n_ff_exp, n_expert], rand_vec(rng, n_embd * n_ff_exp * n_expert, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.ffn_up_exps.weight", [n_embd, n_ff_exp, n_expert], rand_vec(rng, n_embd * n_ff_exp * n_expert, 0.08), wt_type)
        w.add_tensor(f"blk.{il}.ffn_down_exps.weight", [n_ff_exp, n_embd, n_expert], rand_vec(rng, n_ff_exp * n_embd * n_expert, 0.08), wt_type)

    w.write(out_path)
    print(f"Wrote synthetic qwen3moe GGUF: {out_path} ({os.path.getsize(out_path)} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["qwen3moe", "qwen4exp", "both"], default="both")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--q8", action="store_true")
    args = ap.parse_args()
    if args.arch in ("qwen3moe", "both"):
        build_qwen3moe(os.path.join(args.out_dir, "synth_qwen3moe.gguf"), use_q8=args.q8)
    if args.arch in ("qwen4exp", "both"):
        build_qwen4exp(os.path.join(args.out_dir, "synth_qwen4exp.gguf"), use_q8=args.q8)


if __name__ == "__main__":
    main()
