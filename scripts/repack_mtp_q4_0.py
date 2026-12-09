#!/usr/bin/env python3
"""Extract and repack Qwen4-35B-A3B embedded MTP layer (blk.40) into Strata's Q4_0 drafter format.

The public Apache-2.0 `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` trunk shard
(`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`) ships an updated Dec-7
built-in MTP draft layer (`blk.40.*`) with `Q4_K` routed experts. On RDNA 3
(`gfx1100`), repacking those routed experts from `Q4_K` (ggml type 12) to
`Q4_0` (ggml type 2) matches Strata's fast `q4_0` native MTP expert kernel and
lifts speculative decode speed by +5.9% to +8.6% over the Dec-5 MTP head.

Supports two reproducible workflows:
  1. Direct GGUF extraction (standalone — requires only `numpy` and `gguf`):
       python scripts/repack_mtp_q4_0.py \
           --gguf /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
           --out /path/to/pack/mtp-dec7-q4_0-dvocab \
           --draft-vocab /path/to/Strata/data/draft_vocab_latin.bin
  2. Repack an existing Strata Q4_K MTP pack directory (copies `dense.bin`,
     `dense.txt`, and `draft_vocab.bin`, and converts `experts.bin` Q4_K -> Q4_0):
       python scripts/repack_mtp_q4_0.py \
           --src-pack /path/to/mtp-dec7-q4k-dvocab \
           --out /path/to/mtp-dec7-q4_0-dvocab

Dependencies:
  pip install numpy gguf
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

QK4_0 = 32
Q4_0_BLOCK_BYTES = 18


def _load_deps():
    try:
        import numpy as np  # type: ignore
        import gguf  # type: ignore
    except ImportError as exc:
        raise SystemExit("Missing dependencies (`numpy`, `gguf`). Install with: pip install numpy gguf") from exc
    return np, gguf, gguf.GGMLQuantizationType


def to_q8_0(np, gguf, Q, values) -> bytes:
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    return gguf.quants.quantize(arr, Q.Q8_0).tobytes()


def to_q4_0(np, gguf, Q, values) -> bytes:
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    return gguf.quants.quantize(arr, Q.Q4_0).tobytes()


def to_bf16(np, gguf, Q, values) -> bytes:
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    return gguf.quants.quantize(arr, Q.BF16).tobytes()


def to_f32(np, values) -> bytes:
    return np.ascontiguousarray(values, dtype="<f4").reshape(-1).tobytes()


class DenseWriter:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.lines: list[str] = []
        self.off = 0
        self.f = open(out_dir / "dense.bin", "wb")

    def add(self, name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        pad = (-self.off) % 256
        if pad:
            self.f.write(b"\0" * pad)
            self.off += pad
        self.f.write(raw)
        self.lines.append(f"{name} {kind} {rows} {cols} {self.off} {len(raw)}")
        self.off += len(raw)

    def close(self) -> int:
        self.f.close()
        (self.out_dir / "dense.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.off


def repack_from_pack(src_pack: Path, out_dir: Path, draft_vocab: Path | None) -> None:
    np, gguf, Q = _load_deps()
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_lines = (src_pack / "experts.txt").read_text(encoding="utf-8").splitlines()
    meta = dict(line.split(None, 1) for line in meta_lines if line.strip())
    gu_type = int(meta["gu_type"])
    d_type = int(meta["d_type"])
    n_expert = int(meta["n_expert"])
    n_embd = int(meta["n_embd"])
    n_ff = int(meta["n_ff"])
    src_blob = int(meta["blob_bytes"])

    gu_qtype = Q(gu_type)
    d_qtype = Q(d_type)
    gu_block_size, gu_type_size = gguf.GGML_QUANT_SIZES[gu_qtype]
    d_block_size, d_type_size = gguf.GGML_QUANT_SIZES[d_qtype]

    src_gu_row = (n_embd // gu_block_size) * gu_type_size
    src_d_row = (n_ff // d_block_size) * d_type_size
    expected_src_blob = 2 * n_ff * src_gu_row + n_embd * src_d_row
    if src_blob != expected_src_blob:
        raise ValueError(f"Source blob_bytes={src_blob} != expected {expected_src_blob}")

    dst_gu_row = (n_embd // QK4_0) * Q4_0_BLOCK_BYTES
    dst_d_row = (n_ff // QK4_0) * Q4_0_BLOCK_BYTES
    dst_blob = 2 * n_ff * dst_gu_row + n_embd * dst_d_row

    for fn in ("dense.bin", "dense.txt"):
        shutil.copy2(src_pack / fn, out_dir / fn)
    if draft_vocab is not None:
        shutil.copy2(draft_vocab, out_dir / "draft_vocab.bin")
    elif (src_pack / "draft_vocab.bin").is_file():
        shutil.copy2(src_pack / "draft_vocab.bin", out_dir / "draft_vocab.bin")

    gate_bytes = n_ff * src_gu_row
    up_bytes = n_ff * src_gu_row
    down_bytes = n_embd * src_d_row

    with open(src_pack / "experts.bin", "rb") as fin, open(out_dir / "experts.bin", "wb") as fout:
        for _ in range(n_expert):
            g_raw = np.frombuffer(fin.read(gate_bytes), dtype=np.uint8)
            u_raw = np.frombuffer(fin.read(up_bytes), dtype=np.uint8)
            d_raw = np.frombuffer(fin.read(down_bytes), dtype=np.uint8)
            g_f32 = gguf.quants.dequantize(g_raw, gu_qtype).astype(np.float32)
            u_f32 = gguf.quants.dequantize(u_raw, gu_qtype).astype(np.float32)
            d_f32 = gguf.quants.dequantize(d_raw, d_qtype).astype(np.float32)
            fout.write(to_q4_0(np, gguf, Q, g_f32))
            fout.write(to_q4_0(np, gguf, Q, u_f32))
            fout.write(to_q4_0(np, gguf, Q, d_f32))

    (out_dir / "experts.txt").write_text(
        f"format native\n"
        f"gu_type {int(Q.Q4_0)}\n"
        f"d_type {int(Q.Q4_0)}\n"
        f"n_expert {n_expert}\n"
        f"n_embd {n_embd}\n"
        f"n_ff {n_ff}\n"
        f"blob_bytes {dst_blob}\n",
        encoding="utf-8",
    )
    dt = time.time() - t0
    print(
        f"Repacked {n_expert} MTP experts ({gu_qtype.name}/{d_qtype.name} -> Q4_0) "
        f"into {out_dir} ({n_expert * dst_blob:,} bytes) in {dt:.1f}s"
    )


def extract_from_gguf(gguf_path: Path, out_dir: Path, draft_vocab: Path | None, plus_one_norms: bool) -> None:
    np, gguf, Q = _load_deps()
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = gguf.GGUFReader(str(gguf_path))
    tensors = {t.name: t for t in reader.tensors}

    def vals(name: str):
        t = tensors[name]
        return gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type).astype(np.float32)

    def mat(name: str):
        t = tensors[name]
        ne0 = int(t.shape[0])
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        return vals(name).reshape(ne1, ne0)

    def norm_vals(name: str):
        v = vals(name)
        return v + 1.0 if plus_one_norms else v

    def dense_q8(name: str) -> tuple[int, int, bytes]:
        t = tensors[name]
        rows, cols = int(t.shape[1]), int(t.shape[0])
        if t.tensor_type == Q.Q8_0:
            return rows, cols, np.ascontiguousarray(t.data).tobytes()
        return rows, cols, to_q8_0(np, gguf, Q, mat(name))

    w = DenseWriter(out_dir)

    # Input projection & norms (eh_proj -> fc_embedding | fc_hidden)
    eh = mat("blk.40.nextn.eh_proj.weight")
    n = 2048
    if eh.shape != (n, 2 * n):
        raise ValueError(f"Unexpected blk.40.nextn.eh_proj.weight shape {eh.shape}, expected ({n}, {2 * n})")
    w.add("pre_fc_norm_embedding.weight", "f32", 1, n, to_f32(np, norm_vals("blk.40.nextn.enorm.weight")))
    hn = norm_vals("blk.40.nextn.hnorm.weight")
    w.add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, to_f32(np, hn))
    w.add("fc_embedding.weight", "q8_0", n, n, to_q8_0(np, gguf, Q, eh[:, :n]))
    w.add("fc_hidden.weight", "q8_0", n, n, to_q8_0(np, gguf, Q, eh[:, n:]))

    # Attention / MLP hyper-connections
    def write_hc_pair(prefix: str, down_inject: str, up: str, norm: str) -> None:
        g = norm_vals(norm)
        w.add(f"{prefix}.hc_norm.weight", "f32", 1, g.size, to_f32(np, g))
        x = mat(down_inject)
        lr = x.shape[0] - 4
        w.add(f"{prefix}.input_mix_weight_down.weight", "bf16", lr, x.shape[1], to_bf16(np, gguf, Q, x[:lr]))
        w.add(f"{prefix}.block_inject_weight.weight", "bf16", 4, x.shape[1], to_bf16(np, gguf, Q, x[lr:]))
        u = mat(up)
        w.add(f"{prefix}.input_mix_weight_up.weight", "bf16", u.shape[0], u.shape[1], to_bf16(np, gguf, Q, u))

    write_hc_pair(
        "attn_hyper_connection",
        "blk.40.hc_attn_down_inject.weight",
        "blk.40.hc_attn_up.weight",
        "blk.40.hc_attn_norm.weight",
    )

    # Attention projections & norms
    for src, dst in (
        ("blk.40.attn_q.weight", "self_attn.q_proj.weight"),
        ("blk.40.attn_k.weight", "self_attn.k_proj.weight"),
        ("blk.40.attn_v.weight", "self_attn.v_proj.weight"),
        ("blk.40.attn_output.weight", "self_attn.o_proj.weight"),
    ):
        rows, cols, raw = dense_q8(src)
        w.add(dst, "q8_0", rows, cols, raw)
    for src, dst in (
        ("blk.40.attn_q_norm.weight", "self_attn.q_norm.weight"),
        ("blk.40.attn_k_norm.weight", "self_attn.k_norm.weight"),
    ):
        g = norm_vals(src)
        w.add(dst, "f32", 1, g.size, to_f32(np, g))

    write_hc_pair(
        "mlp_hyper_connection",
        "blk.40.hc_ffn_down_inject.weight",
        "blk.40.hc_ffn_up.weight",
        "blk.40.hc_ffn_norm.weight",
    )

    # Router & shared expert
    rg = mat("blk.40.ffn_gate_inp.weight")
    w.add("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], to_bf16(np, gguf, Q, rg))
    sg = vals("blk.40.ffn_gate_inp_shexp.weight")
    w.add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size, to_bf16(np, gguf, Q, sg))
    for src, dst in (
        ("blk.40.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
        ("blk.40.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
        ("blk.40.ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
    ):
        rows, cols, raw = dense_q8(src)
        w.add(dst, "q8_0", rows, cols, raw)

    # Low-rank HC head mixer
    hc_norm = norm_vals("blk.40.nextn.hc_head_norm.weight")
    w.add("hyper_connection_mixer.hc_norm.weight", "f32", 1, hc_norm.size, to_f32(np, hc_norm))
    hm = mat("blk.40.nextn.hc_head_down.weight")
    hu = mat("blk.40.nextn.hc_head_up.weight")
    w.add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hm.shape[0], hm.shape[1], to_bf16(np, gguf, Q, hm))
    w.add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], to_bf16(np, gguf, Q, hu))

    dense_bytes = w.close()

    # Routed experts -> Q4_0 native [gate | up | down] per expert
    gt = tensors["blk.40.ffn_gate_exps.weight"]
    ut = tensors["blk.40.ffn_up_exps.weight"]
    dt = tensors["blk.40.ffn_down_exps.weight"]
    n_embd, n_ff, n_expert = int(gt.shape[0]), int(gt.shape[1]), int(gt.shape[2])

    g_bs, g_ts = gguf.GGML_QUANT_SIZES[gt.tensor_type]
    u_bs, u_ts = gguf.GGML_QUANT_SIZES[ut.tensor_type]
    d_bs, d_ts = gguf.GGML_QUANT_SIZES[dt.tensor_type]

    g_eb = n_ff * (n_embd // g_bs) * g_ts
    u_eb = n_ff * (n_embd // u_bs) * u_ts
    d_eb = n_embd * (n_ff // d_bs) * d_ts

    g_arr = np.ascontiguousarray(gt.data).view(np.uint8).reshape(n_expert, g_eb)
    u_arr = np.ascontiguousarray(ut.data).view(np.uint8).reshape(n_expert, u_eb)
    d_arr = np.ascontiguousarray(dt.data).view(np.uint8).reshape(n_expert, d_eb)

    dst_gu_row = (n_embd // QK4_0) * Q4_0_BLOCK_BYTES
    dst_d_row = (n_ff // QK4_0) * Q4_0_BLOCK_BYTES
    dst_blob = 2 * n_ff * dst_gu_row + n_embd * dst_d_row

    with open(out_dir / "experts.bin", "wb") as fout:
        for e in range(n_expert):
            g_f32 = gguf.quants.dequantize(g_arr[e], gt.tensor_type).astype(np.float32)
            u_f32 = gguf.quants.dequantize(u_arr[e], ut.tensor_type).astype(np.float32)
            d_f32 = gguf.quants.dequantize(d_arr[e], dt.tensor_type).astype(np.float32)
            fout.write(to_q4_0(np, gguf, Q, g_f32))
            fout.write(to_q4_0(np, gguf, Q, u_f32))
            fout.write(to_q4_0(np, gguf, Q, d_f32))

    (out_dir / "experts.txt").write_text(
        f"format native\n"
        f"gu_type {int(Q.Q4_0)}\n"
        f"d_type {int(Q.Q4_0)}\n"
        f"n_expert {n_expert}\n"
        f"n_embd {n_embd}\n"
        f"n_ff {n_ff}\n"
        f"blob_bytes {dst_blob}\n",
        encoding="utf-8",
    )

    if draft_vocab is not None:
        shutil.copy2(draft_vocab, out_dir / "draft_vocab.bin")

    elapsed = time.time() - t0
    print(
        f"Extracted blk.40 from {gguf_path.name} -> {out_dir}: "
        f"dense.bin {dense_bytes:,} B ({len(w.lines)} tensors), "
        f"experts.bin {n_expert * dst_blob:,} B ({n_expert} x {dst_blob:,} B Q4_0) in {elapsed:.1f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", type=Path, help="Path to GSQ-RCO shard-1 GGUF containing blk.40.*")
    src.add_argument("--src-pack", type=Path, help="Existing Strata Q4_K MTP pack directory to repack to Q4_0")
    ap.add_argument("--out", type=Path, required=True, help="Output Strata MTP pack directory (e.g. mtp-dec7-q4_0-dvocab)")
    ap.add_argument("--draft-vocab", type=Path, default=None, help="Optional draft_vocab.bin to copy into output pack")
    ap.add_argument(
        "--plus-one-norms",
        action="store_true",
        help="Add +1.0 to blk.40 RMSNorm weights when extracting from raw checkpoints storing (w - 1); leave OFF for standard GGUF files",
    )
    args = ap.parse_args()

    if args.src_pack is not None:
        repack_from_pack(args.src_pack, args.out, args.draft_vocab)
    else:
        extract_from_gguf(args.gguf, args.out, args.draft_vocab, args.plus_one_norms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
