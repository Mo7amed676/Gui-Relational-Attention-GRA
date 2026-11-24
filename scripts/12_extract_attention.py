"""Step 7: extract per-layer, per-head attention from Qwen2.5-VL-architecture models (Qwen / UI-TARS / GTA1).

For every item we run ONE forward pass over the prompt (no generation) and recompute attention only for
two query sets, from the saved hidden states (so no full N x N attention matrix is ever built):
  - "last"  : the final prompt token (the position that starts the answer)
  - "instr" : the mean over the instruction tokens (the text after the image)
For each (layer, head) and each query set we keep the attention over the VISUAL tokens only and store:
  mass_t / mass_d : raw attention mass inside the target / distractor box (fraction of ALL attention)
  vis_mass        : raw attention mass on all visual tokens
  cx, cy          : centre of mass of the (re-normalised) visual attention map, in 0..1 image coordinates
Per twin pair (same image, two instructions) we also store, per layer/head/query set:
  jsd             : Jensen-Shannon divergence between the two re-normalised visual maps
  cdist           : distance between the two centres of mass
Output: one small .npz per pair in --out (resumable: finished pairs are skipped).
Usage on Kaggle: see the cell in the chat. Local self-test: python scripts/12_extract_attention.py --selftest
"""
import os, sys, json, glob, time, gc, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

QTYPES = ("last", "instr")


def _repeat_kv(x, n):
    if n == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n, s, d).reshape(b, h * n, s, d)


@torch.no_grad()
def attention_rows(model, hidden_states, position_ids, qsets, key_idx):
    """Return tensor (L, Q, H, K): attention of query set q (mean over its positions) over the key positions
    key_idx, for every layer. qsets: list of LongTensors (positions). Causal mask applied per query row."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
    dec = model.model
    n_layers = len(dec.layers)
    seq_len = hidden_states[0].shape[1]
    all_q = torch.cat(qsets).unique(sorted=True)
    pos_in_all = {int(p): i for i, p in enumerate(all_q.tolist())}
    cos_full, sin_full = dec.rotary_emb(hidden_states[0], position_ids.to(hidden_states[0].device))
    out = []
    for li in range(n_layers):
        layer = dec.layers[li]
        sa = layer.self_attn
        dev = layer.input_layernorm.weight.device
        x = layer.input_layernorm(hidden_states[li].to(dev))
        q_in = x[:, all_q.to(dev), :]
        q = sa.q_proj(q_in).view(1, len(all_q), sa.num_heads, sa.head_dim).transpose(1, 2)
        k = sa.k_proj(x).view(1, seq_len, sa.num_key_value_heads, sa.head_dim).transpose(1, 2)
        k = _repeat_kv(k, sa.num_key_value_groups)
        cos, sin = cos_full.to(dev), sin_full.to(dev)
        ms = sa.rope_scaling["mrope_section"]
        k, _ = apply_multimodal_rotary_pos_emb(k, k.clone(), cos, sin, ms)
        q, _ = apply_multimodal_rotary_pos_emb(q, q.clone(), cos[:, :, all_q.to(dev), :], sin[:, :, all_q.to(dev), :], ms)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(sa.head_dim)  # (1,H,Qall,N)
        causal = torch.arange(seq_len, device=dev)[None, :] > all_q.to(dev)[:, None]            # (Qall,N)
        scores = scores.masked_fill(causal[None, None], float("-inf"))
        attn = torch.softmax(scores, dim=-1)[0]                                                # (H,Qall,N)
        per_q = []
        for qs in qsets:
            idx = torch.tensor([pos_in_all[int(p)] for p in qs.tolist()], device=dev)
            per_q.append(attn[:, idx, :].mean(dim=1)[:, key_idx.to(dev)])                       # (H,K)
        out.append(torch.stack(per_q).cpu())                                                   # (Q,H,K)
        del scores, attn, q, k, x
    return torch.stack(out)                                                                    # (L,Q,H,K)


def box_cells(box, W, H, grid_h, grid_w, patch=28):
    """Boolean mask over the merged-token grid (row-major) of cells that intersect box (original-pixel coords)."""
    sx, sy = grid_w * patch / W, grid_h * patch / H
    x0, y0, x1, y1 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
    cols = np.arange(grid_w)
    rows = np.arange(grid_h)
    cm = (cols * patch < x1 - 1e-6) & ((cols + 1) * patch > x0 + 1e-6)
    rm = (rows * patch < y1 - 1e-6) & ((rows + 1) * patch > y0 + 1e-6)
    m = np.outer(rm, cm)
    if not m.any():  # tiny box: take the cell containing its centre
        cx = min(max(int((x0 + x1) / 2 // patch), 0), grid_w - 1)
        cy = min(max(int((y0 + y1) / 2 // patch), 0), grid_h - 1)
        m[cy, cx] = True
    return m.reshape(-1)


def summarise(att, mask_t, mask_d, grid_h, grid_w):
    """att: (L,Q,H,K) raw attention over visual tokens. Returns dict of (Q,L,H) float32 arrays + maps (L,Q,H,K) renorm."""
    a = att.float()
    vis = a.sum(-1)                                      # (L,Q,H)
    mt = a[..., torch.from_numpy(mask_t)].sum(-1)
    md = a[..., torch.from_numpy(mask_d)].sum(-1)
    p = a / vis.unsqueeze(-1).clamp_min(1e-12)
    ys = (torch.arange(grid_h).float() + 0.5) / grid_h
    xs = (torch.arange(grid_w).float() + 0.5) / grid_w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    cx = (p * xx.reshape(-1)).sum(-1)
    cy = (p * yy.reshape(-1)).sum(-1)
    t = lambda z: z.permute(1, 0, 2).contiguous().numpy().astype(np.float32)  # (Q,L,H)
    return dict(mass_t=t(mt), mass_d=t(md), vis_mass=t(vis), cx=t(cx), cy=t(cy)), p


def jsd(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * (torch.log(a.clamp_min(1e-12)) - torch.log(b.clamp_min(1e-12)))).sum(-1)
    return (0.5 * kl(p, m) + 0.5 * kl(q, m))


@torch.no_grad()
def run_item(model, processor, tokenizer, image, instruction, system_prompt):
    """One forward pass. Returns (att (L,Q,H,K), grid_h, grid_w, instr_token_ids)."""
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": [{"type": "image", "image": image},
                                              {"type": "text", "text": instruction}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    ids = inputs["input_ids"][0]
    cfg = model.config
    vis_idx = torch.nonzero(ids == cfg.image_token_id).squeeze(-1)
    vend = int(torch.nonzero(ids == cfg.vision_end_token_id).squeeze(-1)[-1])
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    after = torch.nonzero(ids[vend + 1:] == im_end).squeeze(-1)
    instr_idx = torch.arange(vend + 1, vend + 1 + int(after[0]) if len(after) else len(ids) - 1)
    last_idx = torch.tensor([len(ids) - 1])
    pos, _ = model.get_rope_index(input_ids=inputs["input_ids"], image_grid_thw=inputs["image_grid_thw"],
                                  video_grid_thw=None, attention_mask=inputs["attention_mask"])
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    att = attention_rows(model, out.hidden_states, pos, [last_idx, instr_idx], vis_idx)
    _, gh, gw = (inputs["image_grid_thw"][0] // model.visual.spatial_merge_size).tolist()
    del out
    return att, gh, gw, tokenizer.convert_ids_to_tokens(ids[instr_idx].tolist())


def process_pair(model, processor, tokenizer, ROOT, pair_items, system_prompt, out_dir, save_maps):
    from PIL import Image
    fn = os.path.join(out_dir, f"{pair_items[0]['pair_id']}.npz")
    if os.path.exists(fn):
        return False
    image = Image.open(os.path.join(ROOT, pair_items[0]["image_path"])).convert("RGB")
    W, H = image.size
    res, maps, toks = [], [], []
    for it in pair_items:
        att, gh, gw, itoks = run_item(model, processor, tokenizer, image, it["instruction"], system_prompt)
        mt = box_cells(it["target_bbox"], W, H, gh, gw)
        md = box_cells(it["distractor_bbox"], W, H, gh, gw)
        s, p = summarise(att, mt, md, gh, gw)
        s["n_cells_t"], s["n_cells_d"], s["n_vis"] = int(mt.sum()), int(md.sum()), gh * gw
        res.append(s); maps.append(p); toks.append(itoks)
    arrays = {}
    for j, s in enumerate(res):
        for k, v in s.items():
            arrays[f"{k}_{j}"] = np.asarray(v)
    if len(pair_items) == 2:
        arrays["jsd"] = jsd(maps[0], maps[1]).permute(1, 0, 2).numpy().astype(np.float32)          # (Q,L,H)
        arrays["cdist"] = np.sqrt((res[0]["cx"] - res[1]["cx"]) ** 2 + (res[0]["cy"] - res[1]["cy"]) ** 2).astype(np.float32)
    if save_maps:
        for j, p in enumerate(maps):
            arrays[f"map_{j}"] = p.permute(1, 0, 2, 3).numpy().astype(np.float16)                  # (Q,L,H,K)
    arrays["grid"] = np.array([gh, gw]); arrays["image_wh"] = np.array([W, H])
    arrays["item_ids"] = np.array([it["item_id"] for it in pair_items])
    arrays["instr_tokens"] = np.array(["|".join(t) for t in toks])
    np.savez(fn, **arrays)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--tag", default="qwen2_5_vl_7b")
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", default="/kaggle/working/attn")
    ap.add_argument("--limit_pairs", type=int, default=0)
    ap.add_argument("--maps_per_primitive", type=int, default=2)
    a = ap.parse_args()
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    ITEMS = a.items or glob.glob("/kaggle/input/**/items.jsonl", recursive=True)[0]
    ROOT = os.path.dirname(os.path.dirname(ITEMS))
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    skip = set("""ui_vision-131-1 ui_vision-313-1 ui_vision-131-0 ui_vision-130-1 ui_vision-129-1
    ui_vision-129-0 ui_vision-312-0 ui_vision-128-0 ui_vision-130-0 ui_vision-128-1
    ui_vision-313-0 ui_vision-312-1""".split())
    pairs = {}
    for it in items:
        if it["item_id"] not in skip:
            pairs.setdefault(it["pair_id"], []).append(it)
    pairs = [v for v in pairs.values() if len(v) == 2]
    if a.limit_pairs:
        pairs = pairs[:a.limit_pairs]
    SYS = ("You are a GUI grounding assistant. Given a screenshot and an instruction, "
           "respond with ONLY the pixel coordinate to click, formatted exactly as "
           "click(x, y). Do not explain.")
    out_dir = os.path.join(a.out, a.tag); os.makedirs(out_dir, exist_ok=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.hf_id, torch_dtype=torch.float16, device_map="balanced", attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(a.hf_id)
    seen_prim, t0, n_done = {}, time.time(), 0
    for i, pr in enumerate(pairs):
        prim = pr[0]["primitive"]
        save_maps = seen_prim.get(prim, 0) < a.maps_per_primitive
        try:
            did = process_pair(model, processor, processor.tokenizer, ROOT, pr, SYS, out_dir, save_maps)
            if did:
                seen_prim[prim] = seen_prim.get(prim, 0) + int(save_maps); n_done += 1
        except Exception as e:
            print(f"[{a.tag}] pair {pr[0]['pair_id']} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        if (i + 1) % 25 == 0:
            print(f"[{a.tag}] {i+1}/{len(pairs)} pairs | {(time.time()-t0)/60:.1f} min", flush=True)
    print(f"DONE {a.tag}: {len(glob.glob(os.path.join(out_dir, '*.npz')))} pair files in {out_dir}", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
