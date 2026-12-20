import json
import os
import sys
import time
import numpy as np
import mlx.core as mx

from pathlib import Path
import mlx.nn as nn
from mlx_vlm.utils import load_model, load_config
from mlx_vlm.models.qwen4_exp.config import ModelConfig as Qwen4ModelConfig
from mlx_vlm.models.qwen4_exp.language import LanguageModel as Qwen4LanguageModel
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config

_MODELS_ROOT = Path.home() / ".omlx/models"
MODEL_DIR = os.getenv("Q4_MODEL_DIR") or str(_MODELS_ROOT / "mlx-community/Qwen4-35B-A3B-oQ6e-mtp")
DFLASH_DIR = os.getenv("Q4_DRAFT_DIR") or str(_MODELS_ROOT / "RadixArk/Qwen4-35B-A3B-Dflash2")
OUT_DIR = str(Path(__file__).resolve().parent / "ref_data")
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading Qwen4-35B-A3B-oQ6e-mtp...")
t0 = time.perf_counter()
with open(os.path.join(MODEL_DIR, "config.json")) as f:
    cfg_dict = json.load(f)
cfg_dict["vision_config"]["model_type"] = "qwen4_exp"
cfg = Qwen4ModelConfig.from_dict(cfg_dict)
lm = Qwen4LanguageModel(cfg.text_config, cfg)
qcfg = cfg.quantization
with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
    weight_map = json.load(f)["weight_map"]
def class_pred(p, m):
    full = "language_model." + p
    if full in qcfg and isinstance(qcfg[full], dict):
        return qcfg[full]
    return hasattr(m, "to_quantized") and (full + ".scales") in weight_map
nn.quantize(
    lm,
    group_size=qcfg["group_size"],
    bits=qcfg["bits"],
    mode=qcfg.get("mode", "affine"),
    class_predicate=class_pred,
)
weights = {}
shard_files = sorted(set(v for k, v in weight_map.items() if k.startswith("language_model.")))
for sf in shard_files:
    w = mx.load(os.path.join(MODEL_DIR, sf))
    for k, v in w.items():
        if k.startswith("language_model."):
            weights[k[len("language_model."):]] = v
if "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale" in weights:
    ws = weights.pop("model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale")
    print("Note: popped ngram_embedding.weight_scale:", ws.shape, ws.dtype, ws)
lm.load_weights(list(weights.items()), strict=True)
model = lm
print(f"Loaded language_model in {time.perf_counter()-t0:.2f}s")

# Test prompt tokens (fixed token IDs so tokenizer differences cannot interfere)
# Let's also decode what tokens we pick using tokenization_qwen4 or tiktoken
sys.path.insert(0, MODEL_DIR)
import tiktoken
# Use a real coding/explanation prompt with Qwen4's own tokenizer
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.path.join(MODEL_DIR, "tokenizer-compat"))
prompt_text = "<|im_start|>user\nWrite a fast C++ quicksort function and explain its time complexity.<|im_end|>\n<|im_start|>assistant\n"
prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
print(f"Prompt ({len(prompt_ids)} toks):", prompt_ids)

# 1. Layer-by-layer capture on prefill (step 0) + first decode (step 1)
cache = lm.make_cache()
x_in = mx.array([prompt_ids], dtype=mx.int32)

# Run manually through lm.model to dump exact intermediate activations
def run_and_dump(tokens, cache, tag):
    hidden = lm.model.embed_tokens(tokens)
    mx.eval(hidden)
    np.save(f"{OUT_DIR}/{tag}_embed.npy", np.array(hidden.astype(mx.float32)))

    hidden = mx.tile(hidden, (1, 1, lm.model.args.hc_count))
    from mlx_vlm.models.qwen4_exp.language import _create_qwen4_exp_attention_mask
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_ssm_mask
    fa_mask = _create_qwen4_exp_attention_mask(hidden, cache[lm.model.fa_idx])
    ssm_mask = _create_qwen3_5_ssm_mask(hidden, cache[lm.model.ssm_idx])

    captured = {}
    for idx, (layer, layer_cache) in enumerate(zip(lm.model.layers, cache)):
        layer_mask = ssm_mask if layer.is_linear else fa_mask
        if idx == 1 and "ple" in layer:
            # Also dump PLE output separately!
            ple_out = layer.ple(hidden, tokens, layer_cache, layer_mask)
            mx.eval(ple_out)
            np.save(f"{OUT_DIR}/{tag}_layer1_ple.npy", np.array(ple_out.astype(mx.float32)))
            # Careful: ple mutates cache[2] and cache[3], so don't call layer.ple twice!
            hidden_after_ple = hidden + ple_out
            mixed, hyper_input, inj = layer.attn_hyper_connection(hidden_after_ple)
            branch = layer.linear_attn(mixed, mask=layer_mask, cache=layer_cache)
            hidden = hyper_input + (branch[..., None, :] * inj[..., None]).reshape(*hyper_input.shape)
            mixed, hyper_input, inj = layer.mlp_hyper_connection(hidden)
            branch = layer.mlp(mixed)
            hidden = hyper_input + (branch[..., None, :] * inj[..., None]).reshape(*hyper_input.shape)
        else:
            hidden = layer(hidden, tokens, mask=layer_mask, cache=layer_cache, position_ids=None)
        if idx in (0, 1, 2, 3, 19, 23, 27, 31, 35, 39):
            mx.eval(hidden)
            np.save(f"{OUT_DIR}/{tag}_layer{idx}.npy", np.array(hidden.astype(mx.float32)))
        if idx in (19, 23, 27, 31, 35):
            h_mix = lm.model.hyper_connection_mixer(hidden)
            mx.eval(h_mix)
            captured[idx] = h_mix
            np.save(f"{OUT_DIR}/{tag}_dflash_cap{idx}.npy", np.array(h_mix.astype(mx.float32)))

    final_h = lm.model.hyper_connection_mixer(hidden)
    logits = lm.lm_head(final_h[:, -1:, :])
    mx.eval(final_h, logits)
    np.save(f"{OUT_DIR}/{tag}_final_h.npy", np.array(final_h.astype(mx.float32)))
    logits_np = np.array(logits[0, 0].astype(mx.float32))
    top10_idx = np.argsort(logits_np)[-10:][::-1]
    top10_val = logits_np[top10_idx]
    next_tok = int(top10_idx[0])
    print(f"[{tag}] next_tok={next_tok} top5={list(zip(top10_idx[:5].tolist(), [round(float(v), 4) for v in top10_val[:5]]))}")
    return next_tok, top10_idx.tolist(), top10_val.tolist(), captured

tok0, t0_idx, t0_val, cap0 = run_and_dump(x_in, cache, "prefill")
generated = [tok0]
tok1, t1_idx, t1_val, cap1 = run_and_dump(mx.array([[tok0]], dtype=mx.int32), cache, "decode1")
generated.append(tok1)

# Continue 30 more greedy decode steps and measure reference oMLX decode speed
t_dec_start = time.perf_counter()
cur = tok1
for step in range(30):
    out = lm(mx.array([[cur]], dtype=mx.int32), cache=cache)
    nxt = mx.argmax(out.logits[0, -1], axis=-1)
    mx.eval(nxt)
    cur = int(nxt.item())
    generated.append(cur)
t_dec = time.perf_counter() - t_dec_start
print(f"Reference 30-step decode: {30/t_dec:.2f} tok/s ({t_dec*1000/30:.2f} ms/tok)")
print("Generated 32 tokens:", generated)
print("Decoded text:", repr(tok.decode(generated)))

# Also test DFlash2 draft output after prefill!
print("Loading DFlash2...")
with open(os.path.join(DFLASH_DIR, "config.json")) as f:
    df_cfg_dict = json.load(f)
df_cfg_dict["num_target_layers"] = 40
df_cfg_dict["dflash_config"]["num_target_layers"] = 40
df_cfg = DFlash2Config.from_dict(df_cfg_dict)
df_model = DFlash2DraftModel(df_cfg)
df_weights = mx.load(os.path.join(DFLASH_DIR, "model.safetensors"))
df_model.load_weights(list(df_model.sanitize(df_weights).items()))
df_model.bind(model)
df_cache = df_model.make_cache()

# Concatenate captured target hidden states [19, 23, 27, 31, 35] along last dim
target_h = mx.concatenate([cap0[i] for i in [19, 23, 27, 31, 35]], axis=-1)
mx.eval(target_h)
draft_toks = df_model.draft_block(
    tok0,
    target_h,
    df_cache,
    block_size=8,
    sampler=lambda logits: mx.argmax(logits, axis=-1),
)
mx.eval(draft_toks)
draft_list = draft_toks[0].tolist()
print("DFlash2 step-0 draft (7 tokens):", draft_list)
print("Actual greedy next 7 tokens:   ", generated[1:8])
matches = 0
for a, b in zip(draft_list, generated[1:8]):
    if a == b: matches += 1
    else: break
print(f"Step-0 DFlash2 exact greedy accepted length: {matches} + 1 bonus = {matches+1} tokens!")

meta = {
    "prompt_ids": prompt_ids,
    "generated": generated,
    "prefill_top10_idx": t0_idx,
    "prefill_top10_val": t0_val,
    "decode1_top10_idx": t1_idx,
    "decode1_top10_val": t1_val,
    "dflash2_step0_draft": draft_list,
    "omlx_short_decode_tps": 30.0 / t_dec,
}
with open(f"{OUT_DIR}/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Saved reference data to", OUT_DIR)
